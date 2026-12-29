//! 稀疏 L0 脏块到 L1–L4 远景粗块的按需覆盖索引与轻量内存缓存。
//!
//! 本模块仅维护纯坐标映射与 `Arc<ChunkData>` 不可变缓存指针，不包含构网或持久化实现；
//! 未被任何脏 L0 块（含粗尺度 Halo 边界）触及的远景节点保持 `O(1)` 零额外开销快路径。

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, RwLock},
};

use voxel::{CHUNK_EDGE, ChunkCoord, ChunkData, LodCoord, MAX_LOD_LEVEL};

/// 稀疏 L0 脏块到 L1–L4 远景粗块的按需叠加索引与共享数据缓存。
#[derive(Default)]
pub struct LodOverlay {
    dirty_l0: HashSet<ChunkCoord>,
    dirty_by_col: HashMap<(i64, i64), Vec<i64>>,
    dirty_axis_coords: [BTreeMap<i64, usize>; 3],
    lod_to_dirty: HashMap<LodCoord, Vec<ChunkCoord>>,
    chunk_cache: Arc<RwLock<HashMap<ChunkCoord, Arc<ChunkData>>>>,
    max_registered_lod: u8,
}

impl LodOverlay {
    /// 启动时从冷块源注册已有脏 L0 坐标集合（不立即读盘体素载荷）。
    pub(crate) fn register_stored_coords(&mut self, coords: &[ChunkCoord], max_lod: u8) {
        let target_lod = max_lod.min(MAX_LOD_LEVEL).max(self.max_registered_lod);
        self.max_registered_lod = target_lod;
        for &coord in coords {
            self.register_coord(coord, target_lod);
        }
    }

    /// 批量记录在内存修改的 L0 脏块，返回受影响的去重 `LodCoord`（`1..=max_lod`）。
    pub(crate) fn upsert_dirty_batch(
        &mut self,
        dirty: &[(ChunkCoord, Arc<ChunkData>)],
        max_lod: u8,
    ) -> Vec<LodCoord> {
        let mut affected = Vec::new();
        let target_lod = max_lod.min(MAX_LOD_LEVEL).max(self.max_registered_lod);
        self.max_registered_lod = target_lod;
        if let Ok(mut guard) = self.chunk_cache.write() {
            for (coord, chunk) in dirty {
                guard.insert(*coord, Arc::clone(chunk));
            }
        }
        for (coord, _) in dirty {
            self.register_coord(*coord, target_lod);
            for_each_affected_lod(*coord, target_lod, |lod| {
                if !affected.contains(&lod) {
                    affected.push(lod);
                }
            });
        }
        affected
    }

    /// 只读查询热缓存中的脏块载荷（不触发磁盘 I/O）。
    #[must_use]
    pub fn get_cached_chunk(&self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        self.chunk_cache
            .read()
            .ok()
            .and_then(|guard| guard.get(&coord).cloned())
    }

    /// 释放已确认持久化且已离开热驻留集的单个冷块缓存载荷。
    pub(crate) fn remove_cached_chunk(&self, coord: ChunkCoord) {
        if let Ok(mut guard) = self.chunk_cache.write() {
            guard.remove(&coord);
        }
    }

    /// O(1) 查询指定 LOD 节点（或其 1 格构网边带）是否包含玩家脏 L0 块。
    #[inline]
    #[must_use]
    pub fn has_dirty_in_node(&self, coord: LodCoord) -> bool {
        if self.dirty_l0.is_empty() {
            return false;
        }
        if coord.level == 0 {
            self.dirty_l0.contains(&coord.coord)
        } else {
            self.lod_to_dirty.contains_key(&coord)
        }
    }

    /// O(1) 返回指定垂直列 `(cx, cz)` 内全部脏 L0 区块的 `cy` 列表（无脏块返回空切片）。
    #[inline]
    #[must_use]
    pub fn dirty_ys_in_col(&self, cx: i64, cz: i64) -> &[i64] {
        self.dirty_by_col.get(&(cx, cz)).map_or(&[], Vec::as_slice)
    }

    /// O(1) 返回影响指定粗尺度 LOD 节点（含边带）的脏 L0 区块坐标切片。
    #[inline]
    #[must_use]
    pub fn dirty_coords_for_lod(&self, lod: LodCoord) -> &[ChunkCoord] {
        self.lod_to_dirty.get(&lod).map_or(&[], Vec::as_slice)
    }

    /// 查询沿指定轴 `axis`（0=X, 1=Y, 2=Z）的稀疏脏 L0 块在世界半开视窗 `[min_m, max_m)` 内的影响包围区间（米）。
    ///
    /// 同时计入 `1..=max_lod` 粗节点构网边带跨越 L0 区块的精确方向余量（与 [`for_each_affected_lod_range`] 一致：
    /// 单个脏块 `c` 影响低侧至 `c - margin_pos`、高侧至 `c + margin_neg` 的粗节点），确保跨粗根边界的 Halo 依赖永不被提前剪裁。
    #[must_use]
    pub fn dirty_axis_bounds_in_range_m(
        &self,
        axis: usize,
        min_m: f32,
        max_m: f32,
        max_lod: u8,
    ) -> Option<(f32, f32)> {
        let coords = self.dirty_axis_coords.get(axis)?;
        if coords.is_empty() || !min_m.is_finite() || !max_m.is_finite() || max_m <= min_m {
            return None;
        }
        let chunk_m = voxel::CHUNK_SIZE_METERS;
        let win_min_c = (min_m / chunk_m).floor() as i64;
        let win_max_c = ((max_m / chunk_m).ceil() as i64)
            .saturating_sub(1)
            .max(win_min_c);
        let (margin_pos, margin_neg) = max_lod_halo_chunk_margins(max_lod);
        let query_min = win_min_c.saturating_sub(margin_neg);
        let query_max = win_max_c.saturating_add(margin_pos);
        if query_min > query_max {
            return None;
        }
        let mut range = coords.range(query_min..=query_max);
        let first = *range.next()?.0;
        let last = range.next_back().map_or(first, |(&k, _)| k);
        let lo_c = first.saturating_sub(margin_pos);
        let hi_c = last.saturating_add(1).saturating_add(margin_neg);
        Some((lo_c as f32 * chunk_m, hi_c as f32 * chunk_m))
    }

    /// 撤销/折叠单个已恢复为纯空气或基线均匀态的 L0 脏块，同步清理活跃覆盖索引、轴包围与缓存载荷，
    /// 并返回曾受其影响的 `1..=max_lod` 远景节点（以便刷新仍在视野内的远景网格）。
    pub(crate) fn remove_dirty_coord(&mut self, coord: ChunkCoord, max_lod: u8) -> Vec<LodCoord> {
        if let Ok(mut guard) = self.chunk_cache.write() {
            guard.remove(&coord);
        }
        if !self.dirty_l0.remove(&coord) {
            return Vec::new();
        }
        if let Some(ys) = self.dirty_by_col.get_mut(&(coord.x, coord.z)) {
            ys.retain(|&y| y != coord.y);
            if ys.is_empty() {
                self.dirty_by_col.remove(&(coord.x, coord.z));
            }
        }
        for (axis, key) in [coord.x, coord.y, coord.z].into_iter().enumerate() {
            if let Some(count) = self.dirty_axis_coords[axis].get_mut(&key) {
                if *count <= 1 {
                    self.dirty_axis_coords[axis].remove(&key);
                } else {
                    *count -= 1;
                }
            }
        }
        let clear_lod = self.max_registered_lod.max(max_lod.min(MAX_LOD_LEVEL));
        for_each_affected_lod(coord, clear_lod, |lod| {
            let remove_entry = if let Some(list) = self.lod_to_dirty.get_mut(&lod) {
                list.retain(|&c| c != coord);
                list.is_empty()
            } else {
                false
            };
            if remove_entry {
                self.lod_to_dirty.remove(&lod);
            }
        });
        let mut affected = Vec::new();
        for_each_affected_lod(coord, clear_lod, |lod| {
            if !affected.contains(&lod) {
                affected.push(lod);
            }
        });
        affected
    }

    fn register_coord(&mut self, coord: ChunkCoord, max_lod: u8) {
        if !self.dirty_l0.insert(coord) {
            return;
        }
        self.dirty_by_col
            .entry((coord.x, coord.z))
            .or_default()
            .push(coord.y);
        *self.dirty_axis_coords[0].entry(coord.x).or_insert(0) += 1;
        *self.dirty_axis_coords[1].entry(coord.y).or_insert(0) += 1;
        *self.dirty_axis_coords[2].entry(coord.z).or_insert(0) += 1;
        for_each_affected_lod(coord, max_lod, |lod| {
            self.lod_to_dirty.entry(lod).or_default().push(coord);
        });
    }
}

/// 计算 `1..=max_lod` 粗节点构网边带跨越 L0 区块的最大 `(margin_pos, margin_neg)`。
///
/// 单个脏 L0 块 `c` 在低侧影响至 `(c - margin_pos).div_euclid(step)`、高侧影响至 `(c + margin_neg).div_euclid(step)`。
#[inline]
const fn max_lod_halo_chunk_margins(max_lod: u8) -> (i64, i64) {
    let limit = if max_lod < MAX_LOD_LEVEL {
        max_lod
    } else {
        MAX_LOD_LEVEL
    };
    if limit == 0 {
        return (0, 0);
    }
    let step = 1_i64 << limit;
    let margin_neg = (2 * step + 31) / 32;
    let margin_pos = (step + 31) / 32;
    (margin_pos, margin_neg)
}

/// 判定本次体素编辑是否触及粗节点 `lod` 的真实 `36³` 共享 L0 Halo 采样带（`[-2*step, span + step]`）。
///
/// 空输入或体素跨度溢出时保守返回 `true`，避免漏刷；未触及 Halo 的远端编辑返回 `false`，不制造伪刷新。
#[must_use]
pub fn edited_voxels_touch_lod_halo(lod: LodCoord, edited_voxels: &[[i64; 3]]) -> bool {
    if lod.level == 0 {
        return false;
    }
    let Some(origin) = lod.origin_voxel() else {
        return true;
    };
    let step = 1_i128 << lod.level;
    let span = i128::from(CHUNK_EDGE) * step;
    let lo = [
        i128::from(origin[0]) - 2 * step,
        i128::from(origin[1]) - 2 * step,
        i128::from(origin[2]) - 2 * step,
    ];
    let hi = [
        i128::from(origin[0]) + span + step,
        i128::from(origin[1]) + span + step,
        i128::from(origin[2]) + span + step,
    ];
    edited_voxels.is_empty()
        || edited_voxels.iter().copied().any(|v| {
            let p = [i128::from(v[0]), i128::from(v[1]), i128::from(v[2])];
            p[0] >= lo[0]
                && p[0] <= hi[0]
                && p[1] >= lo[1]
                && p[1] <= hi[1]
                && p[2] >= lo[2]
                && p[2] <= hi[2]
        })
}

/// 枚举 `36³`（自然）与 `34³`（方块）边带可能与指定 L0 块相交的全部 `1..=max_lod` 父级 `LodCoord`。
pub(crate) fn for_each_affected_lod(coord: ChunkCoord, max_lod: u8, f: impl FnMut(LodCoord)) {
    for_each_affected_lod_range(coord, 1, max_lod, f);
}

fn for_each_affected_lod_range(
    coord: ChunkCoord,
    min_lod: u8,
    max_lod: u8,
    mut f: impl FnMut(LodCoord),
) {
    let start = min_lod.max(1);
    let limit = max_lod.min(MAX_LOD_LEVEL);
    for level in start..=limit {
        let step = 1_i128 << level;
        // 粗节点 `36³` 边带、过渡板条与粗边二分/法线采样严格落在 `[P*32*step - 2*step, P*32*step + 33*step]`，
        // L1..=L4 负侧与正侧至多各跨越 1 个 L0 块。
        let margin_neg = (2 * step + 31) / 32;
        let margin_pos = (step + 31) / 32;
        let x0 = (i128::from(coord.x) - margin_pos).div_euclid(step) as i64;
        let x1 = (i128::from(coord.x) + margin_neg).div_euclid(step) as i64;
        let y0 = (i128::from(coord.y) - margin_pos).div_euclid(step) as i64;
        let y1 = (i128::from(coord.y) + margin_neg).div_euclid(step) as i64;
        let z0 = (i128::from(coord.z) - margin_pos).div_euclid(step) as i64;
        let z1 = (i128::from(coord.z) + margin_neg).div_euclid(step) as i64;
        for pz in z0..=z1 {
            for py in y0..=y1 {
                for px in x0..=x1 {
                    f(LodCoord::new(level, ChunkCoord::new(px, py, pz)));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use voxel::{BlockId, NaturalSample, VoxelSample};

    use super::*;

    #[test]
    fn dirty_index_tracks_halo_margins_axis_bounds_and_removal() {
        let mut overlay = LodOverlay::default();
        let dirty_chunk = Arc::new(ChunkData::uniform(VoxelSample {
            natural: NaturalSample::AIR,
            block: BlockId(1),
            liquid: voxel::LiquidId(0),
        }));
        let origin = ChunkCoord::new(0, 0, 0);
        let far = ChunkCoord::new(-20, 0, -20);

        let untouched_l1 = LodCoord::new(1, ChunkCoord::new(3, 0, -2));
        assert!(!overlay.has_dirty_in_node(untouched_l1));
        assert!(overlay.dirty_coords_for_lod(untouched_l1).is_empty());

        let affected = overlay.upsert_dirty_batch(
            &[(origin, Arc::clone(&dirty_chunk)), (far, dirty_chunk)],
            MAX_LOD_LEVEL,
        );
        assert!(!affected.is_empty());
        assert!(overlay.has_dirty_in_node(LodCoord::l0(origin)));
        assert!(overlay.has_dirty_in_node(LodCoord::l0(origin).parent()));
        assert!(!overlay.has_dirty_in_node(untouched_l1));
        assert_eq!(overlay.dirty_ys_in_col(0, 0), &[0]);

        let bounds_x = overlay
            .dirty_axis_bounds_in_range_m(0, -16.0, 32.0, MAX_LOD_LEVEL)
            .expect("origin 脏块应落在视窗包围区间内");
        assert!(bounds_x.0 <= -16.0 && bounds_x.1 >= 32.0);
        assert!(
            overlay
                .dirty_axis_bounds_in_range_m(0, 256.0, 512.0, MAX_LOD_LEVEL)
                .is_none()
        );

        let removed = overlay.remove_dirty_coord(origin, MAX_LOD_LEVEL);
        assert!(!removed.is_empty());
        assert!(!overlay.has_dirty_in_node(LodCoord::l0(origin)));
        assert!(overlay.get_cached_chunk(origin).is_none());
        assert!(overlay.dirty_ys_in_col(0, 0).is_empty());
        assert!(overlay.has_dirty_in_node(LodCoord::l0(far)));
    }

    #[test]
    fn edited_voxels_touch_lod_halo_respects_exact_bounds() {
        let l1_origin = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        // L1 步长 step = 2, span = 64 -> 精确 Halo 区间为 [-4, 66]。
        assert!(!edited_voxels_touch_lod_halo(
            LodCoord::l0(ChunkCoord::new(0, 0, 0)),
            &[[0, 0, 0]]
        ));
        assert!(edited_voxels_touch_lod_halo(l1_origin, &[]));
        assert!(edited_voxels_touch_lod_halo(l1_origin, &[[-4, 16, 16]]));
        assert!(edited_voxels_touch_lod_halo(l1_origin, &[[66, 16, 16]]));
        assert!(!edited_voxels_touch_lod_halo(l1_origin, &[[-5, 16, 16]]));
        assert!(!edited_voxels_touch_lod_halo(l1_origin, &[[67, 16, 16]]));

        // L0 块 (2, 2, 0) 内部编辑 [68, 68, 4] 仅触及所属 L1 (1, 1, 0)，绝不波及其余 7 个相邻 L1 节点。
        let owner = LodCoord::new(1, ChunkCoord::new(1, 1, 0));
        assert!(edited_voxels_touch_lod_halo(owner, &[[68, 68, 4]]));
        let mut neighbors = Vec::new();
        for_each_affected_lod(ChunkCoord::new(2, 2, 0), 1, |lod| {
            if lod != owner {
                neighbors.push(lod);
            }
        });
        assert_eq!(neighbors.len(), 7);
        for nb in neighbors {
            assert!(
                !edited_voxels_touch_lod_halo(nb, &[[68, 68, 4]]),
                "内部编辑 [68, 68, 4] 不得波及相邻 L1 节点 {nb:?}"
            );
        }
    }
}
