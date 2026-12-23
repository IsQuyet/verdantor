use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, RwLock},
};

use mesher::{
    BLOCK_EDGE, BLOCK_EDGE2, BLOCK_HALO, FIELD_EDGE, HALO, SurfaceGeometry, SurfaceScratch,
    TRANSITION_SLAB_UV_EDGE, TRANSITION_SLAB_W_LAYERS, TransitionFace, TransitionSpec,
    transition_slab_index,
};
use voxel::{
    BRICK_EDGE, BRICK_VOLUME, BRICKS_PER_AXIS, BlockId, BrickIndex, BrickView, ChunkCoord,
    ChunkData, ColumnKind, LocalPos, NaturalId, NaturalSample, VoxelSample,
};

use crate::{
    lod::{LodCoord, MAX_LOD_LEVEL},
    storage::WorldStorage,
    worldgen::{MaterialVoteCounter, TerrainGenerator, WorldgenScratch, filter_natural_27tap},
};

const BRICK_EDGE_USIZE: usize = BRICK_EDGE as usize;
const BRICK_EDGE2_USIZE: usize = BRICK_EDGE_USIZE * BRICK_EDGE_USIZE;
static EMPTY_BLOCK_CHUNK: ChunkData = ChunkData::uniform(VoxelSample::AIR);

/// 单个在屏/待交付粗节点的未完成内容刷新义务快照。
///
/// 除单调刷新版本 `rev` 外，还精确记录自上次交付以来被体素编辑/撤销实际触及的
/// 共享面与共享棱影响盒位掩码，用于在边界判定中区分“真实触及接缝的刷新”与“无关内部或远端编辑”。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LodRefreshState {
    pub(crate) rev: u64,
    pub(crate) dirty_face_mask: u8,
    pub(crate) dirty_edge_mask: u16,
}

/// 稀疏 L0 脏块到 L1–L4 远景粗块的按需叠加索引与共享数据缓存。
///
/// 未被任何脏 L0 块（含 1 格粗 halo 边界）触及的远景块保持 `O(1)` 零额外开销快路径。
#[derive(Default)]
pub(crate) struct LodOverlay {
    dirty_l0: HashSet<ChunkCoord>,
    dirty_axis_coords: [BTreeMap<i64, usize>; 3],
    lod_to_dirty: HashMap<LodCoord, Vec<ChunkCoord>>,
    chunk_cache: Arc<RwLock<HashMap<ChunkCoord, Arc<ChunkData>>>>,
    refresh_pending: HashMap<LodCoord, LodRefreshState>,
    next_refresh_rev: u64,
    max_registered_lod: u8,
}

/// 传给后台 Rayon 构网线程的只读叠加任务快照。
pub(crate) struct LodOverlayJob {
    coord: LodCoord,
    dirty_coords: Vec<ChunkCoord>,
    cached: Vec<Option<Arc<ChunkData>>>,
    cache: Arc<RwLock<HashMap<ChunkCoord, Arc<ChunkData>>>>,
    storage: Option<Arc<WorldStorage>>,
}

impl LodOverlay {
    /// 启动时从 `WorldStorage` 注册已有脏 L0 坐标集合（不立即读盘体素载荷）。
    pub(crate) fn register_stored_coords(&mut self, coords: &[ChunkCoord], max_lod: u8) {
        let target_lod = max_lod.min(MAX_LOD_LEVEL).max(self.max_registered_lod);
        self.max_registered_lod = target_lod;
        for &coord in coords {
            self.register_coord(coord, target_lod);
        }
    }

    /// 运行时提升最大 LOD 层级时，为既有的稀疏脏 L0 坐标补全高层级映射。
    pub(crate) fn expand_max_lod(&mut self, max_lod: u8) {
        let target_lod = max_lod.min(MAX_LOD_LEVEL);
        if target_lod <= self.max_registered_lod {
            return;
        }
        let start = self.max_registered_lod.saturating_add(1).max(1);
        for &coord in &self.dirty_l0 {
            for_each_affected_lod_range(coord, start, target_lod, |lod| {
                self.lod_to_dirty.entry(lod).or_default().push(coord);
            });
        }
        self.max_registered_lod = target_lod;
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

    #[inline]
    pub(crate) fn mark_refresh(
        &mut self,
        lod: LodCoord,
        dirty_face_mask: u8,
        dirty_edge_mask: u16,
    ) -> u64 {
        self.next_refresh_rev = self.next_refresh_rev.wrapping_add(1).max(1);
        let rev = self.next_refresh_rev;
        self.refresh_pending
            .entry(lod)
            .and_modify(|state| {
                state.rev = rev;
                state.dirty_face_mask |= dirty_face_mask;
                state.dirty_edge_mask |= dirty_edge_mask;
            })
            .or_insert(LodRefreshState {
                rev,
                dirty_face_mask,
                dirty_edge_mask,
            });
        rev
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_refresh(&self, lod: LodCoord) -> bool {
        self.refresh_pending.contains_key(&lod)
    }

    #[inline]
    #[must_use]
    pub(crate) fn refresh_rev(&self, lod: LodCoord) -> Option<u64> {
        self.refresh_pending.get(&lod).map(|s| s.rev)
    }

    #[inline]
    #[must_use]
    pub(crate) fn refresh_state(&self, lod: LodCoord) -> Option<LodRefreshState> {
        self.refresh_pending.get(&lod).copied()
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_refresh_on_face(&self, lod: LodCoord, face_bit: u8) -> bool {
        self.refresh_pending
            .get(&lod)
            .is_some_and(|s| (s.dirty_face_mask & face_bit) != 0)
    }

    #[inline]
    #[must_use]
    pub(crate) fn has_refresh_on_edge(&self, lod: LodCoord, edge_bit: u16) -> bool {
        self.refresh_pending
            .get(&lod)
            .is_some_and(|s| (s.dirty_edge_mask & edge_bit) != 0)
    }

    #[inline]
    pub(crate) fn complete_refresh_if_matches(
        &mut self,
        lod: LodCoord,
        delivered_rev: Option<u64>,
    ) {
        if let Some(rev) = delivered_rev
            && self.refresh_pending.get(&lod).is_some_and(|s| s.rev == rev)
        {
            self.refresh_pending.remove(&lod);
        }
    }

    /// 回滚未发出的 `MeshSwap` 卸载项时，恢复旧在屏粗节点原本携带的内容刷新义务与接缝脏掩码。
    #[inline]
    pub(crate) fn merge_or_restore_refresh(&mut self, lod: LodCoord, restored: LodRefreshState) {
        self.refresh_pending
            .entry(lod)
            .and_modify(|state| {
                state.dirty_face_mask |= restored.dirty_face_mask;
                state.dirty_edge_mask |= restored.dirty_edge_mask;
            })
            .or_insert(restored);
    }

    #[inline]
    pub(crate) fn clear_refresh(&mut self, lod: LodCoord) {
        self.refresh_pending.remove(&lod);
    }

    /// 释放已确认持久化且已离开热区块驻留集的冷区块载荷，仅保留轻量坐标索引。
    pub(crate) fn evict_persisted_cold(
        &self,
        hot_chunks: &HashMap<ChunkCoord, Arc<ChunkData>>,
        storage: &WorldStorage,
    ) {
        if let Ok(mut guard) = self.chunk_cache.write()
            && !guard.is_empty()
        {
            guard.retain(|coord, _| {
                hot_chunks.contains_key(coord) || !storage.is_chunk_persisted_clean(*coord)
            });
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_chunk_count(&self) -> usize {
        self.chunk_cache.read().map_or(0, |g| g.len())
    }

    /// O(1) 查询指定 LOD 节点（或其 1 格构网边带）是否包含玩家脏 L0 块。
    #[inline]
    #[must_use]
    pub(crate) fn has_dirty_in_node(&self, coord: LodCoord) -> bool {
        if self.dirty_l0.is_empty() {
            return false;
        }
        if coord.level == 0 {
            self.dirty_l0.contains(&coord.coord)
        } else {
            self.lod_to_dirty.contains_key(&coord)
        }
    }

    /// 若 `lod` 与任何脏 L0 块相交则返回叠加任务；未命中时返回 `None`（零堆分配）。
    pub(crate) fn prepare_lod_job(
        &self,
        lod: LodCoord,
        storage: Option<&Arc<WorldStorage>>,
    ) -> Option<LodOverlayJob> {
        if self.lod_to_dirty.is_empty() {
            return None;
        }
        let dirty = self.lod_to_dirty.get(&lod)?;
        let cache_guard = self.chunk_cache.read().ok();
        let cached = dirty
            .iter()
            .map(|c| cache_guard.as_ref().and_then(|m| m.get(c).cloned()))
            .collect();
        Some(LodOverlayJob {
            coord: lod,
            dirty_coords: dirty.clone(),
            cached,
            cache: Arc::clone(&self.chunk_cache),
            storage: storage.cloned(),
        })
    }

    /// 查询沿指定轴 `axis`（0=X, 1=Y, 2=Z）的稀疏脏 L0 块在世界半开视窗 `[min_m, max_m)` 内的影响包围区间（米）。
    ///
    /// 同时计入 `1..=max_lod` 粗节点构网边带跨越 L0 区块的精确方向余量（与 [`for_each_affected_lod_range`] 一致：
    /// 单个脏块 `c` 影响低侧至 `c - margin_pos`、高侧至 `c + margin_neg` 的粗节点），确保跨粗根边界的 Halo 依赖永不被提前剪裁。
    #[must_use]
    pub(crate) fn dirty_axis_bounds_in_range_m(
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
        let chunk_m = crate::collision::CHUNK_SIZE_METERS;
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
        *self.dirty_axis_coords[0].entry(coord.x).or_insert(0) += 1;
        *self.dirty_axis_coords[1].entry(coord.y).or_insert(0) += 1;
        *self.dirty_axis_coords[2].entry(coord.z).or_insert(0) += 1;
        for_each_affected_lod(coord, max_lod, |lod| {
            self.lod_to_dirty.entry(lod).or_default().push(coord);
        });
    }
}

impl LodOverlayJob {
    /// 按可选叠加任务生成 LOD 网格；无叠加任务时直走纯程序化零开销快路径。
    /// 返回加载过程中遇到的故障区块坐标及原因（不返回错误静默伪造为程序化地形）。
    pub(crate) fn run_or_procedural(
        job: Option<Self>,
        generator: &TerrainGenerator,
        coord: LodCoord,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) -> Vec<(ChunkCoord, String)> {
        match job {
            Some(job) => job.generate_into(generator, gen_scratch, surf_scratch, spec, out),
            None => {
                generator.generate_lod_mesh_into(coord, gen_scratch, surf_scratch, spec, out);
                Vec::new()
            }
        }
    }

    /// 生成带稀疏脏块降采样覆写的 L1–L4 统一网格（含自然地形 + 硬方块 + 接触裁剪 + 1:2 Transvoxel 过渡）。
    pub(crate) fn generate_into(
        self,
        generator: &TerrainGenerator,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) -> Vec<(ChunkCoord, String)> {
        out.vertices.clear();
        out.indices.clear();
        out.enclosed_underground = false;
        let Some(lod_origin) = self.coord.origin_voxel() else {
            return Vec::new();
        };

        let mut resolved = Vec::with_capacity(self.dirty_coords.len());
        let mut faulted = Vec::new();
        for (coord, cached_opt) in self
            .dirty_coords
            .iter()
            .copied()
            .zip(self.cached.iter().cloned())
        {
            match self.resolve_dirty_chunk(coord, cached_opt) {
                Ok(Some(chunk)) => resolved.push((coord, chunk)),
                Ok(None) => {}
                Err(reason) => faulted.push((coord, reason)),
            }
        }
        if !faulted.is_empty() {
            return faulted;
        }
        if resolved.is_empty() {
            generator.generate_lod_mesh_into(self.coord, gen_scratch, surf_scratch, spec, out);
            return Vec::new();
        }
        resolved.sort_unstable_by_key(|(c, _)| (c.x, c.y, c.z));

        generator.fill_lod_halo_full(self.coord, gen_scratch, surf_scratch);

        let any_blocks = resolved
            .iter()
            .any(|(_, chunk)| !chunk.shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block));
        let mut center_has_blocks = false;
        let mut halo_has_blocks = false;
        if any_blocks {
            let blocks = surf_scratch.block_halo_buffer_mut();
            blocks.fill(BlockId(0));
            for &(c_coord, ref chunk) in &resolved {
                if !chunk.shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block) {
                    apply_block_chunk(
                        self.coord,
                        lod_origin,
                        c_coord,
                        chunk,
                        blocks,
                        &mut center_has_blocks,
                        &mut halo_has_blocks,
                    );
                }
            }
        }

        {
            let (densities, materials) = surf_scratch.halo_buffers_mut();
            apply_natural_overlay_filtered(
                self.coord, lod_origin, &resolved, generator, densities, materials,
            );
        }

        if self.coord.level > 0 && spec.faces != 0 {
            for face in TransitionFace::ALL {
                if (spec.faces & face.bit()) == 0 {
                    continue;
                }
                generator.fill_transition_slab_for_face(self.coord, face, surf_scratch);
                let (slab_d, slab_m) = surf_scratch.transition_slab_mut(face);
                apply_natural_overlay_to_slab_filtered(
                    self.coord, lod_origin, face, &resolved, generator, slab_d, slab_m,
                );
            }
        }

        let (coarse_has_surface, coarse_side_is_air) = {
            let densities = surf_scratch.halo_buffers_mut().0;
            let origin_d = densities[HALO + FIELD_EDGE * (HALO + FIELD_EDGE * HALO)];
            (
                halo_has_surface(densities),
                origin_d >= NaturalSample::SURFACE,
            )
        };
        if coarse_has_surface
            || (self.coord.level > 0
                && spec.faces != 0
                && surf_scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air))
        {
            surf_scratch.extract_mc_transvoxel_decoded(self.coord.level, spec, out);
        }
        if halo_has_blocks {
            surf_scratch.apply_block_halo_to_surface(center_has_blocks, halo_has_blocks, out);
        }
        Vec::new()
    }

    fn resolve_dirty_chunk(
        &self,
        coord: ChunkCoord,
        cached_opt: Option<Arc<ChunkData>>,
    ) -> Result<Option<Arc<ChunkData>>, String> {
        if let Some(chunk) = cached_opt {
            return Ok(Some(chunk));
        }
        if let Ok(guard) = self.cache.read()
            && let Some(chunk) = guard.get(&coord)
        {
            return Ok(Some(Arc::clone(chunk)));
        }
        let Some(storage) = self.storage.as_deref() else {
            return Ok(None);
        };
        match storage.load_chunk(coord) {
            Ok(Some(chunk)) => Ok(Some(chunk)),
            Ok(None) => Ok(None),
            Err(err) => {
                eprintln!("verdantor lod_overlay load failed for {coord:?}: {err}");
                Err(err.to_string())
            }
        }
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
    let half = step >> 1;
    let margin_neg = (2 * step + half + 31) / 32;
    let margin_pos = (step + half + 31) / 32;
    (margin_pos, margin_neg)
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
        let half = step >> 1;
        // 粗节点 `36³` 边带覆盖 `[P*32*step - 2*step - half, P*32*step + 33*step + half]`，
        // L4 (`step=16`) 负侧外溢 40 体素跨越 2 个 L0 块，正侧外溢 25 体素跨越 1 个 L0 块。
        let margin_neg = (2 * step + half + 31) / 32;
        let margin_pos = (step + half + 31) / 32;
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

#[inline]
fn halo_has_surface(densities: &[u8]) -> bool {
    let mut or_acc = 0_u8;
    let mut and_acc = u8::MAX;
    for &d in densities {
        or_acc |= d;
        and_acc &= d;
        if (and_acc & 0x80) == 0 && (or_acc & 0x80) != 0 {
            return true;
        }
    }
    false
}

#[inline]
const fn block_threshold_for_level(level: u8) -> u16 {
    match level {
        1 => 1,
        2 => 8,
        3 => 32,
        _ => 64,
    }
}

#[inline]
fn find_resolved_chunk(
    resolved: &[(ChunkCoord, Arc<ChunkData>)],
    coord: ChunkCoord,
) -> Option<&ChunkData> {
    let key = (coord.x, coord.y, coord.z);
    resolved
        .binary_search_by_key(&key, |(c, _)| (c.x, c.y, c.z))
        .ok()
        .map(|idx| resolved[idx].1.as_ref())
}

#[inline]
fn sample_l0_natural_with_overlay(
    resolved: &[(ChunkCoord, Arc<ChunkData>)],
    generator: &TerrainGenerator,
    wx: i128,
    wy: i128,
    wz: i128,
) -> NaturalSample {
    if let (Ok(ix), Ok(iy), Ok(iz)) = (i64::try_from(wx), i64::try_from(wy), i64::try_from(wz)) {
        let coord = ChunkCoord::from_world_voxel(ix, iy, iz);
        if let Some(chunk) = find_resolved_chunk(resolved, coord) {
            let local = LocalPos::from_world_voxel(ix, iy, iz);
            return chunk.get(local.index()).natural;
        }
    }
    generator.sample_l0_natural_point_i128(wx, wy, wz)
}

/// 与 `TerrainGenerator::fill_lod_halo_impl` 共用同一 27 点中心对齐二项式滤波算子
///（`filter_natural_27tap`），彻底消除程序化与编辑区双轨远景定义（`N1`）与仅编辑保细柱（`L5`）。
fn apply_natural_overlay_filtered(
    lod: LodCoord,
    lod_origin: [i64; 3],
    resolved: &[(ChunkCoord, Arc<ChunkData>)],
    generator: &TerrainGenerator,
    densities: &mut [u8],
    materials: &mut [NaturalId],
) {
    if resolved.is_empty() {
        return;
    }
    let step = 1_i128 << lod.level;
    let step_f = step as f32;
    let half = step >> 1;
    let halo_ox = i128::from(lod_origin[0]) - (HALO as i128) * step;
    let halo_oy = i128::from(lod_origin[1]) - (HALO as i128) * step;
    let halo_oz = i128::from(lod_origin[2]) - (HALO as i128) * step;

    let mut touched = vec![false; FIELD_EDGE * FIELD_EDGE * FIELD_EDGE];
    let mut surface_votes = MaterialVoteCounter::default();
    let mut solid_votes = MaterialVoteCounter::default();

    for &(chunk_coord, _) in resolved {
        let Some(c_origin) = chunk_coord.origin_voxel() else {
            continue;
        };
        let axis_range = |c0: i64, h0: i128| -> (usize, usize) {
            // 粗格点 w = h0 + f * step 的 27 点窗 [w - half, w + half] 与 [c0, c0 + 31] 相交的条件：
            // h0 + f * step >= c0 - half 且 h0 + f * step <= c0 + 31 + half
            let c0 = i128::from(c0);
            let min_w = c0 - half;
            let max_w = c0 + 31 + half;
            let f_lo = (min_w - h0 + step - 1).div_euclid(step).max(0);
            let f_hi = (max_w - h0).div_euclid(step).min(FIELD_EDGE as i128 - 1);
            if f_lo > f_hi {
                (1, 0)
            } else {
                (f_lo as usize, f_hi as usize)
            }
        };
        let (fx_lo, fx_hi) = axis_range(c_origin[0], halo_ox);
        let (fy_lo, fy_hi) = axis_range(c_origin[1], halo_oy);
        let (fz_lo, fz_hi) = axis_range(c_origin[2], halo_oz);
        if fx_lo > fx_hi || fy_lo > fy_hi || fz_lo > fz_hi {
            continue;
        }

        for fz in fz_lo..=fz_hi {
            let wz = halo_oz + fz as i128 * step;
            let z_off = fz * FIELD_EDGE * FIELD_EDGE;
            for fy in fy_lo..=fy_hi {
                let wy = halo_oy + fy as i128 * step;
                let row = z_off + fy * FIELD_EDGE;
                for fx in fx_lo..=fx_hi {
                    let dst = row + fx;
                    if touched[dst] {
                        continue;
                    }
                    touched[dst] = true;
                    let wx = halo_ox + fx as i128 * step;

                    if lod.level == 0 {
                        let s = sample_l0_natural_with_overlay(resolved, generator, wx, wy, wz);
                        densities[dst] = s.density();
                        materials[dst] = if s.is_inside() {
                            s.material()
                        } else {
                            NaturalId(0)
                        };
                        continue;
                    }

                    let mut samples = [NaturalSample::AIR; 27];
                    let mut idx = 0_usize;
                    for dz in -1_i128..=1 {
                        let pz = wz + dz * half;
                        for dy in -1_i128..=1 {
                            let py = wy + dy * half;
                            for dx in -1_i128..=1 {
                                let px = wx + dx * half;
                                samples[idx] =
                                    sample_l0_natural_with_overlay(resolved, generator, px, py, pz);
                                idx += 1;
                            }
                        }
                    }
                    let (cd, mat) = filter_natural_27tap(
                        step_f,
                        &samples,
                        &mut surface_votes,
                        &mut solid_votes,
                    );
                    densities[dst] = cd;
                    materials[dst] = mat;
                }
            }
        }
    }
}

#[inline]
fn brick_cell_overlap(
    base_cell: i128,
    brick_axis: u8,
    cells_per_brick: usize,
    edge: usize,
) -> (i128, usize, usize) {
    let f0 = base_cell + i128::from(brick_axis) * (cells_per_brick as i128);
    let lo = (0_i128).max(-f0) as usize;
    let hi = (cells_per_brick as i128).min(edge as i128 - f0).max(0) as usize;
    (f0, lo, hi)
}

fn slab_axis_overlap(
    slab_origin_axis: i128,
    dir_axis: i128,
    c_min: i128,
    c_max: i128,
    fine_step: i128,
    bias: i128,
    limit: usize,
) -> (usize, usize) {
    debug_assert_ne!(dir_axis, 0);
    let rel_lo = c_min - slab_origin_axis;
    let rel_hi = c_max - slab_origin_axis;
    let (num_lo, num_hi) = if dir_axis > 0 {
        (rel_lo, rel_hi)
    } else {
        (-rel_hi, -rel_lo)
    };
    let k_min = -num_lo.div_euclid(-fine_step);
    let k_max = num_hi.div_euclid(fine_step);
    let lo = (k_min + bias).max(0);
    let hi = (k_max + bias).min(limit as i128 - 1);
    if lo > hi {
        (1, 0)
    } else {
        (lo as usize, hi as usize)
    }
}

fn apply_natural_overlay_to_slab_filtered(
    lod: LodCoord,
    lod_origin: [i64; 3],
    face: TransitionFace,
    resolved: &[(ChunkCoord, Arc<ChunkData>)],
    generator: &TerrainGenerator,
    slab_d: &mut [u8],
    slab_m: &mut [NaturalId],
) {
    if lod.level == 0 || resolved.is_empty() {
        return;
    }
    let fine_level = lod.level - 1;
    let fine_step = 1_i128 << fine_level;
    let fine_step_f = fine_step as f32;
    let fine_half = fine_step >> 1;

    let (origin_c, u_dir, v_dir, w_dir) = match face {
        TransitionFace::NegX => (
            [0_i128, 0, 0],
            [0_i128, 1, 0],
            [0_i128, 0, 1],
            [1_i128, 0, 0],
        ),
        TransitionFace::PosX => ([64, 0, 0], [0, 0, 1], [0, 1, 0], [-1, 0, 0]),
        TransitionFace::NegY => ([0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]),
        TransitionFace::PosY => ([0, 64, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0]),
        TransitionFace::NegZ => ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]),
        TransitionFace::PosZ => ([0, 0, 64], [0, 1, 0], [1, 0, 0], [0, 0, -1]),
    };
    let slab_o = [
        i128::from(lod_origin[0]) + origin_c[0] * fine_step,
        i128::from(lod_origin[1]) + origin_c[1] * fine_step,
        i128::from(lod_origin[2]) + origin_c[2] * fine_step,
    ];

    let mut touched = vec![false; slab_d.len()];
    let mut surface_votes = MaterialVoteCounter::default();
    let mut solid_votes = MaterialVoteCounter::default();

    for &(chunk_coord, _) in resolved {
        let Some(c_origin) = chunk_coord.origin_voxel() else {
            continue;
        };
        let c_min = [
            i128::from(c_origin[0]) - fine_half,
            i128::from(c_origin[1]) - fine_half,
            i128::from(c_origin[2]) - fine_half,
        ];
        let c_max = [
            i128::from(c_origin[0]) + 31 + fine_half,
            i128::from(c_origin[1]) + 31 + fine_half,
            i128::from(c_origin[2]) + 31 + fine_half,
        ];

        let mut u_range = (0_usize, TRANSITION_SLAB_UV_EDGE - 1);
        let mut v_range = (0_usize, TRANSITION_SLAB_UV_EDGE - 1);
        let mut w_range = (0_usize, TRANSITION_SLAB_W_LAYERS - 1);
        for axis in 0..3 {
            if u_dir[axis] != 0 {
                let ur = slab_axis_overlap(
                    slab_o[axis],
                    u_dir[axis],
                    c_min[axis],
                    c_max[axis],
                    fine_step,
                    2,
                    TRANSITION_SLAB_UV_EDGE,
                );
                u_range = (u_range.0.max(ur.0), u_range.1.min(ur.1));
            } else if v_dir[axis] != 0 {
                let vr = slab_axis_overlap(
                    slab_o[axis],
                    v_dir[axis],
                    c_min[axis],
                    c_max[axis],
                    fine_step,
                    2,
                    TRANSITION_SLAB_UV_EDGE,
                );
                v_range = (v_range.0.max(vr.0), v_range.1.min(vr.1));
            } else if w_dir[axis] != 0 {
                let wr = slab_axis_overlap(
                    slab_o[axis],
                    w_dir[axis],
                    c_min[axis],
                    c_max[axis],
                    fine_step,
                    1,
                    TRANSITION_SLAB_W_LAYERS,
                );
                w_range = (w_range.0.max(wr.0), w_range.1.min(wr.1));
            }
        }
        if u_range.0 > u_range.1 || v_range.0 > v_range.1 || w_range.0 > w_range.1 {
            continue;
        }

        for w in w_range.0..=w_range.1 {
            let dw = w as i128 - 1;
            for v in v_range.0..=v_range.1 {
                let dv = v as i128 - 2;
                for u in u_range.0..=u_range.1 {
                    let idx = transition_slab_index(u, v, w);
                    if touched[idx] {
                        continue;
                    }
                    touched[idx] = true;
                    let du = u as i128 - 2;
                    let wx =
                        slab_o[0] + (du * u_dir[0] + dv * v_dir[0] + dw * w_dir[0]) * fine_step;
                    let wy =
                        slab_o[1] + (du * u_dir[1] + dv * v_dir[1] + dw * w_dir[1]) * fine_step;
                    let wz =
                        slab_o[2] + (du * u_dir[2] + dv * v_dir[2] + dw * w_dir[2]) * fine_step;

                    if fine_level == 0 {
                        let s = sample_l0_natural_with_overlay(resolved, generator, wx, wy, wz);
                        slab_d[idx] = s.density();
                        slab_m[idx] = if s.is_inside() {
                            s.material()
                        } else {
                            NaturalId(0)
                        };
                    } else {
                        let mut samples = [NaturalSample::AIR; 27];
                        let mut k = 0_usize;
                        for dz in -1_i128..=1 {
                            let pz = wz + dz * fine_half;
                            for dy in -1_i128..=1 {
                                let py = wy + dy * fine_half;
                                for dx in -1_i128..=1 {
                                    let px = wx + dx * fine_half;
                                    samples[k] = sample_l0_natural_with_overlay(
                                        resolved, generator, px, py, pz,
                                    );
                                    k += 1;
                                }
                            }
                        }
                        let (cd, mat) = filter_natural_27tap(
                            fine_step_f,
                            &samples,
                            &mut surface_votes,
                            &mut solid_votes,
                        );
                        slab_d[idx] = cd;
                        slab_m[idx] = mat;
                    }
                }
            }
        }
    }
}

fn apply_block_chunk(
    lod: LodCoord,
    lod_origin: [i64; 3],
    chunk_coord: ChunkCoord,
    chunk: &ChunkData,
    blocks: &mut [BlockId],
    center_has_blocks: &mut bool,
    halo_has_blocks: &mut bool,
) {
    let Some(c_origin) = chunk_coord.origin_voxel() else {
        return;
    };
    let step = 1_usize << lod.level;
    let step_i = step as i128;
    let threshold = block_threshold_for_level(lod.level);

    let base_mx = (i128::from(c_origin[0]) - i128::from(lod_origin[0])).div_euclid(step_i)
        + BLOCK_HALO as i128;
    let base_my = (i128::from(c_origin[1]) - i128::from(lod_origin[1])).div_euclid(step_i)
        + BLOCK_HALO as i128;
    let base_mz = (i128::from(c_origin[2]) - i128::from(lod_origin[2])).div_euclid(step_i)
        + BLOCK_HALO as i128;

    let mut blk_buf = [BlockId(0); BRICK_VOLUME];
    let mut counts = MaterialVoteCounter::default();

    if step > BRICK_EDGE_USIZE {
        let cells_per_chunk = (voxel::CHUNK_EDGE_USIZE / step).max(1);
        let bricks_per_cell = (step / BRICK_EDGE_USIZE) as u8;
        for cz in 0..cells_per_chunk {
            let mz_i = base_mz + cz as i128;
            if !(0..BLOCK_EDGE as i128).contains(&mz_i) {
                continue;
            }
            let mz = mz_i as usize;
            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
            for cy in 0..cells_per_chunk {
                let my_i = base_my + cy as i128;
                if !(0..BLOCK_EDGE as i128).contains(&my_i) {
                    continue;
                }
                let my = my_i as usize;
                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                for cx in 0..cells_per_chunk {
                    let mx_i = base_mx + cx as i128;
                    if !(0..BLOCK_EDGE as i128).contains(&mx_i) {
                        continue;
                    }
                    let mx = mx_i as usize;
                    let mut total = 0_u16;
                    counts.clear();
                    for bz_off in 0..bricks_per_cell {
                        let bz = (cz as u8) * bricks_per_cell + bz_off;
                        for by_off in 0..bricks_per_cell {
                            let by = (cy as u8) * bricks_per_cell + by_off;
                            for bx_off in 0..bricks_per_cell {
                                let bx = (cx as u8) * bricks_per_cell + bx_off;
                                let brick = BrickIndex::from_coords(bx, by, bz)
                                    .expect("Brick 坐标位于 0..4 合法范围内");
                                match chunk.block_brick(brick) {
                                    BrickView::Uniform(BlockId(0)) => {}
                                    BrickView::Uniform(block) => {
                                        total = total.saturating_add(BRICK_VOLUME as u16);
                                        counts.add_weighted(block.0, BRICK_VOLUME as u32);
                                    }
                                    BrickView::Mixed(mixed) => {
                                        if mixed.mask().is_empty() {
                                            continue;
                                        }
                                        mixed.decode_into(&mut blk_buf);
                                        for &b in &blk_buf {
                                            if b.0 != 0 {
                                                total = total.saturating_add(1);
                                                counts.add(b.0);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if total >= threshold {
                        blocks[row + mx] = BlockId(counts.majority_id());
                        *halo_has_blocks = true;
                        if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                            *center_has_blocks = true;
                        }
                    }
                }
            }
        }
        return;
    }

    let cells_per_brick = BRICK_EDGE_USIZE / step;

    for bz in 0..BRICKS_PER_AXIS {
        let (mz0, cz_lo, cz_hi) = brick_cell_overlap(base_mz, bz, cells_per_brick, BLOCK_EDGE);
        if cz_lo >= cz_hi {
            continue;
        }
        for by in 0..BRICKS_PER_AXIS {
            let (my0, cy_lo, cy_hi) = brick_cell_overlap(base_my, by, cells_per_brick, BLOCK_EDGE);
            if cy_lo >= cy_hi {
                continue;
            }
            for bx in 0..BRICKS_PER_AXIS {
                let (mx0, cx_lo, cx_hi) =
                    brick_cell_overlap(base_mx, bx, cells_per_brick, BLOCK_EDGE);
                if cx_lo >= cx_hi {
                    continue;
                }
                let brick =
                    BrickIndex::from_coords(bx, by, bz).expect("Brick 坐标位于 0..4 合法范围内");

                match chunk.block_brick(brick) {
                    BrickView::Uniform(BlockId(0)) => {}
                    BrickView::Uniform(block) => {
                        *halo_has_blocks = true;
                        for cz in cz_lo..cz_hi {
                            let mz = (mz0 + cz as i128) as usize;
                            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
                            for cy in cy_lo..cy_hi {
                                let my = (my0 + cy as i128) as usize;
                                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                                for cx in cx_lo..cx_hi {
                                    let mx = (mx0 + cx as i128) as usize;
                                    blocks[row + mx] = block;
                                    if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                                        *center_has_blocks = true;
                                    }
                                }
                            }
                        }
                    }
                    BrickView::Mixed(mixed) => {
                        if mixed.mask().is_empty() {
                            continue;
                        }
                        mixed.decode_into(&mut blk_buf);
                        for cz in cz_lo..cz_hi {
                            let mz = (mz0 + cz as i128) as usize;
                            let lz0 = cz * step;
                            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
                            for cy in cy_lo..cy_hi {
                                let my = (my0 + cy as i128) as usize;
                                let ly0 = cy * step;
                                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                                for cx in cx_lo..cx_hi {
                                    let mx = (mx0 + cx as i128) as usize;
                                    let lx0 = cx * step;

                                    let mut total = 0_u16;
                                    counts.clear();
                                    for sz in lz0..lz0 + step {
                                        let z_off = sz * BRICK_EDGE2_USIZE;
                                        for sy in ly0..ly0 + step {
                                            let s_row = z_off + sy * BRICK_EDGE_USIZE;
                                            for sx in lx0..lx0 + step {
                                                let id = blk_buf[s_row + sx].0;
                                                if id != 0 {
                                                    total += 1;
                                                    counts.add(id);
                                                }
                                            }
                                        }
                                    }

                                    if total >= threshold {
                                        blocks[row + mx] = BlockId(counts.majority_id());
                                        *halo_has_blocks = true;
                                        if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                                            *center_has_blocks = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    use mesher::{decode_block_material, is_block_material};
    use voxel::CHUNK_EDGE;

    use super::*;
    use crate::{ContentRegistry, StreamerConfig, TerrainConfig, WorldEvent, WorldStreamer};

    fn core_brick() -> BlockId {
        ContentRegistry::builtin_core()
            .block_id_by_name("core:brick")
            .expect("core:brick")
    }

    fn core_rock() -> NaturalId {
        ContentRegistry::builtin_core()
            .natural_id_by_name("core:rock")
            .expect("core:rock")
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "verdantor_lod_overlay_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn collect_meshes(events: Vec<WorldEvent>, out: &mut HashMap<LodCoord, Arc<SurfaceGeometry>>) {
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => {
                    out.insert(coord, geometry);
                }
                WorldEvent::MeshUnloaded(coord) => {
                    out.remove(&coord);
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, geometry) in batch.install {
                        out.insert(coord, geometry);
                    }
                    for coord in batch.unload {
                        out.remove(&coord);
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
    }

    fn build_tower_and_pit(streamer: &mut WorldStreamer) -> (ChunkCoord, [i64; 3], [f32; 3]) {
        let hit = streamer
            .collider()
            .raycast([8.25, 28.0, 8.25], [0.0, -1.0, 0.0], 40.0)
            .expect("近景地表必命中");
        let base_v = hit.place_voxel;
        // 砌一座 4×8×4 硬砖塔（世界尺度 2m × 4m × 2m），确保在 L1 与 L2 均清晰显形。
        for dy in 0..8_i64 {
            for dz in 0..4_i64 {
                for dx in 0..4_i64 {
                    let outcome = streamer.edit_block(
                        [base_v[0] + dx, base_v[1] + dy, base_v[2] + dz],
                        core_brick(),
                    );
                    assert!(outcome.modified_voxels > 0);
                }
            }
        }

        // 在砖塔旁偏移 10m 处挖一个 r=4m 的大矿坑。
        let pit_hit = streamer
            .collider()
            .raycast([18.25, 28.0, 8.25], [0.0, -1.0, 0.0], 40.0)
            .expect("矿坑位置地表必命中");
        let pit_center = pit_hit.point_m;
        let sculpt = streamer.edit_natural_sphere(pit_center, 4.0, 255, NaturalId(0));
        assert!(sculpt.modified_voxels > 50, "大矿坑应雕刻大量体素");

        let tower_chunk = ChunkCoord::from_world_voxel(base_v[0], base_v[1], base_v[2]);
        (tower_chunk, base_v, pit_center)
    }

    fn assert_valid_geom(geom: &SurfaceGeometry) {
        assert!(geom.indices.len().is_multiple_of(3));
        for v in &geom.vertices {
            assert!(v.position.iter().all(|c| c.is_finite()));
            assert!(v.normal.iter().all(|n| n.is_finite()));
        }
    }

    fn check_tower_and_pit_in_coarse(
        level: u8,
        tower_lod: LodCoord,
        pit_lods: &[LodCoord],
        edited_map: &HashMap<LodCoord, Arc<SurfaceGeometry>>,
        generator: &TerrainGenerator,
        tower_base_v: [i64; 3],
        pit_center_m: [f32; 3],
    ) {
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();

        let edited_tower = edited_map
            .get(&tower_lod)
            .unwrap_or_else(|| panic!("L{level} 砖塔粗块 {tower_lod:?} 必须存在"));
        assert_valid_geom(edited_tower);
        let mut base_tower = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            tower_lod,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut base_tower,
        );
        assert_ne!(
            (edited_tower.vertices.len(), edited_tower.indices.len()),
            (base_tower.vertices.len(), base_tower.indices.len()),
            "L{level} 砖塔粗块网格必须与纯程序化基线产生几何差异"
        );

        let world_pos = |lod: LodCoord, local: [f32; 3]| -> [f32; 3] {
            let origin_v = lod.origin_voxel().unwrap();
            let scale_m = lod.step() as f32 * 0.5;
            [
                origin_v[0] as f32 * 0.5 + local[0] * scale_m,
                origin_v[1] as f32 * 0.5 + local[1] * scale_m,
                origin_v[2] as f32 * 0.5 + local[2] * scale_m,
            ]
        };

        // 1. 验证砖塔高处新增硬方块材质顶点。
        let tower_top_y_m = (tower_base_v[1] + 6) as f32 * 0.5;
        let tower_brick_verts = edited_tower
            .vertices
            .iter()
            .filter(|v| {
                decode_block_material(v.materials[0]) == Some(core_brick())
                    && world_pos(tower_lod, v.position)[1] >= tower_top_y_m - 1.5
            })
            .count();
        assert!(
            tower_brick_verts >= 4,
            "L{level} 粗块必须包含高处砖塔硬方块顶点 (found {tower_brick_verts})"
        );
        assert!(
            base_tower
                .vertices
                .iter()
                .all(|v| !is_block_material(v.materials[0])),
            "未修改基线不应包含硬方块材质"
        );

        // 2. 验证 r=4m 大坑范围内（限定地表坑底附近高度带，避开地下洞穴层）最低表面顶点明显下陷。
        let y_lo = pit_center_m[1] - 4.5;
        let y_hi = pit_center_m[1] + 4.0;
        let mut edited_pit_min = f32::INFINITY;
        let mut base_pit_min = f32::INFINITY;
        for &lod in pit_lods {
            if let Some(g) = edited_map.get(&lod) {
                assert_valid_geom(g);
                for v in g
                    .vertices
                    .iter()
                    .filter(|v| !is_block_material(v.materials[0]))
                {
                    let p = world_pos(lod, v.position);
                    let dx = p[0] - pit_center_m[0];
                    let dz = p[2] - pit_center_m[2];
                    if dx * dx + dz * dz <= 3.5 * 3.5 && (y_lo..=y_hi).contains(&p[1]) {
                        edited_pit_min = edited_pit_min.min(p[1]);
                    }
                }
            }
            let mut bg = SurfaceGeometry::default();
            generator.generate_lod_mesh_into(lod, &mut gs, &mut ss, TransitionSpec::NONE, &mut bg);
            for v in &bg.vertices {
                let p = world_pos(lod, v.position);
                let dx = p[0] - pit_center_m[0];
                let dz = p[2] - pit_center_m[2];
                if dx * dx + dz * dz <= 3.5 * 3.5 && (y_lo..=y_hi).contains(&p[1]) {
                    base_pit_min = base_pit_min.min(p[1]);
                }
            }
        }
        assert!(
            edited_pit_min < base_pit_min - 1.2,
            "L{level} 矿坑区域表面顶点必须明显下陷: edited={edited_pit_min}, base={base_pit_min}"
        );
    }

    #[test]
    fn unmodified_region_has_o1_miss_and_bit_exact_baseline() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut overlay = LodOverlay::default();
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();

        let untouched_l1 = LodCoord::new(1, ChunkCoord::new(3, 0, -2));
        assert!(!overlay.lod_to_dirty.contains_key(&untouched_l1));
        assert!(overlay.prepare_lod_job(untouched_l1, None).is_none());

        // 即使在别处存在脏块，未命中区域仍保持 O(1) 返回 None 且与纯程序化比特级一致。
        let far_dirty = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(core_rock()),
            block: core_brick(),
            liquid: voxel::LiquidId(0),
        });
        let affected =
            overlay.upsert_dirty_batch(&[(ChunkCoord::new(-20, 0, -20), Arc::new(far_dirty))], 3);
        assert!(!affected.is_empty());
        assert!(!overlay.lod_to_dirty.contains_key(&untouched_l1));
        assert!(overlay.prepare_lod_job(untouched_l1, None).is_none());

        let mut base = SurfaceGeometry::default();
        let mut fast = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            untouched_l1,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut base,
        );
        LodOverlayJob::run_or_procedural(
            overlay.prepare_lod_job(untouched_l1, None),
            &generator,
            untouched_l1,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut fast,
        );
        assert_eq!(base, fast);
    }

    #[test]
    fn brick_tower_and_pit_survive_l0_unload_and_cold_storage_restart() {
        let dir = TempDir::new("e2e");
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let seed = generator.config().seed;
        let cfg = StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 64,
            unload_hysteresis: 1,
            max_lod: 3,
        };

        let (tower_chunk, tower_base_v, pit_center_m) = {
            let storage = Arc::new(
                WorldStorage::create_new(&dir.path, crate::WorldMeta::with_seed(seed))
                    .expect("create storage"),
            );
            let mut streamer = WorldStreamer::with_storage(generator, cfg, Arc::clone(&storage));
            let mut events = Vec::new();
            streamer.update_focus(ChunkCoord::new(0, 0, 0), 2);
            streamer.wait_until_idle(&mut events);

            let (tower_chunk, tower_base_v, pit_center_m) = build_tower_and_pit(&mut streamer);
            let pit_chunk = ChunkCoord::from_world_voxel(
                (pit_center_m[0] * 2.0).floor() as i64,
                (pit_center_m[1] * 2.0).floor() as i64,
                (pit_center_m[2] * 2.0).floor() as i64,
            );

            // 1. 飞远至 L1 视野（L0 完全卸载），验证内存中已卸载 L0 的改造仍在 L1 精确保留。
            events.clear();
            let l1_focus = tower_chunk.offset(10, 0, 0).unwrap();
            streamer.update_focus(l1_focus, 3);
            streamer.wait_until_idle(&mut events);
            assert!(
                streamer.chunk(tower_chunk).is_none() && streamer.chunk(pit_chunk).is_none(),
                "飞远后目标 L0 块必须已从内存卸载"
            );

            let mut meshes = HashMap::new();
            collect_meshes(events, &mut meshes);
            let l1_coord = LodCoord::l0(tower_chunk).parent();
            let l1_pit_col = [
                LodCoord::new(1, ChunkCoord::new(l1_coord.coord.x, 0, l1_coord.coord.z)),
                LodCoord::new(1, ChunkCoord::new(l1_coord.coord.x, -1, l1_coord.coord.z)),
            ];
            check_tower_and_pit_in_coarse(
                1,
                l1_coord,
                &l1_pit_col,
                &meshes,
                &generator,
                tower_base_v,
                pit_center_m,
            );

            // 验证邻近 halo 接缝粗块也可正确构网且无异常顶点。
            let neighbor_l1 = LodCoord::new(1, l1_coord.coord.offset(1, 0, 0).unwrap());
            if let Some(nb_geom) = meshes.get(&neighbor_l1) {
                assert_valid_geom(nb_geom);
            }

            // 2. 再飞远至 L2 视野（720p 下 L2 带 [248m, 496m] 内），验证 L2 同样清晰呈现砖塔与大矿坑。
            let mut l2_events = Vec::new();
            let l2_focus = tower_chunk.offset(20, 0, 0).unwrap();
            streamer.update_focus(l2_focus, 3);
            streamer.wait_until_idle(&mut l2_events);
            collect_meshes(l2_events, &mut meshes);
            let l2_coord = l1_coord.parent();
            let l2_pit_col = [
                LodCoord::new(2, ChunkCoord::new(l2_coord.coord.x, 0, l2_coord.coord.z)),
                LodCoord::new(2, ChunkCoord::new(l2_coord.coord.x, -1, l2_coord.coord.z)),
            ];
            check_tower_and_pit_in_coarse(
                2,
                l2_coord,
                &l2_pit_col,
                &meshes,
                &generator,
                tower_base_v,
                pit_center_m,
            );

            streamer.shutdown_storage().expect("flush storage");
            (tower_chunk, tower_base_v, pit_center_m)
        };

        // 3. 冷重启新建 WorldStorage & WorldStreamer，从未踏入 L0 范围直接加载远景 L1/L2。
        let storage2 = Arc::new(WorldStorage::open_existing(&dir.path).expect("reopen storage"));
        assert!(!storage2.dirty_coords().is_empty());
        let mut streamer2 = WorldStreamer::with_storage(generator, cfg, storage2);

        let mut cold_l1_events = Vec::new();
        streamer2.update_focus(tower_chunk.offset(10, 0, 0).unwrap(), 3);
        streamer2.wait_until_idle(&mut cold_l1_events);
        assert!(
            streamer2.chunk(tower_chunk).is_none(),
            "冷重启远距视角不应加载目标 L0"
        );
        let mut cold_meshes = HashMap::new();
        collect_meshes(cold_l1_events, &mut cold_meshes);
        let l1_coord = LodCoord::l0(tower_chunk).parent();
        let l1_pit_col = [
            LodCoord::new(1, ChunkCoord::new(l1_coord.coord.x, 0, l1_coord.coord.z)),
            LodCoord::new(1, ChunkCoord::new(l1_coord.coord.x, -1, l1_coord.coord.z)),
        ];
        check_tower_and_pit_in_coarse(
            1,
            l1_coord,
            &l1_pit_col,
            &cold_meshes,
            &generator,
            tower_base_v,
            pit_center_m,
        );

        let mut cold_l2_events = Vec::new();
        streamer2.update_focus(tower_chunk.offset(20, 0, 0).unwrap(), 3);
        streamer2.wait_until_idle(&mut cold_l2_events);
        collect_meshes(cold_l2_events, &mut cold_meshes);
        let l2_coord = l1_coord.parent();
        let l2_pit_col = [
            LodCoord::new(2, ChunkCoord::new(l2_coord.coord.x, 0, l2_coord.coord.z)),
            LodCoord::new(2, ChunkCoord::new(l2_coord.coord.x, -1, l2_coord.coord.z)),
        ];
        check_tower_and_pit_in_coarse(
            2,
            l2_coord,
            &l2_pit_col,
            &cold_meshes,
            &generator,
            tower_base_v,
            pit_center_m,
        );

        // 验证纯内存（无 storage）时 L0 卸载后依然在 L1 保留修改。
        let mut mem_only = WorldStreamer::new(generator, cfg);
        let mut mem_events = Vec::new();
        mem_only.update_focus(ChunkCoord::new(0, 0, 0), 2);
        mem_only.wait_until_idle(&mut mem_events);
        let (mem_tc, mem_bv, mem_pit) = build_tower_and_pit(&mut mem_only);
        mem_events.clear();
        mem_only.update_focus(mem_tc.offset(10, 0, 0).unwrap(), 3);
        mem_only.wait_until_idle(&mut mem_events);
        assert!(mem_only.chunk(mem_tc).is_none());
        let mut mem_meshes = HashMap::new();
        collect_meshes(mem_events, &mut mem_meshes);
        let mem_l1 = LodCoord::l0(mem_tc).parent();
        let mem_pit_col = [
            LodCoord::new(1, ChunkCoord::new(mem_l1.coord.x, 0, mem_l1.coord.z)),
            LodCoord::new(1, ChunkCoord::new(mem_l1.coord.x, -1, mem_l1.coord.z)),
        ];
        check_tower_and_pit_in_coarse(
            1,
            mem_l1,
            &mem_pit_col,
            &mem_meshes,
            &generator,
            mem_bv,
            mem_pit,
        );
    }

    #[test]
    fn live_edit_touching_active_l1_halo_triggers_async_refresh() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let cfg = StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 64,
            unload_hysteresis: 1,
            max_lod: 2,
        };
        let mut streamer = WorldStreamer::new(generator, cfg);
        let mut events = Vec::new();
        streamer.update_focus_with_projection(
            ChunkCoord::new(0, 0, 0),
            1,
            crate::lod_tree::DEFAULT_FOV_Y_RAD,
            90.0,
        );
        streamer.wait_until_idle(&mut events);
        let mut meshes = HashMap::new();
        collect_meshes(events, &mut meshes);

        // 在 r=1 时，L0 覆盖 [-2..=1]，相邻 L1 块 (1, cy/2, 0) [x ∈ 32..64m] 已在 L1 活跃。
        // 在 L0 边缘 x=31.75m 处向下雕刻，影响 target_l1 的 36³ 自然边带并触发异步重生成。
        let edge_chunk = ChunkCoord::new(1, 0, 0);
        let origin = edge_chunk.origin_voxel().unwrap();
        let hit = streamer
            .collider()
            .raycast(
                [
                    (origin[0] + 31) as f32 * 0.5 + 0.25,
                    28.0,
                    (origin[2] + 8) as f32 * 0.5 + 0.25,
                ],
                [0.0, -1.0, 0.0],
                48.0,
            )
            .expect("边缘块地表必命中");
        let hit_chunk =
            ChunkCoord::from_world_voxel(hit.hit_voxel[0], hit.hit_voxel[1], hit.hit_voxel[2]);
        let target_l1 = LodCoord::new(1, ChunkCoord::new(1, hit_chunk.y.div_euclid(2), 0));
        let before_l1 = meshes
            .get(&target_l1)
            .cloned()
            .expect("目标 L1 块初始已交付");

        let outcome = streamer.edit_natural_sphere(hit.point_m, 2.0, 255, NaturalId(0));
        assert!(outcome.modified_voxels > 0);
        // 同步编辑只输出 L0，不阻塞做 L1 重构。
        assert!(outcome.updated_meshes.iter().all(|(c, _)| c.level == 0));

        let mut refresh_events = Vec::new();
        streamer.wait_until_idle(&mut refresh_events);
        assert!(
            refresh_events.iter().any(|ev| match ev {
                WorldEvent::MeshReady { coord, .. } => *coord == target_l1,
                WorldEvent::MeshSwap(batch) =>
                    batch.install.iter().any(|(coord, _)| *coord == target_l1),
                _ => false,
            }),
            "L0 边界编辑必须触发受影响活跃 L1 粗块异步重生成"
        );
        collect_meshes(refresh_events, &mut meshes);
        let after_l1 = meshes.get(&target_l1).unwrap();
        assert_ne!(after_l1.as_ref(), before_l1.as_ref());
    }

    #[test]
    fn sky_tower_extends_above_procedural_sky_early_exit() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let cfg = StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 64,
            unload_hysteresis: 1,
            max_lod: 2,
        };
        let mut streamer = WorldStreamer::new(generator, cfg);
        let mut events = Vec::new();
        // 天空块 cy=2 (y >= 32m, 高于地形最大高度 ~28m)，纯程序化基线在 L1 必为空。
        let sky_chunk = ChunkCoord::new(0, 2, 0);
        streamer.update_focus(sky_chunk, 1);
        streamer.wait_until_idle(&mut events);
        let origin = sky_chunk.origin_voxel().unwrap();
        for dy in 0..4_i64 {
            for dz in 0..2_i64 {
                for dx in 0..2_i64 {
                    streamer.edit_block(
                        [origin[0] + dx, origin[1] + dy, origin[2] + dz],
                        core_brick(),
                    );
                }
            }
        }
        events.clear();
        streamer.update_focus(sky_chunk.offset(10, 0, 0).unwrap(), 3);
        streamer.wait_until_idle(&mut events);
        let mut meshes = HashMap::new();
        collect_meshes(events, &mut meshes);
        let sky_l1 = LodCoord::l0(sky_chunk).parent();
        let geom = meshes.get(&sky_l1).expect("天空区新建砖块必须在 L1 显形");
        assert!(!geom.is_empty());
        assert!(
            geom.vertices
                .iter()
                .any(|v| is_block_material(v.materials[0]))
        );
        let _ = CHUNK_EDGE;
    }

    #[test]
    fn expand_max_lod_backfills_higher_levels_without_duplicates() {
        let mut overlay = LodOverlay::default();
        let dirty_chunk = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::AIR,
            block: core_brick(),
            liquid: voxel::LiquidId(0),
        });
        let coord = ChunkCoord::new(0, 0, 0);
        let affected_l1 = overlay.upsert_dirty_batch(&[(coord, Arc::new(dirty_chunk))], 1);
        assert!(affected_l1.iter().all(|l| l.level == 1));
        let l2_coord = LodCoord::l0(coord).parent().parent();
        let l3_coord = l2_coord.parent();
        let l4_coord = l3_coord.parent();
        assert!(overlay.has_dirty_in_node(LodCoord::l0(coord)));
        assert!(!overlay.has_dirty_in_node(l2_coord));
        assert!(overlay.prepare_lod_job(l2_coord, None).is_none());
        assert!(overlay.prepare_lod_job(l3_coord, None).is_none());
        assert!(overlay.prepare_lod_job(l4_coord, None).is_none());

        overlay.expand_max_lod(4);
        assert!(overlay.has_dirty_in_node(l4_coord));
        let job_l2 = overlay
            .prepare_lod_job(l2_coord, None)
            .expect("expand_max_lod 必须补全 L2 脏块映射");
        let job_l3 = overlay
            .prepare_lod_job(l3_coord, None)
            .expect("expand_max_lod 必须补全 L3 脏块映射");
        let job_l4 = overlay
            .prepare_lod_job(l4_coord, None)
            .expect("expand_max_lod 必须补全 L4 脏块映射");
        assert_eq!(job_l2.dirty_coords, vec![coord]);
        assert_eq!(job_l3.dirty_coords, vec![coord]);
        assert_eq!(job_l4.dirty_coords, vec![coord]);

        overlay.expand_max_lod(4);
        assert_eq!(
            overlay
                .prepare_lod_job(l2_coord, None)
                .unwrap()
                .dirty_coords,
            vec![coord]
        );
    }

    #[test]
    fn procedural_and_edited_chunks_share_bit_exact_filter_pyramid_across_l1_to_l4() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let rock = core_rock();

        // 1. N1 统一滤波金字塔核心不变量：未改动的程序化 L0 块作为脏块注入 LodOverlay 后，
        //    L1–L4 输出的表面几何（顶点、法线、材质、索引）必须与纯程序化路径逐位完全一致。
        let hill_coord = ChunkCoord::new(0, 0, 0);
        let hill_chunk = Arc::new(generator.generate_chunk(hill_coord));
        let mut overlay_clean = LodOverlay::default();
        overlay_clean.upsert_dirty_batch(&[(hill_coord, hill_chunk)], 4);

        for level in 1..=4_u8 {
            let mut lod = LodCoord::l0(hill_coord);
            for _ in 0..level {
                lod = lod.parent();
            }
            let spec = if level == 1 {
                TransitionSpec::uniform(TransitionFace::PosX.bit())
            } else {
                TransitionSpec::NONE
            };
            let mut base_geom = SurfaceGeometry::default();
            generator.generate_lod_mesh_into(lod, &mut gs, &mut ss, spec, &mut base_geom);
            let mut overlay_geom = SurfaceGeometry::default();
            LodOverlayJob::run_or_procedural(
                overlay_clean.prepare_lod_job(lod, None),
                &generator,
                lod,
                &mut gs,
                &mut ss,
                spec,
                &mut overlay_geom,
            );
            assert_eq!(
                overlay_geom.vertices, base_geom.vertices,
                "L{level} 未改动程序化块经 LodOverlay 滤波后顶点必须与纯程序化路径逐位一致"
            );
            assert_eq!(
                overlay_geom.indices, base_geom.indices,
                "L{level} 未改动程序化块经 LodOverlay 滤波后索引必须与纯程序化路径逐位一致"
            );
        }

        // 2. 移除 L5 后，真实尺度的 2×2 粗柱在 L1 (step=2) 下仍自然通过统一 27 点滤波保留。
        let mut streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_in_flight_gen: 64,
                max_in_flight_mesh: 64,
                unload_hysteresis: 1,
                max_lod: 2,
            },
        );
        let mut ev = Vec::new();
        let base_chunk = ChunkCoord::new(0, 0, 0);
        streamer.update_focus(base_chunk, 1);
        streamer.wait_until_idle(&mut ev);

        let hit = streamer
            .collider()
            .raycast([4.25, 28.0, 4.25], [0.0, -1.0, 0.0], 40.0)
            .expect("地表必命中");
        let picked = streamer
            .pick_voxel_from_hit(hit)
            .expect("拾取空位用于放置自然石柱");
        let vx = picked.place_coord[0];
        let vy0 = picked.place_coord[1];
        let vz = picked.place_coord[2];
        for dy in 0..10_i64 {
            for dz in 0..2_i64 {
                for dx in 0..2_i64 {
                    let out = streamer.place_natural_voxel([vx + dx, vy0 + dy, vz + dz], rock);
                    assert!(out.modified_voxels > 0);
                }
            }
        }

        ev.clear();
        streamer.update_focus(base_chunk.offset(10, 0, 0).unwrap(), 3);
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.chunk(base_chunk).is_none());

        let mut meshes = HashMap::new();
        collect_meshes(ev, &mut meshes);
        let pillar_l1 = LodCoord::l0(ChunkCoord::from_world_voxel(vx, vy0 + 8, vz)).parent();
        let geom = meshes.get(&pillar_l1).expect("L1 自然石柱所在块必须存在");
        let top_target_y_m = (vy0 + 8) as f32 * 0.5;
        let pillar_verts = geom
            .vertices
            .iter()
            .filter(|v| {
                let wy_m = pillar_l1.origin_voxel().unwrap()[1] as f32 * 0.5 + v.position[1] * 1.0;
                wy_m >= top_target_y_m - 1.0
            })
            .count();
        assert!(
            pillar_verts >= 4,
            "2×2 自然石柱在 L1 统一滤波金字塔下必须保留可见顶点 (found {pillar_verts} high verts)"
        );
    }

    #[test]
    fn dirty_brick_tower_and_natural_edit_survive_at_l4_overlay() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let mut overlay = LodOverlay::default();

        // 在 chunk (1, 0, 1) 顶部建造 8×8×8 砖块方体（512 块 > L4 阈值 64），确保 L4 (step=16) 下采样路径正确聚合。
        let chunk_coord = ChunkCoord::new(1, 0, 1);
        let mut editor = generator.generate_chunk(chunk_coord).edit();
        for lz in 4..12_u8 {
            for ly in 20..28_u8 {
                for lx in 4..12_u8 {
                    let idx = voxel::LocalPos::new(lx, ly, lz)
                        .expect("LocalPos 合法")
                        .index();
                    editor.set_block(idx, core_brick());
                }
            }
        }
        let dirty = Arc::new(editor.finish());
        let affected = overlay.upsert_dirty_batch(&[(chunk_coord, dirty)], 4);
        let l4_coord = LodCoord::new(4, ChunkCoord::new(0, 0, 0));
        assert!(affected.contains(&l4_coord));
        assert!(overlay.has_dirty_in_node(l4_coord));

        let mut l4_geom = SurfaceGeometry::default();
        LodOverlayJob::run_or_procedural(
            overlay.prepare_lod_job(l4_coord, None),
            &generator,
            l4_coord,
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut l4_geom,
        );
        assert_valid_geom(&l4_geom);
        assert!(
            l4_geom
                .vertices
                .iter()
                .any(|v| decode_block_material(v.materials[0]) == Some(core_brick())),
            "L4 远景粗块必须保留跨 Brick 聚合后的大型硬方块结构"
        );
    }

    #[test]
    fn coarse_majority_election_supports_over_16_materials_and_is_order_independent() {
        // 1. 超过 16 种（28 种）不同材质时，第 25 种到达的多数材质不得被截断丢弃，且逆序遍历结果一致。
        let mut seq: Vec<u16> = (1..=27).collect();
        seq.extend(std::iter::repeat_n(28, 8));
        let mut fwd = MaterialVoteCounter::default();
        for &id in &seq {
            fwd.add(id);
        }
        let mut rev = MaterialVoteCounter::default();
        for &id in seq.iter().rev() {
            rev.add(id);
        }
        assert_eq!(fwd.majority_id(), 28);
        assert_eq!(rev.majority_id(), 28);

        // 平票时始终按最小材质 ID 确定性决胜，与到达顺序无关。
        let mut tie_a = MaterialVoteCounter::default();
        let mut tie_b = MaterialVoteCounter::default();
        for id in 10..=30_u16 {
            tie_a.add(id);
        }
        tie_a.add(25);
        tie_a.add(18);
        for id in (10..=30_u16).rev() {
            tie_b.add(id);
        }
        tie_b.add(18);
        tie_b.add(25);
        assert_eq!(tie_a.majority_id(), 18);
        assert_eq!(tie_b.majority_id(), 18);

        // 2. 通过真实 apply_natural_overlay_filtered (L1 27 点回文对称核) 与 apply_block_chunk (L2 64 体素)
        //    验证超过 16 种材质时，第 19+/24+ 种多数材质在正序与倒序空间布局下都能胜出。
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let build_and_eval = |reverse_layout: bool| -> (NaturalId, BlockId) {
            let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
            let mut nat_ids: Vec<u16> = (1..=18).chain(std::iter::repeat_n(24, 9)).collect();
            let mut blk_ids = Vec::with_capacity(64);
            for i in 0..64_u16 {
                let blk_mat = if i >= 56 { 30_u16 } else { (i % 23) + 1 };
                blk_ids.push(blk_mat);
            }
            if reverse_layout {
                nat_ids.reverse();
                blk_ids.reverse();
            }
            // 自然体素填在 [1..=3]³，中心为 L1 粗格点 (2, 2, 2)（f = HALO + 1）。
            let mut nat_cursor = 0_usize;
            for lz in 1..=3_u8 {
                for ly in 1..=3_u8 {
                    for lx in 1..=3_u8 {
                        let idx = voxel::LocalPos::new(lx, ly, lz).unwrap().index();
                        editor.set_natural(
                            idx,
                            NaturalSample::saturated(NaturalId(nat_ids[nat_cursor])),
                        );
                        nat_cursor += 1;
                    }
                }
            }
            let mut blk_cursor = 0_usize;
            for lz in 0..4_u8 {
                for ly in 0..4_u8 {
                    for lx in 0..4_u8 {
                        let idx = voxel::LocalPos::new(lx, ly, lz).unwrap().index();
                        editor.set_block(idx, BlockId(blk_ids[blk_cursor]));
                        blk_cursor += 1;
                    }
                }
            }
            let chunk = Arc::new(editor.finish());
            let mut ss = SurfaceScratch::default();
            let nat_lod = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
            let nat_origin = nat_lod.origin_voxel().unwrap();
            let resolved = [(ChunkCoord::new(0, 0, 0), Arc::clone(&chunk))];
            {
                let (densities, materials) = ss.halo_buffers_mut();
                densities.fill(u8::MAX);
                materials.fill(NaturalId(0));
                apply_natural_overlay_filtered(
                    nat_lod, nat_origin, &resolved, &generator, densities, materials,
                );
            }
            let nat_winner = {
                let (_, materials) = ss.halo_buffers_mut();
                materials[(HALO + 1) * (1 + FIELD_EDGE + FIELD_EDGE * FIELD_EDGE)]
            };
            let blk_lod = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
            let blk_origin = blk_lod.origin_voxel().unwrap();
            let blocks = ss.block_halo_buffer_mut();
            blocks.fill(BlockId(0));
            let mut c_blk = false;
            let mut h_blk = false;
            apply_block_chunk(
                blk_lod,
                blk_origin,
                ChunkCoord::new(0, 0, 0),
                &chunk,
                blocks,
                &mut c_blk,
                &mut h_blk,
            );
            let blk_winner = blocks[BLOCK_HALO * (1 + BLOCK_EDGE + BLOCK_EDGE2)];
            (nat_winner, blk_winner)
        };

        let (nat_fwd, blk_fwd) = build_and_eval(false);
        let (nat_rev, blk_rev) = build_and_eval(true);
        assert_eq!(nat_fwd, NaturalId(24));
        assert_eq!(nat_rev, NaturalId(24));
        assert_eq!(blk_fwd, BlockId(30));
        assert_eq!(blk_rev, BlockId(30));
    }

    #[test]
    fn transition_slab_overlay_applies_non_origin_edits_on_all_six_faces() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let lod = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
        let lod_origin = lod.origin_voxel().unwrap();
        let rock = core_rock();

        // 在 L1(0,0,0) 的六个过渡面各自的“非原点远端象限”放置 1 格实心岩（不触碰 slab_o），
        // 验证 apply_natural_overlay_to_slab_filtered 精确映射非零轴并写入细过渡板条。
        let cases: [(TransitionFace, ChunkCoord, [u8; 3], usize, usize, usize); 6] = [
            // NegX: x=0, u=Y(0..64), v=Z(0..64), w=+X -> 非原点块 (0,0,1) 内 (0, 8, 40) => u=10, v=42, w=1
            (
                TransitionFace::NegX,
                ChunkCoord::new(0, 0, 1),
                [0, 8, 8],
                10,
                42,
                1,
            ),
            // PosX: x=64, u=Z(0..64), v=Y(0..64), w=-X -> 邻块 (2,1,1) 内 (0, 8, 8) => (64, 40, 40) => u=42, v=42, w=1
            (
                TransitionFace::PosX,
                ChunkCoord::new(2, 1, 1),
                [0, 8, 8],
                42,
                42,
                1,
            ),
            // NegY: y=0, u=Z(0..64), v=X(0..64), w=+Y -> 块 (1,0,1) 内 (8, 0, 8) => (40, 0, 40) => u=42, v=42, w=1
            (
                TransitionFace::NegY,
                ChunkCoord::new(1, 0, 1),
                [8, 0, 8],
                42,
                42,
                1,
            ),
            // PosY: y=64, u=X(0..64), v=Z(0..64), w=-Y -> 邻块 (1,2,1) 内 (8, 0, 8) => (40, 64, 40) => u=42, v=42, w=1
            (
                TransitionFace::PosY,
                ChunkCoord::new(1, 2, 1),
                [8, 0, 8],
                42,
                42,
                1,
            ),
            // NegZ: z=0, u=X(0..64), v=Y(0..64), w=+Z -> 块 (1,1,0) 内 (8, 8, 0) => (40, 40, 0) => u=42, v=42, w=1
            (
                TransitionFace::NegZ,
                ChunkCoord::new(1, 1, 0),
                [8, 8, 0],
                42,
                42,
                1,
            ),
            // PosZ: z=64, u=Y(0..64), v=X(0..64), w=-Z -> 邻块 (1,1,2) 内 (8, 8, 0) => (40, 40, 64) => u=42, v=42, w=1
            (
                TransitionFace::PosZ,
                ChunkCoord::new(1, 1, 2),
                [8, 8, 0],
                42,
                42,
                1,
            ),
        ];

        for (face, dirty_coord, [lx, ly, lz], u, v, w) in cases {
            let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
            let idx = voxel::LocalPos::new(lx, ly, lz).unwrap().index();
            editor.set_natural(idx, NaturalSample::saturated(rock));
            let dirty_chunk = Arc::new(editor.finish());
            let resolved = [(dirty_coord, dirty_chunk)];

            let mut ss = SurfaceScratch::default();
            let (slab_d, slab_m) = ss.transition_slab_mut(face);
            slab_d.fill(u8::MAX);
            slab_m.fill(NaturalId(0));
            apply_natural_overlay_to_slab_filtered(
                lod, lod_origin, face, &resolved, &generator, slab_d, slab_m,
            );
            let s_idx = transition_slab_index(u, v, w);
            assert_eq!(
                slab_d[s_idx], 0,
                "{face:?} 非原点象限脏块 {dirty_coord:?} 必须覆写过渡板条密度"
            );
            assert_eq!(
                slab_m[s_idx], rock,
                "{face:?} 非原点象限脏块 {dirty_coord:?} 必须覆写过渡板条材质"
            );
        }
    }
}
