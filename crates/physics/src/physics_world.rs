//! 独立近身 L0 物理派生核：按需从只读体素源提取 3×3×3 邻域并构建私有 `WorldCollider` 缓存。
//!
//! 本模块仅依赖 `voxel` 与 `mesher`，不持有渲染缓存、`LodTree`、线程调度器或持久化后端。

use std::{
    collections::{HashMap, HashSet},
    io,
    sync::Arc,
};

use mesher::{ChunkNeighborhood, SurfaceGeometry, SurfaceScratch};
use voxel::{BlockId, ChunkCoord, ChunkData, RegionClass};

use crate::collision::{
    RaycastHit, WorldCollider, aabb_overhang_chunk_bounds, collect_ray_overhang_chunks,
    normalize_ray,
};

/// `prepare_walk_aabb` 淘汰远旧碰撞体时在查询区块包围盒外侧保留的滞后余量（区块数）。
pub const DEFAULT_RETENTION_PAD_CHUNKS: i64 = 2;

/// 物理派生核按需读取权威 L0 体素数据与表面输入版本号的极薄只读契约。
pub trait PhysicsVoxelSource {
    /// 对单个 32³ L0 区块执行保守单态/固体表面分类（需计入 3×3×3 邻域内的活跃固体表面编辑）。
    fn classify_l0(&self, coord: ChunkCoord) -> RegionClass;

    /// 返回指定 L0 区块的最新固体表面输入版本号（未修改基线块为 `0`，影响固体表面的修改须单调递增）。
    fn chunk_surface_rev(&self, coord: ChunkCoord) -> u64;

    /// 只读获取指定 L0 区块的不可变体素快照（冷盘读取失败必须显式返回 `Err`）。
    fn sample_chunk(&self, coord: ChunkCoord) -> io::Result<Arc<ChunkData>>;
}

/// 独立管理近身 L0 碰撞体缓存、按版本号失效与按需构网的物理派生世界。
pub struct PhysicsWorld {
    collider: WorldCollider,
    /// 已缓存非空碰撞体的区块及其构建时的 `surface_input_rev`。
    cached_revs: HashMap<ChunkCoord, u64>,
    /// 已确认无固体表面的区块（`AlwaysAir`/`AlwaysWater` 或构网结果为空）及其 `surface_input_rev`。
    cached_empty: HashMap<ChunkCoord, u64>,
    /// 跨区块复用的私有构网工作缓冲。
    scratch: SurfaceScratch,
    /// 淘汰远旧碰撞体时在移动 AABB 覆盖区块外保留的滞后圈数。
    retention_pad_chunks: i64,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    /// 创建空的近身物理派生世界（使用 [`DEFAULT_RETENTION_PAD_CHUNKS`] 淘汰滞后余量）。
    #[must_use]
    pub fn new() -> Self {
        Self {
            collider: WorldCollider::new(),
            cached_revs: HashMap::new(),
            cached_empty: HashMap::new(),
            scratch: SurfaceScratch::default(),
            retention_pad_chunks: DEFAULT_RETENTION_PAD_CHUNKS,
        }
    }

    /// 配置 `prepare_walk_aabb` 保留远旧碰撞体的滞后余量（负值钳制为 `0`）。
    #[must_use]
    pub const fn with_retention_pad_chunks(mut self, pad_chunks: i64) -> Self {
        self.retention_pad_chunks = if pad_chunks < 0 { 0 } else { pad_chunks };
        self
    }

    /// 确保单个 L0 区块的碰撞体与 `source` 当前 `chunk_surface_rev` 同步。
    ///
    /// - 若该版本已缓存（非空或空），直接 `O(1)` 命中并返回 `Ok(false)`；
    /// - 若 `classify_l0` 返回 `AlwaysAir` 或 `AlwaysWater`，清除旧碰撞体并记空；
    /// - 否则从 `source` 采样 3×3×3 邻域并调用 `mesher::extract_surface_into` 重建碰撞体；
    /// - 任意邻块读取失败时直接返回 `Err`，不篡改旧缓存状态。
    ///
    /// 当本次调用实际刷新或重建了缓存条目时返回 `Ok(true)`。
    pub fn ensure_chunk(
        &mut self,
        coord: ChunkCoord,
        source: &dyn PhysicsVoxelSource,
    ) -> io::Result<bool> {
        let rev = source.chunk_surface_rev(coord);
        if self.cached_revs.get(&coord) == Some(&rev) {
            return Ok(false);
        }
        if self.cached_empty.get(&coord) == Some(&rev) {
            return Ok(false);
        }

        if matches!(
            source.classify_l0(coord),
            RegionClass::AlwaysAir | RegionClass::AlwaysWater
        ) {
            self.collider.remove_geometry(coord);
            self.cached_revs.remove(&coord);
            self.cached_empty.insert(coord, rev);
            return Ok(true);
        }

        let slots = sample_neighborhood_slots(coord, source)?;
        if is_guaranteed_empty_l0(&slots) {
            self.collider.remove_geometry(coord);
            self.cached_revs.remove(&coord);
            self.cached_empty.insert(coord, rev);
            return Ok(true);
        }

        let mut geometry = SurfaceGeometry::default();
        let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| slots[i].as_deref());
        let mut nb = ChunkNeighborhood::from_grid(refs).expect("中心 L0 区块槽位已由采样保证非空");
        if let Some((natural, _)) = nb.center().solid_uniform_value() {
            nb = nb.with_missing_default(natural);
        }
        mesher::extract_surface_into(&nb, &mut self.scratch, &mut geometry);

        if geometry.is_empty() {
            self.collider.remove_geometry(coord);
            self.cached_revs.remove(&coord);
            self.cached_empty.insert(coord, rev);
        } else {
            self.collider.upsert(coord, Arc::new(geometry));
            self.cached_empty.remove(&coord);
            self.cached_revs.insert(coord, rev);
        }
        Ok(true)
    }

    /// 确保给定世界空间扫掠包围盒（含跨块悬挑余量）覆盖的全部 L0 区块碰撞体最新就绪，
    /// 并自动淘汰超出保留余量的远旧缓存条目以界定内存上界。
    pub fn prepare_walk_aabb(
        &mut self,
        aabb_min: [f32; 3],
        aabb_max: [f32; 3],
        source: &dyn PhysicsVoxelSource,
    ) -> io::Result<()> {
        if !aabb_min
            .iter()
            .chain(aabb_max.iter())
            .all(|v| v.is_finite())
        {
            return Ok(());
        }
        let lo_m = [
            aabb_min[0].min(aabb_max[0]),
            aabb_min[1].min(aabb_max[1]),
            aabb_min[2].min(aabb_max[2]),
        ];
        let hi_m = [
            aabb_min[0].max(aabb_max[0]),
            aabb_min[1].max(aabb_max[1]),
            aabb_min[2].max(aabb_max[2]),
        ];
        let (min_c, max_c) = aabb_overhang_chunk_bounds(lo_m, hi_m);

        for cz in min_c[2]..=max_c[2] {
            for cy in min_c[1]..=max_c[1] {
                for cx in min_c[0]..=max_c[0] {
                    self.ensure_chunk(ChunkCoord::new(cx, cy, cz), source)?;
                }
            }
        }

        self.evict_outside(min_c, max_c);
        Ok(())
    }

    /// 沿射线按由近到远顺序按需刷新可能含表面的 L0 区块碰撞体并执行精确求交。
    ///
    /// 纯空气/纯水区块直接跳过，首个命中距离之后未进入的远端区块不再采样或构网。
    pub fn raycast_aim(
        &mut self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        source: &dyn PhysicsVoxelSource,
    ) -> io::Result<Option<RaycastHit>> {
        let Some((norm_dir, inv_dir)) = normalize_ray(origin, dir, max_dist) else {
            return Ok(None);
        };

        let candidates = collect_ray_overhang_chunks(origin, norm_dir, inv_dir, max_dist);
        let mut best_hit: Option<RaycastHit> = None;
        let mut limit_dist = max_dist;

        for (t_enter_m, coord) in candidates {
            if t_enter_m > limit_dist {
                break;
            }
            if let Some(hit) = best_hit
                && t_enter_m > hit.distance
            {
                break;
            }

            self.ensure_chunk(coord, source)?;

            if let Some(hit) = self
                .collider
                .raycast_chunk(coord, origin, norm_dir, inv_dir, limit_dist)
                && best_hit.is_none_or(|prev| hit.distance < prev.distance)
            {
                best_hit = Some(hit);
                limit_dist = limit_dist.min(hit.distance);
            }
        }

        Ok(best_hit)
    }

    /// 主动失效指定区块的碰撞缓存与版本号记录（下次查询时按需重新提取）。
    pub fn invalidate_chunks(&mut self, coords: impl IntoIterator<Item = ChunkCoord>) {
        for coord in coords {
            self.collider.remove_geometry(coord);
            self.cached_revs.remove(&coord);
            self.cached_empty.remove(&coord);
        }
    }

    /// 清空全部碰撞体与版本缓存（保留私有工作缓冲容量供后续复用）。
    pub fn clear(&mut self) {
        self.collider.clear();
        self.cached_revs.clear();
        self.cached_empty.clear();
    }

    /// 只读借用内部 `WorldCollider` 供 `step_character` 或胶囊扫掠直接查询。
    #[must_use]
    pub const fn collider(&self) -> &WorldCollider {
        &self.collider
    }

    /// 返回当前已缓存的区块条目总数（含非空碰撞体与已确认空块）。
    #[must_use]
    pub fn cached_chunk_count(&self) -> usize {
        self.cached_revs.len() + self.cached_empty.len()
    }

    /// 返回当前实际持有非空几何的碰撞体区块数量。
    #[must_use]
    pub fn collider_chunk_count(&self) -> usize {
        self.collider.len()
    }

    fn evict_outside(&mut self, min_c: [i64; 3], max_c: [i64; 3]) {
        let pad = self.retention_pad_chunks;
        let keep_lo = [
            min_c[0].saturating_sub(pad),
            min_c[1].saturating_sub(pad),
            min_c[2].saturating_sub(pad),
        ];
        let keep_hi = [
            max_c[0].saturating_add(pad),
            max_c[1].saturating_add(pad),
            max_c[2].saturating_add(pad),
        ];
        let is_kept = |c: ChunkCoord| {
            c.x >= keep_lo[0]
                && c.x <= keep_hi[0]
                && c.y >= keep_lo[1]
                && c.y <= keep_hi[1]
                && c.z >= keep_lo[2]
                && c.z <= keep_hi[2]
        };

        let mut evicted = HashSet::new();
        self.cached_revs.retain(|&c, _| {
            if is_kept(c) {
                true
            } else {
                evicted.insert(c);
                false
            }
        });
        self.cached_empty.retain(|&c, _| is_kept(c));
        for coord in evicted {
            self.collider.remove_geometry(coord);
        }
    }
}

fn sample_neighborhood_slots(
    center: ChunkCoord,
    source: &dyn PhysicsVoxelSource,
) -> io::Result<[Option<Arc<ChunkData>>; 27]> {
    let mut slots: [Option<Arc<ChunkData>>; 27] = std::array::from_fn(|_| None);
    for (slot, item) in slots.iter_mut().enumerate() {
        let dx = (slot % 3) as i64 - 1;
        let dy = ((slot / 3) % 3) as i64 - 1;
        let dz = (slot / 9) as i64 - 1;
        let Some(nb) = center.offset(dx, dy, dz) else {
            continue;
        };
        *item = Some(source.sample_chunk(nb)?);
    }
    Ok(slots)
}

/// 若中心块与全部已加载邻块均为相同纯自然均匀体素（无硬方块，忽略液体列），或 27 邻域全部满载且 `(natural, block)` 完全一致，则严格零几何。
#[inline]
fn is_guaranteed_empty_l0(slots: &[Option<Arc<ChunkData>>; 27]) -> bool {
    let Some((nat, blk)) = slots[13]
        .as_deref()
        .and_then(ChunkData::solid_uniform_value)
    else {
        return false;
    };
    if blk == BlockId(0) {
        slots
            .iter()
            .flatten()
            .all(|c| c.solid_uniform_value() == Some((nat, blk)))
    } else {
        slots.iter().all(|slot| {
            slot.as_deref().and_then(ChunkData::solid_uniform_value) == Some((nat, blk))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, collections::HashMap, io, num::NonZeroU16, sync::Arc};

    use voxel::{ChunkCoord, ChunkData, LocalPos, NaturalSample, RegionClass, VoxelSample};

    use super::*;
    use crate::character::{CharacterInput, CharacterState, character_sweep_aabb, step_character};

    struct MemoryPhysicsSource {
        chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
        revs: HashMap<ChunkCoord, u64>,
        classes: HashMap<ChunkCoord, RegionClass>,
        air: Arc<ChunkData>,
        sample_calls: RefCell<usize>,
        fail_coord: Option<ChunkCoord>,
    }

    impl MemoryPhysicsSource {
        fn new() -> Self {
            Self {
                chunks: HashMap::new(),
                revs: HashMap::new(),
                classes: HashMap::new(),
                air: Arc::new(ChunkData::uniform(VoxelSample::AIR)),
                sample_calls: RefCell::new(0),
                fail_coord: None,
            }
        }

        fn set_chunk(&mut self, coord: ChunkCoord, chunk: ChunkData) {
            self.chunks.insert(coord, Arc::new(chunk));
            *self.revs.entry(coord).or_insert(0) += 1;
            self.classes.insert(coord, RegionClass::MaybeSurface);
        }

        fn set_voxel(&mut self, world_voxel: [i64; 3], sample: VoxelSample) {
            let cc = ChunkCoord::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
            let lp = LocalPos::from_world_voxel(world_voxel[0], world_voxel[1], world_voxel[2]);
            let base = self
                .chunks
                .get(&cc)
                .map_or_else(|| ChunkData::uniform(VoxelSample::AIR), |c| (**c).clone());
            let mut editor = base.edit();
            editor.set_natural(lp.index(), sample.natural);
            editor.set_block(lp.index(), sample.block);
            self.set_chunk(cc, editor.finish_compacted());
        }

        fn take_sample_calls(&self) -> usize {
            std::mem::take(&mut *self.sample_calls.borrow_mut())
        }
    }

    impl PhysicsVoxelSource for MemoryPhysicsSource {
        fn classify_l0(&self, coord: ChunkCoord) -> RegionClass {
            self.classes
                .get(&coord)
                .copied()
                .unwrap_or(RegionClass::AlwaysAir)
        }

        fn chunk_surface_rev(&self, coord: ChunkCoord) -> u64 {
            self.revs.get(&coord).copied().unwrap_or(0)
        }

        fn sample_chunk(&self, coord: ChunkCoord) -> io::Result<Arc<ChunkData>> {
            *self.sample_calls.borrow_mut() += 1;
            if self.fail_coord == Some(coord) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "simulated cold read failure",
                ));
            }
            Ok(self
                .chunks
                .get(&coord)
                .cloned()
                .unwrap_or_else(|| Arc::clone(&self.air)))
        }
    }

    fn flat_ground_chunk(top_y: i32) -> ChunkData {
        let mat = NonZeroU16::new(1).unwrap();
        ChunkData::from_fn(|idx| {
            let [_, y, _] = idx.coords().map(i32::from);
            let dist = (y as f32 + 0.5) - top_y as f32;
            VoxelSample {
                natural: NaturalSample::from_density(
                    NaturalSample::encode_distance(dist.into()),
                    mat,
                ),
                ..VoxelSample::AIR
            }
        })
    }

    #[test]
    fn ensure_chunk_hits_cache_skips_air_and_rebuilds_on_rev_bump() {
        let mut source = MemoryPhysicsSource::new();
        let air_coord = ChunkCoord::new(0, 5, 0);
        let ground_coord = ChunkCoord::new(0, 0, 0);
        source.set_chunk(ground_coord, flat_ground_chunk(6));
        source.classes.insert(air_coord, RegionClass::AlwaysAir);

        let mut physics = PhysicsWorld::new();

        // 1. 纯空区块跳过邻域采样与构网。
        assert!(physics.ensure_chunk(air_coord, &source).unwrap());
        assert_eq!(source.take_sample_calls(), 0);
        assert_eq!(physics.collider_chunk_count(), 0);
        assert!(!physics.ensure_chunk(air_coord, &source).unwrap());
        assert_eq!(source.take_sample_calls(), 0);

        // 2. 地面区块首次建碰撞体并命中缓存（零重复采样/构网）。
        assert!(physics.ensure_chunk(ground_coord, &source).unwrap());
        assert_eq!(source.take_sample_calls(), 27);
        assert_eq!(physics.collider_chunk_count(), 1);
        assert!(!physics.ensure_chunk(ground_coord, &source).unwrap());
        assert_eq!(source.take_sample_calls(), 0);

        // 3. 在上方放置硬方块并递增版本 -> 自动失效重建。
        let block_vox = [8, 12, 8];
        source.set_voxel(
            block_vox,
            VoxelSample {
                block: BlockId(1),
                ..VoxelSample::AIR
            },
        );
        assert!(physics.ensure_chunk(ground_coord, &source).unwrap());
        assert_eq!(source.take_sample_calls(), 27);
        let hit = physics
            .raycast_aim([4.25, 10.0, 4.25], [0.0, -1.0, 0.0], 12.0, &source)
            .unwrap()
            .expect("应命中新增硬方块顶面");
        assert!(hit.is_block);
        assert_eq!(hit.hit_voxel, block_vox);

        // 4. 清除并恢复纯空 -> 旧碰撞体被移除。
        source.chunks.remove(&ground_coord);
        source.classes.insert(ground_coord, RegionClass::AlwaysAir);
        *source.revs.entry(ground_coord).or_insert(0) += 1;
        assert!(physics.ensure_chunk(ground_coord, &source).unwrap());
        assert_eq!(physics.collider_chunk_count(), 0);
        assert_eq!(source.take_sample_calls(), 0);
    }

    #[test]
    fn raycast_capsule_and_eviction_stay_consistent_and_propagate_io_errors() {
        let mut source = MemoryPhysicsSource::new();
        source.set_chunk(ChunkCoord::new(0, 0, 0), flat_ground_chunk(4));
        source.set_chunk(ChunkCoord::new(10, 0, 0), flat_ground_chunk(4));
        let mut physics = PhysicsWorld::new().with_retention_pad_chunks(1);

        // 1. 胶囊下落与地面射线一致。
        let mut state = CharacterState::new([4.0, 5.0, 4.0]);
        for _ in 0..80 {
            let (min_m, max_m) =
                character_sweep_aabb(&state, CharacterInput::default(), 1.0 / 60.0);
            physics.prepare_walk_aabb(min_m, max_m, &source).unwrap();
            step_character(
                &mut state,
                CharacterInput::default(),
                1.0 / 60.0,
                physics.collider(),
            );
        }
        assert!(state.grounded, "角色应稳定着陆于程序化地面");
        let ray_hit = physics
            .raycast_aim(state.eye_pos(), [0.0, -1.0, 0.0], 5.0, &source)
            .unwrap()
            .expect("脚下射线应命中地面");
        assert!(
            (ray_hit.point_m[1] - state.feet_pos[1]).abs() < 0.05,
            "射线地面高度应与胶囊落点一致: ray_y={}, feet_y={}",
            ray_hit.point_m[1],
            state.feet_pos[1]
        );

        // 2. 移动到远端区块后自动淘汰超出 retention_pad 的旧碰撞体。
        physics
            .prepare_walk_aabb([162.0, 1.0, 2.0], [164.0, 3.0, 4.0], &source)
            .unwrap();
        assert!(
            !physics.collider().contains(ChunkCoord::new(0, 0, 0)),
            "超出滞后圈的旧区块碰撞体应被淘汰"
        );
        assert!(physics.collider().contains(ChunkCoord::new(10, 0, 0)));

        // 3. 冷读错误显式向上传播，且不破坏既有缓存。
        let target = ChunkCoord::new(2, 0, 0);
        source.classes.insert(target, RegionClass::MaybeSurface);
        source.fail_coord = Some(target);
        let err = physics
            .ensure_chunk(target, &source)
            .expect_err("冷读失败必须返回 Err");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(physics.collider().contains(ChunkCoord::new(10, 0, 0)));
    }
}
