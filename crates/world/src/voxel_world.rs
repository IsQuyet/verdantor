//! 纯净的多尺度权威体素世界数据核：管理 `VdbVolume`、程序化地形基线、`LodOverlay` 多尺度编辑覆盖、
//! 冷块只读源、显式读错误传播、持久化脏集转移与单调版本/变更通知。
//!
//! 本模块不持有构网器、共享几何缓存、`WorldCollider`、`LodTree`、光照或任何视觉概念。

mod edits;
mod queries;

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    io,
    sync::Arc,
};

use physics::PhysicsVoxelSource;
use storage::WorldStorage;
use voxel::{
    BlockId, ChunkCoord, ChunkData, EmissiveRules, LodCoord, MAX_LOD_LEVEL, NaturalSample,
    RegionClass, VdbVolume, VoxelSample,
};
use worldgen::{TerrainGenerator, WorldgenScratch};

use crate::lod_overlay::LodOverlay;

thread_local! {
    static VOXEL_WORLD_GEN_SCRATCH: RefCell<WorldgenScratch> = RefCell::new(WorldgenScratch::default());
}

/// 启动期只读窥探冷盘历史脏块得到的轻量单态摘要。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkUniformSummary {
    /// 全三列均均匀一致时为 `Some(sample)`（用于折叠完整活跃脏索引）。
    pub full: Option<VoxelSample>,
    /// 自然列与方块列均均匀一致时为 `Some((natural, block))`（忽略液体列，用于折叠固体表面脏索引）。
    pub solid: Option<(NaturalSample, BlockId)>,
}

/// 解耦于具体持久化后端的冷块只读接口（实现方须满足线程安全以支持多线程只读采样）。
pub trait ColdChunkSource: Send + Sync {
    /// 按坐标读取已落盘的不可变 L0 区块快照；未落盘返回 `Ok(None)`，I/O 或校验失败必须返回 `Err`。
    fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>>;

    /// 返回当前冷源中已落盘的全部 L0 区块坐标清单。
    fn saved_chunk_coords(&self) -> Vec<ChunkCoord>;

    /// 无副作用只读窥探一批已落盘历史脏块的均匀/固体单态摘要。
    fn peek_uniform_summary(
        &self,
        coords: &[ChunkCoord],
    ) -> HashMap<ChunkCoord, ChunkUniformSummary>;

    /// 查询冷源当前是否处于只读保护或损坏故障态。
    fn is_readonly(&self) -> bool;

    /// 返回冷源进入只读保护或损坏故障态的原因。
    fn readonly_reason(&self) -> Option<String>;
}

impl ColdChunkSource for WorldStorage {
    fn load_chunk(&self, coord: ChunkCoord) -> io::Result<Option<Arc<ChunkData>>> {
        WorldStorage::load_chunk(self, coord)
    }

    fn saved_chunk_coords(&self) -> Vec<ChunkCoord> {
        WorldStorage::saved_chunk_coords(self)
    }

    fn peek_uniform_summary(
        &self,
        coords: &[ChunkCoord],
    ) -> HashMap<ChunkCoord, ChunkUniformSummary> {
        WorldStorage::peek_uniform_summary(self, coords)
            .into_iter()
            .map(|(coord, summary)| {
                (
                    coord,
                    ChunkUniformSummary {
                        full: summary.full,
                        solid: Some(summary.solid),
                    },
                )
            })
            .collect()
    }

    fn is_readonly(&self) -> bool {
        self.is_fatal()
    }

    fn readonly_reason(&self) -> Option<String> {
        self.fatal_reason()
    }
}

/// 单次权威体素编辑/撤销提交报告（返回全量权威影响集合，绝不按视觉驻留过滤）。
#[derive(Debug, Clone, Default)]
pub struct WorldEditReport {
    /// 本次实际修改的体素数量。
    pub modified_voxels: usize,
    /// 本次实际写入的全部 L0 区块及其最新不可变快照（按坐标排序去重）。
    pub modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
    /// 本次全部受影响的权威 L0 区块坐标（按坐标排序去重，包含受边界影响的邻块）。
    pub dirty_chunks: Vec<ChunkCoord>,
    /// 本次受影响的粗尺度 LOD 节点（`1..=MAX_LOD_LEVEL`，按层级与坐标排序去重）。
    pub affected_lods: Vec<LodCoord>,
    /// 提交后的单调全局权威版本号（无有效写入时保持不变）。
    pub world_rev: u64,
}

/// 待观察者按需消费的紧凑权威世界变更通知（不滞留旧 `Arc<ChunkData>` 载荷，避免未消费时内存增长）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldChange {
    pub world_rev: u64,
    pub modified_coords: Vec<ChunkCoord>,
    pub dirty_chunks: Vec<ChunkCoord>,
    pub affected_lods: Vec<LodCoord>,
    pub modified_voxels: usize,
}

/// 纯净的多尺度权威体素世界数据核。
pub struct VoxelWorld {
    generator: TerrainGenerator,
    cold_source: Option<Arc<dyn ColdChunkSource>>,
    vdb: VdbVolume,
    /// 当前已物化在 `vdb` 中的 L0 区块集合（含折叠回 `AIR` 但仍待持久化/刷写的页）。
    vdb_present: HashSet<ChunkCoord>,
    /// 尚未转入检查点刷写、严禁从 `vdb` 冷淘汰的内存脏块集合。
    dirty_chunks: HashSet<ChunkCoord>,
    /// 已移交外部检查点写入、等待回执确认前严禁冷淘汰的在途脏块集合。
    flushing_chunks: HashSet<ChunkCoord>,
    /// 冷源历史上曾经落盘的脏块索引（防止将已覆写为均匀 `AIR` 的块误判为未修改基线）。
    persisted_dirty: HashSet<ChunkCoord>,
    /// 当前确实偏离程序化基线均匀态（含液体变化）的活跃脏 L0 区块集合。
    active_dirty_l0: HashSet<ChunkCoord>,
    /// 仅追踪自然列或方块列偏离程序化基线（可能影响固体表面几何）的活跃脏 L0 区块集合。
    active_surface_dirty_l0: HashSet<ChunkCoord>,
    /// 面向粗尺度 `L1..=MAX_LOD_LEVEL` 采样与视锥边界查询的稀疏编辑覆盖索引。
    lod_overlay: LodOverlay,
    /// 稀疏记录影响固体表面几何的按块单调输入版本号（未修改基线块隐式为 `0`）。
    surface_input_revs: HashMap<ChunkCoord, u64>,
    next_surface_input_rev: u64,
    /// 全局权威写入单调递增版本号（每次有效提交或撤销 `+1`）。
    world_rev: u64,
    /// 尚未被观察者取走的紧凑变更记录队列。
    pending_changes: Vec<WorldChange>,
    /// 共享复用的均匀空气区块指针。
    air_chunk: Arc<ChunkData>,
}

impl VoxelWorld {
    /// 创建纯内存多尺度权威体素世界（无冷盘源）。
    #[must_use]
    pub fn new(generator: TerrainGenerator, emissive_rules: EmissiveRules) -> Self {
        Self {
            generator,
            cold_source: None,
            vdb: VdbVolume::new(emissive_rules),
            vdb_present: HashSet::new(),
            dirty_chunks: HashSet::new(),
            flushing_chunks: HashSet::new(),
            persisted_dirty: HashSet::new(),
            active_dirty_l0: HashSet::new(),
            active_surface_dirty_l0: HashSet::new(),
            lod_overlay: LodOverlay::default(),
            surface_input_revs: HashMap::new(),
            next_surface_input_rev: 1,
            world_rev: 0,
            pending_changes: Vec::new(),
            air_chunk: Arc::new(ChunkData::uniform(VoxelSample::AIR)),
        }
    }

    /// 创建绑定只读冷块源的多尺度权威体素世界。
    ///
    /// 构造期扫描冷盘已存坐标并窥探单态摘要，初始化 `persisted_dirty`、`active_dirty_l0`、
    /// `active_surface_dirty_l0` 与 `LodOverlay`，并折叠与程序化基线完全一致的均匀块。
    #[must_use]
    pub fn with_cold_source(
        generator: TerrainGenerator,
        emissive_rules: EmissiveRules,
        cold_source: Arc<dyn ColdChunkSource>,
    ) -> Self {
        let mut world = Self::new(generator, emissive_rules);
        let stored_coords = cold_source.saved_chunk_coords();
        let uniform_stored = cold_source.peek_uniform_summary(&stored_coords);
        let mut active_stored = Vec::new();
        for &coord in &stored_coords {
            world.persisted_dirty.insert(coord);
            if let Some(&summary) = uniform_stored.get(&coord) {
                if summary
                    .full
                    .is_some_and(|uni| world.uniform_matches_baseline(coord, uni))
                {
                    continue;
                }
                world.active_dirty_l0.insert(coord);
                active_stored.push(coord);
                let surface_active = summary
                    .solid
                    .is_none_or(|solid| !world.solid_uniform_matches_baseline(coord, solid));
                if surface_active {
                    world.active_surface_dirty_l0.insert(coord);
                }
            } else {
                world.active_dirty_l0.insert(coord);
                world.active_surface_dirty_l0.insert(coord);
                active_stored.push(coord);
            }
        }
        world
            .lod_overlay
            .register_stored_coords(&active_stored, MAX_LOD_LEVEL);
        world.cold_source = Some(cold_source);
        world
    }

    /// 只读借用程序化地形基线生成器。
    #[inline]
    #[must_use]
    pub const fn generator(&self) -> &TerrainGenerator {
        &self.generator
    }

    /// 只读借用多尺度编辑覆盖索引（供渲染器自由执行多尺度 LOD 决策与采样）。
    #[inline]
    #[must_use]
    pub const fn lod_overlay(&self) -> &LodOverlay {
        &self.lod_overlay
    }

    /// 只读借用已绑定的冷块只读源（供消费方异步读取落盘快照）。
    #[inline]
    #[must_use]
    pub fn cold_source(&self) -> Option<&Arc<dyn ColdChunkSource>> {
        self.cold_source.as_ref()
    }

    /// 查询指定 L0 区块当前是否已物化在内存 `VdbVolume` 中。
    #[inline]
    #[must_use]
    pub fn vdb_has_chunk(&self, coord: ChunkCoord) -> bool {
        self.vdb_present.contains(&coord)
    }

    /// 若指定 L0 区块当前已物化在内存 `VdbVolume` 中，返回其不可变快照指针；否则返回 `None`。
    #[inline]
    #[must_use]
    pub fn vdb_chunk_arc(&self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        self.vdb_present
            .contains(&coord)
            .then(|| self.vdb.get_chunk_arc_or_uniform(coord))
    }

    /// 查询指定 L0 区块是否位于冷源历史持久化脏索引中。
    #[inline]
    #[must_use]
    pub fn has_persisted_dirty(&self, coord: ChunkCoord) -> bool {
        self.persisted_dirty.contains(&coord)
    }

    /// 返回底层 `VdbVolume` 的结构代次。
    #[inline]
    #[must_use]
    pub const fn vdb_generation(&self) -> u64 {
        self.vdb.generation()
    }

    /// 返回底层 `VdbVolume` 的唯一卷实例 ID。
    #[inline]
    #[must_use]
    pub const fn vdb_volume_id(&self) -> u64 {
        self.vdb.volume_id()
    }

    /// 返回当前全局单调权威版本号。
    #[inline]
    #[must_use]
    pub const fn world_rev(&self) -> u64 {
        self.world_rev
    }

    /// 返回指定 L0 区块的最新固体表面输入版本号（未修改基线块返回 `0`）。
    #[inline]
    #[must_use]
    pub fn surface_input_rev(&self, coord: ChunkCoord) -> u64 {
        self.surface_input_revs.get(&coord).copied().unwrap_or(0)
    }

    /// 查询指定 L0 区块当前是否偏离程序化基线（含液体变化）。
    #[inline]
    #[must_use]
    pub fn has_active_dirty_l0(&self, coord: ChunkCoord) -> bool {
        self.active_dirty_l0.contains(&coord)
    }

    /// 查询指定 L0 区块当前是否存在可能影响固体表面的脏变更。
    #[inline]
    #[must_use]
    pub fn has_active_surface_dirty_l0(&self, coord: ChunkCoord) -> bool {
        self.active_surface_dirty_l0.contains(&coord)
    }

    /// 查询当前世界是否已绑定冷块源。
    #[inline]
    #[must_use]
    pub fn has_cold_source(&self) -> bool {
        self.cold_source.is_some()
    }

    /// 查询当前世界是否处于只读保护/故障态。
    #[inline]
    #[must_use]
    pub fn is_readonly(&self) -> bool {
        self.cold_source
            .as_deref()
            .is_some_and(ColdChunkSource::is_readonly)
    }

    /// 返回进入只读保护/故障态的原因。
    #[inline]
    #[must_use]
    pub fn readonly_reason(&self) -> Option<String> {
        self.cold_source
            .as_deref()
            .and_then(ColdChunkSource::readonly_reason)
    }

    /// 返回待持久化脏块总数（`dirty_chunks + flushing_chunks`）。
    #[inline]
    #[must_use]
    pub fn pending_dirty_chunks(&self) -> usize {
        self.dirty_chunks.len() + self.flushing_chunks.len()
    }

    /// 返回尚未转入刷写快照的内存脏块数量。
    #[inline]
    #[must_use]
    pub fn dirty_chunk_count(&self) -> usize {
        self.dirty_chunks.len()
    }

    /// 按 FIFO 顺序一次性取走全部待消费的紧凑变更通知。
    pub fn drain_changes(&mut self) -> Vec<WorldChange> {
        std::mem::take(&mut self.pending_changes)
    }

    #[inline]
    pub(super) fn readonly_error(&self) -> io::Error {
        let msg = self
            .readonly_reason()
            .unwrap_or_else(|| "voxel world is readonly".to_owned());
        io::Error::new(io::ErrorKind::InvalidData, msg)
    }

    #[inline]
    pub(super) fn uniform_chunk_arc(&self, sample: VoxelSample) -> Arc<ChunkData> {
        if sample == VoxelSample::AIR {
            Arc::clone(&self.air_chunk)
        } else {
            Arc::new(ChunkData::uniform(sample))
        }
    }

    #[inline]
    pub(super) fn has_active_dirty_in_neighborhood(&self, coord: ChunkCoord) -> bool {
        has_coord_in_neighborhood(&self.active_dirty_l0, coord)
    }

    #[inline]
    pub(super) fn has_active_surface_dirty_in_neighborhood(&self, coord: ChunkCoord) -> bool {
        has_coord_in_neighborhood(&self.active_surface_dirty_l0, coord)
    }

    pub(super) fn generate_chunk_arc(&self, coord: ChunkCoord) -> Arc<ChunkData> {
        let generated = VOXEL_WORLD_GEN_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.generator.generate_chunk_with(coord, &mut scratch)
            } else {
                self.generator.generate_chunk(coord)
            }
        });
        if let Some(uni) = generated.uniform_value() {
            self.uniform_chunk_arc(uni)
        } else {
            Arc::new(generated)
        }
    }

    pub(super) fn uniform_matches_baseline(&self, coord: ChunkCoord, uni: VoxelSample) -> bool {
        if let Some(base) = self.generator.classify_chunk_uniform(coord) {
            return base == uni;
        }
        let baseline = VOXEL_WORLD_GEN_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.generator.generate_chunk_with(coord, &mut scratch)
            } else {
                self.generator.generate_chunk(coord)
            }
        });
        baseline.uniform_value() == Some(uni)
    }

    pub(super) fn solid_uniform_matches_baseline(
        &self,
        coord: ChunkCoord,
        solid: (NaturalSample, BlockId),
    ) -> bool {
        if let Some(base) = self.generator.classify_chunk_uniform(coord) {
            return (base.natural, base.block) == solid;
        }
        let baseline = VOXEL_WORLD_GEN_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                self.generator.generate_chunk_with(coord, &mut scratch)
            } else {
                self.generator.generate_chunk(coord)
            }
        });
        baseline.solid_uniform_value() == Some(solid)
    }

    #[inline]
    pub(super) fn is_chunk_dirty_or_flushing(&self, coord: ChunkCoord) -> bool {
        self.dirty_chunks.contains(&coord) || self.flushing_chunks.contains(&coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn vdb_contains_for_test(&self, coord: ChunkCoord) -> bool {
        self.vdb_present.contains(&coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn flushing_chunk_count_for_test(&self) -> usize {
        self.flushing_chunks.len()
    }
}

impl PhysicsVoxelSource for VoxelWorld {
    #[inline]
    fn classify_l0(&self, coord: ChunkCoord) -> RegionClass {
        if self.has_active_surface_dirty_in_neighborhood(coord) {
            return RegionClass::MaybeSurface;
        }
        self.generator.classify_lod_node(LodCoord::l0(coord))
    }

    #[inline]
    fn chunk_surface_rev(&self, coord: ChunkCoord) -> u64 {
        self.surface_input_rev(coord)
    }

    #[inline]
    fn sample_chunk(&self, coord: ChunkCoord) -> io::Result<Arc<ChunkData>> {
        VoxelWorld::sample_chunk(self, coord)
    }
}

#[inline]
fn has_coord_in_neighborhood(set: &HashSet<ChunkCoord>, coord: ChunkCoord) -> bool {
    if set.is_empty() {
        return false;
    }
    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                if let Some(nb) = coord.offset(dx, dy, dz)
                    && set.contains(&nb)
                {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests;
