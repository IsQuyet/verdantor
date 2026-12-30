//! 纯净的多尺度权威体素世界数据核：管理 `VdbVolume`、程序化地形基线、`LodOverlay` 多尺度编辑覆盖、
//! 冷块只读源、显式读错误传播、持久化脏集转移与单调版本/变更通知。
//!
//! 本模块不持有构网器、共享几何缓存、`WorldCollider`、`LodTree`、光照或任何视觉概念。

mod edits;
mod queries;

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet, VecDeque},
    io,
    sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard},
};

use voxel::{
    BlockId, ChunkCoord, ChunkData, EmissiveRules, LodCoord, MAX_LOD_LEVEL, NaturalSample,
    RegionClass, UndoConflict, VdbVolume, VoxelSample,
};
use worldgen::{TerrainGenerator, WorldgenScratch};

use crate::lod_overlay::LodOverlay;

thread_local! {
    static VOXEL_WORLD_GEN_SCRATCH: RefCell<WorldgenScratch> = RefCell::new(WorldgenScratch::default());
}

/// [`VoxelWorld::apply_vdb_undo`] 的显式错误语义：区分真实撤销冲突与只读/冷读故障状态。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VdbUndoError {
    /// 撤销记录与卷实例不匹配或目标体素已被后续编辑修改。
    Conflict(UndoConflict),
    /// 关联冷源处于只读保护态或冷盘读取失败，整批拒绝且保持零修改。
    StorageFatal(String),
}

impl std::fmt::Display for VdbUndoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflict(conflict) => write!(f, "vdb undo conflict: {conflict:?}"),
            Self::StorageFatal(reason) => {
                write!(f, "vdb undo blocked by fatal storage error: {reason}")
            }
        }
    }
}

impl std::error::Error for VdbUndoError {}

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

/// 单次权威体素编辑/撤销提交报告（返回全量权威影响集合，绝不按视觉驻留过滤）。
#[derive(Debug, Clone, Default)]
pub struct WorldEditReport {
    /// 本次实际修改的体素数量。
    pub modified_voxels: usize,
    /// 本次实际写入的全部 L0 区块及其最新不可变快照（按坐标排序去重）。
    pub modified_chunks: Vec<(ChunkCoord, Arc<ChunkData>)>,
    /// 本次全部受影响的权威 L0 区块坐标（按坐标排序去重，包含受边界影响的邻块）。
    pub dirty_chunks: Vec<ChunkCoord>,
    /// 本次受影响的粗尺度 LOD 节点（`1..=MAX_LOD_LEVEL`，已按精确编辑坐标的 `36³` 共享 L0 Halo 采样带过滤，并按层级与坐标排序去重）。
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
    /// 已按精确编辑坐标的 `36³` 共享 L0 Halo 采样带过滤的受影响粗尺度 LOD 节点。
    pub affected_lods: Vec<LodCoord>,
    pub modified_voxels: usize,
}

/// 权威近身活跃区锚点唯一标识（单机本地玩家默认使用 [`LOCAL_PLAYER_ANCHOR`]）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActiveAnchorId(pub u64);

/// 单机本地玩家默认活跃锚点票据。
pub const LOCAL_PLAYER_ANCHOR: ActiveAnchorId = ActiveAnchorId(0);

/// 活跃锚点默认切比雪夫半径（区块单位）：`±3` 块覆盖 `±48m`（单块 16m），
/// 囊括步行 AABB、编辑可达距离、球形雕刻波及块与 `3×3×3` 构网邻域。
pub const DEFAULT_ACTIVE_ANCHOR_RADIUS: i64 = 3;

/// 淘汰滞回余量（区块单位）：仅淘汰超出所有活跃锚点 `radius + 1` 之外的条目，避免边界往复抖动。
const ACTIVE_ANCHOR_HYSTERESIS: i64 = 1;

/// 无显式活跃锚点时的突发缓存上限（FIFO 驱逐），避免无锚点调用重复生成且保证内存有界。
const UNANCHORED_BURST_CAP: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ActiveAnchor {
    center: ChunkCoord,
    radius: i64,
}

impl ActiveAnchor {
    #[inline]
    fn contains(self, coord: ChunkCoord, padding: i64) -> bool {
        let limit = i128::from(self.radius).saturating_add(i128::from(padding));
        let dx = i128::from(coord.x) - i128::from(self.center.x);
        let dy = i128::from(coord.y) - i128::from(self.center.y);
        let dz = i128::from(coord.z) - i128::from(self.center.z);
        dx.abs() <= limit && dy.abs() <= limit && dz.abs() <= limit
    }
}

/// 独立于 `VdbVolume` 与视觉视距的近身活跃区块只读驻留表（缓存未修改基线与已落盘冷块）。
#[derive(Default)]
struct ActiveChunkResidency {
    anchors: HashMap<ActiveAnchorId, ActiveAnchor>,
    chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    /// 仅在 `anchors.is_empty()` 的突发缓存模式下维护，与 `chunks` 保持严格一一对应。
    burst_order: VecDeque<ChunkCoord>,
}

impl ActiveChunkResidency {
    #[inline]
    fn is_in_any_anchor(&self, coord: ChunkCoord, padding: i64) -> bool {
        self.anchors
            .values()
            .any(|anchor| anchor.contains(coord, padding))
    }

    fn evict_outside_anchors(&mut self) {
        if self.anchors.is_empty() {
            self.chunks.clear();
            self.burst_order.clear();
            return;
        }
        let anchors = &self.anchors;
        self.chunks.retain(|&coord, _| {
            anchors
                .values()
                .any(|anchor| anchor.contains(coord, ACTIVE_ANCHOR_HYSTERESIS))
        });
    }

    fn remove_chunk(&mut self, coord: ChunkCoord) {
        if self.chunks.remove(&coord).is_some() && !self.burst_order.is_empty() {
            self.burst_order.retain(|&c| c != coord);
        }
    }

    fn insert_if_eligible(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) -> Arc<ChunkData> {
        if let Some(existing) = self.chunks.get(&coord) {
            return Arc::clone(existing);
        }
        if !self.anchors.is_empty() {
            if self.is_in_any_anchor(coord, 0) {
                self.chunks.insert(coord, Arc::clone(&chunk));
            }
            return chunk;
        }
        while self.chunks.len() >= UNANCHORED_BURST_CAP {
            let Some(oldest) = self.burst_order.pop_front() else {
                self.chunks.clear();
                break;
            };
            self.chunks.remove(&oldest);
        }
        self.chunks.insert(coord, Arc::clone(&chunk));
        self.burst_order.push_back(coord);
        chunk
    }
}

/// 纯净的多尺度权威体素世界数据核。
pub struct VoxelWorld {
    generator: TerrainGenerator,
    cold_source: Option<Arc<dyn ColdChunkSource>>,
    vdb: VdbVolume,
    /// 当前已物化在 `vdb` 中的 L0 区块集合（含折叠回 `AIR` 但仍待持久化/刷写的页）。
    vdb_present: HashSet<ChunkCoord>,
    /// 独立于 `vdb_present` 与视觉视距的近身活跃只读区块驻留缓存（未修改基线或已落盘冷块）。
    active_residency: RwLock<ActiveChunkResidency>,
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
            active_residency: RwLock::new(ActiveChunkResidency::default()),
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

    /// 登记或更新权威近身活跃区锚点。
    ///
    /// 仅更新锚点表并按 `radius + 1` 滞回余量淘汰越界缓存条目，绝不同步预生成整盒区块。
    pub fn set_active_anchor(&self, id: ActiveAnchorId, center: ChunkCoord, radius: i64) {
        let anchor = ActiveAnchor {
            center,
            radius: radius.max(0),
        };
        if self.read_residency().anchors.get(&id) == Some(&anchor) {
            return;
        }
        let mut residency = self.write_residency();
        if residency.anchors.get(&id) == Some(&anchor) {
            return;
        }
        let was_empty = residency.anchors.is_empty();
        residency.anchors.insert(id, anchor);
        if was_empty {
            residency.burst_order.clear();
        }
        residency.evict_outside_anchors();
    }

    /// 移除指定活跃锚点，并淘汰超出剩余锚点（含 `+1` 滞回余量）之外的缓存条目。
    pub fn remove_active_anchor(&self, id: ActiveAnchorId) {
        let mut residency = self.write_residency();
        if residency.anchors.remove(&id).is_some() {
            residency.evict_outside_anchors();
        }
    }

    /// 清空全部活跃锚点并立即释放全部驻留缓存条目。
    pub fn clear_active_anchors(&self) {
        let mut residency = self.write_residency();
        residency.anchors.clear();
        residency.chunks.clear();
        residency.burst_order.clear();
    }

    /// 返回当前驻留在近身活跃缓存中的只读区块数量。
    #[inline]
    #[must_use]
    pub fn active_resident_chunk_count(&self) -> usize {
        self.read_residency().chunks.len()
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
    fn read_residency(&self) -> RwLockReadGuard<'_, ActiveChunkResidency> {
        self.active_residency
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    fn write_residency(&self) -> RwLockWriteGuard<'_, ActiveChunkResidency> {
        self.active_residency
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub(super) fn get_active_chunk(&self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        self.read_residency().chunks.get(&coord).cloned()
    }

    #[inline]
    pub(super) fn is_in_active_anchor(&self, coord: ChunkCoord) -> bool {
        let residency = self.read_residency();
        !residency.anchors.is_empty() && residency.is_in_any_anchor(coord, 0)
    }

    pub(super) fn insert_active_chunk_if_eligible(
        &self,
        coord: ChunkCoord,
        chunk: Arc<ChunkData>,
    ) -> Arc<ChunkData> {
        // 先在读锁下快速排除非锚点外请求，避免远景采样与活跃区争抢写锁。
        {
            let residency = self.read_residency();
            if let Some(existing) = residency.chunks.get(&coord) {
                return Arc::clone(existing);
            }
            if !residency.anchors.is_empty() && !residency.is_in_any_anchor(coord, 0) {
                return chunk;
            }
        }
        self.write_residency().insert_if_eligible(coord, chunk)
    }

    #[inline]
    pub(super) fn invalidate_active_chunk(&mut self, coord: ChunkCoord) {
        self.active_residency
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .remove_chunk(coord);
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

    /// 面向近身物理派生的 L0 单态分类（考虑邻域活跃固体表面脏块，不耦合具体物理实现）。
    #[inline]
    #[must_use]
    pub fn classify_l0_for_physics(&self, coord: ChunkCoord) -> RegionClass {
        if self.has_active_surface_dirty_in_neighborhood(coord) {
            return RegionClass::MaybeSurface;
        }
        self.generator.classify_lod_node(LodCoord::l0(coord))
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn flushing_chunk_count_for_test(&self) -> usize {
        self.flushing_chunks.len()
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
