//! 纯视觉 L0 缓存、构网 3×3×3 供给闭包计数与粗节点刷新代次追踪。
//!
//! 不持有 `VdbVolume`、写盘脏集或任何持久化存储；权威数据仅从 `&world::VoxelWorld` 只读读取。

use std::sync::Arc;

use bevy::platform::collections::{HashMap, HashSet};

use voxel::{CHUNK_VOLUME, ChunkCoord, ChunkData, LodCoord, VoxelSample};
use world::VoxelWorld;

use crate::lighting::ChunkLightSummary;

/// 纯视觉 L0 驻留缓存与粗刷新版本状态机（全部字段严格私有）。
pub(super) struct VisualResidency {
    /// 视觉驻留 L0 体素块快照（`visual_l0 ∪ hysteresis_l0`），同步服务构网与光照摘要读取。
    chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    /// 纯数据供给块缓存（`D \ chunks`）：仅服务于构网 `3×3×3` 输入闭包。
    l0_supply_chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    /// 已向 `supply_refcounts` 登记 `3×3×3` 数据闭包的待构网目标块集合。
    l0_mesh_closures: HashSet<ChunkCoord>,
    /// 数据供给引用计数：每个在 `l0_mesh_closures` 中的块为其 27 邻域各贡献 `+1`。
    supply_refcounts: HashMap<ChunkCoord, u32>,
    uniform_chunks: usize,
    mixed_chunks: usize,
    total_chunk_bytes: usize,
    /// 各粗节点未交付内容刷新的最新单调代次。
    refresh_pending: HashMap<LodCoord, u64>,
    /// 各粗节点最新生效的视觉内容代次（`0` 表示从未受编辑影响；刷新消费后保留最新代次）。
    content_revs: HashMap<LodCoord, u64>,
    next_refresh_rev: u64,
    air_chunk: Arc<ChunkData>,
}

impl VisualResidency {
    pub(super) fn new() -> Self {
        Self {
            chunks: HashMap::new(),
            l0_supply_chunks: HashMap::new(),
            l0_mesh_closures: HashSet::new(),
            supply_refcounts: HashMap::new(),
            uniform_chunks: 0,
            mixed_chunks: 0,
            total_chunk_bytes: 0,
            refresh_pending: HashMap::new(),
            content_revs: HashMap::new(),
            next_refresh_rev: 0,
            air_chunk: Arc::new(ChunkData::uniform(VoxelSample::AIR)),
        }
    }

    pub(super) fn clear(&mut self) {
        self.chunks.clear();
        self.l0_supply_chunks.clear();
        self.l0_mesh_closures.clear();
        self.supply_refcounts.clear();
        self.uniform_chunks = 0;
        self.mixed_chunks = 0;
        self.total_chunk_bytes = 0;
        self.refresh_pending.clear();
        self.content_revs.clear();
    }

    #[inline]
    pub(super) fn chunks(&self) -> &HashMap<ChunkCoord, Arc<ChunkData>> {
        &self.chunks
    }

    #[inline]
    pub(super) fn supply_chunks(&self) -> &HashMap<ChunkCoord, Arc<ChunkData>> {
        &self.l0_supply_chunks
    }

    #[inline]
    pub(super) fn chunk(&self, coord: ChunkCoord) -> Option<&Arc<ChunkData>> {
        self.chunks.get(&coord)
    }

    #[inline]
    pub(super) fn has_chunk(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
    }

    #[inline]
    pub(super) fn uniform_chunk_arc(&self, sample: VoxelSample) -> Arc<ChunkData> {
        if sample == VoxelSample::AIR {
            Arc::clone(&self.air_chunk)
        } else {
            Arc::new(ChunkData::uniform(sample))
        }
    }

    pub(super) fn resident_stats(&self) -> (usize, usize, usize, usize, f64) {
        let loaded = self.chunks.len();
        let voxels = loaded.saturating_mul(CHUNK_VOLUME);
        let bytes_per_voxel = if voxels == 0 {
            0.0
        } else {
            self.total_chunk_bytes as f64 / voxels as f64
        };
        (
            loaded,
            self.uniform_chunks,
            self.mixed_chunks,
            self.total_chunk_bytes,
            bytes_per_voxel,
        )
    }

    pub(super) fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.l0_supply_chunks.remove(&coord);
        self.add_chunk_stats(&chunk);
        if let Some(prev) = self.chunks.insert(coord, chunk) {
            self.sub_chunk_stats(&prev);
        }
    }

    /// 仅当目标块已在视觉驻留缓存中时原位更新其不可变快照指针。
    pub(super) fn sync_resident_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        if let Some(slot) = self.chunks.get_mut(&coord) {
            if Arc::ptr_eq(slot, &chunk) {
                return;
            }
            let prev = std::mem::replace(slot, Arc::clone(&chunk));
            self.add_chunk_stats(&chunk);
            self.sub_chunk_stats(&prev);
        }
    }

    /// 移除视觉驻留块；若该块在权威世界属于活跃脏块，则返回天光列遮挡位掩码供光照缓存复用。
    pub(super) fn remove_chunk(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
        cached_col_blocked: Option<[u64; 4]>,
    ) -> Option<(Arc<ChunkData>, Option<[u64; 4]>)> {
        let prev = self.chunks.remove(&coord)?;
        self.sub_chunk_stats(&prev);
        let sky_mask_to_cache = world.has_active_dirty_l0(coord).then(|| {
            cached_col_blocked.unwrap_or_else(|| ChunkLightSummary::extract_col_blocked(&prev))
        });
        Some((prev, sky_mask_to_cache))
    }

    #[inline]
    pub(super) fn get_supply_chunk(&self, coord: ChunkCoord) -> Option<&Arc<ChunkData>> {
        self.l0_supply_chunks.get(&coord)
    }

    #[inline]
    pub(super) fn take_supply_chunk(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        self.l0_supply_chunks.remove(&coord)
    }

    #[inline]
    pub(super) fn remove_supply_chunk(&mut self, coord: ChunkCoord) {
        self.l0_supply_chunks.remove(&coord);
    }

    #[inline]
    pub(super) fn has_supply_ref(&self, coord: ChunkCoord) -> bool {
        self.supply_refcounts.contains_key(&coord)
    }

    #[inline]
    pub(super) fn has_l0_data_excluding_baseline(
        &self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> bool {
        self.chunks.contains_key(&coord)
            || world.vdb_has_chunk(coord)
            || self.l0_supply_chunks.contains_key(&coord)
    }

    #[inline]
    pub(super) fn insert_supply_if_needed(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        is_clean_baseline: bool,
    ) -> bool {
        if self.supply_refcounts.contains_key(&coord)
            && !world.vdb_has_chunk(coord)
            && !self.chunks.contains_key(&coord)
            && !is_clean_baseline
        {
            self.l0_supply_chunks.insert(coord, data);
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn insert_supply_after_remove(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        is_clean_baseline: bool,
    ) -> Option<Arc<ChunkData>> {
        if self.supply_refcounts.contains_key(&coord)
            && !world.vdb_has_chunk(coord)
            && !is_clean_baseline
        {
            self.l0_supply_chunks.insert(coord, data);
            None
        } else {
            Some(data)
        }
    }

    pub(super) fn register_l0_closure(&mut self, coord: ChunkCoord) -> bool {
        if !self.l0_mesh_closures.insert(coord) {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz) {
                        *self.supply_refcounts.entry(nb).or_insert(0) += 1;
                    }
                }
            }
        }
        true
    }

    /// 注销 `coord` 的 27 邻域闭包并递减引用计数；返回本次引用计数归零的邻块清单。
    pub(super) fn unregister_l0_closure(&mut self, coord: ChunkCoord) -> Vec<ChunkCoord> {
        let mut released = Vec::new();
        if !self.l0_mesh_closures.remove(&coord) {
            return released;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    let mut release = false;
                    if let Some(rc) = self.supply_refcounts.get_mut(&nb) {
                        *rc = rc.saturating_sub(1);
                        if *rc == 0 {
                            release = true;
                        }
                    }
                    if release {
                        self.supply_refcounts.remove(&nb);
                        self.l0_supply_chunks.remove(&nb);
                        released.push(nb);
                    }
                }
            }
        }
        released
    }

    #[inline]
    pub(super) fn mark_coarse_refresh(&mut self, lod: LodCoord) -> u64 {
        self.next_refresh_rev = self.next_refresh_rev.wrapping_add(1).max(1);
        let rev = self.next_refresh_rev;
        self.content_revs.insert(lod, rev);
        self.refresh_pending.insert(lod, rev);
        rev
    }

    #[inline]
    pub(super) fn coarse_content_rev(&self, lod: LodCoord) -> u64 {
        self.content_revs.get(&lod).copied().unwrap_or(0)
    }

    #[inline]
    pub(super) fn has_coarse_refresh(&self, lod: LodCoord) -> bool {
        self.refresh_pending.contains_key(&lod)
    }

    #[inline]
    pub(super) fn complete_coarse_refresh_if_matches(
        &mut self,
        lod: LodCoord,
        delivered_content_rev: u64,
    ) {
        if delivered_content_rev != 0
            && self.refresh_pending.get(&lod).copied() == Some(delivered_content_rev)
        {
            self.refresh_pending.remove(&lod);
        }
    }

    #[inline]
    pub(super) fn clear_coarse_refresh(&mut self, lod: LodCoord) {
        self.refresh_pending.remove(&lod);
    }

    fn add_chunk_stats(&mut self, chunk: &ChunkData) {
        self.total_chunk_bytes += chunk.memory_usage().total_bytes();
        if chunk.uniform_value().is_some() {
            self.uniform_chunks += 1;
        } else {
            self.mixed_chunks += 1;
        }
    }

    fn sub_chunk_stats(&mut self, chunk: &ChunkData) {
        self.total_chunk_bytes -= chunk.memory_usage().total_bytes();
        if chunk.uniform_value().is_some() {
            self.uniform_chunks -= 1;
        } else {
            self.mixed_chunks -= 1;
        }
    }
}
