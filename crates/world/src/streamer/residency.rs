//! 权威体素与脏区/持久化驻留子系统：独占管理 `VdbVolume`、持久化存储、驻留块、供给闭包、故障表与表面输入版本。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use voxel::{
    CHUNK_VOLUME, ChunkCoord, ChunkData, EditUndo, MemoryBreakdown, RegionSummary, UndoConflict,
    VdbVolume, VoxelSample, WorldVoxel,
};

use super::lighting_state::SkyOcclusionContext;
use crate::{
    lighting::ChunkLightSummary,
    lod::LodCoord,
    lod_overlay::{LodOverlay, LodOverlayJob},
    storage::{DirtyBatchEnqueueError, StorageStats, WorldStorage},
    worldgen::TerrainGenerator,
};

/// 权威体素驻留、脏区折叠、供给闭包与持久化故障状态机（全部字段严格私有）。
pub(super) struct VoxelResidency {
    storage: Option<Arc<WorldStorage>>,
    /// 解耦于视觉渲染切分的唯一稀疏体素权威目录与区域单态/活跃位摘要树。
    vdb: VdbVolume,
    /// 当前已物化在 `vdb` 中的 L0 区块坐标集合（含折叠回均匀 `AIR` 的页，避免与未加载程序化区块混淆）。
    vdb_present: HashSet<ChunkCoord>,
    /// 离开视觉 L0 驻留表但因无持久化或尚未确认刷盘而保活于 `vdb` 中的稀疏脏块集合。
    vdb_cold_retained: HashSet<ChunkCoord>,
    /// 持久化历史脏索引（与当前区域是否存在未折叠非空表面严格区分）。
    persisted_dirty: HashSet<ChunkCoord>,
    /// 当前确实偏离程序化基线均匀态（含未折叠表面、液体变化或故障保守标记）的活跃脏 L0 区块集合。
    active_dirty_l0: HashSet<ChunkCoord>,
    /// 仅追踪自然列或方块列偏离程序化基线（可能影响固体表面几何）的活跃脏 L0 区块集合；
    /// 纯液体列变化不入此集合，避免在纯水/纯空气区域误判存在固体表面并触发无效构网。
    active_surface_dirty_l0: HashSet<ChunkCoord>,
    /// 视觉驻留 L0 体素块（`visual_l0 ∪ hysteresis_l0`），同步驱动光照与驻留统计。
    chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    /// 纯数据供给块缓存（`D \ chunks`）：仅服务于构网 `3×3×3` 输入闭包，不入光照/碰撞/网格/GPU，
    /// 对应构网需求全部派发或撤销后立即按引用计数回收。
    l0_supply_chunks: HashMap<ChunkCoord, Arc<ChunkData>>,
    /// 已向 `supply_refcounts` 登记 `3×3×3` 数据闭包的待构网目标块集合（与 `supply_refcounts` 严格对称）。
    l0_mesh_closures: HashSet<ChunkCoord>,
    /// 数据供给引用计数：每个在 `l0_mesh_closures` 中的块为其 27 邻域各贡献 `+1`。
    supply_refcounts: HashMap<ChunkCoord, u32>,
    faulted_chunks: HashMap<ChunkCoord, String>,
    last_synced_storage_fault_seq: u64,
    last_evict_flushed_seq: u64,
    uniform_chunks: usize,
    mixed_chunks: usize,
    total_chunk_bytes: usize,
    /// 仅稀疏记录影响表面几何的权威体素输入版本号（未修改基线块隐式为 `0`，零内存开销）。
    surface_input_revs: HashMap<ChunkCoord, u64>,
    next_surface_input_rev: u64,
    lod_overlay: LodOverlay,
}

impl VoxelResidency {
    pub(super) fn new(emissive_rules: voxel::EmissiveRules) -> Self {
        Self {
            storage: None,
            vdb: VdbVolume::new(emissive_rules),
            vdb_present: HashSet::new(),
            vdb_cold_retained: HashSet::new(),
            persisted_dirty: HashSet::new(),
            active_dirty_l0: HashSet::new(),
            active_surface_dirty_l0: HashSet::new(),
            chunks: HashMap::new(),
            l0_supply_chunks: HashMap::new(),
            l0_mesh_closures: HashSet::new(),
            supply_refcounts: HashMap::new(),
            faulted_chunks: HashMap::new(),
            last_synced_storage_fault_seq: 0,
            last_evict_flushed_seq: 0,
            uniform_chunks: 0,
            mixed_chunks: 0,
            total_chunk_bytes: 0,
            surface_input_revs: HashMap::new(),
            next_surface_input_rev: 1,
            lod_overlay: LodOverlay::default(),
        }
    }

    pub(super) fn init_storage_dirty_coord(
        &mut self,
        coord: ChunkCoord,
        is_active: bool,
        is_surface_active: bool,
    ) {
        self.persisted_dirty.insert(coord);
        if is_active {
            self.active_dirty_l0.insert(coord);
        }
        if is_surface_active {
            self.active_surface_dirty_l0.insert(coord);
        }
    }

    pub(super) fn attach_storage(
        &mut self,
        storage: Arc<WorldStorage>,
        active_stored: &[ChunkCoord],
        max_lod: u8,
    ) {
        self.lod_overlay
            .register_stored_coords(active_stored, max_lod);
        self.storage = Some(storage);
    }

    pub(super) fn teardown_and_take_storage(&mut self) -> Option<Arc<WorldStorage>> {
        self.l0_supply_chunks.clear();
        self.l0_mesh_closures.clear();
        self.supply_refcounts.clear();
        self.surface_input_revs.clear();
        self.storage.take()
    }

    #[inline]
    pub(super) fn sky_occlusion_context(
        &self,
        generator: TerrainGenerator,
    ) -> SkyOcclusionContext<'_> {
        SkyOcclusionContext {
            generator,
            vdb: &self.vdb,
            vdb_present: &self.vdb_present,
            chunks: &self.chunks,
            supply: &self.l0_supply_chunks,
            faulted_chunks: &self.faulted_chunks,
            storage: self.storage.as_deref(),
            overlay: &self.lod_overlay,
        }
    }

    #[inline]
    pub(super) fn storage(&self) -> Option<&Arc<WorldStorage>> {
        self.storage.as_ref()
    }

    #[inline]
    pub(super) fn storage_ref(&self) -> Option<&WorldStorage> {
        self.storage.as_deref()
    }

    #[inline]
    pub(super) fn storage_clone(&self) -> Option<Arc<WorldStorage>> {
        self.storage.clone()
    }

    #[inline]
    pub(super) fn storage_stats(&self) -> Option<StorageStats> {
        self.storage.as_deref().map(WorldStorage::stats)
    }

    #[inline]
    pub(super) fn is_storage_poisoned(&self) -> bool {
        self.storage
            .as_deref()
            .is_some_and(WorldStorage::is_poisoned)
    }

    #[inline]
    pub(super) fn storage_poison_reason(&self) -> Option<String> {
        self.storage
            .as_deref()
            .and_then(WorldStorage::poison_reason)
    }

    pub(super) fn flush_storage(&self) -> std::io::Result<()> {
        if let Some(storage) = self.storage.as_deref() {
            storage.flush()?;
            self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
        }
        Ok(())
    }

    pub(super) fn save_snapshot(
        &self,
        meta: crate::storage::WorldMeta,
        player: Option<&crate::inventory::PlayerProfile>,
    ) -> std::io::Result<()> {
        if let Some(storage) = self.storage.as_deref() {
            storage.commit_snapshot(meta, player)?;
            self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
        }
        Ok(())
    }

    pub(super) fn shutdown_storage(&self) -> std::io::Result<()> {
        self.storage
            .as_deref()
            .map_or(Ok(()), WorldStorage::flush_and_shutdown)
    }

    pub(super) fn shutdown_storage_without_flush(&self) {
        if let Some(s) = self.storage.as_ref() {
            s.shutdown_without_flush();
        }
    }

    #[inline]
    pub(super) const fn vdb(&self) -> &VdbVolume {
        &self.vdb
    }

    #[inline]
    pub(super) fn vdb_memory_breakdown(&self) -> MemoryBreakdown {
        self.vdb.memory_breakdown()
    }

    #[inline]
    pub(super) fn rebuild_vdb_summaries(&mut self, emissive_rules: voxel::EmissiveRules) {
        self.vdb.rebuild_summaries(emissive_rules);
    }

    #[inline]
    pub(super) fn vdb_contains(&self, coord: ChunkCoord) -> bool {
        self.vdb_present.contains(&coord)
    }

    #[inline]
    pub(super) fn vdb_get_chunk32(&self, coord: ChunkCoord) -> ChunkData {
        self.vdb.get_chunk32(coord)
    }

    #[inline]
    pub(super) fn vdb_get_voxel(&self, world_voxel: [i64; 3]) -> VoxelSample {
        self.vdb
            .get_voxel(world_voxel[0], world_voxel[1], world_voxel[2])
    }

    #[inline]
    pub(super) fn vdb_read_box(
        &self,
        min_voxel: [i64; 3],
        dst_dims: [usize; 3],
        out: &mut [VoxelSample],
    ) {
        self.vdb.read_box(min_voxel, dst_dims, out);
    }

    #[inline]
    pub(super) fn vdb_query_box_summary(
        &self,
        min_voxel: [i64; 3],
        dims: [u32; 3],
    ) -> RegionSummary {
        self.vdb.query_box_summary(min_voxel, dims)
    }

    #[inline]
    pub(super) fn vdb_emissive_rules(&self) -> &voxel::EmissiveRules {
        self.vdb.emissive_rules()
    }

    #[inline]
    pub(super) fn vdb_write_chunk32(&mut self, coord: ChunkCoord, data: ChunkData) {
        self.vdb.insert_chunk32(coord, data);
    }

    #[inline]
    pub(super) fn vdb_volume_id(&self) -> u64 {
        self.vdb.volume_id()
    }

    #[inline]
    pub(super) fn vdb_commit_empty_undo(&mut self) -> EditUndo {
        self.vdb.commit_edits(&[])
    }

    pub(super) fn vdb_try_commit_edits_with_fallback(
        &mut self,
        edits: &[(WorldVoxel, VoxelSample)],
        cold_bases: &HashMap<ChunkCoord, Arc<ChunkData>>,
    ) -> Result<(EditUndo, Vec<(ChunkCoord, Arc<ChunkData>)>), DirtyBatchEnqueueError> {
        let storage = self.storage.as_deref();
        self.vdb.try_commit_edits_with_fallback(
            edits,
            |page| {
                let cc = ChunkCoord::new(page[0], page[1], page[2]);
                cold_bases.get(&cc).map(Arc::as_ref)
            },
            |staged, _| {
                if let Some(s) = storage {
                    s.try_mark_dirty_batch(staged)
                } else {
                    Ok(())
                }
            },
        )
    }

    pub(super) fn vdb_try_apply_undo_with_fallback(
        &mut self,
        undo: EditUndo,
        cold_bases: &HashMap<ChunkCoord, Arc<ChunkData>>,
    ) -> Result<Vec<(ChunkCoord, Arc<ChunkData>)>, Result<UndoConflict, DirtyBatchEnqueueError>>
    {
        let storage = self.storage.as_deref();
        self.vdb.try_apply_undo_with_fallback(
            undo,
            |page| {
                let cc = ChunkCoord::new(page[0], page[1], page[2]);
                cold_bases.get(&cc).map(Arc::as_ref)
            },
            |staged| {
                if let Some(s) = storage {
                    s.try_mark_dirty_batch(staged)
                } else {
                    Ok(())
                }
            },
        )
    }

    #[inline]
    pub(super) fn is_persisted_dirty(&self, coord: ChunkCoord) -> bool {
        self.persisted_dirty.contains(&coord)
    }

    #[inline]
    pub(super) fn is_active_dirty(&self, coord: ChunkCoord) -> bool {
        self.active_dirty_l0.contains(&coord)
    }

    #[inline]
    pub(super) fn has_active_surface_dirty_in_neighborhood(&self, coord: ChunkCoord) -> bool {
        if self.active_surface_dirty_l0.is_empty() {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz)
                        && self.active_surface_dirty_l0.contains(&nb)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(super) fn intersecting_active_dirty(
        &self,
        cmin: ChunkCoord,
        cmax: ChunkCoord,
    ) -> Vec<ChunkCoord> {
        if self.active_dirty_l0.is_empty() {
            return Vec::new();
        }
        if cmin == cmax {
            return if self.active_dirty_l0.contains(&cmin) {
                vec![cmin]
            } else {
                Vec::new()
            };
        }
        self.active_dirty_l0
            .iter()
            .copied()
            .filter(|c| {
                c.x >= cmin.x
                    && c.x <= cmax.x
                    && c.y >= cmin.y
                    && c.y <= cmax.y
                    && c.z >= cmin.z
                    && c.z <= cmax.z
            })
            .collect()
    }

    /// 折叠恢复为程序化均匀基线的活跃脏块（同步更新表面脏表、活跃脏表与 `LodOverlay`）。
    pub(super) fn fold_uniform_dirty(
        &mut self,
        coord: ChunkCoord,
        max_lod: u8,
        solid_matches_baseline: bool,
        full_matches_baseline: bool,
    ) -> Option<Vec<LodCoord>> {
        if solid_matches_baseline && self.active_surface_dirty_l0.contains(&coord) {
            self.active_surface_dirty_l0.remove(&coord);
        }
        if full_matches_baseline && self.active_dirty_l0.contains(&coord) {
            self.active_dirty_l0.remove(&coord);
            return Some(self.lod_overlay.remove_dirty_coord(coord, max_lod));
        }
        None
    }

    /// 在编辑/撤销提交后同步更新单个脏块的持久化脏标记、表面脏标记、活跃脏标记与冷保留页折叠。
    /// 若 `active_dirty_l0` 覆盖集合发生变化则返回 `true`。
    pub(super) fn sync_dirty_chunk_after_edit(
        &mut self,
        coord: ChunkCoord,
        chunk: &Arc<ChunkData>,
        affected_max_lod: u8,
        solid_matches_baseline: bool,
        full_matches_baseline: bool,
        affected: &mut Vec<LodCoord>,
        active_upsert: &mut Vec<(ChunkCoord, Arc<ChunkData>)>,
    ) -> bool {
        if self.storage.is_some() {
            self.persisted_dirty.insert(coord);
        }
        if solid_matches_baseline {
            self.active_surface_dirty_l0.remove(&coord);
        } else {
            self.active_surface_dirty_l0.insert(coord);
        }
        if full_matches_baseline {
            let coverage_changed = self.active_dirty_l0.remove(&coord);
            for lod in self
                .lod_overlay
                .remove_dirty_coord(coord, affected_max_lod)
            {
                if !affected.contains(&lod) {
                    affected.push(lod);
                }
            }
            if !self.chunks.contains_key(&coord)
                && self
                    .storage
                    .as_deref()
                    .is_none_or(|s| s.is_chunk_persisted_clean(coord))
                && self.vdb_cold_retained.remove(&coord)
            {
                if self.supply_refcounts.contains_key(&coord) {
                    self.l0_supply_chunks.insert(coord, Arc::clone(chunk));
                }
                self.vdb_present.remove(&coord);
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
            coverage_changed
        } else {
            let coverage_changed = self.active_dirty_l0.insert(coord);
            active_upsert.push((coord, Arc::clone(chunk)));
            coverage_changed
        }
    }

    pub(super) fn upsert_dirty_overlay_batch(
        &mut self,
        active_upsert: &[(ChunkCoord, Arc<ChunkData>)],
        affected_max_lod: u8,
        affected: &mut Vec<LodCoord>,
    ) {
        if active_upsert.is_empty() {
            return;
        }
        for lod in self
            .lod_overlay
            .upsert_dirty_batch(active_upsert, affected_max_lod)
        {
            if !affected.contains(&lod) {
                affected.push(lod);
            }
        }
    }

    #[inline]
    pub(super) fn chunks(&self) -> &HashMap<ChunkCoord, Arc<ChunkData>> {
        &self.chunks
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
    pub(super) fn chunks_is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    #[inline]
    pub(super) fn resident_stats(&self) -> (usize, usize, usize, usize, f64) {
        let loaded_chunks = self.chunks.len();
        let total_voxels = loaded_chunks * CHUNK_VOLUME;
        #[expect(
            clippy::cast_precision_loss,
            reason = "统计指标仅用于监控展示，不参与确定性计算"
        )]
        let bytes_per_voxel = if total_voxels > 0 {
            self.total_chunk_bytes as f64 / total_voxels as f64
        } else {
            0.0
        };
        (
            loaded_chunks,
            self.uniform_chunks,
            self.mixed_chunks,
            self.total_chunk_bytes,
            bytes_per_voxel,
        )
    }

    pub(super) fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.l0_supply_chunks.remove(&coord);
        self.vdb.insert_chunk32(coord, (*chunk).clone());
        self.vdb_present.insert(coord);
        self.vdb_cold_retained.remove(&coord);
        if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
            self.sub_chunk_stats(&prev);
        }
        self.add_chunk_stats(&chunk);
    }

    pub(super) fn sync_resident_chunk_from_vdb(
        &mut self,
        coord: ChunkCoord,
        chunk: Arc<ChunkData>,
    ) {
        self.l0_supply_chunks.remove(&coord);
        self.vdb_present.insert(coord);
        if self.chunks.contains_key(&coord) {
            self.vdb_cold_retained.remove(&coord);
            if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
                self.sub_chunk_stats(&prev);
            }
            self.add_chunk_stats(&chunk);
        } else {
            self.vdb_cold_retained.insert(coord);
        }
    }

    /// 移除视觉驻留块并同步更新驻留统计、`vdb_cold_retained` / `vdb_present`；
    /// 若该块即将从 VDB 淘汰且仍属于活跃脏块，返回需由光照子系统预存的天光列遮挡掩码。
    pub(super) fn remove_chunk(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<(Arc<ChunkData>, Option<[u64; 4]>)> {
        let prev = self.chunks.remove(&coord)?;
        self.sub_chunk_stats(&prev);
        let has_dirty_history =
            self.active_dirty_l0.contains(&coord) || self.persisted_dirty.contains(&coord);
        let keep_in_vdb = !self.is_chunk_faulted(coord)
            && has_dirty_history
            && !self
                .storage
                .as_deref()
                .is_some_and(|s| s.is_chunk_persisted_clean(coord));
        let mut sky_mask_to_cache = None;
        if keep_in_vdb {
            self.vdb_cold_retained.insert(coord);
        } else {
            // 仍属于已持久化脏块且即将从 VDB 淘汰前，预存 32 字节天光列遮挡摘要，避免同步编辑热路径回盘 load_chunk。
            if !self.is_chunk_faulted(coord) && self.active_dirty_l0.contains(&coord) {
                sky_mask_to_cache = Some(ChunkLightSummary::extract_col_blocked(&prev));
            }
            self.vdb_cold_retained.remove(&coord);
            if self.vdb_present.remove(&coord) {
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
        Some((prev, sky_mask_to_cache))
    }

    pub(super) fn evict_persisted_cold_on_flush_seq(
        &mut self,
        mut cache_sky: impl FnMut(ChunkCoord, Box<dyn FnOnce() -> [u64; 4] + '_>),
    ) {
        let Some(storage) = self.storage.as_deref() else {
            return;
        };
        let flushed_seq = storage.flushed_seq();
        if flushed_seq == self.last_evict_flushed_seq {
            return;
        }
        self.last_evict_flushed_seq = flushed_seq;
        self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
        self.evict_persisted_cold_vdb(&mut cache_sky);
    }

    pub(super) fn evict_persisted_cold_after_view_update(
        &mut self,
        mut cache_sky: impl FnMut(ChunkCoord, Box<dyn FnOnce() -> [u64; 4] + '_>),
    ) {
        if let Some(storage) = self.storage.as_deref() {
            self.last_evict_flushed_seq = storage.flushed_seq();
            self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
        }
        self.evict_persisted_cold_vdb(&mut cache_sky);
    }

    fn evict_persisted_cold_vdb(
        &mut self,
        cache_sky: &mut impl FnMut(ChunkCoord, Box<dyn FnOnce() -> [u64; 4] + '_>),
    ) {
        let Some(storage) = self.storage.as_deref() else {
            return;
        };
        if storage.is_poisoned() || self.vdb_cold_retained.is_empty() {
            return;
        }
        let to_evict: Vec<ChunkCoord> = self
            .vdb_cold_retained
            .iter()
            .copied()
            .filter(|&coord| {
                !self.chunks.contains_key(&coord)
                    && !self.supply_refcounts.contains_key(&coord)
                    && ((!(self.active_dirty_l0.contains(&coord)
                        || self.persisted_dirty.contains(&coord)))
                        || storage.is_chunk_persisted_clean(coord))
            })
            .collect();
        for coord in to_evict {
            self.vdb_cold_retained.remove(&coord);
            if self.vdb_present.remove(&coord) {
                if self.active_dirty_l0.contains(&coord) {
                    let vdb = &self.vdb;
                    cache_sky(
                        coord,
                        Box::new(move || {
                            let Some(origin) = coord.origin_voxel() else {
                                return [0; 4];
                            };
                            match vdb
                                .query_region_summary(origin, voxel::CHUNK_EDGE.into())
                                .state
                            {
                                voxel::RegionState::Empty => [0; 4],
                                voxel::RegionState::Solid(sample) => {
                                    if sample.block.0 != 0 || sample.natural.is_inside() {
                                        [u64::MAX; 4]
                                    } else {
                                        [0; 4]
                                    }
                                }
                                voxel::RegionState::Mixed => {
                                    let data = vdb.get_chunk32(coord);
                                    ChunkLightSummary::extract_col_blocked(&data)
                                }
                            }
                        }),
                    );
                }
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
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
    pub(super) fn has_l0_data_excluding_baseline(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
            || self.vdb_present.contains(&coord)
            || self.l0_supply_chunks.contains_key(&coord)
    }

    #[inline]
    pub(super) fn insert_supply_if_needed(
        &mut self,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        is_clean_baseline: bool,
    ) -> bool {
        if self.supply_refcounts.contains_key(&coord)
            && !self.vdb_present.contains(&coord)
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
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        is_clean_baseline: bool,
    ) -> Option<Arc<ChunkData>> {
        if self.supply_refcounts.contains_key(&coord)
            && !self.vdb_present.contains(&coord)
            && !self.is_chunk_faulted(coord)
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
    pub(super) fn is_chunk_faulted(&self, coord: ChunkCoord) -> bool {
        self.faulted_chunks.contains_key(&coord)
            || self
                .storage
                .as_deref()
                .is_some_and(|s| s.is_chunk_faulted(coord))
    }

    #[inline]
    pub(super) fn is_local_chunk_faulted(&self, coord: ChunkCoord) -> bool {
        self.faulted_chunks.contains_key(&coord)
    }

    #[inline]
    pub(super) fn faulted_is_empty(&self) -> bool {
        self.faulted_chunks.is_empty()
    }

    #[inline]
    pub(super) fn local_faulted_len(&self) -> usize {
        self.faulted_chunks.len()
    }

    pub(super) fn faulted_chunks(&self) -> Vec<(ChunkCoord, String)> {
        let mut out: Vec<(ChunkCoord, String)> = self
            .faulted_chunks
            .iter()
            .map(|(&c, r)| (c, r.clone()))
            .collect();
        if let Some(storage) = self.storage.as_deref() {
            for (c, r) in storage.faulted_chunks() {
                if !self.faulted_chunks.contains_key(&c) {
                    out.push((c, r));
                }
            }
        }
        out.sort_unstable_by_key(|(c, _)| (c.z, c.y, c.x));
        out
    }

    pub(super) fn has_faulted_in_chunk_box(&self, cmin: ChunkCoord, cmax: ChunkCoord) -> bool {
        let in_box = |c: ChunkCoord| {
            c.x >= cmin.x
                && c.x <= cmax.x
                && c.y >= cmin.y
                && c.y <= cmax.y
                && c.z >= cmin.z
                && c.z <= cmax.z
        };
        if self.faulted_chunks.keys().any(|&c| in_box(c)) {
            return true;
        }
        if let Some(storage) = self.storage.as_deref() {
            if cmin == cmax {
                return storage.is_chunk_faulted(cmin);
            }
            return storage.faulted_chunks().into_iter().any(|(c, _)| in_box(c));
        }
        false
    }

    pub(super) fn chunk_fault_reason(&self, coord: ChunkCoord) -> Option<String> {
        if let Some(reason) = self.faulted_chunks.get(&coord) {
            return Some(reason.clone());
        }
        self.storage.as_deref().and_then(|s| {
            if !s.is_chunk_faulted(coord) {
                return None;
            }
            Some(
                s.faulted_chunks()
                    .into_iter()
                    .find(|(c, _)| *c == coord)
                    .map_or_else(|| "storage chunk fault".to_owned(), |(_, r)| r),
            )
        })
    }

    pub(super) fn storage_fault_reason_or_default(&self, coord: ChunkCoord) -> String {
        self.storage
            .as_deref()
            .and_then(|s| {
                s.faulted_chunks()
                    .into_iter()
                    .find(|(c, _)| *c == coord)
                    .map(|(_, r)| r)
            })
            .unwrap_or_else(|| "storage chunk fault".to_owned())
    }

    pub(super) fn neighborhood_faulted_mask(&self, coord: ChunkCoord) -> u32 {
        let mut mask = self
            .storage
            .as_deref()
            .map_or(0, |s| s.faulted_neighborhood_mask(coord));
        if self.faulted_chunks.is_empty() {
            return mask;
        }
        for slot in 0..27_u32 {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            if let Some(nb) = coord.offset(dx, dy, dz)
                && self.faulted_chunks.contains_key(&nb)
            {
                mask |= 1_u32 << slot;
            }
        }
        mask
    }

    #[inline]
    pub(super) fn has_unsynced_storage_faults(&self) -> bool {
        self.storage
            .as_deref()
            .is_some_and(|s| s.faulted_seq() != self.last_synced_storage_fault_seq)
    }

    pub(super) fn claim_newly_faulted_from_storage(&mut self) -> Vec<(ChunkCoord, String)> {
        let Some(storage) = self.storage.as_deref() else {
            return Vec::new();
        };
        let seq = storage.faulted_seq();
        if seq == self.last_synced_storage_fault_seq {
            return Vec::new();
        }
        self.last_synced_storage_fault_seq = seq;
        storage
            .faulted_chunks()
            .into_iter()
            .filter(|(c, _)| !self.faulted_chunks.contains_key(c))
            .collect()
    }

    pub(super) fn mark_chunk_faulted_and_drop_cache(&mut self, coord: ChunkCoord, reason: String) {
        self.faulted_chunks.insert(coord, reason);
        self.l0_supply_chunks.remove(&coord);
    }

    pub(super) fn drop_vdb_page_for_fault(&mut self, coord: ChunkCoord) {
        self.vdb_cold_retained.remove(&coord);
        if self.vdb_present.remove(&coord) {
            self.vdb
                .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
        }
    }

    #[inline]
    pub(super) fn surface_input_rev(&self, coord: ChunkCoord) -> u64 {
        self.surface_input_revs.get(&coord).copied().unwrap_or(0)
    }

    #[inline]
    pub(super) fn bump_surface_input_rev(&mut self, coord: ChunkCoord) {
        let rev = self.next_surface_input_rev;
        self.next_surface_input_rev = self.next_surface_input_rev.wrapping_add(1);
        if self.next_surface_input_rev == 0 {
            self.next_surface_input_rev = 1;
        }
        self.surface_input_revs.insert(coord, rev);
    }

    #[inline]
    pub(super) fn lod_overlay(&self) -> &LodOverlay {
        &self.lod_overlay
    }

    #[inline]
    pub(super) fn expand_overlay_max_lod(&mut self, max_lod: u8) {
        self.lod_overlay.expand_max_lod(max_lod);
    }

    #[inline]
    pub(super) fn mark_lod_refresh(&mut self, lod: LodCoord) -> u64 {
        self.lod_overlay.mark_refresh(lod)
    }

    #[inline]
    pub(super) fn complete_lod_refresh_if_matches(&mut self, lod: LodCoord, content_rev: u64) {
        self.lod_overlay
            .complete_refresh_if_matches(lod, content_rev);
    }

    #[inline]
    pub(super) fn clear_lod_refresh(&mut self, lod: LodCoord) {
        self.lod_overlay.clear_refresh(lod);
    }

    #[inline]
    pub(super) fn prepare_lod_job(&self, coord: LodCoord) -> Option<LodOverlayJob> {
        self.lod_overlay
            .prepare_lod_job(coord, self.storage.as_ref())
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

    #[cfg(test)]
    #[inline]
    pub(super) fn evict_persisted_cold_for_test(&self, storage: &WorldStorage) {
        self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn clone_l0_mesh_closures_for_test(&self) -> HashSet<ChunkCoord> {
        self.l0_mesh_closures.clone()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_l0_mesh_closure_member(&self, coord: ChunkCoord) -> bool {
        self.l0_mesh_closures.contains(&coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn persisted_dirty_len(&self) -> usize {
        self.persisted_dirty.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn active_dirty_is_empty(&self) -> bool {
        self.active_dirty_l0.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn supply_keys_for_test(&self) -> HashSet<ChunkCoord> {
        self.l0_supply_chunks.keys().copied().collect()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn has_supply_chunk(&self, coord: ChunkCoord) -> bool {
        self.l0_supply_chunks.contains_key(&coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn supply_is_empty(&self) -> bool {
        self.l0_supply_chunks.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn supply_ref_get(&self, coord: ChunkCoord) -> Option<&u32> {
        self.supply_refcounts.get(&coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn supply_refcounts_is_empty(&self) -> bool {
        self.supply_refcounts.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_vdb_cold_retained(&self, coord: ChunkCoord) -> bool {
        self.vdb_cold_retained.contains(&coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn drop_vdb_tracking_for_test(&mut self, coord: ChunkCoord) {
        self.vdb_present.remove(&coord);
        self.vdb_cold_retained.remove(&coord);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn insert_fault_for_test(&mut self, coord: ChunkCoord, reason: String) {
        self.faulted_chunks.insert(coord, reason);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn remove_fault_for_test(&mut self, coord: ChunkCoord) {
        self.faulted_chunks.remove(&coord);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn insert_active_surface_dirty_for_test(&mut self, coord: ChunkCoord) {
        self.active_surface_dirty_l0.insert(coord);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn register_dirty_for_test(&mut self, coord: ChunkCoord, max_lod: u8) {
        self.persisted_dirty.insert(coord);
        self.active_dirty_l0.insert(coord);
        self.lod_overlay.register_stored_coords(&[coord], max_lod);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_active_surface_dirty(&self, coord: ChunkCoord) -> bool {
        self.active_surface_dirty_l0.contains(&coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn insert_supply_for_test(&mut self, coord: ChunkCoord, data: Arc<ChunkData>) {
        self.l0_supply_chunks.insert(coord, data);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn remove_supply_for_test(&mut self, coord: ChunkCoord) {
        self.l0_supply_chunks.remove(&coord);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn insert_supply_ref_for_test(&mut self, coord: ChunkCoord, count: u32) {
        self.supply_refcounts.insert(coord, count);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn remove_supply_ref_for_test(&mut self, coord: ChunkCoord) {
        self.supply_refcounts.remove(&coord);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn l0_mesh_closures_is_empty(&self) -> bool {
        self.l0_mesh_closures.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn clear_closures_and_supply_refs_for_test(&mut self) {
        self.l0_mesh_closures.clear();
        self.supply_refcounts.clear();
    }
}
