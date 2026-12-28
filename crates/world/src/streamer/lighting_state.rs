//! 光照调度子系统：独占管理 `LightWorld`、待求解光照脏块、待发送卸载与稀疏脏块天光列遮挡缓存。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use voxel::{ChunkCoord, ChunkData, VdbVolume};
use worldgen::TerrainGenerator;

use super::{LIGHT_MICRO_BATCH_SEEDS, WorldEvent, distance_sq};
use crate::{
    content::ContentRegistry,
    lighting::{ChunkLightSummary, LightChunkUpdate, LightWorld},
    lod_overlay::LodOverlay,
    storage::WorldStorage,
};

/// `relight_dirty_chunks` 所需的一组跨子系统只读体素视图。
pub(super) struct SkyOcclusionContext<'a> {
    pub(super) generator: TerrainGenerator,
    pub(super) vdb: &'a VdbVolume,
    pub(super) vdb_present: &'a HashSet<ChunkCoord>,
    pub(super) chunks: &'a HashMap<ChunkCoord, std::sync::Arc<ChunkData>>,
    pub(super) supply: &'a HashMap<ChunkCoord, std::sync::Arc<ChunkData>>,
    pub(super) storage: Option<&'a WorldStorage>,
    pub(super) overlay: &'a LodOverlay,
}

/// 光照调度器（内部状态字段严格私有）。
pub(super) struct LightingScheduler {
    light: LightWorld,
    pending_light_dirty: Vec<ChunkCoord>,
    /// 延迟到 `poll_with_budget` 按预算提取的光照摘要队列（避免主线程 `reconcile_view` / `dispatch_pending` 同步全砖解码）。
    pending_summary_extract: HashMap<ChunkCoord, Arc<ChunkData>>,
    pending_summary_order: Vec<ChunkCoord>,
    pending_summary_order_focus: Option<ChunkCoord>,
    pending_summary_order_dirty: bool,
    /// 等待在下次 `poll()` 统一发射的已卸载光照区块集合（若同一区块在 `poll()` 前重载则自动取消）。
    pending_light_unloads: HashSet<ChunkCoord>,
    /// 稀疏脏块 16×16 天光列遮挡缓存（供 `#76` 天光列顶解耦在未驻留脏块列上 O(1) 复用，编辑/撤销/折叠时失效）。
    dirty_sky_col_blocked: HashMap<ChunkCoord, [u64; 4]>,
}

impl LightingScheduler {
    pub(super) fn new() -> Self {
        Self {
            light: LightWorld::new(),
            pending_light_dirty: Vec::new(),
            pending_summary_extract: HashMap::new(),
            pending_summary_order: Vec::new(),
            pending_summary_order_focus: None,
            pending_summary_order_dirty: false,
            pending_light_unloads: HashSet::new(),
            dirty_sky_col_blocked: HashMap::new(),
        }
    }

    pub(super) fn clear_pending_and_sky_cache(&mut self) {
        self.pending_light_dirty.clear();
        self.pending_summary_extract.clear();
        self.pending_summary_order.clear();
        self.pending_summary_order_focus = None;
        self.pending_summary_order_dirty = false;
        self.pending_light_unloads.clear();
        self.dirty_sky_col_blocked.clear();
    }

    pub(super) fn clear_sky_col_cache(&mut self) {
        self.dirty_sky_col_blocked.clear();
    }

    #[inline]
    pub(super) fn invalidate_sky_col_blocked(&mut self, coord: ChunkCoord) {
        self.dirty_sky_col_blocked.remove(&coord);
    }

    #[inline]
    pub(super) fn cache_sky_col_blocked_or_compute(
        &mut self,
        coord: ChunkCoord,
        compute: impl FnOnce() -> [u64; 4],
    ) {
        self.dirty_sky_col_blocked
            .entry(coord)
            .or_insert_with(compute);
    }

    #[inline]
    pub(super) fn cancel_pending_unload(&mut self, coord: ChunkCoord) {
        self.pending_light_unloads.remove(&coord);
    }

    #[inline]
    pub(super) fn upsert_summary(&mut self, coord: ChunkCoord, summary: ChunkLightSummary) -> bool {
        self.pending_summary_extract.remove(&coord);
        self.light.upsert_summary(coord, summary)
    }

    #[inline]
    pub(super) fn upsert_summary_and_mark_dirty(
        &mut self,
        coord: ChunkCoord,
        summary: ChunkLightSummary,
    ) {
        self.pending_summary_extract.remove(&coord);
        if self.light.upsert_summary(coord, summary) {
            self.pending_light_dirty.push(coord);
        }
    }

    /// 均匀块 O(1) 原位提取摘要；混合块登记至 `pending_summary_extract` 留待 `poll_with_budget` 按预算消化。
    #[inline]
    pub(super) fn enqueue_summary_extract(
        &mut self,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        content: &ContentRegistry,
    ) {
        if data.uniform_value().is_some() {
            let summary = ChunkLightSummary::extract(&data, content);
            self.upsert_summary_and_mark_dirty(coord, summary);
        } else {
            self.pending_summary_extract.insert(coord, data);
            self.pending_summary_order_dirty = true;
        }
    }

    #[inline]
    pub(super) fn summary_col_blocked(&self, coord: ChunkCoord) -> Option<[u64; 4]> {
        self.light.summary_col_blocked(coord)
    }

    #[inline]
    pub(super) fn mark_dirty_if_column_below(&mut self, coord: ChunkCoord) {
        if self.light.has_column_below(coord) {
            self.pending_light_dirty.push(coord);
        }
    }

    #[inline]
    pub(super) fn chunk_has_rgb_or_emitters(&self, coord: ChunkCoord) -> bool {
        self.light.chunk_has_rgb_or_emitters(coord)
    }

    pub(super) fn remove_chunk(&mut self, coord: ChunkCoord) {
        self.pending_summary_extract.remove(&coord);
        let light_dirty = self.light.remove_chunk(coord);
        self.pending_light_dirty.extend(light_dirty);
        self.pending_light_unloads.insert(coord);
    }

    #[inline]
    pub(super) fn take_pending_dirty(&mut self) -> Vec<ChunkCoord> {
        std::mem::take(&mut self.pending_light_dirty)
    }

    #[inline]
    pub(super) fn sample_cell(&self, coord: ChunkCoord, cell: [usize; 3]) -> Option<[u8; 4]> {
        self.light.sample_cell(coord, cell)
    }

    #[inline]
    pub(super) fn build_tile_update(&self, coord: ChunkCoord) -> Option<LightChunkUpdate> {
        self.light.build_tile_update(coord)
    }

    #[inline]
    pub(super) fn heap_bytes(&self) -> usize {
        self.light.heap_bytes()
    }

    #[inline]
    pub(super) fn is_idle(&self) -> bool {
        self.pending_light_dirty.is_empty()
            && self.pending_summary_extract.is_empty()
            && self.pending_light_unloads.is_empty()
            && !self.light.has_unpushed_tiles()
    }

    #[inline]
    pub(super) fn idle_progress_counts(&self) -> (usize, usize, bool) {
        (
            self.pending_light_dirty.len() + self.pending_summary_extract.len(),
            self.pending_light_unloads.len(),
            self.light.has_unpushed_tiles(),
        )
    }

    /// 统一天光求解入口：通过程序化地形场与 `VdbVolume` 摘要共同计算未驻留上方列的天光遮挡基线，
    /// 彻底解耦 `LightWorld` 列顶入射与视觉 `L0` 驻留。
    pub(super) fn relight_dirty_chunks(
        &mut self,
        dirty_coords: &[ChunkCoord],
        ctx: SkyOcclusionContext<'_>,
    ) -> Vec<ChunkCoord> {
        if dirty_coords.is_empty() {
            return Vec::new();
        }
        let dirty_cache = &mut self.dirty_sky_col_blocked;

        self.light.relight_dirty_with_sky_occlusion(
            dirty_coords,
            |cx, cz, y_lo, y_hi_incl, beam| {
                let mut blocked = [0_u64; 4];
                let dirty_ys = ctx.overlay.dirty_ys_in_col(cx, cz);
                let mut unbacked_dirty_ys: Vec<i64> = Vec::new();

                for &cy in dirty_ys {
                    if cy < y_lo || y_hi_incl.is_some_and(|hi| cy > hi) {
                        continue;
                    }
                    let c = ChunkCoord::new(cx, cy, cz);
                    let mask = if let Some(&cached) = dirty_cache.get(&c) {
                        cached
                    } else if ctx.vdb_present.contains(&c) {
                        let computed = if let Some(origin) = c.origin_voxel() {
                            match ctx
                                .vdb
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
                                    let data = ctx.vdb.get_chunk_arc_or_uniform(c);
                                    ChunkLightSummary::extract_col_blocked(&data)
                                }
                            }
                        } else {
                            [0; 4]
                        };
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(data) = ctx.chunks.get(&c).or_else(|| ctx.supply.get(&c)) {
                        let computed = ChunkLightSummary::extract_col_blocked(data);
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(data) = ctx.overlay.get_cached_chunk(c) {
                        let computed = ChunkLightSummary::extract_col_blocked(&data);
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(store) = ctx.storage {
                        match store.load_chunk(c) {
                            Ok(Some(data)) => {
                                let computed = ChunkLightSummary::extract_col_blocked(&data);
                                dirty_cache.insert(c, computed);
                                computed
                            }
                            Ok(None) | Err(_) => {
                                unbacked_dirty_ys.push(cy);
                                [0; 4]
                            }
                        }
                    } else {
                        unbacked_dirty_ys.push(cy);
                        [0; 4]
                    };
                    for (dst, &m) in blocked.iter_mut().zip(mask.iter()) {
                        *dst |= m;
                    }
                    if (beam[0] & !blocked[0]) == 0
                        && (beam[1] & !blocked[1]) == 0
                        && (beam[2] & !blocked[2]) == 0
                        && (beam[3] & !blocked[3]) == 0
                    {
                        return blocked;
                    }
                }

                // 2. 对剩余仍透光的 1.0m 列，由程序化地形场计算未脏区间遮挡。
                let remaining = [
                    beam[0] & !blocked[0],
                    beam[1] & !blocked[1],
                    beam[2] & !blocked[2],
                    beam[3] & !blocked[3],
                ];
                let effective_dirty_storage: Vec<i64>;
                let effective_dirty_ys: &[i64] = if unbacked_dirty_ys.is_empty() {
                    dirty_ys
                } else {
                    effective_dirty_storage = dirty_ys
                        .iter()
                        .copied()
                        .filter(|y| !unbacked_dirty_ys.contains(y))
                        .collect();
                    &effective_dirty_storage
                };
                let proc_blocked = ctx.generator.column_procedural_sky_blocked_mask(
                    cx,
                    cz,
                    y_lo,
                    y_hi_incl,
                    effective_dirty_ys,
                    remaining,
                );
                for (dst, &m) in blocked.iter_mut().zip(proc_blocked.iter()) {
                    *dst |= m;
                }
                blocked
            },
        )
    }

    /// 收集本次光照求解后需要推送给 GPU 3D 光照体的切片（统一由 `LightWorld` 版本号与已推送版本号差异驱动）。
    pub(super) fn collect_tile_updates(
        &mut self,
        seeds: &[ChunkCoord],
        changed: &[ChunkCoord],
    ) -> Vec<LightChunkUpdate> {
        let mut tiles = Vec::with_capacity(changed.len() + seeds.len());
        for &coord in changed.iter().chain(seeds.iter()) {
            if let Some(tile) = self.light.take_tile_update_if_unpushed(coord) {
                self.pending_light_unloads.remove(&tile.coord);
                tiles.push(tile);
            }
        }
        tiles
    }

    pub(super) fn flush_pending_unloads(
        &mut self,
        events: &mut Vec<WorldEvent>,
        is_chunk_resident: impl Fn(ChunkCoord) -> bool,
    ) {
        if self.pending_light_unloads.is_empty() {
            return;
        }
        let mut unloads: Vec<ChunkCoord> = self
            .pending_light_unloads
            .drain()
            .filter(|&c| !is_chunk_resident(c))
            .collect();
        unloads.sort_unstable_by_key(|c| (c.z, c.y, c.x));
        for coord in unloads {
            events.push(WorldEvent::LightUnloaded(coord));
        }
    }

    #[inline]
    pub(super) fn pending_dirty_is_empty(&self) -> bool {
        self.pending_light_dirty.is_empty()
    }

    #[inline]
    pub(super) fn pending_summary_extract_is_empty(&self) -> bool {
        self.pending_summary_extract.is_empty()
    }

    pub(super) fn take_all_pending_summary_extract(
        &mut self,
        is_chunk_resident: impl Fn(ChunkCoord) -> bool,
    ) -> Vec<(ChunkCoord, Arc<ChunkData>)> {
        self.pending_summary_order.clear();
        self.pending_summary_order_dirty = false;
        self.pending_summary_extract
            .drain()
            .filter(|(c, _)| is_chunk_resident(*c))
            .collect()
    }

    pub(super) fn pop_nearest_pending_summary(
        &mut self,
        focus_chunk: ChunkCoord,
        is_chunk_resident: impl Fn(ChunkCoord) -> bool,
    ) -> Option<(ChunkCoord, Arc<ChunkData>)> {
        if self.pending_summary_extract.is_empty() {
            self.pending_summary_order.clear();
            self.pending_summary_order_dirty = false;
            return None;
        }
        if self.pending_summary_order_dirty || self.pending_summary_order_focus != Some(focus_chunk)
        {
            self.pending_summary_extract
                .retain(|c, _| is_chunk_resident(*c));
            self.pending_summary_order.clear();
            self.pending_summary_order
                .extend(self.pending_summary_extract.keys().copied());
            self.pending_summary_order
                .sort_unstable_by_key(|&c| std::cmp::Reverse(distance_sq(focus_chunk, c)));
            self.pending_summary_order_focus = Some(focus_chunk);
            self.pending_summary_order_dirty = false;
        }
        while let Some(coord) = self.pending_summary_order.pop() {
            if let Some(data) = self.pending_summary_extract.remove(&coord)
                && is_chunk_resident(coord)
            {
                return Some((coord, data));
            }
        }
        self.pending_summary_extract.clear();
        None
    }

    pub(super) fn take_pending_summary_entries_in_columns(
        &mut self,
        cols: &HashSet<(i64, i64)>,
    ) -> Vec<(ChunkCoord, Arc<ChunkData>)> {
        if self.pending_summary_extract.is_empty() || cols.is_empty() {
            return Vec::new();
        }
        let coords: Vec<ChunkCoord> = self
            .pending_summary_extract
            .keys()
            .copied()
            .filter(|c| cols.contains(&(c.x, c.z)))
            .collect();
        let mut out = Vec::with_capacity(coords.len());
        for c in coords {
            if let Some(data) = self.pending_summary_extract.remove(&c) {
                out.push((c, data));
            }
        }
        out
    }

    #[inline]
    pub(super) fn take_pending_summary_entry(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<Arc<ChunkData>> {
        self.pending_summary_extract.remove(&coord)
    }

    /// 推送尚未同步给 GPU 3D 光照体的已脏光照切片，并取消其待卸载标记。
    pub(super) fn drain_unpushed_tile_events(&mut self, events: &mut Vec<WorldEvent>) {
        if self.light.has_unpushed_tiles() {
            let tiles = self.light.drain_unpushed_tile_updates();
            for tile in tiles {
                self.pending_light_unloads.remove(&tile.coord);
                events.push(WorldEvent::LightUpdated(tile));
            }
        }
    }

    /// 非交互全量模式下取出并过滤所有仍有效的待求解光照种子。
    pub(super) fn take_active_pending_dirty(
        &mut self,
        is_chunk_resident: impl Fn(ChunkCoord) -> bool,
    ) -> Vec<ChunkCoord> {
        let mut seeds = std::mem::take(&mut self.pending_light_dirty);
        seeds.retain(|c| is_chunk_resident(*c) || self.light.has_column_below(*c));
        seeds
    }

    /// 交互模式下对 `pending_light_dirty` 去重、过滤并按距焦点远到近排序（便于 `pop` 近到远消费）；
    /// 返回是否仍有待消费种子。
    pub(super) fn prepare_interactive_dirty(
        &mut self,
        focus_chunk: ChunkCoord,
        is_chunk_resident: impl Fn(ChunkCoord) -> bool,
    ) -> bool {
        let mut seen = HashSet::with_capacity(self.pending_light_dirty.len());
        self.pending_light_dirty.retain(|c| {
            (is_chunk_resident(*c) || self.light.has_column_below(*c)) && seen.insert(*c)
        });
        if self.pending_light_dirty.is_empty() {
            return false;
        }
        self.pending_light_dirty
            .sort_unstable_by_key(|&c| std::cmp::Reverse(distance_sq(focus_chunk, c)));
        true
    }

    /// 从队尾弹出最多 `LIGHT_MICRO_BATCH_SEEDS` 个有效种子填入 `batch`。
    pub(super) fn pop_interactive_batch(
        &mut self,
        batch: &mut Vec<ChunkCoord>,
        is_chunk_resident: impl Fn(ChunkCoord) -> bool,
    ) {
        while batch.len() < LIGHT_MICRO_BATCH_SEEDS {
            let Some(coord) = self.pending_light_dirty.pop() else {
                break;
            };
            if is_chunk_resident(coord) || self.light.has_column_below(coord) {
                batch.push(coord);
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn light(&self) -> &LightWorld {
        &self.light
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn light_mut(&mut self) -> &mut LightWorld {
        &mut self.light
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_dirty_len(&self) -> usize {
        self.pending_light_dirty.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_summary_extract_len(&self) -> usize {
        self.pending_summary_extract.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn push_pending_dirty(&mut self, coord: ChunkCoord) {
        self.pending_light_dirty.push(coord);
    }
}
