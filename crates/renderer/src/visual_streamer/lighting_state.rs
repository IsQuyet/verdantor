//! 光照调度子系统：独占管理 `LightWorld`、待求解光照脏块、待发送卸载与稀疏脏块天光列遮挡缓存。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use content::ContentRegistry;
use voxel::{ChunkCoord, ChunkData, RegionState};
use world::VoxelWorld;
use worldgen::TerrainGenerator;

use super::{LIGHT_MICRO_BATCH_SEEDS, VisualEvent, distance_sq};
use crate::lighting::{ChunkLightSummary, LightChunkUpdate, LightWorld};

/// `relight_dirty_chunks` 所需的跨子系统只读体素视图。
pub(super) struct SkyOcclusionContext<'a> {
    pub(super) world: &'a VoxelWorld,
    pub(super) generator: TerrainGenerator,
    pub(super) chunks: &'a HashMap<ChunkCoord, Arc<ChunkData>>,
    pub(super) supply: &'a HashMap<ChunkCoord, Arc<ChunkData>>,
}

/// 光照调度器（内部状态字段严格私有）。
pub(super) struct LightingScheduler {
    light: LightWorld,
    pending_light_dirty: Vec<ChunkCoord>,
    pending_summary_extract: HashMap<ChunkCoord, Arc<ChunkData>>,
    pending_summary_order: Vec<ChunkCoord>,
    pending_summary_order_focus: Option<ChunkCoord>,
    pending_summary_order_dirty: bool,
    pending_light_unloads: HashSet<ChunkCoord>,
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

    /// 仅更新光照摘要并返回光场/不透明摘要是否发生变化，不触动全局 `pending_light_dirty`。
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
        if self.upsert_summary(coord, summary) {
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
    pub(super) fn has_column_below(&self, coord: ChunkCoord) -> bool {
        self.light.has_column_below(coord)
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

    /// 仅剔除已被本次编辑同步求解的特定种子，保留其余无关积压项原样不变。
    pub(super) fn remove_pending_dirty_set(&mut self, solved: &HashSet<ChunkCoord>) {
        if solved.is_empty() || self.pending_light_dirty.is_empty() {
            return;
        }
        self.pending_light_dirty.retain(|c| !solved.contains(c));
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

    /// 统一天光求解入口：通过程序化地形场与 `VoxelWorld` 只读摘要计算未驻留上方列的天光遮挡。
    pub(super) fn relight_dirty_chunks(
        &mut self,
        dirty_coords: &[ChunkCoord],
        ctx: SkyOcclusionContext<'_>,
    ) -> Vec<ChunkCoord> {
        if dirty_coords.is_empty() {
            return Vec::new();
        }
        let dirty_cache = &mut self.dirty_sky_col_blocked;
        let overlay = ctx.world.lod_overlay();

        self.light.relight_dirty_with_sky_occlusion(
            dirty_coords,
            |cx, cz, y_lo, y_hi_incl, beam| {
                let mut blocked = [0_u64; 4];
                let dirty_ys = overlay.dirty_ys_in_col(cx, cz);
                let mut unbacked_dirty_ys: Vec<i64> = Vec::new();

                for &cy in dirty_ys {
                    if cy < y_lo || y_hi_incl.is_some_and(|hi| cy > hi) {
                        continue;
                    }
                    let c = ChunkCoord::new(cx, cy, cz);
                    let mask = if let Some(&cached) = dirty_cache.get(&c) {
                        cached
                    } else if ctx.world.vdb_has_chunk(c) {
                        let computed = match ctx.world.query_chunk_summary(c) {
                            Ok(summary) => match summary.state {
                                RegionState::Empty => [0; 4],
                                RegionState::Solid(sample) => {
                                    if sample.block.0 != 0 || sample.natural.is_inside() {
                                        [u64::MAX; 4]
                                    } else {
                                        [0; 4]
                                    }
                                }
                                RegionState::Mixed => {
                                    ctx.world.vdb_chunk_arc(c).map_or([0; 4], |data| {
                                        ChunkLightSummary::extract_col_blocked(&data)
                                    })
                                }
                            },
                            Err(_) => [0; 4],
                        };
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(data) = ctx.chunks.get(&c).or_else(|| ctx.supply.get(&c)) {
                        let computed = ChunkLightSummary::extract_col_blocked(data);
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(data) = overlay.get_cached_chunk(c) {
                        let computed = ChunkLightSummary::extract_col_blocked(&data);
                        dirty_cache.insert(c, computed);
                        computed
                    } else if let Some(source) = ctx.world.cold_source() {
                        match source.load_chunk(c) {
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

    /// 收集本次光照求解涉及区块中尚未推送的光照切片（不抽空无关未推送切片）。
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
        events: &mut Vec<VisualEvent>,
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
            events.push(VisualEvent::LightUnloaded(coord));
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

    pub(super) fn drain_unpushed_tile_events(&mut self, events: &mut Vec<VisualEvent>) {
        if self.light.has_unpushed_tiles() {
            let tiles = self.light.drain_unpushed_tile_updates();
            for tile in tiles {
                self.pending_light_unloads.remove(&tile.coord);
                events.push(VisualEvent::LightUpdated(tile));
            }
        }
    }

    pub(super) fn take_active_pending_dirty(
        &mut self,
        is_chunk_resident: impl Fn(ChunkCoord) -> bool,
    ) -> Vec<ChunkCoord> {
        let mut seeds = std::mem::take(&mut self.pending_light_dirty);
        seeds.retain(|c| is_chunk_resident(*c) || self.light.has_column_below(*c));
        seeds
    }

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
}
