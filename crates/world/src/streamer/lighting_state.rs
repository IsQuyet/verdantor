//! 光照调度子系统：独占管理 `LightWorld`、待求解光照脏块、待发送卸载与稀疏脏块天光列遮挡缓存。

use std::{
    collections::{HashMap, HashSet},
    time::{Duration, Instant},
};

use voxel::{ChunkCoord, ChunkData, VdbVolume};

use super::{DEFAULT_INTERACTIVE_LIGHT_BUDGET, LIGHT_MICRO_BATCH_SEEDS, WorldEvent, distance_sq};
use crate::{
    lighting::{ChunkLightSummary, LightChunkUpdate, LightWorld},
    lod_overlay::LodOverlay,
    storage::WorldStorage,
    worldgen::TerrainGenerator,
};

/// `relight_dirty_chunks` 所需的一组跨子系统只读体素与故障视图。
pub(super) struct SkyOcclusionContext<'a> {
    pub(super) generator: TerrainGenerator,
    pub(super) vdb: &'a VdbVolume,
    pub(super) vdb_present: &'a HashSet<ChunkCoord>,
    pub(super) chunks: &'a HashMap<ChunkCoord, std::sync::Arc<ChunkData>>,
    pub(super) supply: &'a HashMap<ChunkCoord, std::sync::Arc<ChunkData>>,
    pub(super) faulted_chunks: &'a HashMap<ChunkCoord, String>,
    pub(super) storage: Option<&'a WorldStorage>,
    pub(super) overlay: &'a LodOverlay,
}

/// 光照调度器（内部状态字段严格私有）。
pub(super) struct LightingScheduler {
    light: LightWorld,
    pending_light_dirty: Vec<ChunkCoord>,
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
            pending_light_unloads: HashSet::new(),
            dirty_sky_col_blocked: HashMap::new(),
        }
    }

    pub(super) fn clear_pending_and_sky_cache(&mut self) {
        self.pending_light_dirty.clear();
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
        self.light.upsert_summary(coord, summary)
    }

    #[inline]
    pub(super) fn upsert_summary_and_mark_dirty(
        &mut self,
        coord: ChunkCoord,
        summary: ChunkLightSummary,
    ) {
        if self.light.upsert_summary(coord, summary) {
            self.pending_light_dirty.push(coord);
        }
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
            && self.pending_light_unloads.is_empty()
            && !self.light.has_unpushed_tiles()
    }

    #[inline]
    pub(super) fn idle_progress_counts(&self) -> (usize, usize, bool) {
        (
            self.pending_light_dirty.len(),
            self.pending_light_unloads.len(),
            self.light.has_unpushed_tiles(),
        )
    }

    /// 统一天光求解入口：通过真 3D 宏壳与 `VdbVolume` 摘要共同计算未驻留上方列的天光遮挡基线，
    /// 彻底解耦 `LightWorld` 列顶入射与视觉 `L0` 驻留。返回 `(relit, newly_faulted)`。
    pub(super) fn relight_dirty_chunks(
        &mut self,
        dirty_coords: &[ChunkCoord],
        ctx: SkyOcclusionContext<'_>,
    ) -> (Vec<ChunkCoord>, Vec<(ChunkCoord, String)>) {
        if dirty_coords.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let dirty_cache = &mut self.dirty_sky_col_blocked;
        let mut newly_faulted: Vec<(ChunkCoord, String)> = Vec::new();

        let relit = self.light.relight_dirty_with_sky_occlusion(
            dirty_coords,
            |cx, cz, y_lo, y_hi_incl, beam| {
                let mut blocked = [0_u64; 4];
                let dirty_ys = ctx.overlay.dirty_ys_in_col(cx, cz);
                let mut unbacked_dirty_ys: Vec<i64> = Vec::new();

                // 1. 先叠加未驻留区间内的 VdbVolume / 热缓存 / 持久化脏块遮挡：
                //    优先 O(1) 复用缓存与 VdbVolume 区域单态摘要；故障块一律保守按全不透明遮挡并保留故障语义。
                for &cy in dirty_ys {
                    if cy < y_lo || y_hi_incl.is_some_and(|hi| cy > hi) {
                        continue;
                    }
                    let c = ChunkCoord::new(cx, cy, cz);
                    let mask = if ctx.faulted_chunks.contains_key(&c)
                        || ctx.storage.is_some_and(|s| s.is_chunk_faulted(c))
                    {
                        [u64::MAX; 4]
                    } else if let Some(&cached) = dirty_cache.get(&c) {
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
                                    let data = ctx.vdb.get_chunk32(c);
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
                            Ok(None) => {
                                // 盘上无该脏块覆写：交由下方程序化地形遮挡判定，绝不静默跳过该层。
                                unbacked_dirty_ys.push(cy);
                                [0; 4]
                            }
                            Err(err) => {
                                newly_faulted.push((c, err.to_string()));
                                [u64::MAX; 4]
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

                // 2. 对剩余仍透光的 1.0m 列，由消费方无关的真 3D 宏壳与程序化地形场计算未脏区间遮挡。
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
        );
        for &(fc, _) in &newly_faulted {
            self.dirty_sky_col_blocked.remove(&fc);
        }
        (relit, newly_faulted)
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

    /// 按显式墙钟微批预算消费待求解光照脏块，并返回需要上层补记的只读存储故障清单。
    pub(super) fn flush_pending(
        &mut self,
        budget: Option<Duration>,
        focus_chunk: ChunkCoord,
        ctx: SkyOcclusionContext<'_>,
        events: &mut Vec<WorldEvent>,
    ) -> Vec<(ChunkCoord, String)> {
        if self.pending_light_dirty.is_empty() {
            if self.light.has_unpushed_tiles() {
                let tiles = self.light.drain_unpushed_tile_updates();
                for tile in tiles {
                    self.pending_light_unloads.remove(&tile.coord);
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            return Vec::new();
        }
        let chunks = ctx.chunks;
        if budget.is_none() {
            let mut seeds = std::mem::take(&mut self.pending_light_dirty);
            seeds.retain(|c| chunks.contains_key(c) || self.light.has_column_below(*c));
            let mut newly_faulted = Vec::new();
            if !seeds.is_empty() {
                let (changed, faults) = self.relight_dirty_chunks(&seeds, ctx);
                newly_faulted = faults;
                for tile in self.collect_tile_updates(&seeds, &changed) {
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            if self.light.has_unpushed_tiles() {
                let tiles = self.light.drain_unpushed_tile_updates();
                for tile in tiles {
                    self.pending_light_unloads.remove(&tile.coord);
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            return newly_faulted;
        }

        // 交互期按距焦点从近到远消费，并以墙钟微批时间预算限流（每帧至少消化 1 批保证前向推进）。
        let mut seen = HashSet::with_capacity(self.pending_light_dirty.len());
        self.pending_light_dirty.retain(|c| {
            (chunks.contains_key(c) || self.light.has_column_below(*c)) && seen.insert(*c)
        });
        if self.pending_light_dirty.is_empty() {
            return Vec::new();
        }
        self.pending_light_dirty
            .sort_unstable_by_key(|&c| std::cmp::Reverse(distance_sq(focus_chunk, c)));

        let max_dur = budget.unwrap_or(DEFAULT_INTERACTIVE_LIGHT_BUDGET);
        let start = Instant::now();
        let mut batch = Vec::with_capacity(LIGHT_MICRO_BATCH_SEEDS);
        let mut all_faults = Vec::new();
        loop {
            batch.clear();
            while batch.len() < LIGHT_MICRO_BATCH_SEEDS {
                let Some(coord) = self.pending_light_dirty.pop() else {
                    break;
                };
                if chunks.contains_key(&coord) || self.light.has_column_below(coord) {
                    batch.push(coord);
                }
            }
            if batch.is_empty() {
                break;
            }
            let (changed, faults) = self.relight_dirty_chunks(
                &batch,
                SkyOcclusionContext {
                    generator: ctx.generator,
                    vdb: ctx.vdb,
                    vdb_present: ctx.vdb_present,
                    chunks: ctx.chunks,
                    supply: ctx.supply,
                    faulted_chunks: ctx.faulted_chunks,
                    storage: ctx.storage,
                    overlay: ctx.overlay,
                },
            );
            all_faults.extend(faults);
            for tile in self.collect_tile_updates(&batch, &changed) {
                events.push(WorldEvent::LightUpdated(tile));
            }
            if self.pending_light_dirty.is_empty() || start.elapsed() >= max_dur {
                break;
            }
        }
        all_faults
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
    pub(super) fn pending_dirty_is_empty(&self) -> bool {
        self.pending_light_dirty.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn push_pending_dirty(&mut self, coord: ChunkCoord) {
        self.pending_light_dirty.push(coord);
    }
}
