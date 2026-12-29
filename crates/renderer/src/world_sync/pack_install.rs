use std::cmp::Reverse;
use std::sync::Arc;
use std::time::Instant;

use bevy::prelude::*;
use voxel::{ChunkCoord, LodCoord, MAX_LOD_LEVEL};
use world::VoxelWorld;

use crate::arena::{SharedTerrainArena, TerrainSlotGpu};
use crate::light_volume::LightVolumeState;
use crate::lighting::LightChunkUpdate;
use crate::mesh_pack::PackedTerrainMesh;
use crate::visual_streamer::VisualStreamer;

use super::WorldSyncState;
use super::gpu_cache::{GpuMeshLru, InstalledChunk, PendingInstallItem, lod_dist_sq};

const INTERACTIVE_INSTALL_COUNT_BUDGET: usize = 3;
const INTERACTIVE_INSTALL_BYTES_BUDGET: usize = 480 * 1024;
const INTERACTIVE_FRAME_BUDGET_MS: f64 = 1.2;
const COLD_LOAD_INSTALL_BATCH: usize = 128;

impl WorldSyncState {
    #[inline]
    pub(super) fn on_insert_pending_item(&mut self, item: &PendingInstallItem) {
        if matches!(item, PendingInstallItem::Restored(_)) {
            self.pending_restored_count += 1;
        }
    }

    #[inline]
    pub(super) fn take_pending_item_restored_count(&mut self, item: &PendingInstallItem) {
        if matches!(item, PendingInstallItem::Restored(_)) {
            self.pending_restored_count -= 1;
        }
    }

    #[inline]
    pub(super) fn retire_displaced_pending_item(
        &mut self,
        item: PendingInstallItem,
        arena: Option<&SharedTerrainArena>,
    ) {
        if let PendingInstallItem::Restored(chunk) = item {
            self.pending_restored_count -= 1;
            self.free_retired_chunk(arena, *chunk);
        }
    }

    pub(super) fn cancel_pending_install(
        &mut self,
        coord: LodCoord,
        arena: Option<&SharedTerrainArena>,
    ) {
        if let Some(prev) = self.pending_install.remove(&coord) {
            self.retire_displaced_pending_item(prev, arena);
        }
    }

    pub(super) fn retire_live_chunk(
        &mut self,
        coord: LodCoord,
        arena: Option<&SharedTerrainArena>,
    ) {
        self.clear_hiz_suppression(coord);
        if let Some(prev) = self.installed.remove(&coord) {
            self.subtract_installed_stats(coord, &prev);
            self.free_retired_chunk(arena, prev);
        }
    }

    pub(super) fn retire_to_cache_or_despawn(
        &mut self,
        coord: LodCoord,
        mut chunk: InstalledChunk,
        arena: Option<&SharedTerrainArena>,
    ) {
        self.subtract_installed_stats(coord, &chunk);
        if GpuMeshLru::can_park(&chunk) {
            let hide_t0 = self.detailed_profiling.then(Instant::now);
            chunk.slot_gpu.flags &= !TerrainSlotGpu::FLAG_ACTIVE;
            if let Some(arena) = arena {
                arena.with_bridge(|b| b.update_slot(chunk.slot_id, chunk.slot_gpu));
            }
            if let Some(t0) = hide_t0 {
                self.frame_profile_accum.slot_deactivate_ns = self
                    .frame_profile_accum
                    .slot_deactivate_ns
                    .saturating_add(t0.elapsed().as_nanos() as u64);
            }
            let mut evicted = Vec::new();
            let lru_t0 = self.detailed_profiling.then(Instant::now);
            self.gpu_lru.park(coord, chunk, &mut evicted);
            if let Some(t0) = lru_t0 {
                self.frame_profile_accum.gpu_lru_ops_ns = self
                    .frame_profile_accum
                    .gpu_lru_ops_ns
                    .saturating_add(t0.elapsed().as_nanos() as u64);
                self.frame_profile_accum.gpu_lru_parked =
                    self.frame_profile_accum.gpu_lru_parked.saturating_add(1);
                self.frame_profile_accum.gpu_lru_evicted = self
                    .frame_profile_accum
                    .gpu_lru_evicted
                    .saturating_add(evicted.len() as u32);
            }
            for (_, old) in evicted {
                self.free_retired_chunk(arena, old);
            }
        } else {
            self.free_retired_chunk(arena, chunk);
        }
    }

    pub(super) fn evict_gpu_lru_to_despawn(
        &mut self,
        coord: LodCoord,
        arena: Option<&SharedTerrainArena>,
    ) {
        let lru_t0 = self.detailed_profiling.then(Instant::now);
        let removed = self.gpu_lru.remove(coord);
        if let Some(t0) = lru_t0 {
            self.frame_profile_accum.gpu_lru_ops_ns = self
                .frame_profile_accum
                .gpu_lru_ops_ns
                .saturating_add(t0.elapsed().as_nanos() as u64);
            if removed.is_some() {
                self.frame_profile_accum.gpu_lru_evicted =
                    self.frame_profile_accum.gpu_lru_evicted.saturating_add(1);
            }
        }
        if let Some(old) = removed {
            self.free_retired_chunk(arena, old);
        }
    }

    pub(super) fn sweep_dead_gpu_lru(&mut self, arena: &SharedTerrainArena) {
        let profiling = self.detailed_profiling;
        let mut dead = Vec::new();
        let lru_t0 = profiling.then(Instant::now);
        self.gpu_lru.sweep_dead_front(4, &mut dead);
        if let Some(t0) = lru_t0 {
            self.frame_profile_accum.gpu_lru_ops_ns = self
                .frame_profile_accum
                .gpu_lru_ops_ns
                .saturating_add(t0.elapsed().as_nanos() as u64);
            self.frame_profile_accum.gpu_lru_evicted = self
                .frame_profile_accum
                .gpu_lru_evicted
                .saturating_add(dead.len() as u32);
        }
        for (_, old) in dead {
            self.free_retired_chunk(Some(arena), old);
        }
    }

    pub(super) fn install_ready_meshes(
        &mut self,
        arena: &SharedTerrainArena,
        focus: ChunkCoord,
        frame_start: Instant,
    ) {
        if self.pending_install.is_empty() && self.pending_swaps.is_empty() {
            return;
        }
        // 不设前置 1.5ms 早退：即使前半帧 view/poll 超时，也保证每帧至少安装 1 个最高优就绪块/批次。

        let max_count = if self.burst_load_budget {
            COLD_LOAD_INSTALL_BATCH
        } else {
            INTERACTIVE_INSTALL_COUNT_BUDGET
        };

        let mut installed_this_frame = 0_usize;
        let mut installed_bytes = 0_usize;

        let profiling = self.detailed_profiling;

        let frustum = self.scheduling_frustum;

        // 1. 优先按视锥分层与距焦点由近到远提交全量就绪的权威原子换挡批次（单帧整批安装并退役旧网格）。
        if !self.pending_swaps.is_empty() {
            let swap_t0 = profiling.then(Instant::now);
            let mut ready_swaps: Vec<(u8, bool, i128, u64)> = self
                .pending_swaps
                .iter()
                .map(|(&id, batch)| {
                    let min_dist = batch
                        .installs
                        .keys()
                        .map(|&c| lod_dist_sq(focus, c))
                        .min()
                        .unwrap_or(0);
                    let frustum_tier = match frustum.as_ref() {
                        None => 0,
                        Some(f) => {
                            let any_in_installs =
                                batch.installs.keys().any(|&c| f.tier_for_lod(c) == 0);
                            let any_in_unloads = batch.installs.is_empty()
                                && batch.unloads.iter().any(|&c| f.tier_for_lod(c) == 0);
                            u8::from(!(any_in_installs || any_in_unloads))
                        }
                    };
                    let is_coarsen = batch.installs.keys().any(|c| c.level > 0)
                        && batch.unloads.iter().any(|u| u.level == 0);
                    (frustum_tier, !is_coarsen, min_dist, id)
                })
                .collect();
            ready_swaps.sort_unstable();

            for (_, _, _, swap_id) in ready_swaps {
                if installed_this_frame >= 1 {
                    if installed_this_frame >= max_count {
                        break;
                    }
                    if !self.burst_load_budget
                        && (installed_bytes >= INTERACTIVE_INSTALL_BYTES_BUDGET
                            || frame_start.elapsed().as_secs_f64() * 1000.0
                                >= INTERACTIVE_FRAME_BUDGET_MS)
                    {
                        break;
                    }
                }
                let (count, bytes) = self.commit_swap_batch(swap_id, arena);
                installed_this_frame += count;
                installed_bytes += bytes;
            }
            if let Some(t0) = swap_t0 {
                self.frame_profile_accum.commit_swap_ns = self
                    .frame_profile_accum
                    .commit_swap_ns
                    .saturating_add(t0.elapsed().as_nanos() as u64);
            }
        }

        // 2. 安装不隶属于换挡批次的独立新网格（视锥内粗层优先铺满地平线，再由近到远细化）。
        if !self.pending_install.is_empty() {
            let standalone_t0 = profiling.then(Instant::now);
            let mut candidates = std::mem::take(&mut self.candidates);
            candidates.clear();
            for &coord in self.pending_install.keys() {
                debug_assert!(
                    !self.coord_to_swap.contains_key(&coord),
                    "pending_install 仅存放独立非换挡条目: {coord:?}"
                );
                let frustum_tier = frustum.as_ref().map_or(0, |f| f.tier_for_lod(coord));
                candidates.push((
                    frustum_tier,
                    Reverse(coord.level),
                    lod_dist_sq(focus, coord),
                    coord,
                ));
            }
            candidates.sort_unstable();

            for &(_, _, _, coord) in &candidates {
                if !self.pending_install.contains_key(&coord) {
                    continue;
                }
                if installed_this_frame >= 1 {
                    if installed_this_frame >= max_count {
                        break;
                    }
                    if !self.burst_load_budget
                        && (installed_bytes >= INTERACTIVE_INSTALL_BYTES_BUDGET
                            || frame_start.elapsed().as_secs_f64() * 1000.0
                                >= INTERACTIVE_FRAME_BUDGET_MS)
                    {
                        break;
                    }
                }
                let Some(pending) = self.remove_pending_install(coord) else {
                    continue;
                };
                installed_bytes += pending.upload_bytes();
                self.install_pending_item(arena, coord, pending);
                installed_this_frame += 1;
            }

            candidates.clear();
            self.candidates = candidates;
            if let Some(t0) = standalone_t0 {
                self.frame_profile_accum.install_standalone_ns = self
                    .frame_profile_accum
                    .install_standalone_ns
                    .saturating_add(t0.elapsed().as_nanos() as u64);
            }
        }
    }

    pub(super) fn install_pending_item(
        &mut self,
        arena: &SharedTerrainArena,
        coord: LodCoord,
        pending: PendingInstallItem,
    ) {
        match pending {
            PendingInstallItem::Fresh(packed) => {
                self.install_single_mesh(arena, coord, packed);
            }
            PendingInstallItem::Restored(chunk) => {
                let mut chunk = *chunk;
                self.clear_hiz_suppression(coord);
                if let Some(prev) = self.installed.remove(&coord) {
                    self.retire_installed_immediately(arena, coord, prev);
                }
                let level = coord.level;
                let casts_shadow =
                    self.resolve_chunk_casts_shadow(coord, chunk.enclosed_underground);
                chunk.slot_gpu.flags |= TerrainSlotGpu::FLAG_ACTIVE;
                if casts_shadow {
                    chunk.slot_gpu.flags |= TerrainSlotGpu::FLAG_CASTS_SHADOW;
                } else {
                    chunk.slot_gpu.flags &= !TerrainSlotGpu::FLAG_CASTS_SHADOW;
                }
                chunk.casts_shadow = casts_shadow;
                chunk.installed_frame_seq = self.frame_seq;
                chunk.hiz_occluded_streak = 0;
                arena.with_bridge(|b| b.update_slot(chunk.slot_id, chunk.slot_gpu));
                self.add_installed_chunk_stats(level, &chunk);
                self.chunks_installed_total += 1;
                self.gpu_lru_restores_total += 1;
                if self.detailed_profiling {
                    self.frame_profile_accum.chunks_installed_restored = self
                        .frame_profile_accum
                        .chunks_installed_restored
                        .saturating_add(1);
                }
                self.installed.insert(coord, chunk);
            }
        }
    }

    fn install_single_mesh(
        &mut self,
        arena: &SharedTerrainArena,
        coord: LodCoord,
        packed: Arc<PackedTerrainMesh>,
    ) {
        self.clear_hiz_suppression(coord);
        if let Some(prev) = self.installed.remove(&coord) {
            self.retire_installed_immediately(arena, coord, prev);
        }

        let source_mesh = Arc::downgrade(&packed);
        let level = coord.level;
        let l0_coord = ChunkCoord::new(
            coord.coord.x << level,
            coord.coord.y << level,
            coord.coord.z << level,
        );
        let casts_shadow = self.resolve_chunk_casts_shadow(coord, packed.enclosed_underground);
        let spawn_t0 = self.detailed_profiling.then(Instant::now);
        let (slot_id, alloc, slot_gpu) = arena.with_bridge(|b| {
            b.upload_chunk(
                packed.vertex_bytes.clone(),
                packed.index_bytes.clone(),
                packed.vertex_count,
                packed.index_count,
                packed.index_is_u32,
                l0_coord,
                Vec3::from(packed.aabb.min()),
                Vec3::from(packed.aabb.max()),
                level,
                casts_shadow,
            )
        });
        let gpu_bytes = packed.stats.gpu_bytes;
        if let Some(t0) = spawn_t0 {
            self.frame_profile_accum.arena_upload_ns = self
                .frame_profile_accum
                .arena_upload_ns
                .saturating_add(t0.elapsed().as_nanos() as u64);
            self.frame_profile_accum.chunks_installed_fresh = self
                .frame_profile_accum
                .chunks_installed_fresh
                .saturating_add(1);
        }

        self.add_installed_stats(level, &packed.stats);
        self.resident_gpu_bytes += gpu_bytes;
        self.chunks_installed_total += 1;

        self.installed.insert(
            coord,
            InstalledChunk {
                slot_id,
                alloc,
                slot_gpu,
                enclosed_underground: packed.enclosed_underground,
                source_mesh,
                input_vertices: packed.stats.input_vertices,
                output_vertices: packed.stats.output_vertices,
                triangles: packed.stats.triangle_count,
                gpu_bytes,
                casts_shadow,
                installed_frame_seq: self.frame_seq,
                hiz_occluded_streak: 0,
            },
        );
    }

    fn add_installed_stats(&mut self, level: u8, stats: &crate::mesh_pack::VertexPackStats) {
        self.total_input_vertices += stats.input_vertices;
        self.total_output_vertices += stats.output_vertices;
        self.total_triangles += stats.triangle_count;
        self.installed_by_level[level as usize] += 1;
    }

    pub(super) fn add_installed_chunk_stats(&mut self, level: u8, chunk: &InstalledChunk) {
        self.total_input_vertices += chunk.input_vertices;
        self.total_output_vertices += chunk.output_vertices;
        self.total_triangles += chunk.triangles;
        self.installed_by_level[level as usize] += 1;
    }

    /// 当帧同步提交编辑产生的光照切片、统一消费本次 `poll()` 的全部流式事件并加急提交脏 L0 网格。
    ///
    /// - 先同步应用 `updated_lights`，再通过 `streamer.poll()` 经与常规流式完全一致的 `apply_stream_event`
    ///   消费全部网格与光照事件（含 `LightUpdated` / `LightUnloaded`），最后一次性刷入 GPU 光照上传队列；
    /// - 对落入 `dirty_chunks` 且已进入独立 `pending_install` 或所属 `pending_swaps` 批次的 L0 网格，
    ///   当帧绕过数量预算立即安装或整批原子提交，同时保留未就绪兄弟块由 `VisualStreamer` 暂存的保守原子契约。
    pub fn apply_edit_immediately(
        &mut self,
        world: &VoxelWorld,
        streamer: &mut VisualStreamer,
        updated_lights: &[LightChunkUpdate],
        dirty_chunks: &[ChunkCoord],
        arena: &SharedTerrainArena,
        mut light_volume: Option<&mut LightVolumeState>,
    ) {
        for tile in updated_lights {
            self.apply_light_tile_state(tile, Some(arena), light_volume.as_deref_mut());
        }

        let mut events = std::mem::take(&mut self.events);
        events.clear();
        streamer.poll(world, &mut events);
        self.last_stats = streamer.stats();
        self.streamer_idle = streamer.is_idle();
        for ev in events.drain(..) {
            self.apply_stream_event(ev, Some(arena), light_volume.as_deref_mut());
        }
        if let Some(lv) = light_volume {
            lv.flush_to_render_queue();
        }
        self.events = events;

        let mut touched_swaps = Vec::new();
        for &c in dirty_chunks {
            let coord = LodCoord::l0(c);
            if let Some(&swap_id) = self.coord_to_swap.get(&coord) {
                if !touched_swaps.contains(&swap_id) {
                    touched_swaps.push(swap_id);
                }
                continue;
            }
            if self.has_installed_ancestor(coord) {
                continue;
            }
            if let Some(pending) = self.remove_pending_install(coord) {
                self.install_pending_item(arena, coord, pending);
            }
        }
        for swap_id in touched_swaps {
            let _ = self.commit_swap_batch(swap_id, arena);
        }
    }

    pub(super) fn retire_live_immediately(&mut self, arena: &SharedTerrainArena, coord: LodCoord) {
        self.clear_hiz_suppression(coord);
        if let Some(prev) = self.installed.remove(&coord) {
            self.retire_installed_immediately(arena, coord, prev);
        }
    }

    fn has_installed_ancestor(&self, lod: LodCoord) -> bool {
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            if self.installed.contains_key(&cur) {
                return true;
            }
        }
        false
    }

    pub(super) fn subtract_installed_stats(&mut self, coord: LodCoord, prev: &InstalledChunk) {
        self.total_input_vertices -= prev.input_vertices;
        self.total_output_vertices -= prev.output_vertices;
        self.total_triangles -= prev.triangles;
        self.installed_by_level[coord.level as usize] -= 1;
    }

    pub(super) fn free_retired_chunk(
        &mut self,
        arena: Option<&SharedTerrainArena>,
        prev: InstalledChunk,
    ) {
        self.resident_gpu_bytes -= prev.gpu_bytes;
        if let Some(arena) = arena {
            let remove_t0 = self.detailed_profiling.then(Instant::now);
            arena.with_bridge(|b| b.free_chunk(prev.slot_id, prev.alloc));
            if let Some(t0) = remove_t0 {
                self.frame_profile_accum.arena_free_ns = self
                    .frame_profile_accum
                    .arena_free_ns
                    .saturating_add(t0.elapsed().as_nanos() as u64);
                self.frame_profile_accum.chunks_unloaded_immediate = self
                    .frame_profile_accum
                    .chunks_unloaded_immediate
                    .saturating_add(1);
            }
        }
    }

    pub(super) fn retire_installed_immediately(
        &mut self,
        arena: &SharedTerrainArena,
        coord: LodCoord,
        prev: InstalledChunk,
    ) {
        self.subtract_installed_stats(coord, &prev);
        self.free_retired_chunk(Some(arena), prev);
    }

    pub(super) fn insert_pending_install(
        &mut self,
        coord: LodCoord,
        item: PendingInstallItem,
        arena: Option<&SharedTerrainArena>,
    ) {
        self.on_insert_pending_item(&item);
        if let Some(prev) = self.pending_install.insert(coord, item) {
            self.retire_displaced_pending_item(prev, arena);
        }
    }

    pub(super) fn remove_pending_install(&mut self, coord: LodCoord) -> Option<PendingInstallItem> {
        let item = self.pending_install.remove(&coord)?;
        self.take_pending_item_restored_count(&item);
        Some(item)
    }

    #[cfg(test)]
    pub(crate) fn install_meshes_for_test(
        &mut self,
        ready: &[(LodCoord, Arc<mesher::SurfaceGeometry>)],
        arena: &SharedTerrainArena,
    ) {
        let mut scratch = crate::mesh_pack::MeshPackScratch::default();
        for (coord, geom) in ready {
            if let Some(packed) = crate::mesh_pack::pack_terrain_mesh(geom, &mut scratch) {
                self.install_single_mesh(arena, *coord, Arc::new(packed));
            } else {
                self.retire_live_immediately(arena, *coord);
            }
        }
    }
}
