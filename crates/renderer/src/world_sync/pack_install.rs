use std::cell::RefCell;
use std::sync::{Arc, Weak};
use std::time::Instant;

use bevy::light::NotShadowCaster;
use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;
use mesher::SurfaceGeometry;
use voxel::ChunkCoord;
use world::{LightChunkUpdate, LodCoord, MAX_LOD_LEVEL, WorldStreamer};

use crate::arena::{SharedTerrainArena, TerrainSlotGpu};
use crate::arena_render::TerrainChunkDraw;
use crate::light_volume::LightVolumeState;
use crate::mesh_pack::{CHUNK_SIZE_METERS, MeshPackScratch, PackedTerrainMesh, pack_terrain_mesh};

use super::gpu_cache::{
    GpuMeshLru, InstalledChunk, PendingDespawn, PendingInstallItem, lod_dist_sq, lod_overlaps,
};
use super::swaps::SwapInstallSlot;
use super::{TerrainChunk, WorldSyncState};

const INTERACTIVE_INSTALL_COUNT_BUDGET: usize = 3;
const INTERACTIVE_INSTALL_BYTES_BUDGET: usize = 480 * 1024;
const INTERACTIVE_DESPAWN_CAP: usize = 12;
const INTERACTIVE_DESPAWN_PRESSURE_CAP: usize = 24;
const INTERACTIVE_FRAME_BUDGET_MS: f64 = 1.2;
const INTERACTIVE_HARD_BUDGET_MS: f64 = 1.5;
const COLD_LOAD_INSTALL_BATCH: usize = 128;

thread_local! {
    static PACK_SCRATCH: RefCell<MeshPackScratch> = RefCell::new(MeshPackScratch::default());
}

pub(super) struct PackDone {
    pub(super) coord: LodCoord,
    pub(super) ticket: u64,
    pub(super) packed: Option<PackedTerrainMesh>,
    pub(super) source_geom: Weak<SurfaceGeometry>,
}

#[inline]
pub(super) fn pack_with_tls(geometry: &SurfaceGeometry) -> Option<PackedTerrainMesh> {
    PACK_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            pack_terrain_mesh(geometry, &mut scratch)
        } else {
            let mut fallback = MeshPackScratch::default();
            pack_terrain_mesh(geometry, &mut fallback)
        }
    })
}

impl WorldSyncState {
    pub(super) fn apply_pack_done(&mut self, done: PackDone) {
        if self.in_flight_pack.get(&done.coord) != Some(&done.ticket) {
            return;
        }
        self.remove_in_flight_pack(done.coord);
        if let Some(&swap_id) = self.coord_to_swap.get(&done.coord)
            && let Some(batch) = self.pending_swaps.get_mut(&swap_id)
            && let Some(slot) = batch.installs.get_mut(&done.coord)
        {
            if matches!(*slot, SwapInstallSlot::Packing) {
                batch.remaining_packs -= 1;
            }
            if let Some(packed) = done.packed {
                *slot = SwapInstallSlot::Ready;
                self.insert_pending_install(
                    done.coord,
                    PendingInstallItem::Fresh {
                        packed: Box::new(packed),
                        source_geom: done.source_geom,
                    },
                );
            } else {
                *slot = SwapInstallSlot::Empty;
            }
            return;
        }
        if let Some(packed) = done.packed {
            self.insert_pending_install(
                done.coord,
                PendingInstallItem::Fresh {
                    packed: Box::new(packed),
                    source_geom: done.source_geom,
                },
            );
        } else {
            self.retire_live_chunk(done.coord);
        }
    }

    pub(super) fn cancel_pending_pack(&mut self, coord: LodCoord) {
        self.remove_pending_pack(coord);
        self.remove_in_flight_pack(coord);
        if let Some(PendingInstallItem::Restored(chunk)) = self.remove_pending_install(coord) {
            self.push_raw_pending_despawn(coord, chunk);
        }
    }

    pub(super) fn retire_live_chunk(&mut self, coord: LodCoord) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.push_pending_despawn(coord, prev);
        }
    }

    pub(super) fn retire_to_cache_or_despawn(&mut self, coord: LodCoord, chunk: InstalledChunk) {
        self.subtract_installed_stats(coord, &chunk);
        if GpuMeshLru::can_park(&chunk) {
            let entity = chunk.entity;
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
            self.pending_hide.push((coord, entity));
            for (ev_coord, old) in evicted {
                self.push_raw_pending_despawn(ev_coord, old);
            }
        } else {
            self.push_raw_pending_despawn(coord, chunk);
        }
    }

    pub(super) fn evict_gpu_lru_to_despawn(&mut self, coord: LodCoord) {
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
            self.push_raw_pending_despawn(coord, old);
        }
    }

    fn despawn_gpu_lru_immediately(
        &mut self,
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        coord: LodCoord,
    ) {
        self.pending_hide.retain(|&(c, _)| c != coord);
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
            if self.detailed_profiling {
                let despawn_t0 = Instant::now();
                commands.entity(old.entity).despawn();
                let after_despawn = Instant::now();
                self.resident_gpu_bytes -= old.gpu_bytes;
                arena.with_bridge(|b| b.free_chunk(old.slot_id, old.alloc));
                let after_remove = Instant::now();
                self.frame_profile_accum.despawn_cmd_ns = self
                    .frame_profile_accum
                    .despawn_cmd_ns
                    .saturating_add(after_despawn.duration_since(despawn_t0).as_nanos() as u64);
                self.frame_profile_accum.mesh_remove_ns = self
                    .frame_profile_accum
                    .mesh_remove_ns
                    .saturating_add(after_remove.duration_since(after_despawn).as_nanos() as u64);
                self.frame_profile_accum.entities_despawned_immediate = self
                    .frame_profile_accum
                    .entities_despawned_immediate
                    .saturating_add(1);
                self.frame_profile_accum.meshes_removed =
                    self.frame_profile_accum.meshes_removed.saturating_add(1);
            } else {
                commands.entity(old.entity).despawn();
                self.resident_gpu_bytes -= old.gpu_bytes;
                arena.with_bridge(|b| b.free_chunk(old.slot_id, old.alloc));
            }
        }
    }

    fn flush_overlapping_pending_retirements(
        &mut self,
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        coord: LodCoord,
    ) {
        if self.pending_hide.is_empty() && self.pending_despawn.is_empty() {
            return;
        }
        let profiling = self.detailed_profiling;
        let overlap_t0 = profiling.then(Instant::now);
        if !self.pending_hide.is_empty() {
            let mut idx = 0;
            while idx < self.pending_hide.len() {
                if lod_overlaps(self.pending_hide[idx].0, coord) {
                    let (hidden_coord, entity) = self.pending_hide.swap_remove(idx);
                    if let Some(entry) = self.gpu_lru.entries.get_mut(&hidden_coord)
                        && entry.chunk.entity == entity
                    {
                        let hide_t0 = profiling.then(Instant::now);
                        entry.chunk.slot_gpu.flags &= !TerrainSlotGpu::FLAG_ACTIVE;
                        arena.with_bridge(|b| {
                            b.update_slot(entry.chunk.slot_id, entry.chunk.slot_gpu)
                        });
                        commands.entity(entity).insert((
                            Visibility::Hidden,
                            TerrainChunkDraw::from_alloc(
                                entry.chunk.slot_id,
                                entry.chunk.alloc,
                                entry.chunk.casts_shadow,
                                false,
                                entry.chunk.slot_gpu.translation_scale.truncate(),
                                entry.chunk.slot_gpu.translation_scale.w,
                                entry.chunk.aabb,
                            ),
                        ));
                        if let Some(t0) = hide_t0 {
                            self.frame_profile_accum.hide_cmd_ns = self
                                .frame_profile_accum
                                .hide_cmd_ns
                                .saturating_add(t0.elapsed().as_nanos() as u64);
                            self.frame_profile_accum.entities_hidden =
                                self.frame_profile_accum.entities_hidden.saturating_add(1);
                        }
                    }
                } else {
                    idx += 1;
                }
            }
        }
        if !self.pending_despawn.is_empty() {
            let len = self.pending_despawn.len();
            for _ in 0..len {
                let Some(old) = self.pending_despawn.pop_front() else {
                    break;
                };
                if lod_overlaps(old.coord, coord) {
                    if profiling {
                        let despawn_t0 = Instant::now();
                        commands.entity(old.entity).despawn();
                        let after_despawn = Instant::now();
                        self.resident_gpu_bytes -= old.gpu_bytes;
                        arena.with_bridge(|b| b.free_chunk(old.slot_id, old.alloc));
                        let after_remove = Instant::now();
                        self.frame_profile_accum.despawn_cmd_ns =
                            self.frame_profile_accum.despawn_cmd_ns.saturating_add(
                                after_despawn.duration_since(despawn_t0).as_nanos() as u64,
                            );
                        self.frame_profile_accum.mesh_remove_ns =
                            self.frame_profile_accum.mesh_remove_ns.saturating_add(
                                after_remove.duration_since(after_despawn).as_nanos() as u64,
                            );
                        self.frame_profile_accum.entities_despawned_immediate = self
                            .frame_profile_accum
                            .entities_despawned_immediate
                            .saturating_add(1);
                        self.frame_profile_accum.meshes_removed =
                            self.frame_profile_accum.meshes_removed.saturating_add(1);
                    } else {
                        commands.entity(old.entity).despawn();
                        self.resident_gpu_bytes -= old.gpu_bytes;
                        arena.with_bridge(|b| b.free_chunk(old.slot_id, old.alloc));
                    }
                } else {
                    self.pending_despawn.push_back(old);
                }
            }
        }
        if let Some(t0) = overlap_t0 {
            self.frame_profile_accum.overlap_flush_ns = self
                .frame_profile_accum
                .overlap_flush_ns
                .saturating_add(t0.elapsed().as_nanos() as u64);
        }
    }

    pub(super) fn flush_pending_despawns(
        &mut self,
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        frame_start: Instant,
    ) {
        let profiling = self.detailed_profiling;
        for (coord, entity) in self.pending_hide.drain(..) {
            if let Some(entry) = self.gpu_lru.entries.get_mut(&coord)
                && entry.chunk.entity == entity
            {
                let hide_t0 = profiling.then(Instant::now);
                entry.chunk.slot_gpu.flags &= !TerrainSlotGpu::FLAG_ACTIVE;
                arena.with_bridge(|b| b.update_slot(entry.chunk.slot_id, entry.chunk.slot_gpu));
                commands.entity(entity).insert((
                    Visibility::Hidden,
                    TerrainChunkDraw::from_alloc(
                        entry.chunk.slot_id,
                        entry.chunk.alloc,
                        entry.chunk.casts_shadow,
                        false,
                        entry.chunk.slot_gpu.translation_scale.truncate(),
                        entry.chunk.slot_gpu.translation_scale.w,
                        entry.chunk.aabb,
                    ),
                ));
                if let Some(t0) = hide_t0 {
                    self.frame_profile_accum.hide_cmd_ns = self
                        .frame_profile_accum
                        .hide_cmd_ns
                        .saturating_add(t0.elapsed().as_nanos() as u64);
                    self.frame_profile_accum.entities_hidden =
                        self.frame_profile_accum.entities_hidden.saturating_add(1);
                }
            }
        }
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
        for (dead_coord, old) in dead {
            self.push_raw_pending_despawn(dead_coord, old);
        }

        // 分帧释放离开视距的旧区块槽位与池区间，严控主线程帧时间。
        let despawn_cap = if self.burst_load_budget {
            usize::MAX
        } else if self.pending_despawn.len() > 96 {
            INTERACTIVE_DESPAWN_PRESSURE_CAP
        } else {
            INTERACTIVE_DESPAWN_CAP
        };
        let mut despawned = 0_usize;
        while despawned < despawn_cap {
            if !self.burst_load_budget
                && despawned >= 2
                && frame_start.elapsed().as_secs_f64() * 1000.0 >= INTERACTIVE_FRAME_BUDGET_MS
            {
                break;
            }
            let Some(old) = self.pending_despawn.pop_front() else {
                break;
            };
            if profiling {
                let despawn_t0 = Instant::now();
                commands.entity(old.entity).despawn();
                let after_despawn = Instant::now();
                self.resident_gpu_bytes -= old.gpu_bytes;
                arena.with_bridge(|b| b.free_chunk(old.slot_id, old.alloc));
                let after_remove = Instant::now();
                self.frame_profile_accum.despawn_cmd_ns = self
                    .frame_profile_accum
                    .despawn_cmd_ns
                    .saturating_add(after_despawn.duration_since(despawn_t0).as_nanos() as u64);
                self.frame_profile_accum.mesh_remove_ns = self
                    .frame_profile_accum
                    .mesh_remove_ns
                    .saturating_add(after_remove.duration_since(after_despawn).as_nanos() as u64);
                self.frame_profile_accum.entities_despawned_queued = self
                    .frame_profile_accum
                    .entities_despawned_queued
                    .saturating_add(1);
                self.frame_profile_accum.meshes_removed =
                    self.frame_profile_accum.meshes_removed.saturating_add(1);
            } else {
                commands.entity(old.entity).despawn();
                self.resident_gpu_bytes -= old.gpu_bytes;
                arena.with_bridge(|b| b.free_chunk(old.slot_id, old.alloc));
            }
            despawned += 1;
        }
    }

    pub(super) fn install_ready_meshes(
        &mut self,
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        anchor: ChunkCoord,
        focus: ChunkCoord,
        frame_start: Instant,
    ) {
        if self.pending_install.is_empty() && self.pending_swaps.is_empty() {
            return;
        }
        if !self.burst_load_budget
            && frame_start.elapsed().as_secs_f64() * 1000.0 >= INTERACTIVE_HARD_BUDGET_MS
        {
            return;
        }

        let max_count = if self.burst_load_budget {
            COLD_LOAD_INSTALL_BATCH
        } else {
            INTERACTIVE_INSTALL_COUNT_BUDGET
        };

        let mut installed_this_frame = 0_usize;
        let mut installed_bytes = 0_usize;

        let profiling = self.detailed_profiling;

        // 1. 优先按距焦点由近到远提交打包全部就绪的权威原子换挡批次（单帧整批安装并退役旧网格）。
        if !self.pending_swaps.is_empty() {
            let swap_t0 = profiling.then(Instant::now);
            let mut ready_swaps: Vec<(bool, i128, u64)> = self
                .pending_swaps
                .iter()
                .filter_map(|(&id, batch)| {
                    if batch.remaining_packs != 0 {
                        return None;
                    }
                    let min_dist = batch
                        .installs
                        .keys()
                        .map(|&c| lod_dist_sq(focus, c))
                        .min()
                        .unwrap_or(0);
                    let is_coarsen = batch.installs.keys().any(|c| c.level > 0)
                        && batch.unloads.iter().any(|u| u.level == 0);
                    Some((!is_coarsen, min_dist, id))
                })
                .collect();
            ready_swaps.sort_unstable();

            for (_, _, swap_id) in ready_swaps {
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
                let (count, bytes) = self.commit_swap_batch(swap_id, commands, arena, anchor);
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

        // 2. 安装不隶属于换挡批次的独立新网格（如冷加载与远景新增块）。
        if !self.pending_install.is_empty() {
            let standalone_t0 = profiling.then(Instant::now);
            let mut candidates = std::mem::take(&mut self.candidates);
            candidates.clear();
            for &coord in self.pending_install.keys() {
                if !self.coord_to_swap.contains_key(&coord) {
                    candidates.push((lod_dist_sq(focus, coord), coord));
                }
            }
            candidates.sort_unstable();

            for &(_, coord) in &candidates {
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
                self.install_pending_item(commands, arena, anchor, coord, pending);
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
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        anchor: ChunkCoord,
        coord: LodCoord,
        pending: PendingInstallItem,
    ) {
        match pending {
            PendingInstallItem::Fresh {
                packed,
                source_geom,
            } => {
                self.install_single_mesh(commands, arena, anchor, coord, *packed, source_geom);
            }
            PendingInstallItem::Restored(mut chunk) => {
                if let Some(prev) = self.installed.remove(&coord) {
                    self.despawn_chunk_immediately(commands, arena, coord, prev);
                }
                self.flush_overlapping_pending_retirements(commands, arena, coord);
                let level = coord.level;
                let translation = Vec3::new(
                    ((coord.coord.x << level) - anchor.x) as f32 * CHUNK_SIZE_METERS,
                    ((coord.coord.y << level) - anchor.y) as f32 * CHUNK_SIZE_METERS,
                    ((coord.coord.z << level) - anchor.z) as f32 * CHUNK_SIZE_METERS,
                );
                let scale = (1_u32 << level) as f32;
                let casts_shadow =
                    self.resolve_chunk_casts_shadow(coord, chunk.enclosed_underground);
                chunk.slot_gpu.translation_scale =
                    Vec4::new(translation.x, translation.y, translation.z, scale);
                chunk.slot_gpu.flags |= TerrainSlotGpu::FLAG_ACTIVE;
                if casts_shadow {
                    chunk.slot_gpu.flags |= TerrainSlotGpu::FLAG_CASTS_SHADOW;
                } else {
                    chunk.slot_gpu.flags &= !TerrainSlotGpu::FLAG_CASTS_SHADOW;
                }
                arena.with_bridge(|b| b.update_slot(chunk.slot_id, chunk.slot_gpu));
                let mut ent = commands.entity(chunk.entity);
                ent.insert((
                    Visibility::Inherited,
                    TerrainChunkDraw::from_alloc(
                        chunk.slot_id,
                        chunk.alloc,
                        casts_shadow,
                        true,
                        translation,
                        scale,
                        chunk.aabb,
                    ),
                    Transform::from_translation(translation).with_scale(Vec3::splat(scale)),
                ));
                if casts_shadow != chunk.casts_shadow {
                    if casts_shadow {
                        ent.remove::<NotShadowCaster>();
                    } else {
                        ent.insert(NotShadowCaster);
                    }
                    chunk.casts_shadow = casts_shadow;
                }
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
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        anchor: ChunkCoord,
        coord: LodCoord,
        packed: PackedTerrainMesh,
        source_geom: Weak<SurfaceGeometry>,
    ) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.despawn_chunk_immediately(commands, arena, coord, prev);
        }
        self.flush_overlapping_pending_retirements(commands, arena, coord);

        let level = coord.level;
        let translation = Vec3::new(
            ((coord.coord.x << level) - anchor.x) as f32 * CHUNK_SIZE_METERS,
            ((coord.coord.y << level) - anchor.y) as f32 * CHUNK_SIZE_METERS,
            ((coord.coord.z << level) - anchor.z) as f32 * CHUNK_SIZE_METERS,
        );
        let scale = (1_u32 << level) as f32;
        let casts_shadow = self.resolve_chunk_casts_shadow(coord, packed.enclosed_underground);
        let spawn_t0 = self.detailed_profiling.then(Instant::now);
        let (slot_id, alloc, slot_gpu) = arena.with_bridge(|b| {
            b.upload_chunk(
                packed.vertex_bytes,
                packed.index_bytes,
                packed.vertex_count,
                packed.index_count,
                packed.index_is_u32,
                translation,
                scale,
                level,
                casts_shadow,
            )
        });
        let gpu_bytes = packed.stats.gpu_bytes;
        let mut entity_cmds = commands.spawn((
            TerrainChunk,
            TerrainChunkDraw::from_alloc(
                slot_id,
                alloc,
                casts_shadow,
                true,
                translation,
                scale,
                packed.aabb,
            ),
            packed.aabb,
            Transform::from_translation(translation).with_scale(Vec3::splat(scale)),
        ));
        if !casts_shadow {
            entity_cmds.insert(NotShadowCaster);
        }
        let entity = entity_cmds.id();
        if let Some(t0) = spawn_t0 {
            self.frame_profile_accum.mesh_add_spawn_ns = self
                .frame_profile_accum
                .mesh_add_spawn_ns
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
                entity,
                slot_id,
                alloc,
                slot_gpu,
                aabb: packed.aabb,
                enclosed_underground: packed.enclosed_underground,
                source_geom,
                input_vertices: packed.stats.input_vertices,
                output_vertices: packed.stats.output_vertices,
                triangles: packed.stats.triangle_count,
                gpu_bytes,
                casts_shadow,
            },
        );
    }

    fn add_installed_stats(&mut self, level: u8, stats: &crate::mesh_pack::VertexPackStats) {
        self.total_input_vertices += stats.input_vertices;
        self.total_output_vertices += stats.output_vertices;
        self.total_triangles += stats.triangle_count;
        self.installed_by_level[level as usize] += 1;
    }

    fn add_installed_chunk_stats(&mut self, level: u8, chunk: &InstalledChunk) {
        self.total_input_vertices += chunk.input_vertices;
        self.total_output_vertices += chunk.output_vertices;
        self.total_triangles += chunk.triangles;
        self.installed_by_level[level as usize] += 1;
    }

    /// 当帧同步提交编辑产生的光照切片、统一消费本次 `poll()` 的全部流式事件并加急同步打包脏 L0 网格。
    ///
    /// - 先同步应用 `updated_lights`，再通过 `streamer.poll()` 经与常规流式完全一致的 `apply_stream_event`
    ///   消费全部网格与光照事件（含 `LightUpdated` / `LightUnloaded`），最后一次性刷入 GPU 光照上传队列；
    /// - 仅对本轮 `poll()` 中落入 `dirty_chunks` 的 L0 网格执行当帧同步打包与原位/换挡提交，
    ///   不把远处常规流式 L0 拖入同步打包，且保留对在途 `pending_swaps` 的保守原子等待。
    #[expect(
        clippy::too_many_arguments,
        reason = "编辑热路径需要同时传入光照、脏块集合与 ECS/Arena/光照体上下文"
    )]
    pub fn apply_edit_immediately(
        &mut self,
        streamer: &mut WorldStreamer,
        updated_lights: &[LightChunkUpdate],
        dirty_chunks: &[ChunkCoord],
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        mut light_volume: Option<&mut LightVolumeState>,
        anchor: ChunkCoord,
    ) {
        for tile in updated_lights {
            self.apply_light_tile_state(tile, commands, Some(arena), light_volume.as_deref_mut());
        }

        let mut events = std::mem::take(&mut self.events);
        events.clear();
        streamer.poll(&mut events);
        self.last_stats = streamer.stats();
        self.last_storage_stats = streamer.storage_stats();
        let _ = self.sync_storage_status(streamer);
        self.streamer_idle = streamer.is_idle();
        let mut poll_dirty_geoms: std::collections::HashMap<LodCoord, Arc<SurfaceGeometry>> =
            std::collections::HashMap::new();
        for ev in events.drain(..) {
            if !dirty_chunks.is_empty() {
                match &ev {
                    world::WorldEvent::MeshReady { coord, geometry }
                        if coord.level == 0 && dirty_chunks.contains(&coord.coord) =>
                    {
                        poll_dirty_geoms.insert(*coord, Arc::clone(geometry));
                    }
                    world::WorldEvent::MeshSwap(batch) => {
                        for (coord, geometry) in &batch.install {
                            if coord.level == 0 && dirty_chunks.contains(&coord.coord) {
                                poll_dirty_geoms.insert(*coord, Arc::clone(geometry));
                            }
                        }
                        for coord in &batch.unload {
                            if coord.level == 0 {
                                poll_dirty_geoms.remove(coord);
                            }
                        }
                    }
                    world::WorldEvent::MeshUnloaded(coord) if coord.level == 0 => {
                        poll_dirty_geoms.remove(coord);
                    }
                    _ => {}
                }
            }
            self.apply_stream_event(ev, commands, Some(arena), light_volume.as_deref_mut());
        }
        if let Some(lv) = light_volume {
            lv.flush_to_render_queue();
        }
        self.events = events;

        let mut pack_targets: Vec<(LodCoord, &Arc<SurfaceGeometry>)> =
            Vec::with_capacity(poll_dirty_geoms.len());
        let mut touched_swaps = Vec::new();
        for (&coord, geometry) in &poll_dirty_geoms {
            self.cancel_pending_pack(coord);
            self.despawn_gpu_lru_immediately(commands, arena, coord);
            if let Some(swap_id) = self.find_overlapping_ancestor_swap(coord) {
                if !touched_swaps.contains(&swap_id) {
                    touched_swaps.push(swap_id);
                }
                self.coord_to_swap.insert(coord, swap_id);
                if let Some(batch) = self.pending_swaps.get_mut(&swap_id) {
                    if let Some(SwapInstallSlot::Packing) = batch.installs.get(&coord) {
                        batch.remaining_packs -= 1;
                    }
                    if batch.unloads.remove(&coord) {
                        self.pending_swap_unloads -= 1;
                    }
                    if geometry.is_empty() {
                        batch.installs.insert(coord, SwapInstallSlot::Empty);
                    } else {
                        pack_targets.push((coord, geometry));
                    }
                }
                continue;
            }
            if self.has_installed_ancestor(coord) {
                continue;
            }
            if geometry.is_empty() {
                self.despawn_live_immediately(commands, arena, coord);
            } else {
                pack_targets.push((coord, geometry));
            }
        }
        let packed_results: Vec<(LodCoord, Option<PackedTerrainMesh>, Weak<SurfaceGeometry>)> =
            if pack_targets.len() <= 1 {
                pack_targets
                    .into_iter()
                    .map(|(coord, geom)| (coord, pack_with_tls(geom), Arc::downgrade(geom)))
                    .collect()
            } else {
                AsyncComputeTaskPool::get().scope(|s| {
                    for (coord, geom) in pack_targets {
                        let weak = Arc::downgrade(geom);
                        s.spawn(async move { (coord, pack_with_tls(geom), weak) });
                    }
                })
            };
        for (coord, packed, source_geom) in packed_results {
            if let Some(&swap_id) = self.coord_to_swap.get(&coord) {
                if let Some(batch) = self.pending_swaps.get_mut(&swap_id) {
                    if let Some(packed_mesh) = packed {
                        batch.installs.insert(coord, SwapInstallSlot::Ready);
                        self.insert_pending_install(
                            coord,
                            PendingInstallItem::Fresh {
                                packed: Box::new(packed_mesh),
                                source_geom,
                            },
                        );
                    } else {
                        batch.installs.insert(coord, SwapInstallSlot::Empty);
                    }
                }
                continue;
            }
            if let Some(packed_mesh) = packed {
                self.replace_or_install_immediate(
                    commands,
                    arena,
                    anchor,
                    coord,
                    packed_mesh,
                    source_geom,
                );
            } else {
                self.despawn_live_immediately(commands, arena, coord);
            }
        }
        // 若即时编辑令所属权威换挡批次全部打包就绪，当帧整批原子提交并退役旧网格（零重叠、零空洞）。
        for swap_id in touched_swaps {
            if self
                .pending_swaps
                .get(&swap_id)
                .is_some_and(|b| b.remaining_packs == 0)
            {
                let _ = self.commit_swap_batch(swap_id, commands, arena, anchor);
            }
        }
    }

    pub(super) fn despawn_live_immediately(
        &mut self,
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        coord: LodCoord,
    ) {
        if let Some(prev) = self.installed.remove(&coord) {
            self.despawn_chunk_immediately(commands, arena, coord, prev);
        }
        self.flush_overlapping_pending_retirements(commands, arena, coord);
    }

    fn replace_or_install_immediate(
        &mut self,
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        anchor: ChunkCoord,
        coord: LodCoord,
        packed: PackedTerrainMesh,
        source_geom: Weak<SurfaceGeometry>,
    ) {
        if let Some(mut prev) = self.installed.remove(&coord) {
            self.flush_overlapping_pending_retirements(commands, arena, coord);
            self.subtract_installed_stats(coord, &prev);
            let level = coord.level;
            let translation = Vec3::new(
                ((coord.coord.x << level) - anchor.x) as f32 * CHUNK_SIZE_METERS,
                ((coord.coord.y << level) - anchor.y) as f32 * CHUNK_SIZE_METERS,
                ((coord.coord.z << level) - anchor.z) as f32 * CHUNK_SIZE_METERS,
            );
            let scale = (1_u32 << level) as f32;
            let casts_shadow = self.resolve_chunk_casts_shadow(coord, packed.enclosed_underground);
            let (new_slot_id, new_alloc, new_slot_gpu) = arena.with_bridge(|b| {
                b.free_chunk(prev.slot_id, prev.alloc);
                b.upload_chunk(
                    packed.vertex_bytes,
                    packed.index_bytes,
                    packed.vertex_count,
                    packed.index_count,
                    packed.index_is_u32,
                    translation,
                    scale,
                    level,
                    casts_shadow,
                )
            });
            let mut ent = commands.entity(prev.entity);
            ent.insert((
                TerrainChunkDraw::from_alloc(
                    new_slot_id,
                    new_alloc,
                    casts_shadow,
                    true,
                    translation,
                    scale,
                    packed.aabb,
                ),
                packed.aabb,
            ));
            if casts_shadow != prev.casts_shadow {
                if casts_shadow {
                    ent.remove::<NotShadowCaster>();
                } else {
                    ent.insert(NotShadowCaster);
                }
                prev.casts_shadow = casts_shadow;
            }
            self.add_installed_stats(coord.level, &packed.stats);
            self.resident_gpu_bytes =
                self.resident_gpu_bytes - prev.gpu_bytes + packed.stats.gpu_bytes;
            prev.slot_id = new_slot_id;
            prev.alloc = new_alloc;
            prev.slot_gpu = new_slot_gpu;
            prev.aabb = packed.aabb;
            prev.enclosed_underground = packed.enclosed_underground;
            prev.source_geom = source_geom;
            prev.input_vertices = packed.stats.input_vertices;
            prev.output_vertices = packed.stats.output_vertices;
            prev.triangles = packed.stats.triangle_count;
            prev.gpu_bytes = packed.stats.gpu_bytes;
            self.installed.insert(coord, prev);
            return;
        }
        self.install_single_mesh(commands, arena, anchor, coord, packed, source_geom);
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

    fn push_pending_despawn(&mut self, coord: LodCoord, prev: InstalledChunk) {
        self.subtract_installed_stats(coord, &prev);
        self.push_raw_pending_despawn(coord, prev);
    }

    pub(super) fn push_raw_pending_despawn(&mut self, coord: LodCoord, prev: InstalledChunk) {
        self.pending_despawn.push_back(PendingDespawn {
            coord,
            entity: prev.entity,
            slot_id: prev.slot_id,
            alloc: prev.alloc,
            slot_gpu: prev.slot_gpu,
            gpu_bytes: prev.gpu_bytes,
        });
    }

    pub(super) fn despawn_chunk_immediately(
        &mut self,
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        coord: LodCoord,
        prev: InstalledChunk,
    ) {
        self.subtract_installed_stats(coord, &prev);
        if self.detailed_profiling {
            let despawn_t0 = Instant::now();
            commands.entity(prev.entity).despawn();
            let after_despawn = Instant::now();
            self.resident_gpu_bytes -= prev.gpu_bytes;
            arena.with_bridge(|b| b.free_chunk(prev.slot_id, prev.alloc));
            let after_remove = Instant::now();
            self.frame_profile_accum.despawn_cmd_ns = self
                .frame_profile_accum
                .despawn_cmd_ns
                .saturating_add(after_despawn.duration_since(despawn_t0).as_nanos() as u64);
            self.frame_profile_accum.mesh_remove_ns = self
                .frame_profile_accum
                .mesh_remove_ns
                .saturating_add(after_remove.duration_since(after_despawn).as_nanos() as u64);
            self.frame_profile_accum.entities_despawned_immediate = self
                .frame_profile_accum
                .entities_despawned_immediate
                .saturating_add(1);
            self.frame_profile_accum.meshes_removed =
                self.frame_profile_accum.meshes_removed.saturating_add(1);
        } else {
            commands.entity(prev.entity).despawn();
            self.resident_gpu_bytes -= prev.gpu_bytes;
            arena.with_bridge(|b| b.free_chunk(prev.slot_id, prev.alloc));
        }
    }

    pub(super) fn insert_pending_pack(&mut self, coord: LodCoord, geometry: Arc<SurfaceGeometry>) {
        self.pending_pack.insert(coord, geometry);
    }

    pub(super) fn remove_pending_pack(&mut self, coord: LodCoord) -> Option<Arc<SurfaceGeometry>> {
        self.pending_pack.remove(&coord)
    }

    pub(super) fn insert_in_flight_pack(&mut self, coord: LodCoord, ticket: u64) {
        self.in_flight_pack.insert(coord, ticket);
    }

    pub(super) fn remove_in_flight_pack(&mut self, coord: LodCoord) -> Option<u64> {
        self.in_flight_pack.remove(&coord)
    }

    pub(super) fn insert_pending_install(&mut self, coord: LodCoord, item: PendingInstallItem) {
        if let Some(PendingInstallItem::Restored(chunk)) = self.pending_install.insert(coord, item)
        {
            self.push_raw_pending_despawn(coord, chunk);
        }
    }

    pub(super) fn remove_pending_install(&mut self, coord: LodCoord) -> Option<PendingInstallItem> {
        self.pending_install.remove(&coord)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn install_meshes_immediately_for_test(
        &mut self,
        ready: &[(LodCoord, Arc<SurfaceGeometry>)],
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        anchor: ChunkCoord,
    ) {
        for (coord, geom) in ready {
            if let Some(packed) = pack_with_tls(geom) {
                self.replace_or_install_immediate(
                    commands,
                    arena,
                    anchor,
                    *coord,
                    packed,
                    Arc::downgrade(geom),
                );
            } else {
                self.despawn_live_immediately(commands, arena, *coord);
            }
        }
    }
}
