use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use bevy::prelude::{Commands, Visibility};
use mesher::SurfaceGeometry;
use voxel::ChunkCoord;
use world::{LodCoord, MAX_LOD_LEVEL, MeshSwapBatch};

use crate::arena::{SharedTerrainArena, TerrainSlotGpu};
use crate::arena_render::TerrainChunkDraw;

use super::WorldSyncState;
use super::gpu_cache::{GpuMeshLru, PendingInstallItem};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SwapInstallSlot {
    /// 等待异步打包或即时编辑同步打包。
    Packing,
    /// 已在 `pending_install` 就绪（异步/同步打包完成或 GPU LRU 零打包恢复）。
    Ready,
    /// 空几何（提交换挡时仅清理该坐标可能存在的旧实体）。
    Empty,
}

#[derive(Default)]
pub(super) struct PendingSwapBatch {
    pub(super) installs: HashMap<LodCoord, SwapInstallSlot>,
    pub(super) unloads: HashSet<LodCoord>,
    pub(super) remaining_packs: usize,
}

impl WorldSyncState {
    pub(super) fn apply_swap_batch(&mut self, batch: MeshSwapBatch) {
        let profiling = self.detailed_profiling;
        if profiling {
            self.frame_profile_accum.swap_batches_received = self
                .frame_profile_accum
                .swap_batches_received
                .saturating_add(1);
        }
        let mut merged = self.take_overlapping_swaps(&batch.install, &batch.unload);

        for (coord, geometry) in batch.install {
            let was_unloading = merged.unloads.remove(&coord);
            if was_unloading
                && !geometry.is_empty()
                && self.installed.get(&coord).is_some_and(|inst| {
                    inst.source_geom
                        .upgrade()
                        .is_some_and(|arc| Arc::ptr_eq(&arc, &geometry))
                })
            {
                // 目标坐标仍是屏幕上同一份 Arc<SurfaceGeometry>（如快速折返），直接保留在屏零重打包。
                continue;
            }
            if let Some(SwapInstallSlot::Packing) = merged.installs.remove(&coord) {
                merged.remaining_packs -= 1;
            }
            self.cancel_pending_pack(coord);

            if geometry.is_empty() {
                self.evict_gpu_lru_to_despawn(coord);
                merged.installs.insert(coord, SwapInstallSlot::Empty);
            } else {
                let mut evicted = Vec::new();
                let lru_t0 = profiling.then(Instant::now);
                let hit = self
                    .gpu_lru
                    .try_take_matching(coord, &geometry, &mut evicted);
                if let Some(t0) = lru_t0 {
                    self.frame_profile_accum.gpu_lru_ops_ns = self
                        .frame_profile_accum
                        .gpu_lru_ops_ns
                        .saturating_add(t0.elapsed().as_nanos() as u64);
                    self.frame_profile_accum.gpu_lru_evicted = self
                        .frame_profile_accum
                        .gpu_lru_evicted
                        .saturating_add(evicted.len() as u32);
                }
                for (ev_coord, old) in evicted {
                    self.push_raw_pending_despawn(ev_coord, old);
                }
                if let Some(chunk) = hit {
                    self.insert_pending_install(coord, PendingInstallItem::Restored(chunk));
                    merged.installs.insert(coord, SwapInstallSlot::Ready);
                } else {
                    self.insert_pending_pack(coord, geometry);
                    merged.installs.insert(coord, SwapInstallSlot::Packing);
                    merged.remaining_packs += 1;
                }
            }
        }

        for coord in batch.unload {
            self.chunks_unloaded_total += 1;
            if profiling {
                self.frame_profile_accum.logical_unloads_req = self
                    .frame_profile_accum
                    .logical_unloads_req
                    .saturating_add(1);
            }
            if let Some(prev_slot) = merged.installs.remove(&coord)
                && matches!(prev_slot, SwapInstallSlot::Packing)
            {
                merged.remaining_packs -= 1;
            }
            self.cancel_pending_pack(coord);
            if self.installed.contains_key(&coord) {
                if profiling {
                    self.frame_profile_accum.logical_unloads_installed = self
                        .frame_profile_accum
                        .logical_unloads_installed
                        .saturating_add(1);
                }
                merged.unloads.insert(coord);
            }
        }

        if merged.installs.is_empty() {
            for u in merged.unloads {
                if let Some(chunk) = self.installed.remove(&u) {
                    self.retire_to_cache_or_despawn(u, chunk);
                }
            }
        } else {
            self.store_swap_batch(merged);
        }
    }

    fn collect_overlapping_swap_ids(&self, coord: LodCoord, out: &mut Vec<u64>) -> u32 {
        if self.pending_swaps.is_empty() {
            return 0;
        }
        let mut cur = coord;
        loop {
            if let Some(&id) = self.coord_to_swap.get(&cur)
                && !out.contains(&id)
            {
                out.push(id);
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        let mut scans = 0_u32;
        if coord.level > 0 {
            if self.detailed_profiling {
                scans = self.coord_to_swap.len() as u32;
            }
            for (&other, &id) in &self.coord_to_swap {
                if other.level < coord.level && other.has_ancestor(coord) && !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        scans
    }

    fn find_overlapping_pending_swap<const COUNT_SCANS: bool>(
        &self,
        coord: LodCoord,
    ) -> (bool, u32) {
        if self.pending_swaps.is_empty() {
            return (false, 0);
        }
        let mut cur = coord;
        loop {
            if self.coord_to_swap.contains_key(&cur) {
                return (true, 0);
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        if coord.level > 0 {
            let mut scans = 0_u32;
            for &other in self.coord_to_swap.keys() {
                if COUNT_SCANS {
                    scans = scans.saturating_add(1);
                }
                if other.level < coord.level && other.has_ancestor(coord) {
                    return (true, scans);
                }
            }
            return (false, scans);
        }
        (false, 0)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn has_overlapping_pending_swap(&self, coord: LodCoord) -> bool {
        self.find_overlapping_pending_swap::<false>(coord).0
    }

    pub(super) fn has_overlapping_pending_swap_profiled(&mut self, coord: LodCoord) -> bool {
        if self.detailed_profiling {
            let (found, scans) = self.find_overlapping_pending_swap::<true>(coord);
            self.frame_profile_accum.swap_overlap_scans = self
                .frame_profile_accum
                .swap_overlap_scans
                .saturating_add(scans);
            found
        } else {
            self.find_overlapping_pending_swap::<false>(coord).0
        }
    }

    pub(super) fn find_overlapping_ancestor_swap(&self, coord: LodCoord) -> Option<u64> {
        if self.pending_swaps.is_empty() {
            return None;
        }
        let mut cur = coord;
        loop {
            if let Some(&id) = self.coord_to_swap.get(&cur) {
                return Some(id);
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        None
    }

    pub(super) fn take_overlapping_swaps(
        &mut self,
        install: &[(LodCoord, Arc<SurfaceGeometry>)],
        unload: &[LodCoord],
    ) -> PendingSwapBatch {
        let profiling = self.detailed_profiling;
        let mut touched_ids = Vec::new();
        let mut scans = 0_u32;
        for &(coord, _) in install {
            let s = self.collect_overlapping_swap_ids(coord, &mut touched_ids);
            if profiling {
                scans = scans.saturating_add(s);
            }
        }
        for &coord in unload {
            let s = self.collect_overlapping_swap_ids(coord, &mut touched_ids);
            if profiling {
                scans = scans.saturating_add(s);
            }
        }
        if profiling {
            self.frame_profile_accum.swap_overlap_scans = self
                .frame_profile_accum
                .swap_overlap_scans
                .saturating_add(scans);
        }
        let mut merged = PendingSwapBatch::default();
        for id in touched_ids {
            if let Some(old) = self.take_swap_batch(id) {
                if profiling {
                    self.frame_profile_accum.swap_batches_merged = self
                        .frame_profile_accum
                        .swap_batches_merged
                        .saturating_add(1);
                }
                merged.installs.extend(old.installs);
                merged.unloads.extend(old.unloads);
                merged.remaining_packs += old.remaining_packs;
            }
        }
        merged
    }

    pub(super) fn take_swap_batch(&mut self, swap_id: u64) -> Option<PendingSwapBatch> {
        let batch = self.pending_swaps.remove(&swap_id)?;
        self.pending_swap_unloads -= batch.unloads.len();
        for &c in batch.installs.keys() {
            self.coord_to_swap.remove(&c);
        }
        for &u in &batch.unloads {
            self.coord_to_swap.remove(&u);
        }
        Some(batch)
    }

    pub(super) fn store_swap_batch(&mut self, batch: PendingSwapBatch) -> u64 {
        self.next_swap_id += 1;
        let id = self.next_swap_id;
        for &c in batch.installs.keys() {
            self.coord_to_swap.insert(c, id);
        }
        for &u in &batch.unloads {
            self.coord_to_swap.insert(u, id);
        }
        self.pending_swap_unloads += batch.unloads.len();
        self.pending_swaps.insert(id, batch);
        id
    }

    #[inline]
    pub(super) fn is_pending_swap_unload(&self, coord: LodCoord) -> bool {
        self.coord_to_swap
            .get(&coord)
            .and_then(|id| self.pending_swaps.get(id))
            .is_some_and(|batch| batch.unloads.contains(&coord))
    }

    pub(super) fn commit_swap_batch(
        &mut self,
        swap_id: u64,
        commands: &mut Commands,
        arena: &SharedTerrainArena,
        anchor: ChunkCoord,
    ) -> (usize, usize) {
        let Some(batch) = self.take_swap_batch(swap_id) else {
            return (0, 0);
        };
        let profiling = self.detailed_profiling;
        if profiling {
            self.frame_profile_accum.swap_batches_committed = self
                .frame_profile_accum
                .swap_batches_committed
                .saturating_add(1);
        }
        let mut installed_count = 0_usize;
        let mut installed_bytes = 0_usize;
        for (coord, slot) in batch.installs {
            match slot {
                SwapInstallSlot::Ready => {
                    if let Some(pending) = self.remove_pending_install(coord) {
                        installed_bytes += pending.upload_bytes();
                        self.install_pending_item(commands, arena, anchor, coord, pending);
                        installed_count += 1;
                    }
                }
                SwapInstallSlot::Empty => {
                    self.despawn_live_immediately(commands, arena, coord);
                }
                SwapInstallSlot::Packing => {}
            }
        }
        for u in batch.unloads {
            if let Some(mut old) = self.installed.remove(&u) {
                if GpuMeshLru::can_park(&old) {
                    self.subtract_installed_stats(u, &old);
                    let hide_t0 = profiling.then(Instant::now);
                    old.slot_gpu.flags &= !TerrainSlotGpu::FLAG_ACTIVE;
                    arena.with_bridge(|b| b.update_slot(old.slot_id, old.slot_gpu));
                    commands.entity(old.entity).insert((
                        Visibility::Hidden,
                        TerrainChunkDraw::from_alloc(
                            old.slot_id,
                            old.alloc,
                            old.casts_shadow,
                            false,
                            old.slot_gpu.translation_scale.truncate(),
                            old.slot_gpu.translation_scale.w,
                            old.aabb,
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
                    let mut evicted = Vec::new();
                    let lru_t0 = profiling.then(Instant::now);
                    self.gpu_lru.park(u, old, &mut evicted);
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
                    for (ev_coord, ev) in evicted {
                        self.push_raw_pending_despawn(ev_coord, ev);
                    }
                } else {
                    self.despawn_chunk_immediately(commands, arena, u, old);
                }
            }
        }
        (installed_count, installed_bytes)
    }
}
