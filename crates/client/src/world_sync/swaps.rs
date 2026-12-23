use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use bevy::prelude::{Assets, Commands, Mesh, Visibility};
use mesher::SurfaceGeometry;
use voxel::ChunkCoord;
use world::{LodCoord, MAX_LOD_LEVEL, MeshSwapBatch};

use crate::material::SharedTerrainMaterial;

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
                let hit = self
                    .gpu_lru
                    .try_take_matching(coord, &geometry, &mut evicted);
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
            if let Some(prev_slot) = merged.installs.remove(&coord)
                && matches!(prev_slot, SwapInstallSlot::Packing)
            {
                merged.remaining_packs -= 1;
            }
            self.cancel_pending_pack(coord);
            if self.installed.contains_key(&coord) {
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

    fn collect_overlapping_swap_ids(&self, coord: LodCoord, out: &mut Vec<u64>) {
        if self.pending_swaps.is_empty() {
            return;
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
        if coord.level > 0 {
            for (&other, &id) in &self.coord_to_swap {
                if other.level < coord.level && other.has_ancestor(coord) && !out.contains(&id) {
                    out.push(id);
                }
            }
        }
    }

    pub(super) fn has_overlapping_pending_swap(&self, coord: LodCoord) -> bool {
        if self.pending_swaps.is_empty() {
            return false;
        }
        let mut cur = coord;
        loop {
            if self.coord_to_swap.contains_key(&cur) {
                return true;
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
        if coord.level > 0 {
            for &other in self.coord_to_swap.keys() {
                if other.level < coord.level && other.has_ancestor(coord) {
                    return true;
                }
            }
        }
        false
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
        let mut touched_ids = Vec::new();
        for &(coord, _) in install {
            self.collect_overlapping_swap_ids(coord, &mut touched_ids);
        }
        for &coord in unload {
            self.collect_overlapping_swap_ids(coord, &mut touched_ids);
        }
        let mut merged = PendingSwapBatch::default();
        for id in touched_ids {
            if let Some(old) = self.take_swap_batch(id) {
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
        meshes: &mut Assets<Mesh>,
        shared_mat: &SharedTerrainMaterial,
        anchor: ChunkCoord,
    ) -> (usize, usize) {
        let Some(batch) = self.take_swap_batch(swap_id) else {
            return (0, 0);
        };
        let mut installed_count = 0_usize;
        let mut installed_bytes = 0_usize;
        for (coord, slot) in batch.installs {
            match slot {
                SwapInstallSlot::Ready => {
                    if let Some(pending) = self.remove_pending_install(coord) {
                        installed_bytes += pending.upload_bytes();
                        self.install_pending_item(
                            commands, meshes, shared_mat, anchor, coord, pending,
                        );
                        installed_count += 1;
                    }
                }
                SwapInstallSlot::Empty => {
                    self.despawn_live_immediately(commands, meshes, coord);
                }
                SwapInstallSlot::Packing => {}
            }
        }
        for u in batch.unloads {
            if let Some(old) = self.installed.remove(&u) {
                if GpuMeshLru::can_park(&old) {
                    self.subtract_installed_stats(u, &old);
                    commands.entity(old.entity).insert(Visibility::Hidden);
                    let mut evicted = Vec::new();
                    self.gpu_lru.park(u, old, &mut evicted);
                    for (ev_coord, ev) in evicted {
                        self.push_raw_pending_despawn(ev_coord, ev);
                    }
                } else {
                    self.despawn_chunk_immediately(commands, meshes, u, old);
                }
            }
        }
        (installed_count, installed_bytes)
    }
}
