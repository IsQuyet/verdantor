//! L0 供给闭包队列、邻域组装与驻留维护。

use std::sync::Arc;

use voxel::{ChunkCoord, ChunkData, VoxelSample};

use crate::{
    lighting::ChunkLightSummary,
    lod::{LodCoord, MAX_LOD_LEVEL},
    mesh_cache::L0GeometryStamp,
    streamer::{
        L0NeighborSlots, WorldStreamer,
        delivery_key::{DeliveredNode, DeliveryKey},
        load_or_generate_chunk,
    },
};

impl WorldStreamer {
    #[inline]
    pub(in crate::streamer) fn is_desired(&self, lod: LodCoord) -> bool {
        self.scheduling.lod_tree().is_desired(lod)
    }

    #[inline]
    pub(in crate::streamer) fn is_delivered(&self, lod: LodCoord) -> bool {
        self.delivery.is_delivered(lod)
    }

    pub(in crate::streamer) fn find_delivered_ancestor(&self, lod: LodCoord) -> Option<LodCoord> {
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            if self.is_delivered(cur) {
                return Some(cur);
            }
        }
        None
    }

    pub(in crate::streamer) fn find_desired_ancestor(&self, lod: LodCoord) -> Option<LodCoord> {
        self.scheduling
            .lod_tree()
            .find_desired_ancestor(lod, self.config.max_lod)
    }

    /// 唯一写入在屏 `delivered` 表的权威入口，同步维护 `empty_stale_refine_candidates` 与 `pending_spec_updates`。
    pub(in crate::streamer) fn upsert_delivered(
        &mut self,
        lod: LodCoord,
        node: DeliveredNode,
    ) -> Option<DeliveredNode> {
        let prev = self.delivery.insert_delivered(lod, node);
        if prev.is_none() {
            self.on_lod_delivered(lod);
        }
        if lod.level > 0 {
            let _ = self.sync_pending_spec_update(lod);
        }
        prev
    }

    pub(in crate::streamer) fn remove_delivered(&mut self, lod: LodCoord) -> Option<DeliveredNode> {
        let removed = self.delivery.remove_delivered(lod);
        if removed.is_some() {
            self.on_lod_unloaded(lod);
        }
        removed
    }

    pub(in crate::streamer) fn enqueue_gen(
        &mut self,
        coord: ChunkCoord,
        high_priority: bool,
    ) -> bool {
        if self.residency.has_chunk(coord) || self.scheduling.has_in_flight_gen(coord) {
            return false;
        }
        self.scheduling.enqueue_gen(coord, high_priority)
    }

    pub(in crate::streamer) fn sort_pending_gen(&mut self) {
        self.scheduling.sort_pending_gen();
    }

    pub(super) fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        self.scheduling.pop_pending_gen()
    }

    #[inline]
    pub(super) fn has_l0_chunk_data(&self, coord: ChunkCoord) -> bool {
        self.residency.has_l0_data_excluding_baseline(coord)
            || self.clean_uniform_baseline_chunk(coord).is_some()
    }

    pub(super) fn is_ready_to_mesh(&self, coord: ChunkCoord) -> bool {
        if self.scheduling.has_in_flight_mesh(coord) {
            return false;
        }
        if !self.scheduling.lod_tree().contains_l0(coord) && !self.physics.has_demand(coord) {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if !self.has_l0_chunk_data(nb) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(super) fn ensure_closure_gen_queued(
        &mut self,
        coord: ChunkCoord,
        high_priority: bool,
    ) -> bool {
        let mut need_sort = false;
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if !self.has_l0_chunk_data(nb) {
                        need_sort |= self.enqueue_gen(nb, high_priority);
                    }
                }
            }
        }
        need_sort
    }

    pub(super) fn register_l0_closure(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        let _ = self.residency.register_l0_closure(coord);
        self.ensure_closure_gen_queued(coord, high_priority)
    }

    pub(super) fn unregister_l0_closure(&mut self, coord: ChunkCoord) {
        let released = self.residency.unregister_l0_closure(coord);
        for nb in released {
            if !self.scheduling.lod_tree().contains_l0(nb)
                && !self.scheduling.hysteresis_contains(nb)
            {
                self.scheduling.remove_in_flight_gen(nb);
                self.scheduling.clear_priority_gen(nb);
            }
        }
    }

    pub(in crate::streamer) fn schedule_l0_mesh_deferred(
        &mut self,
        coord: ChunkCoord,
        high_priority: bool,
    ) -> bool {
        if self.scheduling.has_in_flight_mesh(coord) {
            return false;
        }
        if high_priority {
            self.physics.mark_priority_mesh(coord);
        }
        let need_sort = self.register_l0_closure(coord, high_priority);
        if self.is_ready_to_mesh(coord) {
            self.scheduling.mark_mesh_ready(coord);
        } else {
            self.scheduling.mark_mesh_needs(coord);
        }
        need_sort
    }

    pub(in crate::streamer) fn schedule_l0_mesh(&mut self, coord: ChunkCoord, high_priority: bool) {
        if self.schedule_l0_mesh_deferred(coord, high_priority) {
            self.sort_pending_gen();
        }
    }

    pub(in crate::streamer) fn cancel_l0_mesh(&mut self, coord: ChunkCoord) {
        self.scheduling.remove_pending_mesh(coord);
        self.physics.clear_priority_mesh(coord);
        self.unregister_l0_closure(coord);
    }

    pub(in crate::streamer) fn wake_waiting_l0_meshes_for_data(&mut self, coord: ChunkCoord) {
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if self.scheduling.needs_mesh_contains(nb) && self.is_ready_to_mesh(nb) {
                        self.scheduling.mark_mesh_ready(nb);
                    }
                }
            }
        }
    }

    /// 安装已加载的 `L0` 区块（先执行基线均匀脏块折叠，再按最新真实状态决定视觉驻留/供给留存并唤醒等待邻块）。
    /// 若实际写入视觉 `chunks` 与 `light`，返回 `true`。
    pub(in crate::streamer) fn install_loaded_l0_chunk(
        &mut self,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        summary: ChunkLightSummary,
    ) -> bool {
        self.maybe_fold_loaded_uniform_dirty(coord, &data);
        self.install_loaded_l0_chunk_folded(coord, data, summary)
    }

    pub(in crate::streamer) fn install_loaded_l0_chunk_folded(
        &mut self,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        summary: ChunkLightSummary,
    ) -> bool {
        let target_if_desired = self
            .scheduling
            .lod_tree()
            .contains_l0(coord)
            .then(|| self.desired_delivery_key(LodCoord::l0(coord)));
        if matches!(target_if_desired, Some(DeliveryKey::L0Pruned { .. })) {
            let is_clean = self.clean_uniform_baseline_chunk(coord).is_some();
            self.residency
                .insert_supply_if_needed(coord, data, is_clean);
            self.wake_waiting_l0_meshes_for_data(coord);
            return false;
        }
        self.insert_chunk(coord, data);
        self.lighting.upsert_summary_and_mark_dirty(coord, summary);
        if let Some(target) = target_if_desired {
            let lod = LodCoord::l0(coord);
            match target {
                DeliveryKey::L0Pruned { .. } => unreachable!("已前置处理 L0Pruned"),
                DeliveryKey::L0MacroShell { field_mode } => {
                    if !self.is_delivered_or_staged_matching(lod, target) {
                        if let Some(geom) = self.scheduling.cache_get_l0_shell(coord, field_mode) {
                            self.cancel_l0_mesh(coord);
                            self.scheduling.remove_in_flight_mesh(coord);
                            self.release_visual_full_l0_slot(coord);
                            self.stage_node(lod, target, geom);
                        } else if !self.is_in_flight_key_current(lod) {
                            self.scheduling.remove_in_flight_mesh(coord);
                            self.scheduling.mark_mesh_ready(coord);
                        }
                    }
                    self.wake_waiting_l0_meshes_for_data(coord);
                    return true;
                }
                DeliveryKey::L0Full { input_rev } => {
                    let expected = L0GeometryStamp::new(input_rev);
                    let slot_state = self
                        .physics
                        .slot_clone_if_stamp(coord, expected)
                        .map(|(geom, visual_held, _)| (visual_held, geom));
                    match slot_state {
                        Some((true, _)) if self.is_delivered_or_staged_matching(lod, target) => {}
                        Some((_, geom)) => {
                            self.cancel_l0_mesh(coord);
                            self.scheduling.remove_in_flight_mesh(coord);
                            let phys_held = self.physics.has_demand(coord);
                            self.install_complete_l0_slot(coord, &geom, expected, true, phys_held);
                            self.stage_node(lod, target, geom);
                        }
                        None => {
                            if !self.is_in_flight_key_current(lod) {
                                self.scheduling.remove_in_flight_mesh(coord);
                                self.schedule_l0_mesh(coord, self.physics.has_demand(coord));
                            }
                        }
                    }
                }
                DeliveryKey::Coarse { .. } => unreachable!("L0 节点的 DeliveryKey 必为 L0 变体"),
            }
        }
        self.wake_waiting_l0_meshes_for_data(coord);
        true
    }

    #[inline]
    pub(in crate::streamer) fn surface_input_rev(&self, coord: ChunkCoord) -> u64 {
        self.residency.surface_input_rev(coord)
    }

    pub(in crate::streamer) fn bump_surface_input_revs(
        &mut self,
        coords: impl IntoIterator<Item = ChunkCoord>,
    ) {
        for coord in coords {
            self.residency.bump_surface_input_rev(coord);
            self.scheduling.cache_invalidate(LodCoord::l0(coord));
            self.mark_staged_l0_invalidated(coord);
        }
    }

    #[inline]
    pub(super) fn clean_uniform_baseline_chunk(&self, coord: ChunkCoord) -> Option<VoxelSample> {
        if self.residency.is_active_dirty(coord) || self.residency.is_persisted_dirty(coord) {
            return None;
        }
        self.classify_chunk_uniform_cached(coord)
    }

    pub(super) fn collect_l0_neighborhood_ready(
        &self,
        coord: ChunkCoord,
    ) -> [Option<Arc<ChunkData>>; 27] {
        std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let nb = coord.offset(dx, dy, dz)?;
            if let Some(chunk) = self.residency.chunk(nb) {
                return Some(Arc::clone(chunk));
            }
            if self.residency.vdb_contains(nb) {
                return Some(self.residency.vdb_get_chunk_arc_or_uniform(nb));
            }
            if let Some(chunk) = self.residency.get_supply_chunk(nb) {
                return Some(Arc::clone(chunk));
            }
            self.clean_uniform_baseline_chunk(nb)
                .map(|uni| self.residency.uniform_chunk_arc(uni))
        })
    }

    fn resolve_l0_chunk_sync(&self, coord: ChunkCoord) -> Arc<ChunkData> {
        if let Some(chunk) = self.residency.chunk(coord) {
            return Arc::clone(chunk);
        }
        if self.residency.vdb_contains(coord) {
            return self.residency.vdb_get_chunk_arc_or_uniform(coord);
        }
        if let Some(chunk) = self.residency.get_supply_chunk(coord) {
            return Arc::clone(chunk);
        }
        if let Some(uni) = self.clean_uniform_baseline_chunk(coord) {
            return self.residency.uniform_chunk_arc(uni);
        }
        load_or_generate_chunk(self.residency.storage_ref(), &self.generator, coord)
    }

    pub(in crate::streamer) fn collect_l0_neighborhood_sync(
        &self,
        coord: ChunkCoord,
    ) -> L0NeighborSlots {
        std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let nb = coord.offset(dx, dy, dz)?;
            Some(self.resolve_l0_chunk_sync(nb))
        })
    }

    pub(in crate::streamer) fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.lighting.cancel_pending_unload(coord);
        self.residency.insert_chunk(coord, chunk);
    }

    pub(in crate::streamer) fn sync_resident_chunk_from_vdb(
        &mut self,
        coord: ChunkCoord,
        chunk: Arc<ChunkData>,
    ) {
        self.residency.sync_resident_chunk_from_vdb(coord, chunk);
    }

    pub(in crate::streamer) fn remove_chunk(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<Arc<ChunkData>> {
        let (prev, sky_mask) = self.residency.remove_chunk(coord)?;
        if let Some(mask) = sky_mask {
            self.lighting
                .cache_sky_col_blocked_or_compute(coord, || mask);
        }
        self.lighting.remove_chunk(coord);
        Some(prev)
    }
}
