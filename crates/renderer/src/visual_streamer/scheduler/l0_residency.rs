//! 视觉 L0 供给闭包队列、邻域组装与缓存维护。

use std::sync::Arc;

use voxel::{ChunkCoord, ChunkData, LodCoord, MAX_LOD_LEVEL, VoxelSample};
use world::VoxelWorld;

use crate::{
    lighting::ChunkLightSummary,
    mesh_cache::{CachedMesh, L0GeometryStamp},
    visual_streamer::{
        L0NeighborSlots, VisualStreamer,
        delivery_key::{DeliveredNode, DeliveryKey},
        load_or_generate_chunk_with_tag,
        residency::ChunkGenOrigin,
        volume_state::{NodeVolumeTag, VISUAL_SURFACE_DETAIL_BAND_VOXELS, l0_nb_slot_bit},
    },
};

impl VisualStreamer {
    #[inline]
    pub(in crate::visual_streamer) fn is_desired(&self, lod: LodCoord) -> bool {
        self.scheduling.lod_tree().is_desired(lod)
    }

    #[inline]
    pub(in crate::visual_streamer) fn is_delivered(&self, lod: LodCoord) -> bool {
        self.delivery.is_delivered(lod)
    }

    pub(in crate::visual_streamer) fn find_delivered_ancestor(
        &self,
        lod: LodCoord,
    ) -> Option<LodCoord> {
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            if self.is_delivered(cur) {
                return Some(cur);
            }
        }
        None
    }

    pub(in crate::visual_streamer) fn find_desired_ancestor(
        &self,
        lod: LodCoord,
    ) -> Option<LodCoord> {
        self.scheduling
            .lod_tree()
            .find_desired_ancestor(lod, self.config.max_lod)
    }

    /// 唯一写入在屏 `delivered` 表的视觉入口，同步维护空祖先候选与 `pending_spec_updates`。
    pub(in crate::visual_streamer) fn upsert_delivered(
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

    pub(in crate::visual_streamer) fn remove_delivered(
        &mut self,
        lod: LodCoord,
    ) -> Option<DeliveredNode> {
        let removed = self.delivery.remove_delivered(lod);
        if removed.is_some() {
            self.on_lod_unloaded(lod);
        }
        removed
    }

    #[inline]
    pub(in crate::visual_streamer) fn enqueue_gen(&mut self, coord: ChunkCoord) -> bool {
        if self.residency.has_chunk(coord) || self.scheduling.has_in_flight_gen(coord) {
            return false;
        }
        self.scheduling.enqueue_gen(coord)
    }

    #[inline]
    pub(in crate::visual_streamer) fn sort_pending_gen(&mut self) {
        self.scheduling.sort_pending_gen();
    }

    #[inline]
    pub(super) fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        self.scheduling.pop_pending_gen()
    }

    #[inline]
    pub(super) fn has_l0_chunk_data(&self, world: &VoxelWorld, coord: ChunkCoord) -> bool {
        self.residency.has_l0_data_excluding_baseline(world, coord)
            || self.clean_uniform_baseline_chunk(world, coord).is_some()
    }

    pub(super) fn is_ready_to_mesh(&self, world: &VoxelWorld, coord: ChunkCoord) -> bool {
        if self.scheduling.has_in_flight_mesh(coord) {
            return false;
        }
        if !self.scheduling.lod_tree().contains_l0(coord) {
            return false;
        }
        if !self.has_l0_chunk_data(world, coord) {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if self.is_l0_neighbor_unevaluated(world, nb) {
                        continue;
                    }
                    if !self.has_l0_chunk_data(world, nb) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(super) fn ensure_closure_gen_queued(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> bool {
        let mut need_sort = false;
        if !self.has_l0_chunk_data(world, coord) {
            need_sort |= self.enqueue_gen(coord);
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if self.is_l0_neighbor_unevaluated(world, nb) {
                        continue;
                    }
                    if !self.has_l0_chunk_data(world, nb) {
                        need_sort |= self.enqueue_gen(nb);
                    }
                }
            }
        }
        need_sort
    }

    pub(super) fn unregister_l0_closure(&mut self, coord: ChunkCoord) {
        let released = self.residency.unregister_l0_closure(coord);
        self.cleanup_released_supply_refs(released);
    }

    fn cleanup_released_supply_refs(&mut self, released: Vec<ChunkCoord>) {
        for nb in released {
            if !self.scheduling.lod_tree().contains_l0(nb)
                && !self.scheduling.hysteresis_contains(nb)
            {
                self.scheduling.remove_in_flight_gen(nb);
                self.scheduling.remove_pending_gen_fast(nb);
            }
        }
    }

    pub(in crate::visual_streamer) fn schedule_l0_mesh_deferred(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> bool {
        if self.scheduling.has_in_flight_mesh(coord) {
            return false;
        }
        if self
            .node_volume_tag(world, LodCoord::l0(coord))
            .is_unevaluated()
        {
            self.cancel_l0_mesh(coord);
            return false;
        }
        let (uneval_mask, active_mask) = self.l0_neighbor_masks(world, coord);
        let (_, released) = self
            .residency
            .register_l0_closure_with_mask(coord, active_mask);
        self.cleanup_released_supply_refs(released);

        let mut need_sort = false;
        let mut ready = self.scheduling.lod_tree().contains_l0(coord);
        if !self.has_l0_chunk_data(world, coord) {
            ready = false;
            need_sort |= self.enqueue_gen(coord);
        }
        for slot in 0..27_usize {
            if slot == 13 {
                continue;
            }
            let bit = 1_u32 << l0_nb_slot_bit(slot);
            if (uneval_mask & bit) != 0 {
                continue;
            }
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let Some(nb) = coord.offset(dx, dy, dz) else {
                continue;
            };
            if !self.has_l0_chunk_data(world, nb) {
                ready = false;
                need_sort |= self.enqueue_gen(nb);
            }
        }
        if ready {
            self.scheduling.mark_mesh_ready(coord);
        } else {
            self.scheduling.mark_mesh_needs(coord);
        }
        need_sort
    }

    pub(in crate::visual_streamer) fn schedule_l0_mesh(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) {
        if self.schedule_l0_mesh_deferred(world, coord) {
            self.sort_pending_gen();
        }
    }

    pub(in crate::visual_streamer) fn cancel_l0_mesh(&mut self, coord: ChunkCoord) {
        self.scheduling.remove_pending_mesh(coord);
        self.unregister_l0_closure(coord);
    }

    pub(in crate::visual_streamer) fn wake_waiting_l0_meshes_for_data(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) {
        self.wake_waiting_l0_neighbors_for_data(world, coord, true);
    }

    fn wake_waiting_l0_neighbors_for_data(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
        include_self: bool,
    ) {
        if self.scheduling.needs_mesh_is_empty() {
            return;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if !include_self && dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if self.scheduling.needs_mesh_contains(nb) && self.is_ready_to_mesh(world, nb) {
                        self.scheduling.mark_mesh_ready(nb);
                    }
                }
            }
        }
    }

    /// 安装已加载的视觉 `L0` 区块快照，写入光照摘要并尝试复用 LRU 几何或排队构网。
    pub(in crate::visual_streamer) fn install_loaded_l0_chunk(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        summary: Option<ChunkLightSummary>,
        gen_origin: ChunkGenOrigin,
    ) {
        let target_if_desired = self
            .scheduling
            .lod_tree()
            .contains_l0(coord)
            .then(|| self.desired_delivery_key(world, LodCoord::l0(coord)));
        if let Some(s) = summary {
            self.insert_chunk_with_origin(coord, data, gen_origin);
            self.lighting.upsert_summary_and_mark_dirty(coord, s);
        } else {
            self.lighting
                .enqueue_summary_extract(coord, Arc::clone(&data), &self.content);
            self.insert_chunk_with_origin(coord, data, gen_origin);
        }
        let mut scheduled_self = false;
        if let Some(target) = target_if_desired {
            let lod = LodCoord::l0(coord);
            let DeliveryKey::L0Full {
                input_rev,
                volume_tag,
            } = target
            else {
                unreachable!("L0 节点的 DeliveryKey 必为 L0Full");
            };
            if !self.is_delivered_or_staged_matching(lod, target) {
                if let CachedMesh::Hit(mesh) = self
                    .scheduling
                    .cache_get_l0(coord, L0GeometryStamp::new(input_rev, volume_tag))
                {
                    self.cancel_l0_mesh(coord);
                    self.scheduling.remove_in_flight_mesh(coord);
                    self.stage_node(world, lod, target, mesh);
                } else if !self.is_in_flight_key_current(world, lod) {
                    self.scheduling.remove_in_flight_mesh(coord);
                    self.schedule_l0_mesh(world, coord);
                    scheduled_self = true;
                }
            }
        }
        self.wake_waiting_l0_neighbors_for_data(world, coord, !scheduled_self);
    }

    #[inline]
    pub(in crate::visual_streamer) fn clean_uniform_baseline_chunk(
        &self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> Option<VoxelSample> {
        if world.has_active_dirty_l0(coord) || world.has_persisted_dirty(coord) {
            return None;
        }
        match self.node_volume_tag(world, LodCoord::l0(coord)) {
            NodeVolumeTag::Unevaluated => Some(self.generator.rock_sample()),
            NodeVolumeTag::SurfaceBand => self.classify_macro_chunk_uniform_with_band_cached(
                coord,
                VISUAL_SURFACE_DETAIL_BAND_VOXELS,
            ),
            NodeVolumeTag::FullVolume | NodeVolumeTag::ActiveShell { .. } => {
                self.classify_chunk_uniform_cached(coord)
            }
        }
    }

    pub(super) fn try_collect_l0_neighborhood_ready(
        &self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> Option<L0NeighborSlots> {
        if self.scheduling.has_in_flight_mesh(coord)
            || !self.scheduling.lod_tree().contains_l0(coord)
        {
            return None;
        }
        let mut slots: L0NeighborSlots = [const { None }; 27];
        for (slot, dst) in slots.iter_mut().enumerate() {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let Some(nb) = coord.offset(dx, dy, dz) else {
                continue;
            };
            if slot != 13 && self.is_l0_neighbor_unevaluated(world, nb) {
                *dst = Some(self.residency.conservative_solid_rock_chunk());
            } else if let Some(chunk) = self.residency.chunk(nb) {
                *dst = Some(Arc::clone(chunk));
            } else if let Some(vdb_chunk) = world.vdb_chunk_arc(nb) {
                *dst = Some(vdb_chunk);
            } else if let Some(chunk) = self.residency.get_supply_chunk(nb) {
                *dst = Some(Arc::clone(chunk));
            } else {
                let uni = self.clean_uniform_baseline_chunk(world, nb)?;
                *dst = Some(self.residency.uniform_chunk_arc(uni));
            }
        }
        Some(slots)
    }

    pub(in crate::visual_streamer) fn resolve_l0_chunk_sync(
        &self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> Arc<ChunkData> {
        if let Some(chunk) = self.residency.chunk(coord) {
            return Arc::clone(chunk);
        }
        if let Some(vdb_chunk) = world.vdb_chunk_arc(coord) {
            return vdb_chunk;
        }
        if let Some(chunk) = self.residency.get_supply_chunk(coord) {
            return Arc::clone(chunk);
        }
        if let Some(uni) = self.clean_uniform_baseline_chunk(world, coord) {
            return self.residency.uniform_chunk_arc(uni);
        }
        let tag = self
            .effective_l0_gen_tag(world, coord)
            .unwrap_or(NodeVolumeTag::FullVolume);
        load_or_generate_chunk_with_tag(
            world.cold_source().map(Arc::as_ref),
            &self.generator,
            coord,
            tag,
        )
        .0
    }

    pub(in crate::visual_streamer) fn collect_l0_neighborhood_sync(
        &self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> L0NeighborSlots {
        std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let nb = coord.offset(dx, dy, dz)?;
            if slot != 13 && self.is_l0_neighbor_unevaluated(world, nb) {
                Some(self.residency.conservative_solid_rock_chunk())
            } else {
                Some(self.resolve_l0_chunk_sync(world, nb))
            }
        })
    }

    #[inline]
    pub(in crate::visual_streamer) fn insert_chunk_with_origin(
        &mut self,
        coord: ChunkCoord,
        chunk: Arc<ChunkData>,
        origin: ChunkGenOrigin,
    ) {
        self.scheduling.remove_pending_gen_fast(coord);
        self.lighting.cancel_pending_unload(coord);
        self.residency
            .insert_chunk_with_origin(coord, chunk, origin);
    }

    #[inline]
    pub(in crate::visual_streamer) fn sync_resident_chunk(
        &mut self,
        coord: ChunkCoord,
        chunk: Arc<ChunkData>,
    ) {
        self.residency.sync_resident_chunk(coord, chunk);
    }

    pub(in crate::visual_streamer) fn remove_chunk(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
    ) -> Option<Arc<ChunkData>> {
        let cached_col = self.lighting.summary_col_blocked(coord);
        let (prev, sky_mask) = self.residency.remove_chunk(world, coord, cached_col)?;
        if let Some(mask) = sky_mask {
            self.lighting
                .cache_sky_col_blocked_or_compute(coord, || mask);
        }
        self.lighting.remove_chunk(coord);
        Some(prev)
    }
}
