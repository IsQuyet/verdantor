//! L0 供给闭包队列、存储故障同步、邻域组装与驻留/冷盘淘汰维护。

use std::sync::Arc;

use voxel::{ChunkCoord, ChunkData, VoxelSample};

use crate::{
    lighting::ChunkLightSummary,
    lod::{LodCoord, MAX_LOD_LEVEL},
    mesh_cache::L0GeometryStamp,
    streamer::{
        L0NeighborSlots, ReadySyncL0Neighborhood, WorldStreamer,
        delivery_key::{DeliveredNode, DeliveryKey},
        distance_sq, load_or_generate_chunk,
    },
};

impl WorldStreamer {
    #[inline]
    pub(in crate::streamer) fn is_desired(&self, lod: LodCoord) -> bool {
        self.lod_tree.is_desired(lod)
    }

    #[inline]
    pub(in crate::streamer) fn is_delivered(&self, lod: LodCoord) -> bool {
        self.delivered[lod.level as usize].contains_key(&lod.coord)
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
        self.lod_tree
            .find_desired_ancestor(lod, self.config.max_lod)
    }

    /// 唯一写入在屏 `delivered` 表的权威入口，同步维护 `empty_stale_refine_candidates` 与 `pending_spec_updates`。
    pub(in crate::streamer) fn upsert_delivered(
        &mut self,
        lod: LodCoord,
        node: DeliveredNode,
    ) -> Option<DeliveredNode> {
        debug_assert!(
            (lod.level == 0) == !matches!(node.key, DeliveryKey::Coarse { .. }),
            "DeliveryKey 变体必须与 LodCoord 层级一致: {lod:?} vs {:?}",
            node.key
        );
        if lod.level > 0 {
            if node.non_empty {
                self.empty_stale_refine_candidates.remove(&lod);
            } else if self.stale_delivered.contains(&lod) {
                self.empty_stale_refine_candidates.insert(lod);
                self.transitions.empty_retire_dirty = true;
            }
        }
        let prev = self.delivered[lod.level as usize].insert(lod.coord, node);
        if prev.is_none() {
            self.on_lod_delivered(lod);
        }
        if lod.level > 0 {
            let _ = self.sync_pending_spec_update(lod);
        }
        prev
    }

    pub(in crate::streamer) fn remove_delivered(&mut self, lod: LodCoord) -> Option<DeliveredNode> {
        if lod.level > 0 {
            if self.pending_spec_updates.remove(&lod) {
                self.coarsening_priorities_dirty = true;
            }
            self.empty_stale_refine_candidates.remove(&lod);
        }
        let removed = self.delivered[lod.level as usize].remove(&lod.coord);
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
        if self.is_chunk_faulted(coord)
            || self.chunks.contains_key(&coord)
            || self.in_flight_gen.contains_key(&coord)
        {
            return false;
        }
        if high_priority {
            self.priority_gen.insert(coord);
        }
        if self.pending_gen_set.insert(coord) {
            let prio = self.priority_gen.contains(&coord);
            self.pending_gen
                .push((prio, distance_sq(self.focus_chunk, coord), coord));
            return true;
        }
        if high_priority {
            for (prio, _, c) in &mut self.pending_gen {
                if *c == coord {
                    if !*prio {
                        *prio = true;
                        return true;
                    }
                    break;
                }
            }
        }
        false
    }

    pub(in crate::streamer) fn sort_pending_gen(&mut self) {
        self.pending_gen
            .sort_unstable_by_key(|&(prio, dist2, _)| (prio, std::cmp::Reverse(dist2)));
    }

    pub(super) fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        let (_, _, coord) = self.pending_gen.pop()?;
        self.pending_gen_set.remove(&coord);
        Some(coord)
    }

    #[inline]
    pub(super) fn has_l0_chunk_data(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
            || self.vdb_present.contains(&coord)
            || self.l0_supply_chunks.contains_key(&coord)
            || self.clean_uniform_baseline_chunk(coord).is_some()
    }

    pub(super) fn is_ready_to_mesh(&self, coord: ChunkCoord) -> bool {
        if self.in_flight_mesh.contains_key(&coord) || self.is_chunk_faulted(coord) {
            return false;
        }
        if !self.lod_tree.contains_l0(coord) && !self.physics_l0_demand.contains_key(&coord) {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if !self.is_chunk_faulted(nb) && !self.has_l0_chunk_data(nb) {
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
                    if !self.is_chunk_faulted(nb) && !self.has_l0_chunk_data(nb) {
                        need_sort |= self.enqueue_gen(nb, high_priority);
                    }
                }
            }
        }
        need_sort
    }

    pub(super) fn register_l0_closure(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        if self.l0_mesh_closures.insert(coord) {
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if let Some(nb) = coord.offset(dx, dy, dz) {
                            *self.supply_refcounts.entry(nb).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        self.ensure_closure_gen_queued(coord, high_priority)
    }

    pub(super) fn unregister_l0_closure(&mut self, coord: ChunkCoord) {
        if !self.l0_mesh_closures.remove(&coord) {
            return;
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
                        if !self.lod_tree.contains_l0(nb) && !self.hysteresis_l0.contains(&nb) {
                            self.in_flight_gen.remove(&nb);
                            self.priority_gen.remove(&nb);
                        }
                    }
                }
            }
        }
    }

    pub(in crate::streamer) fn schedule_l0_mesh_deferred(
        &mut self,
        coord: ChunkCoord,
        high_priority: bool,
    ) -> bool {
        if self.is_chunk_faulted(coord) || self.in_flight_mesh.contains_key(&coord) {
            return false;
        }
        if high_priority {
            self.priority_l0_mesh.insert(coord);
        }
        let need_sort = self.register_l0_closure(coord, high_priority);
        if self.is_ready_to_mesh(coord) {
            self.needs_mesh.remove(&coord);
            self.ready_mesh.insert(coord);
        } else {
            self.ready_mesh.remove(&coord);
            self.needs_mesh.insert(coord);
        }
        need_sort
    }

    pub(in crate::streamer) fn schedule_l0_mesh(&mut self, coord: ChunkCoord, high_priority: bool) {
        if self.schedule_l0_mesh_deferred(coord, high_priority) {
            self.sort_pending_gen();
        }
    }

    pub(in crate::streamer) fn cancel_l0_mesh(&mut self, coord: ChunkCoord) {
        self.needs_mesh.remove(&coord);
        self.ready_mesh.remove(&coord);
        self.priority_l0_mesh.remove(&coord);
        self.unregister_l0_closure(coord);
    }

    pub(in crate::streamer) fn wake_waiting_l0_meshes_for_data(&mut self, coord: ChunkCoord) {
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if self.needs_mesh.contains(&nb) && self.is_ready_to_mesh(nb) {
                        self.needs_mesh.remove(&nb);
                        self.ready_mesh.insert(nb);
                    }
                }
            }
        }
    }

    pub(super) fn record_faulted_from_storage(&mut self, coord: ChunkCoord) {
        if self.faulted_chunks.contains_key(&coord) {
            return;
        }
        let reason = self
            .storage
            .as_deref()
            .and_then(|s| {
                s.faulted_chunks()
                    .into_iter()
                    .find(|(c, _)| *c == coord)
                    .map(|(_, r)| r)
            })
            .unwrap_or_else(|| "storage chunk fault".to_owned());
        self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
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
            .lod_tree
            .contains_l0(coord)
            .then(|| self.desired_delivery_key(LodCoord::l0(coord)));
        if matches!(target_if_desired, Some(DeliveryKey::L0Pruned { .. })) {
            if self.supply_refcounts.contains_key(&coord)
                && !self.vdb_present.contains(&coord)
                && !self.chunks.contains_key(&coord)
                && self.clean_uniform_baseline_chunk(coord).is_none()
            {
                self.l0_supply_chunks.insert(coord, data);
            }
            self.wake_waiting_l0_meshes_for_data(coord);
            return false;
        }
        self.insert_chunk(coord, data);
        if self.light.upsert_summary(coord, summary) {
            self.pending_light_dirty.push(coord);
        }
        if let Some(target) = target_if_desired {
            let lod = LodCoord::l0(coord);
            match target {
                DeliveryKey::L0Pruned { .. } => unreachable!("已前置处理 L0Pruned"),
                DeliveryKey::L0MacroShell { field_mode } => {
                    if !self.is_delivered_or_staged_matching(lod, target) {
                        if let Some(geom) = self.mesh_cache.get_l0_shell(coord, field_mode) {
                            self.cancel_l0_mesh(coord);
                            self.in_flight_mesh.remove(&coord);
                            self.release_visual_full_l0_slot(coord);
                            self.stage_node(lod, target, geom);
                        } else if !self.is_in_flight_key_current(lod) {
                            self.in_flight_mesh.remove(&coord);
                            self.needs_mesh.remove(&coord);
                            self.ready_mesh.insert(coord);
                        }
                    }
                    self.wake_waiting_l0_meshes_for_data(coord);
                    return true;
                }
                DeliveryKey::L0Full { input_rev } => {
                    let expected = L0GeometryStamp::new(input_rev);
                    let slot_state = self.l0_geometries.get(&coord).map(|slot| {
                        (
                            slot.visual_held,
                            slot.stamp == expected,
                            Arc::clone(&slot.geometry),
                            slot.stamp,
                        )
                    });
                    match slot_state {
                        Some((true, true, _, _))
                            if self.is_delivered_or_staged_matching(lod, target) => {}
                        Some((_, true, geom, stamp)) => {
                            self.cancel_l0_mesh(coord);
                            self.in_flight_mesh.remove(&coord);
                            let phys_held = self.physics_l0_demand.contains_key(&coord);
                            self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                            self.stage_node(lod, target, geom);
                        }
                        _ => {
                            if !self.is_in_flight_key_current(lod) {
                                self.in_flight_mesh.remove(&coord);
                                self.schedule_l0_mesh(
                                    coord,
                                    self.physics_l0_demand.contains_key(&coord),
                                );
                            }
                        }
                    }
                }
                DeliveryKey::L0FaultDegraded { .. } => {
                    if !self.is_delivered_or_staged_matching(lod, target)
                        && !self.is_in_flight_key_current(lod)
                    {
                        self.in_flight_mesh.remove(&coord);
                        self.schedule_l0_mesh(coord, false);
                    }
                }
                DeliveryKey::Coarse { .. } => unreachable!("L0 节点的 DeliveryKey 必为 L0 变体"),
            }
        }
        self.wake_waiting_l0_meshes_for_data(coord);
        true
    }

    #[inline]
    pub(in crate::streamer) fn has_unsynced_storage_faults(&self) -> bool {
        self.storage
            .as_deref()
            .is_some_and(|s| s.faulted_seq() != self.last_synced_storage_fault_seq)
    }

    /// 同步 `WorldStorage` 通过只读冷查询或后台刷盘新登记的故障块进入流式状态机。
    /// 正常健康路径仅做一次无锁原子读比较，零开销。
    pub(in crate::streamer) fn sync_storage_faults(&mut self) -> bool {
        let Some(storage) = self.storage.as_deref() else {
            return false;
        };
        let seq = storage.faulted_seq();
        if seq == self.last_synced_storage_fault_seq {
            return false;
        }
        self.last_synced_storage_fault_seq = seq;
        let newly_faulted: Vec<(ChunkCoord, String)> = storage
            .faulted_chunks()
            .into_iter()
            .filter(|(c, _)| !self.faulted_chunks.contains_key(c))
            .collect();
        if newly_faulted.is_empty() {
            return false;
        }
        for (coord, reason) in &newly_faulted {
            self.record_faulted_chunk_and_refresh_neighbors(*coord, reason.clone());
        }
        for (coord, _) in newly_faulted {
            self.stage_center_faulted_l0(coord);
        }
        true
    }

    pub(in crate::streamer) fn record_faulted_chunk_and_refresh_neighbors(
        &mut self,
        coord: ChunkCoord,
        reason: String,
    ) {
        self.faulted_chunks.insert(coord, reason);
        self.l0_supply_chunks.remove(&coord);
        self.in_flight_gen.remove(&coord);
        self.priority_gen.remove(&coord);
        if self.pending_gen_set.remove(&coord) {
            self.pending_gen.retain(|&(_, _, c)| c != coord);
        }

        let mut affected = Vec::with_capacity(27);
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz) {
                        affected.push(nb);
                    }
                }
            }
        }
        // 故障邻居导致 3×3×3 受影响邻域表面输入不再完整，必须推进全部受影响邻块版本号并失效 LRU 缓存。
        self.bump_surface_input_revs(affected.iter().copied());
        self.cleanup_faulted_physics_demand(coord);
        self.cancel_l0_mesh(coord);
        self.in_flight_mesh.remove(&coord);
        self.staged_meshes.remove(&LodCoord::l0(coord));
        if self.hysteresis_l0.remove(&coord) && self.is_delivered(LodCoord::l0(coord)) {
            self.insert_stale_delivered(LodCoord::l0(coord));
        }
        self.vdb_cold_retained.remove(&coord);
        if self.vdb_present.remove(&coord) {
            self.vdb
                .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
        }
        if let Some(prev) = self.remove_chunk(coord) {
            drop(prev);
        }
        let mut requeued_gen = false;
        for nb in affected {
            if nb == coord {
                continue;
            }
            // 邻块因缺少故障邻居而不再拥有完整有效碰撞输入，立即清除共享槽、物理保活与碰撞体。
            self.cleanup_faulted_physics_demand(nb);
            self.in_flight_mesh.remove(&nb);
            self.staged_meshes.remove(&LodCoord::l0(nb));
            if self.is_chunk_faulted(nb) {
                // 已被邻居故障推进版本号并清空旧暂存的已故障邻块，必须以最新版本号补回故障降级空网格，
                // 防止同批多块故障或 poll() 前跨次先后相邻故障丢弃降级交付导致假 idle。
                self.stage_center_faulted_l0(nb);
            } else if self.lod_tree.contains_l0(nb) {
                requeued_gen |= self.schedule_l0_mesh_deferred(nb, false);
            } else {
                self.cancel_l0_mesh(nb);
            }
        }
        if requeued_gen {
            self.sort_pending_gen();
        }
        self.wake_lod(LodCoord::l0(coord));
        self.mark_all_transitions_dirty();
    }

    #[inline]
    pub(in crate::streamer) fn surface_input_rev(&self, coord: ChunkCoord) -> u64 {
        self.surface_input_revs.get(&coord).copied().unwrap_or(0)
    }

    pub(in crate::streamer) fn bump_surface_input_revs(
        &mut self,
        coords: impl IntoIterator<Item = ChunkCoord>,
    ) {
        for coord in coords {
            let rev = self.next_surface_input_rev;
            self.next_surface_input_rev = self.next_surface_input_rev.wrapping_add(1);
            if self.next_surface_input_rev == 0 {
                self.next_surface_input_rev = 1;
            }
            self.surface_input_revs.insert(coord, rev);
            self.mesh_cache.invalidate(LodCoord::l0(coord));
            self.mark_staged_l0_invalidated(coord);
        }
    }

    pub(in crate::streamer) fn neighborhood_faulted_mask(&self, coord: ChunkCoord) -> u32 {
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
    pub(super) fn clean_uniform_baseline_chunk(&self, coord: ChunkCoord) -> Option<VoxelSample> {
        if self.active_dirty_l0.contains(&coord)
            || self.persisted_dirty.contains(&coord)
            || self.is_chunk_faulted(coord)
        {
            return None;
        }
        self.classify_chunk_uniform_cached(coord)
    }

    pub(super) fn collect_l0_neighborhood_ready(
        &self,
        coord: ChunkCoord,
    ) -> [Option<Arc<ChunkData>>; 27] {
        let faulted_mask = self.neighborhood_faulted_mask(coord);
        std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let nb = coord.offset(dx, dy, dz)?;
            if (faulted_mask & (1_u32 << slot)) != 0 {
                return None;
            }
            if let Some(chunk) = self.chunks.get(&nb) {
                return Some(Arc::clone(chunk));
            }
            if self.vdb_present.contains(&nb) {
                return Some(Arc::new(self.vdb.get_chunk32(nb)));
            }
            if let Some(chunk) = self.l0_supply_chunks.get(&nb) {
                return Some(Arc::clone(chunk));
            }
            self.clean_uniform_baseline_chunk(nb)
                .map(|uni| Arc::new(ChunkData::uniform(uni)))
        })
    }

    pub(in crate::streamer) fn stage_center_faulted_l0(&mut self, coord: ChunkCoord) {
        self.cleanup_faulted_physics_demand(coord);
        self.cancel_l0_mesh(coord);
        self.in_flight_mesh.remove(&coord);
        let lod = LodCoord::l0(coord);
        let visual_active =
            self.chunks.contains_key(&coord) || self.is_desired(lod) || self.is_delivered(lod);
        if !visual_active {
            return;
        }
        let target = DeliveryKey::L0FaultDegraded {
            input_rev: self.surface_input_rev(coord),
        };
        if self.is_delivered_or_staged_matching(lod, target) {
            return;
        }
        self.stage_node(lod, target, Arc::clone(&self.empty_geometry));
    }

    fn resolve_l0_chunk_sync(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        if self.is_chunk_faulted(coord) {
            return None;
        }
        if let Some(chunk) = self.chunks.get(&coord) {
            return Some(Arc::clone(chunk));
        }
        if self.vdb_present.contains(&coord) {
            return Some(Arc::new(self.vdb.get_chunk32(coord)));
        }
        if let Some(chunk) = self.l0_supply_chunks.get(&coord) {
            return Some(Arc::clone(chunk));
        }
        if let Some(uni) = self.clean_uniform_baseline_chunk(coord) {
            return Some(Arc::new(ChunkData::uniform(uni)));
        }
        match load_or_generate_chunk(self.storage.as_deref(), &self.generator, coord) {
            Ok(chunk) => Some(chunk),
            Err(reason) => {
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
                None
            }
        }
    }

    pub(in crate::streamer) fn collect_l0_neighborhood_sync(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<ReadySyncL0Neighborhood> {
        let center = self.resolve_l0_chunk_sync(coord)?;
        let mut neighbor_faulted = self.neighborhood_faulted_mask(coord) != 0;
        let mut slots: L0NeighborSlots = std::array::from_fn(|_| None);
        slots[13] = Some(center);
        for (slot, slot_entry) in slots.iter_mut().enumerate() {
            if slot == 13 {
                continue;
            }
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let Some(nb) = coord.offset(dx, dy, dz) else {
                continue;
            };
            let was_faulted = self.is_chunk_faulted(nb);
            match self.resolve_l0_chunk_sync(nb) {
                Some(chunk) => {
                    *slot_entry = Some(chunk);
                }
                None => {
                    neighbor_faulted = true;
                    if !was_faulted {
                        self.stage_center_faulted_l0(nb);
                    }
                }
            }
        }
        Some(ReadySyncL0Neighborhood {
            slots,
            neighbor_faulted,
        })
    }

    pub(in crate::streamer) fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.pending_light_unloads.remove(&coord);
        self.l0_supply_chunks.remove(&coord);
        self.vdb.insert_chunk32(coord, (*chunk).clone());
        self.vdb_present.insert(coord);
        self.vdb_cold_retained.remove(&coord);
        if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
            self.sub_chunk_stats(&prev);
        }
        self.add_chunk_stats(&chunk);
    }

    pub(in crate::streamer) fn sync_resident_chunk_from_vdb(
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

    pub(in crate::streamer) fn remove_chunk(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<Arc<ChunkData>> {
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
        if keep_in_vdb {
            self.vdb_cold_retained.insert(coord);
        } else {
            // 仍属于已持久化脏块且即将从 VDB 淘汰前，预存 32 字节天光列遮挡摘要，避免同步编辑热路径回盘 load_chunk。
            if !self.is_chunk_faulted(coord) && self.active_dirty_l0.contains(&coord) {
                self.dirty_sky_col_blocked
                    .entry(coord)
                    .or_insert_with(|| ChunkLightSummary::extract_col_blocked(&prev));
            }
            self.vdb_cold_retained.remove(&coord);
            if self.vdb_present.remove(&coord) {
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
        let light_dirty = self.light.remove_chunk(coord);
        self.pending_light_dirty.extend(light_dirty);
        self.pending_light_unloads.insert(coord);
        Some(prev)
    }

    pub(in crate::streamer) fn evict_persisted_cold_vdb(&mut self) {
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
                if self.active_dirty_l0.contains(&coord)
                    && !self.dirty_sky_col_blocked.contains_key(&coord)
                    && let Some(origin) = coord.origin_voxel()
                {
                    let mask = match self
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
                            let data = self.vdb.get_chunk32(coord);
                            ChunkLightSummary::extract_col_blocked(&data)
                        }
                    };
                    self.dirty_sky_col_blocked.insert(coord, mask);
                }
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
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
}
