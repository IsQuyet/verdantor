//! 待发换挡批次协调与回滚、暂存网格挂接及增量脏索引维护。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use mesher::SurfaceGeometry;
#[cfg(test)]
use mesher::TransitionSpec;
use voxel::ChunkCoord;

use super::TransitionAction;
use crate::{
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::TRANSITION_FACE_DIRS,
    streamer::{
        MeshSwapBatch, WorldEvent, WorldStreamer,
        delivery_key::{DeliveryKey, PendingEvent, PendingSwapRollback, StagedNode},
    },
};

/// `pending_events` 中各 `L0` 区块当前的最近有效安装归属（按事件因果顺序统计）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::streamer) enum PendingL0Owner {
    /// 当前由 `pending_events[idx]` 的 `MeshSwap` 承载该 `L0` 的安装生命周期（包含尚未被卸载的同周期原位更新）。
    Swap(usize),
    /// 当前由 `pending_events[idx]` 的独立 `MeshReady` 承载该 `L0` 的安装生命周期。
    StandaloneReady(usize),
}

/// 判定 `desc` 是否为粗祖先节点 `anc` 空间覆盖范围内的严格后代。
#[inline]
pub(in crate::streamer) fn is_strict_descendant(desc: LodCoord, anc: LodCoord) -> bool {
    if desc.level >= anc.level {
        return false;
    }
    let shift = anc.level - desc.level;
    desc.coord.x.div_euclid(1 << shift) == anc.coord.x
        && desc.coord.y.div_euclid(1 << shift) == anc.coord.y
        && desc.coord.z.div_euclid(1 << shift) == anc.coord.z
}

/// 按事件顺序统计 `pending_events` 中各 `L0` 区块当前的最近有效安装归属与最近一次卸载位置。
pub(in crate::streamer) fn pending_l0_lifecycle_state(
    events: &[PendingEvent],
) -> (
    HashMap<ChunkCoord, PendingL0Owner>,
    HashMap<ChunkCoord, usize>,
) {
    let mut owners: HashMap<ChunkCoord, PendingL0Owner> = HashMap::new();
    let mut last_unload: HashMap<ChunkCoord, usize> = HashMap::new();
    for (idx, ev) in events.iter().enumerate() {
        match ev {
            PendingEvent::MeshSwap { batch, .. } => {
                for u in &batch.unload {
                    if u.level == 0 {
                        owners.remove(&u.coord);
                        last_unload.insert(u.coord, idx);
                    }
                }
                for (lod, _) in &batch.install {
                    if lod.level == 0 {
                        owners.insert(lod.coord, PendingL0Owner::Swap(idx));
                    }
                }
            }
            PendingEvent::Other(WorldEvent::MeshUnloaded(coord)) if coord.level == 0 => {
                owners.remove(&coord.coord);
                last_unload.insert(coord.coord, idx);
            }
            PendingEvent::Other(WorldEvent::MeshReady { coord, .. })
                if coord.level == 0
                    && !matches!(owners.get(&coord.coord), Some(PendingL0Owner::Swap(_))) =>
            {
                owners.insert(coord.coord, PendingL0Owner::StandaloneReady(idx));
            }
            _ => {}
        }
    }
    (owners, last_unload)
}

impl WorldStreamer {
    /// 对 `pending_events` 中受影响的待发 `MeshSwap` 做严格分类处理：
    /// - 历史已卸载块或自身故障块仅更新批次载荷为 `empty_geometry`，严禁复活已释放槽位或碰撞体；
    /// - 仍在活跃视觉切面且已有最新有效几何的成员原地替换为最新 `Arc` 并同步其回滚交付键；
    /// - 仍在活跃视觉切面但缺有效结果（待异步重算）的成员绝不冒充为 `empty_geometry` 照发父卸载，
    ///   而是依据该批次结构化绑定的完整回滚快照将整批尚未发出的 `MeshSwap` 精确回退至 `staged_meshes` 与 `stale_delivered`。
    pub(in crate::streamer) fn reconcile_pending_mesh_swaps(
        &mut self,
        affected: &HashSet<ChunkCoord>,
        fresh_visuals: &HashMap<ChunkCoord, (DeliveryKey, Arc<SurfaceGeometry>)>,
        updated_meshes: Option<&mut Vec<(LodCoord, Arc<SurfaceGeometry>)>>,
    ) {
        if self.pending_events.is_empty() || affected.is_empty() {
            return;
        }
        let old_events = std::mem::take(&mut self.pending_events);
        let (active_l0_owners, _) = pending_l0_lifecycle_state(&old_events);
        let mut new_events = Vec::with_capacity(old_events.len());
        let mut rolled_back_lods: HashSet<LodCoord> = HashSet::new();
        let mut restored_unloads: HashSet<LodCoord> = HashSet::new();
        let mut in_place_updated_l0: HashSet<ChunkCoord> = HashSet::new();
        let mut requeued_gen = false;

        let l0_needs_recovery = |streamer: &Self, coord: ChunkCoord| -> bool {
            let lod = LodCoord::l0(coord);
            let has_fresh = fresh_visuals.contains_key(&coord)
                || (streamer.neighborhood_faulted_mask(coord) == 0
                    && streamer.is_l0_slot_complete_and_valid(coord));
            !has_fresh
                && !streamer.is_chunk_faulted(coord)
                && (streamer.is_desired(lod) || streamer.is_delivered(lod))
        };

        for (ev_idx, ev) in old_events.into_iter().enumerate() {
            let (mut batch, mut rollback) = match ev {
                PendingEvent::Other(WorldEvent::MeshReady { coord, geometry }) => {
                    let descendant_of_restored = restored_unloads
                        .iter()
                        .any(|&u| is_strict_descendant(coord, u));
                    if rolled_back_lods.contains(&coord) || descendant_of_restored {
                        // 排在已回滚 MeshSwap 之后的后继重装（含移远卸载后的折返兄弟 MeshReady 或关联邻面更新）
                        // 必须一并撤回，严禁与回滚保留在屏的旧父块 P 重叠或单边换面；
                        // 若该节点未受失效影响且仍在当前切面中，则把匹配目标键的新载荷转存进 staged_meshes 等待原子放行。
                        if descendant_of_restored && !rolled_back_lods.contains(&coord) {
                            let _ = self.remove_delivered(coord);
                            self.remove_stale_delivered(coord);
                            rolled_back_lods.insert(coord);
                        }
                        if self.is_desired(coord)
                            && !(coord.level == 0 && affected.contains(&coord.coord))
                        {
                            let target = self.desired_delivery_key(coord);
                            if self.is_key_backed(coord, target)
                                && !self.is_in_flight_key_current(coord)
                            {
                                if let Some(staged) = self.staged_meshes.get_mut(&coord) {
                                    if staged.key == target {
                                        staged.geometry = geometry;
                                    }
                                } else {
                                    self.stage_node(coord, target, geometry);
                                }
                            }
                        }
                        continue;
                    }
                    if !(coord.level == 0 && in_place_updated_l0.contains(&coord.coord)) {
                        new_events.push(PendingEvent::Other(WorldEvent::MeshReady {
                            coord,
                            geometry,
                        }));
                    }
                    continue;
                }
                PendingEvent::Other(WorldEvent::MeshUnloaded(coord)) => {
                    let suppressed_by_rollback = rolled_back_lods.contains(&coord)
                        || restored_unloads
                            .iter()
                            .any(|&u| coord == u || is_strict_descendant(coord, u));
                    if suppressed_by_rollback {
                        continue;
                    }
                    if coord.level == 0 {
                        in_place_updated_l0.remove(&coord.coord);
                    }
                    new_events.push(PendingEvent::Other(WorldEvent::MeshUnloaded(coord)));
                    continue;
                }
                PendingEvent::Other(other) => {
                    new_events.push(PendingEvent::Other(other));
                    continue;
                }
                PendingEvent::MeshSwap { batch, rollback } => (batch, rollback),
            };

            let mut touches_affected = false;
            let mut needs_rollback = false;
            for (lod, _) in &batch.install {
                if lod.level == 0 && affected.contains(&lod.coord) {
                    touches_affected = true;
                    if l0_needs_recovery(self, lod.coord) {
                        needs_rollback = true;
                        break;
                    }
                }
                if rolled_back_lods.contains(lod)
                    || restored_unloads
                        .iter()
                        .any(|&u| is_strict_descendant(*lod, u) && !batch.unload.contains(&u))
                {
                    touches_affected = true;
                    needs_rollback = true;
                    break;
                }
            }
            if !needs_rollback {
                for &u in &batch.unload {
                    if u.level > 0
                        && affected.iter().any(|&coord| {
                            is_strict_descendant(LodCoord::l0(coord), u)
                                && l0_needs_recovery(self, coord)
                        })
                    {
                        touches_affected = true;
                        needs_rollback = true;
                        break;
                    }
                }
            }

            if !touches_affected {
                new_events.push(PendingEvent::MeshSwap { batch, rollback });
                continue;
            }

            if needs_rollback {
                requeued_gen |= self.rollback_pending_mesh_swap(
                    batch,
                    rollback,
                    affected,
                    fresh_visuals,
                    &mut rolled_back_lods,
                    &mut restored_unloads,
                );
                continue;
            }

            for (idx, (lod, geom)) in batch.install.iter_mut().enumerate() {
                if lod.level != 0 || !affected.contains(&lod.coord) {
                    continue;
                }
                if active_l0_owners.get(&lod.coord).copied() != Some(PendingL0Owner::Swap(ev_idx)) {
                    // 未折返的已作废历史 Swap（后继已被卸载且当前切面不再需要该 L0）：释放过期旧 Arc，绝不复活槽位。
                    *geom = Arc::clone(&self.empty_geometry);
                    continue;
                }
                let coord = lod.coord;
                if let Some((fresh_key, fresh_geom)) = fresh_visuals.get(&coord) {
                    *geom = Arc::clone(fresh_geom);
                    if let Some((_, meta)) = rollback.install.get_mut(idx) {
                        meta.key = *fresh_key;
                    }
                    in_place_updated_l0.insert(coord);
                } else if self.neighborhood_faulted_mask(coord) == 0
                    && self.is_l0_slot_complete_and_valid(coord)
                {
                    *geom = Arc::clone(&self.l0_geometries[&coord].geometry);
                    if let Some((_, meta)) = rollback.install.get_mut(idx) {
                        meta.key = DeliveryKey::L0Full {
                            input_rev: self.surface_input_rev(coord),
                        };
                    }
                    in_place_updated_l0.insert(coord);
                } else {
                    *geom = Arc::clone(&self.empty_geometry);
                    if let Some((_, meta)) = rollback.install.get_mut(idx) {
                        meta.key = DeliveryKey::L0FaultDegraded {
                            input_rev: self.surface_input_rev(coord),
                        };
                    }
                }
            }
            new_events.push(PendingEvent::MeshSwap { batch, rollback });
        }

        if !rolled_back_lods.is_empty()
            && let Some(updated) = updated_meshes
        {
            updated.retain(|(lod, _)| !rolled_back_lods.contains(lod));
        }
        if requeued_gen {
            self.sort_pending_gen();
        }
        if !self.pending_events.is_empty() {
            new_events.append(&mut self.pending_events);
        }
        self.pending_events = new_events;
    }

    fn rollback_pending_mesh_swap(
        &mut self,
        batch: MeshSwapBatch,
        rollback: PendingSwapRollback,
        affected: &HashSet<ChunkCoord>,
        fresh_visuals: &HashMap<ChunkCoord, (DeliveryKey, Arc<SurfaceGeometry>)>,
        rolled_back_lods: &mut HashSet<LodCoord>,
        restored_unloads: &mut HashSet<LodCoord>,
    ) -> bool {
        debug_assert!(
            rollback.matches_batch(&batch),
            "待发 MeshSwap 与其绑定 PendingSwapRollback 必须逐项一致"
        );
        let mut requeued_gen = false;
        let mut requeued_lod = false;

        // 1. 恢复尚未发送给客户端的待卸载旧节点（含完整原交付键、非空标记与原刷新义务，同时保留滞留期新编辑刷新）。
        for &(u, prev) in &rollback.unload {
            let newer_delivered = self
                .delivered_key(u)
                .and_then(DeliveryKey::coarse_content_rev)
                .zip(prev.delivered.key.coarse_content_rev())
                .is_some_and(|(cur_rev, prev_rev)| cur_rev > prev_rev);
            if !newer_delivered {
                self.upsert_delivered(u, prev.delivered);
            }
            restored_unloads.insert(u);
            if let Some(prev_refresh) = prev.refresh {
                self.lod_overlay.merge_or_restore_refresh(u, prev_refresh);
            }
            if !self.is_desired(u) {
                self.insert_stale_delivered(u);
            } else if u.level > 0
                && !self.is_delivered_key_current(u)
                && !self.is_staged_key_current(u)
                && !self.is_in_flight_key_current(u)
                && !self.pending_lod.contains(u)
            {
                self.enqueue_pending_lod(u, self.focus_chunk, false);
                requeued_lod = true;
            }
        }

        // 2. 撤销本批次中尚未发出的安装项并依据其真实构建交付键决定回退暂存或重新调度。
        for ((lod, geom), (meta_lod, meta)) in batch.install.into_iter().zip(rollback.install) {
            debug_assert_eq!(lod, meta_lod);

            if let Some(prev) = meta.prev_delivered {
                // 原地更新项（如 UpdateSpec）：若后续更新尚未推进到更新内容代次，则精确恢复屏幕上的旧交付键与旧刷新义务；
                // 若当前已交付更高内容代次，则严禁倒退覆写 delivered，也绝不把历史旧载荷复活回 staged_meshes。
                let newer_delivered = self
                    .delivered_key(lod)
                    .and_then(DeliveryKey::coarse_content_rev)
                    .zip(meta.key.coarse_content_rev())
                    .is_some_and(|(cur_rev, meta_rev)| cur_rev > meta_rev);
                if !newer_delivered {
                    self.upsert_delivered(lod, prev.delivered);
                    if let Some(prev_refresh) = prev.refresh {
                        self.lod_overlay.merge_or_restore_refresh(lod, prev_refresh);
                    }
                    rolled_back_lods.insert(lod);
                }
                if !self.is_desired(lod) {
                    self.insert_stale_delivered(lod);
                    continue;
                }
                let target = self.desired_delivery_key(lod);
                if !newer_delivered
                    && meta.key.satisfies(target)
                    && self.is_key_backed(lod, meta.key)
                {
                    if !self.is_in_flight_key_current(lod) {
                        self.stage_node(lod, meta.key, geom);
                    }
                } else {
                    if !self.is_staged_key_current(lod) {
                        self.staged_meshes.remove(&lod);
                    }
                    if lod.level > 0
                        && !self.is_delivered_key_current(lod)
                        && !self.is_staged_key_current(lod)
                        && !self.is_in_flight_key_current(lod)
                        && !self.pending_lod.contains(lod)
                    {
                        self.enqueue_pending_lod(lod, self.focus_chunk, false);
                        requeued_lod = true;
                    }
                }
                continue;
            }

            let install_key = meta.key;
            let newer_delivered = lod.level > 0
                && self
                    .delivered_key(lod)
                    .and_then(DeliveryKey::coarse_content_rev)
                    .zip(install_key.coarse_content_rev())
                    .is_some_and(|(cur_rev, meta_rev)| cur_rev > meta_rev);
            if newer_delivered {
                continue;
            }
            let _ = self.remove_delivered(lod);
            self.remove_stale_delivered(lod);
            rolled_back_lods.insert(lod);

            if !self.is_desired(lod) {
                if lod.level == 0 {
                    self.release_visual_l0_geometry(lod.coord);
                }
                continue;
            }

            if lod.level == 0 {
                let coord = lod.coord;
                if affected.contains(&coord) {
                    if let Some((fresh_key, fresh_geom)) = fresh_visuals.get(&coord) {
                        self.stage_node(lod, *fresh_key, Arc::clone(fresh_geom));
                    } else {
                        let target = self.desired_delivery_key(lod);
                        match target {
                            DeliveryKey::L0Pruned { .. } => {
                                self.stage_node(lod, target, Arc::clone(&self.empty_geometry));
                            }
                            DeliveryKey::L0Full { .. } if self.is_key_backed(lod, target) => {
                                let valid_geom = Arc::clone(&self.l0_geometries[&coord].geometry);
                                self.stage_node(lod, target, valid_geom);
                            }
                            DeliveryKey::L0FaultDegraded { .. } if self.is_chunk_faulted(coord) => {
                                self.stage_node(lod, target, Arc::clone(&self.empty_geometry));
                            }
                            DeliveryKey::L0MacroShell { .. } => {
                                self.staged_meshes.remove(&lod);
                                if !self.is_in_flight_key_current(lod) {
                                    self.ready_mesh.insert(coord);
                                }
                            }
                            DeliveryKey::L0Full { .. } | DeliveryKey::L0FaultDegraded { .. } => {
                                self.staged_meshes.remove(&lod);
                                if !self.is_in_flight_key_current(lod) {
                                    requeued_gen |= self.schedule_l0_mesh_deferred(
                                        coord,
                                        self.physics_l0_demand.contains_key(&coord),
                                    );
                                }
                            }
                            DeliveryKey::Coarse { .. } => {
                                unreachable!("L0 节点的 DeliveryKey 必为 L0 变体");
                            }
                        }
                    }
                } else {
                    let target = self.desired_delivery_key(lod);
                    if install_key.satisfies(target) && self.is_key_backed(lod, install_key) {
                        self.stage_node(lod, install_key, geom);
                    } else {
                        self.staged_meshes.remove(&lod);
                        match target {
                            DeliveryKey::L0Pruned { .. } => {
                                self.stage_node(lod, target, Arc::clone(&self.empty_geometry));
                            }
                            DeliveryKey::L0MacroShell { .. } => {
                                if !self.is_in_flight_key_current(lod) {
                                    self.ready_mesh.insert(coord);
                                }
                            }
                            DeliveryKey::L0Full { .. } | DeliveryKey::L0FaultDegraded { .. } => {
                                if !self.is_in_flight_key_current(lod) {
                                    requeued_gen |= self.schedule_l0_mesh_deferred(
                                        coord,
                                        self.physics_l0_demand.contains_key(&coord),
                                    );
                                }
                            }
                            DeliveryKey::Coarse { .. } => {
                                unreachable!("L0 节点的 DeliveryKey 必为 L0 变体");
                            }
                        }
                    }
                }
            } else {
                let target = self.desired_delivery_key(lod);
                if install_key.satisfies(target) {
                    if !self.is_in_flight_key_current(lod) {
                        self.stage_node(lod, install_key, geom);
                    }
                } else {
                    if !self.is_staged_key_current(lod) {
                        self.staged_meshes.remove(&lod);
                    }
                    if !self.is_in_flight_key_current(lod) && !self.pending_lod.contains(lod) {
                        self.enqueue_pending_lod(lod, self.focus_chunk, false);
                        requeued_lod = true;
                    }
                }
            }
        }
        if requeued_lod {
            self.reclassify_and_sort_pending_lod(self.focus_chunk);
        }
        requeued_gen
    }

    #[inline]
    pub(in crate::streamer) fn stale_ancestor_count(&self, lod: LodCoord) -> u32 {
        self.stale_ancestor_counts.get(&lod).copied().unwrap_or(0)
    }

    pub(in crate::streamer) fn insert_stale_delivered(&mut self, lod: LodCoord) -> bool {
        if !self.stale_delivered.insert(lod) {
            return false;
        }
        self.coarsening_priorities_dirty = true;
        if lod.level > 0 && !self.delivered_non_empty(lod) {
            self.empty_stale_refine_candidates.insert(lod);
            self.transitions.empty_retire_dirty = true;
        }
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            *self.stale_ancestor_counts.entry(cur).or_insert(0) += 1;
        }
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        if self.is_eligible_refine(lod) {
            self.transitions
                .mark_action_dirty(TransitionAction::Refine(lod));
        } else {
            self.transitions.mark_stale_cleanup_dirty(lod);
        }
        true
    }

    pub(in crate::streamer) fn remove_stale_delivered(&mut self, lod: LodCoord) -> bool {
        if !self.stale_delivered.remove(&lod) {
            return false;
        }
        self.coarsening_priorities_dirty = true;
        self.empty_stale_refine_candidates.remove(&lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Refine(lod));
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            let mut became_zero = false;
            if let Some(count) = self.stale_ancestor_counts.get_mut(&cur) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    became_zero = true;
                }
            }
            if became_zero {
                self.stale_ancestor_counts.remove(&cur);
                // 当粗祖先 `cur` 的最后一份 stale 后代退场后，邻接 `cur` 且待改面的同层粗邻块
                // 不再受 `stale_ancestors.contains(&nb_same)` 约束，精确唤醒其 UpdateSpec。
                for (_, dir) in TRANSITION_FACE_DIRS {
                    if let Some(nb_c) = cur.coord.offset(dir[0], dir[1], dir[2]) {
                        let nb = LodCoord::new(cur.level, nb_c);
                        if self.pending_spec_updates.contains(&nb) {
                            self.transitions
                                .mark_action_dirty(TransitionAction::UpdateSpec(nb));
                        }
                    }
                }
            }
        }
        true
    }

    /// 唯一写入暂存网格表的入口（网格载荷与完整 [`DeliveryKey`] 原子绑定并唤醒过渡索引）。
    pub(in crate::streamer) fn stage_node(
        &mut self,
        lod: LodCoord,
        key: DeliveryKey,
        geometry: Arc<SurfaceGeometry>,
    ) {
        debug_assert!(
            (lod.level == 0) == !matches!(key, DeliveryKey::Coarse { .. }),
            "暂存节点 DeliveryKey 变体必须与层级一致: {lod:?} vs {key:?}"
        );
        self.staged_meshes.insert(lod, StagedNode { geometry, key });
        self.on_mesh_staged(lod);
    }

    #[cfg(test)]
    pub(in crate::streamer) fn stage_l0_mesh(&mut self, lod: LodCoord, geom: Arc<SurfaceGeometry>) {
        debug_assert_eq!(lod.level, 0);
        let key = self.desired_delivery_key(lod);
        self.stage_node(lod, key, geom);
    }

    #[cfg(test)]
    pub(in crate::streamer) fn stage_lod_mesh(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        refresh_rev: Option<u64>,
        geom: Arc<SurfaceGeometry>,
    ) {
        debug_assert!(lod.level > 0);
        let mode = self.desired_lod_field_mode(lod);
        let content_rev = refresh_rev.unwrap_or_else(|| self.lod_overlay.content_rev(lod));
        self.stage_node(lod, DeliveryKey::coarse(mode, spec, content_rev), geom);
    }

    pub(in crate::streamer) fn on_mesh_staged(&mut self, lod: LodCoord) {
        self.transitions.wake_lod(lod);
        if !self.is_desired(lod) || !self.is_staged_current(lod) {
            self.transitions.mark_staged_cleanup_dirty(lod);
            return;
        }
        if !self.is_delivered(lod) {
            if let Some(anc) = self.find_delivered_ancestor(lod) {
                self.transitions
                    .mark_action_dirty(TransitionAction::Refine(anc));
            } else {
                self.transitions
                    .mark_action_dirty(TransitionAction::Deliver(lod));
            }
        } else if self.needs_delivered_spec_update(lod) {
            self.transitions
                .mark_action_dirty(TransitionAction::UpdateSpec(lod));
        } else {
            self.transitions.mark_staged_cleanup_dirty(lod);
        }
    }

    pub(in crate::streamer) fn sync_pending_spec_update(&mut self, lod: LodCoord) -> bool {
        if lod.level == 0 {
            return false;
        }
        let needs = self.needs_delivered_spec_update(lod);
        if needs {
            if self.pending_spec_updates.insert(lod) {
                self.coarsening_priorities_dirty = true;
            }
            self.transitions.mark_spec_promote_dirty(lod);
        } else if self.pending_spec_updates.remove(&lod) {
            self.coarsening_priorities_dirty = true;
            self.transitions
                .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        }
        needs
    }

    pub(in crate::streamer) fn rebuild_pending_spec_updates_full(&mut self) {
        let prev = std::mem::take(&mut self.pending_spec_updates);
        for lvl in 1..=MAX_LOD_LEVEL {
            for &coord in self.delivered[lvl as usize].keys() {
                let lod = LodCoord::new(lvl, coord);
                if self.needs_delivered_spec_update(lod) {
                    self.pending_spec_updates.insert(lod);
                    self.transitions.mark_spec_promote_dirty(lod);
                }
            }
        }
        for lod in prev {
            if !self.pending_spec_updates.contains(&lod) {
                self.transitions
                    .wake_action_waiters(TransitionAction::UpdateSpec(lod));
            }
        }
        self.coarsening_priorities_dirty = true;
    }

    pub(in crate::streamer) fn on_lod_delivered(&mut self, lod: LodCoord) {
        if lod.level > 0 && !self.stale_ancestor_counts.is_empty() {
            self.coarsening_priorities_dirty = true;
        }
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
    }

    pub(in crate::streamer) fn on_lod_unloaded(&mut self, lod: LodCoord) {
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Refine(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        if lod.level > 0 {
            // 同层粗节点卸载可能解除相邻待改面节点在 `added_faces` 上的零拷贝晋升阻塞。
            for (_, dir) in TRANSITION_FACE_DIRS {
                if let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2]) {
                    let nb = LodCoord::new(lod.level, nb_c);
                    if self.pending_spec_updates.contains(&nb) {
                        self.transitions.mark_spec_promote_dirty(nb);
                    }
                }
            }
        }
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
    }

    pub(in crate::streamer) fn on_lod_refresh_completed(&mut self, lod: LodCoord) {
        if self.pending_spec_updates.contains(&lod) {
            self.transitions.mark_spec_promote_dirty(lod);
        }
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
        self.transitions.wake_lod(lod);
    }

    pub(in crate::streamer) fn wake_lod(&mut self, lod: LodCoord) {
        self.transitions.wake_lod(lod);
    }

    pub(in crate::streamer) fn wake_lod_and_action(
        &mut self,
        lod: LodCoord,
        act: TransitionAction,
    ) {
        self.transitions.wake_lod(lod);
        self.transitions.wake_action_waiters(act);
    }

    pub(in crate::streamer) fn mark_staged_l0_invalidated(&mut self, coord: ChunkCoord) {
        let lod = LodCoord::l0(coord);
        if self.staged_meshes.contains_key(&lod) {
            self.transitions.mark_staged_cleanup_dirty(lod);
        }
    }

    /// 供低频全局状态变化（`force` 切面重算、`max_lod` 切换、编辑修改 `active_surface_dirty_l0` 或故障事件）
    /// 将当前活跃的过渡候选重新入队，并清空可能失效的旧等待链。
    pub(in crate::streamer) fn mark_all_transitions_dirty(&mut self) {
        self.transitions.lod_waiters.clear();
        self.transitions.action_waiters.clear();
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
        let spec_lods: Vec<LodCoord> = self.pending_spec_updates.iter().copied().collect();
        for lod in spec_lods {
            self.transitions.mark_spec_promote_dirty(lod);
        }
        let stale_lods: Vec<LodCoord> = self.stale_delivered.iter().copied().collect();
        for stale in stale_lods {
            if self.is_eligible_refine(stale) {
                self.transitions
                    .mark_action_dirty(TransitionAction::Refine(stale));
            } else {
                self.transitions.mark_stale_cleanup_dirty(stale);
            }
        }
        let staged_lods: Vec<LodCoord> = self.staged_meshes.keys().copied().collect();
        for lod in staged_lods {
            self.transitions.mark_staged_cleanup_dirty(lod);
        }
    }
}
