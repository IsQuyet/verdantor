//! 原子换挡簇释放状态机与闭环依赖收集。

#[cfg(test)]
use std::collections::HashMap;
use std::{collections::HashSet, sync::Arc};

use mesher::{SurfaceGeometry, TransitionSpec};
use voxel::ChunkCoord;

use super::{ClusterAttempt, ClusterScratch, LocalReadiness, TransitionAction, opposite_face};
#[cfg(test)]
use crate::lod::MAX_LOD_LEVEL;
use crate::{
    lod::LodCoord,
    lod_tree::TRANSITION_FACE_DIRS,
    streamer::{
        MeshSwapBatch, WorldEvent, WorldStreamer,
        delivery_key::{DeliveredNode, DeliveryKey},
    },
    worldgen::TerrainFieldMode,
};

impl WorldStreamer {
    /// 唯一视觉过渡与离场卸载结算出口（仅由 `poll` / `poll_with_budget` 调用）：
    /// 统一发射离场 `MeshUnloaded`、安全空祖先退场、原位 `MeshReady` 与原子 `MeshSwap`。
    pub(in crate::streamer) fn flush_ready_transitions(&mut self, events: &mut Vec<WorldEvent>) {
        if self.staged_meshes.is_empty() && self.stale_delivered.is_empty() {
            self.transitions.clear_when_idle();
            return;
        }
        if !self.transitions.has_pending_work() {
            return;
        }
        let mut scratch = std::mem::take(&mut self.transitions.scratch);
        scratch.known_blocked.clear();

        loop {
            let mut progressed = false;

            while let Some(stale) = self.transitions.pop_stale_cleanup() {
                if !self.stale_delivered.contains(&stale) {
                    continue;
                }
                if let Some(anc) = self.find_desired_ancestor(stale) {
                    if self.is_delivered(anc) {
                        self.remove_stale_delivered(stale);
                        if self.remove_delivered(stale).is_some() {
                            self.push_mesh_unloaded_event(stale, events);
                            scratch.known_blocked.clear();
                            progressed = true;
                        }
                    }
                } else if self.is_eligible_refine(stale) {
                    self.transitions
                        .mark_action_dirty(TransitionAction::Refine(stale));
                } else {
                    self.remove_stale_delivered(stale);
                    if self.remove_delivered(stale).is_some() {
                        self.push_mesh_unloaded_event(stale, events);
                        scratch.known_blocked.clear();
                        progressed = true;
                    }
                }
            }

            if self.transitions.empty_retire_dirty {
                self.transitions.empty_retire_dirty = false;
                if self.retire_safe_empty_ancestors(events) {
                    scratch.known_blocked.clear();
                    progressed = true;
                }
            }

            while let Some(lod) = self.transitions.pop_staged_cleanup() {
                if !self.staged_meshes.contains_key(&lod) {
                    continue;
                }
                if !self.is_desired(lod) {
                    if lod.level == 0
                        && self.is_delivered(lod)
                        && !self.is_delivered_key_current(lod)
                        && (self
                            .staged_key(lod)
                            .is_some_and(DeliveryKey::is_l0_fault_degraded)
                            || (self.chunks.contains_key(&lod.coord)
                                && (self.hysteresis_l0.contains(&lod.coord)
                                    || self.find_desired_ancestor(lod).is_some())
                                && self.is_staged_current(lod)))
                    {
                        let staged = self
                            .staged_meshes
                            .remove(&lod)
                            .expect("方才已确认存在暂存网格");
                        self.commit_direct_delivery(lod, staged.key, staged.geometry, events);
                        scratch.known_blocked.clear();
                        progressed = true;
                        continue;
                    }
                    self.remove_staged_and_release_l0(lod);
                    continue;
                }
                if !self.is_staged_current(lod) {
                    self.remove_staged_and_release_l0(lod);
                    if lod.level == 0 && !self.is_chunk_faulted(lod.coord) {
                        let target = self.desired_delivery_key(lod);
                        if matches!(target, DeliveryKey::L0Pruned { .. }) {
                            self.reconcile_single_l0_field_mode(lod.coord);
                        } else if !self.is_in_flight_key_current(lod) {
                            let prio = self.physics_l0_demand.contains_key(&lod.coord);
                            let mut need_sort = false;
                            if !self.chunks.contains_key(&lod.coord) {
                                need_sort |= self.enqueue_gen(lod.coord, prio);
                            }
                            if target.is_l0_macro_shell() {
                                self.ready_mesh.insert(lod.coord);
                            } else {
                                need_sort |= self.schedule_l0_mesh_deferred(lod.coord, prio);
                            }
                            if need_sort {
                                self.sort_pending_gen();
                            }
                        }
                    } else if lod.level > 0
                        && !self.is_delivered_key_current(lod)
                        && !self.is_in_flight_key_current(lod)
                        && !self.pending_lod.contains(lod)
                    {
                        self.enqueue_pending_lod(lod, self.focus_chunk, true);
                    }
                    continue;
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
                    let staged = self
                        .staged_meshes
                        .remove(&lod)
                        .expect("方才已确认存在暂存网格");
                    if !self.is_delivered_key_current(lod) {
                        self.commit_direct_delivery(lod, staged.key, staged.geometry, events);
                        scratch.known_blocked.clear();
                        progressed = true;
                    }
                }
            }

            while let Some(act) = self.transitions.pop_action() {
                #[cfg(test)]
                {
                    self.transitions.flush_action_checks += 1;
                }
                if self.try_release_cluster(act, &mut scratch, events) {
                    scratch.known_blocked.clear();
                    progressed = true;
                }
            }

            if !progressed && !self.transitions.has_pending_work() {
                break;
            }
        }

        self.transitions.scratch = scratch;
        if self.staged_meshes.is_empty() && self.stale_delivered.is_empty() {
            self.transitions.clear_when_idle();
        }
    }

    fn try_release_cluster(
        &mut self,
        root: TransitionAction,
        scratch: &mut ClusterScratch,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        let attempt = self.try_collect_ready_cluster(root, scratch);
        if attempt != ClusterAttempt::Ready {
            self.transitions
                .record_failed_attempt(attempt, &scratch.blocked_waiter_edges);
            return false;
        }
        let mut install: Vec<(LodCoord, Arc<SurfaceGeometry>)> = Vec::new();
        let mut unload: Vec<LodCoord> = Vec::new();

        for act in scratch.cluster.drain(..) {
            match act {
                TransitionAction::Refine(anc) => {
                    self.release_refinement(anc, &mut install, &mut unload);
                    self.transitions
                        .wake_action_waiters(TransitionAction::Refine(anc));
                }
                TransitionAction::Deliver(lod) | TransitionAction::UpdateSpec(lod) => {
                    if !self.is_staged_current(lod) {
                        self.remove_staged_and_release_l0(lod);
                        continue;
                    }
                    if let Some(staged) = self.staged_meshes.remove(&lod) {
                        self.remove_stale_delivered(lod);
                        self.upsert_delivered(
                            lod,
                            DeliveredNode::new(staged.key, !staged.geometry.is_empty()),
                        );
                        if lod.level > 0 {
                            if let Some(content_rev) = staged.key.coarse_content_rev() {
                                self.lod_overlay
                                    .complete_refresh_if_matches(lod, content_rev);
                            }
                            self.on_lod_refresh_completed(lod);
                        }
                        install.push((lod, staged.geometry));
                        if matches!(act, TransitionAction::Deliver(_)) {
                            self.unload_stale_descendants(lod, &mut unload);
                        }
                        self.transitions.wake_lod(lod);
                        self.transitions.wake_action_waiters(act);
                    }
                }
            }
        }

        let total_events = install.len() + unload.len();
        if total_events <= 1 {
            for (coord, geometry) in install {
                events.push(WorldEvent::MeshReady { coord, geometry });
            }
            for coord in unload {
                events.push(WorldEvent::MeshUnloaded(coord));
            }
        } else {
            events.push(WorldEvent::MeshSwap(MeshSwapBatch { install, unload }));
        }
        true
    }

    pub(super) fn try_collect_ready_cluster(
        &self,
        root: TransitionAction,
        scratch: &mut ClusterScratch,
    ) -> ClusterAttempt {
        if scratch.known_blocked.contains(&root) {
            return ClusterAttempt::AlreadyKnownBlocked;
        }
        match self.check_action_locally_ready(root) {
            LocalReadiness::Ready => {}
            LocalReadiness::Irrelevant => return ClusterAttempt::Irrelevant(root),
            LocalReadiness::BlockedOnLod(lod) => {
                scratch.known_blocked.insert(root);
                scratch.blocked_waiter_edges.clear();
                return ClusterAttempt::BlockedOnLod {
                    lod,
                    leaf_act: root,
                };
            }
        }
        scratch.cluster.clear();
        scratch.visited.clear();
        scratch.queue.clear();
        scratch.rev_edges.clear();
        scratch.blocked_waiter_edges.clear();
        scratch.visited.insert(root);
        scratch.queue.push(root);

        while let Some(act) = scratch.queue.pop() {
            if scratch.known_blocked.contains(&act) {
                scratch.mark_blocked_ancestors(act);
                scratch.cluster.clear();
                return ClusterAttempt::BlockedOnKnownChain;
            }
            match self.check_action_locally_ready(act) {
                LocalReadiness::Ready => {}
                LocalReadiness::Irrelevant => {
                    scratch.cluster.clear();
                    return ClusterAttempt::Irrelevant(act);
                }
                LocalReadiness::BlockedOnLod(lod) => {
                    scratch.mark_blocked_ancestors(act);
                    scratch.cluster.clear();
                    return ClusterAttempt::BlockedOnLod { lod, leaf_act: act };
                }
            }
            scratch.cluster.push(act);
            let mut hit_known: Option<TransitionAction> = None;
            self.push_action_dependencies(act, &mut |dep| {
                if hit_known.is_some() {
                    return;
                }
                if scratch.known_blocked.contains(&dep) {
                    hit_known = Some(dep);
                    return;
                }
                scratch.rev_edges.entry(dep).or_default().push(act);
                if scratch.visited.insert(dep) {
                    scratch.queue.push(dep);
                }
            });
            if let Some(known_dep) = hit_known {
                scratch.mark_blocked_ancestors(act);
                scratch.cluster.clear();
                return ClusterAttempt::BlockedOnKnownAction {
                    known_dep,
                    blocked_act: act,
                };
            }
        }
        ClusterAttempt::Ready
    }

    #[inline]
    pub(super) fn delivered_covering_node(&self, lod: LodCoord) -> Option<LodCoord> {
        if self.is_delivered(lod) {
            Some(lod)
        } else {
            self.find_delivered_ancestor(lod)
        }
    }

    #[inline]
    pub(in crate::streamer) fn desired_covering_node(&self, lod: LodCoord) -> Option<LodCoord> {
        if self.is_desired(lod) {
            Some(lod)
        } else {
            self.find_desired_ancestor(lod)
        }
    }

    #[inline]
    pub(in crate::streamer) fn is_eligible_refine(&self, anc: LodCoord) -> bool {
        anc.level > 0
            && self.stale_delivered.contains(&anc)
            && self.overlaps_desired_space(anc)
            && self.find_desired_ancestor(anc).is_none()
    }

    #[inline]
    pub(in crate::streamer) fn needs_delivered_spec_update(&self, lod: LodCoord) -> bool {
        lod.level > 0
            && self.is_desired(lod)
            && self.is_delivered(lod)
            && self.delivered_spec(lod) != Some(self.lod_tree.transition_spec(lod))
    }

    pub(in crate::streamer) fn for_each_desired_leaf(
        &self,
        node: LodCoord,
        f: &mut impl FnMut(LodCoord),
    ) {
        if self.is_desired(node) {
            f(node);
            return;
        }
        if node.level == 0 || !self.overlaps_desired_space(node) {
            return;
        }
        for child in node.children() {
            self.for_each_desired_leaf(child, f);
        }
    }

    fn check_action_locally_ready(&self, act: TransitionAction) -> LocalReadiness {
        match act {
            TransitionAction::Refine(anc) => {
                if !self.is_eligible_refine(anc) {
                    return LocalReadiness::Irrelevant;
                }
                match self.first_unready_desired_descendant(anc) {
                    Some(missing) => LocalReadiness::BlockedOnLod(missing),
                    None => LocalReadiness::Ready,
                }
            }
            TransitionAction::Deliver(lod) => {
                if !self.is_desired(lod) || self.is_delivered(lod) {
                    return LocalReadiness::Irrelevant;
                }
                if let Some(anc) = self.find_delivered_ancestor(lod) {
                    return LocalReadiness::BlockedOnLod(anc);
                }
                if self.is_staged_current(lod) {
                    LocalReadiness::Ready
                } else {
                    LocalReadiness::BlockedOnLod(lod)
                }
            }
            TransitionAction::UpdateSpec(lod) => {
                if !self.needs_delivered_spec_update(lod) {
                    return LocalReadiness::Irrelevant;
                }
                if self.is_staged_current(lod) {
                    LocalReadiness::Ready
                } else {
                    LocalReadiness::BlockedOnLod(lod)
                }
            }
        }
    }

    pub(in crate::streamer) fn push_action_dependencies(
        &self,
        act: TransitionAction,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        self.push_action_dependencies_impl(act, None, push_dep);
    }

    pub(in crate::streamer) fn push_action_dependencies_memoized(
        &self,
        act: TransitionAction,
        memo: &mut PriorityDepMemo,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        self.push_action_dependencies_impl(act, Some(memo), push_dep);
    }

    fn push_action_dependencies_impl(
        &self,
        act: TransitionAction,
        mut memo: Option<&mut PriorityDepMemo>,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        match act {
            TransitionAction::Refine(anc) => {
                self.for_each_desired_leaf(anc, &mut |leaf| {
                    self.push_leaf_boundary_deps_impl(leaf, memo.as_deref_mut(), push_dep);
                });
            }
            TransitionAction::Deliver(lod) => {
                self.push_leaf_boundary_deps_impl(lod, memo.as_deref_mut(), push_dep);
                if lod.level > 0 && self.stale_ancestor_count(lod) > 0 {
                    self.push_coarsen_neighbor_spec_deps_impl(lod, memo, push_dep);
                }
            }
            TransitionAction::UpdateSpec(lod) => {
                let old_spec = self.delivered_spec(lod).unwrap_or(TransitionSpec::NONE);
                let new_spec = match memo {
                    Some(m) => m.transition_spec(&self.lod_tree, lod),
                    None => self.lod_tree.transition_spec(lod),
                };
                for (face, dir) in TRANSITION_FACE_DIRS {
                    let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2]) else {
                        continue;
                    };
                    let nb_same = LodCoord::new(lod.level, nb_c);
                    if (new_spec.faces & face.bit()) != 0 {
                        if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                            && self.is_eligible_refine(nb_anc)
                        {
                            push_dep(TransitionAction::Refine(nb_anc));
                        }
                    } else if (old_spec.faces & face.bit()) != 0
                        && self.stale_ancestor_count(nb_same) > 0
                        && let Some(target) = self.desired_covering_node(nb_same)
                        && !self.is_delivered(target)
                        && self.find_delivered_ancestor(target).is_none()
                    {
                        push_dep(TransitionAction::Deliver(target));
                    }
                    if new_spec.neighbor_faces[face.index()]
                        != old_spec.neighbor_faces[face.index()]
                        && self.needs_delivered_spec_update(nb_same)
                    {
                        push_dep(TransitionAction::UpdateSpec(nb_same));
                    }
                }
            }
        }
    }

    pub(in crate::streamer) fn push_leaf_boundary_deps_memoized(
        &self,
        leaf: LodCoord,
        memo: &mut PriorityDepMemo,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        self.push_leaf_boundary_deps_impl(leaf, Some(memo), push_dep);
    }

    fn push_leaf_boundary_deps_impl(
        &self,
        leaf: LodCoord,
        mut memo: Option<&mut PriorityDepMemo>,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        let leaf_spec = if leaf.level > 0 {
            match memo.as_deref_mut() {
                Some(m) => m.transition_spec(&self.lod_tree, leaf),
                None => self.lod_tree.transition_spec(leaf),
            }
        } else {
            TransitionSpec::NONE
        };
        for (face, dir) in TRANSITION_FACE_DIRS {
            let Some(nb_c) = leaf.coord.offset(dir[0], dir[1], dir[2]) else {
                continue;
            };
            let nb_same = LodCoord::new(leaf.level, nb_c);
            if (leaf_spec.faces & face.bit()) != 0 {
                if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                    && self.is_eligible_refine(nb_anc)
                {
                    push_dep(TransitionAction::Refine(nb_anc));
                }
            } else if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                && nb_anc.level > leaf.level
                && self.is_desired(nb_anc)
                && self.needs_delivered_spec_update_memoized(nb_anc, memo.as_deref_mut())
            {
                push_dep(TransitionAction::UpdateSpec(nb_anc));
            }
            if leaf_spec.neighbor_faces[face.index()] != 0
                && self.needs_delivered_spec_update_memoized(nb_same, memo.as_deref_mut())
            {
                push_dep(TransitionAction::UpdateSpec(nb_same));
            }
        }
    }

    #[inline]
    fn needs_delivered_spec_update_memoized(
        &self,
        nb: LodCoord,
        memo: Option<&mut PriorityDepMemo>,
    ) -> bool {
        match memo {
            Some(m) => m.needs_spec_update(self, nb),
            None => self.needs_delivered_spec_update(nb),
        }
    }

    fn push_coarsen_neighbor_spec_deps_impl(
        &self,
        parent: LodCoord,
        mut memo: Option<&mut PriorityDepMemo>,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        let mut check_neighbor = |opp_face: mesher::TransitionFace, nb: LodCoord| {
            if nb.level == 0 || !self.is_desired(nb) || !self.is_delivered(nb) {
                return;
            }
            let Some(delivered_spec) = self.delivered_spec(nb) else {
                return;
            };
            let desired_spec = match memo.as_deref_mut() {
                Some(m) => m.transition_spec(&self.lod_tree, nb),
                None => self.lod_tree.transition_spec(nb),
            };
            if delivered_spec == desired_spec {
                return;
            }
            if (delivered_spec.faces & opp_face.bit()) != (desired_spec.faces & opp_face.bit())
                || delivered_spec.neighbor_faces[opp_face.index()]
                    != desired_spec.neighbor_faces[opp_face.index()]
            {
                push_dep(TransitionAction::UpdateSpec(nb));
            }
        };

        for (face, dir) in TRANSITION_FACE_DIRS {
            let opp = opposite_face(face);
            if let Some(nb_c) = parent.coord.offset(dir[0], dir[1], dir[2]) {
                check_neighbor(opp, LodCoord::new(parent.level, nb_c));
            }
            if parent.level >= 2 {
                for child in parent.children() {
                    let touches_face = (dir[0] == 0
                        || (child.coord.x & 1) == i64::from(dir[0] > 0))
                        && (dir[1] == 0 || (child.coord.y & 1) == i64::from(dir[1] > 0))
                        && (dir[2] == 0 || (child.coord.z & 1) == i64::from(dir[2] > 0));
                    if touches_face
                        && let Some(nb_sub_c) = child.coord.offset(dir[0], dir[1], dir[2])
                    {
                        check_neighbor(opp, LodCoord::new(child.level, nb_sub_c));
                    }
                }
            }
        }
    }

    /// 极简空祖先安全退场：仅当候选空祖先子树相邻的所有已交付节点均无非空覆盖、
    /// 无待更新 `TransitionSpec` 且无未交付刷新义务时直接退场，让空域首砖无需等待异步链即可当帧上屏。
    /// 任何存在待更新 `UpdateSpec`、非空在屏邻块或未交付内容刷新的情况一律保守留待原子换挡簇统一结算。
    fn retire_safe_empty_ancestors(&mut self, events: &mut Vec<WorldEvent>) -> bool {
        if self.empty_stale_refine_candidates.is_empty() {
            return false;
        }
        #[cfg(test)]
        {
            self.transitions.flush_empty_retire_runs += 1;
        }
        let mut candidates: HashSet<LodCoord> = self
            .empty_stale_refine_candidates
            .iter()
            .copied()
            .filter(|&anc| self.is_eligible_refine(anc) && !self.delivered_non_empty(anc))
            .collect();
        if candidates.is_empty() {
            return false;
        }
        loop {
            let mut removed_any = false;
            let snapshot: Vec<LodCoord> = candidates.iter().copied().collect();
            for anc in snapshot {
                if !self.can_retire_empty_ancestor(anc, &candidates) {
                    candidates.remove(&anc);
                    removed_any = true;
                }
            }
            if !removed_any || candidates.is_empty() {
                break;
            }
        }
        if candidates.is_empty() {
            return false;
        }
        let mut retired: Vec<LodCoord> = candidates.into_iter().collect();
        retired.sort_unstable_by_key(|n| (n.level, n.coord.z, n.coord.y, n.coord.x));
        let mut progressed = false;
        for anc in retired {
            self.remove_stale_delivered(anc);
            if self.remove_delivered(anc).is_some() {
                self.push_mesh_unloaded_event(anc, events);
                let mut staged_leaves = Vec::new();
                self.for_each_desired_leaf(anc, &mut |leaf| {
                    if self.staged_meshes.contains_key(&leaf) {
                        staged_leaves.push(leaf);
                    }
                });
                for leaf in staged_leaves {
                    self.transitions
                        .mark_action_dirty(TransitionAction::Deliver(leaf));
                }
                progressed = true;
            }
        }
        progressed
    }

    fn can_retire_empty_ancestor(&self, anc: LodCoord, retiring: &HashSet<LodCoord>) -> bool {
        let mut safe = true;
        self.for_each_split_in_subtree(anc, &mut |m| {
            if !safe {
                return;
            }
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let Some(nb_c) = m.coord.offset(dx, dy, dz) else {
                            continue;
                        };
                        let nb_same = LodCoord::new(m.level, nb_c);
                        let Some(nb_cov) = self.delivered_covering_node(nb_same) else {
                            continue;
                        };
                        if nb_cov == anc || retiring.contains(&nb_cov) {
                            continue;
                        }
                        if self.is_desired(nb_cov) {
                            if nb_cov.level == m.level
                                && self.needs_delivered_spec_update(nb_cov)
                                && !self.is_node_guaranteed_surface_free(nb_cov)
                            {
                                safe = false;
                                return;
                            }
                        } else if !self.is_node_guaranteed_surface_free(nb_cov) {
                            safe = false;
                            return;
                        }
                    }
                }
            }
        });
        safe
    }

    /// 节点级保守判空：仅当粗节点在屏为空、无未交付内容刷新、无活跃脏块覆盖（含构网边带）、
    /// 无未同步存储故障或 Halo 内故障块，且 `Full` 域宏壳分类为单态均匀体素时返回 `true`。
    /// 既阻断粗网格漏采孤立奇数点后改面显形造成的半边撕裂，也不引入逐面/逐棱/子盒证明器。
    #[inline]
    fn is_node_guaranteed_surface_free(&self, node: LodCoord) -> bool {
        if node.level == 0
            || self.delivered_non_empty(node)
            || self.lod_overlay.has_refresh(node)
            || self.lod_overlay.has_dirty_in_node(node)
        {
            return false;
        }
        if let Some(storage) = self.storage.as_deref()
            && storage.faulted_seq() != self.last_synced_storage_fault_seq
        {
            return false;
        }
        if !self.faulted_chunks.is_empty() {
            let step = 1_i128 << node.level;
            let margin_neg = (2 * step + 31) / 32;
            let margin_pos = (step + 31) / 32;
            let (Ok(x0), Ok(y0), Ok(z0), Ok(x1), Ok(y1), Ok(z1)) = (
                i64::try_from(i128::from(node.coord.x) * step - margin_neg),
                i64::try_from(i128::from(node.coord.y) * step - margin_neg),
                i64::try_from(i128::from(node.coord.z) * step - margin_neg),
                i64::try_from((i128::from(node.coord.x) + 1) * step - 1 + margin_pos),
                i64::try_from((i128::from(node.coord.y) + 1) * step - 1 + margin_pos),
                i64::try_from((i128::from(node.coord.z) + 1) * step - 1 + margin_pos),
            ) else {
                return false;
            };
            if self
                .has_faulted_in_chunk_box(ChunkCoord::new(x0, y0, z0), ChunkCoord::new(x1, y1, z1))
            {
                return false;
            }
        }
        let class = self.classify_lod_node_cached(node, TerrainFieldMode::Full);
        self.generator.uniform_sample_for_class(class).is_some()
    }

    fn for_each_split_in_subtree(&self, node: LodCoord, f: &mut impl FnMut(LodCoord)) {
        if node.level == 0 || !self.overlaps_desired_space(node) || self.is_desired(node) {
            return;
        }
        f(node);
        if node.level > 1 {
            for child in node.children() {
                if self.lod_tree.is_split(child) || !self.is_desired(child) {
                    self.for_each_split_in_subtree(child, f);
                }
            }
        }
    }

    fn release_refinement(
        &mut self,
        anc: LodCoord,
        install: &mut Vec<(LodCoord, Arc<SurfaceGeometry>)>,
        unload: &mut Vec<LodCoord>,
    ) {
        self.release_staged_descendants(anc, install, unload);
        self.remove_stale_delivered(anc);
        if self.remove_delivered(anc).is_some() {
            self.release_unloaded_l0(anc);
            if anc.level > 0 {
                self.lod_overlay.clear_refresh(anc);
            }
            unload.push(anc);
        }
    }

    fn release_staged_descendants(
        &mut self,
        lod: LodCoord,
        install: &mut Vec<(LodCoord, Arc<SurfaceGeometry>)>,
        unload: &mut Vec<LodCoord>,
    ) {
        if self.is_desired(lod) {
            if !self.is_staged_current(lod) {
                self.remove_staged_and_release_l0(lod);
                return;
            }
            if let Some(staged) = self.staged_meshes.remove(&lod) {
                self.remove_stale_delivered(lod);
                self.upsert_delivered(
                    lod,
                    DeliveredNode::new(staged.key, !staged.geometry.is_empty()),
                );
                if lod.level > 0 {
                    if let Some(content_rev) = staged.key.coarse_content_rev() {
                        self.lod_overlay
                            .complete_refresh_if_matches(lod, content_rev);
                    }
                    self.on_lod_refresh_completed(lod);
                }
                install.push((lod, staged.geometry));
                self.unload_stale_descendants(lod, unload);
                self.transitions
                    .wake_action_waiters(TransitionAction::Deliver(lod));
            }
            return;
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return;
        }
        for child in lod.children() {
            self.release_staged_descendants(child, install, unload);
        }
    }

    pub(in crate::streamer) fn unload_stale_descendants_events(
        &mut self,
        anc: LodCoord,
        events: &mut Vec<WorldEvent>,
    ) {
        let mut unloaded = Vec::new();
        self.unload_stale_descendants(anc, &mut unloaded);
        for coord in unloaded {
            events.push(WorldEvent::MeshUnloaded(coord));
        }
    }

    fn unload_stale_descendants(&mut self, anc: LodCoord, unload: &mut Vec<LodCoord>) {
        if anc.level == 0 || self.stale_ancestor_count(anc) == 0 {
            return;
        }
        let mut descendants = Vec::new();
        self.collect_stale_descendants_under(anc, &mut descendants);
        for d in descendants {
            self.remove_stale_delivered(d);
            if self.remove_delivered(d).is_some() {
                self.release_unloaded_l0(d);
                if d.level > 0 {
                    self.lod_overlay.clear_refresh(d);
                }
                unload.push(d);
            }
        }
    }

    fn collect_stale_descendants_under(&self, node: LodCoord, out: &mut Vec<LodCoord>) {
        if node.level == 0 || self.stale_ancestor_count(node) == 0 {
            return;
        }
        for child in node.children() {
            if self.stale_delivered.contains(&child) {
                out.push(child);
            }
            if child.level > 0 && self.stale_ancestor_count(child) > 0 {
                self.collect_stale_descendants_under(child, out);
            }
        }
    }

    fn release_unloaded_l0(&mut self, lod: LodCoord) {
        if lod.level == 0 {
            self.release_visual_l0_geometry(lod.coord);
        }
    }

    fn push_mesh_unloaded_event(&mut self, lod: LodCoord, events: &mut Vec<WorldEvent>) {
        self.release_unloaded_l0(lod);
        if lod.level > 0 {
            self.lod_overlay.clear_refresh(lod);
        }
        events.push(WorldEvent::MeshUnloaded(lod));
    }

    pub(in crate::streamer) fn first_unready_desired_descendant(
        &self,
        lod: LodCoord,
    ) -> Option<LodCoord> {
        if self.is_desired(lod) {
            let ready = self.is_delivered(lod)
                || self.is_staged_current(lod)
                || (lod.level == 0 && self.is_chunk_faulted(lod.coord));
            return (!ready).then_some(lod);
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return None;
        }
        for child in lod.children() {
            if let Some(missing) = self.first_unready_desired_descendant(child) {
                return Some(missing);
            }
        }
        None
    }

    #[inline]
    pub(in crate::streamer) fn overlaps_desired_space(&self, lod: LodCoord) -> bool {
        self.lod_tree.overlaps_desired_space(lod)
    }

    /// 白盒测试不变量核对：将全部增量过渡索引（`stale_ancestor_counts`、`empty_stale_refine_candidates`、
    /// `pending_spec_updates` 与 `pending_lod` 去重集合）与全表真值逐项比对，校验交付键层级一致性，
    /// 并核查无漏放行的就绪簇。
    #[cfg(test)]
    pub(in crate::streamer) fn assert_transition_index_consistent(&self) {
        for (coord, node) in &self.delivered[0] {
            assert!(
                !matches!(node.key, DeliveryKey::Coarse { .. }),
                "delivered[0] 节点 {coord:?} 不得携带 Coarse 交付键"
            );
        }
        for lvl in 1..=MAX_LOD_LEVEL {
            for (&coord, node) in &self.delivered[lvl as usize] {
                let lod = LodCoord::new(lvl, coord);
                let DeliveryKey::Coarse { content_rev, .. } = node.key else {
                    panic!(
                        "delivered[{lvl}] 节点 {coord:?} 必须携带 Coarse 交付键，实得 {:?}",
                        node.key
                    );
                };
                assert!(
                    content_rev <= self.lod_overlay.content_rev(lod),
                    "delivered[{lvl}] 节点 {coord:?} 的 content_rev({content_rev}) 不得超前于权威代次({})",
                    self.lod_overlay.content_rev(lod)
                );
            }
        }
        for (&lod, staged) in &self.staged_meshes {
            assert_eq!(
                lod.level == 0,
                !matches!(staged.key, DeliveryKey::Coarse { .. }),
                "staged_meshes 节点 {lod:?} 的 DeliveryKey 变体必须与层级一致"
            );
        }
        for (&coord, meta) in &self.in_flight_mesh {
            assert!(
                !matches!(
                    meta.key,
                    DeliveryKey::Coarse { .. } | DeliveryKey::L0Pruned { .. }
                ),
                "in_flight_mesh 节点 {coord:?} 交付键非法: {:?}",
                meta.key
            );
        }
        for (&lod, meta) in &self.in_flight_lod {
            assert!(
                lod.level > 0 && matches!(meta.key, DeliveryKey::Coarse { .. }),
                "in_flight_lod 节点 {lod:?} 必须携带 Coarse 交付键"
            );
        }

        let mut expected_anc_counts: HashMap<LodCoord, u32> = HashMap::new();
        let mut expected_empty_candidates: HashSet<LodCoord> = HashSet::new();
        for &d in &self.stale_delivered {
            if d.level > 0 && !self.delivered_non_empty(d) {
                expected_empty_candidates.insert(d);
            }
            let mut cur = d;
            while cur.level < MAX_LOD_LEVEL {
                cur = cur.parent();
                *expected_anc_counts.entry(cur).or_insert(0) += 1;
            }
        }
        assert_eq!(
            self.stale_ancestor_counts, expected_anc_counts,
            "stale_ancestor_counts 必须与 stale_delivered 逐项一致"
        );
        assert_eq!(
            self.empty_stale_refine_candidates, expected_empty_candidates,
            "empty_stale_refine_candidates 必须与空覆盖 stale 粗节点集合一致"
        );

        let mut expected_pending_specs: HashSet<LodCoord> = HashSet::new();
        for lvl in 1..=MAX_LOD_LEVEL {
            for &coord in self.delivered[lvl as usize].keys() {
                let lod = LodCoord::new(lvl, coord);
                if self.needs_delivered_spec_update(lod) {
                    expected_pending_specs.insert(lod);
                }
            }
        }
        assert_eq!(
            self.pending_spec_updates, expected_pending_specs,
            "pending_spec_updates 必须与已交付粗块中 needs_delivered_spec_update 全集逐项一致"
        );
        self.pending_lod.assert_consistent();

        // 若当前无待处理增量脏项，全表扫描复核不得存在任何可释放的簇。
        if !self.transitions.has_pending_work() {
            let mut scratch = ClusterScratch::default();
            for &stale in &self.stale_delivered {
                if let Some(anc) = self.find_desired_ancestor(stale) {
                    assert!(
                        !self.is_delivered(anc),
                        "存在漏卸载的已覆盖 stale 节点 {stale:?} (anc={anc:?})"
                    );
                } else if self.is_eligible_refine(stale) {
                    assert_ne!(
                        self.try_collect_ready_cluster(
                            TransitionAction::Refine(stale),
                            &mut scratch,
                        ),
                        ClusterAttempt::Ready,
                        "存在漏放行的就绪 Refine({stale:?})"
                    );
                } else {
                    panic!("存在漏卸载的无替代 stale 节点 {stale:?}");
                }
            }
            for &lod in self.staged_meshes.keys() {
                assert!(
                    self.is_desired(lod),
                    "staged_meshes 存在漏清理的非期望节点 {lod:?}"
                );
                assert!(
                    self.is_staged_current(lod),
                    "staged_meshes 存在漏清理的过期/失配交付键节点 {lod:?} (staged={:?}, target={:?})",
                    self.staged_key(lod),
                    self.desired_delivery_key(lod),
                );
                if !self.is_delivered(lod) {
                    if self.find_delivered_ancestor(lod).is_none() {
                        assert_ne!(
                            self.try_collect_ready_cluster(
                                TransitionAction::Deliver(lod),
                                &mut scratch,
                            ),
                            ClusterAttempt::Ready,
                            "存在漏放行的就绪 Deliver({lod:?})"
                        );
                    }
                } else if self.needs_delivered_spec_update(lod) {
                    assert_ne!(
                        self.try_collect_ready_cluster(
                            TransitionAction::UpdateSpec(lod),
                            &mut scratch,
                        ),
                        ClusterAttempt::Ready,
                        "存在漏放行的就绪 UpdateSpec({lod:?})"
                    );
                } else {
                    panic!("staged_meshes 存在漏消费的同 spec 已交付节点 {lod:?}");
                }
            }
        }
    }
}

/// 单轮 `refresh_coarsening_priorities` 专用的无副作用依赖判定记忆表。
#[derive(Default)]
pub(in crate::streamer) struct PriorityDepMemo {
    specs: crate::lod_tree::FastHashMap<LodCoord, TransitionSpec>,
}

impl PriorityDepMemo {
    #[inline]
    fn transition_spec(
        &mut self,
        lod_tree: &crate::lod_tree::LodTree,
        lod: LodCoord,
    ) -> TransitionSpec {
        if let Some(&spec) = self.specs.get(&lod) {
            return spec;
        }
        let spec = lod_tree.transition_spec(lod);
        self.specs.insert(lod, spec);
        spec
    }

    #[inline]
    fn needs_spec_update(&mut self, streamer: &WorldStreamer, nb: LodCoord) -> bool {
        if nb.level == 0 || !streamer.is_desired(nb) || !streamer.is_delivered(nb) {
            return false;
        }
        match streamer.delivered_spec(nb) {
            None => false,
            Some(old_spec) => old_spec != self.transition_spec(&streamer.lod_tree, nb),
        }
    }
}
