//! 原子换挡簇释放状态机与闭环依赖收集。

use mesher::TransitionSpec;

use super::{
    ClusterAttempt, ClusterScratch, LocalReadiness, TransitionAction, geometry::opposite_face,
};
use crate::{
    lod::LodCoord,
    lod_tree::TRANSITION_FACE_DIRS,
    streamer::{MeshSwapBatch, WorldEvent, WorldStreamer},
};

impl WorldStreamer {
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

            if self.transitions.empty_retire_dirty {
                self.transitions.empty_retire_dirty = false;
                if self.retire_safe_empty_ancestors(events) {
                    scratch.known_blocked.clear();
                    progressed = true;
                }
            }
            if !self.transitions.dirty_spec_promote.is_empty()
                && self.promote_dirty_surface_free_delivered_specs()
            {
                scratch.known_blocked.clear();
                progressed = true;
            }

            while let Some(stale) = self.transitions.pop_stale_cleanup() {
                if !self.stale_delivered.contains(&stale) {
                    continue;
                }
                if let Some(anc) = self.find_desired_ancestor(stale) {
                    if self.is_delivered(anc) {
                        self.remove_stale_delivered(stale);
                        if self.remove_delivered(stale) {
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
                    if self.remove_delivered(stale) {
                        self.push_mesh_unloaded_event(stale, events);
                        scratch.known_blocked.clear();
                        progressed = true;
                    }
                }
            }

            while let Some(lod) = self.transitions.pop_staged_cleanup() {
                if !self.staged_meshes.contains_key(&lod) {
                    continue;
                }
                if !self.is_desired(lod) {
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_specs.remove(&lod);
                    self.staged_lod_modes.remove(&lod);
                    self.staged_lod_refresh_revs.remove(&lod);
                    if lod.level == 0 {
                        self.release_visual_l0_geometry(lod.coord);
                    }
                    continue;
                }
                if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_modes.remove(&lod);
                    self.release_visual_l0_geometry(lod.coord);
                    if !self.is_chunk_faulted(lod.coord) {
                        let prio = self.physics_l0_demand.contains_key(&lod.coord);
                        let mut need_sort = false;
                        if !self.chunks.contains_key(&lod.coord) {
                            need_sort |= self.enqueue_gen(lod.coord, prio);
                        }
                        need_sort |= self.schedule_l0_mesh_deferred(lod.coord, prio);
                        if need_sort {
                            self.sort_pending_gen();
                        }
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
                    let is_fresh_refresh = lod.level > 0
                        && self.lod_overlay.has_refresh(lod)
                        && self.is_staged_lod_content_current(lod);
                    let staged_geom = self.staged_meshes.remove(&lod);
                    self.staged_lod_specs.remove(&lod);
                    let staged_mode = self.staged_lod_modes.remove(&lod);
                    let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                    let is_fresh_mode_flip = lod.level > 0
                        && staged_mode.is_some_and(|mode| {
                            mode == self.desired_lod_field_mode(lod)
                                && self.delivered_lod_modes.get(&lod) != Some(&mode)
                        });
                    if (is_fresh_refresh || is_fresh_mode_flip)
                        && let Some(geom) = staged_geom
                    {
                        self.remove_stale_delivered(lod);
                        if let Some(mode) = staged_mode {
                            self.delivered_lod_modes.insert(lod, mode);
                        }
                        self.lod_overlay
                            .complete_refresh_if_matches(lod, staged_refresh_rev);
                        self.push_mesh_ready_event(lod, geom, events);
                        self.unload_stale_descendants(lod, events);
                        self.on_lod_refresh_completed(lod);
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
        let mut batch_events = Vec::new();
        let mut unloaded_non_empty = Vec::new();
        let mut unloaded_refreshes = Vec::new();
        for act in scratch.cluster.drain(..) {
            match act {
                TransitionAction::Refine(anc) => {
                    self.release_refinement_tracked(
                        anc,
                        &mut batch_events,
                        &mut unloaded_non_empty,
                        &mut unloaded_refreshes,
                    );
                    self.transitions
                        .wake_action_waiters(TransitionAction::Refine(anc));
                }
                TransitionAction::Deliver(lod) | TransitionAction::UpdateSpec(lod) => {
                    if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_modes.remove(&lod);
                        self.release_visual_l0_geometry(lod.coord);
                        continue;
                    }
                    if let Some(geom) = self.staged_meshes.remove(&lod) {
                        let staged_spec = self.staged_lod_specs.remove(&lod);
                        let staged_mode = self.staged_lod_modes.remove(&lod);
                        let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                        self.remove_stale_delivered(lod);
                        self.insert_delivered(lod);
                        if let Some(spec) = staged_spec {
                            self.delivered_lod_specs.insert(lod, spec);
                            let _ = self.sync_pending_spec_update(lod);
                        }
                        if let Some(mode) = staged_mode {
                            self.delivered_lod_modes.insert(lod, mode);
                        }
                        if lod.level > 0 {
                            self.lod_overlay
                                .complete_refresh_if_matches(lod, staged_refresh_rev);
                            self.on_lod_refresh_completed(lod);
                        }
                        self.push_mesh_ready_event(lod, geom, &mut batch_events);
                        if matches!(act, TransitionAction::Deliver(_)) {
                            self.unload_stale_descendants_tracked(
                                lod,
                                &mut batch_events,
                                &mut unloaded_non_empty,
                                &mut unloaded_refreshes,
                            );
                        }
                        self.transitions.wake_lod(lod);
                        self.transitions.wake_action_waiters(act);
                    }
                }
            }
        }
        if batch_events.len() <= 1 {
            events.extend(batch_events);
        } else {
            let mut install = Vec::new();
            let mut unload = Vec::new();
            for ev in batch_events {
                match ev {
                    WorldEvent::MeshReady { coord, geometry } => install.push((coord, geometry)),
                    WorldEvent::MeshUnloaded(coord) => unload.push(coord),
                    other => events.push(other),
                }
            }
            if !install.is_empty() || !unload.is_empty() {
                self.pending_swap_unloaded_non_empty
                    .extend(unloaded_non_empty);
                for (u, state) in unloaded_refreshes {
                    self.pending_swap_unloaded_refreshes.insert(u, state);
                }
                events.push(WorldEvent::MeshSwap(MeshSwapBatch { install, unload }));
            }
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
            && self.delivered_lod_specs.get(&lod) != Some(&self.lod_tree.transition_spec(lod))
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

    #[inline]
    pub(in crate::streamer) fn is_staged_lod_content_current(&self, lod: LodCoord) -> bool {
        match self.lod_overlay.refresh_rev(lod) {
            None => true,
            Some(rev) => self.staged_lod_refresh_revs.get(&lod) == Some(&rev),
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
                if !self.staged_meshes.contains_key(&lod) {
                    return LocalReadiness::BlockedOnLod(lod);
                }
                let ready = if lod.level == 0 {
                    self.is_staged_l0_valid(lod.coord)
                } else {
                    self.is_staged_lod_content_current(lod)
                        && self.staged_lod_specs.get(&lod).copied()
                            == Some(self.lod_tree.transition_spec(lod))
                };
                if ready {
                    LocalReadiness::Ready
                } else {
                    LocalReadiness::BlockedOnLod(lod)
                }
            }
            TransitionAction::UpdateSpec(lod) => {
                if !self.needs_delivered_spec_update(lod) {
                    return LocalReadiness::Irrelevant;
                }
                let ready = self.is_staged_lod_content_current(lod)
                    && self.staged_meshes.contains_key(&lod)
                    && self.staged_lod_specs.get(&lod).copied()
                        == Some(self.lod_tree.transition_spec(lod));
                if ready {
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
        match act {
            TransitionAction::Refine(anc) => {
                self.for_each_desired_leaf(anc, &mut |leaf| {
                    self.push_leaf_boundary_deps(leaf, push_dep);
                });
            }
            TransitionAction::Deliver(lod) => {
                self.push_leaf_boundary_deps(lod, push_dep);
                if lod.level > 0 && self.stale_ancestor_count(lod) > 0 {
                    self.push_coarsen_neighbor_spec_deps(lod, push_dep);
                }
            }
            TransitionAction::UpdateSpec(lod) => {
                let old_spec = self
                    .delivered_lod_specs
                    .get(&lod)
                    .copied()
                    .unwrap_or(TransitionSpec::NONE);
                let new_spec = self.lod_tree.transition_spec(lod);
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
                        && !self.is_delivered_spec_update_boundary_free(nb_same)
                    {
                        push_dep(TransitionAction::UpdateSpec(nb_same));
                    }
                }
            }
        }
    }

    pub(in crate::streamer) fn push_leaf_boundary_deps(
        &self,
        leaf: LodCoord,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        let leaf_spec = if leaf.level > 0 {
            self.lod_tree.transition_spec(leaf)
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
                && self.needs_delivered_spec_update(nb_anc)
                && !self.is_delivered_spec_face_update_boundary_free(nb_anc, opposite_face(face))
            {
                push_dep(TransitionAction::UpdateSpec(nb_anc));
            }
            if leaf_spec.neighbor_faces[face.index()] != 0
                && self.needs_delivered_spec_update(nb_same)
                && !self.is_delivered_spec_face_update_boundary_free(nb_same, opposite_face(face))
            {
                push_dep(TransitionAction::UpdateSpec(nb_same));
            }
        }
    }

    fn push_coarsen_neighbor_spec_deps(
        &self,
        parent: LodCoord,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        let mut check_neighbor = |opp_face: mesher::TransitionFace, nb: LodCoord| {
            if !self.needs_delivered_spec_update(nb) {
                return;
            }
            let delivered_spec = self
                .delivered_lod_specs
                .get(&nb)
                .copied()
                .unwrap_or(TransitionSpec::NONE);
            let desired_spec = self.lod_tree.transition_spec(nb);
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
}
