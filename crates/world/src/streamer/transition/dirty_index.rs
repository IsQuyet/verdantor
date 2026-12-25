//! 暂存网格挂接与增量过渡脏索引维护。

use std::sync::Arc;

use mesher::SurfaceGeometry;
#[cfg(test)]
use mesher::TransitionSpec;
use voxel::ChunkCoord;

use super::TransitionAction;
use crate::{
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::TRANSITION_FACE_DIRS,
    streamer::{
        WorldStreamer,
        delivery_key::{DeliveryKey, StagedNode},
    },
};

impl WorldStreamer {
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
        self.apply_pending_spec_update(lod, needs)
    }

    pub(in crate::streamer) fn sync_pending_spec_update_with_spec(
        &mut self,
        lod: LodCoord,
        new_spec: mesher::TransitionSpec,
    ) -> bool {
        if lod.level == 0 {
            return false;
        }
        let needs = self.is_desired(lod)
            && self.is_delivered(lod)
            && self.delivered_spec(lod) != Some(new_spec);
        self.apply_pending_spec_update(lod, needs)
    }

    fn apply_pending_spec_update(&mut self, lod: LodCoord, needs: bool) -> bool {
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
