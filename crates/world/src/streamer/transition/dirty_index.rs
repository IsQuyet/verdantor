//! 暂存网格挂接与增量过渡脏索引维护。

use std::sync::Arc;

use mesher::SurfaceGeometry;
#[cfg(test)]
use mesher::TransitionSpec;
use voxel::ChunkCoord;

use super::TransitionAction;
use crate::{
    lod::LodCoord,
    streamer::{WorldStreamer, delivery_key::DeliveryKey},
};

impl WorldStreamer {
    #[inline]
    pub(in crate::streamer) fn stale_ancestor_count(&self, lod: LodCoord) -> u32 {
        self.delivery.stale_ancestor_count(lod)
    }

    pub(in crate::streamer) fn insert_stale_delivered(&mut self, lod: LodCoord) -> bool {
        if !self.delivery.insert_stale_raw(lod) {
            return false;
        }
        if self.is_eligible_refine(lod) {
            self.delivery
                .mark_action_dirty(TransitionAction::Refine(lod));
        } else {
            self.delivery.mark_stale_cleanup_dirty(lod);
        }
        true
    }

    pub(in crate::streamer) fn remove_stale_delivered(&mut self, lod: LodCoord) -> bool {
        self.delivery.remove_stale(lod)
    }

    /// 唯一写入暂存网格表的入口（网格载荷与完整 [`DeliveryKey`] 原子绑定并唤醒过渡索引）。
    pub(in crate::streamer) fn stage_node(
        &mut self,
        lod: LodCoord,
        key: DeliveryKey,
        geometry: Arc<SurfaceGeometry>,
    ) {
        self.delivery.insert_staged(lod, key, geometry);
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
        let content_rev =
            refresh_rev.unwrap_or_else(|| self.residency.lod_overlay().content_rev(lod));
        self.stage_node(lod, DeliveryKey::coarse(mode, spec, content_rev), geom);
    }

    pub(in crate::streamer) fn on_mesh_staged(&mut self, lod: LodCoord) {
        self.delivery.wake_lod(lod);
        if !self.is_desired(lod) || !self.is_staged_current(lod) {
            self.delivery.mark_staged_cleanup_dirty(lod);
            return;
        }
        if !self.is_delivered(lod) {
            if let Some(anc) = self.find_delivered_ancestor(lod) {
                self.delivery
                    .mark_action_dirty(TransitionAction::Refine(anc));
            } else {
                self.delivery
                    .mark_action_dirty(TransitionAction::Deliver(lod));
            }
        } else if self.needs_delivered_spec_update(lod) {
            self.delivery
                .mark_action_dirty(TransitionAction::UpdateSpec(lod));
        } else {
            self.delivery.mark_staged_cleanup_dirty(lod);
        }
    }

    pub(in crate::streamer) fn sync_pending_spec_update(&mut self, lod: LodCoord) -> bool {
        if lod.level == 0 {
            return false;
        }
        let needs = self.needs_delivered_spec_update(lod);
        self.delivery.apply_pending_spec_update(lod, needs)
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
        self.delivery.apply_pending_spec_update(lod, needs)
    }

    pub(in crate::streamer) fn rebuild_pending_spec_updates_full(&mut self) {
        let lod_tree = self.scheduling.lod_tree();
        self.delivery
            .rebuild_pending_spec_updates_full(|lod, delivered_spec| {
                lod.level > 0
                    && lod_tree.is_desired(lod)
                    && delivered_spec != Some(lod_tree.transition_spec(lod))
            });
    }

    pub(in crate::streamer) fn on_lod_delivered(&mut self, lod: LodCoord) {
        self.delivery.on_lod_delivered(lod);
    }

    pub(in crate::streamer) fn on_lod_unloaded(&mut self, lod: LodCoord) {
        self.delivery.on_lod_unloaded(lod);
    }

    pub(in crate::streamer) fn on_lod_refresh_completed(&mut self, lod: LodCoord) {
        self.delivery.on_lod_refresh_completed(lod);
    }

    pub(in crate::streamer) fn wake_lod(&mut self, lod: LodCoord) {
        self.delivery.wake_lod(lod);
    }

    pub(in crate::streamer) fn wake_lod_and_action(
        &mut self,
        lod: LodCoord,
        act: TransitionAction,
    ) {
        self.delivery.wake_lod_and_action(lod, act);
    }

    pub(in crate::streamer) fn mark_staged_l0_invalidated(&mut self, coord: ChunkCoord) {
        self.delivery.mark_staged_l0_invalidated(coord);
    }

    /// 供低频全局状态变化（`force` 切面重算、`max_lod` 切换、编辑修改 `active_surface_dirty_l0` 或故障事件）
    /// 将当前活跃的过渡候选重新入队，并清空可能失效的旧等待链。
    pub(in crate::streamer) fn mark_all_transitions_dirty(&mut self) {
        let lod_tree = self.scheduling.lod_tree();
        let max_lod = self.config.max_lod;
        let stale_keys = self.delivery.stale_keys();
        let eligible: std::collections::HashSet<LodCoord> = stale_keys
            .into_iter()
            .filter(|&stale| {
                stale.level > 0
                    && lod_tree.overlaps_desired_space(stale)
                    && lod_tree.find_desired_ancestor(stale, max_lod).is_none()
            })
            .collect();
        self.delivery
            .mark_all_transitions_dirty_with(|stale| eligible.contains(&stale));
    }
}
