//! 暂存网格挂接与增量过渡脏索引维护。

use std::sync::Arc;

use voxel::{ChunkCoord, LodCoord};
use world::VoxelWorld;

use super::TransitionAction;
use crate::{
    mesh_pack::PackedTerrainMesh,
    visual_streamer::{VisualStreamer, delivery_key::DeliveryKey},
};

impl VisualStreamer {
    #[inline]
    pub(in crate::visual_streamer) fn stale_ancestor_count(&self, lod: LodCoord) -> u32 {
        self.delivery.stale_ancestor_count(lod)
    }

    pub(in crate::visual_streamer) fn insert_stale_delivered(&mut self, lod: LodCoord) -> bool {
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

    pub(in crate::visual_streamer) fn remove_stale_delivered(&mut self, lod: LodCoord) -> bool {
        self.delivery.remove_stale(lod)
    }

    /// 唯一写入暂存网格表的入口（网格载荷与完整 [`DeliveryKey`] 原子绑定并唤醒过渡索引）。
    pub(in crate::visual_streamer) fn stage_node(
        &mut self,
        world: &VoxelWorld,
        lod: LodCoord,
        key: DeliveryKey,
        mesh: Option<Arc<PackedTerrainMesh>>,
    ) {
        self.delivery.insert_staged(lod, key, mesh);
        self.on_mesh_staged(world, lod);
    }

    pub(in crate::visual_streamer) fn on_mesh_staged(&mut self, world: &VoxelWorld, lod: LodCoord) {
        self.delivery.wake_lod(lod);
        if !self.is_desired(lod) || !self.is_staged_current(world, lod) {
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

    pub(in crate::visual_streamer) fn sync_pending_spec_update(&mut self, lod: LodCoord) -> bool {
        if lod.level == 0 {
            return false;
        }
        let needs = self.needs_delivered_spec_update(lod);
        self.delivery.apply_pending_spec_update(lod, needs)
    }

    pub(in crate::visual_streamer) fn sync_pending_spec_update_with_spec(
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

    pub(in crate::visual_streamer) fn rebuild_pending_spec_updates_full(&mut self) {
        let lod_tree = self.scheduling.lod_tree();
        self.delivery
            .rebuild_pending_spec_updates_full(|lod, delivered_spec| {
                lod.level > 0
                    && lod_tree.is_desired(lod)
                    && delivered_spec != Some(lod_tree.transition_spec(lod))
            });
    }

    pub(in crate::visual_streamer) fn on_lod_delivered(&mut self, lod: LodCoord) {
        self.delivery.on_lod_delivered(lod);
        // 仅当交付节点为非期望的 L2+ 旧祖先时才可能改变 pending_lod（level >= 1）中后代的 is_lod_backed。
        if lod.level >= 2
            && !self.scheduling.pending_lod_is_empty()
            && !self.scheduling.lod_tree().is_desired(lod)
        {
            self.scheduling.mark_pending_lod_reclassify_dirty();
        }
    }

    pub(in crate::visual_streamer) fn on_lod_unloaded(&mut self, lod: LodCoord) {
        self.delivery.on_lod_unloaded(lod);
        // 仅当卸载节点为非期望的 L2+ 旧祖先时才可能改变 pending_lod（level >= 1）中后代的 is_lod_backed。
        if lod.level >= 2
            && !self.scheduling.pending_lod_is_empty()
            && !self.scheduling.lod_tree().is_desired(lod)
        {
            self.scheduling.mark_pending_lod_reclassify_dirty();
        }
    }

    pub(in crate::visual_streamer) fn on_lod_refresh_completed(&mut self, lod: LodCoord) {
        self.delivery.on_lod_refresh_completed(lod);
    }

    pub(in crate::visual_streamer) fn wake_lod(&mut self, lod: LodCoord) {
        self.delivery.wake_lod(lod);
    }

    pub(in crate::visual_streamer) fn wake_lod_and_action(
        &mut self,
        lod: LodCoord,
        act: TransitionAction,
    ) {
        self.delivery.wake_lod_and_action(lod, act);
    }

    pub(in crate::visual_streamer) fn mark_staged_l0_invalidated(&mut self, coord: ChunkCoord) {
        self.delivery.mark_staged_l0_invalidated(coord);
    }

    pub(in crate::visual_streamer) fn mark_all_transitions_dirty(&mut self) {
        let lod_tree = self.scheduling.lod_tree();
        let max_lod = self.config.max_lod;
        let stale_keys = self.delivery.stale_keys();
        let eligible: bevy::platform::collections::HashSet<LodCoord> = stale_keys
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
