//! 视图切面协调与增量队列重对账。

use std::sync::Arc;

use bevy::platform::collections::HashSet;

use voxel::{ChunkCoord, LodCoord, MAX_LOD_LEVEL};
use world::VoxelWorld;

use super::MANHATTAN_2_OFFSETS;
use crate::{
    lod_tree::{
        DEFAULT_FOV_Y_RAD, DEFAULT_SSE_VIEWPORT_HEIGHT_PX, LodContentBounds, LodViewParams,
        TRANSITION_FACE_DIRS, macro_terrain_content_bounds_with_band,
    },
    mesh_cache::{CachedMesh, L0GeometryStamp},
    visual_streamer::{
        VisualStreamer,
        delivery_key::DeliveryKey,
        residency::ChunkGenOrigin,
        scheduling::SchedulingFrustum,
        streamer_pool,
        transition::TransitionAction,
        volume_state::{
            ActiveBox, CAMERA_ROOT_VERT_MARGIN_M, VISUAL_SURFACE_DETAIL_BAND_VOXELS,
            has_dirty_in_l0_neighborhood,
        },
        within_radius,
    },
};

impl VisualStreamer {
    /// 使用默认投影参数（45° FOV / 720p SSE 参考高度）更新关注中心与根网格半径。
    pub fn update_focus(&mut self, world: &VoxelWorld, focus: ChunkCoord, radius: i64) {
        self.update_focus_with_projection(
            world,
            focus,
            radius,
            DEFAULT_FOV_Y_RAD,
            DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        );
    }

    /// 使用显式透视投影参数更新关注中心与根网格半径。
    pub fn update_focus_with_projection(
        &mut self,
        world: &VoxelWorld,
        center: ChunkCoord,
        root_radius: i64,
        fov_y_rad: f32,
        viewport_height_px: f32,
    ) {
        let view = LodViewParams::from_focus(
            center,
            root_radius,
            fov_y_rad,
            viewport_height_px,
            self.config.max_lod,
            self.scheduling.lod_quality(),
        );
        self.reconcile_view(world, view, false);
    }

    /// 使用完整相机视图参数更新自顶向下八叉树 SSE Cut 并调度异步加载与原子替换。
    pub fn update_view(&mut self, world: &VoxelWorld, view: LodViewParams) {
        self.update_view_inner(world, view, true);
    }

    /// 使用完整相机视图参数更新自顶向下八叉树 SSE Cut，延后至同帧紧随其后的 `poll_with_budget` 统一派发一次。
    pub fn update_view_for_poll(&mut self, world: &VoxelWorld, view: LodViewParams) {
        self.update_view_inner(world, view, false);
    }

    /// 返回当前生效的轻量调度视锥（若为 `None` 则退化为纯距离与粗层优先调度）。
    #[must_use]
    pub const fn scheduling_frustum(&self) -> Option<SchedulingFrustum> {
        self.scheduling.frustum()
    }

    /// 同步 GPU Hi-Z 反馈确认持续被遮挡的粗节点集合，供 `LodSplitPolicy::suppress_refine` 抑制无效细分。
    pub(crate) fn set_hiz_suppressed_coarse(
        &mut self,
        suppressed: &std::collections::HashSet<LodCoord>,
    ) {
        self.scheduling.set_hiz_suppressed_coarse(suppressed);
    }

    /// 取出因世界编辑而解除 Hi-Z 抑制的粗节点及祖先列表。
    pub(crate) fn take_hiz_cleared_on_edit(&mut self) -> Vec<LodCoord> {
        self.scheduling.take_hiz_cleared_on_edit()
    }

    /// 查询指定粗节点当前是否处于 Hi-Z 细分抑制集合中。
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_hiz_suppressed(&self, node: LodCoord) -> bool {
        self.scheduling.is_hiz_suppressed(node)
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_lod_split_for_test(&self, node: LodCoord) -> bool {
        self.scheduling.lod_tree().is_split(node)
    }

    /// 轻量更新调度优先级视锥（朝向或位置变化超阈值时置脏调度堆标记，绝不触发 `reconcile_view`）。
    pub fn update_frustum(&mut self, frustum: Option<SchedulingFrustum>) {
        match (self.scheduling.frustum(), frustum) {
            (None, None) => return,
            (Some(prev), Some(next)) => {
                if !prev.exceeds_update_threshold(&next) {
                    if prev.origin_chunk != next.origin_chunk {
                        self.scheduling.set_frustum(Some(next));
                        self.lighting.set_frustum(Some(next));
                    }
                    return;
                }
            }
            (Some(_), None) | (None, Some(_)) => {}
        }
        self.scheduling.set_frustum(frustum);
        self.scheduling.mark_frustum_dirty();
        self.lighting.set_frustum(frustum);
        if !self.delivery.stale_ancestor_counts_is_empty() {
            self.delivery.mark_coarsening_priorities_dirty();
        }
    }

    fn update_view_inner(
        &mut self,
        world: &VoxelWorld,
        mut view: LodViewParams,
        dispatch_async: bool,
    ) {
        let clamped_lod = view.max_lod.min(MAX_LOD_LEVEL);
        let lod_changed = self.config.max_lod != clamped_lod;
        self.config.max_lod = clamped_lod;
        self.scheduling.set_lod_quality(view.quality);
        view.max_lod = clamped_lod;
        self.reconcile_view_inner(world, view, lod_changed, dispatch_async);
    }

    pub(in crate::visual_streamer) fn reconcile_view(
        &mut self,
        world: &VoxelWorld,
        view: LodViewParams,
        force: bool,
    ) {
        self.reconcile_view_inner(world, view, force, true);
    }

    pub(in crate::visual_streamer) fn reconcile_view_inner(
        &mut self,
        world: &VoxelWorld,
        mut view: LodViewParams,
        force: bool,
        dispatch_async: bool,
    ) {
        view.max_lod = view.max_lod.min(MAX_LOD_LEVEL);
        view.root_radius = view.root_radius.max(0);
        let policy_changed = self.scheduling.take_hiz_policy_dirty();
        if !force && !policy_changed && self.scheduling.view() == Some(view) {
            return;
        }

        let prev_view = self.scheduling.view();
        let prev_cam = prev_view.map(|v| v.camera_pos);
        let prev_max_lod = prev_view.map(|v| v.max_lod);
        let prev_focus_chunk = self.scheduling.focus_chunk();
        let prev_active_box = self.scheduling.active_box();
        let focus_chunk = view.focus_chunk();
        let next_active_box = ActiveBox::from_anchor(focus_chunk);
        self.scheduling.set_view(view);
        self.scheduling.set_focus_chunk(focus_chunk);
        self.scheduling.set_active_box(next_active_box);

        let content = if view.max_lod == 0 {
            LodContentBounds::unbounded()
        } else {
            let root_size_m = voxel::CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
            let gen_bounds = macro_terrain_content_bounds_with_band(
                &self.generator,
                VISUAL_SURFACE_DETAIL_BAND_VOXELS,
            );
            let mut active = [None; 3];
            for (axis, slot) in active.iter_mut().enumerate() {
                let Some(gen_interval) = gen_bounds.axis(axis) else {
                    continue;
                };
                if !gen_interval.0.is_finite() || !gen_interval.1.is_finite() {
                    continue;
                }
                let rc = (view.camera_pos[axis] / root_size_m).floor() as i64;
                let view_min_m = rc.saturating_sub(view.root_radius) as f32 * root_size_m;
                let view_max_m =
                    (rc.saturating_add(view.root_radius).saturating_add(1)) as f32 * root_size_m;
                let camera_margin = (axis == 1).then_some((
                    view.camera_pos[1] - CAMERA_ROOT_VERT_MARGIN_M,
                    view.camera_pos[1] + CAMERA_ROOT_VERT_MARGIN_M,
                ));
                let dirty_interval = world.lod_overlay().dirty_axis_bounds_in_range_m(
                    axis,
                    view_min_m,
                    view_max_m,
                    view.max_lod,
                );
                let merged = LodContentBounds::union_intervals_in_window(
                    (view_min_m, view_max_m),
                    [Some(gen_interval), dirty_interval, camera_margin],
                )
                .unwrap_or((0.0, 0.0));
                *slot = Some(merged);
            }
            LodContentBounds::from_axes(active[0], active[1], active[2])
        };

        let diff = self
            .scheduling
            .update_lod_tree(view, content, &self.generator, |node| {
                if node.level == 0 {
                    has_dirty_in_l0_neighborhood(world, node.coord)
                } else {
                    world.lod_overlay().has_dirty_in_node(node)
                }
            });
        let cam_moved = prev_cam != Some(view.camera_pos);
        let cut_changed = !diff.is_empty();
        if !cut_changed
            && !force
            && prev_view.is_some()
            && prev_focus_chunk == focus_chunk
            && !cam_moved
        {
            return;
        }

        let full_reconcile = force || prev_max_lod != Some(view.max_lod);
        let max_lod = self.config.max_lod;
        let keep_radius = view
            .root_radius
            .saturating_add(self.config.unload_hysteresis);
        let mut dropped_chunks = Vec::new();
        let mut clear_refreshes = Vec::new();

        for &lod in &diff.removed {
            let _ = self.delivery.pending_spec_remove(lod);
            self.wake_lod(lod);
            self.delivery
                .wake_action_waiters(TransitionAction::Deliver(lod));
            self.delivery
                .wake_action_waiters(TransitionAction::UpdateSpec(lod));
            if lod.level == 0 {
                let coord = lod.coord;
                self.cancel_l0_mesh(coord);
                self.remove_staged(lod);

                if max_lod == 0
                    && self.config.unload_hysteresis > 0
                    && within_radius(focus_chunk, keep_radius, coord)
                {
                    if self.residency.has_chunk(coord)
                        || self.scheduling.has_in_flight_gen(coord)
                        || self.is_delivered(lod)
                    {
                        self.scheduling.insert_hysteresis(coord);
                    } else if !self.residency.has_supply_ref(coord) {
                        self.scheduling.remove_pending_gen_fast(coord);
                    }
                } else {
                    self.scheduling.remove_hysteresis(coord);
                    let prev_origin = self
                        .residency
                        .chunk_gen_origin(coord)
                        .unwrap_or(ChunkGenOrigin::Authoritative);
                    if let Some(prev) = self.remove_chunk(world, coord) {
                        let is_clean = self.clean_uniform_baseline_chunk(world, coord).is_some();
                        if let Some(drop_me) =
                            self.residency.insert_supply_after_remove_with_origin(
                                world,
                                coord,
                                prev,
                                is_clean,
                                prev_origin,
                            )
                        {
                            dropped_chunks.push(drop_me);
                        }
                    }
                    if !self.residency.has_supply_ref(coord) {
                        self.scheduling.remove_in_flight_gen(coord);
                        self.scheduling.remove_pending_gen_fast(coord);
                    }
                    if self.is_delivered(lod) {
                        self.insert_stale_delivered(lod);
                    }
                }
            } else {
                self.scheduling.remove_in_flight_lod(lod);
                self.delivery.remove_staged(lod);
                if self.scheduling.remove_pending_lod(lod) && !self.delivery.is_delivered(lod) {
                    clear_refreshes.push(lod);
                }
                if self.is_delivered(lod) {
                    self.insert_stale_delivered(lod);
                } else {
                    self.residency.clear_coarse_refresh(lod);
                }
            }
        }

        let expired = self.scheduling.take_expired_hysteresis(|lod_tree, coord| {
            lod_tree.contains_l0(coord)
                || max_lod > 0
                || !within_radius(focus_chunk, keep_radius, coord)
        });
        for coord in expired {
            if self.scheduling.lod_tree().contains_l0(coord) {
                continue;
            }
            let prev_origin = self
                .residency
                .chunk_gen_origin(coord)
                .unwrap_or(ChunkGenOrigin::Authoritative);
            if let Some(prev) = self.remove_chunk(world, coord) {
                let is_clean = self.clean_uniform_baseline_chunk(world, coord).is_some();
                if let Some(drop_me) = self.residency.insert_supply_after_remove_with_origin(
                    world,
                    coord,
                    prev,
                    is_clean,
                    prev_origin,
                ) {
                    dropped_chunks.push(drop_me);
                }
            }
            if !self.residency.has_supply_ref(coord) {
                self.scheduling.remove_in_flight_gen(coord);
                self.scheduling.remove_pending_gen_fast(coord);
            }
            let lod = LodCoord::l0(coord);
            if self.is_delivered(lod) {
                self.insert_stale_delivered(lod);
            }
        }

        if !dropped_chunks.is_empty() {
            streamer_pool().spawn(move || drop(dropped_chunks));
        }

        if full_reconcile {
            if !self.delivery.stale_is_empty() {
                let mut drop_stale = Vec::new();
                let mut cleanup_stale = Vec::new();
                for lod in self.delivery.stale_keys() {
                    if !self.is_delivered(lod) || self.is_desired(lod) {
                        drop_stale.push(lod);
                        continue;
                    }
                    let has_replacement = self.find_desired_ancestor(lod).is_some()
                        || (lod.level > 0 && self.overlaps_desired_space(lod));
                    if !has_replacement {
                        cleanup_stale.push(lod);
                    }
                }
                for lod in drop_stale {
                    self.remove_stale_delivered(lod);
                }
                for lod in cleanup_stale {
                    self.delivery.mark_stale_cleanup_dirty(lod);
                    self.delivery
                        .wake_action_waiters(TransitionAction::Refine(lod));
                }
            }

            let residency = &self.residency;
            self.scheduling
                .retain_pending_gen(focus_chunk, |lod_tree, c| {
                    if residency.has_chunk(c) {
                        return false;
                    }
                    lod_tree.contains_l0(c)
                        || (residency.has_supply_ref(c)
                            && !residency.has_l0_data_excluding_baseline(world, c))
                });

            let mut pending_candidates = Vec::new();
            let delivery = &self.delivery;
            self.scheduling.retain_pending_lod(|lod_tree, lod| {
                if lod_tree.is_desired(lod) {
                    pending_candidates.push(lod);
                    true
                } else {
                    if !delivery.is_delivered(lod) {
                        clear_refreshes.push(lod);
                    }
                    false
                }
            });
            let drop_pending_lods: HashSet<LodCoord> = pending_candidates
                .into_iter()
                .filter(|&lod| {
                    if self.scheduling.has_in_flight_lod(lod) {
                        return true;
                    }
                    let target = self.desired_delivery_key(world, lod);
                    let delivered_ok = self.delivered_key(lod).is_some_and(|k| k.satisfies(target));
                    let staged_ok = self.staged_key(lod).is_some_and(|k| k.satisfies(target));
                    delivered_ok || staged_ok
                })
                .collect();
            if !drop_pending_lods.is_empty() {
                self.scheduling
                    .retain_pending_lod(|_, lod| !drop_pending_lods.contains(&lod));
            }
        } else if cut_changed && !self.delivery.stale_is_empty() {
            let mut checked_ancestors: HashSet<LodCoord> = HashSet::new();
            for &r in &diff.removed {
                let mut cur = r;
                while cur.level < MAX_LOD_LEVEL {
                    cur = cur.parent();
                    if !checked_ancestors.insert(cur) {
                        break;
                    }
                    if self.delivery.is_stale(cur)
                        && !self.overlaps_desired_space(cur)
                        && self.find_desired_ancestor(cur).is_none()
                    {
                        self.delivery.mark_stale_cleanup_dirty(cur);
                        self.delivery
                            .wake_action_waiters(TransitionAction::Refine(cur));
                    }
                }
                if r.level > 0
                    && self.stale_ancestor_count(r) > 0
                    && !self.overlaps_desired_space(r)
                    && self.find_desired_ancestor(r).is_none()
                {
                    self.mark_stale_subtree_without_replacement(r);
                }
            }
        }

        for lod in clear_refreshes {
            self.residency.clear_coarse_refresh(lod);
        }

        for &lod in &diff.added {
            self.remove_stale_delivered(lod);
            self.wake_lod(lod);
            if lod.level == 0 {
                let coord = lod.coord;
                self.scheduling.remove_hysteresis(coord);

                let target = self.desired_delivery_key(world, lod);
                let DeliveryKey::L0Full {
                    input_rev,
                    volume_tag,
                } = target
                else {
                    unreachable!("L0 节点的 DeliveryKey 必为 L0Full");
                };

                if volume_tag.is_unevaluated() {
                    self.cancel_l0_mesh(coord);
                    self.scheduling.remove_in_flight_mesh(coord);
                    let _ = self.remove_chunk(world, coord);
                    self.residency.remove_supply_chunk(coord);
                    self.scheduling.remove_in_flight_gen(coord);
                    self.scheduling.remove_pending_gen_fast(coord);
                    if !self.is_delivered_or_staged_matching(lod, target) {
                        self.stage_node(world, lod, target, None);
                    }
                    continue;
                }

                if self
                    .residency
                    .chunk_gen_origin(coord)
                    .is_some_and(|origin| !origin.matches_desired(Some(volume_tag)))
                {
                    let _ = self.remove_chunk(world, coord);
                    self.scheduling.remove_in_flight_gen(coord);
                    self.scheduling.cache_invalidate(lod);
                }
                if self
                    .scheduling
                    .in_flight_gen_tag(coord)
                    .is_some_and(|tag| tag != volume_tag)
                {
                    self.scheduling.remove_in_flight_gen(coord);
                }
                if !self.residency.has_chunk(coord)
                    && let Some((supply, supply_origin)) =
                        self.residency.take_supply_chunk_with_origin(coord)
                    && supply_origin.matches_desired(Some(volume_tag))
                {
                    self.lighting.enqueue_summary_extract(
                        coord,
                        Arc::clone(&supply),
                        &self.content,
                    );
                    self.insert_chunk_with_origin(coord, supply, supply_origin);
                }

                if !self.residency.has_chunk(coord) {
                    self.enqueue_gen(coord);
                }
                if self.is_delivered_or_staged_matching(lod, target) {
                    continue;
                }
                if let CachedMesh::Hit(mesh) = self
                    .scheduling
                    .cache_get_l0(coord, L0GeometryStamp::new(input_rev, volume_tag))
                {
                    self.cancel_l0_mesh(coord);
                    self.scheduling.remove_in_flight_mesh(coord);
                    self.stage_node(world, lod, target, mesh);
                    continue;
                }
                if self.is_in_flight_key_current(world, lod) {
                    continue;
                }
                self.scheduling.remove_in_flight_mesh(coord);
                let _ = self.schedule_l0_mesh_deferred(world, coord);
            } else {
                if self.stale_ancestor_count(lod) > 0 {
                    self.delivery.mark_coarsening_priorities_dirty();
                }
                if self.is_delivered(lod) {
                    let _ = self.sync_pending_spec_update(lod);
                }
                let target = self.desired_delivery_key(world, lod);
                let DeliveryKey::Coarse { volume_tag, .. } = target else {
                    unreachable!("粗节点 DeliveryKey 必为 Coarse");
                };
                if volume_tag.is_unevaluated() {
                    self.delivery.remove_staged(lod);
                    self.scheduling.remove_in_flight_lod(lod);
                    let _ = self.scheduling.remove_pending_lod(lod);
                    if !self.is_delivered_or_staged_matching(lod, target) {
                        self.stage_node(world, lod, target, None);
                    }
                    continue;
                }
                if !self.is_delivered_key_current(world, lod)
                    && !self.is_staged_key_current(world, lod)
                    && !self.is_in_flight_key_current(world, lod)
                {
                    self.delivery.remove_staged(lod);
                    self.scheduling.remove_in_flight_lod(lod);
                    self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
                } else if self.scheduling.pending_lod_contains(lod) {
                    self.scheduling.remove_pending_lod(lod);
                }
            }
        }

        if cut_changed || force {
            if full_reconcile {
                if !self.delivery.stale_ancestor_counts_is_empty() {
                    self.delivery.mark_coarsening_priorities_dirty();
                }
                let stale_staged: Vec<LodCoord> = self
                    .delivery
                    .staged_keys()
                    .into_iter()
                    .filter(|&lod| {
                        lod.level > 0
                            && self.is_desired(lod)
                            && !self.is_staged_key_current(world, lod)
                    })
                    .collect();
                for lod in stale_staged {
                    self.delivery.remove_staged(lod);
                    let target = self.desired_delivery_key(world, lod);
                    self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
                }

                let stale_in_flight: Vec<LodCoord> = self
                    .scheduling
                    .in_flight_lod_keys()
                    .into_iter()
                    .filter(|&lod| {
                        self.is_desired(lod) && !self.is_in_flight_key_current(world, lod)
                    })
                    .collect();
                for lod in stale_in_flight {
                    self.scheduling.remove_in_flight_lod(lod);
                    let target = self.desired_delivery_key(world, lod);
                    if !self.is_staged_key_current(world, lod) {
                        self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
                    }
                }

                self.rebuild_pending_spec_updates_full();
                let stale_delivered_specs = self.delivery.pending_spec_keys();
                for lod in stale_delivered_specs {
                    if self.is_staged_key_current(world, lod)
                        || self.is_in_flight_key_current(world, lod)
                    {
                        continue;
                    }
                    let target = self.desired_delivery_key(world, lod);
                    self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
                }
                self.mark_all_transitions_dirty();
            } else {
                let mut changed_coarse: HashSet<LodCoord> = HashSet::new();
                for &n in diff.added.iter().chain(diff.removed.iter()) {
                    let mut cur = n;
                    if cur.level > 0 {
                        changed_coarse.insert(cur);
                    }
                    while cur.level < MAX_LOD_LEVEL {
                        cur = cur.parent();
                        if !changed_coarse.insert(cur) {
                            break;
                        }
                    }
                }
                let track_coarsen_dirty = !self.delivery.stale_ancestor_counts_is_empty()
                    && !self.delivery.coarsening_priorities_dirty();
                let mut touches_coarsening = false;
                let mut spec_candidates: HashSet<LodCoord> = HashSet::new();
                for &x in &changed_coarse {
                    if self.delivery.is_stale(x) {
                        if self.is_eligible_refine(x) {
                            self.delivery.mark_action_dirty(TransitionAction::Refine(x));
                        } else {
                            self.delivery.mark_stale_cleanup_dirty(x);
                            self.delivery
                                .wake_action_waiters(TransitionAction::Refine(x));
                        }
                        if track_coarsen_dirty {
                            touches_coarsening = true;
                        }
                    } else if track_coarsen_dirty
                        && ((self.is_desired(x) && self.stale_ancestor_count(x) > 0)
                            || self.delivery.coarsening_priority_in_map(x))
                    {
                        touches_coarsening = true;
                    }
                    if track_coarsen_dirty && !touches_coarsening {
                        for (_, dir) in TRANSITION_FACE_DIRS {
                            if let Some(c) = x.coord.offset(dir[0], dir[1], dir[2]) {
                                let nb = LodCoord::new(x.level, c);
                                if (self.is_desired(nb) && self.stale_ancestor_count(nb) > 0)
                                    || self.delivery.is_stale(nb)
                                    || self.delivery.coarsening_priority_in_map(nb)
                                    || self.delivery.pending_spec_contains(nb)
                                {
                                    touches_coarsening = true;
                                    break;
                                }
                            }
                        }
                    }
                    for [dx, dy, dz] in MANHATTAN_2_OFFSETS {
                        if let Some(c) = x.coord.offset(dx, dy, dz) {
                            let cand = LodCoord::new(x.level, c);
                            if self.delivery.staged_contains(cand)
                                || self.scheduling.has_in_flight_lod(cand)
                                || self.is_delivered(cand)
                                || self.scheduling.pending_lod_contains(cand)
                            {
                                spec_candidates.insert(cand);
                            }
                        }
                    }
                }
                if touches_coarsening {
                    self.delivery.mark_coarsening_priorities_dirty();
                }
                if self.delivery.has_empty_stale_candidates() {
                    self.delivery.mark_empty_retire_dirty();
                }
                for lod in spec_candidates {
                    if !self.is_desired(lod) {
                        let _ = self.sync_pending_spec_update(lod);
                        self.delivery
                            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
                        self.delivery
                            .wake_action_waiters(TransitionAction::Deliver(lod));
                        continue;
                    }
                    let target = self.desired_delivery_key(world, lod);
                    let Some(new_spec) = target.coarse_spec() else {
                        continue;
                    };
                    if self.staged_key(lod).is_some_and(|k| !k.satisfies(target)) {
                        self.delivery.remove_staged(lod);
                        self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
                    }
                    if self
                        .in_flight_key(lod)
                        .is_some_and(|k| !k.satisfies(target))
                    {
                        self.scheduling.remove_in_flight_lod(lod);
                        if !self.staged_key(lod).is_some_and(|k| k.satisfies(target)) {
                            self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
                        }
                    }
                    if self.is_delivered(lod) {
                        let was_pending = self.delivery.pending_spec_contains(lod);
                        let now_pending = self.sync_pending_spec_update_with_spec(lod, new_spec);
                        if now_pending {
                            self.delivery.mark_coarsening_priorities_dirty();
                            if !self.staged_key(lod).is_some_and(|k| k.satisfies(target))
                                && !self.in_flight_key(lod).is_some_and(|k| k.satisfies(target))
                            {
                                self.enqueue_or_stage_cached_lod(world, lod, target, focus_chunk);
                            }
                            self.wake_lod_and_action(lod, TransitionAction::UpdateSpec(lod));
                        } else if was_pending {
                            self.wake_lod_and_action(lod, TransitionAction::UpdateSpec(lod));
                            if self.delivery.staged_contains(lod) {
                                self.delivery.mark_staged_cleanup_dirty(lod);
                            }
                        }
                    }
                    if self.scheduling.pending_lod_contains(lod)
                        && (self.scheduling.has_in_flight_lod(lod)
                            || self.is_delivered_key_current(world, lod)
                            || self.is_staged_key_current(world, lod))
                    {
                        let _ = self.scheduling.remove_pending_lod(lod);
                    }
                }
            }
        }

        if prev_active_box != Some(next_active_box) || force {
            let added_set: HashSet<LodCoord> = diff.added.iter().copied().collect();
            self.reconcile_active_box_transition(
                world,
                prev_active_box,
                next_active_box,
                &added_set,
                focus_chunk,
            );
        }

        if !self.scheduling.pending_gen_is_empty() {
            self.sort_pending_gen();
        }
        if dispatch_async {
            self.dispatch_pending(world);
        }
    }

    fn mark_stale_subtree_without_replacement(&mut self, node: LodCoord) {
        if node.level == 0 {
            return;
        }
        for child in node.children() {
            if self.delivery.is_stale(child)
                && self.find_desired_ancestor(child).is_none()
                && !(child.level > 0 && self.overlaps_desired_space(child))
            {
                self.delivery.mark_stale_cleanup_dirty(child);
                self.delivery
                    .wake_action_waiters(TransitionAction::Refine(child));
            }
            if child.level > 0 && self.stale_ancestor_count(child) > 0 {
                self.mark_stale_subtree_without_replacement(child);
            }
        }
    }
}
