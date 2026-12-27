//! 视图切面协调与增量队列重对账。

use std::{collections::HashSet, sync::Arc};

use voxel::ChunkCoord;

use super::MANHATTAN_2_OFFSETS;
use crate::{
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::{LodContentBounds, LodViewParams, NodeEval, RegionClass, TRANSITION_FACE_DIRS},
    streamer::{
        CAMERA_ROOT_VERT_MARGIN_M, WorldStreamer, same_view_geometry, streamer_pool,
        transition::TransitionAction, within_radius,
    },
};

impl WorldStreamer {
    /// 使用默认投影参数（45° FOV / 720p SSE 参考高度）更新关注中心与根网格半径。
    pub fn update_focus(&mut self, center: ChunkCoord, load_radius: i64) {
        self.update_focus_with_projection(
            center,
            load_radius,
            crate::lod_tree::DEFAULT_FOV_Y_RAD,
            crate::lod_tree::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        );
    }

    /// 使用显式透视投影参数更新关注中心与根网格半径，并委托给 `reconcile_view` 驱动八叉树 Cut。
    pub fn update_focus_with_projection(
        &mut self,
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
        self.reconcile_view(view, false);
    }

    /// 使用完整相机视图参数更新自顶向下八叉树 SSE Cut 并调度异步加载与原子替换。
    pub fn update_view(&mut self, mut view: LodViewParams) {
        let clamped_lod = view.max_lod.min(MAX_LOD_LEVEL);
        let lod_changed = self.config.max_lod != clamped_lod;
        if clamped_lod > self.config.max_lod {
            self.residency.expand_overlay_max_lod(clamped_lod);
        }
        self.config.max_lod = clamped_lod;
        self.scheduling.set_lod_quality(view.quality);
        view.max_lod = clamped_lod;
        self.reconcile_view(view, lod_changed);
    }

    pub(in crate::streamer) fn reconcile_view(&mut self, view: LodViewParams, force: bool) {
        self.reconcile_view_inner(view, force, true);
    }

    pub(in crate::streamer) fn reconcile_view_inner(
        &mut self,
        mut view: LodViewParams,
        force: bool,
        dispatch_async: bool,
    ) {
        view.max_lod = view.max_lod.min(MAX_LOD_LEVEL);
        view.root_radius = view.root_radius.max(0);
        if !force
            && self
                .scheduling
                .view()
                .is_some_and(|prev| same_view_geometry(prev, view))
        {
            self.scheduling.set_view(view);
            return;
        }

        let prev_view = self.scheduling.view();
        let prev_max_lod = prev_view.map(|v| v.max_lod);
        let prev_focus_chunk = self.scheduling.focus_chunk();
        let focus_chunk = view.focus_chunk();
        self.scheduling.set_view(view);
        self.scheduling.set_focus_chunk(focus_chunk);

        let content = if view.max_lod == 0 {
            LodContentBounds::unbounded()
        } else {
            let root_size_m = crate::collision::CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
            let gen_bounds = self.generator.content_bounds();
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
                let dirty_interval = self.residency.lod_overlay().dirty_axis_bounds_in_range_m(
                    axis,
                    view_min_m,
                    view_max_m,
                    view.max_lod,
                );
                // 有限轴在当前视窗内无内容时保留空有限区间 `(0.0, 0.0)`，避免退化为 `None`（无界）。
                let merged = LodContentBounds::union_intervals_in_window(
                    (view_min_m, view_max_m),
                    [Some(gen_interval), dirty_interval, camera_margin],
                )
                .unwrap_or((0.0, 0.0));
                *slot = Some(merged);
            }
            LodContentBounds::from_axes(active[0], active[1], active[2])
        };
        let overlay = self.residency.lod_overlay();
        let generator = &self.generator;
        let diff = self
            .scheduling
            .update_lod_tree(view, content, generator, |node, _, _| {
                overlay
                    .has_dirty_in_node(node)
                    .then_some(NodeEval::from_class(RegionClass::MaybeSurface))
            });
        let cut_changed = !diff.is_empty();
        if !cut_changed && !force && prev_view.is_some() && prev_focus_chunk == focus_chunk {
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
                let phys_held = self.physics.has_demand(coord);
                if !phys_held {
                    self.cancel_l0_mesh(coord);
                }
                self.remove_staged_and_release_l0(lod);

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
                    if let Some(prev) = self.remove_chunk(coord) {
                        let is_clean = self.clean_uniform_baseline_chunk(coord).is_some();
                        if let Some(drop_me) = self
                            .residency
                            .insert_supply_after_remove(coord, prev, is_clean)
                        {
                            dropped_chunks.push(drop_me);
                        }
                    }
                    if !self.residency.has_supply_ref(coord) {
                        self.scheduling.remove_in_flight_gen(coord);
                        self.scheduling.clear_priority_gen(coord);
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
                    // 留在屏上等待 poll() 卸载或原子换挡退场的旧粗节点严禁提前清空刷新义务：
                    // 若在 poll() 前相机折返使其重回 desired，仍须继续完成最新内容刷新。
                    self.insert_stale_delivered(lod);
                } else {
                    self.residency.clear_lod_refresh(lod);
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
            if let Some(prev) = self.remove_chunk(coord) {
                let is_clean = self.clean_uniform_baseline_chunk(coord).is_some();
                if let Some(drop_me) = self
                    .residency
                    .insert_supply_after_remove(coord, prev, is_clean)
                {
                    dropped_chunks.push(drop_me);
                }
            }
            if !self.residency.has_supply_ref(coord) {
                self.scheduling.remove_in_flight_gen(coord);
                self.scheduling.clear_priority_gen(coord);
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
                #[cfg(test)]
                self.delivery.note_stale_full_scan();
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
                            && !residency.has_l0_data_excluding_baseline(c))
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
                    let target = self.desired_delivery_key(lod);
                    let delivered_ok = self
                        .delivered_key(lod)
                        .is_some_and(|k| k.satisfies(target) && self.is_key_backed(lod, k));
                    let staged_ok = self
                        .staged_key(lod)
                        .is_some_and(|k| k.satisfies(target) && self.is_key_backed(lod, k));
                    delivered_ok || staged_ok
                })
                .collect();
            if !drop_pending_lods.is_empty() {
                self.scheduling
                    .retain_pending_lod(|_, lod| !drop_pending_lods.contains(&lod));
            }
        } else if cut_changed && !self.delivery.stale_is_empty() {
            // 常规增量移动沿 `diff.removed` 向上回溯至 MAX_LOD_LEVEL（覆盖降档后残留的高层旧祖先）
            // 并剪枝向下遍历失去替代者的滞留子节点，绝不每步全表扫描 `stale_delivered`。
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
            self.residency.clear_lod_refresh(lod);
        }

        for &lod in &diff.added {
            self.remove_stale_delivered(lod);
            self.wake_lod(lod);
            if lod.level == 0 {
                let coord = lod.coord;
                self.scheduling.remove_hysteresis(coord);

                if !self.residency.has_chunk(coord)
                    && let Some(supply) = self.residency.take_supply_chunk(coord)
                {
                    self.maybe_fold_loaded_uniform_dirty(coord, &supply);
                    self.lighting.enqueue_summary_extract(
                        coord,
                        Arc::clone(&supply),
                        &self.content,
                    );
                    self.insert_chunk(coord, supply);
                }

                let target = self.desired_delivery_key(lod);
                if !self.residency.has_chunk(coord) {
                    self.enqueue_gen(coord, false);
                }
                if self.is_delivered_or_staged_matching(lod, target) {
                    continue;
                }
                if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                    self.cancel_l0_mesh(coord);
                    self.scheduling.remove_in_flight_mesh(coord);
                    let phys_held = self.physics.has_demand(coord);
                    self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                    self.stage_node(lod, target, geom);
                    continue;
                }
                if self.is_in_flight_key_current(lod) {
                    continue;
                }
                self.scheduling.remove_in_flight_mesh(coord);
                let _ = self.schedule_l0_mesh_deferred(coord, self.physics.has_demand(coord));
            } else {
                if self.stale_ancestor_count(lod) > 0 {
                    self.delivery.mark_coarsening_priorities_dirty();
                }
                if self.is_delivered(lod) {
                    let _ = self.sync_pending_spec_update(lod);
                }
                let target = self.desired_delivery_key(lod);
                if !self.is_delivered_key_current(lod)
                    && !self.is_staged_key_current(lod)
                    && !self.is_in_flight_key_current(lod)
                {
                    self.delivery.remove_staged(lod);
                    self.scheduling.remove_in_flight_lod(lod);
                    self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                } else if self.scheduling.pending_lod_contains(lod) {
                    self.scheduling.remove_pending_lod(lod);
                }
            }
        }

        // 当邻近细化/粗化改变了留在 Cut 中粗块的 TransitionSpec 时，失效在途/暂存旧版并触发重构或缓存热替换。
        // 常规相机移动（max_lod 未变且 !force）仅增量检查切面变化集合 2 跳曼哈顿邻域内的粗节点，避免每步全表扫描已交付表。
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
                        lod.level > 0 && self.is_desired(lod) && !self.is_staged_key_current(lod)
                    })
                    .collect();
                for lod in stale_staged {
                    self.delivery.remove_staged(lod);
                    let target = self.desired_delivery_key(lod);
                    self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                }

                let stale_in_flight: Vec<LodCoord> = self
                    .scheduling
                    .in_flight_lod_keys()
                    .into_iter()
                    .filter(|&lod| self.is_desired(lod) && !self.is_in_flight_key_current(lod))
                    .collect();
                for lod in stale_in_flight {
                    self.scheduling.remove_in_flight_lod(lod);
                    let target = self.desired_delivery_key(lod);
                    if !self.is_staged_key_current(lod) {
                        self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                    }
                }

                self.rebuild_pending_spec_updates_full();
                let stale_delivered_specs = self.delivery.pending_spec_keys();
                for lod in stale_delivered_specs {
                    if self.is_staged_key_current(lod) || self.is_in_flight_key_current(lod) {
                        continue;
                    }
                    let target = self.desired_delivery_key(lod);
                    self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                }
                self.mark_all_transitions_dirty();
            } else {
                let mut changed_coarse: HashSet<LodCoord> = HashSet::new();
                for &n in diff.added.iter().chain(diff.removed.iter()) {
                    let mut cur = n;
                    if cur.level > 0 {
                        changed_coarse.insert(cur);
                    }
                    while cur.level < view.max_lod {
                        cur = cur.parent();
                        if !changed_coarse.insert(cur) {
                            break;
                        }
                    }
                }
                let track_coarsen_dirty = !self.delivery.stale_ancestor_counts_is_empty()
                    && !self.delivery.coarsening_priorities_dirty();
                let mut touches_coarsening = false;
                if track_coarsen_dirty {
                    for &n in diff.added.iter().chain(diff.removed.iter()) {
                        if n.level == 0 {
                            continue;
                        }
                        if self.delivery.is_stale(n)
                            || (self.is_desired(n) && self.stale_ancestor_count(n) > 0)
                            || self.delivery.coarsening_priority_in_map(n)
                        {
                            touches_coarsening = true;
                            break;
                        }
                        for (_, dir) in TRANSITION_FACE_DIRS {
                            if let Some(c) = n.coord.offset(dir[0], dir[1], dir[2]) {
                                let nb = LodCoord::new(n.level, c);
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
                        if touches_coarsening {
                            break;
                        }
                    }
                }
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
                    let target = self.desired_delivery_key(lod);
                    let Some(new_spec) = target.coarse_spec() else {
                        continue;
                    };
                    if self.staged_key(lod).is_some_and(|k| !k.satisfies(target)) {
                        self.delivery.remove_staged(lod);
                        self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                    }
                    if self
                        .in_flight_key(lod)
                        .is_some_and(|k| !k.satisfies(target))
                    {
                        self.scheduling.remove_in_flight_lod(lod);
                        if !self.staged_key(lod).is_some_and(|k| k.satisfies(target)) {
                            self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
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
                                self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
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
                            || self.is_delivered_key_current(lod)
                            || self.is_staged_key_current(lod))
                    {
                        let _ = self.scheduling.remove_pending_lod(lod);
                    }
                }
            }
        }

        if !self.scheduling.pending_gen_is_empty() {
            self.sort_pending_gen();
        }
        if !dispatch_async
            && !self.scheduling.pending_lod_is_empty()
            && (self.delivery.coarsening_priorities_dirty()
                || self.scheduling.pending_lod_needs_reclassify(focus_chunk))
        {
            self.reclassify_and_sort_pending_lod(focus_chunk);
        }

        // 非 poll() 入口仅启动后台任务与写入 staged_meshes，绝不提前结算换挡或发射视觉事件。
        if dispatch_async {
            self.dispatch_pending();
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
