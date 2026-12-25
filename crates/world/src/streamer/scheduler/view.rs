//! 视图切面协调与近场深洞/宏壳模式切换。

use std::{collections::HashSet, sync::Arc};

use voxel::ChunkCoord;

use super::MANHATTAN_2_OFFSETS;
use crate::{
    lighting::ChunkLightSummary,
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::{LodContentBounds, LodViewParams, RegionClass},
    streamer::{
        CAMERA_ROOT_VERT_MARGIN_M, WorldStreamer, delivery_key::DeliveryKey, distance_sq,
        same_view_geometry, streamer_pool, transition::TransitionAction, within_radius,
    },
    worldgen::TerrainFieldMode,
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
            self.lod_quality,
        );
        self.reconcile_view(view, false);
    }

    /// 使用完整相机视图参数更新自顶向下八叉树 SSE Cut 并调度异步加载与原子替换。
    pub fn update_view(&mut self, mut view: LodViewParams) {
        let clamped_lod = view.max_lod.min(MAX_LOD_LEVEL);
        let lod_changed = self.config.max_lod != clamped_lod;
        if clamped_lod > self.config.max_lod {
            self.lod_overlay.expand_max_lod(clamped_lod);
        }
        self.config.max_lod = clamped_lod;
        self.lod_quality = view.quality;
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
        let synced_faults = self.sync_storage_faults();
        view.max_lod = view.max_lod.min(MAX_LOD_LEVEL);
        view.root_radius = view.root_radius.max(0);
        if !force && !synced_faults && self.view.is_some_and(|prev| same_view_geometry(prev, view))
        {
            self.view = Some(view);
            return;
        }

        let prev_view = self.view;
        let prev_max_lod = prev_view.map(|v| v.max_lod);
        let prev_focus_chunk = self.focus_chunk;
        let focus_chunk = view.focus_chunk();
        let prev_near_anchor = self.near_field_anchor;
        let near_field_moved = self.update_near_field_anchor(view.camera_pos);
        self.view = Some(view);
        self.focus_chunk = focus_chunk;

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
                let dirty_interval = self.lod_overlay.dirty_axis_bounds_in_range_m(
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
        let overlay = &self.lod_overlay;
        let generator = &self.generator;
        let near_anchor = self.near_field_anchor;
        let use_macro_shell = view.max_lod > 0 && generator.config().caves;
        let shell_mode = TerrainFieldMode::default_macro_shell();
        let diff = {
            let mut shell_cache = self.node_shell_cache.borrow_mut();
            let diff = self.lod_tree.update(view, content, |node, min_m, max_m| {
                if overlay.has_dirty_in_node(node) {
                    RegionClass::MaybeSurface
                } else if !use_macro_shell
                    || near_anchor.is_none_or(|a| Self::is_box_in_near_field(a, min_m, max_m))
                {
                    shell_cache.classify_lod_node(generator, node, TerrainFieldMode::Full)
                } else {
                    shell_cache.classify_lod_node(generator, node, shell_mode)
                }
            });
            shell_cache.sync_roots(self.lod_tree.root_bounds());
            diff
        };
        #[cfg(test)]
        {
            self.last_cut_diff = diff.clone();
        }
        let cut_changed = !diff.is_empty();
        if !cut_changed
            && !force
            && !near_field_moved
            && prev_view.is_some()
            && prev_focus_chunk == focus_chunk
        {
            return;
        }

        let max_lod = self.config.max_lod;
        let keep_radius = view
            .root_radius
            .saturating_add(self.config.unload_hysteresis);
        let mut dropped_chunks = Vec::new();

        for &lod in &diff.removed {
            if self.pending_spec_updates.remove(&lod) {
                self.coarsening_priorities_dirty = true;
            }
            self.wake_lod(lod);
            self.transitions
                .wake_action_waiters(TransitionAction::Deliver(lod));
            self.transitions
                .wake_action_waiters(TransitionAction::UpdateSpec(lod));
            if lod.level == 0 {
                let coord = lod.coord;
                let phys_held = self.physics_l0_demand.contains_key(&coord);
                if !phys_held {
                    self.cancel_l0_mesh(coord);
                }
                if self
                    .in_flight_mesh
                    .get(&coord)
                    .is_some_and(|m| m.key.is_l0_fault_degraded() || m.key.is_l0_macro_shell())
                {
                    self.in_flight_mesh.remove(&coord);
                }
                self.remove_staged_and_release_l0(lod);

                if max_lod == 0
                    && self.config.unload_hysteresis > 0
                    && within_radius(focus_chunk, keep_radius, coord)
                {
                    if self.chunks.contains_key(&coord)
                        || self.in_flight_gen.contains_key(&coord)
                        || self.is_delivered(lod)
                    {
                        self.hysteresis_l0.insert(coord);
                    }
                } else {
                    self.hysteresis_l0.remove(&coord);
                    if let Some(prev) = self.remove_chunk(coord) {
                        if self.supply_refcounts.contains_key(&coord)
                            && !self.vdb_present.contains(&coord)
                            && !self.is_chunk_faulted(coord)
                            && self.clean_uniform_baseline_chunk(coord).is_none()
                        {
                            self.l0_supply_chunks.insert(coord, prev);
                        } else {
                            dropped_chunks.push(prev);
                        }
                    }
                    if !self.supply_refcounts.contains_key(&coord) {
                        self.in_flight_gen.remove(&coord);
                        self.priority_gen.remove(&coord);
                    }
                    if self.is_delivered(lod) {
                        self.insert_stale_delivered(lod);
                    }
                }
            } else {
                self.in_flight_lod.remove(&lod);
                self.staged_meshes.remove(&lod);
                if self.is_delivered(lod) {
                    // 留在屏上等待 poll() 卸载或原子换挡退场的旧粗节点严禁提前清空刷新义务：
                    // 若在 poll() 前相机折返使其重回 desired，仍须继续完成最新内容刷新。
                    self.insert_stale_delivered(lod);
                } else {
                    self.lod_overlay.clear_refresh(lod);
                }
            }
        }

        if !self.hysteresis_l0.is_empty() {
            let expired: Vec<ChunkCoord> = self
                .hysteresis_l0
                .iter()
                .copied()
                .filter(|&coord| {
                    self.lod_tree.contains_l0(coord)
                        || max_lod > 0
                        || !within_radius(focus_chunk, keep_radius, coord)
                })
                .collect();
            for coord in expired {
                self.hysteresis_l0.remove(&coord);
                if self.lod_tree.contains_l0(coord) {
                    continue;
                }
                if let Some(prev) = self.remove_chunk(coord) {
                    if self.supply_refcounts.contains_key(&coord)
                        && !self.vdb_present.contains(&coord)
                        && !self.is_chunk_faulted(coord)
                        && self.clean_uniform_baseline_chunk(coord).is_none()
                    {
                        self.l0_supply_chunks.insert(coord, prev);
                    } else {
                        dropped_chunks.push(prev);
                    }
                }
                if !self.supply_refcounts.contains_key(&coord) {
                    self.in_flight_gen.remove(&coord);
                    self.priority_gen.remove(&coord);
                }
                let lod = LodCoord::l0(coord);
                if self.is_delivered(lod) {
                    self.insert_stale_delivered(lod);
                }
            }
        }

        if !dropped_chunks.is_empty() {
            streamer_pool().spawn(move || drop(dropped_chunks));
        }
        if let Some(storage) = self.storage.as_deref() {
            self.last_evict_flushed_seq = storage.flushed_seq();
            self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
        }
        self.evict_persisted_cold_vdb();

        if (cut_changed || force) && !self.stale_delivered.is_empty() {
            let mut drop_stale = Vec::new();
            let mut cleanup_stale = Vec::new();
            for &lod in &self.stale_delivered {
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
                self.transitions.mark_stale_cleanup_dirty(lod);
                self.transitions
                    .wake_action_waiters(TransitionAction::Refine(lod));
            }
        }

        let mut pending_gen = std::mem::take(&mut self.pending_gen);
        pending_gen.retain_mut(|(prio, dist2, coord)| {
            let c = *coord;
            let keep = if self.chunks.contains_key(&c)
                || self.in_flight_gen.contains_key(&c)
                || self.faulted_chunks.contains_key(&c)
                || self
                    .storage
                    .as_deref()
                    .is_some_and(|s| s.is_chunk_faulted(c))
            {
                false
            } else {
                let need_visual =
                    self.lod_tree.contains_l0(c) && !self.is_l0_deep_interior_pruned(c);
                let need_supply = self.supply_refcounts.contains_key(&c);
                need_visual
                    || (need_supply
                        && !self.vdb_present.contains(&c)
                        && !self.l0_supply_chunks.contains_key(&c))
            };
            if keep {
                *prio = self.priority_gen.contains(&c);
                *dist2 = distance_sq(focus_chunk, c);
                true
            } else {
                self.pending_gen_set.remove(&c);
                self.priority_gen.remove(&c);
                false
            }
        });
        self.pending_gen = pending_gen;

        let mut pending_lod = std::mem::take(&mut self.pending_lod);
        let mut clear_refreshes = Vec::new();
        pending_lod.retain(|lod| {
            if self.is_desired(lod) && !self.in_flight_lod.contains_key(&lod) {
                let target = self.desired_delivery_key(lod);
                let delivered_ok = self
                    .delivered_key(lod)
                    .is_some_and(|k| k.satisfies(target) && self.is_key_backed(lod, k));
                let staged_ok = self
                    .staged_key(lod)
                    .is_some_and(|k| k.satisfies(target) && self.is_key_backed(lod, k));
                !delivered_ok && !staged_ok
            } else {
                if !self.is_desired(lod) && !self.is_delivered(lod) {
                    clear_refreshes.push(lod);
                }
                false
            }
        });
        self.pending_lod = pending_lod;
        for lod in clear_refreshes {
            self.lod_overlay.clear_refresh(lod);
        }

        for &lod in &diff.added {
            self.remove_stale_delivered(lod);
            self.wake_lod(lod);
            if lod.level == 0 {
                let coord = lod.coord;
                self.hysteresis_l0.remove(&coord);

                if self.is_chunk_faulted(coord) {
                    self.record_faulted_from_storage(coord);
                }
                let mut target = self.desired_delivery_key(lod);
                if matches!(target, DeliveryKey::L0Pruned { .. }) {
                    self.cancel_l0_mesh(coord);
                    self.in_flight_mesh.remove(&coord);
                    self.release_visual_full_l0_slot(coord);
                    if !self.is_delivered_or_staged_matching(lod, target) {
                        self.stage_node(lod, target, Arc::clone(&self.empty_geometry));
                    }
                    continue;
                }

                if !self.chunks.contains_key(&coord)
                    && let Some(supply) = self.l0_supply_chunks.remove(&coord)
                {
                    if self.maybe_fold_loaded_uniform_dirty(coord, &supply) {
                        target = self.desired_delivery_key(lod);
                        if matches!(target, DeliveryKey::L0Pruned { .. }) {
                            if self.supply_refcounts.contains_key(&coord)
                                && !self.vdb_present.contains(&coord)
                                && !self.is_chunk_faulted(coord)
                                && self.clean_uniform_baseline_chunk(coord).is_none()
                            {
                                self.l0_supply_chunks.insert(coord, supply);
                            }
                            self.wake_waiting_l0_meshes_for_data(coord);
                            continue;
                        }
                    }
                    let summary = ChunkLightSummary::extract(&supply, &self.content);
                    self.insert_chunk(coord, supply);
                    if self.light.upsert_summary(coord, summary) {
                        self.pending_light_dirty.push(coord);
                    }
                }

                match target {
                    DeliveryKey::L0FaultDegraded { .. } if self.is_chunk_faulted(coord) => {
                        if !self.is_delivered_or_staged_matching(lod, target) {
                            self.stage_l0_visual_degraded(coord, Arc::clone(&self.empty_geometry));
                        }
                        if let Some(anc) = self.find_delivered_ancestor(lod) {
                            self.transitions
                                .mark_action_dirty(TransitionAction::Refine(anc));
                        }
                    }
                    DeliveryKey::L0MacroShell { field_mode } => {
                        if !self.chunks.contains_key(&coord) {
                            self.enqueue_gen(coord, false);
                        }
                        if self.is_delivered_or_staged_matching(lod, target) {
                            continue;
                        }
                        if let Some(geom) = self.mesh_cache.get_l0_shell(coord, field_mode) {
                            self.cancel_l0_mesh(coord);
                            self.in_flight_mesh.remove(&coord);
                            self.release_visual_full_l0_slot(coord);
                            self.stage_node(lod, target, geom);
                            continue;
                        }
                        if self.is_in_flight_key_current(lod) {
                            continue;
                        }
                        self.in_flight_mesh.remove(&coord);
                        self.needs_mesh.remove(&coord);
                        self.ready_mesh.insert(coord);
                    }
                    DeliveryKey::L0Full { .. } => {
                        if !self.chunks.contains_key(&coord) {
                            self.enqueue_gen(coord, false);
                        }
                        if self.is_delivered_or_staged_matching(lod, target) {
                            continue;
                        }
                        if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                            self.cancel_l0_mesh(coord);
                            self.in_flight_mesh.remove(&coord);
                            let phys_held = self.physics_l0_demand.contains_key(&coord);
                            self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                            self.stage_node(lod, target, geom);
                            continue;
                        }
                        if self.is_in_flight_key_current(lod) {
                            continue;
                        }
                        self.in_flight_mesh.remove(&coord);
                        let _ = self.schedule_l0_mesh_deferred(
                            coord,
                            self.physics_l0_demand.contains_key(&coord),
                        );
                    }
                    DeliveryKey::L0FaultDegraded { .. } => {
                        if !self.chunks.contains_key(&coord) {
                            self.enqueue_gen(coord, false);
                        }
                        if self.is_delivered_or_staged_matching(lod, target)
                            || self.is_in_flight_key_current(lod)
                        {
                            continue;
                        }
                        self.in_flight_mesh.remove(&coord);
                        let _ = self.schedule_l0_mesh_deferred(coord, false);
                    }
                    DeliveryKey::L0Pruned { .. } | DeliveryKey::Coarse { .. } => {
                        unreachable!("已前置处理 L0Pruned，L0 节点必为 L0 变体");
                    }
                }
            } else {
                if self.stale_ancestor_count(lod) > 0 {
                    self.coarsening_priorities_dirty = true;
                }
                if self.is_delivered(lod) {
                    let _ = self.sync_pending_spec_update(lod);
                }
                let target = self.desired_delivery_key(lod);
                if !self.is_delivered_key_current(lod)
                    && !self.is_staged_key_current(lod)
                    && !self.is_in_flight_key_current(lod)
                {
                    self.staged_meshes.remove(&lod);
                    self.in_flight_lod.remove(&lod);
                    self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                }
            }
        }

        // 当邻近细化/粗化改变了留在 Cut 中粗块的 TransitionSpec 时，失效在途/暂存旧版并触发重构或缓存热替换。
        // 常规相机移动（max_lod 未变且 !force）仅增量检查切面变化集合 2 跳曼哈顿邻域内的粗节点，避免每步全表扫描已交付表。
        if cut_changed || force {
            if !self.stale_ancestor_counts.is_empty() {
                // 切面变化可能改变粗化根的边界依赖或仍 eligible 的 Refine 子树目标叶；
                // 此处仅置脏，统一由批末 `reclassify_and_sort_pending_lod` 单次传播刷新。
                self.coarsening_priorities_dirty = true;
            }
            if force || prev_max_lod != Some(view.max_lod) {
                let stale_staged: Vec<LodCoord> = self
                    .staged_meshes
                    .keys()
                    .copied()
                    .filter(|&lod| {
                        lod.level > 0 && self.is_desired(lod) && !self.is_staged_key_current(lod)
                    })
                    .collect();
                for lod in stale_staged {
                    self.staged_meshes.remove(&lod);
                    let target = self.desired_delivery_key(lod);
                    self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                }

                let stale_in_flight: Vec<LodCoord> = self
                    .in_flight_lod
                    .keys()
                    .copied()
                    .filter(|&lod| self.is_desired(lod) && !self.is_in_flight_key_current(lod))
                    .collect();
                for lod in stale_in_flight {
                    self.in_flight_lod.remove(&lod);
                    let target = self.desired_delivery_key(lod);
                    if !self.is_staged_key_current(lod) {
                        self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                    }
                }

                self.rebuild_pending_spec_updates_full();
                let stale_delivered_specs: Vec<LodCoord> =
                    self.pending_spec_updates.iter().copied().collect();
                for lod in stale_delivered_specs {
                    let spec = self.lod_tree.transition_spec(lod);
                    if self.try_promote_surface_free_delivered_spec(lod, spec) {
                        continue;
                    }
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
                let mut spec_candidates: HashSet<LodCoord> = HashSet::new();
                for &x in &changed_coarse {
                    if self.stale_delivered.contains(&x) {
                        if self.is_eligible_refine(x) {
                            self.transitions
                                .mark_action_dirty(TransitionAction::Refine(x));
                        } else {
                            self.transitions.mark_stale_cleanup_dirty(x);
                            self.transitions
                                .wake_action_waiters(TransitionAction::Refine(x));
                        }
                    }
                    for [dx, dy, dz] in MANHATTAN_2_OFFSETS {
                        if let Some(c) = x.coord.offset(dx, dy, dz) {
                            let cand = LodCoord::new(x.level, c);
                            if self.staged_meshes.contains_key(&cand)
                                || self.in_flight_lod.contains_key(&cand)
                                || self.is_delivered(cand)
                            {
                                spec_candidates.insert(cand);
                            }
                        }
                    }
                }
                if !self.empty_stale_refine_candidates.is_empty() {
                    self.transitions.empty_retire_dirty = true;
                }
                for lod in spec_candidates {
                    if !self.is_desired(lod) {
                        let _ = self.sync_pending_spec_update(lod);
                        self.transitions
                            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
                        self.transitions
                            .wake_action_waiters(TransitionAction::Deliver(lod));
                        continue;
                    }
                    let target = self.desired_delivery_key(lod);
                    let Some(new_spec) = target.coarse_spec() else {
                        continue;
                    };
                    if self.staged_key(lod).is_some_and(|k| !k.satisfies(target)) {
                        self.staged_meshes.remove(&lod);
                        self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                    }
                    if self
                        .in_flight_key(lod)
                        .is_some_and(|k| !k.satisfies(target))
                    {
                        self.in_flight_lod.remove(&lod);
                        if !self.staged_key(lod).is_some_and(|k| k.satisfies(target)) {
                            self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                        }
                    }
                    if self.is_delivered(lod) {
                        let was_pending = self.pending_spec_updates.contains(&lod);
                        let now_pending = self.sync_pending_spec_update_with_spec(lod, new_spec);
                        if now_pending {
                            self.coarsening_priorities_dirty = true;
                            if !self.try_promote_surface_free_delivered_spec(lod, new_spec)
                                && !self.staged_key(lod).is_some_and(|k| k.satisfies(target))
                                && !self.in_flight_key(lod).is_some_and(|k| k.satisfies(target))
                            {
                                self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
                            }
                            self.wake_lod_and_action(lod, TransitionAction::UpdateSpec(lod));
                        } else if was_pending {
                            self.wake_lod_and_action(lod, TransitionAction::UpdateSpec(lod));
                            if self.staged_meshes.contains_key(&lod) {
                                self.transitions.mark_staged_cleanup_dirty(lod);
                            }
                        }
                    }
                }
            }
        }

        // 当玩家近身完整域锚点移动、强制刷新或 max_lod 切换（含切回 max_lod==0 纯 L0）时，
        // 协调已驻留在 desired 中但求值域发生变化的叶节点，确保无遗留旧 Shell/剪枝。
        if near_field_moved || force || prev_max_lod != Some(view.max_lod) {
            let full_scan = force
                || synced_faults
                || prev_max_lod != Some(view.max_lod)
                || prev_near_anchor.is_none();
            self.reconcile_near_field_mode_flips(
                focus_chunk,
                if full_scan { None } else { prev_near_anchor },
            );
        }

        // 升序排列 (priority, Reverse(dist2))，使 pop() 优先弹出高优先级且距焦点最近的区块。
        if !self.pending_gen.is_empty() {
            self.sort_pending_gen();
        }
        if !self.pending_lod.is_empty() {
            self.reclassify_and_sort_pending_lod(focus_chunk);
        }

        // 非 poll() 入口仅启动后台任务与写入 staged_meshes，绝不提前结算换挡或发射视觉事件。
        if dispatch_async {
            self.dispatch_pending();
        }
    }

    pub(in crate::streamer) fn reconcile_single_l0_field_mode(&mut self, coord: ChunkCoord) {
        let lod = LodCoord::l0(coord);
        let was_pruned = self.is_l0_pruned_visual(coord);
        let target = self.desired_delivery_key(lod);

        if matches!(target, DeliveryKey::L0Pruned { .. }) {
            let need_stage =
                !self.is_delivered_key_current(lod) || self.staged_meshes.contains_key(&lod);
            if !self.physics_l0_demand.contains_key(&coord) {
                self.cancel_l0_mesh(coord);
                self.in_flight_mesh.remove(&coord);
                self.release_visual_full_l0_slot(coord);
                if let Some(prev) = self.remove_chunk(coord)
                    && self.supply_refcounts.contains_key(&coord)
                    && !self.vdb_present.contains(&coord)
                    && !self.is_chunk_faulted(coord)
                    && self.clean_uniform_baseline_chunk(coord).is_none()
                {
                    self.l0_supply_chunks.insert(coord, prev);
                }
            }
            if need_stage {
                self.staged_meshes.remove(&lod);
                self.stage_node(lod, target, Arc::clone(&self.empty_geometry));
            }
            return;
        }

        if was_pruned {
            self.staged_meshes.remove(&lod);
            if !self.chunks.contains_key(&coord) {
                self.enqueue_gen(coord, false);
            }
        }

        if self.is_delivered_or_staged_matching(lod, target) {
            // 即便在屏/暂存键已与目标一致，仍须作废折返残留的异键在途/排队构网任务，
            // 并确保 Shell 路径下不残留旧 Full 碰撞槽。
            if target.is_l0_macro_shell() {
                self.release_visual_full_l0_slot(coord);
                if !self.physics_l0_demand.contains_key(&coord) {
                    if !self.is_in_flight_key_current(lod) {
                        self.in_flight_mesh.remove(&coord);
                    }
                    self.cancel_l0_mesh(coord);
                }
            } else if !self.is_in_flight_key_current(lod) {
                self.in_flight_mesh.remove(&coord);
            }
            return;
        }

        match target {
            DeliveryKey::L0MacroShell { field_mode } => {
                if !self.chunks.contains_key(&coord) {
                    self.enqueue_gen(coord, false);
                }
                if let Some(geom) = self.mesh_cache.get_l0_shell(coord, field_mode) {
                    self.cancel_l0_mesh(coord);
                    self.in_flight_mesh.remove(&coord);
                    self.staged_meshes.remove(&lod);
                    self.release_visual_full_l0_slot(coord);
                    self.stage_node(lod, target, geom);
                } else if !self.is_in_flight_key_current(lod) {
                    self.cancel_l0_mesh(coord);
                    self.in_flight_mesh.remove(&coord);
                    self.staged_meshes.remove(&lod);
                    self.ready_mesh.insert(coord);
                }
            }
            DeliveryKey::L0Full { .. } => {
                if !self.chunks.contains_key(&coord) {
                    self.enqueue_gen(coord, false);
                }
                if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                    self.cancel_l0_mesh(coord);
                    self.in_flight_mesh.remove(&coord);
                    self.staged_meshes.remove(&lod);
                    let phys_held = self.physics_l0_demand.contains_key(&coord);
                    self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                    self.stage_node(lod, target, geom);
                } else if !self.is_in_flight_key_current(lod) {
                    self.in_flight_mesh.remove(&coord);
                    self.staged_meshes.remove(&lod);
                    let _ = self.schedule_l0_mesh_deferred(
                        coord,
                        self.physics_l0_demand.contains_key(&coord),
                    );
                }
            }
            DeliveryKey::L0FaultDegraded { .. } => {
                if !self.chunks.contains_key(&coord) && !self.is_chunk_faulted(coord) {
                    self.enqueue_gen(coord, false);
                }
            }
            DeliveryKey::L0Pruned { .. } | DeliveryKey::Coarse { .. } => {
                unreachable!("已前置处理 L0Pruned，L0 节点必为 L0 变体");
            }
        }
    }

    fn reconcile_near_field_mode_flips(
        &mut self,
        focus_chunk: ChunkCoord,
        prev_near_anchor: Option<[f32; 3]>,
    ) {
        let new_anchor = self.near_field_anchor;
        let mut flipped_l0 = Vec::new();
        let mut flipped_coarse = Vec::new();
        for &lod in self.lod_tree.desired() {
            if let (Some(old_a), Some(new_a)) = (prev_near_anchor, new_anchor) {
                let (min_m, max_m) = Self::lod_bounds_m(lod);
                if Self::is_box_in_near_field(old_a, min_m, max_m)
                    == Self::is_box_in_near_field(new_a, min_m, max_m)
                {
                    continue;
                }
            }
            if lod.level == 0 {
                flipped_l0.push(lod.coord);
            } else {
                flipped_coarse.push(lod);
            }
        }

        for coord in flipped_l0 {
            self.reconcile_single_l0_field_mode(coord);
        }

        for lod in flipped_coarse {
            let _ = self.reconcile_single_coarse_field_mode(lod, focus_chunk);
        }
    }

    pub(in crate::streamer) fn reconcile_single_coarse_field_mode(
        &mut self,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
    ) -> bool {
        let target = self.desired_delivery_key(lod);
        let desired_mode = target.field_mode();

        // 1. 不含深腹洞穴的粗节点在 Full 与 MacroShell 下几何逐位一致，直接原位晋升场求值域。
        let needs_mode_promote = self
            .delivered_field_mode(lod)
            .is_some_and(|m| m != desired_mode)
            || self
                .staged_key(lod)
                .is_some_and(|k| k.field_mode() != desired_mode);
        if needs_mode_promote
            && !self.generator.may_have_deep_caves_beyond_mouth(
                lod,
                crate::worldgen::DEFAULT_CAVE_MOUTH_DEPTH_VOXELS,
            )
            && self.promote_coarse_field_mode(lod, desired_mode)
        {
            self.on_mesh_staged(lod);
        }

        // 2. 统一对账：清理与目标键失配的在途票据与暂存网格，未对齐且无匹配生产者时立即补排。
        if self
            .in_flight_key(lod)
            .is_some_and(|k| !k.satisfies(target))
        {
            self.in_flight_lod.remove(&lod);
        }
        if self.staged_key(lod).is_some_and(|k| !k.satisfies(target)) {
            self.staged_meshes.remove(&lod);
        }
        let delivered_ok = self.delivered_key(lod).is_some_and(|k| k.satisfies(target));
        let staged_ok = self.staged_key(lod).is_some_and(|k| k.satisfies(target));
        let in_flight_ok = self.in_flight_key(lod).is_some_and(|k| k.satisfies(target));
        if !delivered_ok && !staged_ok && !in_flight_ok {
            let before = self.pending_lod.len();
            self.enqueue_or_stage_cached_lod(lod, target, focus_chunk);
            return self.pending_lod.len() > before;
        }
        false
    }

    /// 折叠移除某个恢复为基线均匀态的活跃脏 `L0` 块后，立即重对账其 `3×3×3` `L0` 邻域
    /// 与受影响的期望粗节点，闭合 `Full -> MacroShell / L0Pruned` 目标键切换，避免热路径退回全表扫描。
    pub(in crate::streamer) fn reconcile_folded_dirty_targets(
        &mut self,
        coord: ChunkCoord,
        affected_lods: &[LodCoord],
    ) {
        if self.view.is_none() {
            return;
        }
        let focus_chunk = self.focus_chunk;
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz)
                        && self.lod_tree.contains_l0(nb)
                    {
                        self.reconcile_single_l0_field_mode(nb);
                    }
                }
            }
        }
        let mut enqueued_any = false;
        for &lod in affected_lods {
            if self.is_desired(lod) {
                enqueued_any |= self.reconcile_single_coarse_field_mode(lod, focus_chunk);
            }
        }
        if enqueued_any {
            if self.coarsening_priorities_dirty {
                self.reclassify_and_sort_pending_lod(focus_chunk);
            } else {
                self.pending_lod.sort_all();
            }
        }
    }
}
