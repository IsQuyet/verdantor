//! 视图切面协调与近场深洞/宏壳模式切换。

use std::{collections::HashSet, sync::Arc};

use voxel::ChunkCoord;

use super::MANHATTAN_2_OFFSETS;
use crate::{
    lighting::ChunkLightSummary,
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::{LodContentBounds, LodViewParams, RegionClass},
    mesh_cache::L0GeometryStamp,
    streamer::{
        CAMERA_ROOT_VERT_MARGIN_M, WorldEvent, WorldStreamer, distance_sq, same_view_geometry,
        streamer_pool, transition::TransitionAction, within_radius,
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
        let synced_faults = self.sync_storage_faults_into_pending();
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
        let diff = self.lod_tree.update(view, content, |node, min_m, max_m| {
            if overlay.has_dirty_in_node(node) {
                RegionClass::MaybeSurface
            } else if !use_macro_shell
                || near_anchor.is_none_or(|a| Self::is_box_in_near_field(a, min_m, max_m))
            {
                generator.classify_lod_node_in_mode(node, TerrainFieldMode::Full)
            } else {
                generator.classify_lod_node_in_mode(node, shell_mode)
            }
        });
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
        let mut immediate_unloads = Vec::new();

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
                self.pruned_visual_l0.remove(&coord);
                let phys_held = self.physics_l0_demand.contains_key(&coord);
                if !phys_held {
                    self.cancel_l0_mesh(coord);
                }
                if self.in_flight_mesh.get(&coord).is_some_and(|m| {
                    m.fault_degraded || matches!(m.field_mode, TerrainFieldMode::MacroShell { .. })
                }) {
                    self.in_flight_mesh.remove(&coord);
                }
                if self.staged_meshes.remove(&lod).is_some() {
                    self.staged_lod_modes.remove(&lod);
                    self.release_visual_l0_geometry(coord);
                }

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
                        if self.find_desired_ancestor(lod).is_some() {
                            self.insert_stale_delivered(lod);
                        } else {
                            immediate_unloads.push(lod);
                        }
                    }
                }
            } else {
                self.in_flight_lod.remove(&lod);
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                self.staged_lod_modes.remove(&lod);
                self.staged_lod_refresh_revs.remove(&lod);
                if self.is_delivered(lod) {
                    let has_replacement = self.find_desired_ancestor(lod).is_some()
                        || self.overlaps_desired_space(lod);
                    if has_replacement {
                        // 留在屏上等待原子换挡退场的旧粗节点严禁提前清空刷新义务：
                        // 若相机折返使其重回 desired，仍须继续完成最新内容刷新。
                        self.insert_stale_delivered(lod);
                    } else {
                        immediate_unloads.push(lod);
                    }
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
                    if max_lod > 0 && self.find_desired_ancestor(lod).is_some() {
                        self.insert_stale_delivered(lod);
                    } else {
                        immediate_unloads.push(lod);
                    }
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
            for &lod in &self.stale_delivered {
                if !self.is_delivered(lod) || self.is_desired(lod) {
                    drop_stale.push(lod);
                    continue;
                }
                let has_replacement = self.find_desired_ancestor(lod).is_some()
                    || (lod.level > 0 && self.overlaps_desired_space(lod));
                if !has_replacement {
                    drop_stale.push(lod);
                    immediate_unloads.push(lod);
                }
            }
            for lod in drop_stale {
                self.remove_stale_delivered(lod);
            }
        }

        for lod in immediate_unloads {
            self.remove_stale_delivered(lod);
            if self.remove_delivered(lod) {
                self.emit_mesh_unloaded_pending(lod);
            }
        }

        let lod_tree = &self.lod_tree;
        let chunks = &self.chunks;
        let vdb_present = &self.vdb_present;
        let l0_supply_chunks = &self.l0_supply_chunks;
        let supply_refcounts = &self.supply_refcounts;
        let faulted_chunks = &self.faulted_chunks;
        let pruned_visual_l0 = &self.pruned_visual_l0;
        let storage = self.storage.as_deref();
        let in_flight_gen = &self.in_flight_gen;
        let pending_gen_set = &mut self.pending_gen_set;
        let priority_gen = &mut self.priority_gen;
        self.pending_gen.retain_mut(|(prio, dist2, coord)| {
            let c = *coord;
            let need_visual = lod_tree.contains_l0(c) && !pruned_visual_l0.contains(&c);
            let need_supply = supply_refcounts.contains_key(&c);
            let keep = (need_visual || need_supply)
                && !chunks.contains_key(&c)
                && (need_visual
                    || (!vdb_present.contains(&c) && !l0_supply_chunks.contains_key(&c)))
                && !faulted_chunks.contains_key(&c)
                && !storage.is_some_and(|s| s.is_chunk_faulted(c))
                && !in_flight_gen.contains_key(&c);
            if keep {
                *prio = priority_gen.contains(&c);
                *dist2 = distance_sq(focus_chunk, c);
                true
            } else {
                pending_gen_set.remove(&c);
                priority_gen.remove(&c);
                false
            }
        });

        let delivered = &self.delivered;
        let delivered_lod_specs = &self.delivered_lod_specs;
        let delivered_lod_modes = &self.delivered_lod_modes;
        let staged_meshes = &self.staged_meshes;
        let in_flight_lod = &self.in_flight_lod;
        let lod_overlay = &mut self.lod_overlay;
        self.pending_lod.retain(|lod| {
            let is_deliv = delivered[lod.level as usize].contains(&lod.coord);
            let needs_spec_remesh = lod.level > 0
                && is_deliv
                && delivered_lod_specs.get(&lod) != Some(&lod_tree.transition_spec(lod));
            let needs_mode_remesh = if lod.level > 0 && is_deliv {
                let desired_mode = if !use_macro_shell
                    || lod_overlay.has_dirty_in_node(lod)
                    || near_anchor.is_none_or(|anchor| {
                        let (min_m, max_m) = Self::lod_bounds_m(lod);
                        Self::is_box_in_near_field(anchor, min_m, max_m)
                    }) {
                    TerrainFieldMode::Full
                } else {
                    shell_mode
                };
                delivered_lod_modes.get(&lod) != Some(&desired_mode)
            } else {
                false
            };
            if lod_tree.is_desired(lod)
                && (!is_deliv
                    || lod_overlay.has_refresh(lod)
                    || needs_spec_remesh
                    || needs_mode_remesh)
                && !staged_meshes.contains_key(&lod)
                && !in_flight_lod.contains_key(&lod)
            {
                true
            } else {
                if !lod_tree.is_desired(lod) && !is_deliv {
                    lod_overlay.clear_refresh(lod);
                }
                false
            }
        });

        let mut flushed = std::mem::take(&mut self.pending_events);
        for &lod in &diff.added {
            self.remove_stale_delivered(lod);
            self.wake_lod(lod);
            if lod.level == 0 {
                let coord = lod.coord;
                self.hysteresis_l0.remove(&coord);

                if self.is_l0_deep_interior_pruned(coord) {
                    self.pruned_visual_l0.insert(coord);
                    self.cancel_l0_mesh(coord);
                    self.release_visual_full_l0_slot(coord);
                    let _ = self.deliver_l0_visual_event_in_mode(
                        coord,
                        TerrainFieldMode::default_macro_shell(),
                        Arc::clone(&self.empty_geometry),
                        &mut flushed,
                    );
                    continue;
                }
                self.pruned_visual_l0.remove(&coord);

                if !self.chunks.contains_key(&coord)
                    && let Some(supply) = self.l0_supply_chunks.remove(&coord)
                {
                    self.maybe_fold_loaded_uniform_dirty(coord, &supply);
                    let summary = ChunkLightSummary::extract(&supply, &self.content);
                    self.insert_chunk(coord, supply);
                    if self.light.upsert_summary(coord, summary) {
                        self.pending_light_dirty.push(coord);
                    }
                }

                let is_visual_active =
                    self.delivered[0].contains(&coord) || self.staged_meshes.contains_key(&lod);

                if self.is_chunk_faulted(coord) {
                    self.record_faulted_from_storage(coord);
                    if !is_visual_active {
                        self.fault_degraded_visual_revs
                            .insert(coord, self.surface_input_rev(coord));
                        let _ = self.deliver_l0_visual_degraded(
                            coord,
                            Arc::clone(&self.empty_geometry),
                            &mut flushed,
                        );
                    }
                    if let Some(anc) = self.find_delivered_ancestor(lod) {
                        self.transitions
                            .mark_action_dirty(TransitionAction::Refine(anc));
                    }
                    continue;
                }

                if !self.chunks.contains_key(&coord) {
                    self.enqueue_gen(coord, false);
                }

                if self.use_l0_macro_shell_mesh(coord) {
                    let shell_mode = TerrainFieldMode::default_macro_shell();
                    let already_shell = (self.delivered[0].contains(&coord)
                        && self.delivered_lod_modes.get(&lod) == Some(&shell_mode))
                        || (self.staged_meshes.contains_key(&lod)
                            && self.staged_lod_modes.get(&lod) == Some(&shell_mode));
                    if already_shell {
                        continue;
                    }
                    if let Some(geom) = self.mesh_cache.get_l0_shell(coord, shell_mode) {
                        self.cancel_l0_mesh(coord);
                        self.in_flight_mesh.remove(&coord);
                        self.release_visual_full_l0_slot(coord);
                        let _ = self.deliver_l0_visual_event_in_mode(
                            coord,
                            shell_mode,
                            geom,
                            &mut flushed,
                        );
                        continue;
                    }
                    if self
                        .in_flight_mesh
                        .get(&coord)
                        .is_some_and(|m| m.field_mode == shell_mode)
                    {
                        continue;
                    }
                    self.in_flight_mesh.remove(&coord);
                    self.needs_mesh.remove(&coord);
                    self.ready_mesh.insert(coord);
                    continue;
                }

                let fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
                if !fault_degraded {
                    let expected = L0GeometryStamp::new(self.surface_input_rev(coord));
                    let active_full = self
                        .delivered_lod_modes
                        .get(&lod)
                        .copied()
                        .unwrap_or(TerrainFieldMode::Full)
                        == TerrainFieldMode::Full;
                    if is_visual_active && active_full && self.is_l0_slot_complete_and_valid(coord)
                    {
                        continue;
                    }
                    if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                        self.cancel_l0_mesh(coord);
                        self.in_flight_mesh.remove(&coord);
                        self.fault_degraded_visual_revs.remove(&coord);
                        let phys_held = self.physics_l0_demand.contains_key(&coord);
                        self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                        let _ = self.deliver_l0_visual_event(coord, geom, &mut flushed);
                        continue;
                    }
                    if self.in_flight_mesh.get(&coord).is_some_and(|m| {
                        m.input_rev == expected.input_rev
                            && !m.fault_degraded
                            && m.field_mode == TerrainFieldMode::Full
                    }) {
                        continue;
                    }
                    self.in_flight_mesh.remove(&coord);
                    let _ = self.schedule_l0_mesh_deferred(
                        coord,
                        self.physics_l0_demand.contains_key(&coord),
                    );
                } else {
                    let current_rev = self.surface_input_rev(coord);
                    if is_visual_active
                        && self.fault_degraded_visual_revs.get(&coord) == Some(&current_rev)
                    {
                        continue;
                    }
                    if self
                        .in_flight_mesh
                        .get(&coord)
                        .is_some_and(|m| m.input_rev == current_rev && m.fault_degraded)
                    {
                        continue;
                    }
                    self.in_flight_mesh.remove(&coord);
                    let _ = self.schedule_l0_mesh_deferred(coord, false);
                }
            } else {
                if self.stale_ancestor_count(lod) > 0 {
                    self.coarsening_priorities_dirty = true;
                }
                let spec = self.lod_tree.transition_spec(lod);
                let needs_spec_remesh = if self.is_delivered(lod) {
                    self.sync_pending_spec_update(lod)
                } else {
                    false
                };
                let desired_mode = self.desired_lod_field_mode(lod);
                let needs_mode_remesh = self.is_delivered(lod)
                    && self.delivered_lod_modes.get(&lod) != Some(&desired_mode);
                if (!self.is_delivered(lod)
                    || self.lod_overlay.has_refresh(lod)
                    || needs_spec_remesh
                    || needs_mode_remesh)
                    && !self.is_coarse_staged_current(lod, spec, desired_mode)
                    && !self.is_coarse_in_flight_current(lod, spec, desired_mode)
                {
                    if self.staged_meshes.contains_key(&lod) {
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        self.staged_lod_modes.remove(&lod);
                        self.staged_lod_refresh_revs.remove(&lod);
                    }
                    if self.in_flight_lod.contains_key(&lod) {
                        self.in_flight_lod.remove(&lod);
                    }
                    self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
                }
            }
        }

        // 当邻近细化/粗化改变了留在 Cut 中粗块的 TransitionSpec 时，失效在途/暂存旧版并触发重构或缓存热替换。
        // 常规相机移动（max_lod 未变且 !force）仅增量检查切面变化集合 2 跳曼哈顿邻域内的粗节点，避免每步全表扫描 delivered_lod_specs。
        if cut_changed || force {
            if !self.stale_ancestor_counts.is_empty() {
                // 切面变化可能改变粗化根的边界依赖或仍 eligible 的 Refine 子树目标叶；
                // 此处仅置脏，统一由批末 `reclassify_and_sort_pending_lod` 单次传播刷新。
                self.coarsening_priorities_dirty = true;
            }
            if force || prev_max_lod != Some(view.max_lod) {
                let stale_staged: Vec<LodCoord> = self
                    .staged_lod_specs
                    .iter()
                    .filter_map(|(&lod, &old_spec)| {
                        if self.is_desired(lod)
                            && (self.lod_tree.transition_spec(lod) != old_spec
                                || self.staged_lod_modes.get(&lod)
                                    != Some(&self.desired_lod_field_mode(lod)))
                        {
                            Some(lod)
                        } else {
                            None
                        }
                    })
                    .collect();
                for lod in stale_staged {
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_specs.remove(&lod);
                    self.staged_lod_modes.remove(&lod);
                    self.staged_lod_refresh_revs.remove(&lod);
                    let spec = self.lod_tree.transition_spec(lod);
                    self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
                }

                let stale_in_flight: Vec<LodCoord> = self
                    .in_flight_lod
                    .iter()
                    .filter_map(|(&lod, meta)| {
                        if self.is_desired(lod)
                            && (self.lod_tree.transition_spec(lod) != meta.spec
                                || self.desired_lod_field_mode(lod) != meta.field_mode)
                        {
                            Some(lod)
                        } else {
                            None
                        }
                    })
                    .collect();
                for lod in stale_in_flight {
                    self.in_flight_lod.remove(&lod);
                    let spec = self.lod_tree.transition_spec(lod);
                    let desired_mode = self.desired_lod_field_mode(lod);
                    if !self.is_coarse_staged_current(lod, spec, desired_mode) {
                        self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
                    }
                }

                self.rebuild_pending_spec_updates_full();
                let stale_delivered_specs: Vec<LodCoord> =
                    self.pending_spec_updates.iter().copied().collect();
                for lod in stale_delivered_specs {
                    let spec = self.lod_tree.transition_spec(lod);
                    let desired_mode = self.desired_lod_field_mode(lod);
                    if self.try_promote_surface_free_delivered_spec(lod, spec) {
                        continue;
                    }
                    if self.is_coarse_staged_current(lod, spec, desired_mode)
                        || self.is_coarse_in_flight_current(lod, spec, desired_mode)
                    {
                        continue;
                    }
                    self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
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
                            if self.staged_lod_specs.contains_key(&cand)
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
                    let new_spec = self.lod_tree.transition_spec(lod);
                    let desired_mode = self.desired_lod_field_mode(lod);
                    if self
                        .staged_lod_specs
                        .get(&lod)
                        .is_some_and(|&old_spec| old_spec != new_spec)
                        || (self.staged_meshes.contains_key(&lod)
                            && self.staged_lod_modes.get(&lod) != Some(&desired_mode))
                    {
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        self.staged_lod_modes.remove(&lod);
                        self.staged_lod_refresh_revs.remove(&lod);
                        self.enqueue_or_deliver_cached_lod(
                            lod,
                            new_spec,
                            focus_chunk,
                            &mut flushed,
                        );
                    }
                    if self.in_flight_lod.get(&lod).is_some_and(|meta| {
                        meta.spec != new_spec || meta.field_mode != desired_mode
                    }) {
                        self.in_flight_lod.remove(&lod);
                        if !self.is_coarse_staged_current(lod, new_spec, desired_mode) {
                            self.enqueue_or_deliver_cached_lod(
                                lod,
                                new_spec,
                                focus_chunk,
                                &mut flushed,
                            );
                        }
                    }
                    if self.is_delivered(lod) {
                        let was_pending = self.pending_spec_updates.contains(&lod);
                        let now_pending = self.sync_pending_spec_update(lod);
                        if now_pending {
                            self.coarsening_priorities_dirty = true;
                            if !self.try_promote_surface_free_delivered_spec(lod, new_spec)
                                && !self.is_coarse_staged_current(lod, new_spec, desired_mode)
                                && !self.is_coarse_in_flight_current(lod, new_spec, desired_mode)
                            {
                                self.enqueue_or_deliver_cached_lod(
                                    lod,
                                    new_spec,
                                    focus_chunk,
                                    &mut flushed,
                                );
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
            self.reconcile_near_field_mode_flips(focus_chunk, &mut flushed);
        }

        // 升序排列 (priority, Reverse(dist2))，使 pop() 优先弹出高优先级且距焦点最近的区块。
        if !self.pending_gen.is_empty() {
            self.sort_pending_gen();
        }
        if !self.pending_lod.is_empty() {
            self.reclassify_and_sort_pending_lod(focus_chunk);
        }

        self.flush_ready_transitions(&mut flushed);
        if dispatch_async && self.dispatch_pending(&mut flushed) {
            self.flush_ready_transitions(&mut flushed);
        }
        if !self.pending_events.is_empty() {
            flushed.append(&mut self.pending_events);
        }
        self.pending_events = flushed;
    }

    pub(in crate::streamer) fn reconcile_single_l0_field_mode(
        &mut self,
        coord: ChunkCoord,
        events: &mut Vec<WorldEvent>,
    ) {
        let lod = LodCoord::l0(coord);
        let now_pruned = self.is_l0_deep_interior_pruned(coord);
        let was_pruned = self.pruned_visual_l0.contains(&coord);
        if now_pruned {
            let need_deliver = !was_pruned
                || !self.is_delivered(lod)
                || self.delivered_lod_modes.get(&lod)
                    != Some(&TerrainFieldMode::default_macro_shell())
                || self.staged_meshes.contains_key(&lod);
            self.pruned_visual_l0.insert(coord);
            if !self.physics_l0_demand.contains_key(&coord) {
                self.cancel_l0_mesh(coord);
                self.in_flight_mesh.remove(&coord);
                self.release_visual_full_l0_slot(coord);
                if let Some(prev) = self.remove_chunk_into(coord, events)
                    && self.supply_refcounts.contains_key(&coord)
                    && !self.vdb_present.contains(&coord)
                    && !self.is_chunk_faulted(coord)
                    && self.clean_uniform_baseline_chunk(coord).is_none()
                {
                    self.l0_supply_chunks.insert(coord, prev);
                }
            }
            if need_deliver {
                self.staged_meshes.remove(&lod);
                self.staged_lod_modes.remove(&lod);
                let _ = self.deliver_l0_visual_event_in_mode(
                    coord,
                    TerrainFieldMode::default_macro_shell(),
                    Arc::clone(&self.empty_geometry),
                    events,
                );
            }
            return;
        }
        if was_pruned {
            self.pruned_visual_l0.remove(&coord);
            self.staged_meshes.remove(&lod);
            self.staged_lod_modes.remove(&lod);
            if !self.chunks.contains_key(&coord) {
                self.enqueue_gen(coord, false);
            }
        }
        let want_shell = self.use_l0_macro_shell_mesh(coord);
        let want_mode = if want_shell {
            TerrainFieldMode::default_macro_shell()
        } else {
            TerrainFieldMode::Full
        };
        let current_mode = self
            .staged_lod_modes
            .get(&lod)
            .or_else(|| self.delivered_lod_modes.get(&lod))
            .copied();
        let full_slot_ready = want_shell
            || self.is_l0_slot_complete_and_valid(coord)
            || self.neighborhood_faulted_mask(coord) != 0;
        if !was_pruned && current_mode == Some(want_mode) && full_slot_ready {
            // 即便在屏/暂存模式已与目标一致，仍须作废折返残留的异模式在途/排队构网任务，
            // 并确保 Shell 路径下不残留旧 Full 碰撞槽。
            if want_shell {
                self.release_visual_full_l0_slot(coord);
                if !self.physics_l0_demand.contains_key(&coord) {
                    if self
                        .in_flight_mesh
                        .get(&coord)
                        .is_some_and(|m| m.field_mode != want_mode)
                    {
                        self.in_flight_mesh.remove(&coord);
                    }
                    self.cancel_l0_mesh(coord);
                }
            } else if self
                .in_flight_mesh
                .get(&coord)
                .is_some_and(|m| m.field_mode != TerrainFieldMode::Full)
            {
                self.in_flight_mesh.remove(&coord);
            }
            return;
        }
        if want_shell {
            if !self.chunks.contains_key(&coord) {
                self.enqueue_gen(coord, false);
            }
            if let Some(geom) = self.mesh_cache.get_l0_shell(coord, want_mode) {
                self.cancel_l0_mesh(coord);
                self.in_flight_mesh.remove(&coord);
                self.staged_meshes.remove(&lod);
                self.staged_lod_modes.remove(&lod);
                self.release_visual_full_l0_slot(coord);
                let _ = self.deliver_l0_visual_event_in_mode(coord, want_mode, geom, events);
            } else if !self
                .in_flight_mesh
                .get(&coord)
                .is_some_and(|m| m.field_mode == want_mode)
            {
                self.cancel_l0_mesh(coord);
                self.in_flight_mesh.remove(&coord);
                self.staged_meshes.remove(&lod);
                self.staged_lod_modes.remove(&lod);
                self.ready_mesh.insert(coord);
            }
        } else {
            if !self.chunks.contains_key(&coord) {
                self.enqueue_gen(coord, false);
            }
            let fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
            if !fault_degraded {
                if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                    self.cancel_l0_mesh(coord);
                    self.in_flight_mesh.remove(&coord);
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_modes.remove(&lod);
                    let phys_held = self.physics_l0_demand.contains_key(&coord);
                    self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                    let _ = self.deliver_l0_visual_event(coord, geom, events);
                } else if !self
                    .in_flight_mesh
                    .get(&coord)
                    .is_some_and(|m| m.field_mode == TerrainFieldMode::Full && !m.fault_degraded)
                {
                    self.in_flight_mesh.remove(&coord);
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_modes.remove(&lod);
                    let _ = self.schedule_l0_mesh_deferred(
                        coord,
                        self.physics_l0_demand.contains_key(&coord),
                    );
                }
            }
        }
    }

    fn reconcile_near_field_mode_flips(
        &mut self,
        focus_chunk: ChunkCoord,
        events: &mut Vec<WorldEvent>,
    ) {
        let desired_l0: Vec<ChunkCoord> = self.lod_tree.desired_l0().iter().copied().collect();
        for coord in desired_l0 {
            self.reconcile_single_l0_field_mode(coord, events);
        }

        let desired_coarse: Vec<LodCoord> = self
            .lod_tree
            .desired()
            .iter()
            .copied()
            .filter(|n| n.level > 0)
            .collect();
        for lod in desired_coarse {
            let spec = self.lod_tree.transition_spec(lod);
            let desired_mode = self.desired_lod_field_mode(lod);
            let current_mode = self
                .staged_lod_modes
                .get(&lod)
                .or_else(|| self.delivered_lod_modes.get(&lod))
                .copied();
            if current_mode == Some(desired_mode) {
                let cancelled_stale_in_flight = if self
                    .in_flight_lod
                    .get(&lod)
                    .is_some_and(|m| m.field_mode != desired_mode)
                {
                    self.in_flight_lod.remove(&lod);
                    true
                } else {
                    false
                };
                // 撤掉异模式在途票据后，若目标规格/内容刷新/交付尚未对齐，必须立刻补排，杜绝折返改面丢生产者。
                if cancelled_stale_in_flight
                    && (!self.is_delivered(lod)
                        || self.delivered_lod_specs.get(&lod) != Some(&spec)
                        || self.lod_overlay.has_refresh(lod))
                    && !self.is_coarse_staged_current(lod, spec, desired_mode)
                {
                    self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, events);
                }
                continue;
            }
            if !self.generator.may_have_deep_caves_beyond_mouth(
                lod,
                crate::worldgen::DEFAULT_CAVE_MOUTH_DEPTH_VOXELS,
            ) {
                if self.is_delivered(lod) {
                    self.delivered_lod_modes.insert(lod, desired_mode);
                }
                if self.staged_meshes.contains_key(&lod) {
                    self.staged_lod_modes.insert(lod, desired_mode);
                }
                continue;
            }
            if self.is_coarse_in_flight_current(lod, spec, desired_mode) {
                // 已有与当前 (field_mode, spec, refresh_rev) 完全匹配的在途生产者：
                // 仅清理可能残留的异模式暂存网格，保留有效在途票据维持同输入单飞。
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                self.staged_lod_modes.remove(&lod);
                self.staged_lod_refresh_revs.remove(&lod);
                continue;
            }
            self.in_flight_lod.remove(&lod);
            self.staged_meshes.remove(&lod);
            self.staged_lod_specs.remove(&lod);
            self.staged_lod_modes.remove(&lod);
            self.staged_lod_refresh_revs.remove(&lod);
            self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, events);
        }
    }
}
