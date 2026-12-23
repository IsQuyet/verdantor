//! 流式调度核心：视图切面协调、异步任务派发与回包消化、光照预算、L0 供给闭包与故障/驻留维护。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
    time::{Duration, Instant},
};

use mesher::{SurfaceGeometry, SurfaceScratch, TransitionSpec};
use voxel::{ChunkCoord, ChunkData, VoxelSample};

use super::{
    CAMERA_ROOT_VERT_MARGIN_M, DEFAULT_INTERACTIVE_LIGHT_BUDGET, GEN_SCRATCH,
    INTERACTIVE_GEN_LIMIT_THRESHOLD, InFlightL0Mesh, L0NeighborSlots, LIGHT_MICRO_BATCH_SEEDS,
    MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH, MESH_SCRATCH, ReadySyncL0Neighborhood, WorkerDone,
    WorldEvent, WorldStreamer, build_l0_mesh, distance_sq, is_guaranteed_empty_l0,
    load_or_generate_chunk, same_view_geometry, streamer_pool, within_radius, world_distance_sq,
};
use crate::{
    lighting::{ChunkLightSummary, LightChunkUpdate},
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_overlay::LodOverlayJob,
    lod_tree::{LodContentBounds, LodViewParams, RegionClass},
    mesh_cache::L0GeometryStamp,
    worldgen::WorldgenScratch,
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

    pub(super) fn reconcile_view(&mut self, view: LodViewParams, force: bool) {
        self.reconcile_view_inner(view, force, true);
    }

    pub(super) fn reconcile_view_inner(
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
        let prev_focus_chunk = self.focus_chunk;
        let focus_chunk = view.focus_chunk();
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
        let diff = self.lod_tree.update(view, content, |node, min_m, max_m| {
            if overlay.has_dirty_in_node(node) {
                RegionClass::MaybeSurface
            } else {
                generator.classify_region(min_m, max_m)
            }
        });
        let cut_changed = !diff.is_empty();
        if !cut_changed && !force && prev_view.is_some() && prev_focus_chunk == focus_chunk {
            return;
        }

        let max_lod = self.config.max_lod;
        let keep_radius = view
            .root_radius
            .saturating_add(self.config.unload_hysteresis);
        let mut dropped_chunks = Vec::new();
        let mut immediate_unloads = Vec::new();

        for &lod in &diff.removed {
            if lod.level == 0 {
                let coord = lod.coord;
                let phys_held = self.physics_l0_demand.contains_key(&coord);
                if !phys_held {
                    self.cancel_l0_mesh(coord);
                }
                if self
                    .in_flight_mesh
                    .get(&coord)
                    .is_some_and(|m| m.fault_degraded)
                {
                    self.in_flight_mesh.remove(&coord);
                }
                if self.staged_meshes.remove(&lod).is_some() {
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
                            self.stale_delivered.insert(lod);
                        } else {
                            immediate_unloads.push(lod);
                        }
                    }
                }
            } else {
                self.in_flight_lod.remove(&lod);
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                self.staged_lod_refresh_revs.remove(&lod);
                if self.is_delivered(lod) {
                    let has_replacement = self.find_desired_ancestor(lod).is_some()
                        || self.overlaps_desired_space(lod);
                    if has_replacement {
                        // 留在屏上等待原子换挡退场的旧粗节点严禁提前清空刷新义务：
                        // 若相机折返使其重回 desired，仍须继续完成最新内容刷新。
                        self.stale_delivered.insert(lod);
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
                        self.stale_delivered.insert(lod);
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
                self.stale_delivered.remove(&lod);
            }
        }

        for lod in immediate_unloads {
            self.stale_delivered.remove(&lod);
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
        let storage = self.storage.as_deref();
        let in_flight_gen = &self.in_flight_gen;
        let pending_gen_set = &mut self.pending_gen_set;
        let priority_gen = &mut self.priority_gen;
        self.pending_gen.retain_mut(|(prio, dist2, coord)| {
            let c = *coord;
            let need_visual = lod_tree.contains_l0(c);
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
        let staged_meshes = &self.staged_meshes;
        let in_flight_lod = &self.in_flight_lod;
        let lod_overlay = &mut self.lod_overlay;
        self.pending_lod.retain_mut(|(dist2, lod)| {
            let needs_spec_remesh = lod.level > 0
                && delivered[lod.level as usize].contains(&lod.coord)
                && delivered_lod_specs.get(lod) != Some(&lod_tree.transition_spec(*lod));
            if lod_tree.is_desired(*lod)
                && (!delivered[lod.level as usize].contains(&lod.coord)
                    || lod_overlay.has_refresh(*lod)
                    || needs_spec_remesh)
                && !staged_meshes.contains_key(lod)
                && !in_flight_lod.contains_key(lod)
            {
                *dist2 = world_distance_sq(focus_chunk, *lod);
                true
            } else {
                if !lod_tree.is_desired(*lod) && !delivered[lod.level as usize].contains(&lod.coord)
                {
                    lod_overlay.clear_refresh(*lod);
                }
                false
            }
        });

        let mut flushed = std::mem::take(&mut self.pending_events);
        for &lod in &diff.added {
            self.stale_delivered.remove(&lod);
            if lod.level == 0 {
                let coord = lod.coord;
                self.hysteresis_l0.remove(&coord);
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
                    continue;
                }

                if !self.chunks.contains_key(&coord) {
                    self.enqueue_gen(coord, false);
                }

                let fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
                if !fault_degraded {
                    let expected = L0GeometryStamp::new(self.surface_input_rev(coord));
                    if is_visual_active && self.is_l0_slot_complete_and_valid(coord) {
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
                    if self
                        .in_flight_mesh
                        .get(&coord)
                        .is_some_and(|m| m.input_rev == expected.input_rev && !m.fault_degraded)
                    {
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
                let spec = self.lod_tree.transition_spec(lod);
                let needs_spec_remesh =
                    self.is_delivered(lod) && self.delivered_lod_specs.get(&lod) != Some(&spec);
                if (!self.is_delivered(lod)
                    || self.lod_overlay.has_refresh(lod)
                    || needs_spec_remesh)
                    && !self.staged_meshes.contains_key(&lod)
                    && !self.in_flight_lod.contains_key(&lod)
                {
                    self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
                }
            }
        }

        // 当邻近细化/粗化改变了留在 Cut 中粗块的 TransitionSpec 时，失效在途/暂存旧版并触发重构或缓存热替换。
        if cut_changed || force {
            let stale_staged: Vec<LodCoord> = self
                .staged_lod_specs
                .iter()
                .filter_map(|(&lod, &old_spec)| {
                    if self.is_desired(lod) && self.lod_tree.transition_spec(lod) != old_spec {
                        Some(lod)
                    } else {
                        None
                    }
                })
                .collect();
            for lod in stale_staged {
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                self.staged_lod_refresh_revs.remove(&lod);
                let spec = self.lod_tree.transition_spec(lod);
                self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
            }

            let stale_in_flight: Vec<LodCoord> = self
                .in_flight_lod
                .iter()
                .filter_map(|(&lod, &(_, old_spec, _))| {
                    if self.is_desired(lod) && self.lod_tree.transition_spec(lod) != old_spec {
                        Some(lod)
                    } else {
                        None
                    }
                })
                .collect();
            for lod in stale_in_flight {
                self.in_flight_lod.remove(&lod);
                if self.staged_meshes.contains_key(&lod) {
                    continue;
                }
                let spec = self.lod_tree.transition_spec(lod);
                self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
            }

            let stale_delivered: Vec<LodCoord> = self
                .delivered_lod_specs
                .iter()
                .filter_map(|(&lod, &old_spec)| {
                    if self.is_desired(lod)
                        && self.is_delivered(lod)
                        && self.lod_tree.transition_spec(lod) != old_spec
                    {
                        Some(lod)
                    } else {
                        None
                    }
                })
                .collect();
            for lod in stale_delivered {
                let spec = self.lod_tree.transition_spec(lod);
                if self.try_promote_surface_free_delivered_spec(lod, spec) {
                    continue;
                }
                if self.staged_meshes.contains_key(&lod) || self.in_flight_lod.contains_key(&lod) {
                    continue;
                }
                self.enqueue_or_deliver_cached_lod(lod, spec, focus_chunk, &mut flushed);
            }
        }

        // 升序排列 (priority, Reverse(dist2))，使 pop() 优先弹出高优先级且距焦点最近的区块。
        if !self.pending_gen.is_empty() {
            self.sort_pending_gen();
        }
        if !self.pending_lod.is_empty() {
            self.pending_lod
                .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        }

        self.flush_ready_transitions(&mut flushed);
        if dispatch_async && self.dispatch_pending(&mut flushed) {
            self.flush_ready_transitions(&mut flushed);
        }
        self.pending_events = flushed;
    }

    /// 非阻塞收集已完成区块与网格事件，并按默认时间预算消化光照与补齐后台在途任务。
    pub fn poll(&mut self, events: &mut Vec<WorldEvent>) {
        let light_budget = if self.config.max_in_flight_gen <= INTERACTIVE_GEN_LIMIT_THRESHOLD {
            Some(DEFAULT_INTERACTIVE_LIGHT_BUDGET)
        } else {
            None
        };
        self.poll_with_budget(events, light_budget);
    }

    /// 按显式墙钟毫秒预算非阻塞推进流式收集、光照求解与后台派发（`None` 表示不限时全量消化）。
    pub fn poll_with_budget(
        &mut self,
        events: &mut Vec<WorldEvent>,
        light_budget: Option<Duration>,
    ) {
        let mut need_transition_flush = self.sync_storage_faults_into_pending();
        if !self.pending_events.is_empty() {
            events.append(&mut self.pending_events);
        }
        self.pending_swap_unloaded_non_empty.clear();
        self.pending_swap_unloaded_refreshes.clear();
        while let Ok(done) = self.done_rx.try_recv() {
            need_transition_flush |= self.handle_done(done, events);
        }
        self.flush_pending_light(light_budget, events);
        need_transition_flush |= self.dispatch_pending(events);
        if need_transition_flush {
            self.flush_ready_transitions(events);
        }
        if self.pending_events.is_empty() {
            self.pending_swap_unloaded_non_empty.clear();
            self.pending_swap_unloaded_refreshes.clear();
        }
        if let Some(storage) = self.storage.as_deref() {
            let flushed_seq = storage.flushed_seq();
            if flushed_seq != self.last_evict_flushed_seq {
                self.last_evict_flushed_seq = flushed_seq;
                self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
                self.evict_persisted_cold_vdb();
            }
        }
    }

    /// 阻塞等待所有待生成与待构网任务收敛到稳态（供基准与测试使用）。
    pub fn wait_until_idle(&mut self, events: &mut Vec<WorldEvent>) {
        self.poll_with_budget(events, None);
        while !self.is_idle() {
            if !self.pending_events.is_empty() {
                events.append(&mut self.pending_events);
                self.pending_swap_unloaded_non_empty.clear();
                self.pending_swap_unloaded_refreshes.clear();
                if self.is_idle() {
                    break;
                }
            }
            if !self.pending_light_dirty.is_empty()
                || self.light.has_unpushed_tiles()
                || !self.ready_mesh.is_empty()
                || !self.pending_gen.is_empty()
                || !self.pending_lod.is_empty()
            {
                self.flush_pending_light(None, events);
                if self.dispatch_pending(events) {
                    self.flush_ready_transitions(events);
                }
                if !self.pending_events.is_empty() {
                    events.append(&mut self.pending_events);
                }
                if self.pending_events.is_empty() {
                    self.pending_swap_unloaded_non_empty.clear();
                    self.pending_swap_unloaded_refreshes.clear();
                }
                if self.is_idle() {
                    break;
                }
            }
            debug_assert!(
                !self.in_flight_gen.is_empty()
                    || !self.in_flight_mesh.is_empty()
                    || !self.in_flight_lod.is_empty(),
                "调度队列非空时必然存在可等待的后台任务"
            );
            let Ok(done) = self.done_rx.recv() else {
                break;
            };
            let mut need_transition_flush = self.handle_done(done, events);
            while let Ok(more) = self.done_rx.try_recv() {
                need_transition_flush |= self.handle_done(more, events);
            }
            self.flush_pending_light(None, events);
            need_transition_flush |= self.dispatch_pending(events);
            if need_transition_flush {
                self.flush_ready_transitions(events);
            }
        }
    }

    fn flush_pending_light(&mut self, budget: Option<Duration>, events: &mut Vec<WorldEvent>) {
        if self.pending_light_dirty.is_empty() {
            if budget.is_none() && self.light.has_unpushed_tiles() {
                let tiles = self.light.drain_unpushed_tile_updates();
                self.prune_obsolete_light_unloads(&tiles);
                for tile in tiles {
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            return;
        }
        if budget.is_none() {
            let mut seeds = std::mem::take(&mut self.pending_light_dirty);
            seeds.retain(|c| self.chunks.contains_key(c));
            if !seeds.is_empty() {
                let changed = self.light.relight_dirty(&seeds);
                for tile in self.collect_light_tile_updates(&seeds, &changed) {
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            if self.light.has_unpushed_tiles() {
                let tiles = self.light.drain_unpushed_tile_updates();
                self.prune_obsolete_light_unloads(&tiles);
                for tile in tiles {
                    events.push(WorldEvent::LightUpdated(tile));
                }
            }
            return;
        }

        // 交互期按距焦点从近到远消费，并以墙钟微批时间预算限流（每帧至少消化 1 批保证前向推进）。
        let center = self.focus_chunk;
        let mut seen = HashSet::with_capacity(self.pending_light_dirty.len());
        self.pending_light_dirty
            .retain(|c| self.chunks.contains_key(c) && seen.insert(*c));
        if self.pending_light_dirty.is_empty() {
            return;
        }
        self.pending_light_dirty
            .sort_unstable_by_key(|&c| std::cmp::Reverse(distance_sq(center, c)));

        let max_dur = budget.unwrap_or(DEFAULT_INTERACTIVE_LIGHT_BUDGET);
        let start = Instant::now();
        let mut batch = Vec::with_capacity(LIGHT_MICRO_BATCH_SEEDS);
        loop {
            batch.clear();
            while batch.len() < LIGHT_MICRO_BATCH_SEEDS {
                let Some(coord) = self.pending_light_dirty.pop() else {
                    break;
                };
                if self.chunks.contains_key(&coord) {
                    batch.push(coord);
                }
            }
            if batch.is_empty() {
                break;
            }
            let changed = self.light.relight_dirty(&batch);
            for tile in self.collect_light_tile_updates(&batch, &changed) {
                events.push(WorldEvent::LightUpdated(tile));
            }
            if self.pending_light_dirty.is_empty() || start.elapsed() >= max_dur {
                break;
            }
        }
    }

    /// 收集本次光照求解后需要推送给 GPU 3D 光照体的切片（统一由 `LightWorld` 版本号与已推送版本号差异驱动）；
    /// 光照已与几何完全解耦，此处绝不触发任何几何重构网或缓存失效。
    pub(super) fn collect_light_tile_updates(
        &mut self,
        seeds: &[ChunkCoord],
        changed: &[ChunkCoord],
    ) -> Vec<LightChunkUpdate> {
        let mut tiles = Vec::with_capacity(changed.len() + seeds.len());
        for &coord in changed.iter().chain(seeds.iter()) {
            if let Some(tile) = self.light.take_tile_update_if_unpushed(coord) {
                tiles.push(tile);
            }
        }
        self.prune_obsolete_light_unloads(&tiles);
        tiles
    }

    fn prune_obsolete_light_unloads(&mut self, emitted: &[LightChunkUpdate]) {
        if emitted.is_empty() || self.pending_events.is_empty() {
            return;
        }
        self.pending_events.retain(|ev| {
            !matches!(
                ev,
                WorldEvent::LightUnloaded(unloaded)
                    if emitted.iter().any(|t| t.coord == *unloaded)
            )
        });
    }

    pub(super) fn handle_done(&mut self, done: WorkerDone, events: &mut Vec<WorldEvent>) -> bool {
        match done {
            WorkerDone::Gen {
                coord,
                ticket,
                data,
                summary,
            } => {
                if self.in_flight_gen.get(&coord) != Some(&ticket) {
                    return false;
                }
                self.in_flight_gen.remove(&coord);
                self.priority_gen.remove(&coord);

                let keep_visual =
                    self.lod_tree.contains_l0(coord) || self.hysteresis_l0.contains(&coord);
                let keep_supply = self.supply_refcounts.contains_key(&coord);
                if !keep_visual && !keep_supply {
                    return false;
                }

                // 防止在途旧基线生成结果覆写已在 VDB 权威目录生效的写入或撤销。
                let (auth_data, auth_summary) = if self.vdb_present.contains(&coord) {
                    let current = Arc::new(self.vdb.get_chunk32(coord));
                    let fresh_summary =
                        keep_visual.then(|| ChunkLightSummary::extract(&current, &self.content));
                    (current, fresh_summary)
                } else {
                    let s = if keep_visual {
                        summary.or_else(|| Some(ChunkLightSummary::extract(&data, &self.content)))
                    } else {
                        None
                    };
                    (data, s)
                };

                if keep_visual {
                    self.install_loaded_l0_chunk(
                        coord,
                        auth_data,
                        auth_summary.expect("视觉驻留块必具光照摘要"),
                        events,
                    )
                } else {
                    self.maybe_fold_loaded_uniform_dirty(coord, &auth_data);
                    if !self.vdb_present.contains(&coord) && !self.chunks.contains_key(&coord) {
                        self.l0_supply_chunks.insert(coord, auth_data);
                    }
                    self.wake_waiting_l0_meshes_for_data(coord);
                    false
                }
            }
            WorkerDone::GenFault {
                coord,
                ticket,
                reason,
            } => {
                if self.in_flight_gen.get(&coord) != Some(&ticket) {
                    return false;
                }
                self.in_flight_gen.remove(&coord);
                self.priority_gen.remove(&coord);
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
                let lod = LodCoord::l0(coord);
                if self.is_desired(lod) {
                    self.fault_degraded_visual_revs
                        .insert(coord, self.surface_input_rev(coord));
                    self.deliver_l0_visual_degraded(coord, Arc::clone(&self.empty_geometry), events)
                } else {
                    false
                }
            }
            WorkerDone::Mesh {
                coord,
                ticket,
                input_rev,
                fault_degraded,
                geometry,
            } => {
                let Some(&in_flight) = self.in_flight_mesh.get(&coord) else {
                    return false;
                };
                if in_flight.ticket != ticket {
                    return false;
                }
                self.in_flight_mesh.remove(&coord);

                let need_visual = self.lod_tree.contains_l0(coord);
                let need_physics = self.physics_l0_demand.contains_key(&coord);
                if !need_visual && !need_physics {
                    // 消费者均已释放：不安装槽位或碰撞体，仅当该在途结果仍严格匹配当前权威完整印记时顺带入 LRU 缓存。
                    if !fault_degraded
                        && !self.is_chunk_faulted(coord)
                        && self.neighborhood_faulted_mask(coord) == 0
                        && input_rev == self.surface_input_rev(coord)
                    {
                        let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                        self.mesh_cache
                            .insert_l0(coord, L0GeometryStamp::new(input_rev), geom);
                    }
                    return false;
                }

                if self.is_chunk_faulted(coord) {
                    self.cleanup_faulted_physics_demand(coord);
                    if need_visual {
                        self.fault_degraded_visual_revs
                            .insert(coord, self.surface_input_rev(coord));
                        return self.deliver_l0_visual_degraded(
                            coord,
                            Arc::clone(&self.empty_geometry),
                            events,
                        );
                    }
                    return false;
                }

                let current_rev = self.surface_input_rev(coord);
                let current_fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
                if input_rev != current_rev || fault_degraded != current_fault_degraded {
                    if current_fault_degraded {
                        self.cleanup_faulted_physics_demand(coord);
                    }
                    let still_phys =
                        !current_fault_degraded && self.physics_l0_demand.contains_key(&coord);
                    if need_visual || still_phys {
                        self.schedule_l0_mesh(coord, still_phys);
                    }
                    return false;
                }

                let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                if fault_degraded {
                    // 故障降级视觉绝不进入 l0_geometries、collider 或 mesh_cache。
                    self.cleanup_faulted_physics_demand(coord);
                    if need_visual {
                        self.fault_degraded_visual_revs.insert(coord, current_rev);
                        return self.deliver_l0_visual_degraded(coord, geom, events);
                    }
                    return false;
                }

                let stamp = L0GeometryStamp::new(current_rev);
                self.fault_degraded_visual_revs.remove(&coord);
                self.install_complete_l0_slot(coord, &geom, stamp, need_visual, need_physics);
                if need_visual {
                    self.deliver_l0_visual_event(coord, geom, events)
                } else {
                    false
                }
            }
            WorkerDone::LodMesh {
                coord,
                ticket,
                spec,
                geometry,
                faulted,
            } => {
                let Some(&(in_flight_ticket, in_flight_spec, job_refresh_rev)) =
                    self.in_flight_lod.get(&coord)
                else {
                    return false;
                };
                if in_flight_ticket != ticket || in_flight_spec != spec {
                    return false;
                }
                self.in_flight_lod.remove(&coord);
                let has_faulted = !faulted.is_empty();
                for (fc, reason) in faulted {
                    self.record_faulted_chunk_and_refresh_neighbors(fc, reason);
                }
                let current_refresh_rev = self.lod_overlay.refresh_rev(coord);
                if current_refresh_rev.is_some() && current_refresh_rev != job_refresh_rev {
                    if self.is_desired(coord) && !self.pending_lod.iter().any(|&(_, c)| c == coord)
                    {
                        self.pending_lod
                            .push((world_distance_sq(self.focus_chunk, coord), coord));
                        self.pending_lod
                            .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
                    }
                    return false;
                }
                let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                if !has_faulted {
                    self.mesh_cache.insert(coord, spec, Arc::clone(&geom));
                }
                if !self.is_desired(coord) {
                    if !self.is_delivered(coord) {
                        self.lod_overlay.clear_refresh(coord);
                    }
                    return false;
                }
                if self.lod_tree.transition_spec(coord) != spec {
                    return false;
                }
                self.deliver_lod_mesh(coord, spec, job_refresh_rev, geom, events)
            }
        }
    }

    pub(super) fn drain_ready_worker_results_into_pending(&mut self) {
        let mut pending = std::mem::take(&mut self.pending_events);
        let mut need_transition_flush = false;
        while let Ok(done) = self.done_rx.try_recv() {
            need_transition_flush |= self.handle_done(done, &mut pending);
        }
        if need_transition_flush {
            self.flush_ready_transitions(&mut pending);
        }
        self.pending_events = pending;
    }

    fn enqueue_or_deliver_cached_lod(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        focus_chunk: ChunkCoord,
        events: &mut Vec<WorldEvent>,
    ) {
        if self.is_delivered(lod)
            && self.delivered_lod_specs.get(&lod) == Some(&spec)
            && !self.lod_overlay.has_refresh(lod)
        {
            return;
        }
        if !self.lod_overlay.has_refresh(lod)
            && let Some(geom) = self.mesh_cache.get(lod, spec)
        {
            let _ = self.deliver_lod_mesh(lod, spec, None, geom, events);
        } else if !self.in_flight_lod.contains_key(&lod)
            && !self.pending_lod.iter().any(|&(_, c)| c == lod)
        {
            self.pending_lod
                .push((world_distance_sq(focus_chunk, lod), lod));
        }
    }

    fn deliver_lod_mesh(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        refresh_rev: Option<u64>,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        if self.is_delivered(lod)
            && self.delivered_lod_specs.get(&lod) == Some(&spec)
            && !self.staged_meshes.contains_key(&lod)
        {
            if self.is_desired(lod) {
                self.stale_delivered.remove(&lod);
            }
            self.lod_overlay
                .complete_refresh_if_matches(lod, refresh_rev);
            self.push_mesh_ready_event(lod, geom, events);
            self.unload_stale_descendants(lod, events);
            return false;
        }
        self.staged_meshes.insert(lod, geom);
        self.staged_lod_specs.insert(lod, spec);
        if let Some(rev) = refresh_rev {
            self.staged_lod_refresh_revs.insert(lod, rev);
        } else {
            self.staged_lod_refresh_revs.remove(&lod);
        }
        true
    }

    pub(super) fn deliver_l0_visual_event(
        &mut self,
        coord: ChunkCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        let lod = LodCoord::l0(coord);
        if self.is_delivered(lod) && !self.staged_meshes.contains_key(&lod) {
            if self.is_desired(lod) {
                self.stale_delivered.remove(&lod);
            }
            self.push_mesh_ready_event(lod, geom, events);
            return false;
        }
        if self.find_delivered_ancestor(lod).is_none() {
            let mut blocked = false;
            self.push_leaf_boundary_deps(lod, &mut |_| blocked = true);
            if !blocked {
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                if self.is_desired(lod) {
                    self.stale_delivered.remove(&lod);
                }
                self.insert_delivered(lod);
                self.push_mesh_ready_event(lod, geom, events);
                return false;
            }
        }
        self.staged_meshes.insert(lod, geom);
        self.staged_lod_specs.remove(&lod);
        true
    }

    /// 交付故障块或邻接故障块的降级视觉画面（绝不写入 `l0_geometries`、`collider` 或 `mesh_cache`）。
    pub(super) fn deliver_l0_visual_degraded(
        &mut self,
        coord: ChunkCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        self.deliver_l0_visual_event(coord, geom, events)
    }

    pub(super) fn dispatch_pending(&mut self, events: &mut Vec<WorldEvent>) -> bool {
        let center = self.focus_chunk;
        let mut need_transition_flush = self.sync_storage_faults(events);

        while self.in_flight_gen.len() < self.config.max_in_flight_gen {
            let Some(coord) = self.pop_pending_gen() else {
                break;
            };
            if self.is_chunk_faulted(coord) {
                if !self.faulted_chunks.contains_key(&coord) {
                    need_transition_flush |= self.sync_storage_faults(events);
                }
                self.priority_gen.remove(&coord);
                continue;
            }
            let need_visual = self.view.is_some()
                && (self.lod_tree.contains_l0(coord) || self.hysteresis_l0.contains(&coord));
            let need_supply = self.supply_refcounts.contains_key(&coord);
            if (!need_visual && !need_supply)
                || self.chunks.contains_key(&coord)
                || self.in_flight_gen.contains_key(&coord)
            {
                self.priority_gen.remove(&coord);
                continue;
            }
            if !need_visual && self.has_l0_chunk_data(coord) {
                self.priority_gen.remove(&coord);
                self.wake_waiting_l0_meshes_for_data(coord);
                continue;
            }
            if self.vdb_present.contains(&coord) {
                self.priority_gen.remove(&coord);
                if need_visual {
                    let data = Arc::new(self.vdb.get_chunk32(coord));
                    let summary = ChunkLightSummary::extract(&data, &self.content);
                    need_transition_flush |=
                        self.install_loaded_l0_chunk(coord, data, summary, events);
                } else {
                    self.wake_waiting_l0_meshes_for_data(coord);
                }
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            self.in_flight_gen.insert(coord, ticket);
            let generator = self.generator;
            let storage = self.storage.clone();
            let content = need_visual.then(|| Arc::clone(&self.content));
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                match load_or_generate_chunk(storage.as_deref(), &generator, coord) {
                    Ok(data) => {
                        let summary = content
                            .as_deref()
                            .map(|c| ChunkLightSummary::extract(&data, c));
                        let _ = tx.send(WorkerDone::Gen {
                            coord,
                            ticket,
                            data,
                            summary,
                        });
                    }
                    Err(reason) => {
                        let _ = tx.send(WorkerDone::GenFault {
                            coord,
                            ticket,
                            reason,
                        });
                    }
                }
            });
        }

        let total_mesh_in_flight = self.in_flight_mesh.len() + self.in_flight_lod.len();
        let visual_mesh_slots = self
            .config
            .max_in_flight_mesh
            .saturating_sub(total_mesh_in_flight);
        // 视觉 GPU 打包/安装背压（max_in_flight_mesh == 0）仅暂停纯视觉构网；
        // 活跃物理/交互需求（Walk / Raycast / 手动保活）保底独立构网并发槽位，使物理正确性完全独立于 GPU 交付生命周期。
        const MIN_PHYSICS_MESH_IN_FLIGHT: usize = 2;
        let physics_in_flight = self
            .in_flight_mesh
            .iter()
            .filter(|(coord, meta)| {
                meta.physics_producer || self.physics_l0_demand.contains_key(coord)
            })
            .count();
        let physics_mesh_budget = self
            .config
            .max_in_flight_mesh
            .max(MIN_PHYSICS_MESH_IN_FLIGHT)
            .saturating_sub(physics_in_flight);
        let has_ready_physics = self
            .ready_mesh
            .iter()
            .any(|coord| self.physics_l0_demand.contains_key(coord));
        if (visual_mesh_slots == 0 && (!has_ready_physics || physics_mesh_budget == 0))
            || (self.ready_mesh.is_empty() && self.pending_lod.is_empty())
        {
            return need_transition_flush;
        }

        // L0 优先占槽；若存在待粗化/远景 LOD 队列则为其保底 2 槽，避免大视距移动时远景粗化被 L0 饿死。
        let lod_reserve =
            if self.view.is_some() && !self.pending_lod.is_empty() && visual_mesh_slots >= 4 {
                2
            } else {
                0
            };
        let visual_l0_budget = visual_mesh_slots.saturating_sub(lod_reserve);
        let mut spawned_visual_l0 = 0_usize;
        let mut spawned_physics_l0 = 0_usize;
        if !self.ready_mesh.is_empty()
            && (visual_l0_budget > 0 || (has_ready_physics && physics_mesh_budget > 0))
        {
            let mut ready: Vec<(bool, i128, ChunkCoord)> = self
                .ready_mesh
                .iter()
                .copied()
                .map(|coord| {
                    (
                        self.physics_l0_demand.contains_key(&coord)
                            || self.priority_l0_mesh.contains(&coord),
                        distance_sq(center, coord),
                        coord,
                    )
                })
                .collect();
            ready.sort_unstable_by_key(|&(prio, dist2, _)| (std::cmp::Reverse(prio), dist2));

            let mut short_circuited = 0_usize;
            let mut requeued_gen_for_mesh = false;
            for (_, _, coord) in ready {
                let need_visual = self.lod_tree.contains_l0(coord);
                let need_physics = self.physics_l0_demand.contains_key(&coord);
                if (!need_visual && !need_physics) || self.is_chunk_faulted(coord) {
                    self.cancel_l0_mesh(coord);
                    continue;
                }
                if !need_physics && visual_l0_budget == 0 {
                    continue;
                }
                let fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
                if fault_degraded && !need_visual {
                    self.cleanup_faulted_physics_demand(coord);
                    self.cancel_l0_mesh(coord);
                    continue;
                }

                let input_rev = self.surface_input_rev(coord);
                if !fault_degraded {
                    if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                        self.cancel_l0_mesh(coord);
                        self.fault_degraded_visual_revs.remove(&coord);
                        let prev_visual_same = self.l0_geometries.get(&coord).is_some_and(|s| {
                            s.visual_held && s.stamp == stamp && Arc::ptr_eq(&s.geometry, &geom)
                        });
                        self.install_complete_l0_slot(
                            coord,
                            &geom,
                            stamp,
                            need_visual || prev_visual_same,
                            need_physics,
                        );
                        if need_visual && !prev_visual_same {
                            need_transition_flush |=
                                self.deliver_l0_visual_event(coord, geom, events);
                        }
                        continue;
                    }
                } else if self.fault_degraded_visual_revs.get(&coord) == Some(&input_rev)
                    && (self.delivered[0].contains(&coord)
                        || self.staged_meshes.contains_key(&LodCoord::l0(coord)))
                {
                    self.cancel_l0_mesh(coord);
                    continue;
                }

                if !self.is_ready_to_mesh(coord) {
                    self.ready_mesh.remove(&coord);
                    self.needs_mesh.insert(coord);
                    requeued_gen_for_mesh |= self.ensure_closure_gen_queued(coord, need_physics);
                    continue;
                }

                let slots = self.collect_l0_neighborhood_ready(coord);
                if !fault_degraded && is_guaranteed_empty_l0(&slots) {
                    if short_circuited < MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH {
                        self.cancel_l0_mesh(coord);
                        let empty = Arc::clone(&self.empty_geometry);
                        let stamp = L0GeometryStamp::new(input_rev);
                        self.fault_degraded_visual_revs.remove(&coord);
                        self.install_complete_l0_slot(
                            coord,
                            &empty,
                            stamp,
                            need_visual,
                            need_physics,
                        );
                        if need_visual {
                            need_transition_flush |=
                                self.deliver_l0_visual_event(coord, empty, events);
                        }
                        short_circuited += 1;
                    }
                    continue;
                }
                let can_spawn = if need_physics {
                    spawned_physics_l0 < physics_mesh_budget || spawned_visual_l0 < visual_l0_budget
                } else {
                    spawned_visual_l0 < visual_l0_budget
                };
                if !can_spawn {
                    if !need_physics {
                        break;
                    }
                    continue;
                }
                self.cancel_l0_mesh(coord);
                self.next_ticket += 1;
                let ticket = self.next_ticket;
                self.in_flight_mesh.insert(
                    coord,
                    InFlightL0Mesh {
                        ticket,
                        input_rev,
                        fault_degraded,
                        physics_producer: need_physics,
                    },
                );
                let tx = self.done_tx.clone();
                let empty = Arc::clone(&self.empty_geometry);
                #[cfg(test)]
                let gate = self.mesh_test_hook.as_ref().and_then(|h| h.gate_for(coord));
                #[cfg(test)]
                if let Some(ref g) = gate {
                    g.on_spawned();
                }
                #[cfg(test)]
                let hook = self.mesh_test_hook.clone();
                streamer_pool().spawn(move || {
                    #[cfg(test)]
                    if let Some(ref g) = gate {
                        g.on_enter_and_wait();
                    }
                    let geometry = if is_guaranteed_empty_l0(&slots) {
                        None
                    } else {
                        #[cfg(test)]
                        if let Some(ref h) = hook {
                            h.record_build(coord);
                        }
                        let (_, geom) = build_l0_mesh(coord, &slots, &empty);
                        if geom.is_empty() { None } else { Some(geom) }
                    };
                    let _ = tx.send(WorkerDone::Mesh {
                        coord,
                        ticket,
                        input_rev,
                        fault_degraded,
                        geometry,
                    });
                    #[cfg(test)]
                    if let Some(ref g) = gate {
                        g.on_sent();
                    }
                });
                if need_physics {
                    spawned_physics_l0 += 1;
                }
                if spawned_visual_l0 < visual_l0_budget {
                    spawned_visual_l0 += 1;
                }
            }
            if requeued_gen_for_mesh {
                self.sort_pending_gen();
            }
        }

        if self.view.is_none() {
            return need_transition_flush;
        }

        let lod_slots = visual_mesh_slots.saturating_sub(spawned_visual_l0);
        let mut dispatched_lod = 0_usize;
        while dispatched_lod < lod_slots {
            let Some((_, coord)) = self.pending_lod.pop() else {
                break;
            };
            if !self.is_desired(coord) || self.in_flight_lod.contains_key(&coord) {
                continue;
            }
            let refresh_rev = self.lod_overlay.refresh_rev(coord);
            let force_refresh = refresh_rev.is_some();
            let spec = self.lod_tree.transition_spec(coord);
            let needs_spec_remesh =
                self.is_delivered(coord) && self.delivered_lod_specs.get(&coord) != Some(&spec);
            let has_current_staged = self.staged_meshes.contains_key(&coord)
                && self.staged_lod_specs.get(&coord) == Some(&spec)
                && self.is_staged_lod_content_current(coord);
            if has_current_staged {
                continue;
            }
            if force_refresh {
                self.staged_meshes.remove(&coord);
                self.staged_lod_specs.remove(&coord);
                self.staged_lod_refresh_revs.remove(&coord);
            } else if (self.is_delivered(coord) && !needs_spec_remesh)
                || self.staged_meshes.contains_key(&coord)
            {
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            self.in_flight_lod
                .insert(coord, (ticket, spec, refresh_rev));
            dispatched_lod += 1;
            let generator = self.generator;
            let overlay_job = self
                .lod_overlay
                .prepare_lod_job(coord, self.storage.as_ref());
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                let (geometry, faulted) = GEN_SCRATCH.with(|gen_cell| {
                    MESH_SCRATCH.with(|mesh_cell| {
                        let mut out = SurfaceGeometry::default();
                        let build = |gs: &mut WorldgenScratch, ms: &mut SurfaceScratch| {
                            LodOverlayJob::run_or_procedural(
                                overlay_job,
                                &generator,
                                coord,
                                gs,
                                ms,
                                spec,
                                &mut out,
                            )
                        };
                        let faulted = match (gen_cell.try_borrow_mut(), mesh_cell.try_borrow_mut())
                        {
                            (Ok(mut gs), Ok(mut ms)) => build(&mut gs, &mut ms),
                            _ => build(
                                &mut WorldgenScratch::default(),
                                &mut SurfaceScratch::default(),
                            ),
                        };
                        (out, faulted)
                    })
                });
                let payload = if geometry.is_empty() {
                    None
                } else {
                    Some(Arc::new(geometry))
                };
                let _ = tx.send(WorkerDone::LodMesh {
                    coord,
                    ticket,
                    spec,
                    geometry: payload,
                    faulted,
                });
            });
        }
        need_transition_flush
    }

    #[inline]
    pub(super) fn is_desired(&self, lod: LodCoord) -> bool {
        self.lod_tree.is_desired(lod)
    }

    #[inline]
    pub(super) fn is_delivered(&self, lod: LodCoord) -> bool {
        self.delivered[lod.level as usize].contains(&lod.coord)
    }

    pub(super) fn find_delivered_ancestor(&self, lod: LodCoord) -> Option<LodCoord> {
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            if self.is_delivered(cur) {
                return Some(cur);
            }
        }
        None
    }

    pub(super) fn find_desired_ancestor(&self, lod: LodCoord) -> Option<LodCoord> {
        self.lod_tree
            .find_desired_ancestor(lod, self.config.max_lod)
    }

    pub(super) fn insert_delivered(&mut self, lod: LodCoord) {
        self.delivered[lod.level as usize].insert(lod.coord);
    }

    pub(super) fn remove_delivered(&mut self, lod: LodCoord) -> bool {
        if lod.level > 0 {
            self.delivered_lod_specs.remove(&lod);
            self.delivered_non_empty_lod.remove(&lod);
        }
        self.delivered[lod.level as usize].remove(&lod.coord)
    }

    pub(super) fn enqueue_gen(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        if self.is_chunk_faulted(coord)
            || self.chunks.contains_key(&coord)
            || self.in_flight_gen.contains_key(&coord)
        {
            return false;
        }
        if high_priority {
            self.priority_gen.insert(coord);
        }
        if self.pending_gen_set.insert(coord) {
            let prio = self.priority_gen.contains(&coord);
            self.pending_gen
                .push((prio, distance_sq(self.focus_chunk, coord), coord));
            return true;
        }
        if high_priority {
            for (prio, _, c) in &mut self.pending_gen {
                if *c == coord {
                    if !*prio {
                        *prio = true;
                        return true;
                    }
                    break;
                }
            }
        }
        false
    }

    pub(super) fn sort_pending_gen(&mut self) {
        self.pending_gen
            .sort_unstable_by_key(|&(prio, dist2, _)| (prio, std::cmp::Reverse(dist2)));
    }

    fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        let (_, _, coord) = self.pending_gen.pop()?;
        self.pending_gen_set.remove(&coord);
        Some(coord)
    }

    #[inline]
    fn has_l0_chunk_data(&self, coord: ChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
            || self.vdb_present.contains(&coord)
            || self.l0_supply_chunks.contains_key(&coord)
            || self.clean_uniform_baseline_chunk(coord).is_some()
    }

    fn is_ready_to_mesh(&self, coord: ChunkCoord) -> bool {
        if self.in_flight_mesh.contains_key(&coord) || self.is_chunk_faulted(coord) {
            return false;
        }
        if !self.lod_tree.contains_l0(coord) && !self.physics_l0_demand.contains_key(&coord) {
            return false;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if !self.is_chunk_faulted(nb) && !self.has_l0_chunk_data(nb) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn ensure_closure_gen_queued(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        let mut need_sort = false;
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if !self.is_chunk_faulted(nb) && !self.has_l0_chunk_data(nb) {
                        need_sort |= self.enqueue_gen(nb, high_priority);
                    }
                }
            }
        }
        need_sort
    }

    fn register_l0_closure(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        if self.l0_mesh_closures.insert(coord) {
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if let Some(nb) = coord.offset(dx, dy, dz) {
                            *self.supply_refcounts.entry(nb).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        self.ensure_closure_gen_queued(coord, high_priority)
    }

    fn unregister_l0_closure(&mut self, coord: ChunkCoord) {
        if !self.l0_mesh_closures.remove(&coord) {
            return;
        }
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    let mut release = false;
                    if let Some(rc) = self.supply_refcounts.get_mut(&nb) {
                        *rc = rc.saturating_sub(1);
                        if *rc == 0 {
                            release = true;
                        }
                    }
                    if release {
                        self.supply_refcounts.remove(&nb);
                        self.l0_supply_chunks.remove(&nb);
                        if !self.lod_tree.contains_l0(nb) && !self.hysteresis_l0.contains(&nb) {
                            self.in_flight_gen.remove(&nb);
                            self.priority_gen.remove(&nb);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn schedule_l0_mesh_deferred(
        &mut self,
        coord: ChunkCoord,
        high_priority: bool,
    ) -> bool {
        if self.is_chunk_faulted(coord) || self.in_flight_mesh.contains_key(&coord) {
            return false;
        }
        if high_priority {
            self.priority_l0_mesh.insert(coord);
        }
        let need_sort = self.register_l0_closure(coord, high_priority);
        if self.is_ready_to_mesh(coord) {
            self.needs_mesh.remove(&coord);
            self.ready_mesh.insert(coord);
        } else {
            self.ready_mesh.remove(&coord);
            self.needs_mesh.insert(coord);
        }
        need_sort
    }

    pub(super) fn schedule_l0_mesh(&mut self, coord: ChunkCoord, high_priority: bool) {
        if self.schedule_l0_mesh_deferred(coord, high_priority) {
            self.sort_pending_gen();
        }
    }

    pub(super) fn cancel_l0_mesh(&mut self, coord: ChunkCoord) {
        self.needs_mesh.remove(&coord);
        self.ready_mesh.remove(&coord);
        self.priority_l0_mesh.remove(&coord);
        self.unregister_l0_closure(coord);
    }

    pub(super) fn wake_waiting_l0_meshes_for_data(&mut self, coord: ChunkCoord) {
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let Some(nb) = coord.offset(dx, dy, dz) else {
                        continue;
                    };
                    if self.needs_mesh.contains(&nb) && self.is_ready_to_mesh(nb) {
                        self.needs_mesh.remove(&nb);
                        self.ready_mesh.insert(nb);
                    }
                }
            }
        }
    }

    fn record_faulted_from_storage(&mut self, coord: ChunkCoord) {
        if self.faulted_chunks.contains_key(&coord) {
            return;
        }
        let reason = self
            .storage
            .as_deref()
            .and_then(|s| {
                s.faulted_chunks()
                    .into_iter()
                    .find(|(c, _)| *c == coord)
                    .map(|(_, r)| r)
            })
            .unwrap_or_else(|| "storage chunk fault".to_owned());
        self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
    }

    pub(super) fn install_loaded_l0_chunk(
        &mut self,
        coord: ChunkCoord,
        data: Arc<ChunkData>,
        summary: ChunkLightSummary,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        self.maybe_fold_loaded_uniform_dirty(coord, &data);
        self.insert_chunk(coord, data);
        if self.light.upsert_summary(coord, summary) {
            self.pending_light_dirty.push(coord);
        }
        let mut need_transition_flush = false;
        if self.lod_tree.contains_l0(coord) {
            let fault_degraded = self.neighborhood_faulted_mask(coord) != 0;
            if !fault_degraded {
                let expected = L0GeometryStamp::new(self.surface_input_rev(coord));
                let slot_state = self.l0_geometries.get(&coord).map(|slot| {
                    (
                        slot.visual_held,
                        slot.stamp == expected,
                        Arc::clone(&slot.geometry),
                        slot.stamp,
                    )
                });
                match slot_state {
                    Some((true, true, _, _)) => {}
                    Some((false, true, geom, stamp)) => {
                        self.cancel_l0_mesh(coord);
                        self.in_flight_mesh.remove(&coord);
                        self.fault_degraded_visual_revs.remove(&coord);
                        let phys_held = self.physics_l0_demand.contains_key(&coord);
                        self.install_complete_l0_slot(coord, &geom, stamp, true, phys_held);
                        need_transition_flush |= self.deliver_l0_visual_event(coord, geom, events);
                    }
                    _ => {
                        let in_flight_matches = self.in_flight_mesh.get(&coord).is_some_and(|m| {
                            m.input_rev == expected.input_rev && !m.fault_degraded
                        });
                        if !in_flight_matches {
                            self.in_flight_mesh.remove(&coord);
                            self.schedule_l0_mesh(
                                coord,
                                self.physics_l0_demand.contains_key(&coord),
                            );
                        }
                    }
                }
            } else {
                let current_rev = self.surface_input_rev(coord);
                let already_delivered = self.fault_degraded_visual_revs.get(&coord)
                    == Some(&current_rev)
                    && (self.delivered[0].contains(&coord)
                        || self.staged_meshes.contains_key(&LodCoord::l0(coord)));
                let in_flight_matches = self
                    .in_flight_mesh
                    .get(&coord)
                    .is_some_and(|m| m.input_rev == current_rev && m.fault_degraded);
                if !already_delivered && !in_flight_matches {
                    self.in_flight_mesh.remove(&coord);
                    self.schedule_l0_mesh(coord, false);
                }
            }
        }
        self.wake_waiting_l0_meshes_for_data(coord);
        need_transition_flush
    }

    /// 同步 `WorldStorage` 通过只读冷查询或后台刷盘新登记的故障块进入流式状态机。
    /// 正常健康路径仅做一次无锁原子读比较，零开销。
    fn sync_storage_faults(&mut self, events: &mut Vec<WorldEvent>) -> bool {
        let Some(storage) = self.storage.as_deref() else {
            return false;
        };
        let seq = storage.faulted_seq();
        if seq == self.last_synced_storage_fault_seq {
            return false;
        }
        self.last_synced_storage_fault_seq = seq;
        let newly_faulted: Vec<(ChunkCoord, String)> = storage
            .faulted_chunks()
            .into_iter()
            .filter(|(c, _)| !self.faulted_chunks.contains_key(c))
            .collect();
        if newly_faulted.is_empty() {
            return false;
        }
        let mut need_transition_flush = false;
        for (coord, reason) in newly_faulted {
            self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
            if self.is_desired(LodCoord::l0(coord)) {
                self.fault_degraded_visual_revs
                    .insert(coord, self.surface_input_rev(coord));
                need_transition_flush |= self.deliver_l0_visual_degraded(
                    coord,
                    Arc::clone(&self.empty_geometry),
                    events,
                );
            }
        }
        need_transition_flush
    }

    pub(super) fn sync_storage_faults_into_pending(&mut self) -> bool {
        let mut degraded_events = Vec::new();
        let need_flush = self.sync_storage_faults(&mut degraded_events);
        if !degraded_events.is_empty() {
            self.pending_events.extend(degraded_events);
        }
        need_flush
    }

    pub(super) fn record_faulted_chunk_and_refresh_neighbors(
        &mut self,
        coord: ChunkCoord,
        reason: String,
    ) {
        self.faulted_chunks.insert(coord, reason);
        self.l0_supply_chunks.remove(&coord);
        self.in_flight_gen.remove(&coord);
        self.priority_gen.remove(&coord);
        if self.pending_gen_set.remove(&coord) {
            self.pending_gen.retain(|&(_, _, c)| c != coord);
        }

        let mut affected = Vec::with_capacity(27);
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz) {
                        affected.push(nb);
                    }
                }
            }
        }
        let affected_set: HashSet<ChunkCoord> = affected.iter().copied().collect();
        // 故障邻居导致 3×3×3 受影响邻域表面输入不再完整，必须推进全部受影响邻块版本号并失效 LRU 缓存。
        self.bump_surface_input_revs(affected.iter().copied());
        if !self.pending_events.is_empty() {
            self.pending_events.retain(|ev| {
                !matches!(
                    ev,
                    WorldEvent::MeshReady { coord: lod, .. }
                        if lod.level == 0 && affected_set.contains(&lod.coord)
                )
            });
        }
        self.cleanup_faulted_physics_demand(coord);
        self.cancel_l0_mesh(coord);
        self.in_flight_mesh.remove(&coord);
        self.staged_meshes.remove(&LodCoord::l0(coord));
        self.fault_degraded_visual_revs.remove(&coord);
        self.vdb_cold_retained.remove(&coord);
        if self.vdb_present.remove(&coord) {
            self.vdb
                .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
        }
        if let Some(prev) = self.remove_chunk(coord) {
            drop(prev);
        }
        let mut requeued_gen = false;
        for nb in affected {
            if nb == coord {
                continue;
            }
            // 邻块因缺少故障邻居而不再拥有完整有效碰撞输入，立即清除共享槽、物理保活与碰撞体。
            self.cleanup_faulted_physics_demand(nb);
            self.in_flight_mesh.remove(&nb);
            self.staged_meshes.remove(&LodCoord::l0(nb));
            self.fault_degraded_visual_revs.remove(&nb);
            if self.lod_tree.contains_l0(nb) && !self.is_chunk_faulted(nb) {
                requeued_gen |= self.schedule_l0_mesh_deferred(nb, false);
            } else {
                self.cancel_l0_mesh(nb);
            }
        }
        if requeued_gen {
            self.sort_pending_gen();
        }
        if !self.pending_events.is_empty() {
            let empty_fresh = HashMap::new();
            self.reconcile_pending_mesh_swaps(&affected_set, &empty_fresh, None);
        }
    }

    #[inline]
    pub(super) fn surface_input_rev(&self, coord: ChunkCoord) -> u64 {
        self.surface_input_revs.get(&coord).copied().unwrap_or(0)
    }

    pub(super) fn bump_surface_input_revs(&mut self, coords: impl IntoIterator<Item = ChunkCoord>) {
        for coord in coords {
            let rev = self.next_surface_input_rev;
            self.next_surface_input_rev = self.next_surface_input_rev.wrapping_add(1);
            if self.next_surface_input_rev == 0 {
                self.next_surface_input_rev = 1;
            }
            self.surface_input_revs.insert(coord, rev);
            self.mesh_cache.invalidate(LodCoord::l0(coord));
        }
    }

    pub(super) fn neighborhood_faulted_mask(&self, coord: ChunkCoord) -> u32 {
        let mut mask = self
            .storage
            .as_deref()
            .map_or(0, |s| s.faulted_neighborhood_mask(coord));
        if self.faulted_chunks.is_empty() {
            return mask;
        }
        for slot in 0..27_u32 {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            if let Some(nb) = coord.offset(dx, dy, dz)
                && self.faulted_chunks.contains_key(&nb)
            {
                mask |= 1_u32 << slot;
            }
        }
        mask
    }

    #[inline]
    fn clean_uniform_baseline_chunk(&self, coord: ChunkCoord) -> Option<VoxelSample> {
        if self.active_dirty_l0.contains(&coord)
            || self.persisted_dirty.contains(&coord)
            || self.is_chunk_faulted(coord)
        {
            return None;
        }
        self.generator.classify_chunk_uniform(coord)
    }

    fn collect_l0_neighborhood_ready(&self, coord: ChunkCoord) -> [Option<Arc<ChunkData>>; 27] {
        let faulted_mask = self.neighborhood_faulted_mask(coord);
        std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let nb = coord.offset(dx, dy, dz)?;
            if (faulted_mask & (1_u32 << slot)) != 0 {
                return None;
            }
            if let Some(chunk) = self.chunks.get(&nb) {
                return Some(Arc::clone(chunk));
            }
            if self.vdb_present.contains(&nb) {
                return Some(Arc::new(self.vdb.get_chunk32(nb)));
            }
            if let Some(chunk) = self.l0_supply_chunks.get(&nb) {
                return Some(Arc::clone(chunk));
            }
            self.clean_uniform_baseline_chunk(nb)
                .map(|uni| Arc::new(ChunkData::uniform(uni)))
        })
    }

    pub(super) fn deliver_center_faulted_l0_into_pending(&mut self, coord: ChunkCoord) {
        self.cleanup_faulted_physics_demand(coord);
        self.cancel_l0_mesh(coord);
        self.in_flight_mesh.remove(&coord);
        let lod = LodCoord::l0(coord);
        let visual_active = self.chunks.contains_key(&coord)
            || self.is_desired(lod)
            || self.delivered[0].contains(&coord);
        if !visual_active {
            return;
        }
        let rev = self.surface_input_rev(coord);
        if self.fault_degraded_visual_revs.get(&coord) == Some(&rev)
            && (self.delivered[0].contains(&coord) || self.staged_meshes.contains_key(&lod))
        {
            return;
        }
        self.fault_degraded_visual_revs.insert(coord, rev);
        let mut pending = std::mem::take(&mut self.pending_events);
        if self.deliver_l0_visual_degraded(coord, Arc::clone(&self.empty_geometry), &mut pending) {
            self.flush_ready_transitions(&mut pending);
        }
        self.pending_events = pending;
    }

    fn resolve_l0_chunk_sync(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        if self.is_chunk_faulted(coord) {
            return None;
        }
        if let Some(chunk) = self.chunks.get(&coord) {
            return Some(Arc::clone(chunk));
        }
        if self.vdb_present.contains(&coord) {
            return Some(Arc::new(self.vdb.get_chunk32(coord)));
        }
        if let Some(chunk) = self.l0_supply_chunks.get(&coord) {
            return Some(Arc::clone(chunk));
        }
        if let Some(uni) = self.clean_uniform_baseline_chunk(coord) {
            return Some(Arc::new(ChunkData::uniform(uni)));
        }
        match load_or_generate_chunk(self.storage.as_deref(), &self.generator, coord) {
            Ok(chunk) => Some(chunk),
            Err(reason) => {
                self.record_faulted_chunk_and_refresh_neighbors(coord, reason);
                None
            }
        }
    }

    pub(super) fn collect_l0_neighborhood_sync(
        &mut self,
        coord: ChunkCoord,
    ) -> Option<ReadySyncL0Neighborhood> {
        let center = self.resolve_l0_chunk_sync(coord)?;
        let mut neighbor_faulted = self.neighborhood_faulted_mask(coord) != 0;
        let mut slots: L0NeighborSlots = std::array::from_fn(|_| None);
        slots[13] = Some(center);
        for (slot, slot_entry) in slots.iter_mut().enumerate() {
            if slot == 13 {
                continue;
            }
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let Some(nb) = coord.offset(dx, dy, dz) else {
                continue;
            };
            let was_faulted = self.is_chunk_faulted(nb);
            match self.resolve_l0_chunk_sync(nb) {
                Some(chunk) => {
                    *slot_entry = Some(chunk);
                }
                None => {
                    neighbor_faulted = true;
                    if !was_faulted {
                        self.deliver_center_faulted_l0_into_pending(nb);
                    }
                }
            }
        }
        Some(ReadySyncL0Neighborhood {
            slots,
            neighbor_faulted,
        })
    }

    pub(super) fn insert_chunk(&mut self, coord: ChunkCoord, chunk: Arc<ChunkData>) {
        self.l0_supply_chunks.remove(&coord);
        self.vdb.insert_chunk32(coord, (*chunk).clone());
        self.vdb_present.insert(coord);
        self.vdb_cold_retained.remove(&coord);
        if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
            self.sub_chunk_stats(&prev);
        }
        self.add_chunk_stats(&chunk);
    }

    pub(super) fn sync_resident_chunk_from_vdb(
        &mut self,
        coord: ChunkCoord,
        chunk: Arc<ChunkData>,
    ) {
        self.l0_supply_chunks.remove(&coord);
        self.vdb_present.insert(coord);
        if self.chunks.contains_key(&coord) {
            self.vdb_cold_retained.remove(&coord);
            if let Some(prev) = self.chunks.insert(coord, Arc::clone(&chunk)) {
                self.sub_chunk_stats(&prev);
            }
            self.add_chunk_stats(&chunk);
        } else {
            self.vdb_cold_retained.insert(coord);
        }
    }

    pub(super) fn remove_chunk(&mut self, coord: ChunkCoord) -> Option<Arc<ChunkData>> {
        let prev = self.chunks.remove(&coord)?;
        self.sub_chunk_stats(&prev);
        let keep_in_vdb = !self.is_chunk_faulted(coord)
            && self.active_dirty_l0.contains(&coord)
            && !self
                .storage
                .as_deref()
                .is_some_and(|s| s.is_chunk_persisted_clean(coord));
        if keep_in_vdb {
            self.vdb_cold_retained.insert(coord);
        } else {
            self.vdb_cold_retained.remove(&coord);
            if self.vdb_present.remove(&coord) {
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
        let light_dirty = self.light.remove_chunk(coord);
        self.pending_light_dirty.extend(light_dirty);
        self.pending_events.push(WorldEvent::LightUnloaded(coord));
        Some(prev)
    }

    pub(super) fn evict_persisted_cold_vdb(&mut self) {
        let Some(storage) = self.storage.as_deref() else {
            return;
        };
        if self.vdb_cold_retained.is_empty() {
            return;
        }
        let to_evict: Vec<ChunkCoord> = self
            .vdb_cold_retained
            .iter()
            .copied()
            .filter(|&coord| {
                !self.chunks.contains_key(&coord)
                    && !self.supply_refcounts.contains_key(&coord)
                    && (!self.active_dirty_l0.contains(&coord)
                        || storage.is_chunk_persisted_clean(coord))
            })
            .collect();
        for coord in to_evict {
            self.vdb_cold_retained.remove(&coord);
            if self.vdb_present.remove(&coord) {
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
    }

    fn add_chunk_stats(&mut self, chunk: &ChunkData) {
        self.total_chunk_bytes += chunk.memory_usage().total_bytes();
        if chunk.uniform_value().is_some() {
            self.uniform_chunks += 1;
        } else {
            self.mixed_chunks += 1;
        }
    }

    fn sub_chunk_stats(&mut self, chunk: &ChunkData) {
        self.total_chunk_bytes -= chunk.memory_usage().total_bytes();
        if chunk.uniform_value().is_some() {
            self.uniform_chunks -= 1;
        } else {
            self.mixed_chunks -= 1;
        }
    }
}
