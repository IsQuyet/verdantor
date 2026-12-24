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
    INTERACTIVE_GEN_LIMIT_THRESHOLD, InFlightL0Mesh, InFlightLodMesh, L0NeighborSlots,
    LIGHT_MICRO_BATCH_SEEDS, MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH, MESH_SCRATCH,
    ReadySyncL0Neighborhood, WorkerDone, WorldEvent, WorldStreamer, build_l0_mesh, distance_sq,
    is_guaranteed_empty_l0, load_or_generate_chunk, same_view_geometry, streamer_pool,
    transition::TransitionAction, within_radius, world_distance_sq,
};
use crate::{
    lighting::{ChunkLightSummary, LightChunkUpdate},
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_overlay::LodOverlayJob,
    lod_tree::{LodContentBounds, LodViewParams, RegionClass},
    mesh_cache::L0GeometryStamp,
    worldgen::{TerrainFieldMode, WorldgenScratch},
};

/// 粗节点 `TransitionSpec` 依赖半径（同层曼哈顿距离 `<= 2`）的全部 25 个偏移量。
const MANHATTAN_2_OFFSETS: [[i64; 3]; 25] = [
    [0, 0, 0],
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
    [-2, 0, 0],
    [2, 0, 0],
    [0, -2, 0],
    [0, 2, 0],
    [0, 0, -2],
    [0, 0, 2],
    [-1, -1, 0],
    [-1, 1, 0],
    [1, -1, 0],
    [1, 1, 0],
    [-1, 0, -1],
    [-1, 0, 1],
    [1, 0, -1],
    [1, 0, 1],
    [0, -1, -1],
    [0, -1, 1],
    [0, 1, -1],
    [0, 1, 1],
];

/// 粗尺度（`L1..=L4`）待构网双队列（消除远景粗化饥饿与 O(N) 线性去重）。
///
/// - `coarsen`：承载解除 `stale_delivered` 细块滞留的粗化替换及其阻滞 `UpdateSpec` 邻块，
///   按 `(level ASC, Reverse(dist2))` 排列，使 `pop()` 优先派发高收益远景粗化（L4 → L3 → L2 → L1）；
/// - `regular`：承载细化、编辑刷新与新进入视窗的远景任务，按 `Reverse(dist2)` 排列保持近景优先；
/// - `set`：O(1) 成员去重索引。
#[derive(Default, Clone)]
pub(super) struct PendingLodQueue {
    coarsen: Vec<(u8, i128, LodCoord)>,
    regular: Vec<(i128, LodCoord)>,
    set: HashSet<LodCoord>,
}

impl PendingLodQueue {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.set.len()
    }

    #[inline]
    pub(super) fn contains(&self, lod: LodCoord) -> bool {
        self.set.contains(&lod)
    }

    pub(super) fn clear(&mut self) {
        self.coarsen.clear();
        self.regular.clear();
        self.set.clear();
    }

    pub(super) fn push_coarsen(&mut self, level: u8, dist2: i128, lod: LodCoord) -> bool {
        if !self.set.insert(lod) {
            return false;
        }
        self.coarsen.push((level, dist2, lod));
        true
    }

    pub(super) fn push_regular(&mut self, dist2: i128, lod: LodCoord) -> bool {
        if !self.set.insert(lod) {
            return false;
        }
        self.regular.push((dist2, lod));
        true
    }

    pub(super) fn remove(&mut self, lod: LodCoord) -> bool {
        if !self.set.remove(&lod) {
            return false;
        }
        if let Some(pos) = self.coarsen.iter().position(|&(_, _, c)| c == lod) {
            self.coarsen.remove(pos);
        } else if let Some(pos) = self.regular.iter().position(|&(_, c)| c == lod) {
            self.regular.remove(pos);
        }
        true
    }

    pub(super) fn pop_fair(&mut self, prefer_coarsen: bool) -> Option<LodCoord> {
        let coord = if prefer_coarsen {
            self.coarsen
                .pop()
                .map(|(_, _, c)| c)
                .or_else(|| self.regular.pop().map(|(_, c)| c))
        } else {
            self.regular
                .pop()
                .map(|(_, c)| c)
                .or_else(|| self.coarsen.pop().map(|(_, _, c)| c))
        }?;
        self.set.remove(&coord);
        Some(coord)
    }

    pub(super) fn sort_coarsen(&mut self) {
        self.coarsen
            .sort_unstable_by_key(|&(lvl, dist2, _)| (lvl, std::cmp::Reverse(dist2)));
    }

    pub(super) fn sort_regular(&mut self) {
        self.regular
            .sort_unstable_by_key(|&(dist2, _)| std::cmp::Reverse(dist2));
    }

    pub(super) fn sort_all(&mut self) {
        self.sort_coarsen();
        self.sort_regular();
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(LodCoord) -> bool) {
        let set = &mut self.set;
        self.coarsen.retain(|&(_, _, lod)| {
            if keep(lod) {
                true
            } else {
                set.remove(&lod);
                false
            }
        });
        self.regular.retain(|&(_, lod)| {
            if keep(lod) {
                true
            } else {
                set.remove(&lod);
                false
            }
        });
    }

    pub(super) fn reclassify_and_sort(
        &mut self,
        mut classify: impl FnMut(LodCoord) -> (Option<u8>, i128),
    ) {
        if self.set.is_empty() {
            return;
        }
        let mut prev_coarsen = std::mem::take(&mut self.coarsen);
        let mut prev_regular = std::mem::take(&mut self.regular);
        for (_, _, lod) in prev_coarsen.drain(..) {
            let (coarsen_lvl, dist2) = classify(lod);
            if let Some(lvl) = coarsen_lvl {
                self.coarsen.push((lvl, dist2, lod));
            } else {
                self.regular.push((dist2, lod));
            }
        }
        for (_, lod) in prev_regular.drain(..) {
            let (coarsen_lvl, dist2) = classify(lod);
            if let Some(lvl) = coarsen_lvl {
                self.coarsen.push((lvl, dist2, lod));
            } else {
                self.regular.push((dist2, lod));
            }
        }
        self.sort_coarsen();
        self.sort_regular();
    }

    #[cfg(test)]
    pub(super) fn coarsen_len(&self) -> usize {
        self.coarsen.len()
    }

    #[cfg(test)]
    pub(super) fn regular_len(&self) -> usize {
        self.regular.len()
    }

    #[cfg(test)]
    pub(super) fn assert_consistent(&self) {
        assert_eq!(
            self.coarsen.len() + self.regular.len(),
            self.set.len(),
            "PendingLodQueue 队列长度与去重集合必须一致"
        );
        let mut seen = HashSet::with_capacity(self.set.len());
        for &(_, _, c) in &self.coarsen {
            assert!(self.set.contains(&c), "coarsen 成员 {c:?} 缺失于 set");
            assert!(seen.insert(c), "PendingLodQueue 存在重复成员 {c:?}");
        }
        for &(_, c) in &self.regular {
            assert!(self.set.contains(&c), "regular 成员 {c:?} 缺失于 set");
            assert!(seen.insert(c), "PendingLodQueue 存在重复成员 {c:?}");
        }
    }
}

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
            seeds.retain(|c| self.chunks.contains_key(c) || self.light.has_column_below(*c));
            if !seeds.is_empty() {
                let changed = self.relight_dirty_chunks(&seeds);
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
        self.pending_light_dirty.retain(|c| {
            (self.chunks.contains_key(c) || self.light.has_column_below(*c)) && seen.insert(*c)
        });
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
                if self.chunks.contains_key(&coord) || self.light.has_column_below(coord) {
                    batch.push(coord);
                }
            }
            if batch.is_empty() {
                break;
            }
            let changed = self.relight_dirty_chunks(&batch);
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

                let is_pruned = self.pruned_visual_l0.contains(&coord)
                    || self.is_l0_deep_interior_pruned(coord);
                let keep_visual = !is_pruned
                    && (self.lod_tree.contains_l0(coord) || self.hysteresis_l0.contains(&coord));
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
                field_mode,
                geometry,
            } => {
                let Some(&in_flight) = self.in_flight_mesh.get(&coord) else {
                    return false;
                };
                if in_flight.ticket != ticket {
                    return false;
                }
                self.in_flight_mesh.remove(&coord);

                if matches!(field_mode, TerrainFieldMode::MacroShell { .. }) {
                    let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                    if !self.is_chunk_faulted(coord)
                        && self.neighborhood_faulted_mask(coord) == 0
                        && !self.lod_overlay.has_dirty_in_l0_neighborhood(coord)
                    {
                        self.mesh_cache
                            .insert_l0_shell(coord, field_mode, Arc::clone(&geom));
                    }
                    let need_visual = self.lod_tree.contains_l0(coord);
                    if !need_visual {
                        return false;
                    }
                    if self.is_l0_deep_interior_pruned(coord) {
                        self.pruned_visual_l0.insert(coord);
                        self.release_visual_full_l0_slot(coord);
                        return self.deliver_l0_visual_event_in_mode(
                            coord,
                            field_mode,
                            Arc::clone(&self.empty_geometry),
                            events,
                        );
                    }
                    if self.use_l0_macro_shell_mesh(coord) {
                        self.release_visual_full_l0_slot(coord);
                        return self
                            .deliver_l0_visual_event_in_mode(coord, field_mode, geom, events);
                    }
                    // 在途期间已切回完整权威域（如进入近身域、出现物理需求或发生编辑），立刻转调度 Full L0 构网。
                    self.schedule_l0_mesh(coord, self.physics_l0_demand.contains_key(&coord));
                    return false;
                }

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
                    if !still_phys
                        && need_visual
                        && (self.is_l0_deep_interior_pruned(coord)
                            || (!current_fault_degraded && self.use_l0_macro_shell_mesh(coord)))
                    {
                        self.reconcile_single_l0_field_mode(coord, events);
                        return true;
                    }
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
                // 在途 Full 回包落地前复核当前有效目标场模式：严禁过时 Full 回包覆盖已切回的 Shell 或深腹剪枝。
                if !need_physics
                    && need_visual
                    && (self.is_l0_deep_interior_pruned(coord)
                        || self.use_l0_macro_shell_mesh(coord))
                {
                    self.mesh_cache.insert_l0(coord, stamp, geom);
                    self.reconcile_single_l0_field_mode(coord, events);
                    return true;
                }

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
                field_mode,
                geometry,
                faulted,
            } => {
                let Some(&in_flight) = self.in_flight_lod.get(&coord) else {
                    return false;
                };
                if in_flight.ticket != ticket
                    || in_flight.spec != spec
                    || in_flight.field_mode != field_mode
                {
                    return false;
                }
                let job_refresh_rev = in_flight.refresh_rev;
                self.in_flight_lod.remove(&coord);
                let has_faulted = !faulted.is_empty();
                for (fc, reason) in faulted {
                    self.record_faulted_chunk_and_refresh_neighbors(fc, reason);
                }
                let current_refresh_rev = self.lod_overlay.refresh_rev(coord);
                if current_refresh_rev.is_some() && current_refresh_rev != job_refresh_rev {
                    if self.is_desired(coord) {
                        self.enqueue_pending_lod(coord, self.focus_chunk, true);
                    }
                    return false;
                }
                let geom = geometry.unwrap_or_else(|| Arc::clone(&self.empty_geometry));
                if !has_faulted {
                    self.mesh_cache
                        .insert_in_mode(coord, spec, field_mode, Arc::clone(&geom));
                }
                if !self.is_desired(coord) {
                    if !self.is_delivered(coord) {
                        self.lod_overlay.clear_refresh(coord);
                    }
                    return false;
                }
                let current_spec = self.lod_tree.transition_spec(coord);
                let current_mode = self.desired_lod_field_mode(coord);
                if current_spec != spec || current_mode != field_mode {
                    if !self.is_coarse_staged_current(coord, current_spec, current_mode)
                        && (!self.is_delivered(coord)
                            || self.delivered_lod_specs.get(&coord) != Some(&current_spec)
                            || self.delivered_lod_modes.get(&coord) != Some(&current_mode)
                            || self.lod_overlay.has_refresh(coord))
                    {
                        self.enqueue_pending_lod(coord, self.focus_chunk, true);
                    }
                    return false;
                }
                self.deliver_lod_mesh(coord, spec, field_mode, job_refresh_rev, geom, events)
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

    /// 沿真实换挡依赖图（`push_action_dependencies`）从所有待交付粗化根节点前向传播粗化优先级，
    /// 覆盖直接粗化节点与多跳传递 `UpdateSpec`/`Refine` 粗尺度依赖，消除持续近景积压下的整批粗化饿死。
    pub(super) fn refresh_coarsening_priorities(&mut self) {
        self.coarsening_priorities.clear();
        self.coarsening_priorities_dirty = false;
        if self.stale_ancestor_counts.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            self.coarsening_priority_rebuilds += 1;
        }
        let mut best_act: HashMap<TransitionAction, u8> = HashMap::new();
        let mut queue: Vec<(TransitionAction, u8)> = Vec::new();
        for &anc in self.stale_ancestor_counts.keys() {
            if anc.level > 0 && self.is_desired(anc) && !self.is_delivered(anc) {
                let root = TransitionAction::Deliver(anc);
                let prio = anc.level;
                if prio > best_act.get(&root).copied().unwrap_or(0) {
                    best_act.insert(root, prio);
                    queue.push((root, prio));
                }
            }
        }
        let mut priorities: HashMap<LodCoord, u8> = HashMap::new();
        while let Some((act, prio)) = queue.pop() {
            if best_act.get(&act).copied().unwrap_or(0) > prio {
                continue;
            }
            match act {
                TransitionAction::Deliver(lod) | TransitionAction::UpdateSpec(lod) => {
                    if lod.level > 0 {
                        priorities
                            .entry(lod)
                            .and_modify(|p| *p = (*p).max(prio))
                            .or_insert(prio);
                    }
                }
                TransitionAction::Refine(anc) => {
                    self.for_each_desired_leaf(anc, &mut |leaf| {
                        if leaf.level > 0 && !self.is_delivered(leaf) {
                            priorities
                                .entry(leaf)
                                .and_modify(|p| *p = (*p).max(prio))
                                .or_insert(prio);
                        }
                    });
                }
            }
            self.push_action_dependencies(act, &mut |dep| {
                if prio > best_act.get(&dep).copied().unwrap_or(0) {
                    best_act.insert(dep, prio);
                    queue.push((dep, prio));
                }
            });
        }
        self.coarsening_priorities = priorities;
    }

    #[inline]
    fn refresh_coarsening_priorities_if_dirty(&mut self) {
        if self.coarsening_priorities_dirty {
            self.refresh_coarsening_priorities();
        }
    }

    /// 判定粗节点 `lod` 当前是否服务于远景粗化（直接覆盖 `stale_delivered` 细块，或沿真实换挡依赖图
    /// 被粗化节点传递依赖的 `UpdateSpec`/`Refine` 粗尺度节点），若是则返回对应最高粗化层级。
    pub(super) fn coarsening_priority_level(&self, lod: LodCoord) -> Option<u8> {
        if lod.level == 0 {
            return None;
        }
        if self.stale_ancestor_count(lod) > 0 {
            return Some(lod.level);
        }
        self.coarsening_priorities.get(&lod).copied()
    }

    pub(super) fn enqueue_pending_lod(
        &mut self,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
        sort_immediately: bool,
    ) {
        if self.pending_lod.contains(lod) {
            return;
        }
        let dist2 = world_distance_sq(focus_chunk, lod);
        if !sort_immediately {
            // 批量入队路径仅做去重入队，绝不在循环内抢先清脏并重建整张粗化依赖图；
            // 统一由批末 `reclassify_and_sort_pending_lod` 或 `dispatch_pending` 按脏标单次传播分类。
            if let Some(lvl) = self.coarsening_priority_level(lod) {
                self.pending_lod.push_coarsen(lvl, dist2, lod);
            } else {
                self.pending_lod.push_regular(dist2, lod);
            }
            return;
        }
        if self.coarsening_priorities_dirty {
            self.pending_lod.push_regular(dist2, lod);
            self.reclassify_and_sort_pending_lod(focus_chunk);
            return;
        }
        if let Some(lvl) = self.coarsening_priority_level(lod) {
            if self.pending_lod.push_coarsen(lvl, dist2, lod) {
                self.pending_lod.sort_coarsen();
            }
        } else if self.pending_lod.push_regular(dist2, lod) {
            self.pending_lod.sort_regular();
        }
    }

    pub(super) fn reclassify_and_sort_pending_lod(&mut self, focus_chunk: ChunkCoord) {
        self.refresh_coarsening_priorities_if_dirty();
        if self.pending_lod.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending_lod);
        pending.reclassify_and_sort(|lod| {
            (
                self.coarsening_priority_level(lod),
                world_distance_sq(focus_chunk, lod),
            )
        });
        self.pending_lod = pending;
    }

    pub(super) fn reconcile_single_l0_field_mode(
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

    #[inline]
    fn is_coarse_staged_current(
        &self,
        lod: LodCoord,
        spec: TransitionSpec,
        field_mode: TerrainFieldMode,
    ) -> bool {
        self.staged_meshes.contains_key(&lod)
            && self.staged_lod_specs.get(&lod) == Some(&spec)
            && self.staged_lod_modes.get(&lod) == Some(&field_mode)
            && self.is_staged_lod_content_current(lod)
    }

    #[inline]
    fn is_coarse_in_flight_current(
        &self,
        lod: LodCoord,
        spec: TransitionSpec,
        field_mode: TerrainFieldMode,
    ) -> bool {
        self.in_flight_lod.get(&lod).is_some_and(|meta| {
            meta.spec == spec
                && meta.field_mode == field_mode
                && meta.refresh_rev == self.lod_overlay.refresh_rev(lod)
        })
    }

    fn enqueue_or_deliver_cached_lod(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        focus_chunk: ChunkCoord,
        events: &mut Vec<WorldEvent>,
    ) {
        let field_mode = self.desired_lod_field_mode(lod);
        if self.is_delivered(lod)
            && self.delivered_lod_specs.get(&lod) == Some(&spec)
            && self.delivered_lod_modes.get(&lod) == Some(&field_mode)
            && !self.lod_overlay.has_refresh(lod)
        {
            return;
        }
        if !self.lod_overlay.has_refresh(lod)
            && let Some(geom) = self.mesh_cache.get_in_mode(lod, spec, field_mode)
        {
            let _ = self.deliver_lod_mesh(lod, spec, field_mode, None, geom, events);
        } else if !self.in_flight_lod.contains_key(&lod) {
            self.enqueue_pending_lod(lod, focus_chunk, false);
        }
    }

    fn deliver_lod_mesh(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        field_mode: TerrainFieldMode,
        refresh_rev: Option<u64>,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        if self.is_delivered(lod)
            && self.delivered_lod_specs.get(&lod) == Some(&spec)
            && !self.staged_meshes.contains_key(&lod)
        {
            if self.is_desired(lod) {
                self.remove_stale_delivered(lod);
            }
            self.delivered_lod_modes.insert(lod, field_mode);
            self.lod_overlay
                .complete_refresh_if_matches(lod, refresh_rev);
            self.push_mesh_ready_event(lod, geom, events);
            self.unload_stale_descendants(lod, events);
            self.on_lod_refresh_completed(lod);
            return false;
        }
        self.stage_lod_mesh_in_mode(lod, spec, field_mode, refresh_rev, geom);
        true
    }

    pub(super) fn deliver_l0_visual_event(
        &mut self,
        coord: ChunkCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        self.deliver_l0_visual_event_in_mode(coord, TerrainFieldMode::Full, geom, events)
    }

    pub(super) fn deliver_l0_visual_event_in_mode(
        &mut self,
        coord: ChunkCoord,
        field_mode: TerrainFieldMode,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        let lod = LodCoord::l0(coord);
        if self.is_delivered(lod) && !self.staged_meshes.contains_key(&lod) {
            if self.is_desired(lod) {
                self.remove_stale_delivered(lod);
            }
            self.delivered_lod_modes.insert(lod, field_mode);
            self.push_mesh_ready_event(lod, geom, events);
            return false;
        }
        if self.find_delivered_ancestor(lod).is_none() {
            let mut blocked = false;
            self.push_leaf_boundary_deps(lod, &mut |_| blocked = true);
            if !blocked {
                self.staged_meshes.remove(&lod);
                self.staged_lod_specs.remove(&lod);
                self.staged_lod_modes.remove(&lod);
                if self.is_desired(lod) {
                    self.remove_stale_delivered(lod);
                }
                self.insert_delivered(lod);
                self.delivered_lod_modes.insert(lod, field_mode);
                self.push_mesh_ready_event(lod, geom, events);
                return false;
            }
        }
        self.stage_l0_mesh_in_mode(lod, field_mode, geom);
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
            let is_pruned =
                self.pruned_visual_l0.contains(&coord) || self.is_l0_deep_interior_pruned(coord);
            let need_visual = self.view.is_some()
                && !is_pruned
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

        // L0 优先占槽；按总并发配额与当前 `in_flight_lod` 差额为待构网 LOD 保底并发槽位，
        // 避免交互稳态每帧仅释放 1–3 槽时粗尺度/远景粗化队列被 L0 持续饿死。
        let target_lod_in_flight = if self.view.is_some() && !self.pending_lod.is_empty() {
            if self.config.max_in_flight_mesh >= 4 {
                (self.config.max_in_flight_mesh / 3).max(2)
            } else if self.config.max_in_flight_mesh >= 2 {
                1
            } else {
                0
            }
        } else {
            0
        };
        let lod_reserve = target_lod_in_flight
            .saturating_sub(self.in_flight_lod.len())
            .min(visual_mesh_slots);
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
                if !need_physics && self.is_l0_deep_interior_pruned(coord) {
                    self.cancel_l0_mesh(coord);
                    self.pruned_visual_l0.insert(coord);
                    self.release_visual_full_l0_slot(coord);
                    need_transition_flush |= self.deliver_l0_visual_event_in_mode(
                        coord,
                        TerrainFieldMode::default_macro_shell(),
                        Arc::clone(&self.empty_geometry),
                        events,
                    );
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

                // 远景未编辑且含被封死深腹洞穴的 L0 区块直接走 MacroShell 表壳视觉构网（无需 3×3×3 供给闭包，绝不唤醒 cy=-2 废块）。
                if !need_physics && !fault_degraded && self.use_l0_macro_shell_mesh(coord) {
                    let shell_mode = TerrainFieldMode::default_macro_shell();
                    if let Some(geom) = self.mesh_cache.get_l0_shell(coord, shell_mode) {
                        self.cancel_l0_mesh(coord);
                        self.release_visual_full_l0_slot(coord);
                        need_transition_flush |=
                            self.deliver_l0_visual_event_in_mode(coord, shell_mode, geom, events);
                        continue;
                    }
                    if spawned_visual_l0 >= visual_l0_budget {
                        break;
                    }
                    self.cancel_l0_mesh(coord);
                    self.next_ticket += 1;
                    let ticket = self.next_ticket;
                    let input_rev = self.surface_input_rev(coord);
                    self.in_flight_mesh.insert(
                        coord,
                        InFlightL0Mesh {
                            ticket,
                            input_rev,
                            fault_degraded: false,
                            field_mode: shell_mode,
                            physics_producer: false,
                        },
                    );
                    let generator = self.generator;
                    let tx = self.done_tx.clone();
                    streamer_pool().spawn(move || {
                        let out = GEN_SCRATCH.with(|gen_cell| {
                            MESH_SCRATCH.with(|mesh_cell| {
                                let mut out = SurfaceGeometry::default();
                                let mut build =
                                    |gs: &mut WorldgenScratch, ms: &mut SurfaceScratch| {
                                        generator.generate_lod_mesh_in_mode_into(
                                            LodCoord::l0(coord),
                                            shell_mode,
                                            gs,
                                            ms,
                                            TransitionSpec::NONE,
                                            &mut out,
                                        );
                                    };
                                match (gen_cell.try_borrow_mut(), mesh_cell.try_borrow_mut()) {
                                    (Ok(mut gs), Ok(mut ms)) => build(&mut gs, &mut ms),
                                    _ => build(
                                        &mut WorldgenScratch::default(),
                                        &mut SurfaceScratch::default(),
                                    ),
                                }
                                out
                            })
                        });
                        let geometry = if out.is_empty() {
                            None
                        } else {
                            Some(Arc::new(out))
                        };
                        let _ = tx.send(WorkerDone::Mesh {
                            coord,
                            ticket,
                            input_rev,
                            fault_degraded: false,
                            field_mode: shell_mode,
                            geometry,
                        });
                    });
                    spawned_visual_l0 += 1;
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
                        field_mode: TerrainFieldMode::Full,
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
                        field_mode: TerrainFieldMode::Full,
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
        if lod_slots > 0 && self.coarsening_priorities_dirty && !self.pending_lod.is_empty() {
            self.reclassify_and_sort_pending_lod(center);
        }
        let mut in_flight_coarsen = self
            .in_flight_lod
            .values()
            .filter(|meta| meta.is_coarsening)
            .count();
        let mut in_flight_regular = self.in_flight_lod.len().saturating_sub(in_flight_coarsen);
        let mut dispatched_lod = 0_usize;
        while dispatched_lod < lod_slots {
            let prefer_coarsen = if in_flight_coarsen != in_flight_regular {
                in_flight_coarsen < in_flight_regular
            } else {
                self.next_lod_prefer_coarsen
            };
            let Some(coord) = self.pending_lod.pop_fair(prefer_coarsen) else {
                break;
            };
            if !self.is_desired(coord) || self.in_flight_lod.contains_key(&coord) {
                continue;
            }
            let refresh_rev = self.lod_overlay.refresh_rev(coord);
            let force_refresh = refresh_rev.is_some();
            let spec = self.lod_tree.transition_spec(coord);
            let field_mode = self.desired_lod_field_mode(coord);
            let needs_spec_remesh =
                self.is_delivered(coord) && self.delivered_lod_specs.get(&coord) != Some(&spec);
            let needs_mode_remesh = self.is_delivered(coord)
                && self.delivered_lod_modes.get(&coord) != Some(&field_mode);
            let has_current_staged = self.staged_meshes.contains_key(&coord)
                && self.staged_lod_specs.get(&coord) == Some(&spec)
                && self.staged_lod_modes.get(&coord) == Some(&field_mode)
                && self.is_staged_lod_content_current(coord);
            if has_current_staged {
                continue;
            }
            if force_refresh {
                self.staged_meshes.remove(&coord);
                self.staged_lod_specs.remove(&coord);
                self.staged_lod_modes.remove(&coord);
                self.staged_lod_refresh_revs.remove(&coord);
            } else if (self.is_delivered(coord) && !needs_spec_remesh && !needs_mode_remesh)
                || self.staged_meshes.contains_key(&coord)
            {
                continue;
            }
            if !force_refresh
                && !self.lod_overlay.has_dirty_in_node(coord)
                && !self
                    .generator
                    .classify_lod_node_in_mode(coord, field_mode)
                    .may_have_surface()
            {
                need_transition_flush |= self.deliver_lod_mesh(
                    coord,
                    spec,
                    field_mode,
                    refresh_rev,
                    Arc::clone(&self.empty_geometry),
                    events,
                );
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            let is_coarsening = self.coarsening_priority_level(coord).is_some();
            self.in_flight_lod.insert(
                coord,
                InFlightLodMesh {
                    ticket,
                    spec,
                    field_mode,
                    refresh_rev,
                    is_coarsening,
                },
            );
            if is_coarsening {
                in_flight_coarsen += 1;
            } else {
                in_flight_regular += 1;
            }
            self.next_lod_prefer_coarsen = !is_coarsening;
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
                            LodOverlayJob::run_or_procedural_in_mode(
                                overlay_job,
                                &generator,
                                coord,
                                field_mode,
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
                    field_mode,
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
        if self.delivered[lod.level as usize].insert(lod.coord) {
            self.on_lod_delivered(lod);
        }
    }

    pub(super) fn remove_delivered(&mut self, lod: LodCoord) -> bool {
        self.delivered_lod_modes.remove(&lod);
        if lod.level > 0 {
            self.delivered_lod_specs.remove(&lod);
            self.delivered_non_empty_lod.remove(&lod);
            if self.pending_spec_updates.remove(&lod) {
                self.coarsening_priorities_dirty = true;
            }
            self.empty_stale_refine_candidates.remove(&lod);
        } else {
            self.delivered_non_empty_l0_shell.remove(&lod.coord);
        }
        let removed = self.delivered[lod.level as usize].remove(&lod.coord);
        if removed {
            self.on_lod_unloaded(lod);
        }
        removed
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
            if !self.physics_l0_demand.contains_key(&coord) {
                if self.is_l0_deep_interior_pruned(coord) {
                    return false;
                }
                if self.use_l0_macro_shell_mesh(coord) {
                    let lod = LodCoord::l0(coord);
                    let shell_mode = TerrainFieldMode::default_macro_shell();
                    let already_shell = (self.delivered[0].contains(&coord)
                        && self.delivered_lod_modes.get(&lod) == Some(&shell_mode))
                        || (self.staged_meshes.contains_key(&lod)
                            && self.staged_lod_modes.get(&lod) == Some(&shell_mode));
                    if !already_shell {
                        if let Some(geom) = self.mesh_cache.get_l0_shell(coord, shell_mode) {
                            self.cancel_l0_mesh(coord);
                            self.in_flight_mesh.remove(&coord);
                            self.release_visual_full_l0_slot(coord);
                            need_transition_flush |= self
                                .deliver_l0_visual_event_in_mode(coord, shell_mode, geom, events);
                        } else if !self
                            .in_flight_mesh
                            .get(&coord)
                            .is_some_and(|m| m.field_mode == shell_mode)
                        {
                            self.in_flight_mesh.remove(&coord);
                            self.needs_mesh.remove(&coord);
                            self.ready_mesh.insert(coord);
                        }
                    }
                    self.wake_waiting_l0_meshes_for_data(coord);
                    return need_transition_flush;
                }
            }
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
        self.staged_lod_modes.remove(&LodCoord::l0(coord));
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
            self.staged_lod_modes.remove(&LodCoord::l0(nb));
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
        self.wake_lod(LodCoord::l0(coord));
        self.mark_all_transitions_dirty();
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
            self.mark_staged_l0_invalidated(coord);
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
        let mut emitted = Vec::new();
        let prev = self.remove_chunk_into(coord, &mut emitted);
        self.pending_events.extend(emitted);
        prev
    }

    pub(super) fn remove_chunk_into(
        &mut self,
        coord: ChunkCoord,
        events: &mut Vec<WorldEvent>,
    ) -> Option<Arc<ChunkData>> {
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
            // 仍属于已持久化脏块且即将从 VDB 淘汰前，预存 32 字节天光列遮挡摘要，避免同步编辑热路径回盘 load_chunk。
            if !self.is_chunk_faulted(coord) && self.active_dirty_l0.contains(&coord) {
                self.dirty_sky_col_blocked
                    .entry(coord)
                    .or_insert_with(|| ChunkLightSummary::extract_col_blocked(&prev));
            }
            self.vdb_cold_retained.remove(&coord);
            if self.vdb_present.remove(&coord) {
                self.vdb
                    .insert_chunk32(coord, ChunkData::uniform(VoxelSample::AIR));
            }
        }
        let light_dirty = self.light.remove_chunk(coord);
        self.pending_light_dirty.extend(light_dirty);
        events.push(WorldEvent::LightUnloaded(coord));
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
                if self.active_dirty_l0.contains(&coord)
                    && !self.dirty_sky_col_blocked.contains_key(&coord)
                    && let Some(origin) = coord.origin_voxel()
                {
                    let mask = match self
                        .vdb
                        .query_region_summary(origin, voxel::CHUNK_EDGE.into())
                        .state
                    {
                        voxel::RegionState::Empty => [0; 4],
                        voxel::RegionState::Solid(sample) => {
                            if sample.block.0 != 0 || sample.natural.is_inside() {
                                [u64::MAX; 4]
                            } else {
                                [0; 4]
                            }
                        }
                        voxel::RegionState::Mixed => {
                            let data = self.vdb.get_chunk32(coord);
                            ChunkLightSummary::extract_col_blocked(&data)
                        }
                    };
                    self.dirty_sky_col_blocked.insert(coord, mask);
                }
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
