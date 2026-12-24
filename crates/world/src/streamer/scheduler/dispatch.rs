//! 异步任务派发、工作线程回包消化与网格交付。

use std::sync::Arc;

use mesher::{SurfaceGeometry, SurfaceScratch, TransitionSpec};
use voxel::ChunkCoord;

use crate::{
    lighting::ChunkLightSummary,
    lod::LodCoord,
    lod_overlay::LodOverlayJob,
    mesh_cache::L0GeometryStamp,
    streamer::{
        GEN_SCRATCH, InFlightL0Mesh, InFlightLodMesh, MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH,
        MESH_SCRATCH, WorkerDone, WorldEvent, WorldStreamer, build_l0_mesh, distance_sq,
        is_guaranteed_empty_l0, load_or_generate_chunk, streamer_pool,
    },
    worldgen::{TerrainFieldMode, WorldgenScratch},
};

impl WorldStreamer {
    pub(in crate::streamer) fn handle_done(
        &mut self,
        done: WorkerDone,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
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

    pub(in crate::streamer) fn drain_ready_worker_results_into_pending(&mut self) {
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

    #[inline]
    pub(super) fn is_coarse_staged_current(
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
    pub(super) fn is_coarse_in_flight_current(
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

    pub(super) fn enqueue_or_deliver_cached_lod(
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

    pub(super) fn deliver_lod_mesh(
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

    pub(in crate::streamer) fn deliver_l0_visual_event(
        &mut self,
        coord: ChunkCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        self.deliver_l0_visual_event_in_mode(coord, TerrainFieldMode::Full, geom, events)
    }

    pub(in crate::streamer) fn deliver_l0_visual_event_in_mode(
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
    pub(in crate::streamer) fn deliver_l0_visual_degraded(
        &mut self,
        coord: ChunkCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        self.deliver_l0_visual_event(coord, geom, events)
    }

    pub(in crate::streamer) fn dispatch_pending(&mut self, events: &mut Vec<WorldEvent>) -> bool {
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
}
