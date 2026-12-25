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
        MESH_SCRATCH, WorkerDone, WorldEvent, WorldStreamer, build_l0_mesh,
        delivery_key::{DeliveredNode, DeliveryKey, EventSink, PendingSwapMerge},
        distance_sq, is_guaranteed_empty_l0, load_or_generate_chunk, streamer_pool,
    },
    worldgen::{TerrainFieldMode, WorldgenScratch},
};

impl WorldStreamer {
    pub(in crate::streamer) fn handle_done(
        &mut self,
        done: WorkerDone,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        self.handle_done_into(done, &mut EventSink::External(events))
    }

    pub(in crate::streamer) fn handle_done_into(
        &mut self,
        done: WorkerDone,
        sink: &mut EventSink<'_>,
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

                let is_pruned = self
                    .desired_delivery_key(LodCoord::l0(coord))
                    .is_l0_pruned();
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
                        sink,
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
                    self.deliver_l0_visual_degraded(coord, Arc::clone(&self.empty_geometry), sink)
                } else {
                    false
                }
            }
            WorkerDone::Mesh {
                coord,
                ticket,
                key,
                geometry,
            } => {
                let Some(&in_flight) = self.in_flight_mesh.get(&coord) else {
                    return false;
                };
                if in_flight.ticket != ticket || in_flight.key != key {
                    return false;
                }
                self.in_flight_mesh.remove(&coord);

                if let DeliveryKey::L0MacroShell { field_mode } = key {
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
                    let target = self.desired_delivery_key(LodCoord::l0(coord));
                    if matches!(target, DeliveryKey::L0Pruned { .. }) {
                        self.release_visual_full_l0_slot(coord);
                        return self.deliver_l0_visual_event_with_key(
                            coord,
                            target,
                            Arc::clone(&self.empty_geometry),
                            sink,
                        );
                    }
                    if key.satisfies(target) {
                        self.release_visual_full_l0_slot(coord);
                        return self.deliver_l0_visual_event_with_key(coord, key, geom, sink);
                    }
                    // 在途期间已切回完整权威域（如进入近身域、出现物理需求或发生编辑），立刻转调度 Full L0 构网。
                    self.schedule_l0_mesh(coord, self.physics_l0_demand.contains_key(&coord));
                    return false;
                }

                let (input_rev, fault_degraded) = match key {
                    DeliveryKey::L0Full { input_rev } => (input_rev, false),
                    DeliveryKey::L0FaultDegraded { input_rev } => (input_rev, true),
                    _ => unreachable!(
                        "WorkerDone::Mesh 非 MacroShell 变体必为 L0Full 或 L0FaultDegraded"
                    ),
                };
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
                        return self.deliver_l0_visual_degraded(
                            coord,
                            Arc::clone(&self.empty_geometry),
                            sink,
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
                        self.reconcile_single_l0_field_mode(coord, sink);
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
                        return self.deliver_l0_visual_degraded(coord, geom, sink);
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
                    self.reconcile_single_l0_field_mode(coord, sink);
                    return true;
                }

                self.install_complete_l0_slot(coord, &geom, stamp, need_visual, need_physics);
                if need_visual {
                    self.deliver_l0_visual_event_with_key(
                        coord,
                        DeliveryKey::L0Full {
                            input_rev: current_rev,
                        },
                        geom,
                        sink,
                    )
                } else {
                    false
                }
            }
            WorkerDone::LodMesh {
                coord,
                ticket,
                key,
                geometry,
                faulted,
            } => {
                let Some(&in_flight) = self.in_flight_lod.get(&coord) else {
                    return false;
                };
                if in_flight.ticket != ticket || in_flight.key != key {
                    return false;
                }
                let DeliveryKey::Coarse {
                    field_mode,
                    spec,
                    content_rev: job_content_rev,
                } = key
                else {
                    unreachable!("WorkerDone::LodMesh 必携带 DeliveryKey::Coarse");
                };
                self.in_flight_lod.remove(&coord);
                let has_faulted = !faulted.is_empty();
                for (fc, reason) in faulted {
                    self.record_faulted_chunk_and_refresh_neighbors(fc, reason);
                }
                if job_content_rev != self.lod_overlay.content_rev(coord) {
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
                    if !self.is_delivered(coord) && !self.is_in_pending_swap_rollback(coord) {
                        self.lod_overlay.clear_refresh(coord);
                    }
                    return false;
                }
                let target = self.desired_delivery_key(coord);
                if !key.satisfies(target) {
                    if !self.is_staged_key_current(coord) && !self.is_delivered_key_current(coord) {
                        self.enqueue_pending_lod(coord, self.focus_chunk, true);
                    }
                    return false;
                }
                self.deliver_lod_mesh(coord, key, geom, sink)
            }
        }
    }

    pub(in crate::streamer) fn drain_ready_worker_results_into_pending(&mut self) {
        let mut emitted = Vec::new();
        let mut need_transition_flush = false;
        while let Ok(done) = self.done_rx.try_recv() {
            need_transition_flush |=
                self.handle_done_into(done, &mut EventSink::Pending(&mut emitted));
            self.push_pending_events(&mut emitted);
        }
        if need_transition_flush {
            self.flush_ready_transitions_into(&mut EventSink::Pending(&mut emitted));
            self.push_pending_events(&mut emitted);
        }
    }

    pub(super) fn enqueue_or_deliver_cached_lod(
        &mut self,
        lod: LodCoord,
        target: DeliveryKey,
        focus_chunk: ChunkCoord,
        sink: &mut EventSink<'_>,
    ) {
        if self.is_delivered_key_current(lod) {
            return;
        }
        let DeliveryKey::Coarse {
            field_mode, spec, ..
        } = target
        else {
            unreachable!("enqueue_or_deliver_cached_lod 仅用于粗节点");
        };
        if !self.lod_overlay.has_refresh(lod)
            && let Some(geom) = self.mesh_cache.get_in_mode(lod, spec, field_mode)
        {
            let _ = self.deliver_lod_mesh(lod, target, geom, sink);
        } else if !self.in_flight_lod.contains_key(&lod) {
            self.enqueue_pending_lod(lod, focus_chunk, false);
        }
    }

    /// 对无需跨邻块栅栏的节点执行原位直接交付，统一同步 `delivered`、刷新完成标记与事件发射。
    ///
    /// 若粗节点当前正作为同规格安装成员滞留在尚未出屏的待发 `MeshSwap` 中，则直接原地并回该
    /// `MeshSwap` 而不发出脱离原子换挡栅栏的独立 `MeshReady`。
    pub(in crate::streamer) fn commit_direct_delivery(
        &mut self,
        lod: LodCoord,
        key: DeliveryKey,
        geom: Arc<SurfaceGeometry>,
        sink: &mut EventSink<'_>,
    ) {
        let consumed_refresh = (lod.level > 0)
            .then(|| self.lod_overlay.refresh_state(lod))
            .flatten();
        let merge =
            self.try_update_pending_mesh_swap_install(lod, key, &geom, consumed_refresh, sink);
        if merge == PendingSwapMerge::SupersededByNewer {
            return;
        }
        if self.is_desired(lod) {
            self.remove_stale_delivered(lod);
        }
        self.upsert_delivered(lod, DeliveredNode::new(key, !geom.is_empty()));
        if lod.level > 0
            && let Some(content_rev) = key.coarse_content_rev()
        {
            self.lod_overlay
                .complete_refresh_if_matches(lod, content_rev);
        }
        if merge == PendingSwapMerge::NotInPendingSwap {
            self.push_mesh_ready_event(lod, geom, sink);
        }
        if lod.level > 0 {
            self.unload_stale_descendants(lod, sink);
            self.on_lod_refresh_completed(lod);
        }
    }

    pub(super) fn deliver_lod_mesh(
        &mut self,
        lod: LodCoord,
        key: DeliveryKey,
        geom: Arc<SurfaceGeometry>,
        sink: &mut EventSink<'_>,
    ) -> bool {
        if self.is_delivered(lod)
            && self.delivered_spec(lod) == key.coarse_spec()
            && !self.staged_meshes.contains_key(&lod)
        {
            self.commit_direct_delivery(lod, key, geom, sink);
            return false;
        }
        self.stage_node(lod, key, geom);
        true
    }

    pub(in crate::streamer) fn deliver_l0_visual_event_with_key(
        &mut self,
        coord: ChunkCoord,
        key: DeliveryKey,
        geom: Arc<SurfaceGeometry>,
        sink: &mut EventSink<'_>,
    ) -> bool {
        let lod = LodCoord::l0(coord);
        if self.is_delivered(lod) && !self.staged_meshes.contains_key(&lod) {
            self.commit_direct_delivery(lod, key, geom, sink);
            return false;
        }
        if self.find_delivered_ancestor(lod).is_none() {
            let mut blocked = false;
            self.push_leaf_boundary_deps(lod, &mut |_| blocked = true);
            if !blocked {
                self.staged_meshes.remove(&lod);
                self.commit_direct_delivery(lod, key, geom, sink);
                return false;
            }
        }
        self.stage_node(lod, key, geom);
        true
    }

    /// 交付故障块或邻接故障块的降级视觉画面（绝不写入 `l0_geometries`、`collider` 或 `mesh_cache`）。
    pub(in crate::streamer) fn deliver_l0_visual_degraded(
        &mut self,
        coord: ChunkCoord,
        geom: Arc<SurfaceGeometry>,
        sink: &mut EventSink<'_>,
    ) -> bool {
        let key = DeliveryKey::L0FaultDegraded {
            input_rev: self.surface_input_rev(coord),
        };
        self.deliver_l0_visual_event_with_key(coord, key, geom, sink)
    }

    pub(in crate::streamer) fn dispatch_pending(&mut self, events: &mut Vec<WorldEvent>) -> bool {
        self.dispatch_pending_into(&mut EventSink::External(events))
    }

    pub(in crate::streamer) fn dispatch_pending_into(&mut self, sink: &mut EventSink<'_>) -> bool {
        let center = self.focus_chunk;
        let mut need_transition_flush = self.sync_storage_faults(sink);

        while self.in_flight_gen.len() < self.config.max_in_flight_gen {
            let Some(coord) = self.pop_pending_gen() else {
                break;
            };
            if self.is_chunk_faulted(coord) {
                if !self.faulted_chunks.contains_key(&coord) {
                    need_transition_flush |= self.sync_storage_faults(sink);
                }
                self.priority_gen.remove(&coord);
                continue;
            }
            let is_pruned = self
                .desired_delivery_key(LodCoord::l0(coord))
                .is_l0_pruned();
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
                        self.install_loaded_l0_chunk(coord, data, summary, sink);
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
                    self.release_visual_full_l0_slot(coord);
                    need_transition_flush |= self.deliver_l0_visual_event_with_key(
                        coord,
                        DeliveryKey::L0Pruned {
                            field_mode: TerrainFieldMode::default_macro_shell(),
                        },
                        Arc::clone(&self.empty_geometry),
                        sink,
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
                    let shell_key = DeliveryKey::L0MacroShell {
                        field_mode: shell_mode,
                    };
                    if let Some(geom) = self.mesh_cache.get_l0_shell(coord, shell_mode) {
                        self.cancel_l0_mesh(coord);
                        self.release_visual_full_l0_slot(coord);
                        need_transition_flush |=
                            self.deliver_l0_visual_event_with_key(coord, shell_key, geom, sink);
                        continue;
                    }
                    if spawned_visual_l0 >= visual_l0_budget {
                        break;
                    }
                    self.cancel_l0_mesh(coord);
                    self.next_ticket += 1;
                    let ticket = self.next_ticket;
                    self.in_flight_mesh.insert(
                        coord,
                        InFlightL0Mesh {
                            ticket,
                            key: shell_key,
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
                            key: shell_key,
                            geometry,
                        });
                    });
                    spawned_visual_l0 += 1;
                    continue;
                }

                let input_rev = self.surface_input_rev(coord);
                let mesh_key = if fault_degraded {
                    DeliveryKey::L0FaultDegraded { input_rev }
                } else {
                    DeliveryKey::L0Full { input_rev }
                };
                if !fault_degraded {
                    if let Some((geom, stamp)) = self.try_reuse_complete_l0_geometry(coord) {
                        self.cancel_l0_mesh(coord);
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
                        if need_visual
                            && (!prev_visual_same
                                || !self
                                    .is_delivered_or_staged_matching(LodCoord::l0(coord), mesh_key))
                        {
                            need_transition_flush |=
                                self.deliver_l0_visual_event_with_key(coord, mesh_key, geom, sink);
                        }
                        continue;
                    }
                } else if self.is_delivered_or_staged_matching(LodCoord::l0(coord), mesh_key) {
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
                        self.install_complete_l0_slot(
                            coord,
                            &empty,
                            stamp,
                            need_visual,
                            need_physics,
                        );
                        if need_visual {
                            need_transition_flush |=
                                self.deliver_l0_visual_event_with_key(coord, mesh_key, empty, sink);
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
                        key: mesh_key,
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
                        key: mesh_key,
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
            if self.is_staged_key_current(coord) {
                continue;
            }
            // 至此若仍有暂存条目必为过期版本，直接清除以防阻挡新任务派发。
            self.staged_meshes.remove(&coord);
            if self.is_delivered_key_current(coord) {
                continue;
            }
            let target = self.desired_delivery_key(coord);
            let DeliveryKey::Coarse {
                field_mode, spec, ..
            } = target
            else {
                unreachable!("pending_lod 仅包含粗节点");
            };
            if !self.lod_overlay.has_refresh(coord)
                && !self.lod_overlay.has_dirty_in_node(coord)
                && !self
                    .generator
                    .classify_lod_node_in_mode(coord, field_mode)
                    .may_have_surface()
            {
                need_transition_flush |=
                    self.deliver_lod_mesh(coord, target, Arc::clone(&self.empty_geometry), sink);
                continue;
            }
            self.next_ticket += 1;
            let ticket = self.next_ticket;
            let is_coarsening = self.coarsening_priority_level(coord).is_some();
            self.in_flight_lod.insert(
                coord,
                InFlightLodMesh {
                    ticket,
                    key: target,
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
                    key: target,
                    geometry: payload,
                    faulted,
                });
            });
        }
        need_transition_flush
    }
}
