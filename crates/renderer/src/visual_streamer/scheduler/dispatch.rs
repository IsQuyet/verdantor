//! 异步任务派发、工作线程回包消化与网格交付。

use std::sync::Arc;

use voxel::{ChunkCoord, LodCoord, RegionClass};
use world::VoxelWorld;
use worldgen::WorldgenScratch;

use crate::{
    lighting::ChunkLightSummary,
    mesh_cache::{CachedMesh, L0GeometryStamp},
    mesh_pack::PackedTerrainMesh,
    visual_streamer::{
        GEN_SCRATCH, MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH, VisualEvent, VisualStreamer, WorkerDone,
        build_l0_mesh,
        coarse_mesh::CoarseMeshJob,
        delivery_key::{DeliveredNode, DeliveryKey},
        is_guaranteed_empty_l0, load_or_generate_chunk_with_mode, pack_surface_with_tls_scaled,
        scheduling::{InFlightL0Mesh, InFlightLodMesh},
        streamer_pool,
        volume_state::{
            L0_VOLUME_TAG_UNEVALUATED, VisualVolumeMode, is_full_volume_coarse_tag,
            is_unevaluated_coarse_tag, unevaluated_face_mask_from_coarse_tag,
        },
        with_surface_scratch,
    },
};

impl VisualStreamer {
    pub(in crate::visual_streamer) fn handle_done(&mut self, world: &VoxelWorld, done: WorkerDone) {
        match done {
            WorkerDone::Gen {
                coord,
                ticket,
                mode,
                data,
                summary,
            } => {
                if !self.scheduling.take_in_flight_gen_if_ticket(coord, ticket) {
                    return;
                }

                let had_visual = self.scheduling.lod_tree().contains_l0(coord)
                    || self.scheduling.hysteresis_contains(coord);
                let had_supply = self.residency.has_supply_ref(coord);
                if !had_visual && !had_supply {
                    return;
                }

                // 若该区块在权威 VDB 中已存在更新快照，则优先采用权威快照并重提光照摘要。
                let (auth_data, vdb_override) = match world.vdb_chunk_arc(coord) {
                    Some(vdb_chunk) => (vdb_chunk, true),
                    None => (data, false),
                };

                let current_mode = self.effective_l0_gen_mode(world, coord);
                if !vdb_override && Some(mode) != current_mode {
                    if current_mode.is_some() {
                        self.enqueue_gen(coord);
                    }
                    return;
                }
                let eff_mode = if vdb_override {
                    VisualVolumeMode::FullVolume
                } else {
                    mode
                };

                if had_visual {
                    let auth_summary = if vdb_override { None } else { summary };
                    self.install_loaded_l0_chunk(world, coord, auth_data, auth_summary, eff_mode);
                } else {
                    let is_clean = self.clean_uniform_baseline_chunk(world, coord).is_some();
                    let _ = self.residency.insert_supply_if_needed_with_mode(
                        world, coord, auth_data, is_clean, eff_mode,
                    );
                    self.wake_waiting_l0_meshes_for_data(world, coord);
                }
            }
            WorkerDone::Mesh {
                coord,
                ticket,
                key,
                mesh,
            } => {
                if !self
                    .scheduling
                    .take_in_flight_mesh_if_matches(coord, ticket, key)
                {
                    return;
                }

                let lod = LodCoord::l0(coord);
                let DeliveryKey::L0Full {
                    input_rev,
                    volume_tag,
                } = key
                else {
                    unreachable!("WorkerDone::Mesh 必携带 DeliveryKey::L0Full");
                };
                let current_rev = world.surface_input_rev(coord);
                let target_tag = self.l0_volume_tag(world, coord);
                let need_visual = self.scheduling.lod_tree().contains_l0(coord);
                if !need_visual {
                    if input_rev == current_rev && volume_tag == target_tag {
                        self.scheduling.cache_insert_l0(
                            coord,
                            L0GeometryStamp::new(input_rev, volume_tag),
                            mesh,
                        );
                    }
                    return;
                }

                if target_tag == L0_VOLUME_TAG_UNEVALUATED {
                    self.cancel_l0_mesh(coord);
                    self.stage_node(
                        world,
                        lod,
                        DeliveryKey::L0Full {
                            input_rev: current_rev,
                            volume_tag: target_tag,
                        },
                        None,
                    );
                    return;
                }

                if input_rev != current_rev || volume_tag != target_tag {
                    self.schedule_l0_mesh(world, coord);
                    return;
                }

                self.scheduling.cache_insert_l0(
                    coord,
                    L0GeometryStamp::new(current_rev, target_tag),
                    mesh.clone(),
                );
                self.stage_node(
                    world,
                    lod,
                    DeliveryKey::L0Full {
                        input_rev: current_rev,
                        volume_tag: target_tag,
                    },
                    mesh,
                );
            }
            WorkerDone::LodMesh {
                coord,
                ticket,
                key,
                mesh,
                error_scale,
            } => {
                if !self
                    .scheduling
                    .take_in_flight_lod_if_matches(coord, ticket, key)
                {
                    return;
                }
                let DeliveryKey::Coarse {
                    spec,
                    content_rev: job_content_rev,
                    volume_tag,
                } = key
                else {
                    unreachable!("WorkerDone::LodMesh 必携带 DeliveryKey::Coarse");
                };
                if job_content_rev != self.residency.coarse_content_rev(coord) {
                    if self.is_desired(coord) {
                        self.enqueue_pending_lod(coord, self.scheduling.focus_chunk(), true);
                    }
                    return;
                }
                self.scheduling
                    .record_coarse_error_scale(coord, error_scale);
                self.scheduling
                    .cache_insert(coord, spec, volume_tag, mesh.clone());
                if !self.is_desired(coord) {
                    if !self.is_delivered(coord) {
                        self.residency.clear_coarse_refresh(coord);
                    }
                    return;
                }
                let target = self.desired_delivery_key(world, coord);
                if !key.satisfies(target) {
                    if !self.is_staged_key_current(world, coord)
                        && !self.is_delivered_key_current(world, coord)
                    {
                        self.enqueue_pending_lod(coord, self.scheduling.focus_chunk(), true);
                    }
                    return;
                }
                self.stage_node(world, coord, key, mesh);
            }
        }
    }

    pub(in crate::visual_streamer) fn enqueue_or_stage_cached_lod(
        &mut self,
        world: &VoxelWorld,
        lod: LodCoord,
        target: DeliveryKey,
        focus_chunk: ChunkCoord,
    ) {
        if self.is_delivered_key_current(world, lod) {
            return;
        }
        let DeliveryKey::Coarse {
            spec, volume_tag, ..
        } = target
        else {
            unreachable!("enqueue_or_stage_cached_lod 仅用于粗节点");
        };
        if is_unevaluated_coarse_tag(volume_tag) {
            let _ = self.scheduling.remove_pending_lod(lod);
            self.stage_node(world, lod, target, None);
            return;
        }
        if !self.residency.has_coarse_refresh(lod)
            && let CachedMesh::Hit(mesh) = self.scheduling.cache_get(lod, spec, volume_tag)
        {
            let error_scale = mesh.as_deref().map_or(1.0, |m| m.error_scale);
            self.scheduling.record_coarse_error_scale(lod, error_scale);
            self.stage_node(world, lod, target, mesh);
        } else if !self.scheduling.has_in_flight_lod(lod) {
            self.enqueue_pending_lod(lod, focus_chunk, false);
        }
    }

    /// 在 `poll` 结算期间对无需跨邻块栅栏的节点执行原位直接交付。
    pub(in crate::visual_streamer) fn commit_direct_delivery(
        &mut self,
        lod: LodCoord,
        key: DeliveryKey,
        mesh: Option<Arc<PackedTerrainMesh>>,
        events: &mut Vec<VisualEvent>,
    ) {
        if self.is_desired(lod) {
            self.remove_stale_delivered(lod);
        }
        self.upsert_delivered(lod, DeliveredNode::new(key, mesh.is_some()));
        if lod.level > 0
            && let Some(content_rev) = key.coarse_content_rev()
        {
            self.residency
                .complete_coarse_refresh_if_matches(lod, content_rev);
        }
        events.push(VisualEvent::MeshReady { coord: lod, mesh });
        if lod.level > 0 {
            self.unload_stale_descendants_events(lod, events);
            self.on_lod_refresh_completed(lod);
        }
    }

    /// 派发后台视觉生成/构网任务，并将缓存命中与纯均匀空块短路写入 `staged_meshes`。
    pub(in crate::visual_streamer) fn dispatch_pending(&mut self, world: &VoxelWorld) {
        let center = self.scheduling.focus_chunk();
        if self.scheduling.view().is_some()
            && !self.scheduling.pending_lod_is_empty()
            && (self.delivery.coarsening_priorities_dirty()
                || self.scheduling.pending_lod_needs_reclassify(center))
        {
            self.reclassify_and_sort_pending_lod(center);
        }

        let has_blank_coarse =
            self.scheduling.view().is_some() && self.scheduling.has_pending_blank_lod();

        if has_blank_coarse {
            let visual_mesh_slots = self
                .config
                .max_in_flight_mesh
                .saturating_sub(self.scheduling.total_mesh_in_flight());
            if visual_mesh_slots > 0 {
                // 存在无屏幕兜底的空白粗节点时，优先将大部分构网槽位与线程池算力喂给粗层铺底，
                // 同时为近景/视锥内 L0 保留确定保底槽位（1/4 并发），防止脚下区域饿死。
                let l0_floor = if self.config.max_in_flight_mesh >= 4 {
                    (self.config.max_in_flight_mesh / 4).max(1)
                } else if self.config.max_in_flight_mesh >= 2 {
                    1
                } else {
                    0
                };
                let l0_reserve = l0_floor
                    .saturating_sub(self.scheduling.in_flight_mesh_len())
                    .min(self.scheduling.ready_mesh_len())
                    .min(visual_mesh_slots);
                let lod_budget = visual_mesh_slots.saturating_sub(l0_reserve);
                let mut dispatched_lod = self.dispatch_pending_lod(world, lod_budget);
                let visual_l0_budget = visual_mesh_slots.saturating_sub(dispatched_lod);
                let spawned_visual_l0 =
                    if visual_l0_budget > 0 && !self.scheduling.ready_mesh_is_empty() {
                        self.dispatch_ready_l0_meshes(world, center, visual_l0_budget)
                    } else {
                        0
                    };
                let remaining_slots =
                    visual_mesh_slots.saturating_sub(dispatched_lod + spawned_visual_l0);
                if remaining_slots > 0 && !self.scheduling.pending_lod_is_empty() {
                    dispatched_lod += self.dispatch_pending_lod(world, remaining_slots);
                }
                let _ = dispatched_lod;
            }
            let blank_gen_limit = (self.config.max_in_flight_gen / 2).clamp(1, 64);
            self.dispatch_pending_gen(world, blank_gen_limit);
            return;
        }

        self.dispatch_pending_gen(world, self.config.max_in_flight_gen);

        let total_mesh_in_flight = self.scheduling.total_mesh_in_flight();
        let visual_mesh_slots = self
            .config
            .max_in_flight_mesh
            .saturating_sub(total_mesh_in_flight);
        if visual_mesh_slots == 0
            || (self.scheduling.ready_mesh_is_empty() && self.scheduling.pending_lod_is_empty())
        {
            return;
        }

        // 按总并发配额与当前 `in_flight_lod` 差额为待构网粗节点保底并发槽位，
        // 避免交互稳态下粗尺度与远景粗化队列被近景 L0 持续饿死。
        let target_lod_in_flight =
            if self.scheduling.view().is_some() && !self.scheduling.pending_lod_is_empty() {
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
            .saturating_sub(self.scheduling.in_flight_lod_len())
            .min(self.scheduling.pending_lod_len())
            .min(visual_mesh_slots);
        let visual_l0_budget = visual_mesh_slots.saturating_sub(lod_reserve);
        let spawned_visual_l0 = if visual_l0_budget > 0 && !self.scheduling.ready_mesh_is_empty() {
            self.dispatch_ready_l0_meshes(world, center, visual_l0_budget)
        } else {
            0
        };

        if self.scheduling.view().is_none() {
            return;
        }

        let lod_slots = visual_mesh_slots.saturating_sub(spawned_visual_l0);
        if lod_slots > 0 && !self.scheduling.pending_lod_is_empty() {
            let _ = self.dispatch_pending_lod(world, lod_slots);
        }
    }

    fn dispatch_pending_gen(&mut self, world: &VoxelWorld, gen_limit: usize) {
        while self.scheduling.in_flight_gen_len() < gen_limit {
            let Some(coord) = self.pop_pending_gen() else {
                break;
            };
            let need_visual = self.scheduling.view().is_some()
                && (self.scheduling.lod_tree().contains_l0(coord)
                    || self.scheduling.hysteresis_contains(coord));
            let need_supply = self.residency.has_supply_ref(coord);
            if (!need_visual && !need_supply)
                || self.residency.has_chunk(coord)
                || self.scheduling.has_in_flight_gen(coord)
            {
                continue;
            }
            if !need_visual && self.has_l0_chunk_data(world, coord) {
                self.wake_waiting_l0_meshes_for_data(world, coord);
                continue;
            }
            let Some(gen_mode) = self.effective_l0_gen_mode(world, coord) else {
                continue;
            };
            if let Some(vdb_data) = world.vdb_chunk_arc(coord) {
                if need_visual {
                    self.install_loaded_l0_chunk(
                        world,
                        coord,
                        vdb_data,
                        None,
                        VisualVolumeMode::FullVolume,
                    );
                } else {
                    self.wake_waiting_l0_meshes_for_data(world, coord);
                }
                continue;
            }
            let ticket = self.scheduling.alloc_ticket();
            self.scheduling
                .insert_in_flight_gen(coord, ticket, gen_mode);
            let generator = self.generator;
            let cold_source = world.cold_source().cloned();
            let content = need_visual.then(|| Arc::clone(&self.content));
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                let data = load_or_generate_chunk_with_mode(
                    cold_source.as_deref(),
                    &generator,
                    coord,
                    gen_mode,
                );
                let summary = content
                    .as_deref()
                    .map(|c| ChunkLightSummary::extract(&data, c));
                let _ = tx.send(WorkerDone::Gen {
                    coord,
                    ticket,
                    mode: gen_mode,
                    data,
                    summary,
                });
            });
        }
    }

    fn dispatch_ready_l0_meshes(
        &mut self,
        world: &VoxelWorld,
        center: ChunkCoord,
        visual_l0_budget: usize,
    ) -> usize {
        let ready = self.scheduling.take_sorted_ready_mesh_scratch(center);
        let mut spawned_visual_l0 = 0_usize;
        let mut short_circuited = 0_usize;
        let mut requeued_gen_for_mesh = false;
        for &(_, _, coord) in &ready {
            if spawned_visual_l0 >= visual_l0_budget
                && short_circuited >= MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH
            {
                break;
            }
            let lod = LodCoord::l0(coord);
            if !self.scheduling.lod_tree().contains_l0(coord) {
                self.cancel_l0_mesh(coord);
                continue;
            }

            let input_rev = world.surface_input_rev(coord);
            let volume_tag = self.l0_volume_tag(world, coord);
            let mesh_key = DeliveryKey::L0Full {
                input_rev,
                volume_tag,
            };
            if volume_tag == L0_VOLUME_TAG_UNEVALUATED {
                self.cancel_l0_mesh(coord);
                if !self.is_delivered_or_staged_matching(lod, mesh_key) {
                    self.stage_node(world, lod, mesh_key, None);
                }
                continue;
            }
            if let CachedMesh::Hit(mesh) = self
                .scheduling
                .cache_get_l0(coord, L0GeometryStamp::new(input_rev, volume_tag))
            {
                self.cancel_l0_mesh(coord);
                if !self.is_delivered_or_staged_matching(lod, mesh_key) {
                    self.stage_node(world, lod, mesh_key, mesh);
                }
                continue;
            }

            let Some(slots) = self.try_collect_l0_neighborhood_ready(world, coord) else {
                self.scheduling.mark_mesh_needs(coord);
                requeued_gen_for_mesh |= self.ensure_closure_gen_queued(world, coord);
                continue;
            };
            if is_guaranteed_empty_l0(&slots) {
                if short_circuited < MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH {
                    self.cancel_l0_mesh(coord);
                    self.scheduling.cache_insert_l0(
                        coord,
                        L0GeometryStamp::new(input_rev, volume_tag),
                        None,
                    );
                    self.stage_node(world, lod, mesh_key, None);
                    short_circuited += 1;
                }
                continue;
            }
            if spawned_visual_l0 >= visual_l0_budget {
                break;
            }
            self.cancel_l0_mesh(coord);
            let ticket = self.scheduling.alloc_ticket();
            self.scheduling.insert_in_flight_mesh(
                coord,
                InFlightL0Mesh {
                    ticket,
                    key: mesh_key,
                },
            );
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                let mesh = if is_guaranteed_empty_l0(&slots) {
                    None
                } else {
                    build_l0_mesh(coord, &slots).1
                };
                let _ = tx.send(WorkerDone::Mesh {
                    coord,
                    ticket,
                    key: mesh_key,
                    mesh,
                });
            });
            spawned_visual_l0 += 1;
        }
        self.scheduling.restore_ready_mesh_scratch(ready);
        if requeued_gen_for_mesh {
            self.sort_pending_gen();
        }
        spawned_visual_l0
    }

    fn dispatch_pending_lod(&mut self, world: &VoxelWorld, lod_slots: usize) -> usize {
        if lod_slots == 0 || self.scheduling.pending_lod_is_empty() {
            return 0;
        }
        let mut in_flight_coarsen = self.scheduling.count_in_flight_coarsen();
        let mut in_flight_regular = self
            .scheduling
            .in_flight_lod_len()
            .saturating_sub(in_flight_coarsen);
        let mut dispatched_lod = 0_usize;
        while dispatched_lod < lod_slots {
            let Some(coord) = self
                .scheduling
                .pop_pending_lod_fair(in_flight_coarsen, in_flight_regular)
            else {
                break;
            };
            if !self.is_desired(coord) || self.scheduling.has_in_flight_lod(coord) {
                continue;
            }
            if self.is_staged_key_current(world, coord) {
                continue;
            }
            self.delivery.remove_staged(coord);
            if self.is_delivered_key_current(world, coord) {
                continue;
            }
            let target = self.desired_delivery_key(world, coord);
            let DeliveryKey::Coarse {
                spec, volume_tag, ..
            } = target
            else {
                unreachable!("pending_lod 仅包含粗节点");
            };
            if is_unevaluated_coarse_tag(volume_tag) {
                self.stage_node(world, coord, target, None);
                continue;
            }
            if !self.residency.has_coarse_refresh(coord)
                && !world.lod_overlay().has_dirty_in_node(coord)
            {
                let face_mask = unevaluated_face_mask_from_coarse_tag(volume_tag);
                let class = if is_full_volume_coarse_tag(volume_tag) {
                    self.classify_lod_node_cached(coord)
                } else {
                    self.classify_macro_lod_node_cached(coord)
                };
                if !class.may_have_surface()
                    && (face_mask == 0 || class == RegionClass::AlwaysSolid)
                {
                    self.stage_node(world, coord, target, None);
                    continue;
                }
            }
            let ticket = self.scheduling.alloc_ticket();
            let is_coarsening = self.coarsening_priority_level(coord).is_some();
            self.scheduling.insert_in_flight_lod(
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
            self.scheduling.note_dispatched_lod(is_coarsening);
            dispatched_lod += 1;
            let generator = self.generator;
            let coarse_job = CoarseMeshJob::prepare(
                world,
                self.residency.chunks(),
                self.residency.supply_chunks(),
                coord,
            );
            let tx = self.done_tx.clone();
            streamer_pool().spawn(move || {
                let (mesh, error_scale) = GEN_SCRATCH.with(|gen_cell| {
                    with_surface_scratch(|ms, out| {
                        let error_scale = if let Ok(mut gs) = gen_cell.try_borrow_mut() {
                            CoarseMeshJob::run_or_procedural(
                                coarse_job, &generator, coord, &mut gs, ms, spec, volume_tag, out,
                            )
                        } else {
                            CoarseMeshJob::run_or_procedural(
                                coarse_job,
                                &generator,
                                coord,
                                &mut WorldgenScratch::default(),
                                ms,
                                spec,
                                volume_tag,
                                out,
                            )
                        };
                        let mesh = pack_surface_with_tls_scaled(out, error_scale);
                        (mesh, error_scale)
                    })
                });
                let _ = tx.send(WorkerDone::LodMesh {
                    coord,
                    ticket,
                    key: target,
                    mesh,
                    error_scale,
                });
            });
        }
        dispatched_lod
    }
}
