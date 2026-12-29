//! 权威世界编辑增量通知消费：仅刷新本次受影响区块的光照（不抽空全局积压队列），
//! 并将 `report.dirty_chunks` 中属于当前视觉 L0 目标的全部区块统一同步刷新入待交付批次。

use std::sync::Arc;

use bevy::platform::collections::HashSet;

use rayon::prelude::*;
use voxel::{ChunkCoord, ChunkData, LodCoord};
use world::{VoxelWorld, WorldEditReport};

use super::{
    L0NeighborSlots, VisualStreamer, build_l0_mesh,
    delivery_key::DeliveryKey,
    is_guaranteed_empty_l0, load_or_generate_chunk_with_tag,
    residency::ChunkGenOrigin,
    streamer_pool,
    volume_state::{NodeVolumeTag, VISUAL_SURFACE_DETAIL_BAND_VOXELS},
};
use crate::{
    lighting::{ChunkLightSummary, LightChunkUpdate},
    lod_tree::LodViewParams,
    mesh_cache::L0GeometryStamp,
    mesh_pack::PackedTerrainMesh,
};

impl VisualStreamer {
    /// 消费单次权威世界编辑报告：
    /// 1. 仅刷新本次编辑受影响区块（及其必要发光邻域、垂直列天光）的光照，绝不抽空无关全局积压队列；
    /// 2. 对 `report.dirty_chunks` 中属于当前视觉 L0 目标的全部区块（含仅受 Halo 影响且尚未物化的目标块），
    ///    统一同步刷新几何并一起写入待交付批次，确保跨块编辑两侧在紧随其后的单次 `poll` 同帧齐全；
    /// 3. 对受影响粗尺度节点失效缓存、登记内容刷新代次并排队异步刷新。
    pub fn notify_world_edits(
        &mut self,
        world: &VoxelWorld,
        report: &WorldEditReport,
    ) -> Vec<LightChunkUpdate> {
        if report.modified_chunks.is_empty()
            && report.dirty_chunks.is_empty()
            && report.affected_lods.is_empty()
        {
            return Vec::new();
        }

        for (coord, chunk) in &report.modified_chunks {
            self.scheduling.remove_in_flight_gen(*coord);
            self.residency.remove_supply_chunk(*coord);
            self.sync_resident_chunk(*coord, Arc::clone(chunk));
            self.wake_waiting_l0_meshes_for_data(world, *coord);
            self.lighting.invalidate_sky_col_blocked(*coord);
        }

        let dirty_set: HashSet<ChunkCoord> = report.dirty_chunks.iter().copied().collect();
        for &coord in &dirty_set {
            self.scheduling.cache_invalidate(LodCoord::l0(coord));
            self.mark_staged_l0_invalidated(coord);
        }
        for &lod in &report.affected_lods {
            if lod.level > 0 {
                self.scheduling.cache_invalidate(lod);
            }
        }

        let dispatch_after_refresh = self.record_affected_lods(world, report);

        let mut edit_light_seeds: Vec<ChunkCoord> = Vec::new();
        let mut edit_light_seen: HashSet<ChunkCoord> = HashSet::new();
        let mut push_seed = |coord: ChunkCoord| {
            if edit_light_seen.insert(coord) {
                edit_light_seeds.push(coord);
            }
        };

        // 1. 更新落入视觉 L0 的修改块，并为非 L0 远端修改登记下层天光列刷新种子。
        let mut visual_modified: Vec<(ChunkCoord, Arc<ChunkData>)> = Vec::new();
        for (coord, chunk) in &report.modified_chunks {
            if self.residency.has_chunk(*coord) {
                visual_modified.push((*coord, Arc::clone(chunk)));
            } else if self.is_visual_l0_target(*coord) {
                self.insert_chunk_with_origin(
                    *coord,
                    Arc::clone(chunk),
                    ChunkGenOrigin::Authoritative,
                );
                self.wake_waiting_l0_meshes_for_data(world, *coord);
                visual_modified.push((*coord, Arc::clone(chunk)));
            } else if self.lighting.has_column_below(*coord) {
                push_seed(*coord);
            }
        }

        if !visual_modified.is_empty() {
            let summaries: Vec<(ChunkCoord, ChunkLightSummary)> = if visual_modified.len() <= 1 {
                visual_modified
                    .iter()
                    .map(|(coord, chunk)| {
                        (*coord, ChunkLightSummary::extract(chunk, &self.content))
                    })
                    .collect()
            } else {
                let content = &self.content;
                streamer_pool().install(|| {
                    visual_modified
                        .par_iter()
                        .map(|(coord, chunk)| (*coord, ChunkLightSummary::extract(chunk, content)))
                        .collect()
                })
            };
            let mut emissive_centers: Vec<ChunkCoord> = Vec::new();
            for (coord, summary) in summaries {
                let needs_rgb_neighbors =
                    summary.has_emitters() || self.lighting.chunk_has_rgb_or_emitters(coord);
                if self.lighting.upsert_summary(coord, summary) {
                    push_seed(coord);
                }
                if needs_rgb_neighbors {
                    emissive_centers.push(coord);
                }
            }

            // 仅在涉及发光体或现存 RGB 光照时提前物化 3×3×3 期望 L0 邻域，确保点光直达邻块。
            for coord in emissive_centers {
                for dz in -1_i64..=1 {
                    for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            if let Some(nb) = coord.offset(dx, dy, dz) {
                                self.materialize_visual_l0_for_edit(world, nb, &mut push_seed);
                            }
                        }
                    }
                }
            }
        }

        // 2. 对 `dirty_chunks` 中属于当前视觉 L0 目标的全部区块统一物化并同步重建几何，
        //    彻底消除跨块编辑中“已物化侧当帧刷新、仅受 Halo 影响的未物化侧滞后”的撕裂。
        self.rebuild_dirty_l0_targets(world, &dirty_set, &mut push_seed);

        // 3. 补提受影响 3×3×3 邻域与同列已驻留块的延迟光照摘要（同样仅写入本地编辑种子）。
        if !self.lighting.pending_summary_extract_is_empty() {
            let mut to_extract = Vec::new();
            let mut touched_cols: HashSet<(i64, i64)> =
                HashSet::with_capacity(report.modified_chunks.len());
            for (coord, _) in &report.modified_chunks {
                touched_cols.insert((coord.x, coord.z));
                for dz in -1_i64..=1 {
                    for dy in -1_i64..=1 {
                        for dx in -1_i64..=1 {
                            if let Some(nb) = coord.offset(dx, dy, dz)
                                && self.residency.has_chunk(nb)
                                && let Some(data) = self.lighting.take_pending_summary_entry(nb)
                            {
                                to_extract.push((nb, data));
                            }
                        }
                    }
                }
            }
            for &coord in &dirty_set {
                if self.residency.has_chunk(coord)
                    && let Some(data) = self.lighting.take_pending_summary_entry(coord)
                {
                    to_extract.push((coord, data));
                }
            }
            for (c, data) in self
                .lighting
                .take_pending_summary_entries_in_columns(&touched_cols)
            {
                if self.residency.has_chunk(c) {
                    to_extract.push((c, data));
                }
            }
            if !to_extract.is_empty() {
                let extracted: Vec<(ChunkCoord, ChunkLightSummary)> = if to_extract.len() <= 1 {
                    to_extract
                        .into_iter()
                        .map(|(c, d)| (c, ChunkLightSummary::extract(&d, &self.content)))
                        .collect()
                } else {
                    let content = &self.content;
                    streamer_pool().install(|| {
                        to_extract
                            .par_iter()
                            .map(|(c, d)| (*c, ChunkLightSummary::extract(d, content)))
                            .collect()
                    })
                };
                for (c, summary) in extracted {
                    if self.lighting.upsert_summary(c, summary) {
                        push_seed(c);
                    }
                }
            }
        }

        // 4. 仅针对本次编辑种子求解光照；仅移除已求解种子，严禁抽空无关全局积压队列。
        let updated_lights = if edit_light_seeds.is_empty() {
            Vec::new()
        } else {
            let light_changed = self.relight_dirty_chunks(world, &edit_light_seeds);
            self.lighting.remove_pending_dirty_set(&edit_light_seen);
            self.lighting
                .collect_tile_updates(&edit_light_seeds, &light_changed)
        };

        if dispatch_after_refresh {
            self.dispatch_pending(world);
        }

        updated_lights
    }

    #[inline]
    fn is_visual_l0_target(&self, coord: ChunkCoord) -> bool {
        self.scheduling.view().is_some()
            && (self.scheduling.lod_tree().contains_l0(coord)
                || self.scheduling.hysteresis_contains(coord))
    }

    fn materialize_visual_l0_for_edit(
        &mut self,
        world: &VoxelWorld,
        coord: ChunkCoord,
        push_seed: &mut impl FnMut(ChunkCoord),
    ) {
        if self.residency.has_chunk(coord) {
            if let Some(data) = self.lighting.take_pending_summary_entry(coord) {
                let summary = ChunkLightSummary::extract(&data, &self.content);
                if self.lighting.upsert_summary(coord, summary) {
                    push_seed(coord);
                }
            }
            return;
        }
        if !self.is_visual_l0_target(coord) {
            return;
        }
        let (data, gen_origin) = if let Some(chunk) = self.residency.get_supply_chunk(coord) {
            let origin = self
                .residency
                .chunk_gen_origin(coord)
                .unwrap_or(ChunkGenOrigin::Authoritative);
            (Arc::clone(chunk), origin)
        } else if let Some(vdb_chunk) = world.vdb_chunk_arc(coord) {
            (vdb_chunk, ChunkGenOrigin::Authoritative)
        } else if let Some(uni) = self.clean_uniform_baseline_chunk(world, coord) {
            let tag = self
                .effective_l0_gen_tag(world, coord)
                .unwrap_or(NodeVolumeTag::FullVolume);
            (
                self.residency.uniform_chunk_arc(uni),
                ChunkGenOrigin::Procedural(tag),
            )
        } else {
            let tag = self
                .effective_l0_gen_tag(world, coord)
                .unwrap_or(NodeVolumeTag::FullVolume);
            load_or_generate_chunk_with_tag(
                world.cold_source().map(Arc::as_ref),
                &self.generator,
                coord,
                tag,
            )
        };
        self.scheduling.remove_in_flight_gen(coord);
        let summary = ChunkLightSummary::extract(&data, &self.content);
        self.insert_chunk_with_origin(coord, data, gen_origin);
        if self.lighting.upsert_summary(coord, summary) {
            push_seed(coord);
        }
        self.wake_waiting_l0_meshes_for_data(world, coord);
    }

    fn edit_may_change_lod_cut(
        &self,
        world: &VoxelWorld,
        view: LodViewParams,
        report: &WorldEditReport,
    ) -> bool {
        if view.max_lod == 0 {
            return false;
        }
        let root_size_l0 = 1_i128 << view.max_lod;
        let root_bounds = self.scheduling.lod_tree().root_bounds();
        let in_view_window = |coord: ChunkCoord| -> bool {
            let root_size_m = voxel::CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
            for (axis, c) in [coord.x, coord.y, coord.z].into_iter().enumerate() {
                let rc = i128::from((view.camera_pos[axis] / root_size_m).floor() as i64);
                let r = i128::from(view.root_radius.max(0));
                let lo_l0 = (rc - r) * root_size_l0 - 1;
                let hi_l0 = (rc + r + 1) * root_size_l0;
                if i128::from(c) < lo_l0 || i128::from(c) > hi_l0 {
                    return false;
                }
            }
            true
        };

        for (coord, _) in &report.modified_chunks {
            if !in_view_window(*coord) {
                continue;
            }
            if !world.has_active_dirty_l0(*coord) {
                return true;
            }
            if root_bounds.is_none_or(|b| !b.overlaps_lod_with_l0_margin(LodCoord::l0(*coord), 0)) {
                return true;
            }
            if !self
                .classify_lod_node_cached(LodCoord::l0(*coord))
                .may_have_surface()
                || !self
                    .classify_macro_lod_node_with_band_cached(
                        LodCoord::l0(*coord),
                        VISUAL_SURFACE_DETAIL_BAND_VOXELS,
                    )
                    .may_have_surface()
            {
                return true;
            }
        }
        for &lod in &report.affected_lods {
            if lod.level > 0 && lod.level <= self.config.max_lod {
                let desired_anc = self.find_desired_ancestor(lod);
                if (self.is_desired(lod) || desired_anc.is_some())
                    && (!self.classify_lod_node_cached(lod).may_have_surface()
                        || !self
                            .classify_macro_lod_node_with_band_cached(
                                lod,
                                VISUAL_SURFACE_DETAIL_BAND_VOXELS,
                            )
                            .may_have_surface()
                        || self.scheduling.coarse_error_scale(lod) < 1.0
                        || desired_anc
                            .is_some_and(|anc| self.scheduling.coarse_error_scale(anc) < 1.0))
                {
                    return true;
                }
            }
        }
        false
    }

    fn invalidate_coarse_error_scales_for_report(&mut self, report: &WorldEditReport) {
        for &lod in &report.affected_lods {
            self.scheduling
                .invalidate_coarse_error_scale_and_ancestors(lod);
            self.scheduling.clear_hiz_suppressed_and_ancestors(lod);
        }
        for &coord in &report.dirty_chunks {
            let lod = LodCoord::l0(coord);
            self.scheduling
                .invalidate_coarse_error_scale_and_ancestors(lod);
            self.scheduling.clear_hiz_suppressed_and_ancestors(lod);
        }
        for (coord, _) in &report.modified_chunks {
            let lod = LodCoord::l0(*coord);
            self.scheduling
                .invalidate_coarse_error_scale_and_ancestors(lod);
            self.scheduling.clear_hiz_suppressed_and_ancestors(lod);
        }
    }

    fn record_affected_lods(&mut self, world: &VoxelWorld, report: &WorldEditReport) -> bool {
        let Some(view) = self.scheduling.view() else {
            self.invalidate_coarse_error_scales_for_report(report);
            return false;
        };
        let affected_max_lod = self
            .config
            .max_lod
            .max(self.delivery.highest_delivered_lod());
        let coverage_changed = self.edit_may_change_lod_cut(world, view, report);
        self.invalidate_coarse_error_scales_for_report(report);
        let hiz_unsuppressed = self.scheduling.take_hiz_policy_dirty();

        let mut impacted_lods = Vec::new();
        for &lod in &report.affected_lods {
            if lod.level == 0 || lod.level > affected_max_lod {
                continue;
            }
            impacted_lods.push(lod);
            self.scheduling.remove_in_flight_lod(lod);
            self.delivery.remove_staged(lod);
            let _ = self.residency.mark_coarse_refresh(lod);
            self.wake_lod(lod);
        }
        if !self.delivery.stale_ancestor_counts_is_empty() && !impacted_lods.is_empty() {
            self.delivery.mark_coarsening_priorities_dirty();
        }
        if coverage_changed || hiz_unsuppressed {
            self.reconcile_view_inner(world, view, true, false);
        }

        let center = self.scheduling.focus_chunk();
        let mut queued = 0_usize;
        for &lod in &impacted_lods {
            if !self.is_desired(lod) {
                if !self.is_delivered(lod) {
                    self.residency.clear_coarse_refresh(lod);
                }
                continue;
            }
            if !self.scheduling.has_in_flight_lod(lod) && !self.scheduling.pending_lod_contains(lod)
            {
                self.enqueue_pending_lod(lod, center, false);
                queued += 1;
            }
        }
        // 远端脏编辑使此前 `Unevaluated` 的自身与 3×3×3 邻域节点转入 `SurfaceBand` 时，同步刷新 L0 期望节点。
        let empty_added = HashSet::new();
        let mut flipped_dummy = Vec::new();
        for (coord, _) in &report.modified_chunks {
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if let Some(nb) = coord.offset(dx, dy, dz) {
                            self.reconcile_l0_volume_node(
                                world,
                                nb,
                                &empty_added,
                                &mut flipped_dummy,
                            );
                        }
                    }
                }
            }
        }
        if queued > 0
            && (self.delivery.coarsening_priorities_dirty()
                || self.scheduling.pending_lod_needs_reclassify(center))
        {
            self.reclassify_and_sort_pending_lod(center);
        }
        coverage_changed || queued > 0
    }

    fn rebuild_dirty_l0_targets(
        &mut self,
        world: &VoxelWorld,
        dirty_set: &HashSet<ChunkCoord>,
        push_seed: &mut impl FnMut(ChunkCoord),
    ) {
        let mut targets = Vec::with_capacity(dirty_set.len());
        for &coord in dirty_set {
            let lod = LodCoord::l0(coord);
            let is_target = self.is_visual_l0_target(coord);
            let visual_delivered_resident =
                self.residency.has_chunk(coord) && self.is_delivered(lod);
            if !is_target && !visual_delivered_resident {
                self.scheduling.remove_in_flight_mesh(coord);
                self.cancel_l0_mesh(coord);
                self.delivery.remove_staged(lod);
                continue;
            }
            if is_target && self.node_volume_tag(world, lod).is_unevaluated() {
                self.scheduling.remove_in_flight_mesh(coord);
                self.cancel_l0_mesh(coord);
                self.delivery.remove_staged(lod);
                let target = self.desired_delivery_key(world, lod);
                if !self.is_delivered_or_staged_matching(lod, target) {
                    self.stage_node(world, lod, target, None);
                }
                continue;
            }

            self.scheduling.remove_in_flight_mesh(coord);
            self.cancel_l0_mesh(coord);
            self.delivery.remove_staged(lod);
            if is_target && !self.residency.has_chunk(coord) {
                self.materialize_visual_l0_for_edit(world, coord, push_seed);
            }
            targets.push(coord);
        }

        if targets.is_empty() {
            return;
        }
        targets.sort_unstable();

        let mut jobs: Vec<(ChunkCoord, L0NeighborSlots)> = Vec::with_capacity(targets.len());
        for coord in targets {
            let slots = self.collect_l0_neighborhood_sync(world, coord);
            jobs.push((coord, slots));
        }

        let built: Vec<(ChunkCoord, Option<Arc<PackedTerrainMesh>>)> = if jobs.len() == 1 {
            let (coord, slots) = jobs.pop().expect("长度已确认为 1");
            let mesh = if is_guaranteed_empty_l0(&slots) {
                None
            } else {
                build_l0_mesh(coord, &slots).1
            };
            vec![(coord, mesh)]
        } else {
            streamer_pool().install(|| {
                jobs.into_par_iter()
                    .map(|(coord, slots)| {
                        let mesh = if is_guaranteed_empty_l0(&slots) {
                            None
                        } else {
                            build_l0_mesh(coord, &slots).1
                        };
                        (coord, mesh)
                    })
                    .collect()
            })
        };

        for (coord, mesh) in built {
            let lod = LodCoord::l0(coord);
            let input_rev = world.surface_input_rev(coord);
            let volume_tag = self.node_volume_tag(world, lod);
            let full_key = DeliveryKey::L0Full {
                input_rev,
                volume_tag,
            };
            self.scheduling.cache_insert_l0(
                coord,
                L0GeometryStamp::new(input_rev, volume_tag),
                mesh.clone(),
            );
            let visual_desired = self.is_desired(lod);
            let visual_delivered_resident =
                self.residency.has_chunk(coord) && self.is_delivered(lod);
            if visual_desired
                || (visual_delivered_resident
                    && (self.scheduling.hysteresis_contains(lod.coord)
                        || self.find_desired_ancestor(lod).is_some()))
            {
                self.stage_node(world, lod, full_key, mesh);
            }
        }
    }
}
