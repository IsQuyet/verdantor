//! 无表面过渡规格零拷贝晋升、空祖先安全退场、子树卸载与索引一致性校验。

#[cfg(test)]
use std::collections::HashMap;
use std::{collections::HashSet, sync::Arc};

use mesher::{SurfaceGeometry, TransitionFace, TransitionSpec};
use voxel::{BlockId, CHUNK_EDGE, ChunkCoord, NaturalSample, RegionState};

#[cfg(test)]
use super::{ClusterAttempt, ClusterScratch};
use super::{
    TransitionAction,
    geometry::{
        face_axis, node_contact_influence_box, offset_to_face, transition_edge_bit,
        transition_edge_influence_box, transition_face_influence_box,
    },
};
#[cfg(test)]
use crate::lod::MAX_LOD_LEVEL;
#[cfg(test)]
use crate::streamer::delivery_key::DeliveryKey;
use crate::{
    lod::LodCoord,
    lod_tree::TRANSITION_FACE_DIRS,
    streamer::{
        WorldEvent, WorldStreamer,
        delivery_key::{
            DeliveredNode, EventSink, PendingEvent, SwapInstallRollback, SwapUnloadRollback,
        },
    },
};

impl WorldStreamer {
    /// 对增量脏队列 `dirty_spec_promote` 中受影响共享面及棱角全处于权威均匀无表面态的粗节点，
    /// 原位零拷贝晋升已交付 `DeliveryKey`，消除每帧全表扫描。
    pub(super) fn promote_dirty_surface_free_delivered_specs(&mut self) -> bool {
        let mut promoted = false;
        while let Some(lod) = self.transitions.pop_spec_promote() {
            #[cfg(test)]
            {
                self.transitions.flush_spec_promote_checks += 1;
            }
            if !self.pending_spec_updates.contains(&lod) {
                continue;
            }
            if !self.is_desired(lod) || !self.is_delivered(lod) {
                self.pending_spec_updates.remove(&lod);
                continue;
            }
            let new_spec = self.lod_tree.transition_spec(lod);
            if self.delivered_spec(lod) == Some(new_spec) {
                self.pending_spec_updates.remove(&lod);
                continue;
            }
            promoted |= self.try_promote_surface_free_delivered_spec(lod, new_spec);
        }
        promoted
    }

    pub(in crate::streamer) fn try_promote_surface_free_delivered_spec(
        &mut self,
        lod: LodCoord,
        new_spec: TransitionSpec,
    ) -> bool {
        if lod.level == 0
            || !self.is_desired(lod)
            || !self.is_delivered(lod)
            || self.lod_overlay.has_refresh(lod)
        {
            return false;
        }
        let Some(old_key) = self.delivered_key(lod) else {
            return false;
        };
        let Some(old_spec) = old_key.coarse_spec() else {
            return false;
        };
        if old_key.coarse_content_rev() != Some(self.lod_overlay.content_rev(lod)) {
            return false;
        }
        if old_spec == new_spec {
            self.pending_spec_updates.remove(&lod);
            return false;
        }
        let added_faces = new_spec.faces & !old_spec.faces;
        if added_faces != 0 {
            for (face, dir) in TRANSITION_FACE_DIRS {
                if (added_faces & face.bit()) == 0 {
                    continue;
                }
                if let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2])
                    && self.is_delivered(LodCoord::new(lod.level, nb_c))
                {
                    return false;
                }
            }
        }
        if !self.is_transition_spec_change_surface_free(lod, old_spec, new_spec) {
            return false;
        }
        let desired_mode = self.desired_lod_field_mode(lod);
        if old_key.field_mode() != desired_mode
            && self.generator.may_have_deep_caves_beyond_mouth(
                lod,
                crate::worldgen::DEFAULT_CAVE_MOUTH_DEPTH_VOXELS,
            )
        {
            return false;
        }
        if let Some(entry) = self.delivered[lod.level as usize].get_mut(&lod.coord) {
            entry.key = entry.key.with_coarse_spec_and_mode(new_spec, desired_mode);
        }
        if self.pending_spec_updates.remove(&lod) {
            self.coarsening_priorities_dirty = true;
        }
        self.staged_meshes.remove(&lod);
        self.in_flight_lod.remove(&lod);
        self.pending_lod.remove(lod);
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
        true
    }

    /// 统一空祖先退场转局部新增：仅在增量候选子集 `empty_stale_refine_candidates` 非空且状态变更后触发，
    /// 保留整组协同退场语义（`retiring.contains(&nb_cov)`），避免每帧全表扫描 `stale_delivered`。
    pub(super) fn retire_safe_empty_ancestors(&mut self, sink: &mut EventSink<'_>) -> bool {
        if self.empty_stale_refine_candidates.is_empty() {
            return false;
        }
        #[cfg(test)]
        {
            self.transitions.flush_empty_retire_runs += 1;
        }
        let mut candidates: HashSet<LodCoord> = self
            .empty_stale_refine_candidates
            .iter()
            .copied()
            .filter(|&anc| self.is_eligible_refine(anc) && !self.delivered_non_empty(anc))
            .collect();
        if candidates.is_empty() {
            return false;
        }
        loop {
            let mut removed_any = false;
            let snapshot: Vec<LodCoord> = candidates.iter().copied().collect();
            for anc in snapshot {
                if !self.can_retire_empty_ancestor(anc, &candidates) {
                    candidates.remove(&anc);
                    removed_any = true;
                }
            }
            if !removed_any || candidates.is_empty() {
                break;
            }
        }
        if candidates.is_empty() {
            return false;
        }
        let mut retired: Vec<LodCoord> = candidates.into_iter().collect();
        retired.sort_unstable_by_key(|n| (n.level, n.coord.z, n.coord.y, n.coord.x));
        let mut progressed = false;
        for anc in retired {
            self.remove_stale_delivered(anc);
            if self.remove_delivered(anc).is_some() {
                self.push_mesh_unloaded_event(anc, sink);
                let mut staged_leaves = Vec::new();
                self.for_each_desired_leaf(anc, &mut |leaf| {
                    if self.staged_meshes.contains_key(&leaf) {
                        staged_leaves.push(leaf);
                    }
                });
                for leaf in staged_leaves {
                    self.transitions
                        .mark_action_dirty(TransitionAction::Deliver(leaf));
                }
                progressed = true;
            }
        }
        progressed
    }

    fn can_retire_empty_ancestor(&self, anc: LodCoord, retiring: &HashSet<LodCoord>) -> bool {
        let mut safe = true;
        self.for_each_split_in_subtree(anc, &mut |m| {
            if !safe {
                return;
            }
            for dz in -1_i64..=1 {
                for dy in -1_i64..=1 {
                    for dx in -1_i64..=1 {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let Some(nb_c) = m.coord.offset(dx, dy, dz) else {
                            continue;
                        };
                        let nb_same = LodCoord::new(m.level, nb_c);
                        let Some(nb_cov) = self.delivered_covering_node(nb_same) else {
                            continue;
                        };
                        if nb_cov == anc || retiring.contains(&nb_cov) {
                            continue;
                        }
                        if self.is_desired(nb_cov) {
                            // 仅检验 m 裂开对同层邻居 nb_cov 实际触及的共享面或共享棱的 spec 变化：
                            // 更粗的 nb_cov（nb_cov.level > m.level）由同层父节点或既有裂开状态独立覆盖，
                            // 共角邻居（3 轴均非零）不影响 TransitionSpec，均不因无关远端面变化错误拦截退场。
                            if nb_cov.level == m.level && self.needs_delivered_spec_update(nb_cov) {
                                let mut faces_to_m = [TransitionFace::NegX; 3];
                                let mut count = 0_usize;
                                if let Some(f) = offset_to_face(-dx, 0, 0) {
                                    faces_to_m[count] = f;
                                    count += 1;
                                }
                                if let Some(f) = offset_to_face(0, -dy, 0) {
                                    faces_to_m[count] = f;
                                    count += 1;
                                }
                                if let Some(f) = offset_to_face(0, 0, -dz) {
                                    faces_to_m[count] = f;
                                    count += 1;
                                }
                                let boundary_free = match count {
                                    1 => self.is_delivered_spec_face_update_boundary_free(
                                        nb_cov,
                                        faces_to_m[0],
                                    ),
                                    2 => self.is_delivered_spec_edge_update_boundary_free(
                                        nb_cov,
                                        faces_to_m[0],
                                        faces_to_m[1],
                                    ),
                                    _ => true,
                                };
                                if !boundary_free {
                                    safe = false;
                                    return;
                                }
                            }
                        } else if !self.is_contact_boundary_surface_free(m, nb_cov) {
                            safe = false;
                            return;
                        }
                    }
                }
            }
        });
        safe
    }

    fn for_each_split_in_subtree(&self, node: LodCoord, f: &mut impl FnMut(LodCoord)) {
        if node.level == 0 || !self.overlaps_desired_space(node) || self.is_desired(node) {
            return;
        }
        f(node);
        if node.level > 1 {
            for child in node.children() {
                if self.lod_tree.is_split(child) || !self.is_desired(child) {
                    self.for_each_split_in_subtree(child, f);
                }
            }
        }
    }

    /// 判断已在屏粗节点 `nb` 的 `TransitionSpec` 变更是否在全部受影响共享面与棱角采样带内权威无表面。
    ///
    /// 严格依据权威体素数据判定，绝不以粗采样空网格代替精细无表面判定；缺失旧 `spec` 记录或
    /// 非空在屏节点在本次变更涉及的共享面/棱上带有未交付刷新义务时保守返回 `false`。
    pub(in crate::streamer) fn is_delivered_spec_update_boundary_free(&self, nb: LodCoord) -> bool {
        if !self.needs_delivered_spec_update(nb) {
            return true;
        }
        let Some(old_spec) = self.delivered_spec(nb) else {
            return false;
        };
        let new_spec = self.lod_tree.transition_spec(nb);
        if self.delivered_non_empty(nb) {
            let changed_faces = old_spec.faces ^ new_spec.faces;
            if changed_faces != 0 && self.lod_overlay.has_refresh_on_face(nb, changed_faces) {
                return false;
            }
            let active_faces = old_spec.faces | new_spec.faces;
            if active_faces != 0 {
                for nb_dir in TransitionFace::ALL {
                    let affected_t_faces = (old_spec.neighbor_faces[nb_dir.index()]
                        ^ new_spec.neighbor_faces[nb_dir.index()])
                        & active_faces;
                    if affected_t_faces == 0 {
                        continue;
                    }
                    let nb_axis = face_axis(nb_dir);
                    for t_face in TransitionFace::ALL {
                        if (affected_t_faces & t_face.bit()) == 0 || face_axis(t_face) == nb_axis {
                            continue;
                        }
                        if self
                            .lod_overlay
                            .has_refresh_on_edge(nb, transition_edge_bit(t_face, nb_dir))
                        {
                            return false;
                        }
                    }
                }
            }
        }
        self.is_transition_spec_change_surface_free(nb, old_spec, new_spec)
    }

    /// 精准判定已在屏粗节点 `nb` 在指定单面 `face`（含该面关联棱位）上的 `TransitionSpec` 变更是否权威无表面，
    /// 避免被 `nb` 其余无关远端面的待更新 `spec` 或无关整块刷新误拦。
    pub(super) fn is_delivered_spec_face_update_boundary_free(
        &self,
        nb: LodCoord,
        face: TransitionFace,
    ) -> bool {
        if nb.level == 0 || !self.needs_delivered_spec_update(nb) {
            return true;
        }
        let Some(old_spec) = self.delivered_spec(nb) else {
            return false;
        };
        let new_spec = self.lod_tree.transition_spec(nb);
        if old_spec == new_spec {
            return true;
        }
        let non_empty_on_screen = self.delivered_non_empty(nb);
        if ((old_spec.faces ^ new_spec.faces) & face.bit()) != 0 {
            if non_empty_on_screen && self.lod_overlay.has_refresh_on_face(nb, face.bit()) {
                return false;
            }
            let Some((min_v, max_excl_v)) = transition_face_influence_box(nb, face) else {
                return false;
            };
            return self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v);
        }
        let active_faces = old_spec.faces | new_spec.faces;
        if active_faces == 0 {
            return true;
        }
        let f_axis = face_axis(face);
        let nf_on_face_diff =
            old_spec.neighbor_faces[face.index()] ^ new_spec.neighbor_faces[face.index()];
        for perp in TransitionFace::ALL {
            if face_axis(perp) == f_axis {
                continue;
            }
            let edge_via_face_changed = (nf_on_face_diff & perp.bit() & active_faces) != 0;
            let edge_via_perp_changed = ((old_spec.neighbor_faces[perp.index()]
                ^ new_spec.neighbor_faces[perp.index()])
                & face.bit()
                & active_faces)
                != 0;
            if (edge_via_face_changed || edge_via_perp_changed)
                && non_empty_on_screen
                && self
                    .lod_overlay
                    .has_refresh_on_edge(nb, transition_edge_bit(face, perp))
            {
                return false;
            }
            if edge_via_face_changed {
                let Some((min_v, max_excl_v)) = transition_edge_influence_box(nb, perp, face)
                else {
                    return false;
                };
                if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                    return false;
                }
            }
            if edge_via_perp_changed {
                let Some((min_v, max_excl_v)) = transition_edge_influence_box(nb, face, perp)
                else {
                    return false;
                };
                if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                    return false;
                }
            }
        }
        true
    }

    /// 精准判定已在屏粗节点 `nb` 在共享棱 `(face_a, face_b)` 上的 `TransitionSpec` 棱位变更是否权威无表面，
    /// 避免共棱对角邻居因自身无关面的 `spec` 更新或无关整块刷新错误否决本侧空祖先退场。
    fn is_delivered_spec_edge_update_boundary_free(
        &self,
        nb: LodCoord,
        face_a: TransitionFace,
        face_b: TransitionFace,
    ) -> bool {
        if nb.level == 0 || !self.needs_delivered_spec_update(nb) {
            return true;
        }
        let Some(old_spec) = self.delivered_spec(nb) else {
            return false;
        };
        let new_spec = self.lod_tree.transition_spec(nb);
        if old_spec == new_spec {
            return true;
        }
        let active_faces = old_spec.faces | new_spec.faces;
        if active_faces == 0 {
            return true;
        }
        let edge_a_changed = ((old_spec.neighbor_faces[face_b.index()]
            ^ new_spec.neighbor_faces[face_b.index()])
            & face_a.bit()
            & active_faces)
            != 0;
        let edge_b_changed = ((old_spec.neighbor_faces[face_a.index()]
            ^ new_spec.neighbor_faces[face_a.index()])
            & face_b.bit()
            & active_faces)
            != 0;
        if (edge_a_changed || edge_b_changed)
            && self.delivered_non_empty(nb)
            && self
                .lod_overlay
                .has_refresh_on_edge(nb, transition_edge_bit(face_a, face_b))
        {
            return false;
        }
        if edge_a_changed {
            let Some((min_v, max_excl_v)) = transition_edge_influence_box(nb, face_a, face_b)
            else {
                return false;
            };
            if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                return false;
            }
        }
        if edge_b_changed {
            let Some((min_v, max_excl_v)) = transition_edge_influence_box(nb, face_b, face_a)
            else {
                return false;
            };
            if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                return false;
            }
        }
        true
    }

    fn is_transition_spec_change_surface_free(
        &self,
        nb: LodCoord,
        old_spec: TransitionSpec,
        new_spec: TransitionSpec,
    ) -> bool {
        if nb.level == 0 || old_spec == new_spec {
            return true;
        }
        let changed_faces = old_spec.faces ^ new_spec.faces;
        if changed_faces != 0 {
            for face in TransitionFace::ALL {
                if (changed_faces & face.bit()) == 0 {
                    continue;
                }
                let Some((min_v, max_excl_v)) = transition_face_influence_box(nb, face) else {
                    return false;
                };
                if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                    return false;
                }
            }
        }
        let active_faces = old_spec.faces | new_spec.faces;
        if active_faces != 0 {
            for nb_dir in TransitionFace::ALL {
                let nf_diff = old_spec.neighbor_faces[nb_dir.index()]
                    ^ new_spec.neighbor_faces[nb_dir.index()];
                let affected_t_faces = nf_diff & active_faces;
                if affected_t_faces == 0 {
                    continue;
                }
                let nb_axis = face_axis(nb_dir);
                for t_face in TransitionFace::ALL {
                    if (affected_t_faces & t_face.bit()) == 0 || face_axis(t_face) == nb_axis {
                        continue;
                    }
                    let Some((min_v, max_excl_v)) =
                        transition_edge_influence_box(nb, t_face, nb_dir)
                    else {
                        return false;
                    };
                    if !self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(super) fn is_contact_boundary_surface_free(&self, a: LodCoord, b: LodCoord) -> bool {
        let Some((min_v, max_excl_v)) = node_contact_influence_box(a, b) else {
            return false;
        };
        self.is_authoritative_box_uniform_surface_free(min_v, max_excl_v)
    }

    /// 纯内存、零 I/O 保守判定体素半开盒 `[min_v, max_excl_v)` 是否在权威体素数据中处于同一均匀无表面态。
    ///
    /// - 任一故障块、未同步存储故障、非单态程序化基线或未加载冷盘活跃表面脏块均保守返回 `false`；
    /// - 内存已驻留的活跃表面脏块精确校验交集子盒摘要，确保不把同块远端砖块误判为贴界，也不放过任何落入采样带的真实体素改动。
    fn is_authoritative_box_uniform_surface_free(
        &self,
        min_v: [i128; 3],
        max_excl_v: [i128; 3],
    ) -> bool {
        if min_v[0] >= max_excl_v[0] || min_v[1] >= max_excl_v[1] || min_v[2] >= max_excl_v[2] {
            return true;
        }
        let min_i64 = i128::from(i64::MIN);
        let max_excl_i64 = i128::from(i64::MAX) + 1;
        if min_v.iter().any(|&v| v < min_i64) || max_excl_v.iter().any(|&v| v > max_excl_i64) {
            return false;
        }
        if let Some(storage) = self.storage.as_deref()
            && storage.faulted_seq() != self.last_synced_storage_fault_seq
        {
            return false;
        }

        let max_incl_v = [max_excl_v[0] - 1, max_excl_v[1] - 1, max_excl_v[2] - 1];
        let edge = i128::from(CHUNK_EDGE);
        let cmin = ChunkCoord::new(
            min_v[0].div_euclid(edge) as i64,
            min_v[1].div_euclid(edge) as i64,
            min_v[2].div_euclid(edge) as i64,
        );
        let cmax = ChunkCoord::new(
            max_incl_v[0].div_euclid(edge) as i64,
            max_incl_v[1].div_euclid(edge) as i64,
            max_incl_v[2].div_euclid(edge) as i64,
        );
        if self.has_faulted_in_chunk_box(cmin, cmax) {
            return false;
        }

        let mut base_uniform = self
            .generator
            .coarse_uniform_y_range(min_v[1] as i64, max_incl_v[1] as i64);
        if base_uniform.is_none() {
            base_uniform = self
                .generator
                .uniform_sample_for_class(self.generator.classify_voxel_box(min_v, max_excl_v));
        }
        let Some(base_sample) = base_uniform else {
            return false;
        };
        if base_sample.block != BlockId(0) {
            return false;
        }
        if self.active_surface_dirty_l0.is_empty() {
            return true;
        }

        let check_dirty_chunk = |cc: ChunkCoord| -> bool {
            let Some(origin) = cc.origin_voxel() else {
                return false;
            };
            let sub_min = [
                min_v[0].max(i128::from(origin[0])),
                min_v[1].max(i128::from(origin[1])),
                min_v[2].max(i128::from(origin[2])),
            ];
            let sub_max_excl = [
                max_excl_v[0].min(i128::from(origin[0]) + edge),
                max_excl_v[1].min(i128::from(origin[1]) + edge),
                max_excl_v[2].min(i128::from(origin[2]) + edge),
            ];
            if sub_max_excl[0] <= sub_min[0]
                || sub_max_excl[1] <= sub_min[1]
                || sub_max_excl[2] <= sub_min[2]
            {
                return true;
            }
            if !self.vdb_present.contains(&cc) {
                return false;
            }
            let sub_dims = [
                (sub_max_excl[0] - sub_min[0]) as u32,
                (sub_max_excl[1] - sub_min[1]) as u32,
                (sub_max_excl[2] - sub_min[2]) as u32,
            ];
            let sub = self.vdb.query_box_summary(
                [sub_min[0] as i64, sub_min[1] as i64, sub_min[2] as i64],
                sub_dims,
            );
            match sub.state {
                RegionState::Empty => base_sample.natural == NaturalSample::AIR,
                RegionState::Solid(s) => s.natural == base_sample.natural && s.block == BlockId(0),
                RegionState::Mixed => false,
            }
        };

        let dx = (i128::from(cmax.x) - i128::from(cmin.x) + 1).max(0) as u128;
        let dy = (i128::from(cmax.y) - i128::from(cmin.y) + 1).max(0) as u128;
        let dz = (i128::from(cmax.z) - i128::from(cmin.z) + 1).max(0) as u128;
        let box_chunks = dx.saturating_mul(dy).saturating_mul(dz);
        if box_chunks <= self.active_surface_dirty_l0.len() as u128 {
            for cz in cmin.z..=cmax.z {
                for cy in cmin.y..=cmax.y {
                    for cx in cmin.x..=cmax.x {
                        let cc = ChunkCoord::new(cx, cy, cz);
                        if self.active_surface_dirty_l0.contains(&cc) && !check_dirty_chunk(cc) {
                            return false;
                        }
                    }
                }
            }
        } else {
            for &cc in &self.active_surface_dirty_l0 {
                if cc.x >= cmin.x
                    && cc.x <= cmax.x
                    && cc.y >= cmin.y
                    && cc.y <= cmax.y
                    && cc.z >= cmin.z
                    && cc.z <= cmax.z
                    && !check_dirty_chunk(cc)
                {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn release_refinement_tracked(
        &mut self,
        anc: LodCoord,
        install_entries: &mut Vec<(LodCoord, Arc<SurfaceGeometry>, SwapInstallRollback)>,
        unload_entries: &mut Vec<(LodCoord, SwapUnloadRollback)>,
    ) {
        self.release_staged_descendants_tracked(anc, install_entries, unload_entries);
        self.remove_stale_delivered(anc);
        let prev_refresh = (anc.level > 0)
            .then(|| self.lod_overlay.refresh_state(anc))
            .flatten();
        if let Some(prev_delivered) = self.remove_delivered(anc) {
            self.release_unloaded_l0(anc);
            if anc.level > 0 {
                self.lod_overlay.clear_refresh(anc);
            }
            unload_entries.push((
                anc,
                SwapUnloadRollback {
                    delivered: prev_delivered,
                    refresh: prev_refresh,
                },
            ));
        }
    }

    pub(super) fn release_staged_descendants_tracked(
        &mut self,
        lod: LodCoord,
        install_entries: &mut Vec<(LodCoord, Arc<SurfaceGeometry>, SwapInstallRollback)>,
        unload_entries: &mut Vec<(LodCoord, SwapUnloadRollback)>,
    ) {
        if self.is_desired(lod) {
            if !self.is_staged_current(lod) {
                self.remove_staged_and_release_l0(lod);
                return;
            }
            if let Some(staged) = self.staged_meshes.remove(&lod) {
                let prev_delivered = self.delivered_node(lod).map(|delivered| {
                    let refresh = (lod.level > 0)
                        .then(|| self.lod_overlay.refresh_state(lod))
                        .flatten();
                    SwapUnloadRollback { delivered, refresh }
                });
                self.remove_stale_delivered(lod);
                self.upsert_delivered(
                    lod,
                    DeliveredNode::new(staged.key, !staged.geometry.is_empty()),
                );
                if lod.level > 0 {
                    if let Some(content_rev) = staged.key.coarse_content_rev() {
                        self.lod_overlay
                            .complete_refresh_if_matches(lod, content_rev);
                    }
                    self.on_lod_refresh_completed(lod);
                }
                install_entries.push((
                    lod,
                    staged.geometry,
                    SwapInstallRollback {
                        key: staged.key,
                        prev_delivered,
                    },
                ));
                self.unload_stale_descendants_tracked(lod, unload_entries);
                self.transitions
                    .wake_action_waiters(TransitionAction::Deliver(lod));
            }
            return;
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return;
        }
        for child in lod.children() {
            self.release_staged_descendants_tracked(child, install_entries, unload_entries);
        }
    }

    pub(in crate::streamer) fn unload_stale_descendants(
        &mut self,
        anc: LodCoord,
        sink: &mut EventSink<'_>,
    ) {
        let mut unload_entries = Vec::new();
        self.unload_stale_descendants_tracked(anc, &mut unload_entries);
        for (coord, _) in unload_entries {
            sink.push(WorldEvent::MeshUnloaded(coord));
        }
    }

    pub(super) fn unload_stale_descendants_tracked(
        &mut self,
        anc: LodCoord,
        unload_entries: &mut Vec<(LodCoord, SwapUnloadRollback)>,
    ) {
        if anc.level == 0 || self.stale_ancestor_count(anc) == 0 {
            return;
        }
        let mut descendants = Vec::new();
        self.collect_stale_descendants_under(anc, &mut descendants);
        for d in descendants {
            self.remove_stale_delivered(d);
            let prev_refresh = (d.level > 0)
                .then(|| self.lod_overlay.refresh_state(d))
                .flatten();
            if let Some(prev_delivered) = self.remove_delivered(d) {
                self.release_unloaded_l0(d);
                if d.level > 0 {
                    self.lod_overlay.clear_refresh(d);
                }
                unload_entries.push((
                    d,
                    SwapUnloadRollback {
                        delivered: prev_delivered,
                        refresh: prev_refresh,
                    },
                ));
            }
        }
    }

    fn collect_stale_descendants_under(&self, node: LodCoord, out: &mut Vec<LodCoord>) {
        if node.level == 0 || self.stale_ancestor_count(node) == 0 {
            return;
        }
        for child in node.children() {
            if self.stale_delivered.contains(&child) {
                out.push(child);
            }
            if child.level > 0 && self.stale_ancestor_count(child) > 0 {
                self.collect_stale_descendants_under(child, out);
            }
        }
    }

    pub(in crate::streamer) fn push_mesh_ready_event(
        &mut self,
        lod: LodCoord,
        geom: Arc<SurfaceGeometry>,
        sink: &mut EventSink<'_>,
    ) {
        sink.push(WorldEvent::MeshReady {
            coord: lod,
            geometry: geom,
        });
    }

    fn release_unloaded_l0(&mut self, lod: LodCoord) {
        if lod.level == 0 {
            self.release_visual_l0_geometry(lod.coord);
        }
    }

    pub(super) fn push_mesh_unloaded_event(&mut self, lod: LodCoord, sink: &mut EventSink<'_>) {
        self.release_unloaded_l0(lod);
        if lod.level > 0 && !self.is_in_pending_swap_rollback(lod) {
            self.lod_overlay.clear_refresh(lod);
        }
        sink.push(WorldEvent::MeshUnloaded(lod));
    }

    pub(in crate::streamer) fn emit_mesh_unloaded_pending(&mut self, lod: LodCoord) {
        self.release_unloaded_l0(lod);
        if lod.level > 0 && !self.is_in_pending_swap_rollback(lod) {
            self.lod_overlay.clear_refresh(lod);
        }
        self.pending_events
            .push(PendingEvent::Other(WorldEvent::MeshUnloaded(lod)));
    }

    pub(in crate::streamer) fn first_unready_desired_descendant(
        &self,
        lod: LodCoord,
    ) -> Option<LodCoord> {
        if self.is_desired(lod) {
            let ready = self.is_delivered(lod)
                || self.is_staged_current(lod)
                || (lod.level == 0 && self.is_chunk_faulted(lod.coord));
            return (!ready).then_some(lod);
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return None;
        }
        for child in lod.children() {
            if let Some(missing) = self.first_unready_desired_descendant(child) {
                return Some(missing);
            }
        }
        None
    }

    #[inline]
    pub(in crate::streamer) fn overlaps_desired_space(&self, lod: LodCoord) -> bool {
        self.lod_tree.overlaps_desired_space(lod)
    }

    /// 白盒测试不变量核对：将全部增量过渡索引（`stale_ancestor_counts`、`empty_stale_refine_candidates`、
    /// `pending_spec_updates` 与 `pending_lod` 去重集合）与全表真值逐项比对，校验交付键层级一致性，
    /// 并核查无漏放行的就绪簇。
    #[cfg(test)]
    pub(in crate::streamer) fn assert_transition_index_consistent(&self) {
        for (coord, node) in &self.delivered[0] {
            assert!(
                !matches!(node.key, DeliveryKey::Coarse { .. }),
                "delivered[0] 节点 {coord:?} 不得携带 Coarse 交付键"
            );
        }
        for lvl in 1..=MAX_LOD_LEVEL {
            for (&coord, node) in &self.delivered[lvl as usize] {
                let lod = LodCoord::new(lvl, coord);
                let DeliveryKey::Coarse { content_rev, .. } = node.key else {
                    panic!(
                        "delivered[{lvl}] 节点 {coord:?} 必须携带 Coarse 交付键，实得 {:?}",
                        node.key
                    );
                };
                assert!(
                    content_rev <= self.lod_overlay.content_rev(lod),
                    "delivered[{lvl}] 节点 {coord:?} 的 content_rev({content_rev}) 不得超前于权威代次({})",
                    self.lod_overlay.content_rev(lod)
                );
            }
        }
        for (&lod, staged) in &self.staged_meshes {
            assert_eq!(
                lod.level == 0,
                !matches!(staged.key, DeliveryKey::Coarse { .. }),
                "staged_meshes 节点 {lod:?} 的 DeliveryKey 变体必须与层级一致"
            );
        }
        for (&coord, meta) in &self.in_flight_mesh {
            assert!(
                !matches!(
                    meta.key,
                    DeliveryKey::Coarse { .. } | DeliveryKey::L0Pruned { .. }
                ),
                "in_flight_mesh 节点 {coord:?} 交付键非法: {:?}",
                meta.key
            );
        }
        for (&lod, meta) in &self.in_flight_lod {
            assert!(
                lod.level > 0 && matches!(meta.key, DeliveryKey::Coarse { .. }),
                "in_flight_lod 节点 {lod:?} 必须携带 Coarse 交付键"
            );
        }

        let mut expected_anc_counts: HashMap<LodCoord, u32> = HashMap::new();
        let mut expected_empty_candidates: HashSet<LodCoord> = HashSet::new();
        for &d in &self.stale_delivered {
            if d.level > 0 && !self.delivered_non_empty(d) {
                expected_empty_candidates.insert(d);
            }
            let mut cur = d;
            while cur.level < MAX_LOD_LEVEL {
                cur = cur.parent();
                *expected_anc_counts.entry(cur).or_insert(0) += 1;
            }
        }
        assert_eq!(
            self.stale_ancestor_counts, expected_anc_counts,
            "stale_ancestor_counts 必须与 stale_delivered 逐项一致"
        );
        assert_eq!(
            self.empty_stale_refine_candidates, expected_empty_candidates,
            "empty_stale_refine_candidates 必须与空覆盖 stale 粗节点集合一致"
        );

        let mut expected_pending_specs: HashSet<LodCoord> = HashSet::new();
        for lvl in 1..=MAX_LOD_LEVEL {
            for &coord in self.delivered[lvl as usize].keys() {
                let lod = LodCoord::new(lvl, coord);
                if self.needs_delivered_spec_update(lod) {
                    expected_pending_specs.insert(lod);
                }
            }
        }
        assert_eq!(
            self.pending_spec_updates, expected_pending_specs,
            "pending_spec_updates 必须与已交付粗块中 needs_delivered_spec_update 全集逐项一致"
        );
        self.pending_lod.assert_consistent();

        // 若当前无待处理增量脏项，全表扫描复核不得存在任何可释放的簇、可退场空祖先或可晋升 spec。
        if !self.transitions.has_pending_work() {
            let mut scratch = ClusterScratch::default();
            for &stale in &self.stale_delivered {
                if let Some(anc) = self.find_desired_ancestor(stale) {
                    assert!(
                        !self.is_delivered(anc),
                        "存在漏卸载的已覆盖 stale 节点 {stale:?} (anc={anc:?})"
                    );
                } else if self.is_eligible_refine(stale) {
                    assert_ne!(
                        self.try_collect_ready_cluster(
                            TransitionAction::Refine(stale),
                            &mut scratch,
                        ),
                        ClusterAttempt::Ready,
                        "存在漏放行的就绪 Refine({stale:?})"
                    );
                } else {
                    panic!("存在漏卸载的无替代 stale 节点 {stale:?}");
                }
            }
            for &lod in self.staged_meshes.keys() {
                assert!(
                    self.is_desired(lod),
                    "staged_meshes 存在漏清理的非期望节点 {lod:?}"
                );
                assert!(
                    self.is_staged_current(lod),
                    "staged_meshes 存在漏清理的过期/失配交付键节点 {lod:?} (staged={:?}, target={:?})",
                    self.staged_key(lod),
                    self.desired_delivery_key(lod),
                );
                if !self.is_delivered(lod) {
                    if self.find_delivered_ancestor(lod).is_none() {
                        assert_ne!(
                            self.try_collect_ready_cluster(
                                TransitionAction::Deliver(lod),
                                &mut scratch,
                            ),
                            ClusterAttempt::Ready,
                            "存在漏放行的就绪 Deliver({lod:?})"
                        );
                    }
                } else if self.needs_delivered_spec_update(lod) {
                    assert_ne!(
                        self.try_collect_ready_cluster(
                            TransitionAction::UpdateSpec(lod),
                            &mut scratch,
                        ),
                        ClusterAttempt::Ready,
                        "存在漏放行的就绪 UpdateSpec({lod:?})"
                    );
                } else {
                    panic!("staged_meshes 存在漏消费的同 spec 已交付节点 {lod:?}");
                }
            }
        }
    }
}
