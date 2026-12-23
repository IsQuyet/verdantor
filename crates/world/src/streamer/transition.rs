//! LOD 原子换挡依赖闭包、过渡面/棱影响盒、空祖先安全退场与待发换挡回滚。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use mesher::{SurfaceGeometry, TransitionFace, TransitionSpec};
use voxel::{BlockId, CHUNK_EDGE, ChunkCoord, NaturalSample, RegionState};

use super::{EditedVoxels, MeshSwapBatch, WorldEvent, WorldStreamer, world_distance_sq};
use crate::{lod::LodCoord, lod_overlay::LodRefreshState, lod_tree::TRANSITION_FACE_DIRS};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum TransitionAction {
    Refine(LodCoord),
    Deliver(LodCoord),
    UpdateSpec(LodCoord),
}

#[derive(Default)]
struct ClusterScratch {
    cluster: Vec<TransitionAction>,
    visited: HashSet<TransitionAction>,
    queue: Vec<TransitionAction>,
    /// 单轮（两次状态变更之间）已确证因依赖未就绪而不可释放的动作集合，消除失败巨团的 O(N²) 重复 BFS。
    known_blocked: HashSet<TransitionAction>,
    /// 本次簇搜索记录的反向依赖边 `dep -> [act, ...]`，命中未就绪点时仅精确回溯标黑可达祖先（不误伤无关就绪分支）。
    rev_edges: HashMap<TransitionAction, Vec<TransitionAction>>,
    back_queue: Vec<TransitionAction>,
}

impl ClusterScratch {
    fn mark_blocked_ancestors(&mut self, start: TransitionAction) {
        self.back_queue.clear();
        if self.known_blocked.insert(start) {
            self.back_queue.push(start);
        }
        while let Some(node) = self.back_queue.pop() {
            if let Some(parents) = self.rev_edges.get(&node) {
                for &parent in parents {
                    if self.known_blocked.insert(parent) {
                        self.back_queue.push(parent);
                    }
                }
            }
        }
    }
}

#[inline]
pub(super) const fn opposite_face(face: TransitionFace) -> TransitionFace {
    match face {
        TransitionFace::NegX => TransitionFace::PosX,
        TransitionFace::PosX => TransitionFace::NegX,
        TransitionFace::NegY => TransitionFace::PosY,
        TransitionFace::PosY => TransitionFace::NegY,
        TransitionFace::NegZ => TransitionFace::PosZ,
        TransitionFace::PosZ => TransitionFace::NegZ,
    }
}

#[inline]
const fn face_axis(face: TransitionFace) -> usize {
    match face {
        TransitionFace::NegX | TransitionFace::PosX => 0,
        TransitionFace::NegY | TransitionFace::PosY => 1,
        TransitionFace::NegZ | TransitionFace::PosZ => 2,
    }
}

#[inline]
const fn face_is_pos(face: TransitionFace) -> bool {
    matches!(
        face,
        TransitionFace::PosX | TransitionFace::PosY | TransitionFace::PosZ
    )
}

#[inline]
const fn offset_to_face(dx: i64, dy: i64, dz: i64) -> Option<TransitionFace> {
    match (dx, dy, dz) {
        (-1, 0, 0) => Some(TransitionFace::NegX),
        (1, 0, 0) => Some(TransitionFace::PosX),
        (0, -1, 0) => Some(TransitionFace::NegY),
        (0, 1, 0) => Some(TransitionFace::PosY),
        (0, 0, -1) => Some(TransitionFace::NegZ),
        (0, 0, 1) => Some(TransitionFace::PosZ),
        _ => None,
    }
}

/// 将两条垂直面交棱规范映射为 12 位唯一棱掩码（对称且独立于顺序）。
#[inline]
pub(super) const fn transition_edge_bit(face_a: TransitionFace, face_b: TransitionFace) -> u16 {
    let ax_a = face_axis(face_a);
    let ax_b = face_axis(face_b);
    if ax_a == ax_b {
        return 0;
    }
    let (lo_ax, hi_ax, lo_pos, hi_pos) = if ax_a < ax_b {
        (ax_a, ax_b, face_is_pos(face_a), face_is_pos(face_b))
    } else {
        (ax_b, ax_a, face_is_pos(face_b), face_is_pos(face_a))
    };
    let group = match (lo_ax, hi_ax) {
        (0, 1) => 0_u32,
        (0, 2) => 1_u32,
        _ => 2_u32,
    };
    let slot = group * 4 + ((lo_pos as u32) << 1) + (hi_pos as u32);
    1_u16 << slot
}

const ALL_TRANSITION_FACES_MASK: u8 = 0b0011_1111;
const ALL_TRANSITION_EDGES_MASK: u16 = 0x0FFF;

/// 逐格精确计算本次体素编辑对粗节点 `lod` 的采样带与共享面/共享棱影响掩码：
/// - 满足集合并同态 `impact(E1 ∪ E2) == impact(E1) | impact(E2)`，无任何批量压缩阈值或分批依赖；
/// - 若没有任何修改体素落入 `lod` 的真实采样带，返回 `None`；
/// - 否则返回 `Some((dirty_face_mask, dirty_edge_mask))`，与 `transition_face_influence_box` /
///   `transition_edge_influence_box` 逐格严格等价。
pub(super) fn compute_lod_edit_impact(
    lod: LodCoord,
    edited: EditedVoxels<'_>,
) -> Option<(u8, u16)> {
    if lod.level == 0 {
        return None;
    }
    let Some((origin, step, span)) = lod_voxel_span_i128(lod) else {
        return Some((ALL_TRANSITION_FACES_MASK, ALL_TRANSITION_EDGES_MASK));
    };
    let half = step >> 1;
    let fine_half = half >> 1;
    let inner = 3 * step + half;
    let tang_neg = 2 * step + half;
    let tang_pos = step + half + 1;
    let outer_pos = 3 * half + fine_half + 1;

    let band_lo = [
        origin[0] - tang_neg,
        origin[1] - tang_neg,
        origin[2] - tang_neg,
    ];
    let band_hi = [
        origin[0] + span + outer_pos,
        origin[1] + span + outer_pos,
        origin[2] + span + outer_pos,
    ];
    let tang_hi = [
        origin[0] + span + tang_pos,
        origin[1] + span + tang_pos,
        origin[2] + span + tang_pos,
    ];
    let neg_hi = [
        origin[0] + inner + 1,
        origin[1] + inner + 1,
        origin[2] + inner + 1,
    ];
    let pos_lo = [
        origin[0] + span - inner,
        origin[1] + span - inner,
        origin[2] + span - inner,
    ];

    let mut touched_band = false;
    let mut face_mask = 0_u8;
    let mut edge_mask = 0_u16;

    let mut visit = |v: [i64; 3]| -> bool {
        let p = [i128::from(v[0]), i128::from(v[1]), i128::from(v[2])];
        if p[0] < band_lo[0]
            || p[0] >= band_hi[0]
            || p[1] < band_lo[1]
            || p[1] >= band_hi[1]
            || p[2] < band_lo[2]
            || p[2] >= band_hi[2]
        {
            return false;
        }
        touched_band = true;

        let in_tang = [p[0] < tang_hi[0], p[1] < tang_hi[1], p[2] < tang_hi[2]];
        let in_neg = [p[0] < neg_hi[0], p[1] < neg_hi[1], p[2] < neg_hi[2]];
        let in_pos = [p[0] >= pos_lo[0], p[1] >= pos_lo[1], p[2] >= pos_lo[2]];

        if in_tang[1] && in_tang[2] {
            if in_neg[0] {
                face_mask |= TransitionFace::NegX.bit();
            }
            if in_pos[0] {
                face_mask |= TransitionFace::PosX.bit();
            }
        }
        if in_tang[0] && in_tang[2] {
            if in_neg[1] {
                face_mask |= TransitionFace::NegY.bit();
            }
            if in_pos[1] {
                face_mask |= TransitionFace::PosY.bit();
            }
        }
        if in_tang[0] && in_tang[1] {
            if in_neg[2] {
                face_mask |= TransitionFace::NegZ.bit();
            }
            if in_pos[2] {
                face_mask |= TransitionFace::PosZ.bit();
            }
        }

        if in_tang[2] {
            if in_neg[0] && in_neg[1] {
                edge_mask |= transition_edge_bit(TransitionFace::NegX, TransitionFace::NegY);
            }
            if in_neg[0] && in_pos[1] {
                edge_mask |= transition_edge_bit(TransitionFace::NegX, TransitionFace::PosY);
            }
            if in_pos[0] && in_neg[1] {
                edge_mask |= transition_edge_bit(TransitionFace::PosX, TransitionFace::NegY);
            }
            if in_pos[0] && in_pos[1] {
                edge_mask |= transition_edge_bit(TransitionFace::PosX, TransitionFace::PosY);
            }
        }
        if in_tang[1] {
            if in_neg[0] && in_neg[2] {
                edge_mask |= transition_edge_bit(TransitionFace::NegX, TransitionFace::NegZ);
            }
            if in_neg[0] && in_pos[2] {
                edge_mask |= transition_edge_bit(TransitionFace::NegX, TransitionFace::PosZ);
            }
            if in_pos[0] && in_neg[2] {
                edge_mask |= transition_edge_bit(TransitionFace::PosX, TransitionFace::NegZ);
            }
            if in_pos[0] && in_pos[2] {
                edge_mask |= transition_edge_bit(TransitionFace::PosX, TransitionFace::PosZ);
            }
        }
        if in_tang[0] {
            if in_neg[1] && in_neg[2] {
                edge_mask |= transition_edge_bit(TransitionFace::NegY, TransitionFace::NegZ);
            }
            if in_neg[1] && in_pos[2] {
                edge_mask |= transition_edge_bit(TransitionFace::NegY, TransitionFace::PosZ);
            }
            if in_pos[1] && in_neg[2] {
                edge_mask |= transition_edge_bit(TransitionFace::PosY, TransitionFace::NegZ);
            }
            if in_pos[1] && in_pos[2] {
                edge_mask |= transition_edge_bit(TransitionFace::PosY, TransitionFace::PosZ);
            }
        }

        face_mask == ALL_TRANSITION_FACES_MASK && edge_mask == ALL_TRANSITION_EDGES_MASK
    };

    let any_input = match edited {
        EditedVoxels::Points(pts) => {
            for &v in pts {
                if visit(v) {
                    break;
                }
            }
            !pts.is_empty()
        }
        EditedVoxels::UndoEntries(entries) => {
            for e in entries {
                if visit([e.world.x, e.world.y, e.world.z]) {
                    break;
                }
            }
            !entries.is_empty()
        }
    };
    if !any_input {
        return Some((ALL_TRANSITION_FACES_MASK, ALL_TRANSITION_EDGES_MASK));
    }
    touched_band.then_some((face_mask, edge_mask))
}

#[inline]
fn lod_voxel_span_i128(lod: LodCoord) -> Option<([i128; 3], i128, i128)> {
    let origin = lod.origin_voxel()?;
    let step = 1_i128 << lod.level;
    let span = i128::from(CHUNK_EDGE) * step;
    Some((
        [
            i128::from(origin[0]),
            i128::from(origin[1]),
            i128::from(origin[2]),
        ],
        step,
        span,
    ))
}

#[inline]
const fn face_normal_voxel_range(
    origin: i128,
    span: i128,
    step: i128,
    face: TransitionFace,
) -> (i128, i128) {
    let half = step >> 1;
    let fine_half = half >> 1;
    let inner_margin = 3 * step + half;
    if face_is_pos(face) {
        let face_pos = origin + span;
        // 粗块正侧 Halo 延伸 `step + half`，相邻细子块内侧延伸 `3*half + fine_half`。
        let outer_pos = 3 * half + fine_half;
        (face_pos - inner_margin, face_pos + outer_pos + 1)
    } else {
        let face_pos = origin;
        // 粗块负侧 Halo 延伸 `2*step + half`（已严格涵盖相邻细子块内侧采样带）。
        let outer_neg = 2 * step + half;
        (face_pos - outer_neg, face_pos + inner_margin + 1)
    }
}

/// 计算粗节点 `lod`（`level >= 1`）在过渡面 `face` 发生变化时的双侧完整采样带与过渡模板影响半开体素盒。
///
/// 覆盖规则网格内缩层（`0..=1` / `31..=32` 粗格）、`36³` 粗 Halo + 27-tap 半步、`69×69×3` 细过渡板条、
/// `34³` 硬方块 Halo 以及共享面外侧相邻细子块对应采样带。
fn transition_face_influence_box(
    lod: LodCoord,
    face: TransitionFace,
) -> Option<([i128; 3], [i128; 3])> {
    if lod.level == 0 {
        return None;
    }
    let (origin, step, span) = lod_voxel_span_i128(lod)?;
    let half = step >> 1;
    let tang_neg = 2 * step + half;
    let tang_pos = step + half + 1;
    let axis = face_axis(face);
    let (n_lo, n_hi) = face_normal_voxel_range(origin[axis], span, step, face);
    let mut min_v = [0_i128; 3];
    let mut max_excl_v = [0_i128; 3];
    for i in 0..3 {
        if i == axis {
            min_v[i] = n_lo;
            max_excl_v[i] = n_hi;
        } else {
            min_v[i] = origin[i] - tang_neg;
            max_excl_v[i] = origin[i] + span + tang_pos;
        }
    }
    Some((min_v, max_excl_v))
}

/// 计算粗节点 `lod`（`level >= 1`）在两条垂直面共享棱边（含两端角点）处的双侧完整采样带与过渡模板影响半开体素盒。
fn transition_edge_influence_box(
    lod: LodCoord,
    face_a: TransitionFace,
    face_b: TransitionFace,
) -> Option<([i128; 3], [i128; 3])> {
    if lod.level == 0 {
        return None;
    }
    let axis_a = face_axis(face_a);
    let axis_b = face_axis(face_b);
    if axis_a == axis_b {
        return None;
    }
    let (origin, step, span) = lod_voxel_span_i128(lod)?;
    let half = step >> 1;
    let tang_neg = 2 * step + half;
    let tang_pos = step + half + 1;
    let (a_lo, a_hi) = face_normal_voxel_range(origin[axis_a], span, step, face_a);
    let (b_lo, b_hi) = face_normal_voxel_range(origin[axis_b], span, step, face_b);
    let mut min_v = [0_i128; 3];
    let mut max_excl_v = [0_i128; 3];
    for i in 0..3 {
        if i == axis_a {
            min_v[i] = a_lo;
            max_excl_v[i] = a_hi;
        } else if i == axis_b {
            min_v[i] = b_lo;
            max_excl_v[i] = b_hi;
        } else {
            min_v[i] = origin[i] - tang_neg;
            max_excl_v[i] = origin[i] + span + tang_pos;
        }
    }
    Some((min_v, max_excl_v))
}

/// 计算两个相邻节点（共面、共棱或共角）接触边界处的双侧完整采样带半开体素盒。
fn node_contact_influence_box(a: LodCoord, b: LodCoord) -> Option<([i128; 3], [i128; 3])> {
    let (a_o, a_step, a_span) = lod_voxel_span_i128(a)?;
    let (b_o, b_step, b_span) = lod_voxel_span_i128(b)?;
    let step = a_step.max(b_step);
    let half = step >> 1;
    let margin = 3 * step + half;
    let mut min_v = [0_i128; 3];
    let mut max_excl_v = [0_i128; 3];
    for i in 0..3 {
        let lo = a_o[i].max(b_o[i]);
        let hi = (a_o[i] + a_span).min(b_o[i] + b_span);
        if lo > hi {
            return None;
        }
        min_v[i] = lo - margin;
        max_excl_v[i] = hi + margin + 1;
    }
    Some((min_v, max_excl_v))
}

impl WorldStreamer {
    /// 对 `pending_events` 中受影响的待发 `MeshSwap` 做严格分类处理：
    /// - 历史已卸载块或自身故障块仅更新批次载荷为 `empty_geometry`，严禁复活已释放槽位或碰撞体；
    /// - 仍在活跃视觉切面且已有最新有效几何的成员原地替换为最新 `Arc`；
    /// - 仍在活跃视觉切面但缺有效结果（待异步重算）的成员绝不冒充为 `empty_geometry` 照发父卸载，
    ///   而是将整批尚未发出的 `MeshSwap` 回退至 `staged_meshes` 与 `stale_delivered`，待异步结果齐备再原子换挡。
    pub(super) fn reconcile_pending_mesh_swaps(
        &mut self,
        affected: &HashSet<ChunkCoord>,
        fresh_visuals: &HashMap<ChunkCoord, Arc<SurfaceGeometry>>,
        updated_meshes: Option<&mut Vec<(LodCoord, Arc<SurfaceGeometry>)>>,
    ) {
        if self.pending_events.is_empty() || affected.is_empty() {
            return;
        }
        let old_events = std::mem::take(&mut self.pending_events);
        let mut new_events = Vec::with_capacity(old_events.len());
        let mut rolled_back_lods: HashSet<LodCoord> = HashSet::new();
        let mut in_place_updated_l0: HashSet<ChunkCoord> = HashSet::new();
        let mut requeued_gen = false;

        for ev in old_events {
            let WorldEvent::MeshSwap(mut batch) = ev else {
                new_events.push(ev);
                continue;
            };

            let mut touches_affected = false;
            let mut needs_rollback = false;
            for (lod, _) in &batch.install {
                if lod.level != 0 || !affected.contains(&lod.coord) {
                    continue;
                }
                touches_affected = true;
                let coord = lod.coord;
                let has_fresh = fresh_visuals.contains_key(&coord)
                    || (self.neighborhood_faulted_mask(coord) == 0
                        && self.is_l0_slot_complete_and_valid(coord));
                if has_fresh || self.is_chunk_faulted(coord) {
                    continue;
                }
                let active_in_cut = self.is_desired(*lod) || self.delivered[0].contains(&coord);
                if active_in_cut {
                    needs_rollback = true;
                    break;
                }
            }

            if !touches_affected {
                new_events.push(WorldEvent::MeshSwap(batch));
                continue;
            }

            if needs_rollback {
                requeued_gen |= self.rollback_pending_mesh_swap(
                    batch,
                    affected,
                    fresh_visuals,
                    &mut rolled_back_lods,
                );
                continue;
            }

            for (lod, geom) in &mut batch.install {
                if lod.level != 0 || !affected.contains(&lod.coord) {
                    continue;
                }
                let coord = lod.coord;
                if let Some(fresh) = fresh_visuals.get(&coord) {
                    *geom = Arc::clone(fresh);
                    in_place_updated_l0.insert(coord);
                } else if self.neighborhood_faulted_mask(coord) == 0
                    && self.is_l0_slot_complete_and_valid(coord)
                {
                    *geom = Arc::clone(&self.l0_geometries[&coord].geometry);
                    in_place_updated_l0.insert(coord);
                } else {
                    *geom = Arc::clone(&self.empty_geometry);
                }
            }
            new_events.push(WorldEvent::MeshSwap(batch));
        }

        if !rolled_back_lods.is_empty() || !in_place_updated_l0.is_empty() {
            new_events.retain(|ev| match ev {
                WorldEvent::MeshReady { coord, .. } => {
                    !rolled_back_lods.contains(coord)
                        && !(coord.level == 0 && in_place_updated_l0.contains(&coord.coord))
                }
                _ => true,
            });
            if let Some(updated) = updated_meshes {
                updated.retain(|(lod, _)| !rolled_back_lods.contains(lod));
            }
        }
        if requeued_gen {
            self.sort_pending_gen();
        }
        self.pending_events = new_events;
    }

    fn rollback_pending_mesh_swap(
        &mut self,
        batch: MeshSwapBatch,
        affected: &HashSet<ChunkCoord>,
        fresh_visuals: &HashMap<ChunkCoord, Arc<SurfaceGeometry>>,
        rolled_back_lods: &mut HashSet<LodCoord>,
    ) -> bool {
        let mut requeued_gen = false;
        let mut requeued_lod = false;
        // 1. 恢复尚未发送给客户端的待卸载旧节点（其在客户端屏幕上仍然完整在屏）。
        for &u in &batch.unload {
            self.insert_delivered(u);
            if u.level > 0 {
                if self.pending_swap_unloaded_non_empty.remove(&u) {
                    self.delivered_non_empty_lod.insert(u);
                }
                if let Some(prev_refresh) = self.pending_swap_unloaded_refreshes.remove(&u) {
                    self.lod_overlay.merge_or_restore_refresh(u, prev_refresh);
                }
            }
            if !self.is_desired(u) {
                self.stale_delivered.insert(u);
            }
        }

        // 2. 撤销本批次中尚未发出的安装项并回退至暂存等待齐备。
        for (lod, geom) in batch.install {
            let is_spec_update = lod.level > 0
                && !batch.unload.iter().any(|&u| {
                    (u.level > lod.level && lod.has_ancestor(u))
                        || (u.level < lod.level && u.has_ancestor(lod))
                });
            if is_spec_update {
                let spec = self
                    .delivered_lod_specs
                    .remove(&lod)
                    .unwrap_or_else(|| self.lod_tree.transition_spec(lod));
                if self.is_desired(lod) {
                    if self.lod_overlay.has_refresh(lod) {
                        // 已被编辑标为待刷新的粗节点严禁把编辑前旧几何复活进 staged_meshes，
                        // 维持 delivered_lod_specs 移除后的换批栅栏并确保刷新任务在队列中。
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        self.staged_lod_refresh_revs.remove(&lod);
                        if !self.in_flight_lod.contains_key(&lod)
                            && !self.pending_lod.iter().any(|&(_, c)| c == lod)
                        {
                            self.pending_lod
                                .push((world_distance_sq(self.focus_chunk, lod), lod));
                            requeued_lod = true;
                        }
                    } else if !self.in_flight_lod.contains_key(&lod) {
                        self.staged_meshes.insert(lod, geom);
                        self.staged_lod_specs.insert(lod, spec);
                        self.staged_lod_refresh_revs.remove(&lod);
                    }
                }
                continue;
            }

            let prev_spec = if lod.level > 0 {
                self.delivered_lod_specs.get(&lod).copied()
            } else {
                None
            };
            let _ = self.remove_delivered(lod);
            self.stale_delivered.remove(&lod);
            rolled_back_lods.insert(lod);

            if !self.is_desired(lod) {
                if lod.level == 0 {
                    self.release_visual_l0_geometry(lod.coord);
                }
                continue;
            }

            if lod.level == 0 {
                let coord = lod.coord;
                if affected.contains(&coord) {
                    if let Some(fresh) = fresh_visuals.get(&coord) {
                        self.staged_meshes.insert(lod, Arc::clone(fresh));
                        self.staged_lod_specs.remove(&lod);
                    } else if self.neighborhood_faulted_mask(coord) == 0
                        && self.is_l0_slot_complete_and_valid(coord)
                    {
                        let valid_geom = Arc::clone(&self.l0_geometries[&coord].geometry);
                        self.staged_meshes.insert(lod, valid_geom);
                        self.staged_lod_specs.remove(&lod);
                    } else if self.is_chunk_faulted(coord) {
                        self.fault_degraded_visual_revs
                            .insert(coord, self.surface_input_rev(coord));
                        self.staged_meshes
                            .insert(lod, Arc::clone(&self.empty_geometry));
                        self.staged_lod_specs.remove(&lod);
                    } else {
                        self.staged_meshes.remove(&lod);
                        if !self.in_flight_mesh.contains_key(&coord) {
                            requeued_gen |= self.schedule_l0_mesh_deferred(
                                coord,
                                self.physics_l0_demand.contains_key(&coord),
                            );
                        }
                    }
                } else {
                    self.staged_meshes.insert(lod, geom);
                    self.staged_lod_specs.remove(&lod);
                }
            } else {
                let spec = prev_spec.unwrap_or_else(|| self.lod_tree.transition_spec(lod));
                if self.lod_overlay.has_refresh(lod) {
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_specs.remove(&lod);
                    self.staged_lod_refresh_revs.remove(&lod);
                    if !self.in_flight_lod.contains_key(&lod)
                        && !self.pending_lod.iter().any(|&(_, c)| c == lod)
                    {
                        self.pending_lod
                            .push((world_distance_sq(self.focus_chunk, lod), lod));
                        requeued_lod = true;
                    }
                } else if !self.in_flight_lod.contains_key(&lod) {
                    self.staged_meshes.insert(lod, geom);
                    self.staged_lod_specs.insert(lod, spec);
                    self.staged_lod_refresh_revs.remove(&lod);
                }
            }
        }
        if requeued_lod {
            self.pending_lod
                .sort_unstable_by_key(|entry| std::cmp::Reverse(entry.0));
        }
        requeued_gen
    }

    pub(super) fn flush_ready_transitions(&mut self, events: &mut Vec<WorldEvent>) {
        if self.staged_meshes.is_empty() && self.stale_delivered.is_empty() {
            return;
        }
        let mut stale_ancestors = self.collect_stale_ancestors();
        let mut scratch = ClusterScratch::default();
        loop {
            let mut progressed = false;

            if self.retire_safe_empty_ancestors(events) {
                stale_ancestors = self.collect_stale_ancestors();
                scratch.known_blocked.clear();
                progressed = true;
            }
            if self.promote_surface_free_delivered_specs() {
                scratch.known_blocked.clear();
                progressed = true;
            }

            if !self.stale_delivered.is_empty() {
                let stale_snapshot: Vec<LodCoord> = self.stale_delivered.iter().copied().collect();
                for stale in stale_snapshot {
                    if !self.stale_delivered.contains(&stale) {
                        continue;
                    }
                    if let Some(anc) = self.find_desired_ancestor(stale) {
                        if self.is_delivered(anc) {
                            self.stale_delivered.remove(&stale);
                            if self.remove_delivered(stale) {
                                self.push_mesh_unloaded_event(stale, events);
                                scratch.known_blocked.clear();
                                progressed = true;
                            }
                        }
                    } else if self.is_eligible_refine(stale) {
                        if self.try_release_cluster(
                            TransitionAction::Refine(stale),
                            &stale_ancestors,
                            &mut scratch,
                            events,
                        ) {
                            stale_ancestors = self.collect_stale_ancestors();
                            scratch.known_blocked.clear();
                            progressed = true;
                        }
                    } else {
                        self.stale_delivered.remove(&stale);
                        if self.remove_delivered(stale) {
                            self.push_mesh_unloaded_event(stale, events);
                            scratch.known_blocked.clear();
                            progressed = true;
                        }
                    }
                }
                if progressed {
                    stale_ancestors = self.collect_stale_ancestors();
                }
            }

            if !self.staged_meshes.is_empty() {
                let staged_snapshot: Vec<LodCoord> = self.staged_meshes.keys().copied().collect();
                for lod in staged_snapshot {
                    if !self.staged_meshes.contains_key(&lod) {
                        continue;
                    }
                    if !self.is_desired(lod) {
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        self.staged_lod_refresh_revs.remove(&lod);
                        if lod.level == 0 {
                            self.release_visual_l0_geometry(lod.coord);
                        }
                        continue;
                    }
                    if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                        self.staged_meshes.remove(&lod);
                        self.release_visual_l0_geometry(lod.coord);
                        if !self.is_chunk_faulted(lod.coord) {
                            let prio = self.physics_l0_demand.contains_key(&lod.coord);
                            let mut need_sort = false;
                            if !self.chunks.contains_key(&lod.coord) {
                                need_sort |= self.enqueue_gen(lod.coord, prio);
                            }
                            need_sort |= self.schedule_l0_mesh_deferred(lod.coord, prio);
                            if need_sort {
                                self.sort_pending_gen();
                            }
                        }
                        continue;
                    }
                    let act = if !self.is_delivered(lod) {
                        if self.find_delivered_ancestor(lod).is_some() {
                            continue;
                        }
                        TransitionAction::Deliver(lod)
                    } else if self.needs_delivered_spec_update(lod) {
                        TransitionAction::UpdateSpec(lod)
                    } else {
                        let is_fresh_refresh = lod.level > 0
                            && self.lod_overlay.has_refresh(lod)
                            && self.is_staged_lod_content_current(lod);
                        let staged_geom = self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                        if is_fresh_refresh && let Some(geom) = staged_geom {
                            self.stale_delivered.remove(&lod);
                            self.lod_overlay
                                .complete_refresh_if_matches(lod, staged_refresh_rev);
                            self.push_mesh_ready_event(lod, geom, events);
                            self.unload_stale_descendants(lod, events);
                            scratch.known_blocked.clear();
                            progressed = true;
                        }
                        continue;
                    };
                    if self.try_release_cluster(act, &stale_ancestors, &mut scratch, events) {
                        stale_ancestors = self.collect_stale_ancestors();
                        scratch.known_blocked.clear();
                        progressed = true;
                    }
                }
            }

            if !progressed {
                break;
            }
        }
    }

    fn collect_stale_ancestors(&self) -> HashSet<LodCoord> {
        let mut out = HashSet::new();
        for &d in &self.stale_delivered {
            let mut cur = d;
            while cur.level < self.config.max_lod {
                cur = cur.parent();
                if !out.insert(cur) {
                    break;
                }
            }
        }
        out
    }

    fn try_release_cluster(
        &mut self,
        root: TransitionAction,
        stale_ancestors: &HashSet<LodCoord>,
        scratch: &mut ClusterScratch,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        if !self.try_collect_ready_cluster(root, stale_ancestors, scratch) {
            return false;
        }
        let mut batch_events = Vec::new();
        let mut unloaded_non_empty = Vec::new();
        let mut unloaded_refreshes = Vec::new();
        for act in scratch.cluster.drain(..) {
            match act {
                TransitionAction::Refine(anc) => self.release_refinement_tracked(
                    anc,
                    &mut batch_events,
                    &mut unloaded_non_empty,
                    &mut unloaded_refreshes,
                ),
                TransitionAction::Deliver(lod) | TransitionAction::UpdateSpec(lod) => {
                    if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                        self.staged_meshes.remove(&lod);
                        self.release_visual_l0_geometry(lod.coord);
                        continue;
                    }
                    if let Some(geom) = self.staged_meshes.remove(&lod) {
                        let staged_spec = self.staged_lod_specs.remove(&lod);
                        let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                        self.stale_delivered.remove(&lod);
                        self.insert_delivered(lod);
                        if let Some(spec) = staged_spec {
                            self.delivered_lod_specs.insert(lod, spec);
                        }
                        if lod.level > 0 {
                            self.lod_overlay
                                .complete_refresh_if_matches(lod, staged_refresh_rev);
                        }
                        self.push_mesh_ready_event(lod, geom, &mut batch_events);
                        if matches!(act, TransitionAction::Deliver(_)) {
                            self.unload_stale_descendants_tracked(
                                lod,
                                &mut batch_events,
                                &mut unloaded_non_empty,
                                &mut unloaded_refreshes,
                            );
                        }
                    }
                }
            }
        }
        if batch_events.len() <= 1 {
            events.extend(batch_events);
        } else {
            let mut install = Vec::new();
            let mut unload = Vec::new();
            for ev in batch_events {
                match ev {
                    WorldEvent::MeshReady { coord, geometry } => install.push((coord, geometry)),
                    WorldEvent::MeshUnloaded(coord) => unload.push(coord),
                    other => events.push(other),
                }
            }
            if !install.is_empty() || !unload.is_empty() {
                self.pending_swap_unloaded_non_empty
                    .extend(unloaded_non_empty);
                for (u, state) in unloaded_refreshes {
                    self.pending_swap_unloaded_refreshes.insert(u, state);
                }
                events.push(WorldEvent::MeshSwap(MeshSwapBatch { install, unload }));
            }
        }
        true
    }

    fn try_collect_ready_cluster(
        &self,
        root: TransitionAction,
        stale_ancestors: &HashSet<LodCoord>,
        scratch: &mut ClusterScratch,
    ) -> bool {
        if scratch.known_blocked.contains(&root) {
            return false;
        }
        if !self.is_action_locally_ready(root) {
            scratch.known_blocked.insert(root);
            return false;
        }
        scratch.cluster.clear();
        scratch.visited.clear();
        scratch.queue.clear();
        scratch.rev_edges.clear();
        scratch.visited.insert(root);
        scratch.queue.push(root);

        while let Some(act) = scratch.queue.pop() {
            if scratch.known_blocked.contains(&act) || !self.is_action_locally_ready(act) {
                scratch.mark_blocked_ancestors(act);
                scratch.cluster.clear();
                return false;
            }
            scratch.cluster.push(act);
            let mut hit_blocked = false;
            self.push_action_dependencies(act, stale_ancestors, &mut |dep| {
                if hit_blocked {
                    return;
                }
                if scratch.known_blocked.contains(&dep) {
                    hit_blocked = true;
                    return;
                }
                scratch.rev_edges.entry(dep).or_default().push(act);
                if scratch.visited.insert(dep) {
                    scratch.queue.push(dep);
                }
            });
            if hit_blocked {
                scratch.mark_blocked_ancestors(act);
                scratch.cluster.clear();
                return false;
            }
        }
        true
    }

    #[inline]
    fn delivered_covering_node(&self, lod: LodCoord) -> Option<LodCoord> {
        if self.is_delivered(lod) {
            Some(lod)
        } else {
            self.find_delivered_ancestor(lod)
        }
    }

    #[inline]
    pub(super) fn desired_covering_node(&self, lod: LodCoord) -> Option<LodCoord> {
        if self.is_desired(lod) {
            Some(lod)
        } else {
            self.find_desired_ancestor(lod)
        }
    }

    #[inline]
    fn is_eligible_refine(&self, anc: LodCoord) -> bool {
        anc.level > 0
            && self.stale_delivered.contains(&anc)
            && self.overlaps_desired_space(anc)
            && self.find_desired_ancestor(anc).is_none()
    }

    #[inline]
    pub(super) fn needs_delivered_spec_update(&self, lod: LodCoord) -> bool {
        lod.level > 0
            && self.is_desired(lod)
            && self.is_delivered(lod)
            && self.delivered_lod_specs.get(&lod) != Some(&self.lod_tree.transition_spec(lod))
    }

    fn for_each_desired_leaf(&self, node: LodCoord, f: &mut impl FnMut(LodCoord)) {
        if self.is_desired(node) {
            f(node);
            return;
        }
        if node.level == 0 || !self.overlaps_desired_space(node) {
            return;
        }
        for child in node.children() {
            self.for_each_desired_leaf(child, f);
        }
    }

    #[inline]
    pub(super) fn is_staged_lod_content_current(&self, lod: LodCoord) -> bool {
        match self.lod_overlay.refresh_rev(lod) {
            None => true,
            Some(rev) => self.staged_lod_refresh_revs.get(&lod) == Some(&rev),
        }
    }

    fn is_action_locally_ready(&self, act: TransitionAction) -> bool {
        match act {
            TransitionAction::Refine(anc) => {
                self.is_eligible_refine(anc) && self.are_desired_descendants_ready(anc)
            }
            TransitionAction::Deliver(lod) => {
                self.is_desired(lod)
                    && !self.is_delivered(lod)
                    && self.find_delivered_ancestor(lod).is_none()
                    && self.staged_meshes.contains_key(&lod)
                    && if lod.level == 0 {
                        self.is_staged_l0_valid(lod.coord)
                    } else {
                        self.is_staged_lod_content_current(lod)
                            && self.staged_lod_specs.get(&lod).copied()
                                == Some(self.lod_tree.transition_spec(lod))
                    }
            }
            TransitionAction::UpdateSpec(lod) => {
                self.needs_delivered_spec_update(lod)
                    && self.is_staged_lod_content_current(lod)
                    && self.staged_meshes.contains_key(&lod)
                    && self.staged_lod_specs.get(&lod).copied()
                        == Some(self.lod_tree.transition_spec(lod))
            }
        }
    }

    fn push_action_dependencies(
        &self,
        act: TransitionAction,
        stale_ancestors: &HashSet<LodCoord>,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        match act {
            TransitionAction::Refine(anc) => {
                self.for_each_desired_leaf(anc, &mut |leaf| {
                    self.push_leaf_boundary_deps(leaf, push_dep);
                });
            }
            TransitionAction::Deliver(lod) => {
                self.push_leaf_boundary_deps(lod, push_dep);
                if lod.level > 0 && stale_ancestors.contains(&lod) {
                    self.push_coarsen_neighbor_spec_deps(lod, push_dep);
                }
            }
            TransitionAction::UpdateSpec(lod) => {
                let old_spec = self
                    .delivered_lod_specs
                    .get(&lod)
                    .copied()
                    .unwrap_or(TransitionSpec::NONE);
                let new_spec = self.lod_tree.transition_spec(lod);
                for (face, dir) in TRANSITION_FACE_DIRS {
                    let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2]) else {
                        continue;
                    };
                    let nb_same = LodCoord::new(lod.level, nb_c);
                    if (new_spec.faces & face.bit()) != 0 {
                        if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                            && self.is_eligible_refine(nb_anc)
                        {
                            push_dep(TransitionAction::Refine(nb_anc));
                        }
                    } else if (old_spec.faces & face.bit()) != 0
                        && stale_ancestors.contains(&nb_same)
                        && let Some(target) = self.desired_covering_node(nb_same)
                        && !self.is_delivered(target)
                        && self.find_delivered_ancestor(target).is_none()
                    {
                        push_dep(TransitionAction::Deliver(target));
                    }
                    if new_spec.neighbor_faces[face.index()]
                        != old_spec.neighbor_faces[face.index()]
                        && self.needs_delivered_spec_update(nb_same)
                        && !self.is_delivered_spec_update_boundary_free(nb_same)
                    {
                        push_dep(TransitionAction::UpdateSpec(nb_same));
                    }
                }
            }
        }
    }

    pub(super) fn push_leaf_boundary_deps(
        &self,
        leaf: LodCoord,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        let leaf_spec = if leaf.level > 0 {
            self.lod_tree.transition_spec(leaf)
        } else {
            TransitionSpec::NONE
        };
        for (face, dir) in TRANSITION_FACE_DIRS {
            let Some(nb_c) = leaf.coord.offset(dir[0], dir[1], dir[2]) else {
                continue;
            };
            let nb_same = LodCoord::new(leaf.level, nb_c);
            if (leaf_spec.faces & face.bit()) != 0 {
                if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                    && self.is_eligible_refine(nb_anc)
                {
                    push_dep(TransitionAction::Refine(nb_anc));
                }
            } else if let Some(nb_anc) = self.delivered_covering_node(nb_same)
                && nb_anc.level > leaf.level
                && self.is_desired(nb_anc)
                && self.needs_delivered_spec_update(nb_anc)
                && !self.is_delivered_spec_face_update_boundary_free(nb_anc, opposite_face(face))
            {
                push_dep(TransitionAction::UpdateSpec(nb_anc));
            }
            if leaf_spec.neighbor_faces[face.index()] != 0
                && self.needs_delivered_spec_update(nb_same)
                && !self.is_delivered_spec_face_update_boundary_free(nb_same, opposite_face(face))
            {
                push_dep(TransitionAction::UpdateSpec(nb_same));
            }
        }
    }

    fn push_coarsen_neighbor_spec_deps(
        &self,
        parent: LodCoord,
        push_dep: &mut impl FnMut(TransitionAction),
    ) {
        let mut check_neighbor = |opp_face: mesher::TransitionFace, nb: LodCoord| {
            if !self.needs_delivered_spec_update(nb) {
                return;
            }
            let delivered_spec = self
                .delivered_lod_specs
                .get(&nb)
                .copied()
                .unwrap_or(TransitionSpec::NONE);
            let desired_spec = self.lod_tree.transition_spec(nb);
            if (delivered_spec.faces & opp_face.bit()) != (desired_spec.faces & opp_face.bit())
                || delivered_spec.neighbor_faces[opp_face.index()]
                    != desired_spec.neighbor_faces[opp_face.index()]
            {
                push_dep(TransitionAction::UpdateSpec(nb));
            }
        };

        for (face, dir) in TRANSITION_FACE_DIRS {
            let opp = opposite_face(face);
            if let Some(nb_c) = parent.coord.offset(dir[0], dir[1], dir[2]) {
                check_neighbor(opp, LodCoord::new(parent.level, nb_c));
            }
            if parent.level >= 2 {
                for child in parent.children() {
                    let touches_face = (dir[0] == 0
                        || (child.coord.x & 1) == i64::from(dir[0] > 0))
                        && (dir[1] == 0 || (child.coord.y & 1) == i64::from(dir[1] > 0))
                        && (dir[2] == 0 || (child.coord.z & 1) == i64::from(dir[2] > 0));
                    if touches_face
                        && let Some(nb_sub_c) = child.coord.offset(dir[0], dir[1], dir[2])
                    {
                        check_neighbor(opp, LodCoord::new(child.level, nb_sub_c));
                    }
                }
            }
        }
    }

    /// 对已在屏且受影响共享面及棱角全处于权威均匀无表面态的粗节点，原位零拷贝晋升 `delivered_lod_specs`，
    /// 消除无意义重构网并保证任意帧内 `delivered_lod_specs` 与已交付切面拓扑严格一致（无单边过渡接缝）。
    fn promote_surface_free_delivered_specs(&mut self) -> bool {
        if self.delivered_lod_specs.is_empty() {
            return false;
        }
        let candidates: Vec<(LodCoord, TransitionSpec)> = self
            .delivered_lod_specs
            .iter()
            .filter_map(|(&lod, &old_spec)| {
                if self.is_desired(lod) && self.is_delivered(lod) {
                    let new_spec = self.lod_tree.transition_spec(lod);
                    (new_spec != old_spec).then_some((lod, new_spec))
                } else {
                    None
                }
            })
            .collect();
        let mut promoted = false;
        for (lod, new_spec) in candidates {
            promoted |= self.try_promote_surface_free_delivered_spec(lod, new_spec);
        }
        promoted
    }

    pub(super) fn try_promote_surface_free_delivered_spec(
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
        let Some(&old_spec) = self.delivered_lod_specs.get(&lod) else {
            return false;
        };
        if old_spec == new_spec {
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
        self.delivered_lod_specs.insert(lod, new_spec);
        self.staged_meshes.remove(&lod);
        self.staged_lod_specs.remove(&lod);
        self.staged_lod_refresh_revs.remove(&lod);
        self.in_flight_lod.remove(&lod);
        self.pending_lod.retain(|&(_, c)| c != lod);
        true
    }

    /// 统一空祖先退场转局部新增：当旧粗祖先在客户端屏幕上为空覆盖（`!delivered_non_empty_lod`），
    /// 且整组退场不改变任何退场后仍在屏节点的边界匹配要求（共享面及棱角两侧的完整采样带与过渡模板影响范围
    /// 均在权威体素数据中处于同一均匀无表面态）时，直接卸载旧空祖先，使其期望后代各自按独立局部新增交付，
    /// 无需等待无关空兄弟或纯空邻居重构，且无硬编码粗节点数量上限截断。
    fn retire_safe_empty_ancestors(&mut self, events: &mut Vec<WorldEvent>) -> bool {
        if self.stale_delivered.is_empty() {
            return false;
        }
        let mut candidates: HashSet<LodCoord> = self
            .stale_delivered
            .iter()
            .copied()
            .filter(|&anc| {
                self.is_eligible_refine(anc) && !self.delivered_non_empty_lod.contains(&anc)
            })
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
            self.stale_delivered.remove(&anc);
            if self.remove_delivered(anc) {
                self.push_mesh_unloaded_event(anc, events);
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
    pub(super) fn is_delivered_spec_update_boundary_free(&self, nb: LodCoord) -> bool {
        if !self.needs_delivered_spec_update(nb) {
            return true;
        }
        let Some(&old_spec) = self.delivered_lod_specs.get(&nb) else {
            return false;
        };
        let new_spec = self.lod_tree.transition_spec(nb);
        if self.delivered_non_empty_lod.contains(&nb) {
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
    fn is_delivered_spec_face_update_boundary_free(
        &self,
        nb: LodCoord,
        face: TransitionFace,
    ) -> bool {
        if nb.level == 0 || !self.needs_delivered_spec_update(nb) {
            return true;
        }
        let Some(&old_spec) = self.delivered_lod_specs.get(&nb) else {
            return false;
        };
        let new_spec = self.lod_tree.transition_spec(nb);
        if old_spec == new_spec {
            return true;
        }
        let non_empty_on_screen = self.delivered_non_empty_lod.contains(&nb);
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
        let Some(&old_spec) = self.delivered_lod_specs.get(&nb) else {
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
            && self.delivered_non_empty_lod.contains(&nb)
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

    fn is_contact_boundary_surface_free(&self, a: LodCoord, b: LodCoord) -> bool {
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
            const MAX_EXACT_F32_VOXEL: i128 = 1 << 23;
            if min_v
                .iter()
                .chain(max_excl_v.iter())
                .any(|&v| v.abs() > MAX_EXACT_F32_VOXEL)
            {
                return false;
            }
            let vs = crate::collision::VOXEL_SIZE_METERS;
            let min_m = [
                min_v[0] as f32 * vs,
                min_v[1] as f32 * vs,
                min_v[2] as f32 * vs,
            ];
            let max_m = [
                max_excl_v[0] as f32 * vs,
                max_excl_v[1] as f32 * vs,
                max_excl_v[2] as f32 * vs,
            ];
            base_uniform = self
                .generator
                .uniform_sample_for_class(self.generator.classify_region(min_m, max_m));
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

    fn release_refinement_tracked(
        &mut self,
        anc: LodCoord,
        events: &mut Vec<WorldEvent>,
        unloaded_non_empty: &mut Vec<LodCoord>,
        unloaded_refreshes: &mut Vec<(LodCoord, LodRefreshState)>,
    ) {
        self.release_staged_descendants_tracked(
            anc,
            events,
            unloaded_non_empty,
            unloaded_refreshes,
        );
        self.stale_delivered.remove(&anc);
        let was_non_empty = anc.level > 0 && self.delivered_non_empty_lod.contains(&anc);
        let prev_refresh = if anc.level > 0 {
            self.lod_overlay.refresh_state(anc)
        } else {
            None
        };
        if self.remove_delivered(anc) {
            if was_non_empty {
                unloaded_non_empty.push(anc);
            }
            if let Some(state) = prev_refresh {
                unloaded_refreshes.push((anc, state));
            }
            self.push_mesh_unloaded_event(anc, events);
        }
    }

    fn release_staged_descendants_tracked(
        &mut self,
        lod: LodCoord,
        events: &mut Vec<WorldEvent>,
        unloaded_non_empty: &mut Vec<LodCoord>,
        unloaded_refreshes: &mut Vec<(LodCoord, LodRefreshState)>,
    ) {
        if self.is_desired(lod) {
            if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                self.staged_meshes.remove(&lod);
                self.release_visual_l0_geometry(lod.coord);
                return;
            }
            if let Some(geom) = self.staged_meshes.remove(&lod) {
                let staged_spec = self.staged_lod_specs.remove(&lod);
                let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                self.stale_delivered.remove(&lod);
                self.insert_delivered(lod);
                if let Some(spec) = staged_spec {
                    self.delivered_lod_specs.insert(lod, spec);
                }
                if lod.level > 0 {
                    self.lod_overlay
                        .complete_refresh_if_matches(lod, staged_refresh_rev);
                }
                self.push_mesh_ready_event(lod, geom, events);
                self.unload_stale_descendants_tracked(
                    lod,
                    events,
                    unloaded_non_empty,
                    unloaded_refreshes,
                );
            }
            return;
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return;
        }
        for child in lod.children() {
            self.release_staged_descendants_tracked(
                child,
                events,
                unloaded_non_empty,
                unloaded_refreshes,
            );
        }
    }

    pub(super) fn unload_stale_descendants(&mut self, anc: LodCoord, events: &mut Vec<WorldEvent>) {
        let mut ignored = Vec::new();
        let mut ignored_refreshes = Vec::new();
        self.unload_stale_descendants_tracked(anc, events, &mut ignored, &mut ignored_refreshes);
    }

    fn unload_stale_descendants_tracked(
        &mut self,
        anc: LodCoord,
        events: &mut Vec<WorldEvent>,
        unloaded_non_empty: &mut Vec<LodCoord>,
        unloaded_refreshes: &mut Vec<(LodCoord, LodRefreshState)>,
    ) {
        if self.stale_delivered.is_empty() || anc.level == 0 {
            return;
        }
        if anc.level == 1 {
            for child in anc.children() {
                if self.stale_delivered.remove(&child) && self.remove_delivered(child) {
                    self.push_mesh_unloaded_event(child, events);
                }
            }
            return;
        }
        let descendants: Vec<LodCoord> = self
            .stale_delivered
            .iter()
            .copied()
            .filter(|&d| d.level < anc.level && d.has_ancestor(anc))
            .collect();
        for d in descendants {
            self.stale_delivered.remove(&d);
            let was_non_empty = d.level > 0 && self.delivered_non_empty_lod.contains(&d);
            let prev_refresh = if d.level > 0 {
                self.lod_overlay.refresh_state(d)
            } else {
                None
            };
            if self.remove_delivered(d) {
                if was_non_empty {
                    unloaded_non_empty.push(d);
                }
                if let Some(state) = prev_refresh {
                    unloaded_refreshes.push((d, state));
                }
                self.push_mesh_unloaded_event(d, events);
            }
        }
    }

    pub(super) fn push_mesh_ready_event(
        &mut self,
        lod: LodCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) {
        if lod.level > 0 {
            if geom.is_empty() {
                self.delivered_non_empty_lod.remove(&lod);
            } else {
                self.delivered_non_empty_lod.insert(lod);
            }
        }
        events.push(WorldEvent::MeshReady {
            coord: lod,
            geometry: geom,
        });
    }

    fn release_unloaded_l0(&mut self, lod: LodCoord) {
        if lod.level == 0 {
            self.release_visual_l0_geometry(lod.coord);
        }
    }

    fn push_mesh_unloaded_event(&mut self, lod: LodCoord, events: &mut Vec<WorldEvent>) {
        self.release_unloaded_l0(lod);
        if lod.level > 0 {
            self.lod_overlay.clear_refresh(lod);
        }
        events.push(WorldEvent::MeshUnloaded(lod));
    }

    pub(super) fn emit_mesh_unloaded_pending(&mut self, lod: LodCoord) {
        self.release_unloaded_l0(lod);
        if lod.level > 0 {
            self.lod_overlay.clear_refresh(lod);
        }
        self.pending_events.push(WorldEvent::MeshUnloaded(lod));
    }

    fn are_desired_descendants_ready(&self, lod: LodCoord) -> bool {
        if self.is_desired(lod) {
            return self.is_delivered(lod)
                || (self.staged_meshes.contains_key(&lod)
                    && if lod.level > 0 {
                        self.is_staged_lod_content_current(lod)
                    } else {
                        self.is_staged_l0_valid(lod.coord)
                    })
                || (lod.level == 0 && self.is_chunk_faulted(lod.coord));
        }
        if lod.level == 0 || !self.overlaps_desired_space(lod) {
            return true;
        }
        for child in lod.children() {
            if !self.are_desired_descendants_ready(child) {
                return false;
            }
        }
        true
    }

    #[inline]
    pub(super) fn overlaps_desired_space(&self, lod: LodCoord) -> bool {
        self.lod_tree.overlaps_desired_space(lod)
    }
}
