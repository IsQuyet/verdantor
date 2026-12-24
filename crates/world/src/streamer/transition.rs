//! LOD 原子换挡依赖闭包、过渡面/棱影响盒、空祖先安全退场与待发换挡回滚。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use mesher::{SurfaceGeometry, TransitionFace, TransitionSpec};
use voxel::{BlockId, CHUNK_EDGE, ChunkCoord, NaturalSample, RegionState};

use super::{EditedVoxels, MeshSwapBatch, WorldEvent, WorldStreamer};
use crate::{
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_overlay::LodRefreshState,
    lod_tree::TRANSITION_FACE_DIRS,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum TransitionAction {
    Refine(LodCoord),
    Deliver(LodCoord),
    UpdateSpec(LodCoord),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalReadiness {
    Ready,
    Irrelevant,
    BlockedOnLod(LodCoord),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClusterAttempt {
    Ready,
    AlreadyKnownBlocked,
    Irrelevant(TransitionAction),
    BlockedOnLod {
        lod: LodCoord,
        leaf_act: TransitionAction,
    },
    BlockedOnKnownAction {
        known_dep: TransitionAction,
        blocked_act: TransitionAction,
    },
    BlockedOnKnownChain,
}

#[derive(Default)]
struct ClusterScratch {
    cluster: Vec<TransitionAction>,
    visited: HashSet<TransitionAction>,
    queue: Vec<TransitionAction>,
    /// 单轮（两次状态变更之间）已确证因依赖未就绪而不可释放的动作集合，消除失败巨团的 O(N²) 重复 BFS。
    known_blocked: HashSet<TransitionAction>,
    /// 本次簇搜索记录的反向依赖边 `dep -> [act, ...]`，命中未就绪点时精确回溯标黑全部可达祖先并生成完整唤醒边。
    rev_edges: HashMap<TransitionAction, Vec<TransitionAction>>,
    /// 本次反向标黑新加入 `known_blocked` 的无环单跳唤醒边 `(dep, parent)`，确保每个被标黑跳过的分支动作均有通向真实阻塞点的唤醒链。
    blocked_waiter_edges: Vec<(TransitionAction, TransitionAction)>,
    back_queue: Vec<TransitionAction>,
}

impl ClusterScratch {
    fn clear_all(&mut self) {
        self.cluster.clear();
        self.visited.clear();
        self.queue.clear();
        self.known_blocked.clear();
        self.rev_edges.clear();
        self.blocked_waiter_edges.clear();
        self.back_queue.clear();
    }

    fn mark_blocked_ancestors(&mut self, start: TransitionAction) {
        self.blocked_waiter_edges.clear();
        self.back_queue.clear();
        self.known_blocked.insert(start);
        self.back_queue.push(start);
        while let Some(node) = self.back_queue.pop() {
            if let Some(parents) = self.rev_edges.get(&node) {
                for &parent in parents {
                    if self.known_blocked.insert(parent) {
                        self.blocked_waiter_edges.push((node, parent));
                        self.back_queue.push(parent);
                    }
                }
            }
        }
    }
}

/// 增量过渡脏队列与单跳阻塞等待索引。
///
/// 避免 `flush_ready_transitions` 每帧全表重扫 `staged_meshes`、`stale_delivered` 与 `delivered_lod_specs`：
/// 仅在状态变化时入队受影响的过渡动作/晋升候选/空祖先退场检查；释放失败时沿最小阻塞路径注册 O(1) 单跳等待者，
/// 待对应 `LodCoord` 或下游动作状态推进时精确唤醒，保持与全表扫描语义逐项等价。
#[derive(Default)]
pub(super) struct TransitionDirtyState {
    dirty_actions: Vec<TransitionAction>,
    dirty_actions_set: HashSet<TransitionAction>,
    dirty_stale_cleanup: Vec<LodCoord>,
    dirty_stale_cleanup_set: HashSet<LodCoord>,
    dirty_staged_cleanup: Vec<LodCoord>,
    dirty_staged_cleanup_set: HashSet<LodCoord>,
    dirty_spec_promote: Vec<LodCoord>,
    dirty_spec_promote_set: HashSet<LodCoord>,
    pub(super) empty_retire_dirty: bool,
    lod_waiters: HashMap<LodCoord, Vec<TransitionAction>>,
    action_waiters: HashMap<TransitionAction, Vec<TransitionAction>>,
    scratch: ClusterScratch,
    #[cfg(test)]
    pub(super) flush_action_checks: usize,
    #[cfg(test)]
    pub(super) flush_spec_promote_checks: usize,
    #[cfg(test)]
    pub(super) flush_empty_retire_runs: usize,
}

impl TransitionDirtyState {
    pub(super) fn clear(&mut self) {
        self.dirty_actions.clear();
        self.dirty_actions_set.clear();
        self.dirty_stale_cleanup.clear();
        self.dirty_stale_cleanup_set.clear();
        self.dirty_staged_cleanup.clear();
        self.dirty_staged_cleanup_set.clear();
        self.dirty_spec_promote.clear();
        self.dirty_spec_promote_set.clear();
        self.empty_retire_dirty = false;
        self.lod_waiters.clear();
        self.action_waiters.clear();
        self.scratch.clear_all();
    }

    fn clear_when_idle(&mut self) {
        self.dirty_actions.clear();
        self.dirty_actions_set.clear();
        self.dirty_stale_cleanup.clear();
        self.dirty_stale_cleanup_set.clear();
        self.dirty_staged_cleanup.clear();
        self.dirty_staged_cleanup_set.clear();
        self.dirty_spec_promote.clear();
        self.dirty_spec_promote_set.clear();
        self.empty_retire_dirty = false;
        self.lod_waiters.clear();
        self.action_waiters.clear();
        self.scratch.known_blocked.clear();
    }

    #[inline]
    pub(super) fn has_pending_work(&self) -> bool {
        self.empty_retire_dirty
            || !self.dirty_spec_promote.is_empty()
            || !self.dirty_stale_cleanup.is_empty()
            || !self.dirty_staged_cleanup.is_empty()
            || !self.dirty_actions.is_empty()
    }

    #[inline]
    pub(super) fn mark_action_dirty(&mut self, act: TransitionAction) {
        if self.dirty_actions_set.insert(act) {
            self.dirty_actions.push(act);
        }
    }

    #[inline]
    fn pop_action(&mut self) -> Option<TransitionAction> {
        let act = self.dirty_actions.pop()?;
        self.dirty_actions_set.remove(&act);
        Some(act)
    }

    #[inline]
    pub(super) fn mark_stale_cleanup_dirty(&mut self, lod: LodCoord) {
        if self.dirty_stale_cleanup_set.insert(lod) {
            self.dirty_stale_cleanup.push(lod);
        }
    }

    #[inline]
    fn pop_stale_cleanup(&mut self) -> Option<LodCoord> {
        let lod = self.dirty_stale_cleanup.pop()?;
        self.dirty_stale_cleanup_set.remove(&lod);
        Some(lod)
    }

    #[inline]
    pub(super) fn mark_staged_cleanup_dirty(&mut self, lod: LodCoord) {
        if self.dirty_staged_cleanup_set.insert(lod) {
            self.dirty_staged_cleanup.push(lod);
        }
    }

    #[inline]
    fn pop_staged_cleanup(&mut self) -> Option<LodCoord> {
        let lod = self.dirty_staged_cleanup.pop()?;
        self.dirty_staged_cleanup_set.remove(&lod);
        Some(lod)
    }

    #[inline]
    pub(super) fn mark_spec_promote_dirty(&mut self, lod: LodCoord) {
        if self.dirty_spec_promote_set.insert(lod) {
            self.dirty_spec_promote.push(lod);
        }
    }

    #[inline]
    fn pop_spec_promote(&mut self) -> Option<LodCoord> {
        let lod = self.dirty_spec_promote.pop()?;
        self.dirty_spec_promote_set.remove(&lod);
        Some(lod)
    }

    #[inline]
    fn register_lod_waiter(&mut self, lod: LodCoord, waiter: TransitionAction) {
        let entry = self.lod_waiters.entry(lod).or_default();
        if !entry.contains(&waiter) {
            entry.push(waiter);
        }
    }

    #[inline]
    fn register_action_waiter(&mut self, dep: TransitionAction, waiter: TransitionAction) {
        if dep == waiter {
            return;
        }
        let entry = self.action_waiters.entry(dep).or_default();
        if !entry.contains(&waiter) {
            entry.push(waiter);
        }
    }

    pub(super) fn wake_lod(&mut self, lod: LodCoord) {
        if let Some(waiters) = self.lod_waiters.remove(&lod) {
            for act in waiters {
                self.mark_action_dirty(act);
            }
        }
    }

    pub(super) fn wake_action_waiters(&mut self, act: TransitionAction) {
        if let Some(waiters) = self.action_waiters.remove(&act) {
            for parent in waiters {
                self.mark_action_dirty(parent);
            }
        }
    }

    fn record_failed_attempt(
        &mut self,
        attempt: ClusterAttempt,
        blocked_waiter_edges: &[(TransitionAction, TransitionAction)],
    ) {
        match attempt {
            ClusterAttempt::Ready | ClusterAttempt::AlreadyKnownBlocked => {}
            ClusterAttempt::Irrelevant(act) => {
                self.wake_action_waiters(act);
            }
            ClusterAttempt::BlockedOnLod { lod, leaf_act } => {
                self.register_lod_waiter(lod, leaf_act);
                for &(dep, parent) in blocked_waiter_edges {
                    self.register_action_waiter(dep, parent);
                }
            }
            ClusterAttempt::BlockedOnKnownAction {
                known_dep,
                blocked_act,
            } => {
                self.register_action_waiter(known_dep, blocked_act);
                for &(dep, parent) in blocked_waiter_edges {
                    self.register_action_waiter(dep, parent);
                }
            }
            ClusterAttempt::BlockedOnKnownChain => {
                for &(dep, parent) in blocked_waiter_edges {
                    self.register_action_waiter(dep, parent);
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn reset_test_counters(&mut self) {
        self.flush_action_checks = 0;
        self.flush_spec_promote_checks = 0;
        self.flush_empty_retire_runs = 0;
    }

    #[cfg(test)]
    pub(super) fn waiter_entry_counts(&self) -> (usize, usize) {
        (self.lod_waiters.len(), self.action_waiters.len())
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
    let inner = 3 * step;
    let tang_neg = 2 * step;
    let tang_pos = step + 1;
    let outer_pos = 3 * half + 1;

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

        let in_tang = [p[0] < tang_hi[0], p[1] < tang_hi[1], p[2] < tang_hi[2]];
        let in_neg = [p[0] < neg_hi[0], p[1] < neg_hi[1], p[2] < neg_hi[2]];
        let in_pos = [p[0] >= pos_lo[0], p[1] >= pos_lo[1], p[2] >= pos_lo[2]];

        let mut local_faces = 0_u8;
        let mut local_edges = 0_u16;

        if in_tang[1] && in_tang[2] {
            if in_neg[0] {
                local_faces |= TransitionFace::NegX.bit();
            }
            if in_pos[0] {
                local_faces |= TransitionFace::PosX.bit();
            }
        }
        if in_tang[0] && in_tang[2] {
            if in_neg[1] {
                local_faces |= TransitionFace::NegY.bit();
            }
            if in_pos[1] {
                local_faces |= TransitionFace::PosY.bit();
            }
        }
        if in_tang[0] && in_tang[1] {
            if in_neg[2] {
                local_faces |= TransitionFace::NegZ.bit();
            }
            if in_pos[2] {
                local_faces |= TransitionFace::PosZ.bit();
            }
        }

        if in_tang[2] {
            if in_neg[0] && in_neg[1] {
                local_edges |= transition_edge_bit(TransitionFace::NegX, TransitionFace::NegY);
            }
            if in_neg[0] && in_pos[1] {
                local_edges |= transition_edge_bit(TransitionFace::NegX, TransitionFace::PosY);
            }
            if in_pos[0] && in_neg[1] {
                local_edges |= transition_edge_bit(TransitionFace::PosX, TransitionFace::NegY);
            }
            if in_pos[0] && in_pos[1] {
                local_edges |= transition_edge_bit(TransitionFace::PosX, TransitionFace::PosY);
            }
        }
        if in_tang[1] {
            if in_neg[0] && in_neg[2] {
                local_edges |= transition_edge_bit(TransitionFace::NegX, TransitionFace::NegZ);
            }
            if in_neg[0] && in_pos[2] {
                local_edges |= transition_edge_bit(TransitionFace::NegX, TransitionFace::PosZ);
            }
            if in_pos[0] && in_neg[2] {
                local_edges |= transition_edge_bit(TransitionFace::PosX, TransitionFace::NegZ);
            }
            if in_pos[0] && in_pos[2] {
                local_edges |= transition_edge_bit(TransitionFace::PosX, TransitionFace::PosZ);
            }
        }
        if in_tang[0] {
            if in_neg[1] && in_neg[2] {
                local_edges |= transition_edge_bit(TransitionFace::NegY, TransitionFace::NegZ);
            }
            if in_neg[1] && in_pos[2] {
                local_edges |= transition_edge_bit(TransitionFace::NegY, TransitionFace::PosZ);
            }
            if in_pos[1] && in_neg[2] {
                local_edges |= transition_edge_bit(TransitionFace::PosY, TransitionFace::NegZ);
            }
            if in_pos[1] && in_pos[2] {
                local_edges |= transition_edge_bit(TransitionFace::PosY, TransitionFace::PosZ);
            }
        }

        if (in_tang[0] && in_tang[1] && in_tang[2]) || local_faces != 0 || local_edges != 0 {
            touched_band = true;
            face_mask |= local_faces;
            edge_mask |= local_edges;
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
    let inner_margin = 3 * step;
    if face_is_pos(face) {
        let face_pos = origin + span;
        // 粗块正侧 Halo 延伸 `step`，相邻细子块内侧 3 细格延伸 `3 * half`（>= step）。
        let outer_pos = 3 * half;
        (face_pos - inner_margin, face_pos + outer_pos + 1)
    } else {
        let face_pos = origin;
        // 粗块负侧 Halo 延伸 `2 * step`（严格涵盖相邻细子块内侧采样带）。
        let outer_neg = 2 * step;
        (face_pos - outer_neg, face_pos + inner_margin + 1)
    }
}

/// 计算粗节点 `lod`（`level >= 1`）在过渡面 `face` 发生变化时的双侧完整采样带与过渡模板影响半开体素盒。
///
/// 覆盖规则网格内缩层（`0..=1` / `31..=32` 粗格）、`36³` 共享 L0 粗 Halo（`[-2*step, +33*step]`）、
/// `69×69×3` 细过渡板条、`34³` 硬方块 Halo 以及共享面外侧相邻细子块对应采样带。
pub(super) fn transition_face_influence_box(
    lod: LodCoord,
    face: TransitionFace,
) -> Option<([i128; 3], [i128; 3])> {
    if lod.level == 0 {
        return None;
    }
    let (origin, step, span) = lod_voxel_span_i128(lod)?;
    let tang_neg = 2 * step;
    let tang_pos = step + 1;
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
pub(super) fn transition_edge_influence_box(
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
    let tang_neg = 2 * step;
    let tang_pos = step + 1;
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
    let margin = 3 * step;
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
                if self.is_desired(u) {
                    let _ = self.sync_pending_spec_update(u);
                }
            }
            if !self.is_desired(u) {
                self.insert_stale_delivered(u);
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
                let _ = self.sync_pending_spec_update(lod);
                if self.is_desired(lod) {
                    if self.lod_overlay.has_refresh(lod) {
                        // 已被编辑标为待刷新的粗节点严禁把编辑前旧几何复活进 staged_meshes，
                        // 维持 delivered_lod_specs 移除后的换批栅栏并确保刷新任务在队列中。
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_specs.remove(&lod);
                        self.staged_lod_modes.remove(&lod);
                        self.staged_lod_refresh_revs.remove(&lod);
                        if !self.in_flight_lod.contains_key(&lod) && !self.pending_lod.contains(lod)
                        {
                            self.enqueue_pending_lod(lod, self.focus_chunk, false);
                            requeued_lod = true;
                        }
                    } else if !self.in_flight_lod.contains_key(&lod) {
                        let mode = self.desired_lod_field_mode(lod);
                        self.stage_lod_mesh_in_mode(lod, spec, mode, None, geom);
                    }
                }
                continue;
            }

            let prev_spec = if lod.level > 0 {
                self.delivered_lod_specs.get(&lod).copied()
            } else {
                None
            };
            let prev_mode = self.delivered_lod_modes.get(&lod).copied();
            let _ = self.remove_delivered(lod);
            self.remove_stale_delivered(lod);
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
                        let mode = if self.is_l0_deep_interior_pruned(coord)
                            || self.use_l0_macro_shell_mesh(coord)
                        {
                            crate::worldgen::TerrainFieldMode::default_macro_shell()
                        } else {
                            crate::worldgen::TerrainFieldMode::Full
                        };
                        self.stage_l0_mesh_in_mode(lod, mode, Arc::clone(fresh));
                    } else if self.neighborhood_faulted_mask(coord) == 0
                        && self.is_l0_slot_complete_and_valid(coord)
                    {
                        let valid_geom = Arc::clone(&self.l0_geometries[&coord].geometry);
                        self.stage_l0_mesh(lod, valid_geom);
                    } else if self.is_chunk_faulted(coord) {
                        self.fault_degraded_visual_revs
                            .insert(coord, self.surface_input_rev(coord));
                        self.stage_l0_mesh(lod, Arc::clone(&self.empty_geometry));
                    } else {
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_modes.remove(&lod);
                        if !self.in_flight_mesh.contains_key(&coord) {
                            requeued_gen |= self.schedule_l0_mesh_deferred(
                                coord,
                                self.physics_l0_demand.contains_key(&coord),
                            );
                        }
                    }
                } else {
                    self.stage_l0_mesh_in_mode(
                        lod,
                        prev_mode.unwrap_or(crate::worldgen::TerrainFieldMode::Full),
                        geom,
                    );
                }
            } else {
                let spec = prev_spec.unwrap_or_else(|| self.lod_tree.transition_spec(lod));
                if self.lod_overlay.has_refresh(lod) {
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_specs.remove(&lod);
                    self.staged_lod_modes.remove(&lod);
                    self.staged_lod_refresh_revs.remove(&lod);
                    if !self.in_flight_lod.contains_key(&lod) && !self.pending_lod.contains(lod) {
                        self.enqueue_pending_lod(lod, self.focus_chunk, false);
                        requeued_lod = true;
                    }
                } else if !self.in_flight_lod.contains_key(&lod) {
                    let mode = prev_mode.unwrap_or_else(|| self.desired_lod_field_mode(lod));
                    self.stage_lod_mesh_in_mode(lod, spec, mode, None, geom);
                }
            }
        }
        if requeued_lod {
            self.reclassify_and_sort_pending_lod(self.focus_chunk);
        }
        requeued_gen
    }

    #[inline]
    pub(super) fn stale_ancestor_count(&self, lod: LodCoord) -> u32 {
        self.stale_ancestor_counts.get(&lod).copied().unwrap_or(0)
    }

    pub(super) fn insert_stale_delivered(&mut self, lod: LodCoord) -> bool {
        if !self.stale_delivered.insert(lod) {
            return false;
        }
        self.coarsening_priorities_dirty = true;
        if lod.level > 0 && !self.delivered_non_empty_lod.contains(&lod) {
            self.empty_stale_refine_candidates.insert(lod);
            self.transitions.empty_retire_dirty = true;
        }
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            *self.stale_ancestor_counts.entry(cur).or_insert(0) += 1;
        }
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        if self.is_eligible_refine(lod) {
            self.transitions
                .mark_action_dirty(TransitionAction::Refine(lod));
        } else {
            self.transitions.mark_stale_cleanup_dirty(lod);
        }
        true
    }

    pub(super) fn remove_stale_delivered(&mut self, lod: LodCoord) -> bool {
        if !self.stale_delivered.remove(&lod) {
            return false;
        }
        self.coarsening_priorities_dirty = true;
        self.empty_stale_refine_candidates.remove(&lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Refine(lod));
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            let mut became_zero = false;
            if let Some(count) = self.stale_ancestor_counts.get_mut(&cur) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    became_zero = true;
                }
            }
            if became_zero {
                self.stale_ancestor_counts.remove(&cur);
                // 当粗祖先 `cur` 的最后一份 stale 后代退场后，邻接 `cur` 且待改面的同层粗邻块
                // 不再受 `stale_ancestors.contains(&nb_same)` 约束，精确唤醒其 UpdateSpec。
                for (_, dir) in TRANSITION_FACE_DIRS {
                    if let Some(nb_c) = cur.coord.offset(dir[0], dir[1], dir[2]) {
                        let nb = LodCoord::new(cur.level, nb_c);
                        if self.pending_spec_updates.contains(&nb) {
                            self.transitions
                                .mark_action_dirty(TransitionAction::UpdateSpec(nb));
                        }
                    }
                }
            }
        }
        true
    }

    pub(super) fn stage_l0_mesh(&mut self, lod: LodCoord, geom: Arc<SurfaceGeometry>) {
        self.stage_l0_mesh_in_mode(lod, crate::worldgen::TerrainFieldMode::Full, geom);
    }

    pub(super) fn stage_l0_mesh_in_mode(
        &mut self,
        lod: LodCoord,
        field_mode: crate::worldgen::TerrainFieldMode,
        geom: Arc<SurfaceGeometry>,
    ) {
        debug_assert_eq!(lod.level, 0);
        self.staged_meshes.insert(lod, geom);
        self.staged_lod_specs.remove(&lod);
        self.staged_lod_modes.insert(lod, field_mode);
        self.on_mesh_staged(lod);
    }

    #[cfg(test)]
    pub(super) fn stage_lod_mesh(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        refresh_rev: Option<u64>,
        geom: Arc<SurfaceGeometry>,
    ) {
        let mode = self.desired_lod_field_mode(lod);
        self.stage_lod_mesh_in_mode(lod, spec, mode, refresh_rev, geom);
    }

    pub(super) fn stage_lod_mesh_in_mode(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        field_mode: crate::worldgen::TerrainFieldMode,
        refresh_rev: Option<u64>,
        geom: Arc<SurfaceGeometry>,
    ) {
        debug_assert!(lod.level > 0);
        self.staged_meshes.insert(lod, geom);
        self.staged_lod_specs.insert(lod, spec);
        self.staged_lod_modes.insert(lod, field_mode);
        if let Some(rev) = refresh_rev {
            self.staged_lod_refresh_revs.insert(lod, rev);
        } else {
            self.staged_lod_refresh_revs.remove(&lod);
        }
        self.on_mesh_staged(lod);
    }

    fn on_mesh_staged(&mut self, lod: LodCoord) {
        self.transitions.wake_lod(lod);
        if !self.is_desired(lod) {
            self.transitions.mark_staged_cleanup_dirty(lod);
            return;
        }
        if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
            self.transitions.mark_staged_cleanup_dirty(lod);
            return;
        }
        if !self.is_delivered(lod) {
            if let Some(anc) = self.find_delivered_ancestor(lod) {
                self.transitions
                    .mark_action_dirty(TransitionAction::Refine(anc));
            } else {
                self.transitions
                    .mark_action_dirty(TransitionAction::Deliver(lod));
            }
        } else if self.needs_delivered_spec_update(lod) {
            self.transitions
                .mark_action_dirty(TransitionAction::UpdateSpec(lod));
        } else {
            self.transitions.mark_staged_cleanup_dirty(lod);
        }
    }

    pub(super) fn sync_pending_spec_update(&mut self, lod: LodCoord) -> bool {
        if lod.level == 0 {
            return false;
        }
        let needs = self.needs_delivered_spec_update(lod);
        if needs {
            if self.pending_spec_updates.insert(lod) {
                self.coarsening_priorities_dirty = true;
            }
            self.transitions.mark_spec_promote_dirty(lod);
        } else if self.pending_spec_updates.remove(&lod) {
            self.coarsening_priorities_dirty = true;
            self.transitions
                .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        }
        needs
    }

    pub(super) fn rebuild_pending_spec_updates_full(&mut self) {
        let prev = std::mem::take(&mut self.pending_spec_updates);
        for lvl in 1..=MAX_LOD_LEVEL {
            for &coord in &self.delivered[lvl as usize] {
                let lod = LodCoord::new(lvl, coord);
                if self.needs_delivered_spec_update(lod) {
                    self.pending_spec_updates.insert(lod);
                    self.transitions.mark_spec_promote_dirty(lod);
                }
            }
        }
        for lod in prev {
            if !self.pending_spec_updates.contains(&lod) {
                self.transitions
                    .wake_action_waiters(TransitionAction::UpdateSpec(lod));
            }
        }
        self.coarsening_priorities_dirty = true;
    }

    pub(super) fn on_lod_delivered(&mut self, lod: LodCoord) {
        if lod.level > 0 && !self.stale_ancestor_counts.is_empty() {
            self.coarsening_priorities_dirty = true;
        }
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
    }

    pub(super) fn on_lod_unloaded(&mut self, lod: LodCoord) {
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Refine(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        if lod.level > 0 {
            // 同层粗节点卸载可能解除相邻待改面节点在 `added_faces` 上的零拷贝晋升阻塞。
            for (_, dir) in TRANSITION_FACE_DIRS {
                if let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2]) {
                    let nb = LodCoord::new(lod.level, nb_c);
                    if self.pending_spec_updates.contains(&nb) {
                        self.transitions.mark_spec_promote_dirty(nb);
                    }
                }
            }
        }
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
    }

    pub(super) fn on_lod_refresh_completed(&mut self, lod: LodCoord) {
        if self.pending_spec_updates.contains(&lod) {
            self.transitions.mark_spec_promote_dirty(lod);
        }
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
        self.transitions.wake_lod(lod);
    }

    pub(super) fn wake_lod(&mut self, lod: LodCoord) {
        self.transitions.wake_lod(lod);
    }

    pub(super) fn wake_lod_and_action(&mut self, lod: LodCoord, act: TransitionAction) {
        self.transitions.wake_lod(lod);
        self.transitions.wake_action_waiters(act);
    }

    pub(super) fn mark_staged_l0_invalidated(&mut self, coord: ChunkCoord) {
        let lod = LodCoord::l0(coord);
        if self.staged_meshes.contains_key(&lod) {
            self.transitions.mark_staged_cleanup_dirty(lod);
        }
    }

    /// 供低频全局状态变化（`force` 切面重算、`max_lod` 切换、编辑修改 `active_surface_dirty_l0` 或故障事件）
    /// 将当前活跃的过渡候选重新入队，并清空可能失效的旧等待链。
    pub(super) fn mark_all_transitions_dirty(&mut self) {
        self.transitions.lod_waiters.clear();
        self.transitions.action_waiters.clear();
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
        let spec_lods: Vec<LodCoord> = self.pending_spec_updates.iter().copied().collect();
        for lod in spec_lods {
            self.transitions.mark_spec_promote_dirty(lod);
        }
        let stale_lods: Vec<LodCoord> = self.stale_delivered.iter().copied().collect();
        for stale in stale_lods {
            if self.is_eligible_refine(stale) {
                self.transitions
                    .mark_action_dirty(TransitionAction::Refine(stale));
            } else {
                self.transitions.mark_stale_cleanup_dirty(stale);
            }
        }
        let staged_lods: Vec<LodCoord> = self.staged_meshes.keys().copied().collect();
        for lod in staged_lods {
            self.transitions.mark_staged_cleanup_dirty(lod);
        }
    }

    pub(super) fn flush_ready_transitions(&mut self, events: &mut Vec<WorldEvent>) {
        if self.staged_meshes.is_empty() && self.stale_delivered.is_empty() {
            self.transitions.clear_when_idle();
            return;
        }
        if !self.transitions.has_pending_work() {
            return;
        }
        let mut scratch = std::mem::take(&mut self.transitions.scratch);
        scratch.known_blocked.clear();

        loop {
            let mut progressed = false;

            if self.transitions.empty_retire_dirty {
                self.transitions.empty_retire_dirty = false;
                if self.retire_safe_empty_ancestors(events) {
                    scratch.known_blocked.clear();
                    progressed = true;
                }
            }
            if !self.transitions.dirty_spec_promote.is_empty()
                && self.promote_dirty_surface_free_delivered_specs()
            {
                scratch.known_blocked.clear();
                progressed = true;
            }

            while let Some(stale) = self.transitions.pop_stale_cleanup() {
                if !self.stale_delivered.contains(&stale) {
                    continue;
                }
                if let Some(anc) = self.find_desired_ancestor(stale) {
                    if self.is_delivered(anc) {
                        self.remove_stale_delivered(stale);
                        if self.remove_delivered(stale) {
                            self.push_mesh_unloaded_event(stale, events);
                            scratch.known_blocked.clear();
                            progressed = true;
                        }
                    }
                } else if self.is_eligible_refine(stale) {
                    self.transitions
                        .mark_action_dirty(TransitionAction::Refine(stale));
                } else {
                    self.remove_stale_delivered(stale);
                    if self.remove_delivered(stale) {
                        self.push_mesh_unloaded_event(stale, events);
                        scratch.known_blocked.clear();
                        progressed = true;
                    }
                }
            }

            while let Some(lod) = self.transitions.pop_staged_cleanup() {
                if !self.staged_meshes.contains_key(&lod) {
                    continue;
                }
                if !self.is_desired(lod) {
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_specs.remove(&lod);
                    self.staged_lod_modes.remove(&lod);
                    self.staged_lod_refresh_revs.remove(&lod);
                    if lod.level == 0 {
                        self.release_visual_l0_geometry(lod.coord);
                    }
                    continue;
                }
                if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                    self.staged_meshes.remove(&lod);
                    self.staged_lod_modes.remove(&lod);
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
                if !self.is_delivered(lod) {
                    if let Some(anc) = self.find_delivered_ancestor(lod) {
                        self.transitions
                            .mark_action_dirty(TransitionAction::Refine(anc));
                    } else {
                        self.transitions
                            .mark_action_dirty(TransitionAction::Deliver(lod));
                    }
                } else if self.needs_delivered_spec_update(lod) {
                    self.transitions
                        .mark_action_dirty(TransitionAction::UpdateSpec(lod));
                } else {
                    let is_fresh_refresh = lod.level > 0
                        && self.lod_overlay.has_refresh(lod)
                        && self.is_staged_lod_content_current(lod);
                    let staged_geom = self.staged_meshes.remove(&lod);
                    self.staged_lod_specs.remove(&lod);
                    let staged_mode = self.staged_lod_modes.remove(&lod);
                    let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                    let is_fresh_mode_flip = lod.level > 0
                        && staged_mode.is_some_and(|mode| {
                            mode == self.desired_lod_field_mode(lod)
                                && self.delivered_lod_modes.get(&lod) != Some(&mode)
                        });
                    if (is_fresh_refresh || is_fresh_mode_flip)
                        && let Some(geom) = staged_geom
                    {
                        self.remove_stale_delivered(lod);
                        if let Some(mode) = staged_mode {
                            self.delivered_lod_modes.insert(lod, mode);
                        }
                        self.lod_overlay
                            .complete_refresh_if_matches(lod, staged_refresh_rev);
                        self.push_mesh_ready_event(lod, geom, events);
                        self.unload_stale_descendants(lod, events);
                        self.on_lod_refresh_completed(lod);
                        scratch.known_blocked.clear();
                        progressed = true;
                    }
                }
            }

            while let Some(act) = self.transitions.pop_action() {
                #[cfg(test)]
                {
                    self.transitions.flush_action_checks += 1;
                }
                if self.try_release_cluster(act, &mut scratch, events) {
                    scratch.known_blocked.clear();
                    progressed = true;
                }
            }

            if !progressed && !self.transitions.has_pending_work() {
                break;
            }
        }

        self.transitions.scratch = scratch;
        if self.staged_meshes.is_empty() && self.stale_delivered.is_empty() {
            self.transitions.clear_when_idle();
        }
    }

    fn try_release_cluster(
        &mut self,
        root: TransitionAction,
        scratch: &mut ClusterScratch,
        events: &mut Vec<WorldEvent>,
    ) -> bool {
        let attempt = self.try_collect_ready_cluster(root, scratch);
        if attempt != ClusterAttempt::Ready {
            self.transitions
                .record_failed_attempt(attempt, &scratch.blocked_waiter_edges);
            return false;
        }
        let mut batch_events = Vec::new();
        let mut unloaded_non_empty = Vec::new();
        let mut unloaded_refreshes = Vec::new();
        for act in scratch.cluster.drain(..) {
            match act {
                TransitionAction::Refine(anc) => {
                    self.release_refinement_tracked(
                        anc,
                        &mut batch_events,
                        &mut unloaded_non_empty,
                        &mut unloaded_refreshes,
                    );
                    self.transitions
                        .wake_action_waiters(TransitionAction::Refine(anc));
                }
                TransitionAction::Deliver(lod) | TransitionAction::UpdateSpec(lod) => {
                    if lod.level == 0 && !self.is_staged_l0_valid(lod.coord) {
                        self.staged_meshes.remove(&lod);
                        self.staged_lod_modes.remove(&lod);
                        self.release_visual_l0_geometry(lod.coord);
                        continue;
                    }
                    if let Some(geom) = self.staged_meshes.remove(&lod) {
                        let staged_spec = self.staged_lod_specs.remove(&lod);
                        let staged_mode = self.staged_lod_modes.remove(&lod);
                        let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                        self.remove_stale_delivered(lod);
                        self.insert_delivered(lod);
                        if let Some(spec) = staged_spec {
                            self.delivered_lod_specs.insert(lod, spec);
                            let _ = self.sync_pending_spec_update(lod);
                        }
                        if let Some(mode) = staged_mode {
                            self.delivered_lod_modes.insert(lod, mode);
                        }
                        if lod.level > 0 {
                            self.lod_overlay
                                .complete_refresh_if_matches(lod, staged_refresh_rev);
                            self.on_lod_refresh_completed(lod);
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
                        self.transitions.wake_lod(lod);
                        self.transitions.wake_action_waiters(act);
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
        scratch: &mut ClusterScratch,
    ) -> ClusterAttempt {
        if scratch.known_blocked.contains(&root) {
            return ClusterAttempt::AlreadyKnownBlocked;
        }
        match self.check_action_locally_ready(root) {
            LocalReadiness::Ready => {}
            LocalReadiness::Irrelevant => return ClusterAttempt::Irrelevant(root),
            LocalReadiness::BlockedOnLod(lod) => {
                scratch.known_blocked.insert(root);
                scratch.blocked_waiter_edges.clear();
                return ClusterAttempt::BlockedOnLod {
                    lod,
                    leaf_act: root,
                };
            }
        }
        scratch.cluster.clear();
        scratch.visited.clear();
        scratch.queue.clear();
        scratch.rev_edges.clear();
        scratch.blocked_waiter_edges.clear();
        scratch.visited.insert(root);
        scratch.queue.push(root);

        while let Some(act) = scratch.queue.pop() {
            if scratch.known_blocked.contains(&act) {
                scratch.mark_blocked_ancestors(act);
                scratch.cluster.clear();
                return ClusterAttempt::BlockedOnKnownChain;
            }
            match self.check_action_locally_ready(act) {
                LocalReadiness::Ready => {}
                LocalReadiness::Irrelevant => {
                    scratch.cluster.clear();
                    return ClusterAttempt::Irrelevant(act);
                }
                LocalReadiness::BlockedOnLod(lod) => {
                    scratch.mark_blocked_ancestors(act);
                    scratch.cluster.clear();
                    return ClusterAttempt::BlockedOnLod { lod, leaf_act: act };
                }
            }
            scratch.cluster.push(act);
            let mut hit_known: Option<TransitionAction> = None;
            self.push_action_dependencies(act, &mut |dep| {
                if hit_known.is_some() {
                    return;
                }
                if scratch.known_blocked.contains(&dep) {
                    hit_known = Some(dep);
                    return;
                }
                scratch.rev_edges.entry(dep).or_default().push(act);
                if scratch.visited.insert(dep) {
                    scratch.queue.push(dep);
                }
            });
            if let Some(known_dep) = hit_known {
                scratch.mark_blocked_ancestors(act);
                scratch.cluster.clear();
                return ClusterAttempt::BlockedOnKnownAction {
                    known_dep,
                    blocked_act: act,
                };
            }
        }
        ClusterAttempt::Ready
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
    pub(super) fn is_eligible_refine(&self, anc: LodCoord) -> bool {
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

    pub(super) fn for_each_desired_leaf(&self, node: LodCoord, f: &mut impl FnMut(LodCoord)) {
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

    fn check_action_locally_ready(&self, act: TransitionAction) -> LocalReadiness {
        match act {
            TransitionAction::Refine(anc) => {
                if !self.is_eligible_refine(anc) {
                    return LocalReadiness::Irrelevant;
                }
                match self.first_unready_desired_descendant(anc) {
                    Some(missing) => LocalReadiness::BlockedOnLod(missing),
                    None => LocalReadiness::Ready,
                }
            }
            TransitionAction::Deliver(lod) => {
                if !self.is_desired(lod) || self.is_delivered(lod) {
                    return LocalReadiness::Irrelevant;
                }
                if let Some(anc) = self.find_delivered_ancestor(lod) {
                    return LocalReadiness::BlockedOnLod(anc);
                }
                if !self.staged_meshes.contains_key(&lod) {
                    return LocalReadiness::BlockedOnLod(lod);
                }
                let ready = if lod.level == 0 {
                    self.is_staged_l0_valid(lod.coord)
                } else {
                    self.is_staged_lod_content_current(lod)
                        && self.staged_lod_specs.get(&lod).copied()
                            == Some(self.lod_tree.transition_spec(lod))
                };
                if ready {
                    LocalReadiness::Ready
                } else {
                    LocalReadiness::BlockedOnLod(lod)
                }
            }
            TransitionAction::UpdateSpec(lod) => {
                if !self.needs_delivered_spec_update(lod) {
                    return LocalReadiness::Irrelevant;
                }
                let ready = self.is_staged_lod_content_current(lod)
                    && self.staged_meshes.contains_key(&lod)
                    && self.staged_lod_specs.get(&lod).copied()
                        == Some(self.lod_tree.transition_spec(lod));
                if ready {
                    LocalReadiness::Ready
                } else {
                    LocalReadiness::BlockedOnLod(lod)
                }
            }
        }
    }

    pub(super) fn push_action_dependencies(
        &self,
        act: TransitionAction,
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
                if lod.level > 0 && self.stale_ancestor_count(lod) > 0 {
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
                        && self.stale_ancestor_count(nb_same) > 0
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

    /// 对增量脏队列 `dirty_spec_promote` 中受影响共享面及棱角全处于权威均匀无表面态的粗节点，
    /// 原位零拷贝晋升 `delivered_lod_specs`，消除每帧全表扫描 `delivered_lod_specs` 的常驻开销。
    fn promote_dirty_surface_free_delivered_specs(&mut self) -> bool {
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
            if self.delivered_lod_specs.get(&lod) == Some(&new_spec) {
                self.pending_spec_updates.remove(&lod);
                continue;
            }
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
        if self.delivered_lod_modes.get(&lod) != Some(&desired_mode) {
            if self.generator.may_have_deep_caves_beyond_mouth(
                lod,
                crate::worldgen::DEFAULT_CAVE_MOUTH_DEPTH_VOXELS,
            ) {
                return false;
            }
            self.delivered_lod_modes.insert(lod, desired_mode);
        }
        self.delivered_lod_specs.insert(lod, new_spec);
        if self.pending_spec_updates.remove(&lod) {
            self.coarsening_priorities_dirty = true;
        }
        self.staged_meshes.remove(&lod);
        self.staged_lod_specs.remove(&lod);
        self.staged_lod_modes.remove(&lod);
        self.staged_lod_refresh_revs.remove(&lod);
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
    fn retire_safe_empty_ancestors(&mut self, events: &mut Vec<WorldEvent>) -> bool {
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
            self.remove_stale_delivered(anc);
            if self.remove_delivered(anc) {
                self.push_mesh_unloaded_event(anc, events);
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
        self.remove_stale_delivered(anc);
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
                self.staged_lod_modes.remove(&lod);
                self.release_visual_l0_geometry(lod.coord);
                return;
            }
            if let Some(geom) = self.staged_meshes.remove(&lod) {
                let staged_spec = self.staged_lod_specs.remove(&lod);
                let staged_mode = self.staged_lod_modes.remove(&lod);
                let staged_refresh_rev = self.staged_lod_refresh_revs.remove(&lod);
                self.remove_stale_delivered(lod);
                self.insert_delivered(lod);
                if let Some(spec) = staged_spec {
                    self.delivered_lod_specs.insert(lod, spec);
                    let _ = self.sync_pending_spec_update(lod);
                }
                if let Some(mode) = staged_mode {
                    self.delivered_lod_modes.insert(lod, mode);
                }
                if lod.level > 0 {
                    self.lod_overlay
                        .complete_refresh_if_matches(lod, staged_refresh_rev);
                    self.on_lod_refresh_completed(lod);
                }
                self.push_mesh_ready_event(lod, geom, events);
                self.unload_stale_descendants_tracked(
                    lod,
                    events,
                    unloaded_non_empty,
                    unloaded_refreshes,
                );
                self.transitions
                    .wake_action_waiters(TransitionAction::Deliver(lod));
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
        if anc.level == 0 || self.stale_ancestor_count(anc) == 0 {
            return;
        }
        let mut descendants = Vec::new();
        self.collect_stale_descendants_under(anc, &mut descendants);
        for d in descendants {
            self.remove_stale_delivered(d);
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

    pub(super) fn push_mesh_ready_event(
        &mut self,
        lod: LodCoord,
        geom: Arc<SurfaceGeometry>,
        events: &mut Vec<WorldEvent>,
    ) {
        if lod.level > 0 {
            if geom.is_empty() {
                self.delivered_non_empty_lod.remove(&lod);
                if self.stale_delivered.contains(&lod) {
                    self.empty_stale_refine_candidates.insert(lod);
                    self.transitions.empty_retire_dirty = true;
                }
            } else {
                self.delivered_non_empty_lod.insert(lod);
                self.empty_stale_refine_candidates.remove(&lod);
            }
        } else if matches!(
            self.delivered_lod_modes.get(&lod),
            Some(crate::worldgen::TerrainFieldMode::MacroShell { .. })
        ) && !geom.is_empty()
        {
            self.delivered_non_empty_l0_shell.insert(lod.coord);
        } else {
            self.delivered_non_empty_l0_shell.remove(&lod.coord);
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

    fn first_unready_desired_descendant(&self, lod: LodCoord) -> Option<LodCoord> {
        if self.is_desired(lod) {
            let ready = self.is_delivered(lod)
                || (self.staged_meshes.contains_key(&lod)
                    && if lod.level > 0 {
                        self.is_staged_lod_content_current(lod)
                    } else {
                        self.is_staged_l0_valid(lod.coord)
                    })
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
    pub(super) fn overlaps_desired_space(&self, lod: LodCoord) -> bool {
        self.lod_tree.overlaps_desired_space(lod)
    }

    /// 白盒测试不变量核对：将全部增量过渡索引（`stale_ancestor_counts`、`empty_stale_refine_candidates`、
    /// `pending_spec_updates` 与 `pending_lod` 去重集合）与全表真值逐项比对，并核查无漏放行的就绪簇。
    #[cfg(test)]
    pub(super) fn assert_transition_index_consistent(&self) {
        let mut expected_anc_counts: HashMap<LodCoord, u32> = HashMap::new();
        let mut expected_empty_candidates: HashSet<LodCoord> = HashSet::new();
        for &d in &self.stale_delivered {
            if d.level > 0 && !self.delivered_non_empty_lod.contains(&d) {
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
            for &coord in &self.delivered[lvl as usize] {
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
                if lod.level == 0 {
                    assert!(
                        self.is_staged_l0_valid(lod.coord),
                        "staged_meshes 存在漏清理的过期 L0 节点 {lod:?}"
                    );
                }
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
