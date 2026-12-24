//! 过渡面/棱位运算、编辑影响分类与权威体素影响盒计算。

use mesher::TransitionFace;
use voxel::CHUNK_EDGE;

use crate::{lod::LodCoord, streamer::EditedVoxels};

#[inline]
pub(in crate::streamer) const fn opposite_face(face: TransitionFace) -> TransitionFace {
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
pub(super) const fn face_axis(face: TransitionFace) -> usize {
    match face {
        TransitionFace::NegX | TransitionFace::PosX => 0,
        TransitionFace::NegY | TransitionFace::PosY => 1,
        TransitionFace::NegZ | TransitionFace::PosZ => 2,
    }
}

#[inline]
pub(super) const fn face_is_pos(face: TransitionFace) -> bool {
    matches!(
        face,
        TransitionFace::PosX | TransitionFace::PosY | TransitionFace::PosZ
    )
}

#[inline]
pub(super) const fn offset_to_face(dx: i64, dy: i64, dz: i64) -> Option<TransitionFace> {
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
pub(in crate::streamer) const fn transition_edge_bit(
    face_a: TransitionFace,
    face_b: TransitionFace,
) -> u16 {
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
pub(in crate::streamer) fn compute_lod_edit_impact(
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
pub(super) fn lod_voxel_span_i128(lod: LodCoord) -> Option<([i128; 3], i128, i128)> {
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
pub(in crate::streamer) fn transition_face_influence_box(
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
pub(in crate::streamer) fn transition_edge_influence_box(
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
pub(super) fn node_contact_influence_box(
    a: LodCoord,
    b: LodCoord,
) -> Option<([i128; 3], [i128; 3])> {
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
