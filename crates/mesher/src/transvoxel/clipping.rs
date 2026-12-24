//! 2D 多边形裁剪、量化失配封口、细面微抬升与定向耳切工具。

use voxel::{CHUNK_EDGE_USIZE, NaturalId};

use super::{
    CORNER_GRID_EDGE, FaceBasis, TRANSITION_INSET, TransitionFace, TransitionSpec,
    regular::{face_corner_pos, resolve_corner_fallback_vertex},
    slab::split_coarse_edge_in_range,
};
use crate::neighborhood::FIELD_VOLUME;
use crate::surface::{INVALID_VERTEX, SurfaceGeometry, SurfaceVertex, has_triangle_area};

#[derive(Clone, Copy)]
enum CapVertex {
    Corner(u8),
    Edge(u8),
}

#[derive(Clone, Copy, Default)]
struct FacePolyVert {
    vid: u32,
    uv: [f32; 2],
}

#[derive(Clone, Copy, Default)]
struct FacePoly {
    verts: [FacePolyVert; 8],
    len: usize,
}

impl FacePoly {
    #[inline]
    fn push(&mut self, v: FacePolyVert) {
        if self.len > 0
            && (v.uv[0] - self.verts[self.len - 1].uv[0]).abs()
                + (v.uv[1] - self.verts[self.len - 1].uv[1]).abs()
                <= 1e-5
        {
            return;
        }
        if self.len < self.verts.len() {
            self.verts[self.len] = v;
            self.len += 1;
        }
    }

    fn close(&mut self) {
        while self.len > 1
            && (self.verts[0].uv[0] - self.verts[self.len - 1].uv[0]).abs()
                + (self.verts[0].uv[1] - self.verts[self.len - 1].uv[1]).abs()
                <= 1e-5
        {
            self.len -= 1;
        }
    }

    fn area2(&self) -> f32 {
        if self.len < 3 {
            return 0.0;
        }
        let mut s = 0.0_f32;
        for i in 0..self.len {
            let a = self.verts[i].uv;
            let b = self.verts[(i + 1) % self.len].uv;
            s += a[0] * b[1] - b[0] * a[1];
        }
        s
    }
}

#[inline]
pub(super) fn project_face_uv(p: [f32; 3], basis: FaceBasis, grid_offset: f32) -> [f32; 2] {
    let rx = p[0] - (basis.origin[0] as f32 + grid_offset);
    let ry = p[1] - (basis.origin[1] as f32 + grid_offset);
    let rz = p[2] - (basis.origin[2] as f32 + grid_offset);
    [
        rx * basis.u_dir[0] as f32 + ry * basis.u_dir[1] as f32 + rz * basis.u_dir[2] as f32,
        rx * basis.v_dir[0] as f32 + ry * basis.v_dir[1] as f32 + rz * basis.v_dir[2] as f32,
    ]
}

/// 从 `out.indices[0..*regular_index_end]` 中 O(1) 交换删除指定起始下标 `tri_idx` 的常规三角形。
pub(super) fn remove_regular_triangle_at(
    tri_idx: usize,
    regular_index_end: &mut usize,
    out: &mut SurfaceGeometry,
) {
    let last_reg = *regular_index_end - 3;
    if tri_idx != last_reg {
        out.indices[tri_idx] = out.indices[last_reg];
        out.indices[tri_idx + 1] = out.indices[last_reg + 1];
        out.indices[tri_idx + 2] = out.indices[last_reg + 2];
    }
    let last_all = out.indices.len() - 3;
    if last_reg != last_all {
        out.indices[last_reg] = out.indices[last_all];
        out.indices[last_reg + 1] = out.indices[last_all + 1];
        out.indices[last_reg + 2] = out.indices[last_all + 2];
    }
    out.indices.truncate(last_all);
    *regular_index_end = last_reg;
}

pub(super) fn push_interpolated_face_vertex(
    va: u32,
    vb: u32,
    t: f32,
    out: &mut SurfaceGeometry,
) -> u32 {
    let a = out.vertices[va as usize];
    let b = out.vertices[vb as usize];
    let inv = 1.0 - t;
    let pos = [
        inv * a.position[0] + t * b.position[0],
        inv * a.position[1] + t * b.position[1],
        inv * a.position[2] + t * b.position[2],
    ];
    let nx = inv * a.normal[0] + t * b.normal[0];
    let ny = inv * a.normal[1] + t * b.normal[1];
    let nz = inv * a.normal[2] + t * b.normal[2];
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    let normal = if nlen > 1e-6 {
        [nx / nlen, ny / nlen, nz / nlen]
    } else {
        a.normal
    };
    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(SurfaceVertex {
        position: pos,
        normal,
        materials: a.materials,
        weights: a.weights,
    });
    id
}

fn clip_convex_halfplane(
    poly: &FacePoly,
    a: [f32; 2],
    b: [f32; 2],
    keep_left: bool,
    shared_crossing: Option<FacePolyVert>,
    out: &mut SurfaceGeometry,
) -> FacePoly {
    if poly.len < 3 {
        return FacePoly::default();
    }
    let sgn = if keep_left { 1.0_f32 } else { -1.0_f32 };
    let mut res = FacePoly::default();
    for i in 0..poly.len {
        let p = poly.verts[i];
        let q = poly.verts[(i + 1) % poly.len];
        let dp = cross2_uv(a, b, p.uv) * sgn;
        let dq = cross2_uv(a, b, q.uv) * sgn;
        if dp >= -1e-6 {
            res.push(p);
        }
        if (dp > 1e-6 && dq < -1e-6) || (dp < -1e-6 && dq > 1e-6) {
            let t = (dp / (dp - dq)).clamp(0.0, 1.0);
            let uv = [
                p.uv[0] + t * (q.uv[0] - p.uv[0]),
                p.uv[1] + t * (q.uv[1] - p.uv[1]),
            ];
            let vid = if let Some(sc) = shared_crossing
                && (uv[0] - sc.uv[0]).abs() + (uv[1] - sc.uv[1]).abs() <= 1e-4
            {
                sc.vid
            } else {
                push_interpolated_face_vertex(p.vid, q.vid, t, out)
            };
            res.push(FacePolyVert { vid, uv });
        }
    }
    res.close();
    if res.len < 3 {
        FacePoly::default()
    } else {
        res
    }
}

fn convex_intersect_area2(a: &FacePoly, b: &FacePoly) -> f32 {
    if a.len < 3 || b.len < 3 {
        return 0.0;
    }
    let mut rem = *a;
    for i in 0..b.len {
        if rem.len < 3 {
            return 0.0;
        }
        let u = b.verts[i].uv;
        let v = b.verts[(i + 1) % b.len].uv;
        let mut next = FacePoly::default();
        for k in 0..rem.len {
            let p = rem.verts[k];
            let q = rem.verts[(k + 1) % rem.len];
            let dp = cross2_uv(u, v, p.uv);
            let dq = cross2_uv(u, v, q.uv);
            if dp >= -1e-6 {
                next.push(p);
            }
            if (dp > 1e-6 && dq < -1e-6) || (dp < -1e-6 && dq > 1e-6) {
                let t = (dp / (dp - dq)).clamp(0.0, 1.0);
                next.push(FacePolyVert {
                    vid: INVALID_VERTEX,
                    uv: [
                        p.uv[0] + t * (q.uv[0] - p.uv[0]),
                        p.uv[1] + t * (q.uv[1] - p.uv[1]),
                    ],
                });
            }
        }
        next.close();
        rem = if next.len >= 3 {
            next
        } else {
            FacePoly::default()
        };
    }
    rem.area2()
}

fn emit_convex_poly_tris(poly: &FacePoly, reverse_cw: bool, out: &mut SurfaceGeometry) {
    if poly.len < 3 || poly.area2() <= 1e-6 {
        return;
    }
    let v0 = poly.verts[0].vid;
    let p0 = out.vertices[v0 as usize].position;
    for i in 1..(poly.len - 1) {
        let (va, vb) = if reverse_cw {
            (poly.verts[i + 1].vid, poly.verts[i].vid)
        } else {
            (poly.verts[i].vid, poly.verts[i + 1].vid)
        };
        if has_triangle_area(
            p0,
            out.vertices[va as usize].position,
            out.vertices[vb as usize].position,
        ) {
            out.indices.extend_from_slice(&[v0, va, vb]);
        }
    }
}

fn emit_convex_subtract(
    a: &FacePoly,
    b: &FacePoly,
    reverse_cw: bool,
    shared_crossing: Option<FacePolyVert>,
    out: &mut SurfaceGeometry,
) {
    let mut rem = *a;
    for i in 0..b.len {
        if rem.len < 3 {
            break;
        }
        let u = b.verts[i].uv;
        let v = b.verts[(i + 1) % b.len].uv;
        let outside = clip_convex_halfplane(&rem, u, v, false, shared_crossing, out);
        if outside.len >= 3 && outside.area2() > 1e-6 {
            emit_convex_poly_tris(&outside, reverse_cw, out);
        }
        rem = clip_convex_halfplane(&rem, u, v, true, shared_crossing, out);
    }
}

fn seg_interior_intersection(
    a: [f32; 2],
    b: [f32; 2],
    c: [f32; 2],
    d: [f32; 2],
) -> Option<(f32, [f32; 2])> {
    let rx = b[0] - a[0];
    let ry = b[1] - a[1];
    let sx = d[0] - c[0];
    let sy = d[1] - c[1];
    let den = rx * sy - ry * sx;
    if den.abs() < 1e-7 {
        return None;
    }
    let qpx = c[0] - a[0];
    let qpy = c[1] - a[1];
    let t = (qpx * sy - qpy * sx) / den;
    let u = (qpx * ry - qpy * rx) / den;
    if t > 1e-4 && t < 1.0 - 1e-4 && u > 1e-4 && u < 1.0 - 1e-4 {
        Some((t, [a[0] + t * rx, a[1] + t * ry]))
    } else {
        None
    }
}

pub(super) struct CapResult {
    pub(super) cap_range: std::ops::Range<usize>,
    /// 当 `R` 与 `D` 存在内部交叉点 `v_x` 时，返回 `D` 上被切分的有向边 `(da, db, v_x)`，
    /// 供同单元过渡三角形生成后同步切分匹配边 `(db -> da)` 以消除 T-junction。
    pub(super) trans_edge_split: Option<(u32, u32, u32)>,
}

/// 当共享 4 角点因粗细量化临界导致 `cm != fcm` 且 `cm ⊂ fcm`（翻转角点满足 `d_coarse = 128, d_fine = 127`）时，
/// 按 2D 覆盖域差集处理 `D = P(fcm) \ P(cm)` 与常规单元共面覆盖域 `R`：
/// - 无共面重叠时直接补发 `D`（封堵鞍点三角孔如 `mask 60 vs mask 255` 及多角临界缝）；
/// - 存在共面反向重叠（含不同对角线半格/全格重叠如 `REG[85]` vs `(0, 11)`）时，
///   移除 `R` 并仅输出严格互不重叠的 `R \ D`（CW）与 `D \ R`（CCW），若有交叉点则同步切分邻接常规/过渡边。
#[expect(
    clippy::too_many_arguments,
    reason = "量化异号粗面覆盖域差集需要读取粗边缓存、角点回退缓存、常规索引前缀与输出几何"
)]
pub(super) fn emit_quantization_mismatch_cap(
    cm: u8,
    fcm: u8,
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    slab_m: &[NaturalId],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    coarse_edges: &[u32],
    corner_fallback: &mut Vec<u32>,
    corner_fallback_ready: &mut bool,
    basis: FaceBasis,
    cu: usize,
    cv: usize,
    spec: TransitionSpec,
    grid_offset: f32,
    regular_index_end: &mut usize,
    out: &mut SurfaceGeometry,
) -> CapResult {
    use CapVertex::{Corner as C, Edge as E};

    let empty = CapResult {
        cap_range: 0..0,
        trans_edge_split: None,
    };

    let cap_tokens: (&[CapVertex], usize) = match (cm, fcm) {
        (0, 7) | (8, 15) => (&[C(0), C(1), C(2)], 3),
        (0, 11) | (4, 15) => (&[C(0), C(1), C(3)], 3),
        (0, 13) | (2, 15) => (&[C(0), C(3), C(2)], 3),
        (0, 14) | (1, 15) => (&[C(1), C(3), C(2)], 3),
        (0, 15) => (&[C(0), C(1), C(3), C(2)], 4),
        (1, 11) | (4, 14) => (&[C(1), C(3), E(14)], 3),
        (1, 13) | (2, 14) => (&[C(2), E(12), C(3)], 3),
        (2, 7) | (8, 13) => (&[C(0), E(15), C(2)], 3),
        (4, 7) | (8, 11) => (&[C(0), C(1), E(13)], 3),
        (6, 7) => (&[C(0), E(15), E(13)], 3),
        (6, 14) => (&[C(3), E(14), E(12)], 3),
        (9, 11) => (&[C(1), E(13), E(14)], 3),
        (9, 13) => (&[C(2), E(12), E(15)], 3),
        _ => return empty,
    };

    let mut d_poly = FacePoly::default();
    for &tok in &cap_tokens.0[..cap_tokens.1] {
        let vid = match tok {
            C(c) => {
                let (u, v) = match c {
                    0 => (cu, cv),
                    1 => (cu + 1, cv),
                    2 => (cu, cv + 1),
                    3 => (cu + 1, cv + 1),
                    _ => unreachable!(),
                };
                resolve_corner_fallback_vertex(
                    densities,
                    materials,
                    slab_m,
                    mat_accum,
                    corner_fallback,
                    corner_fallback_ready,
                    basis,
                    u,
                    v,
                    spec,
                    grid_offset,
                    out,
                )
            }
            E(e) => {
                let slot = match e {
                    12 => 2 * (cu + CORNER_GRID_EDGE * cv),
                    13 => 2 * (cu + CORNER_GRID_EDGE * (cv + 1)),
                    14 => 2 * (cu + CORNER_GRID_EDGE * cv) + 1,
                    15 => 2 * (cu + 1 + CORNER_GRID_EDGE * cv) + 1,
                    _ => unreachable!(),
                };
                let vid = coarse_edges[slot];
                if vid == INVALID_VERTEX {
                    return empty;
                }
                vid
            }
        };
        let uv = project_face_uv(out.vertices[vid as usize].position, basis, grid_offset);
        d_poly.push(FacePolyVert { vid, uv });
    }
    d_poly.close();
    if d_poly.len < 3 || d_poly.area2() <= 1e-6 {
        return empty;
    }

    // 收集本单元粗面上的全部 8 个候选点位置（4 角 + 最多 4 条激活粗边），线性扫描常规前缀定位共面 CW 三角形集合 R。
    let corner_positions = [
        face_corner_pos(basis, cu, cv, spec, grid_offset),
        face_corner_pos(basis, cu + 1, cv, spec, grid_offset),
        face_corner_pos(basis, cu, cv + 1, spec, grid_offset),
        face_corner_pos(basis, cu + 1, cv + 1, spec, grid_offset),
    ];
    let mut cand_pos = [[0.0_f32; 3]; 8];
    let mut cand_len = 4_usize;
    cand_pos[..4].copy_from_slice(&corner_positions);
    let edge_slots = [
        2 * (cu + CORNER_GRID_EDGE * cv),
        2 * (cu + CORNER_GRID_EDGE * (cv + 1)),
        2 * (cu + CORNER_GRID_EDGE * cv) + 1,
        2 * (cu + 1 + CORNER_GRID_EDGE * cv) + 1,
    ];
    for slot in edge_slots {
        let vid = coarse_edges[slot];
        if vid != INVALID_VERTEX {
            cand_pos[cand_len] = out.vertices[vid as usize].position;
            cand_len += 1;
        }
    }
    let is_cell_face_pos =
        |p: [f32; 3]| -> bool { cand_pos[..cand_len].iter().any(|&cp| !distinct_pos(p, cp)) };

    let mut reg_hits = [0_usize; 2];
    let mut reg_hit_count = 0_usize;
    let reg_end = *regular_index_end;
    let mut i = 0_usize;
    while i + 2 < reg_end {
        let p0 = out.vertices[out.indices[i] as usize].position;
        let p1 = out.vertices[out.indices[i + 1] as usize].position;
        let p2 = out.vertices[out.indices[i + 2] as usize].position;
        if is_cell_face_pos(p0) && is_cell_face_pos(p1) && is_cell_face_pos(p2) {
            let uv0 = project_face_uv(p0, basis, grid_offset);
            let uv1 = project_face_uv(p1, basis, grid_offset);
            let uv2 = project_face_uv(p2, basis, grid_offset);
            if cross2_uv(uv0, uv1, uv2) < -1e-6 && reg_hit_count < reg_hits.len() {
                reg_hits[reg_hit_count] = i;
                reg_hit_count += 1;
            }
        }
        i += 3;
    }

    if reg_hit_count == 0 {
        let start = out.indices.len();
        emit_convex_poly_tris(&d_poly, false, out);
        let end = out.indices.len();
        return CapResult {
            cap_range: start..end,
            trans_edge_split: None,
        };
    }

    // 构造常规共面凸多边形 R（转为 CCW 便于统一做 2D 凸集布尔差）。
    let mut r_poly = FacePoly::default();
    if reg_hit_count == 1 {
        let base = reg_hits[0];
        let v0 = out.indices[base];
        let v1 = out.indices[base + 1];
        let v2 = out.indices[base + 2];
        for vid in [v0, v2, v1] {
            let uv = project_face_uv(out.vertices[vid as usize].position, basis, grid_offset);
            r_poly.push(FacePolyVert { vid, uv });
        }
    } else {
        // 2 片 CW 共面常规三角覆盖整个粗格正方形 [C0, C1, C3, C2]
        let tri_verts = [
            out.indices[reg_hits[0]],
            out.indices[reg_hits[0] + 1],
            out.indices[reg_hits[0] + 2],
            out.indices[reg_hits[1]],
            out.indices[reg_hits[1] + 1],
            out.indices[reg_hits[1] + 2],
        ];
        let mut corner_vids = [INVALID_VERTEX; 4];
        for (ci, &cpos) in corner_positions.iter().enumerate() {
            for &vid in &tri_verts {
                if !distinct_pos(out.vertices[vid as usize].position, cpos) {
                    corner_vids[ci] = vid;
                    break;
                }
            }
        }
        if corner_vids.iter().all(|&v| v != INVALID_VERTEX) {
            for ci in [0_usize, 1, 3, 2] {
                let vid = corner_vids[ci];
                let uv = project_face_uv(out.vertices[vid as usize].position, basis, grid_offset);
                r_poly.push(FacePolyVert { vid, uv });
            }
        }
    }
    r_poly.close();

    if r_poly.len < 3 || convex_intersect_area2(&r_poly, &d_poly) <= 1e-6 {
        let start = out.indices.len();
        emit_convex_poly_tris(&d_poly, false, out);
        let end = out.indices.len();
        return CapResult {
            cap_range: start..end,
            trans_edge_split: None,
        };
    }

    // 存在真重叠：若 R 与 D 的内边相交，预先构造唯一共享交点 v_x，供 R\D、D\R 及邻接边同步切分。
    let mut crossing_info: Option<(
        FacePolyVert,
        FacePolyVert,
        FacePolyVert,
        FacePolyVert,
        FacePolyVert,
    )> = None;
    'outer: for ri in 0..r_poly.len {
        let ra = r_poly.verts[ri];
        let rb = r_poly.verts[(ri + 1) % r_poly.len];
        for di in 0..d_poly.len {
            let da = d_poly.verts[di];
            let db = d_poly.verts[(di + 1) % d_poly.len];
            if let Some((t_r, x_uv)) = seg_interior_intersection(ra.uv, rb.uv, da.uv, db.uv) {
                let vx_id = push_interpolated_face_vertex(ra.vid, rb.vid, t_r, out);
                let vx = FacePolyVert {
                    vid: vx_id,
                    uv: x_uv,
                };
                crossing_info = Some((ra, rb, da, db, vx));
                break 'outer;
            }
        }
    }

    // 倒序删除被重叠的常规共面三角形（交换删除保持 regular_index_end 前缀紧凑）。
    for idx in (0..reg_hit_count).rev() {
        remove_regular_triangle_at(reg_hits[idx], regular_index_end, out);
    }

    let (shared_x, trans_edge_split) = if let Some((ra, rb, da, db, vx)) = crossing_info {
        // r_poly 为 CCW (ra->rb)，原 CW 常规共面为 (rb->ra)，故常规内部邻接边为 (ra->rb)；
        // split_coarse_edge_in_range(va, vb, ...) 匹配 (vb->va)，传 (rb, ra) 切分常规边 (ra->rb)。
        let _ = split_coarse_edge_in_range(rb.vid, ra.vid, vx.vid, 0..*regular_index_end, out);
        (Some(vx), Some((da.vid, db.vid, vx.vid)))
    } else {
        (None, None)
    };

    let start = out.indices.len();
    // 仅输出严格互不重叠的覆盖差域：R \ D 保持 CW（-w 法向），D \ R 保持 CCW（+w 法向）。
    emit_convex_subtract(&r_poly, &d_poly, true, shared_x, out);
    emit_convex_subtract(&d_poly, &r_poly, false, shared_x, out);
    let end = out.indices.len();
    CapResult {
        cap_range: start..end,
        trans_edge_split,
    }
}

#[inline]
pub(super) fn distinct_pos(a: [f32; 3], b: [f32; 3]) -> bool {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz > 1e-10
}

#[inline]
pub(super) fn cross2_uv(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn point_in_or_on_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2], sign: f32) -> bool {
    let eps = -1e-6_f32;
    cross2_uv(a, b, p) * sign >= eps
        && cross2_uv(b, c, p) * sign >= eps
        && cross2_uv(c, a, p) * sign >= eps
}

/// 计算粗块局部坐标点 `p` 到所有**垂直于当前面 `face` 且已激活**的相邻过渡面的最小垂直距离。
/// 将任意纯细面盖帽的抬升高度钳制在 `<= 0.5 * d_perp`（重心）与 `<= 0.35 * d_perp`（内部边中点），
/// 即可保证相邻 2 面共享棱或 3 面共享角处的各面抬升三角严格落入互不相交的开楔形域 `w_f <= 0.5 * w_{f'}`，
/// 从数学上杜绝跨激活过渡面的 3D 非共面自交。
#[inline]
pub(super) fn min_perp_active_face_dist(
    p: [f32; 3],
    face: TransitionFace,
    active_faces: u8,
    grid_offset: f32,
) -> f32 {
    let lx = p[0] - grid_offset;
    let ly = p[1] - grid_offset;
    let lz = p[2] - grid_offset;
    let edge = CHUNK_EDGE_USIZE as f32;
    let face_axis = face.index() / 2;
    let mut min_d = f32::INFINITY;
    if face_axis != 0 {
        if (active_faces & TransitionFace::NegX.bit()) != 0 {
            min_d = min_d.min(lx.max(0.0));
        }
        if (active_faces & TransitionFace::PosX.bit()) != 0 {
            min_d = min_d.min((edge - lx).max(0.0));
        }
    }
    if face_axis != 1 {
        if (active_faces & TransitionFace::NegY.bit()) != 0 {
            min_d = min_d.min(ly.max(0.0));
        }
        if (active_faces & TransitionFace::PosY.bit()) != 0 {
            min_d = min_d.min((edge - ly).max(0.0));
        }
    }
    if face_axis != 2 {
        if (active_faces & TransitionFace::NegZ.bit()) != 0 {
            min_d = min_d.min(lz.max(0.0));
        }
        if (active_faces & TransitionFace::PosZ.bit()) != 0 {
            min_d = min_d.min((edge - lz).max(0.0));
        }
    }
    min_d
}

/// 对纯细面无粗边三角形集合（`e0, e1, e2 < 12`）执行受垂直激活面距离约束的连续高度抬升
/// （重心 `min(0.08 * inset, 0.5 * d_perp)`，共享内部边中点 `min(0.05 * inset, 0.35 * d_perp)`），
/// 严格保留全部 `w = 0` 外轮廓边（`0` 开放边）的同时，杜绝贴合 `w = 0` 的跨网格共面重叠与多面棱角 3D 自交。
pub(super) fn emit_lifted_fine_only_tris(
    raw_tris: &[[u32; 3]],
    face: TransitionFace,
    basis: FaceBasis,
    active_faces: u8,
    grid_offset: f32,
    out: &mut SurfaceGeometry,
) {
    let mut canon_ids = [INVALID_VERTEX; 16];
    let mut canon_len = 0_usize;
    let mut canonicalize = |vid: u32, out: &SurfaceGeometry| -> u32 {
        let p = out.vertices[vid as usize].position;
        for &existing in &canon_ids[..canon_len] {
            if !distinct_pos(out.vertices[existing as usize].position, p) {
                return existing;
            }
        }
        if canon_len < canon_ids.len() {
            canon_ids[canon_len] = vid;
            canon_len += 1;
        }
        vid
    };

    let mut tris = [[0_u32; 3]; 16];
    let mut tri_len = 0_usize;
    for &[r0, r1, r2] in raw_tris {
        let v0 = canonicalize(r0, out);
        let v1 = canonicalize(r1, out);
        let v2 = canonicalize(r2, out);
        if v0 == v1 || v1 == v2 || v2 == v0 {
            continue;
        }
        let p0 = out.vertices[v0 as usize].position;
        let p1 = out.vertices[v1 as usize].position;
        let p2 = out.vertices[v2 as usize].position;
        if has_triangle_area(p0, p1, p2) && tri_len < tris.len() {
            tris[tri_len] = [v0, v1, v2];
            tri_len += 1;
        }
    }
    if tri_len == 0 {
        return;
    }

    // 找出所有被两片非退化三角形反向共享的内部边 (u, v)，统一生成受垂直面距离约束的抬升中点顶点。
    let mut internal_mids = [(0_u32, 0_u32, INVALID_VERTEX); 24];
    let mut internal_len = 0_usize;
    let max_lift_edge = 0.05 * TRANSITION_INSET;
    for i in 0..tri_len {
        let t = tris[i];
        for k in 0..3 {
            let a = t[k];
            let b = t[(k + 1) % 3];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            if internal_mids[..internal_len]
                .iter()
                .any(|&(u, v, _)| u == lo && v == hi)
            {
                continue;
            }
            let has_twin = tris[..tri_len].iter().any(|&other| {
                (other[0] == b && other[1] == a)
                    || (other[1] == b && other[2] == a)
                    || (other[2] == b && other[0] == a)
            });
            if has_twin && internal_len < internal_mids.len() {
                let va = out.vertices[lo as usize];
                let vb = out.vertices[hi as usize];
                let base_mid = [
                    0.5 * (va.position[0] + vb.position[0]),
                    0.5 * (va.position[1] + vb.position[1]),
                    0.5 * (va.position[2] + vb.position[2]),
                ];
                let d_perp = min_perp_active_face_dist(base_mid, face, active_faces, grid_offset);
                let lift_edge = max_lift_edge.min(0.35 * d_perp);
                let pos = [
                    base_mid[0] + lift_edge * basis.w_dir[0] as f32,
                    base_mid[1] + lift_edge * basis.w_dir[1] as f32,
                    base_mid[2] + lift_edge * basis.w_dir[2] as f32,
                ];
                let nx = va.normal[0] + vb.normal[0];
                let ny = va.normal[1] + vb.normal[1];
                let nz = va.normal[2] + vb.normal[2];
                let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
                let normal = if nlen > 1e-6 {
                    [nx / nlen, ny / nlen, nz / nlen]
                } else {
                    va.normal
                };
                let mid_id =
                    u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
                out.vertices.push(SurfaceVertex {
                    position: pos,
                    normal,
                    materials: va.materials,
                    weights: va.weights,
                });
                internal_mids[internal_len] = (lo, hi, mid_id);
                internal_len += 1;
            }
        }
    }

    let max_lift_center = 0.08 * TRANSITION_INSET;
    for &[v0, v1, v2] in &tris[..tri_len] {
        let a = out.vertices[v0 as usize];
        let b = out.vertices[v1 as usize];
        let c = out.vertices[v2 as usize];
        let base_c = [
            (a.position[0] + b.position[0] + c.position[0]) / 3.0,
            (a.position[1] + b.position[1] + c.position[1]) / 3.0,
            (a.position[2] + b.position[2] + c.position[2]) / 3.0,
        ];
        let d_perp = min_perp_active_face_dist(base_c, face, active_faces, grid_offset);
        let lift_center = max_lift_center.min(0.5 * d_perp);
        let pos = [
            base_c[0] + lift_center * basis.w_dir[0] as f32,
            base_c[1] + lift_center * basis.w_dir[1] as f32,
            base_c[2] + lift_center * basis.w_dir[2] as f32,
        ];
        let nx = a.normal[0] + b.normal[0] + c.normal[0];
        let ny = a.normal[1] + b.normal[1] + c.normal[1];
        let nz = a.normal[2] + b.normal[2] + c.normal[2];
        let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
        let normal = if nlen > 1e-6 {
            [nx / nlen, ny / nlen, nz / nlen]
        } else {
            a.normal
        };
        let v_c = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
        out.vertices.push(SurfaceVertex {
            position: pos,
            normal,
            materials: a.materials,
            weights: a.weights,
        });
        let edges = [(v0, v1), (v1, v2), (v2, v0)];
        for (eu, ev) in edges {
            let (lo, hi) = if eu < ev { (eu, ev) } else { (ev, eu) };
            if let Some(&(_, _, v_m)) = internal_mids[..internal_len]
                .iter()
                .find(|&&(u, v, _)| u == lo && v == hi)
            {
                out.indices.extend_from_slice(&[v_c, eu, v_m, v_c, v_m, ev]);
            } else {
                out.indices.extend_from_slice(&[v_c, eu, ev]);
            }
        }
    }
}

/// 对完全位于 `w = 0` 交界面内的无粗边 2D 简单多边形环执行严格定向耳切并同步抬升脱离 `w = 0` 平面：
/// 保留所有共线中间点（防止 T-junction 长弦跨点）且保证每片三角形与多边形有向面积同号（防止非凸环反向折叠）。
pub(super) fn ear_clip_2d_on_face(
    cyc: &[u32],
    face: TransitionFace,
    basis: FaceBasis,
    active_faces: u8,
    grid_offset: f32,
    out: &mut SurfaceGeometry,
) {
    let mut rem = [0_u32; 16];
    let mut uv = [[0.0_f32; 2]; 16];
    let mut m = 0_usize;
    for &vid in cyc {
        let p = out.vertices[vid as usize].position;
        if m > 0 && !distinct_pos(out.vertices[rem[m - 1] as usize].position, p) {
            continue;
        }
        let rx = p[0] - (basis.origin[0] as f32 + grid_offset);
        let ry = p[1] - (basis.origin[1] as f32 + grid_offset);
        let rz = p[2] - (basis.origin[2] as f32 + grid_offset);
        rem[m] = vid;
        uv[m] = [
            rx * basis.u_dir[0] as f32 + ry * basis.u_dir[1] as f32 + rz * basis.u_dir[2] as f32,
            rx * basis.v_dir[0] as f32 + ry * basis.v_dir[1] as f32 + rz * basis.v_dir[2] as f32,
        ];
        m += 1;
    }
    while m > 1
        && !distinct_pos(
            out.vertices[rem[0] as usize].position,
            out.vertices[rem[m - 1] as usize].position,
        )
    {
        m -= 1;
    }
    if m < 3 {
        return;
    }

    let mut area2 = 0.0_f32;
    for i in 0..m {
        let a = uv[i];
        let b = uv[(i + 1) % m];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    if area2.abs() <= 1e-8 {
        return;
    }
    let sign = if area2 > 0.0 { 1.0_f32 } else { -1.0_f32 };

    let mut clipped_tris = [[0_u32; 3]; 16];
    let mut clipped_len = 0_usize;
    while m > 3 {
        let mut clipped_idx: Option<usize> = None;
        for i in 0..m {
            let prev = (i + m - 1) % m;
            let next = (i + 1) % m;
            let pa = uv[prev];
            let pb = uv[i];
            let pc = uv[next];
            if cross2_uv(pa, pb, pc) * sign <= 1e-7 {
                continue;
            }
            let mut blocked = false;
            for (j, &pj) in uv.iter().enumerate().take(m) {
                if j == prev || j == i || j == next {
                    continue;
                }
                if point_in_or_on_tri_2d(pj, pa, pb, pc, sign) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                let va = rem[prev];
                let vb = rem[i];
                let vc = rem[next];
                if has_triangle_area(
                    out.vertices[va as usize].position,
                    out.vertices[vb as usize].position,
                    out.vertices[vc as usize].position,
                ) && clipped_len < clipped_tris.len()
                {
                    clipped_tris[clipped_len] = [va, vb, vc];
                    clipped_len += 1;
                }
                clipped_idx = Some(i);
                break;
            }
        }
        if let Some(i) = clipped_idx {
            for k in i..(m - 1) {
                rem[k] = rem[k + 1];
                uv[k] = uv[k + 1];
            }
            m -= 1;
        } else {
            break;
        }
    }

    if m == 3 && cross2_uv(uv[0], uv[1], uv[2]) * sign > 1e-7 {
        let va = rem[0];
        let vb = rem[1];
        let vc = rem[2];
        if has_triangle_area(
            out.vertices[va as usize].position,
            out.vertices[vb as usize].position,
            out.vertices[vc as usize].position,
        ) && clipped_len < clipped_tris.len()
        {
            clipped_tris[clipped_len] = [va, vb, vc];
            clipped_len += 1;
        }
    }

    if clipped_len > 0 {
        emit_lifted_fine_only_tris(
            &clipped_tris[..clipped_len],
            face,
            basis,
            active_faces,
            grid_offset,
            out,
        );
    }
}
