//! 1:2 过渡面板条网格化、粗边一分为二与双侧捏合重剖分。

use voxel::{CHUNK_EDGE_USIZE, NaturalId, NaturalSample};

use super::{
    BisectContext, CORNER_GRID_EDGE, FaceBasis, McScratch, SURFACE_F32, TRANSITION_INSET,
    TRANSITION_SLAB_LEN, TRANSITION_SLAB_UV_EDGE, TransitionFace, TransitionSpec,
    clipping::{
        CapResult, distinct_pos, ear_clip_2d_on_face, emit_lifted_fine_only_tris,
        emit_quantization_mismatch_cap, min_perp_active_face_dist,
    },
    regular::{
        bisect_edge_vertex_attrs, field_idx, finalize_materials, quantize_edge_t,
        resolve_missing_coarse_edge_vertex,
    },
    transition_slab_index,
};
use crate::mc_tables::{TRANS_EDGES, trans_cell_tris};
use crate::neighborhood::{FIELD_EDGE, FIELD_EDGE2, FIELD_VOLUME, HALO};
use crate::surface::{
    INVALID_VERTEX, SurfaceGeometry, SurfaceVertex, add_material, bspline_weights,
    has_triangle_area,
};

#[expect(
    clippy::too_many_arguments,
    reason = "过渡面生成需要邻域密度/材质、工作缓冲、内缩配置与常规单元索引边界以支持临界角点与双侧捏合重剖分"
)]
pub(super) fn emit_transition_face(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    mc: &mut McScratch,
    face: TransitionFace,
    spec: TransitionSpec,
    grid_offset: f32,
    mut bisect: Option<&mut BisectContext<'_>>,
    regular_index_end: &mut usize,
    out: &mut SurfaceGeometry,
) {
    let fi = face.index();
    if mc.slab_densities[fi].len() != TRANSITION_SLAB_LEN {
        return;
    }
    let basis = FaceBasis::for_face(face);
    let slab_d = mc.slab_densities[fi].as_slice();
    let slab_m = mc.slab_materials[fi].as_slice();
    let coarse_edges = mc.coarse_face_edges[fi].as_slice();
    let corner_fallback = &mut mc.corner_fallback;
    let mat_accum = &mut mc.mat_accum;

    // 滚动行缓冲复用高分辨率 65×65 网格边顶点：每行 65 个角点各有 (u边, v边) 2 个槽位，共 3 行覆盖 2×2 细单元。
    const ROW_STRIDE: usize = (2 * CHUNK_EDGE_USIZE + 1) * 2;
    let mut fine_rows = [[INVALID_VERTEX; ROW_STRIDE]; 3];
    let mut corner_fallback_ready = false;

    let origin_fidx = field_idx(
        basis.origin[0] as usize + HALO,
        basis.origin[1] as usize + HALO,
        basis.origin[2] as usize + HALO,
    ) as isize;
    let u_stride = basis.u_dir[0] as isize
        + basis.u_dir[1] as isize * FIELD_EDGE as isize
        + basis.u_dir[2] as isize * FIELD_EDGE2 as isize;
    let v_stride = basis.v_dir[0] as isize
        + basis.v_dir[1] as isize * FIELD_EDGE as isize
        + basis.v_dir[2] as isize * FIELD_EDGE2 as isize;

    let sample_at =
        |fu: usize, fv: usize| -> u8 { slab_d[transition_slab_index(fu + 2, fv + 2, 1)] };

    for cv in 0..CHUNK_EDGE_USIZE {
        fine_rows[1].fill(INVALID_VERTEX);
        fine_rows[2].fill(INVALID_VERTEX);
        let fv_base = 2 * cv;
        let row_fidx = origin_fidx + cv as isize * v_stride;

        for cu in 0..CHUNK_EDGE_USIZE {
            let fu_base = 2 * cu;
            let s = [
                sample_at(fu_base, fv_base),
                sample_at(fu_base + 1, fv_base),
                sample_at(fu_base + 2, fv_base),
                sample_at(fu_base, fv_base + 1),
                sample_at(fu_base + 1, fv_base + 1),
                sample_at(fu_base + 2, fv_base + 1),
                sample_at(fu_base, fv_base + 2),
                sample_at(fu_base + 1, fv_base + 2),
                sample_at(fu_base + 2, fv_base + 2),
            ];

            let mut case_mask = 0_usize;
            for (i, &d) in s.iter().enumerate() {
                if d < NaturalSample::SURFACE {
                    case_mask |= 1_usize << i;
                }
            }
            if case_mask == 0 {
                continue;
            }

            let c0_fidx = row_fidx + cu as isize * u_stride;
            let dc0 = densities[c0_fidx as usize];
            let dc1 = densities[(c0_fidx + u_stride) as usize];
            let dc2 = densities[(c0_fidx + v_stride) as usize];
            let dc3 = densities[(c0_fidx + u_stride + v_stride) as usize];
            let cm = ((dc0 < NaturalSample::SURFACE) as u8)
                | (((dc1 < NaturalSample::SURFACE) as u8) << 1)
                | (((dc2 < NaturalSample::SURFACE) as u8) << 2)
                | (((dc3 < NaturalSample::SURFACE) as u8) << 3);
            let fcm = (((case_mask) & 1) as u8)
                | ((((case_mask >> 2) & 1) as u8) << 1)
                | ((((case_mask >> 6) & 1) as u8) << 2)
                | ((((case_mask >> 8) & 1) as u8) << 3);

            if case_mask == 511 {
                if cm != 15 {
                    let _ = emit_quantization_mismatch_cap(
                        cm,
                        fcm,
                        densities,
                        materials,
                        slab_m,
                        mat_accum,
                        coarse_edges,
                        corner_fallback,
                        &mut corner_fallback_ready,
                        basis,
                        cu,
                        cv,
                        spec,
                        grid_offset,
                        regular_index_end,
                        out,
                    );
                }
                continue;
            }

            let tri_edges = trans_cell_tris(case_mask);
            let tri_count = tri_edges.len() / 3;
            if tri_count == 0 {
                continue;
            }

            let cap = if cm != fcm && (cm & !fcm) == 0 {
                emit_quantization_mismatch_cap(
                    cm,
                    fcm,
                    densities,
                    materials,
                    slab_m,
                    mat_accum,
                    coarse_edges,
                    corner_fallback,
                    &mut corner_fallback_ready,
                    basis,
                    cu,
                    cv,
                    spec,
                    grid_offset,
                    regular_index_end,
                    out,
                )
            } else {
                CapResult {
                    cap_range: 0..0,
                    trans_edge_split: None,
                }
            };

            let mut edge_verts = [INVALID_VERTEX; 16];
            for &edge_idx in tri_edges {
                let ei = usize::from(edge_idx);
                if edge_verts[ei] != INVALID_VERTEX {
                    continue;
                }
                let vid = if ei >= 12 {
                    // 复用常规单元内缩面上的粗边顶点；若遇量化临界异号（d_coarse=128 vs d_fine=127），
                    // 回退至该共享粗角点精确位置而不篡改粗块密度。
                    let slot = match ei {
                        12 => 2 * (cu + CORNER_GRID_EDGE * cv),
                        13 => 2 * (cu + CORNER_GRID_EDGE * (cv + 1)),
                        14 => 2 * (cu + CORNER_GRID_EDGE * cv) + 1,
                        15 => 2 * (cu + 1 + CORNER_GRID_EDGE * cv) + 1,
                        _ => unreachable!(),
                    };
                    let cached = coarse_edges[slot];
                    if cached != INVALID_VERTEX {
                        cached
                    } else {
                        resolve_missing_coarse_edge_vertex(
                            densities,
                            materials,
                            slab_m,
                            mat_accum,
                            corner_fallback,
                            &mut corner_fallback_ready,
                            basis,
                            cu,
                            cv,
                            ei,
                            &s,
                            spec,
                            grid_offset,
                            out,
                        )
                    }
                } else {
                    let (ca, cb) = TRANS_EDGES[ei];
                    let au_off = usize::from(ca % 3);
                    let av_off = usize::from(ca / 3);
                    let bv_off = usize::from(cb / 3);
                    let axis_v = usize::from(bv_off > av_off); // 0 => U 边, 1 => V 边
                    let slot_idx = 2 * (fu_base + au_off) + axis_v;
                    let cached = fine_rows[av_off][slot_idx];
                    if cached != INVALID_VERTEX {
                        cached
                    } else {
                        let id = create_transition_fine_vertex(
                            slab_d,
                            slab_m,
                            mat_accum,
                            basis,
                            fu_base + au_off,
                            fv_base + av_off,
                            axis_v,
                            s[usize::from(ca)],
                            s[usize::from(cb)],
                            grid_offset,
                            bisect.as_deref_mut(),
                            out,
                        );
                        fine_rows[av_off][slot_idx] = id;
                        id
                    }
                };
                edge_verts[ei] = vid;
            }

            let w_depth_pos = |p: [f32; 3]| -> f32 {
                let rx = p[0] - (basis.origin[0] as f32 + grid_offset);
                let ry = p[1] - (basis.origin[1] as f32 + grid_offset);
                let rz = p[2] - (basis.origin[2] as f32 + grid_offset);
                (rx * basis.w_dir[0] as f32
                    + ry * basis.w_dir[1] as f32
                    + rz * basis.w_dir[2] as f32)
                    .abs()
            };

            let mut needs_pinch_retri = false;
            for ti in 0..tri_count {
                let e0 = tri_edges[ti * 3];
                let e1 = tri_edges[ti * 3 + 1];
                let e2 = tri_edges[ti * 3 + 2];
                let v0 = edge_verts[usize::from(e0)];
                let v1 = edge_verts[usize::from(e1)];
                let v2 = edge_verts[usize::from(e2)];
                let p0 = out.vertices[v0 as usize].position;
                let p1 = out.vertices[v1 as usize].position;
                let p2 = out.vertices[v2 as usize].position;
                let tri_has_coarse_edge = e0 >= 12 || e1 >= 12 || e2 >= 12;
                let all_on_w0 =
                    w_depth_pos(p0) <= 1e-4 && w_depth_pos(p1) <= 1e-4 && w_depth_pos(p2) <= 1e-4;
                // 仅当包含粗边（e >= 12）的三角形被双侧捏合压平至 w=0 平面，
                // 或三顶点互异但退化为零面积时触发重剖分；纯细面单元（无粗边）保留表项自带无重叠剖分或按 2D 耳切处理。
                if tri_has_coarse_edge
                    && all_on_w0
                    && distinct_pos(p0, p1)
                    && distinct_pos(p1, p2)
                    && distinct_pos(p2, p0)
                {
                    needs_pinch_retri = true;
                    break;
                }
                if !has_triangle_area(p0, p1, p2)
                    && distinct_pos(p0, p1)
                    && distinct_pos(p1, p2)
                    && distinct_pos(p2, p0)
                {
                    needs_pinch_retri = true;
                    break;
                }
            }

            let trans_start = out.indices.len();
            if !needs_pinch_retri {
                let mut fine_only_tris = [[0_u32; 3]; 12];
                let mut fine_only_len = 0_usize;
                for ti in 0..tri_count {
                    let e0 = tri_edges[ti * 3];
                    let e1 = tri_edges[ti * 3 + 1];
                    let e2 = tri_edges[ti * 3 + 2];
                    let v0 = edge_verts[usize::from(e0)];
                    let v1 = edge_verts[usize::from(e1)];
                    let v2 = edge_verts[usize::from(e2)];
                    if e0 < 12 && e1 < 12 && e2 < 12 {
                        if fine_only_len < fine_only_tris.len() {
                            fine_only_tris[fine_only_len] = [v0, v1, v2];
                            fine_only_len += 1;
                        }
                        continue;
                    }
                    let p0 = out.vertices[v0 as usize].position;
                    let p1 = out.vertices[v1 as usize].position;
                    let p2 = out.vertices[v2 as usize].position;
                    if has_triangle_area(p0, p1, p2) {
                        out.indices.extend_from_slice(&[v0, v1, v2]);
                    }
                }
                if fine_only_len > 0 {
                    emit_lifted_fine_only_tris(
                        &fine_only_tris[..fine_only_len],
                        face,
                        basis,
                        spec.faces,
                        grid_offset,
                        out,
                    );
                }
            } else {
                emit_pinched_transition_cell(
                    tri_edges,
                    &edge_verts,
                    face,
                    basis,
                    spec.faces,
                    grid_offset,
                    *regular_index_end,
                    cap.cap_range,
                    out,
                );
            }
            if let Some((da, db, vx)) = cap.trans_edge_split {
                let trans_end = out.indices.len();
                let _ = split_coarse_edge_in_range(da, db, vx, trans_start..trans_end, out);
            }
        }

        fine_rows[0] = fine_rows[2];
    }
}

/// 在指定索引范围内查找反向有向粗边 `(vb -> va)` 并用抬升中点 `v_mid` 一分为二。
pub(super) fn split_coarse_edge_in_range(
    va: u32,
    vb: u32,
    v_mid: u32,
    range: std::ops::Range<usize>,
    out: &mut SurfaceGeometry,
) -> bool {
    let pa = out.vertices[va as usize].position;
    let pb = out.vertices[vb as usize].position;
    let same_v = |id: u32, target_id: u32, target_pos: [f32; 3]| -> bool {
        id == target_id || !distinct_pos(out.vertices[id as usize].position, target_pos)
    };
    let mut split_any = false;
    let mut i = range.start;
    while i + 2 < range.end {
        let t0 = out.indices[i];
        let t1 = out.indices[i + 1];
        let t2 = out.indices[i + 2];
        let matched = if same_v(t0, vb, pb) && same_v(t1, va, pa) {
            Some((t2, t0, t1))
        } else if same_v(t1, vb, pb) && same_v(t2, va, pa) {
            Some((t0, t1, t2))
        } else if same_v(t2, vb, pb) && same_v(t0, va, pa) {
            Some((t1, t2, t0))
        } else {
            None
        };
        if let Some((other, e_start, e_end)) = matched {
            // 原 (other, e_start, e_end) -> (other, e_start, v_mid) + (other, v_mid, e_end)
            out.indices[i] = other;
            out.indices[i + 1] = e_start;
            out.indices[i + 2] = v_mid;
            out.indices.extend_from_slice(&[other, v_mid, e_end]);
            split_any = true;
        }
        i += 3;
    }
    split_any
}

/// 在常规单元三角形（及同单元刚补发的量化封口）中查找反向有向粗边 `(vb -> va)` 并用抬升中点 `v_mid` 一分为二，
/// 保持本块内部常规/过渡接缝严格水密且完全不触碰邻块外边界。
fn split_regular_coarse_edge(
    va: u32,
    vb: u32,
    v_mid: u32,
    regular_index_end: usize,
    cap_range: std::ops::Range<usize>,
    out: &mut SurfaceGeometry,
) -> bool {
    let mut split_any = split_coarse_edge_in_range(va, vb, v_mid, 0..regular_index_end, out);
    if !cap_range.is_empty() {
        split_any |= split_coarse_edge_in_range(va, vb, v_mid, cap_range, out);
    }
    split_any
}

/// 当过渡块外棱边由于相邻无过渡粗块约束而被捏合到 `w = 0` 时：
/// - 单侧捏合（轮廓环仍存在 `w > 0` 顶点）：从离交界面最远的顶点扇形重剖分，消除共线零面积三角；
/// - 双侧捏合（含粗边的轮廓环全部塌缩到 `w = 0` 平面，如角格 `mask = 1` 的交叉领结四边形）：
///   将本块独有的内部粗边 `(c_a -> c_b)` 中点沿 `basis.w_dir` 抬升至 `min(0.25 * inset, 0.5 * d_perp)`（块内 `w > 0`），
///   同步一分为二对应常规单元三角形，并以该抬升枢纽扇形剖分简单折线，彻底消除反向重叠与自交；
/// - 无粗边的独立细面环（如混合掩码中的独立细面岛）：按 2D 定向耳切剖分并同步抬升脱离 `w = 0`。
#[expect(
    clippy::too_many_arguments,
    reason = "捏合重剖分需要面标识、垂直面掩码、常规前缀与封口索引范围以保证无自交与水密"
)]
fn emit_pinched_transition_cell(
    tri_edges: &[u8],
    edge_verts: &[u32; 16],
    face: TransitionFace,
    basis: FaceBasis,
    active_faces: u8,
    grid_offset: f32,
    regular_index_end: usize,
    cap_range: std::ops::Range<usize>,
    out: &mut SurfaceGeometry,
) {
    // 1. 提取该单元所有三角形的净有向边界边 (eu, ev)（内部对角线互相抵消）。
    let mut next_edge = [u8::MAX; 16];
    let mut edge_pairs: [(u8, u8); 27] = [(0, 0); 27];
    let mut pair_count = 0_usize;

    for tri in tri_edges.chunks_exact(3) {
        for k in 0..3 {
            let u = tri[k];
            let v = tri[(k + 1) % 3];
            if let Some(pos) = edge_pairs[..pair_count]
                .iter()
                .position(|&(pu, pv)| pu == v && pv == u)
            {
                pair_count -= 1;
                edge_pairs[pos] = edge_pairs[pair_count];
            } else {
                edge_pairs[pair_count] = (u, v);
                pair_count += 1;
            }
        }
    }
    for &(u, v) in &edge_pairs[..pair_count] {
        next_edge[usize::from(u)] = v;
    }

    let w_depth = |p: [f32; 3]| -> f32 {
        let rx = p[0] - (basis.origin[0] as f32 + grid_offset);
        let ry = p[1] - (basis.origin[1] as f32 + grid_offset);
        let rz = p[2] - (basis.origin[2] as f32 + grid_offset);
        (rx * basis.w_dir[0] as f32 + ry * basis.w_dir[1] as f32 + rz * basis.w_dir[2] as f32).abs()
    };

    let mut visited = [false; 16];
    for start in 0..16_u8 {
        if next_edge[usize::from(start)] == u8::MAX || visited[usize::from(start)] {
            continue;
        }
        let mut cyc_edges = [0_u8; 16];
        let mut cyc = [0_u32; 16];
        let mut len = 0_usize;
        let mut cur = start;
        while !visited[usize::from(cur)] && cur != u8::MAX {
            visited[usize::from(cur)] = true;
            cyc_edges[len] = cur;
            cyc[len] = edge_verts[usize::from(cur)];
            len += 1;
            cur = next_edge[usize::from(cur)];
        }
        if len < 3 {
            continue;
        }
        // 选择离 w=0 交界面最远的顶点作为扇形枢纽
        let mut piv_idx = 0_usize;
        let mut best_w = -1.0_f32;
        for (i, &vid) in cyc[..len].iter().enumerate() {
            let w = w_depth(out.vertices[vid as usize].position);
            if w > best_w {
                best_w = w;
                piv_idx = i;
            }
        }

        if best_w <= 1e-4 {
            // 双侧捏合导致整个环塌缩在 w=0 平面：查找本块内部粗边 (e_a >= 12, e_b >= 12) 并抬升中点枢纽。
            let mut coarse_seg: Option<usize> = None;
            for i in 0..len {
                let next_i = (i + 1) % len;
                if cyc_edges[i] >= 12
                    && cyc_edges[next_i] >= 12
                    && distinct_pos(
                        out.vertices[cyc[i] as usize].position,
                        out.vertices[cyc[next_i] as usize].position,
                    )
                {
                    coarse_seg = Some(i);
                    break;
                }
            }
            if let Some(seg_i) = coarse_seg {
                let seg_next = (seg_i + 1) % len;
                let va = cyc[seg_i];
                let vb = cyc[seg_next];
                let vtx_a = out.vertices[va as usize];
                let vtx_b = out.vertices[vb as usize];
                let base_mid = [
                    0.5 * (vtx_a.position[0] + vtx_b.position[0]),
                    0.5 * (vtx_a.position[1] + vtx_b.position[1]),
                    0.5 * (vtx_a.position[2] + vtx_b.position[2]),
                ];
                let d_perp = min_perp_active_face_dist(base_mid, face, active_faces, grid_offset);
                let lift = (0.25 * TRANSITION_INSET).min(0.5 * d_perp);
                let mid_pos = [
                    base_mid[0] + lift * basis.w_dir[0] as f32,
                    base_mid[1] + lift * basis.w_dir[1] as f32,
                    base_mid[2] + lift * basis.w_dir[2] as f32,
                ];
                let nx = vtx_a.normal[0] + vtx_b.normal[0];
                let ny = vtx_a.normal[1] + vtx_b.normal[1];
                let nz = vtx_a.normal[2] + vtx_b.normal[2];
                let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
                let mid_normal = if nlen > 1e-6 {
                    [nx / nlen, ny / nlen, nz / nlen]
                } else {
                    vtx_a.normal
                };
                let v_mid =
                    u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
                out.vertices.push(SurfaceVertex {
                    position: mid_pos,
                    normal: mid_normal,
                    materials: vtx_a.materials,
                    weights: vtx_a.weights,
                });
                let _ = split_regular_coarse_edge(
                    va,
                    vb,
                    v_mid,
                    regular_index_end,
                    cap_range.clone(),
                    out,
                );
                // 环中 (va -> vb) 替换为 (va -> v_mid -> vb)，以 v_mid 为锥顶连接剩余非自交折线：
                for step in 1..len {
                    let c0 = cyc[(seg_i + step) % len];
                    let c1 = cyc[(seg_i + step + 1) % len];
                    let p0 = out.vertices[c0 as usize].position;
                    let p1 = out.vertices[c1 as usize].position;
                    if has_triangle_area(mid_pos, p0, p1) {
                        out.indices.extend_from_slice(&[v_mid, c0, c1]);
                    }
                }
                continue;
            }
            // 无粗边的纯细面 2D 多边形环：严禁盲目顶点扇剖，改用保留共线点且保证同号面积的 2D 耳切并受垂直面距离约束抬升。
            ear_clip_2d_on_face(&cyc[..len], face, basis, active_faces, grid_offset, out);
            continue;
        }

        let v_piv = cyc[piv_idx];
        let p_piv = out.vertices[v_piv as usize].position;
        for i in 1..(len - 1) {
            let va = cyc[(piv_idx + i) % len];
            let vb = cyc[(piv_idx + i + 1) % len];
            let pa = out.vertices[va as usize].position;
            let pb = out.vertices[vb as usize].position;
            if has_triangle_area(p_piv, pa, pb) {
                out.indices.extend_from_slice(&[v_piv, va, vb]);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "过渡面高分辨率边顶点直接读取板条缓冲并写入共享表面输出"
)]
fn create_transition_fine_vertex(
    slab_d: &[u8],
    slab_m: &[NaturalId],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    basis: FaceBasis,
    fu: usize,
    fv: usize,
    axis_v: usize,
    da: u8,
    db: u8,
    grid_offset: f32,
    bisect: Option<&mut BisectContext<'_>>,
    out: &mut SurfaceGeometry,
) -> u32 {
    let su = fu + 2;
    let sv = fv + 2;
    let sw = 1;
    let idx_a = transition_slab_index(su, sv, sw);
    let idx_b = if axis_v == 0 {
        transition_slab_index(su + 1, sv, sw)
    } else {
        transition_slab_index(su, sv + 1, sw)
    };
    let step_dir = if axis_v == 0 {
        basis.u_dir
    } else {
        basis.v_dir
    };

    let (t, normal, materials, weights) = if let Some(ctx) = bisect
        && ctx.lod_level > 1
    {
        let fine_level = ctx.lod_level - 1;
        let fine_step = 1_i128 << fine_level;
        let base_fine = [
            basis.origin[0] * 2,
            basis.origin[1] * 2,
            basis.origin[2] * 2,
        ];
        let dx = base_fine[0] + fu as i32 * basis.u_dir[0] + fv as i32 * basis.v_dir[0];
        let dy = base_fine[1] + fu as i32 * basis.u_dir[1] + fv as i32 * basis.v_dir[1];
        let dz = base_fine[2] + fu as i32 * basis.u_dir[2] + fv as i32 * basis.v_dir[2];
        let world_a = [
            ctx.origin_l0[0] + i128::from(dx) * fine_step,
            ctx.origin_l0[1] + i128::from(dy) * fine_step,
            ctx.origin_l0[2] + i128::from(dz) * fine_step,
        ];
        let axis = if step_dir[0] != 0 {
            0
        } else if step_dir[1] != 0 {
            1
        } else {
            2
        };
        bisect_edge_vertex_attrs(
            world_a,
            axis,
            fine_level,
            da,
            db,
            slab_m[idx_a],
            slab_m[idx_b],
            ctx.sample_l0,
            mat_accum,
        )
    } else {
        let denom = f32::from(db) - f32::from(da);
        let t = if denom.abs() > 0.0 {
            quantize_edge_t((SURFACE_F32 - f32::from(da)) / denom)
        } else {
            0.5
        };

        let grad_slab = |idx: usize| -> [f32; 3] {
            let gu = f32::from(slab_d[idx + 1]) - f32::from(slab_d[idx - 1]);
            let gv = f32::from(slab_d[idx + TRANSITION_SLAB_UV_EDGE])
                - f32::from(slab_d[idx - TRANSITION_SLAB_UV_EDGE]);
            let gw = f32::from(slab_d[idx + TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE])
                - f32::from(slab_d[idx - TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE]);
            [
                gu * basis.u_dir[0] as f32
                    + gv * basis.v_dir[0] as f32
                    + gw * basis.w_dir[0] as f32,
                gu * basis.u_dir[1] as f32
                    + gv * basis.v_dir[1] as f32
                    + gw * basis.w_dir[1] as f32,
                gu * basis.u_dir[2] as f32
                    + gv * basis.v_dir[2] as f32
                    + gw * basis.w_dir[2] as f32,
            ]
        };

        let ga = grad_slab(idx_a);
        let gb = grad_slab(idx_b);
        let inv_t = 1.0 - t;
        let gx = inv_t * ga[0] + t * gb[0];
        let gy = inv_t * ga[1] + t * gb[1];
        let gz = inv_t * ga[2] + t * gb[2];
        let len_sq = gx * gx + gy * gy + gz * gz;
        let normal = if len_sq > 1e-8 {
            let inv = 1.0 / len_sq.sqrt();
            [gx * inv, gy * inv, gz * inv]
        } else {
            let sign = if da < db { 1.0 } else { -1.0 };
            [
                step_dir[0] as f32 * sign,
                step_dir[1] as f32 * sign,
                step_dir[2] as f32 * sign,
            ]
        };

        let ma = slab_m[idx_a];
        let mb = slab_m[idx_b];
        let dom = if ma.0 != 0 { ma } else { mb };
        let u_range = if axis_v == 0 {
            [su - 1, su, su + 1, su + 2]
        } else {
            [su - 1, su, su + 1, su]
        };
        let v_range = if axis_v == 1 {
            [sv - 1, sv, sv + 1, sv + 2]
        } else {
            [sv - 1, sv, sv + 1, sv]
        };
        let w_range = [sw - 1, sw, sw + 1];
        let wt = bspline_weights(t);
        let w_int = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0];
        let wu = if axis_v == 0 { wt } else { w_int };
        let wv = if axis_v == 1 { wt } else { w_int };
        let nu = if axis_v == 0 { 4 } else { 3 };
        let nv = if axis_v == 1 { 4 } else { 3 };

        mat_accum.clear();
        let mut uniform_ok = dom.0 != 0;
        for ow in 0..3 {
            let ww = w_int[ow];
            let w_off = w_range[ow] * TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE;
            for ov in 0..nv {
                let wvw = wv[ov] * ww;
                let v_off = w_off + v_range[ov] * TRANSITION_SLAB_UV_EDGE;
                for ou in 0..nu {
                    let m = slab_m[v_off + u_range[ou]];
                    if m.0 != 0 {
                        if m != dom {
                            uniform_ok = false;
                        }
                        add_material(mat_accum, m, wu[ou] * wvw);
                    }
                }
            }
        }
        let (materials, weights) = if uniform_ok {
            (
                [dom, NaturalId(0), NaturalId(0), NaturalId(0)],
                [1.0, 0.0, 0.0, 0.0],
            )
        } else {
            finalize_materials(mat_accum)
        };
        (t, normal, materials, weights)
    };

    let base_pos = basis.map_fine_offset(fu as i32, fv as i32, 0);
    let delta = 0.5 * t;
    let position = [
        base_pos[0] + delta * step_dir[0] as f32 + grid_offset,
        base_pos[1] + delta * step_dir[1] as f32 + grid_offset,
        base_pos[2] + delta * step_dir[2] as f32 + grid_offset,
    ];

    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(SurfaceVertex {
        position,
        normal,
        materials,
        weights,
    });
    id
}
