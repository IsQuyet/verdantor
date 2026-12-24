//! 常规格顶点构造、1:2 精确二分定位与场法线/材质混合采样。

use voxel::{CHUNK_EDGE_USIZE, NaturalId, NaturalSample};

use super::{
    BisectContext, CORNER_GRID_EDGE, CORNER_SLICE_AREA, FaceBasis, McScratch, SURFACE_F32,
    TRANSITION_INSET, TRANSITION_SLAB_LEN, TransitionFace, TransitionSpec, transition_slab_index,
};
use crate::neighborhood::{FIELD_EDGE, FIELD_EDGE2, FIELD_VOLUME, HALO};
use crate::surface::{
    INVALID_VERTEX, SurfaceGeometry, SurfaceVertex, add_material, bspline_weights,
};

#[inline]
pub(super) fn face_corner_xyz(basis: FaceBasis, cm_u: usize, cm_v: usize) -> [usize; 3] {
    [
        (basis.origin[0] + cm_u as i32 * basis.u_dir[0] + cm_v as i32 * basis.v_dir[0]) as usize,
        (basis.origin[1] + cm_u as i32 * basis.u_dir[1] + cm_v as i32 * basis.v_dir[1]) as usize,
        (basis.origin[2] + cm_u as i32 * basis.u_dir[2] + cm_v as i32 * basis.v_dir[2]) as usize,
    ]
}

#[inline]
pub(super) fn face_corner_pos(
    basis: FaceBasis,
    cm_u: usize,
    cm_v: usize,
    spec: TransitionSpec,
    grid_offset: f32,
) -> [f32; 3] {
    let pm = face_corner_xyz(basis, cm_u, cm_v);
    let mut pos = [pm[0] as f32, pm[1] as f32, pm[2] as f32];
    if spec.faces != 0 {
        let [px, py, pz] = pos;
        let dx = axis_transition_delta(
            spec,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
        );
        let dy = axis_transition_delta(
            spec,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
        );
        let dz = axis_transition_delta(
            spec,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
        );
        pos = [px + dx, py + dy, pz + dz];
    }
    [
        pos[0] + grid_offset,
        pos[1] + grid_offset,
        pos[2] + grid_offset,
    ]
}

/// 在共享粗角点 `(cm_u, cm_v)` 按与常规 MC 边顶点完全一致的内缩位移 `axis_transition_delta`
/// 生成或复用精确角点顶点，全程复用 `McScratch::corner_fallback`（零每块临时堆分配）与
/// 各向同性 3×3×3 角点材质采样（`pm ∈ [0..=32]³` 严格不越界）。
#[expect(
    clippy::too_many_arguments,
    reason = "过渡单元临界角点生成需要读取邻域密度/材质、复用的角点缓存、面基与内缩配置以保证位级位置一致"
)]
pub(super) fn resolve_corner_fallback_vertex(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    slab_m: &[NaturalId],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    corner_fallback: &mut Vec<u32>,
    corner_fallback_ready: &mut bool,
    basis: FaceBasis,
    cm_u: usize,
    cm_v: usize,
    spec: TransitionSpec,
    grid_offset: f32,
    out: &mut SurfaceGeometry,
) -> u32 {
    if !*corner_fallback_ready {
        if corner_fallback.len() != CORNER_SLICE_AREA {
            corner_fallback.resize(CORNER_SLICE_AREA, INVALID_VERTEX);
        } else {
            corner_fallback.fill(INVALID_VERTEX);
        }
        *corner_fallback_ready = true;
    }
    let slot = cm_u + CORNER_GRID_EDGE * cm_v;
    if corner_fallback[slot] != INVALID_VERTEX {
        return corner_fallback[slot];
    }

    let pm = face_corner_xyz(basis, cm_u, cm_v);
    let world_pos = face_corner_pos(basis, cm_u, cm_v, spec, grid_offset);

    let fidx = field_idx(pm[0] + HALO, pm[1] + HALO, pm[2] + HALO);
    let g = gradient_at_field(densities, fidx);
    let len_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    let normal = if len_sq > 1e-8 {
        let inv = 1.0 / len_sq.sqrt();
        [g[0] * inv, g[1] * inv, g[2] * inv]
    } else if densities[fidx] >= NaturalSample::SURFACE {
        // 粗侧空气 (>=128)、细侧实心 (<128) 时，由实向空法线沿 +w_dir（与 D 封口 CCW 几何法向 u×v = +w 一致）。
        [
            basis.w_dir[0] as f32,
            basis.w_dir[1] as f32,
            basis.w_dir[2] as f32,
        ]
    } else {
        [
            -basis.w_dir[0] as f32,
            -basis.w_dir[1] as f32,
            -basis.w_dir[2] as f32,
        ]
    };
    let (mut mats, mut weights) = point_materials_3d(
        materials,
        mat_accum,
        [pm[0] + HALO, pm[1] + HALO, pm[2] + HALO],
    );
    if mats[0].0 == 0 && slab_m.len() == TRANSITION_SLAB_LEN {
        // 当粗邻域全空气（例如薄层 |x-0.5|-0.01）导致粗材质为零时，回退采样细板条 w=1 交界面 3×3 邻域材质。
        let su = 2 * cm_u + 2;
        let sv = 2 * cm_v + 2;
        let w_int = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
        mat_accum.clear();
        for (ov, &vv) in [sv - 1, sv, sv + 1].iter().enumerate() {
            for (ou, &uu) in [su - 1, su, su + 1].iter().enumerate() {
                let m = slab_m[transition_slab_index(uu, vv, 1)];
                if m.0 != 0 {
                    add_material(mat_accum, m, w_int[ou] * w_int[ov]);
                }
            }
        }
        (mats, weights) = finalize_materials(mat_accum);
    }

    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(SurfaceVertex {
        position: world_pos,
        normal,
        materials: mats,
        weights,
    });
    corner_fallback[slot] = id;
    id
}

/// 当细分辨率板条与粗分辨率网格因量化临界（例如 `d_fine = 127 < 128` 而 `d_coarse = 128 >= 128`）
/// 在共享角点处出现符号临界偏差时，不篡改粗密度（严格保持与相邻无过渡粗块共享棱边一致），
/// 而是回退至该共享粗角点的精确角点顶点。
#[expect(
    clippy::too_many_arguments,
    reason = "过渡单元粗边临界回退需要读取邻域密度/材质、面基与内缩配置以保证位级位置一致"
)]
pub(super) fn resolve_missing_coarse_edge_vertex(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    slab_m: &[NaturalId],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    corner_fallback: &mut Vec<u32>,
    corner_fallback_ready: &mut bool,
    basis: FaceBasis,
    cu: usize,
    cv: usize,
    ei: usize,
    s: &[u8; 9],
    spec: TransitionSpec,
    grid_offset: f32,
    out: &mut SurfaceGeometry,
) -> u32 {
    let ((cu_a, cv_a, fa), (cu_b, cv_b, fb)) = match ei {
        12 => ((cu, cv, 0_usize), (cu + 1, cv, 2_usize)),
        13 => ((cu, cv + 1, 6_usize), (cu + 1, cv + 1, 8_usize)),
        14 => ((cu, cv, 0_usize), (cu, cv + 1, 6_usize)),
        15 => ((cu + 1, cv, 2_usize), (cu + 1, cv + 1, 8_usize)),
        _ => unreachable!(),
    };
    let face_grid_xyz = |u: usize, v: usize| -> [usize; 3] {
        [
            (basis.origin[0] + u as i32 * basis.u_dir[0] + v as i32 * basis.v_dir[0]) as usize,
            (basis.origin[1] + u as i32 * basis.u_dir[1] + v as i32 * basis.v_dir[1]) as usize,
            (basis.origin[2] + u as i32 * basis.u_dir[2] + v as i32 * basis.v_dir[2]) as usize,
        ]
    };
    let pa = face_grid_xyz(cu_a, cv_a);
    let pb = face_grid_xyz(cu_b, cv_b);
    let dc_a = densities[field_idx(pa[0] + HALO, pa[1] + HALO, pa[2] + HALO)];
    let dc_b = densities[field_idx(pb[0] + HALO, pb[1] + HALO, pb[2] + HALO)];
    let a_mismatch = (s[fa] < NaturalSample::SURFACE) != (dc_a < NaturalSample::SURFACE);
    let b_mismatch = (s[fb] < NaturalSample::SURFACE) != (dc_b < NaturalSample::SURFACE);
    let (cm_u, cm_v) = if a_mismatch || !b_mismatch {
        (cu_a, cv_a)
    } else {
        (cu_b, cv_b)
    };
    resolve_corner_fallback_vertex(
        densities,
        materials,
        slab_m,
        mat_accum,
        corner_fallback,
        corner_fallback_ready,
        basis,
        cm_u,
        cm_v,
        spec,
        grid_offset,
        out,
    )
}

#[inline]
pub(super) fn regular_edge_slot_mut(
    mc: &mut McScratch,
    edge_idx: usize,
    x: usize,
    y: usize,
) -> &mut u32 {
    match edge_idx {
        0 => &mut mc.slice_xy_curr[2 * (x + CORNER_GRID_EDGE * y)],
        1 => &mut mc.slice_xy_curr[2 * (x + CORNER_GRID_EDGE * (y + 1))],
        2 => &mut mc.slice_xy_next[2 * (x + CORNER_GRID_EDGE * y)],
        3 => &mut mc.slice_xy_next[2 * (x + CORNER_GRID_EDGE * (y + 1))],
        4 => &mut mc.slice_xy_curr[2 * (x + CORNER_GRID_EDGE * y) + 1],
        5 => &mut mc.slice_xy_curr[2 * (x + 1 + CORNER_GRID_EDGE * y) + 1],
        6 => &mut mc.slice_xy_next[2 * (x + CORNER_GRID_EDGE * y) + 1],
        7 => &mut mc.slice_xy_next[2 * (x + 1 + CORNER_GRID_EDGE * y) + 1],
        8 => &mut mc.slice_z[x + CORNER_GRID_EDGE * y],
        9 => &mut mc.slice_z[x + 1 + CORNER_GRID_EDGE * y],
        10 => &mut mc.slice_z[x + CORNER_GRID_EDGE * (y + 1)],
        11 => &mut mc.slice_z[x + 1 + CORNER_GRID_EDGE * (y + 1)],
        _ => unreachable!(),
    }
}

#[inline]
pub(super) fn record_coarse_face_edge(
    mc: &mut McScratch,
    transition_mask: u8,
    axis: usize,
    pa: [usize; 3],
    id: u32,
) {
    let [x, y, z] = pa;
    if axis != 0 {
        let local_axis = usize::from(axis == 2); // y->0 (u), z->1 (v)
        if x == 0 && (transition_mask & TransitionFace::NegX.bit()) != 0 {
            mc.coarse_face_edges[TransitionFace::NegX.index()]
                [2 * (y + CORNER_GRID_EDGE * z) + local_axis] = id;
        }
        if x == CHUNK_EDGE_USIZE && (transition_mask & TransitionFace::PosX.bit()) != 0 {
            // PosX: u=+Z, v=+Y -> z is u(0), y is v(1)
            let uv_axis = 1 - local_axis;
            mc.coarse_face_edges[TransitionFace::PosX.index()]
                [2 * (z + CORNER_GRID_EDGE * y) + uv_axis] = id;
        }
    }
    if axis != 1 {
        let local_axis = usize::from(axis == 0); // z->0 (u), x->1 (v)
        if y == 0 && (transition_mask & TransitionFace::NegY.bit()) != 0 {
            mc.coarse_face_edges[TransitionFace::NegY.index()]
                [2 * (z + CORNER_GRID_EDGE * x) + local_axis] = id;
        }
        if y == CHUNK_EDGE_USIZE && (transition_mask & TransitionFace::PosY.bit()) != 0 {
            let uv_axis = 1 - local_axis;
            mc.coarse_face_edges[TransitionFace::PosY.index()]
                [2 * (x + CORNER_GRID_EDGE * z) + uv_axis] = id;
        }
    }
    if axis != 2 {
        let local_axis = usize::from(axis == 1); // x->0 (u), y->1 (v)
        if z == 0 && (transition_mask & TransitionFace::NegZ.bit()) != 0 {
            mc.coarse_face_edges[TransitionFace::NegZ.index()]
                [2 * (x + CORNER_GRID_EDGE * y) + local_axis] = id;
        }
        if z == CHUNK_EDGE_USIZE && (transition_mask & TransitionFace::PosZ.bit()) != 0 {
            let uv_axis = 1 - local_axis;
            mc.coarse_face_edges[TransitionFace::PosZ.index()]
                [2 * (y + CORNER_GRID_EDGE * x) + uv_axis] = id;
        }
    }
}

/// 将原生 L0 边插值参数量化为固定 12 位二进分数（`1 / 4096` 体素）。
///
/// 块内局部顶点坐标范围在 `[0, 33.5]` 内（`f32` 最粗 ULP 为 `2^-18`）。当 `t_sub` 为 `2^-12` 的整数倍时，
/// 任意层级 `L ∈ 0..=4`（乃至 `L6`）的局部坐标 `(p_lo_local + 0.5 + t_sub) / 2^L` 均为 `2^-(12 + L) >= 2^-18`
/// 的精确二进分数，在局部 `f32` 与乘以 `2^L` 回到世界坐标时均零舍入误差，保证相邻不同原点/层级的粗细块
/// 对同一条原生子边算出逐位一致的世界坐标。
#[inline]
pub(super) fn quantize_edge_t(t: f32) -> f32 {
    const QUANT_SCALE: f32 = 4096.0;
    const QUANT_INV: f32 = 1.0 / QUANT_SCALE;
    (t.clamp(0.0, 1.0) * QUANT_SCALE).round() * QUANT_INV
}

/// 对异号粗边 `[world_a, world_a + (1 << level) * e_axis]` 执行 1:2 层级中点递归定位至原生 L0 子边，
/// 并在距等值面最近的原生端点处采样 6 邻域中心差分法线与交点附近表层材质。
///
/// 同一世界空间有向边在相邻同级粗块及 1:2 过渡面细边中产生完全一致的 `(world_a, axis, level)`，
/// 保证跨块与跨层级 1:2 过渡水密对齐（0 开放边）。
#[expect(
    clippy::too_many_arguments,
    reason = "1:2 粗边二分定位直接复用端点密度/材质、回调与材质累加缓冲，避免中间堆分配"
)]
pub(super) fn bisect_edge_vertex_attrs(
    world_a: [i128; 3],
    axis: usize,
    level: u8,
    da: u8,
    db: u8,
    ma: NaturalId,
    mb: NaturalId,
    sample_l0: &mut dyn FnMut(i128, i128, i128) -> NaturalSample,
    mat_accum: &mut Vec<(NaturalId, f32)>,
) -> (f32, [f32; 3], [NaturalId; 4], [f32; 4]) {
    let step = 1_i128 << level;
    let mut lo_off = 0_i128;
    let mut span = step;
    let mut d_lo = da;
    let mut d_hi = db;
    let mut m_lo = ma;
    let mut m_hi = mb;

    while span > 1 {
        let half = span >> 1;
        let mid_off = lo_off + half;
        let mut mid_w = world_a;
        mid_w[axis] += mid_off;
        let s_mid = sample_l0(mid_w[0], mid_w[1], mid_w[2]);
        let d_mid = s_mid.density();
        let m_mid = if s_mid.is_inside() {
            s_mid.material()
        } else {
            NaturalId(0)
        };
        if (d_lo < NaturalSample::SURFACE) != (d_mid < NaturalSample::SURFACE) {
            d_hi = d_mid;
            m_hi = m_mid;
        } else {
            lo_off = mid_off;
            d_lo = d_mid;
            m_lo = m_mid;
        }
        span = half;
    }

    let denom = f32::from(d_hi) - f32::from(d_lo);
    let t_sub = if denom.abs() > 0.0 {
        quantize_edge_t((SURFACE_F32 - f32::from(d_lo)) / denom)
    } else {
        0.5
    };
    let t = (lo_off as f32 + t_sub) / (step as f32);

    let mut p_lo = world_a;
    p_lo[axis] += lo_off;
    let mut p_hi = p_lo;
    p_hi[axis] += 1;

    let dist_lo = (i16::from(d_lo) - i16::from(NaturalSample::SURFACE)).abs();
    let dist_hi = (i16::from(d_hi) - i16::from(NaturalSample::SURFACE)).abs();
    let near_is_lo = dist_lo <= dist_hi;
    let p_near = if near_is_lo { p_lo } else { p_hi };

    let mut sample_at = |dx: i128, dy: i128, dz: i128| -> (u8, NaturalId) {
        let s = sample_l0(p_near[0] + dx, p_near[1] + dy, p_near[2] + dz);
        let m = if s.is_inside() {
            s.material()
        } else {
            NaturalId(0)
        };
        (s.density(), m)
    };

    // 沿 axis 的一侧即是原生子边的另一端，仅需补采反侧与 4 个切向邻点（共 5 次 L0 采样）。
    let mut extra_neighbors = [(0_u8, NaturalId(0)); 5];
    let mut extra_len = 0_usize;
    let mut push_extra = |dm: (u8, NaturalId)| {
        extra_neighbors[extra_len] = dm;
        extra_len += 1;
        dm
    };

    let (dxm, dxp) = if axis == 0 {
        if near_is_lo {
            (push_extra(sample_at(-1, 0, 0)), (d_hi, m_hi))
        } else {
            ((d_lo, m_lo), push_extra(sample_at(1, 0, 0)))
        }
    } else {
        (
            push_extra(sample_at(-1, 0, 0)),
            push_extra(sample_at(1, 0, 0)),
        )
    };
    let (dym, dyp) = if axis == 1 {
        if near_is_lo {
            (push_extra(sample_at(0, -1, 0)), (d_hi, m_hi))
        } else {
            ((d_lo, m_lo), push_extra(sample_at(0, 1, 0)))
        }
    } else {
        (
            push_extra(sample_at(0, -1, 0)),
            push_extra(sample_at(0, 1, 0)),
        )
    };
    let (dzm, dzp) = if axis == 2 {
        if near_is_lo {
            (push_extra(sample_at(0, 0, -1)), (d_hi, m_hi))
        } else {
            ((d_lo, m_lo), push_extra(sample_at(0, 0, 1)))
        }
    } else {
        (
            push_extra(sample_at(0, 0, -1)),
            push_extra(sample_at(0, 0, 1)),
        )
    };

    let mut g = [
        f32::from(dxp.0) - f32::from(dxm.0),
        f32::from(dyp.0) - f32::from(dym.0),
        f32::from(dzp.0) - f32::from(dzm.0),
    ];
    // 薄实体层 / 薄空腔处，p_near 反侧邻点已跨过另一侧界面，中心差分会失真甚至与三角形朝向完全反向。
    // 此时用未跨界的原生子边单侧差分（×2 对齐 2 格中心差分量纲）替代轴向分量，严格保持法线由实心指向空气。
    let d_near = if near_is_lo { d_lo } else { d_hi };
    let d_opp = match axis {
        0 => {
            if near_is_lo {
                dxm.0
            } else {
                dxp.0
            }
        }
        1 => {
            if near_is_lo {
                dym.0
            } else {
                dyp.0
            }
        }
        _ => {
            if near_is_lo {
                dzm.0
            } else {
                dzp.0
            }
        }
    };
    let g_edge_axis = f32::from(d_hi) - f32::from(d_lo);
    let opp_crosses_surface = (d_near < NaturalSample::SURFACE) != (d_opp < NaturalSample::SURFACE);
    if g_edge_axis != 0.0 && (opp_crosses_surface || g[axis] * g_edge_axis <= 0.0) {
        g[axis] = 2.0 * g_edge_axis;
    }

    let len_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    let normal = if len_sq > 1e-8 {
        let inv = 1.0 / len_sq.sqrt();
        [g[0] * inv, g[1] * inv, g[2] * inv]
    } else {
        let mut fallback = [0.0_f32; 3];
        fallback[axis] = if d_lo < d_hi { 1.0 } else { -1.0 };
        fallback
    };

    let solid_mat = if d_lo < NaturalSample::SURFACE {
        m_lo
    } else {
        m_hi
    };
    mat_accum.clear();
    let mut dom = solid_mat;
    let mut uniform_ok = dom.0 != 0;
    if solid_mat.0 != 0 {
        add_material(mat_accum, solid_mat, 4.0);
    }
    for &(d, m) in &extra_neighbors[..extra_len] {
        if d < NaturalSample::SURFACE && m.0 != 0 {
            if dom.0 == 0 {
                dom = m;
                uniform_ok = true;
            } else if m != dom {
                uniform_ok = false;
            }
            add_material(mat_accum, m, 1.0);
        }
    }
    let (mats, weights) = if uniform_ok {
        (
            [dom, NaturalId(0), NaturalId(0), NaturalId(0)],
            [1.0, 0.0, 0.0, 0.0],
        )
    } else {
        finalize_materials(mat_accum)
    };

    (t, normal, mats, weights)
}

#[expect(
    clippy::too_many_arguments,
    reason = "常规 MC 边顶点生成直接使用邻域密度、材质与工作缓冲引用，避免中间封装"
)]
pub(super) fn create_regular_edge_vertex(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    pa: [usize; 3],
    pb: [usize; 3],
    axis: usize,
    da: u8,
    db: u8,
    grid_offset: f32,
    spec: TransitionSpec,
    bisect: Option<&mut BisectContext<'_>>,
    out: &mut SurfaceGeometry,
) -> u32 {
    let (t, normal, mats, weights) = if let Some(ctx) = bisect
        && ctx.lod_level > 0
    {
        let step = 1_i128 << ctx.lod_level;
        let world_a = [
            ctx.origin_l0[0] + pa[0] as i128 * step,
            ctx.origin_l0[1] + pa[1] as i128 * step,
            ctx.origin_l0[2] + pa[2] as i128 * step,
        ];
        let ma = materials[field_idx(pa[0] + HALO, pa[1] + HALO, pa[2] + HALO)];
        let mb = materials[field_idx(pb[0] + HALO, pb[1] + HALO, pb[2] + HALO)];
        bisect_edge_vertex_attrs(
            world_a,
            axis,
            ctx.lod_level,
            da,
            db,
            ma,
            mb,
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
        let normal = edge_normal_3d(
            densities,
            field_idx(pa[0] + HALO, pa[1] + HALO, pa[2] + HALO),
            field_idx(pb[0] + HALO, pb[1] + HALO, pb[2] + HALO),
            axis,
            da,
            db,
            t,
        );
        let (mats, weights) = edge_materials_3d(
            materials,
            mat_accum,
            [pa[0] + HALO, pa[1] + HALO, pa[2] + HALO],
            axis,
            t,
        );
        (t, normal, mats, weights)
    };

    let mut pos = [pa[0] as f32, pa[1] as f32, pa[2] as f32];
    pos[axis] += t;

    if spec.faces != 0 {
        let [px, py, pz] = pos;
        let dx = axis_transition_delta(
            spec,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
        );
        let dy = axis_transition_delta(
            spec,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
        );
        let dz = axis_transition_delta(
            spec,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
        );
        pos = [px + dx, py + dy, pz + dz];
    }

    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(SurfaceVertex {
        position: [
            pos[0] + grid_offset,
            pos[1] + grid_offset,
            pos[2] + grid_offset,
        ],
        normal,
        materials: mats,
        weights,
    });
    id
}

#[expect(
    clippy::too_many_arguments,
    reason = "计算单轴方向考虑垂直邻块约束的过渡单元内缩位移"
)]
#[inline]
pub(super) fn axis_transition_delta(
    spec: TransitionSpec,
    coord: f32,
    neg_face: TransitionFace,
    pos_face: TransitionFace,
    u_coord: f32,
    u_neg: TransitionFace,
    u_pos: TransitionFace,
    v_coord: f32,
    v_neg: TransitionFace,
    v_pos: TransitionFace,
) -> f32 {
    let max_c = CHUNK_EDGE_USIZE as f32;
    if (spec.faces & neg_face.bit()) != 0 && coord < 1.0 {
        let fu = face_perp_factor(spec, neg_face, u_coord, u_neg, u_pos);
        let fv = face_perp_factor(spec, neg_face, v_coord, v_neg, v_pos);
        TRANSITION_INSET * fu * fv * (1.0 - coord)
    } else if (spec.faces & pos_face.bit()) != 0 && coord > max_c - 1.0 {
        let fu = face_perp_factor(spec, pos_face, u_coord, u_neg, u_pos);
        let fv = face_perp_factor(spec, pos_face, v_coord, v_neg, v_pos);
        -TRANSITION_INSET * fu * fv * (coord - (max_c - 1.0))
    } else {
        0.0
    }
}

#[inline]
pub(super) fn face_perp_factor(
    spec: TransitionSpec,
    face: TransitionFace,
    perp_coord: f32,
    perp_neg: TransitionFace,
    perp_pos: TransitionFace,
) -> f32 {
    let max_c = CHUNK_EDGE_USIZE as f32;
    if perp_coord < 1.0 {
        let allowed = (spec.faces & perp_neg.bit()) != 0
            || (spec.neighbor_faces[perp_neg.index()] & face.bit()) != 0;
        if allowed {
            1.0
        } else {
            perp_coord.clamp(0.0, 1.0)
        }
    } else if perp_coord > max_c - 1.0 {
        let allowed = (spec.faces & perp_pos.bit()) != 0
            || (spec.neighbor_faces[perp_pos.index()] & face.bit()) != 0;
        if allowed {
            1.0
        } else {
            (max_c - perp_coord).clamp(0.0, 1.0)
        }
    } else {
        1.0
    }
}

#[inline]
pub(super) const fn field_idx(fx: usize, fy: usize, fz: usize) -> usize {
    fx + FIELD_EDGE * (fy + FIELD_EDGE * fz)
}

#[inline]
pub(super) fn gradient_at_field(densities: &[u8; FIELD_VOLUME], idx: usize) -> [f32; 3] {
    [
        f32::from(densities[idx + 1]) - f32::from(densities[idx - 1]),
        f32::from(densities[idx + FIELD_EDGE]) - f32::from(densities[idx - FIELD_EDGE]),
        f32::from(densities[idx + FIELD_EDGE2]) - f32::from(densities[idx - FIELD_EDGE2]),
    ]
}

#[inline]
pub(super) fn edge_normal_3d(
    densities: &[u8; FIELD_VOLUME],
    idx_a: usize,
    idx_b: usize,
    axis: usize,
    da: u8,
    db: u8,
    t: f32,
) -> [f32; 3] {
    let ga = gradient_at_field(densities, idx_a);
    let gb = gradient_at_field(densities, idx_b);
    let inv_t = 1.0 - t;
    let gx = inv_t * ga[0] + t * gb[0];
    let gy = inv_t * ga[1] + t * gb[1];
    let gz = inv_t * ga[2] + t * gb[2];
    let len_sq = gx * gx + gy * gy + gz * gz;
    if len_sq > 1e-8 {
        let inv = 1.0 / len_sq.sqrt();
        return [gx * inv, gy * inv, gz * inv];
    }
    let mut fallback = [0.0_f32; 3];
    fallback[axis] = if da < db { 1.0 } else { -1.0 };
    fallback
}

pub(super) fn edge_materials_3d(
    materials: &[NaturalId; FIELD_VOLUME],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    pa_field: [usize; 3],
    axis: usize,
    t: f32,
) -> ([NaturalId; 4], [f32; 4]) {
    let [fx, fy, fz] = pa_field;
    // 快速路径：检查端点及最近邻若全为单一非零材料（或空气），直接返回 [m, 0, 0, 0]。
    let ma = materials[field_idx(fx, fy, fz)];
    let mb_idx = match axis {
        0 => field_idx(fx + 1, fy, fz),
        1 => field_idx(fx, fy + 1, fz),
        _ => field_idx(fx, fy, fz + 1),
    };
    let mb = materials[mb_idx];
    let dom = if ma.0 != 0 { ma } else { mb };

    let x_range = if axis == 0 {
        [fx - 1, fx, fx + 1, fx + 2]
    } else {
        [fx - 1, fx, fx + 1, fx]
    };
    let y_range = if axis == 1 {
        [fy - 1, fy, fy + 1, fy + 2]
    } else {
        [fy - 1, fy, fy + 1, fy]
    };
    let z_range = if axis == 2 {
        [fz - 1, fz, fz + 1, fz + 2]
    } else {
        [fz - 1, fz, fz + 1, fz]
    };

    let wt = bspline_weights(t);
    let w_int = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0];
    let wx = if axis == 0 { wt } else { w_int };
    let wy = if axis == 1 { wt } else { w_int };
    let wz = if axis == 2 { wt } else { w_int };
    let nx = if axis == 0 { 4 } else { 3 };
    let ny = if axis == 1 { 4 } else { 3 };
    let nz = if axis == 2 { 4 } else { 3 };

    mat_accum.clear();
    let mut uniform_ok = dom.0 != 0;
    for oz in 0..nz {
        let wz_v = wz[oz];
        let z_off = z_range[oz] * FIELD_EDGE2;
        for oy in 0..ny {
            let wyz = wy[oy] * wz_v;
            let y_off = z_off + y_range[oy] * FIELD_EDGE;
            for ox in 0..nx {
                let m = materials[y_off + x_range[ox]];
                if m.0 != 0 {
                    if m != dom {
                        uniform_ok = false;
                    }
                    add_material(mat_accum, m, wx[ox] * wyz);
                }
            }
        }
    }

    if uniform_ok {
        return (
            [dom, NaturalId(0), NaturalId(0), NaturalId(0)],
            [1.0, 0.0, 0.0, 0.0],
        );
    }

    finalize_materials(mat_accum)
}

/// 格点精确坐标 `[fx, fy, fz]`（`fx, fy, fz ∈ 2..=34`）的对称 3×3×3 B-spline 材质采样，
/// 严格访问 `[f-1..=f+1] ⊆ 1..=35 < FIELD_EDGE`，永不越界。
pub(super) fn point_materials_3d(
    materials: &[NaturalId; FIELD_VOLUME],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    p_field: [usize; 3],
) -> ([NaturalId; 4], [f32; 4]) {
    let [fx, fy, fz] = p_field;
    let center = materials[field_idx(fx, fy, fz)];
    let w_int = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
    let x_range = [fx - 1, fx, fx + 1];
    let y_range = [fy - 1, fy, fy + 1];
    let z_range = [fz - 1, fz, fz + 1];

    mat_accum.clear();
    let mut dom = center;
    let mut uniform_ok = dom.0 != 0;
    for (oz, &zz) in z_range.iter().enumerate() {
        let wz = w_int[oz];
        let z_off = zz * FIELD_EDGE2;
        for (oy, &yy) in y_range.iter().enumerate() {
            let wyz = w_int[oy] * wz;
            let y_off = z_off + yy * FIELD_EDGE;
            for (ox, &xx) in x_range.iter().enumerate() {
                let m = materials[y_off + xx];
                if m.0 != 0 {
                    if dom.0 == 0 {
                        dom = m;
                        uniform_ok = true;
                    } else if m != dom {
                        uniform_ok = false;
                    }
                    add_material(mat_accum, m, w_int[ox] * wyz);
                }
            }
        }
    }

    if uniform_ok {
        return (
            [dom, NaturalId(0), NaturalId(0), NaturalId(0)],
            [1.0, 0.0, 0.0, 0.0],
        );
    }

    finalize_materials(mat_accum)
}

#[inline]
pub(super) fn finalize_materials(mat_accum: &mut [(NaturalId, f32)]) -> ([NaturalId; 4], [f32; 4]) {
    if mat_accum.is_empty() {
        return ([NaturalId(0); 4], [0.0; 4]);
    }
    mat_accum.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let count = mat_accum.len().min(4);
    let total: f32 = mat_accum[..count].iter().map(|&(_, w)| w).sum();
    let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
    let mut ids = [NaturalId(0); 4];
    let mut weights = [0.0_f32; 4];
    for i in 0..count {
        ids[i] = mat_accum[i].0;
        weights[i] = mat_accum[i].1 * inv;
    }
    (ids, weights)
}
