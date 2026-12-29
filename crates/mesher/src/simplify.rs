//! 视觉粗层（L1–L4）锁边界内部半边坍缩 QEM 轻简化（无状态算法核）。
//!
//! 仅用于视觉粗网格轻量化，绝不用于 L0 或物理碰撞几何；通过严格锁死 6 面边界安全壳、
//! `regular_index_end` 之后的过渡/补帽/耳切顶点、硬方块与多材质接缝，以及半边坍缩、
//! 法线/翻转/流形 Link Condition 多重守卫，保证跨块水密性与视觉锐利特征无损。

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use voxel::NaturalId;

use crate::block_mesh::is_block_material;
use crate::surface::{SurfaceGeometry, SurfaceVertex};

/// 自适应粗层几何误差缩放因子下限（仅对纯自然平坦表面放宽，保护悬崖/洞穴/硬方块为 `1.0`）。
pub const MIN_COARSE_ERROR_SCALE: f32 = 0.35;
/// 法线方向一致性下限（`r = ||sum(A_i * n_i)|| / A_tot < 0.70` 视为洞穴/折角/浮空岛边缘等复杂 3D 结构）。
const MIN_DIRECTION_COHERENCE: f64 = 0.70;
/// 平坦表面法线偏差阈值（`1 - cos(10°) ≈ 0.015`）。
const FLAT_NORMAL_DEV: f64 = 0.015;
/// 陡峭表面法线偏差阈值（`1 - cos(28°) ≈ 0.12`）。
const STEEP_NORMAL_DEV: f64 = 0.12;
/// 相对主平面正交包络半厚平坦阈值（体素单元格单位）。
const FLAT_PLANE_SPREAD_CELLS: f64 = 0.5;
/// 相对主平面正交包络半厚陡峭阈值（体素单元格单位）。
const STEEP_PLANE_SPREAD_CELLS: f64 = 3.0;

/// 每个顶点保留的最大邻接三角形槽位数；超出则锁死不参与坍缩，避免高阶星形退化并杜绝堆分配。
const ADJ_SLOTS: usize = 24;
/// 半边坍缩两侧顶点法线最小点积（`cos(20°) ≈ 0.9397`），保护所有锐利山脊与崖边。
const MIN_VERTEX_NORMAL_DOT: f32 = 0.94;
/// 内部未锁死顶点相邻三角面法线最小点积（`~25.8°`），防止折角/山脊顶点沿棱滑动失真。
const MIN_INCIDENT_FACE_DOT: f32 = 0.90;
/// 坍缩后存活三角形新旧法线最小点积（`< 60°`），严格杜绝翻转。
const MIN_SURVIVING_FACE_DOT: f32 = 0.5;
/// 坍缩后三角形二倍面积平方下限，防止生成退化零面积三角形。
const MIN_AREA2_SQ: f32 = 1e-10;
/// 坍缩后三角形二倍面积平方与最长边平方的最小比值（防极细针状三角形）。
const MIN_ASPECT_RATIO_SQ: f32 = 1e-6;

/// 粗网格简化前后的轻量几何统计。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SimplifyStats {
    pub vertices_before: usize,
    pub vertices_after: usize,
    pub triangles_before: usize,
    pub triangles_after: usize,
    pub collapsed_edges: usize,
}

/// 可跨粗块复用的 QEM 简化工作区，避免后台线程反复分配临时缓冲。
#[derive(Debug, Default)]
pub struct SimplifyScratch {
    pinned: Vec<u8>,
    keep_forbidden: Vec<u8>,
    dead: Vec<u8>,
    tri_alive: Vec<u8>,
    tri_verts: Vec<[u32; 3]>,
    tri_normals: Vec<[f32; 3]>,
    quadrics: Vec<Quadric>,
    q_areas: Vec<f64>,
    versions: Vec<u32>,
    edge_records: Vec<EdgeRecord>,
    deg: Vec<u16>,
    adj_buf: Vec<u32>,
    adj_len: Vec<u8>,
    heap: BinaryHeap<CollapseCandidate>,
    vert_remap: Vec<u32>,
    compact_verts: Vec<SurfaceVertex>,
    compact_indices: Vec<u32>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Quadric {
    a2: f64,
    ab: f64,
    ac: f64,
    ad: f64,
    b2: f64,
    bc: f64,
    bd: f64,
    c2: f64,
    cd: f64,
    d2: f64,
}

impl Quadric {
    #[inline]
    fn from_plane(n: [f64; 3], d: f64, weight: f64) -> Self {
        let [a, b, c] = n;
        Self {
            a2: a * a * weight,
            ab: a * b * weight,
            ac: a * c * weight,
            ad: a * d * weight,
            b2: b * b * weight,
            bc: b * c * weight,
            bd: b * d * weight,
            c2: c * c * weight,
            cd: c * d * weight,
            d2: d * d * weight,
        }
    }

    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.a2 += rhs.a2;
        self.ab += rhs.ab;
        self.ac += rhs.ac;
        self.ad += rhs.ad;
        self.b2 += rhs.b2;
        self.bc += rhs.bc;
        self.bd += rhs.bd;
        self.c2 += rhs.c2;
        self.cd += rhs.cd;
        self.d2 += rhs.d2;
    }

    #[inline]
    fn eval(self, p: [f64; 3]) -> f64 {
        let [x, y, z] = p;
        (self.a2 * x * x
            + 2.0 * self.ab * x * y
            + 2.0 * self.ac * x * z
            + 2.0 * self.ad * x
            + self.b2 * y * y
            + 2.0 * self.bc * y * z
            + 2.0 * self.bd * y
            + self.c2 * z * z
            + 2.0 * self.cd * z
            + self.d2)
            .max(0.0)
    }
}

#[derive(Debug, Clone, Copy)]
struct EdgeRecord {
    lo: u32,
    hi: u32,
    dir: i8,
}

#[derive(Debug, Clone, Copy)]
struct CollapseCandidate {
    err_sq: f64,
    v_drop: u32,
    v_keep: u32,
    ver_drop: u32,
    ver_keep: u32,
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.err_sq.to_bits() == other.err_sq.to_bits()
            && self.v_drop == other.v_drop
            && self.v_keep == other.v_keep
            && self.ver_drop == other.ver_drop
            && self.ver_keep == other.ver_keep
    }
}

impl Eq for CollapseCandidate {}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .err_sq
            .total_cmp(&self.err_sq)
            .then_with(|| other.v_drop.cmp(&self.v_drop))
            .then_with(|| other.v_keep.cmp(&self.v_keep))
    }
}

/// 对视觉粗层（`lod_level >= 1`）执行锁边界内部半边坍缩 QEM 轻简化。
///
/// - `lod_level == 0` 直接原样返回（绝不触碰 L0 与物理几何）；
/// - `regular_index_end` 为常规 MC 三角形索引上界，`indices[regular_index_end..]` 的所有过渡/补帽/耳切顶点全部锁死。
pub fn simplify_coarse_surface(
    geometry: &mut SurfaceGeometry,
    lod_level: u8,
    regular_index_end: usize,
) -> SimplifyStats {
    let mut scratch = SimplifyScratch::default();
    simplify_coarse_surface_with_scratch(geometry, lod_level, regular_index_end, &mut scratch)
}

/// 复用 [`SimplifyScratch`] 执行视觉粗层（`lod_level >= 1`）锁边界内部半边坍缩 QEM 轻简化。
pub fn simplify_coarse_surface_with_scratch(
    geometry: &mut SurfaceGeometry,
    lod_level: u8,
    regular_index_end: usize,
    scratch: &mut SimplifyScratch,
) -> SimplifyStats {
    let v_count = geometry.vertices.len();
    let tri_count = geometry.indices.len() / 3;
    let initial_stats = SimplifyStats {
        vertices_before: v_count,
        vertices_after: v_count,
        triangles_before: tri_count,
        triangles_after: tri_count,
        collapsed_edges: 0,
    };
    if lod_level == 0 || v_count < 4 || tri_count < 4 || !geometry.indices.len().is_multiple_of(3) {
        return initial_stats;
    }

    let max_err_sq = max_qem_error_sq_for_lod(lod_level);
    let grid_offset = 0.5_f32 / f32::from(1_u16 << lod_level.min(8));
    let shell_lo = 1.0_f32 + grid_offset + 1e-4;
    let shell_hi = 31.0_f32 - 1e-4;

    scratch.pinned.clear();
    scratch.pinned.resize(v_count, 0);
    scratch.keep_forbidden.clear();
    scratch.keep_forbidden.resize(v_count, 0);
    scratch.dead.clear();
    scratch.dead.resize(v_count, 0);
    scratch.versions.clear();
    scratch.versions.resize(v_count, 0);
    scratch.quadrics.clear();
    scratch.quadrics.resize(v_count, Quadric::default());
    scratch.q_areas.clear();
    scratch.q_areas.resize(v_count, 0.0);
    scratch.deg.clear();
    scratch.deg.resize(v_count, 0);
    scratch.tri_alive.clear();
    scratch.tri_alive.resize(tri_count, 1);
    scratch.tri_verts.clear();
    scratch.tri_verts.reserve(tri_count);
    scratch.tri_normals.clear();
    scratch.tri_normals.reserve(tri_count);
    scratch.edge_records.clear();
    scratch.edge_records.reserve(tri_count * 3);

    // 1. 顶点级锁死规则：6 面 1 格边界安全壳、硬方块、多材质混合。
    for (vi, v) in geometry.vertices.iter().enumerate() {
        let on_shell = v
            .position
            .iter()
            .any(|&c| !c.is_finite() || c <= shell_lo || c >= shell_hi);
        if on_shell {
            scratch.pinned[vi] = 1;
        }
        let has_block = v.materials.iter().any(|&m| is_block_material(m));
        let has_blend = v.weights[1] > 0.0 || v.weights[2] > 0.0 || v.weights[3] > 0.0;
        if has_block || has_blend {
            scratch.pinned[vi] = 1;
            scratch.keep_forbidden[vi] = 1;
        }
    }

    // 2. 锁死 regular_index_end 之后的所有过渡面/补帽/耳切顶点。
    let reg_end = regular_index_end.min(geometry.indices.len());
    for &vid in &geometry.indices[reg_end..] {
        let vu = vid as usize;
        if vu >= v_count {
            return initial_stats;
        }
        scratch.pinned[vu] = 1;
        scratch.keep_forbidden[vu] = 1;
    }

    // 3. 收集三角形拓扑、面法线、面积加权平面 QEM 与跨材质三角形锁死。
    for tri in geometry.indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if i0 >= v_count || i1 >= v_count || i2 >= v_count {
            return initial_stats;
        }
        if i0 == i1 || i1 == i2 || i2 == i0 {
            return initial_stats;
        }
        scratch.tri_verts.push([tri[0], tri[1], tri[2]]);
        scratch.deg[i0] = scratch.deg[i0].saturating_add(1);
        scratch.deg[i1] = scratch.deg[i1].saturating_add(1);
        scratch.deg[i2] = scratch.deg[i2].saturating_add(1);

        let v0 = &geometry.vertices[i0];
        let v1 = &geometry.vertices[i1];
        let v2 = &geometry.vertices[i2];
        let m0 = v0.materials[0];
        if v1.materials[0] != m0 || v2.materials[0] != m0 {
            for vi in [i0, i1, i2] {
                scratch.pinned[vi] = 1;
                scratch.keep_forbidden[vi] = 1;
            }
        }

        let p0 = v0.position.map(f64::from);
        let p1 = v1.position.map(f64::from);
        let p2 = v2.position.map(f64::from);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area2_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        if !area2_sq.is_finite() || area2_sq <= 1e-14 {
            scratch.tri_normals.push([0.0, 1.0, 0.0]);
            for vi in [i0, i1, i2] {
                scratch.pinned[vi] = 1;
                scratch.keep_forbidden[vi] = 1;
            }
        } else {
            let area2 = area2_sq.sqrt();
            let inv = 1.0 / area2;
            let n64 = [cross[0] * inv, cross[1] * inv, cross[2] * inv];
            let area = 0.5 * area2;
            let d = -(n64[0] * p0[0] + n64[1] * p0[1] + n64[2] * p0[2]);
            let q = Quadric::from_plane(n64, d, area);
            for vi in [i0, i1, i2] {
                scratch.quadrics[vi].add_assign(q);
                scratch.q_areas[vi] += area;
            }
            scratch
                .tri_normals
                .push([n64[0] as f32, n64[1] as f32, n64[2] as f32]);
        }

        for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let (lo, hi, dir) = if u < v { (u, v, 1) } else { (v, u, -1) };
            scratch.edge_records.push(EdgeRecord { lo, hi, dir });
        }
    }

    // 4. 探测并锁死所有开放边界边与非流形边端点。
    scratch.edge_records.sort_unstable_by_key(|e| (e.lo, e.hi));
    let mut er_idx = 0_usize;
    while er_idx < scratch.edge_records.len() {
        let head = scratch.edge_records[er_idx];
        let mut end = er_idx + 1;
        let mut dir_sum = i32::from(head.dir);
        while end < scratch.edge_records.len()
            && scratch.edge_records[end].lo == head.lo
            && scratch.edge_records[end].hi == head.hi
        {
            dir_sum += i32::from(scratch.edge_records[end].dir);
            end += 1;
        }
        if end - er_idx != 2 || dir_sum != 0 {
            scratch.pinned[head.lo as usize] = 1;
            scratch.pinned[head.hi as usize] = 1;
        }
        er_idx = end;
    }

    // 5. 构建固定槽位邻接表（零每顶点堆分配），并锁死超阶或位于锐利折角/山脊上的顶点。
    let adj_total = v_count * ADJ_SLOTS;
    scratch.adj_buf.resize(adj_total, 0);
    scratch.adj_len.clear();
    scratch.adj_len.resize(v_count, 0);

    for (vi, &d) in scratch.deg.iter().enumerate() {
        if usize::from(d) > ADJ_SLOTS {
            scratch.pinned[vi] = 1;
            scratch.keep_forbidden[vi] = 1;
        }
    }

    for (t_idx, &[i0, i1, i2]) in scratch.tri_verts.iter().enumerate() {
        let t_u32 = t_idx as u32;
        for vid in [i0 as usize, i1 as usize, i2 as usize] {
            let len = usize::from(scratch.adj_len[vid]);
            if len < ADJ_SLOTS {
                scratch.adj_buf[vid * ADJ_SLOTS + len] = t_u32;
                scratch.adj_len[vid] = (len + 1) as u8;
            }
        }
    }

    for vi in 0..v_count {
        if scratch.pinned[vi] != 0 {
            continue;
        }
        let len = usize::from(scratch.adj_len[vi]);
        if len < 3 || scratch.q_areas[vi] <= 1e-12 {
            scratch.pinned[vi] = 1;
            continue;
        }
        let start = vi * ADJ_SLOTS;
        let tris = &scratch.adj_buf[start..start + len];
        let mut sharp_crease = false;
        'pair: for (a, &ta) in tris.iter().enumerate() {
            let na = scratch.tri_normals[ta as usize];
            for &tb in &tris[a + 1..] {
                let nb = scratch.tri_normals[tb as usize];
                if dot3(na, nb) < MIN_INCIDENT_FACE_DOT {
                    sharp_crease = true;
                    break 'pair;
                }
            }
        }
        if sharp_crease {
            scratch.pinned[vi] = 1;
        }
    }

    // 6. 初始化半边坍缩优先队列（最小平面误差优先）。
    scratch.heap.clear();
    for &[i0, i1, i2] in &scratch.tri_verts {
        for (v_drop, v_keep) in [(i0, i1), (i1, i2), (i2, i0)] {
            try_push_candidate(
                v_drop,
                v_keep,
                max_err_sq,
                &geometry.vertices,
                scratch.pinned.as_slice(),
                scratch.keep_forbidden.as_slice(),
                scratch.dead.as_slice(),
                scratch.quadrics.as_slice(),
                scratch.q_areas.as_slice(),
                scratch.versions.as_slice(),
                &mut scratch.heap,
            );
        }
    }

    // 7. 贪心执行通过全套水密与画质守卫的半边坍缩。
    let max_pops = tri_count.saturating_mul(8);
    let mut pops = 0_usize;
    let mut collapsed_edges = 0_usize;

    while pops < max_pops {
        let Some(cand) = scratch.heap.pop() else {
            break;
        };
        pops += 1;

        let vd = cand.v_drop as usize;
        let vk = cand.v_keep as usize;
        if scratch.dead[vd] != 0
            || scratch.dead[vk] != 0
            || scratch.versions[vd] != cand.ver_drop
            || scratch.versions[vk] != cand.ver_keep
        {
            continue;
        }

        let Some(eval) = evaluate_collapse(
            cand.v_drop,
            cand.v_keep,
            max_err_sq,
            &geometry.vertices,
            scratch.pinned.as_slice(),
            scratch.keep_forbidden.as_slice(),
            scratch.dead.as_slice(),
            scratch.quadrics.as_slice(),
            scratch.q_areas.as_slice(),
            scratch.tri_alive.as_slice(),
            scratch.tri_verts.as_slice(),
            scratch.tri_normals.as_slice(),
            scratch.adj_buf.as_slice(),
            scratch.adj_len.as_slice(),
        ) else {
            continue;
        };

        // 执行半边坍缩 v_drop -> v_keep。
        let [t_left, t_right] = eval.shared_tris;
        let [opp1, opp2] = eval.opposite_verts;
        scratch.tri_alive[t_left as usize] = 0;
        scratch.tri_alive[t_right as usize] = 0;

        adj_remove(&mut scratch.adj_buf, &mut scratch.adj_len, vk, t_left);
        adj_remove(&mut scratch.adj_buf, &mut scratch.adj_len, vk, t_right);
        adj_remove(
            &mut scratch.adj_buf,
            &mut scratch.adj_len,
            opp1 as usize,
            t_left,
        );
        adj_remove(
            &mut scratch.adj_buf,
            &mut scratch.adj_len,
            opp2 as usize,
            t_right,
        );

        let drop_start = vd * ADJ_SLOTS;
        let drop_len = usize::from(scratch.adj_len[vd]);
        let keep_pos = geometry.vertices[vk].position;

        for slot in 0..drop_len {
            let t_u32 = scratch.adj_buf[drop_start + slot];
            if t_u32 == t_left || t_u32 == t_right {
                continue;
            }
            let tu = t_u32 as usize;
            if scratch.tri_alive[tu] == 0 {
                continue;
            }
            let tv = &mut scratch.tri_verts[tu];
            for corner in tv.iter_mut() {
                if *corner == cand.v_drop {
                    *corner = cand.v_keep;
                }
            }
            let pa = if tv[0] == cand.v_keep {
                keep_pos
            } else {
                geometry.vertices[tv[0] as usize].position
            };
            let pb = if tv[1] == cand.v_keep {
                keep_pos
            } else {
                geometry.vertices[tv[1] as usize].position
            };
            let pc = if tv[2] == cand.v_keep {
                keep_pos
            } else {
                geometry.vertices[tv[2] as usize].position
            };
            if let Some(new_n) = unit_face_normal(pa, pb, pc) {
                scratch.tri_normals[tu] = new_n;
            }
            let k_len = usize::from(scratch.adj_len[vk]);
            scratch.adj_buf[vk * ADJ_SLOTS + k_len] = t_u32;
            scratch.adj_len[vk] = (k_len + 1) as u8;
        }

        scratch.adj_len[vd] = 0;
        scratch.dead[vd] = 1;
        let drop_q = scratch.quadrics[vd];
        scratch.quadrics[vk].add_assign(drop_q);
        scratch.q_areas[vk] += scratch.q_areas[vd];
        scratch.versions[vk] = scratch.versions[vk].wrapping_add(1);
        collapsed_edges += 1;

        // 收集 v_keep 新的 1-ring 邻点并刷新关联半边候选。
        let mut ring = [0_u32; ADJ_SLOTS * 2];
        let mut ring_len = 0_usize;
        let k_start = vk * ADJ_SLOTS;
        let k_len = usize::from(scratch.adj_len[vk]);
        for &t_u32 in &scratch.adj_buf[k_start..k_start + k_len] {
            let tu = t_u32 as usize;
            if scratch.tri_alive[tu] == 0 {
                continue;
            }
            for v in scratch.tri_verts[tu] {
                if v != cand.v_keep && !ring[..ring_len].contains(&v) && ring_len < ring.len() {
                    ring[ring_len] = v;
                    ring_len += 1;
                }
            }
        }

        for &w in &ring[..ring_len] {
            try_push_candidate(
                cand.v_keep,
                w,
                max_err_sq,
                &geometry.vertices,
                scratch.pinned.as_slice(),
                scratch.keep_forbidden.as_slice(),
                scratch.dead.as_slice(),
                scratch.quadrics.as_slice(),
                scratch.q_areas.as_slice(),
                scratch.versions.as_slice(),
                &mut scratch.heap,
            );
            try_push_candidate(
                w,
                cand.v_keep,
                max_err_sq,
                &geometry.vertices,
                scratch.pinned.as_slice(),
                scratch.keep_forbidden.as_slice(),
                scratch.dead.as_slice(),
                scratch.quadrics.as_slice(),
                scratch.q_areas.as_slice(),
                scratch.versions.as_slice(),
                &mut scratch.heap,
            );
        }
    }

    if collapsed_edges == 0 {
        return initial_stats;
    }

    // 8. 紧凑写回存活三角形与引用顶点（保持未坍缩顶点精确属性与三角绕序）。
    scratch.vert_remap.clear();
    scratch.vert_remap.resize(v_count, u32::MAX);
    scratch.compact_verts.clear();
    scratch.compact_indices.clear();
    scratch.compact_indices.reserve(tri_count * 3);

    for (tu, &alive) in scratch.tri_alive.iter().enumerate() {
        if alive == 0 {
            continue;
        }
        let tv = scratch.tri_verts[tu];
        for vid in tv {
            let old = vid as usize;
            let mapped = scratch.vert_remap[old];
            let out_id = if mapped == u32::MAX {
                let id = scratch.compact_verts.len() as u32;
                scratch.vert_remap[old] = id;
                scratch.compact_verts.push(geometry.vertices[old]);
                id
            } else {
                mapped
            };
            scratch.compact_indices.push(out_id);
        }
    }

    std::mem::swap(&mut geometry.vertices, &mut scratch.compact_verts);
    std::mem::swap(&mut geometry.indices, &mut scratch.compact_indices);

    SimplifyStats {
        vertices_before: v_count,
        vertices_after: geometry.vertices.len(),
        triangles_before: tri_count,
        triangles_after: geometry.indices.len() / 3,
        collapsed_edges,
    }
}

#[inline]
const fn max_qem_error_sq_for_lod(lod_level: u8) -> f64 {
    let tol = match lod_level {
        1 => 0.04_f64,
        2 => 0.05_f64,
        3 => 0.065_f64,
        _ => 0.08_f64,
    };
    tol * tol
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn unit_normal_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    let la_sq = dot3(a, a);
    let lb_sq = dot3(b, b);
    if la_sq <= 1e-12 || lb_sq <= 1e-12 {
        return -1.0;
    }
    dot3(a, b) / (la_sq * lb_sq).sqrt()
}

#[inline]
fn unit_face_normal(pa: [f32; 3], pb: [f32; 3], pc: [f32; 3]) -> Option<[f32; 3]> {
    let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
    let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let len_sq = dot3(n, n);
    if !len_sq.is_finite() || len_sq <= MIN_AREA2_SQ {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    Some([n[0] * inv, n[1] * inv, n[2] * inv])
}

#[inline]
fn adj_remove(adj_buf: &mut [u32], adj_len: &mut [u8], vid: usize, tri: u32) {
    let len = usize::from(adj_len[vid]);
    let start = vid * ADJ_SLOTS;
    for i in 0..len {
        if adj_buf[start + i] == tri {
            adj_buf[start + i] = adj_buf[start + len - 1];
            adj_len[vid] = (len - 1) as u8;
            return;
        }
    }
}

#[inline]
fn evaluate_qem_error_sq(
    vd: usize,
    vk: usize,
    vertices: &[SurfaceVertex],
    quadrics: &[Quadric],
    q_areas: &[f64],
) -> Option<f64> {
    let area_d = q_areas[vd];
    let area_k = q_areas[vk];
    if area_d <= 1e-12 || area_k <= 1e-12 {
        return None;
    }
    let pos_keep = vertices[vk].position.map(f64::from);
    let err_local = quadrics[vd].eval(pos_keep) / area_d;
    let mut combined = quadrics[vd];
    combined.add_assign(quadrics[vk]);
    let err_combined = combined.eval(pos_keep) / (area_d + area_k);
    let err_sq = err_local.max(err_combined);
    if err_sq.is_finite() {
        Some(err_sq)
    } else {
        None
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "候选半边快速评估需要访问只读顶点属性、锁定标记、QEM 与版本号"
)]
fn try_push_candidate(
    v_drop: u32,
    v_keep: u32,
    max_err_sq: f64,
    vertices: &[SurfaceVertex],
    pinned: &[u8],
    keep_forbidden: &[u8],
    dead: &[u8],
    quadrics: &[Quadric],
    q_areas: &[f64],
    versions: &[u32],
    heap: &mut BinaryHeap<CollapseCandidate>,
) {
    let vd = v_drop as usize;
    let vk = v_keep as usize;
    if vd == vk || dead[vd] != 0 || dead[vk] != 0 || pinned[vd] != 0 || keep_forbidden[vk] != 0 {
        return;
    }
    let v_d = &vertices[vd];
    let v_k = &vertices[vk];
    if v_d.materials[0] != v_k.materials[0]
        || unit_normal_dot(v_d.normal, v_k.normal) < MIN_VERTEX_NORMAL_DOT
    {
        return;
    }
    let Some(err_sq) = evaluate_qem_error_sq(vd, vk, vertices, quadrics, q_areas) else {
        return;
    };
    if err_sq <= max_err_sq {
        heap.push(CollapseCandidate {
            err_sq,
            v_drop,
            v_keep,
            ver_drop: versions[vd],
            ver_keep: versions[vk],
        });
    }
}

struct CollapseEval {
    shared_tris: [u32; 2],
    opposite_verts: [u32; 2],
}

#[expect(
    clippy::too_many_arguments,
    reason = "半边坍缩全套几何与拓扑守卫需要同时检查邻接三角形、法线与 QEM"
)]
fn evaluate_collapse(
    v_drop: u32,
    v_keep: u32,
    max_err_sq: f64,
    vertices: &[SurfaceVertex],
    pinned: &[u8],
    keep_forbidden: &[u8],
    dead: &[u8],
    quadrics: &[Quadric],
    q_areas: &[f64],
    tri_alive: &[u8],
    tri_verts: &[[u32; 3]],
    tri_normals: &[[f32; 3]],
    adj_buf: &[u32],
    adj_len: &[u8],
) -> Option<CollapseEval> {
    let vd = v_drop as usize;
    let vk = v_keep as usize;
    if vd == vk || dead[vd] != 0 || dead[vk] != 0 || pinned[vd] != 0 || keep_forbidden[vk] != 0 {
        return None;
    }

    let v_d = &vertices[vd];
    let v_k = &vertices[vk];
    if v_d.materials[0] != v_k.materials[0]
        || unit_normal_dot(v_d.normal, v_k.normal) < MIN_VERTEX_NORMAL_DOT
    {
        return None;
    }

    let err_sq = evaluate_qem_error_sq(vd, vk, vertices, quadrics, q_areas)?;
    if err_sq > max_err_sq {
        return None;
    }

    let drop_len = usize::from(adj_len[vd]);
    let keep_len = usize::from(adj_len[vk]);
    if drop_len < 3 || keep_len < 3 || drop_len + keep_len - 4 > ADJ_SLOTS {
        return None;
    }

    let drop_tris = &adj_buf[vd * ADJ_SLOTS..vd * ADJ_SLOTS + drop_len];
    let keep_tris = &adj_buf[vk * ADJ_SLOTS..vk * ADJ_SLOTS + keep_len];

    // 收集 v_drop 的 1-ring 邻点并精确定位共享边两侧的两个三角形。
    let mut ring_drop = [0_u32; ADJ_SLOTS * 2];
    let mut ring_drop_len = 0_usize;
    let mut shared_tris = [0_u32; 2];
    let mut opposite_verts = [0_u32; 2];
    let mut shared_count = 0_usize;

    for &t_u32 in drop_tris {
        let tu = t_u32 as usize;
        if tri_alive[tu] == 0 {
            return None;
        }
        let tv = tri_verts[tu];
        let mut has_keep = false;
        let mut opp = u32::MAX;
        for v in tv {
            if v == v_drop {
                continue;
            }
            if v == v_keep {
                has_keep = true;
            } else {
                opp = v;
            }
            if !ring_drop[..ring_drop_len].contains(&v) {
                if ring_drop_len >= ring_drop.len() {
                    return None;
                }
                ring_drop[ring_drop_len] = v;
                ring_drop_len += 1;
            }
        }
        if has_keep {
            if opp == u32::MAX || shared_count >= 2 {
                return None;
            }
            shared_tris[shared_count] = t_u32;
            opposite_verts[shared_count] = opp;
            shared_count += 1;
        }
    }

    if shared_count != 2 || opposite_verts[0] == opposite_verts[1] {
        return None;
    }

    // 流形 Link Condition 与反四面体坍缩守卫：公共邻点必须恰好只有 {opp1, opp2}，
    // 且 v_keep 不存在已连接 opp1 与 opp2 的其它三角形。
    let mut ring_keep = [0_u32; ADJ_SLOTS * 2];
    let mut ring_keep_len = 0_usize;
    for &t_u32 in keep_tris {
        let tu = t_u32 as usize;
        if tri_alive[tu] == 0 {
            return None;
        }
        let tv = tri_verts[tu];
        if t_u32 != shared_tris[0]
            && t_u32 != shared_tris[1]
            && tv.contains(&opposite_verts[0])
            && tv.contains(&opposite_verts[1])
        {
            return None;
        }
        for v in tv {
            if v == v_keep || v == v_drop {
                continue;
            }
            if !ring_keep[..ring_keep_len].contains(&v) {
                if ring_keep_len >= ring_keep.len() {
                    return None;
                }
                ring_keep[ring_keep_len] = v;
                ring_keep_len += 1;
                if ring_drop[..ring_drop_len].contains(&v)
                    && v != opposite_verts[0]
                    && v != opposite_verts[1]
                {
                    return None;
                }
            }
        }
    }

    // 零翻转与非退化守卫：检查所有受影响存活三角形的新面法线与面积。
    let keep_pos = v_k.position;
    for &t_u32 in drop_tris {
        if t_u32 == shared_tris[0] || t_u32 == shared_tris[1] {
            continue;
        }
        let tu = t_u32 as usize;
        let tv = tri_verts[tu];
        let pa = if tv[0] == v_drop {
            keep_pos
        } else {
            vertices[tv[0] as usize].position
        };
        let pb = if tv[1] == v_drop {
            keep_pos
        } else {
            vertices[tv[1] as usize].position
        };
        let pc = if tv[2] == v_drop {
            keep_pos
        } else {
            vertices[tv[2] as usize].position
        };

        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let e3 = [pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2]];
        let max_edge_sq = dot3(e1, e1).max(dot3(e2, e2)).max(dot3(e3, e3));
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area2_sq = dot3(n, n);
        if !area2_sq.is_finite()
            || area2_sq <= MIN_AREA2_SQ
            || area2_sq < MIN_ASPECT_RATIO_SQ * max_edge_sq
        {
            return None;
        }
        let inv = 1.0 / area2_sq.sqrt();
        let n_unit = [n[0] * inv, n[1] * inv, n[2] * inv];
        if dot3(n_unit, tri_normals[tu]) <= MIN_SURVIVING_FACE_DOT {
            return None;
        }
    }

    Some(CollapseEval {
        shared_tris,
        opposite_verts,
    })
}

/// 基于粗网格（简化前）纯 3D 表面几何特征估计自适应 LOD 误差缩放因子 `error_scale ∈ [MIN_COARSE_ERROR_SCALE, 1.0]`。
///
/// 零 2D 高度图假设，天然兼容任意 3D 浮空岛、悬崖与洞穴：
/// - `lod_level == 0`、空网格、含硬方块材质或显著多材质混界时立即返回 `1.0`；
/// - 两遍 `O(T)` 线性扫描（零堆分配）：第一遍统计面积加权法线一致性 $r = \|\bar{n}\| / A_{\text{tot}}$ 与面积质心 $\bar{p}$；
///   若 $r < 0.70$（法线四散）直接返回 `1.0`；第二遍统计主法线偏角偏差与相对主平面 $(\bar{p}, \hat{u})$ 的正交包络半厚，
///   取二者线性映射后的保守最大值并钳制至 `[0.35, 1.0]`。
#[must_use]
pub fn estimate_coarse_error_scale(geometry: &SurfaceGeometry, lod_level: u8) -> f32 {
    if lod_level == 0
        || geometry.is_empty()
        || geometry.vertices.is_empty()
        || geometry.indices.len() < 3
        || !geometry.indices.len().is_multiple_of(3)
    {
        return 1.0;
    }

    let v_count = geometry.vertices.len();
    let mut sum_n = [0.0_f64; 3];
    let mut total_area = 0.0_f64;
    let mut weighted_centroid = [0.0_f64; 3];
    let mut cross_mat_area = 0.0_f64;
    let mut mat_areas: [(NaturalId, f64); 4] = [(NaturalId(0), 0.0); 4];
    let mut mat_overflow = false;

    for tri in geometry.indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        if i0 >= v_count || i1 >= v_count || i2 >= v_count {
            return 1.0;
        }
        let v0 = &geometry.vertices[i0];
        let v1 = &geometry.vertices[i1];
        let v2 = &geometry.vertices[i2];
        for v in [v0, v1, v2] {
            if !v.position.iter().all(|c| c.is_finite())
                || !v.normal.iter().all(|c| c.is_finite())
                || v.materials.iter().any(|&m| is_block_material(m))
            {
                return 1.0;
            }
        }

        let p0 = v0.position.map(f64::from);
        let p1 = v1.position.map(f64::from);
        let p2 = v2.position.map(f64::from);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area2_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        if !area2_sq.is_finite() || area2_sq <= 1e-12 {
            continue;
        }
        let area2 = area2_sq.sqrt();
        let area = 0.5 * area2;
        total_area += area;
        sum_n[0] += 0.5 * cross[0];
        sum_n[1] += 0.5 * cross[1];
        sum_n[2] += 0.5 * cross[2];

        let cx = (p0[0] + p1[0] + p2[0]) * (1.0 / 3.0);
        let cy = (p0[1] + p1[1] + p2[1]) * (1.0 / 3.0);
        let cz = (p0[2] + p1[2] + p2[2]) * (1.0 / 3.0);
        weighted_centroid[0] += area * cx;
        weighted_centroid[1] += area * cy;
        weighted_centroid[2] += area * cz;

        let m0 = v0.materials[0];
        let m1 = v1.materials[0];
        let m2 = v2.materials[0];
        if m0 != m1 || m0 != m2 {
            cross_mat_area += area;
        }
        let corner_area = area * (1.0 / 3.0);
        for m in [m0, m1, m2] {
            if m.0 == 0 {
                continue;
            }
            let mut recorded = false;
            for slot in &mut mat_areas {
                if slot.0 == m {
                    slot.1 += corner_area;
                    recorded = true;
                    break;
                }
                if slot.0.0 == 0 {
                    *slot = (m, corner_area);
                    recorded = true;
                    break;
                }
            }
            if !recorded {
                mat_overflow = true;
            }
        }
    }

    if !total_area.is_finite() || total_area <= 1e-9 {
        return 1.0;
    }
    let significant_mats = mat_areas
        .iter()
        .filter(|&&(id, a)| id.0 != 0 && a > 0.05 * total_area)
        .count();
    if mat_overflow || significant_mats >= 3 || cross_mat_area > 0.25 * total_area {
        return 1.0;
    }

    let n_len_sq = sum_n[0] * sum_n[0] + sum_n[1] * sum_n[1] + sum_n[2] * sum_n[2];
    if !n_len_sq.is_finite() || n_len_sq <= 1e-18 {
        return 1.0;
    }
    let n_len = n_len_sq.sqrt();
    let coherence = n_len / total_area;
    if !coherence.is_finite() || coherence < MIN_DIRECTION_COHERENCE {
        return 1.0;
    }

    let u = [sum_n[0] / n_len, sum_n[1] / n_len, sum_n[2] / n_len];
    let p_bar = [
        weighted_centroid[0] / total_area,
        weighted_centroid[1] / total_area,
        weighted_centroid[2] / total_area,
    ];

    let mut face_dev_sq_sum = 0.0_f64;
    let mut max_face_dev = 0.0_f64;
    let mut vtx_dev_sq_sum = 0.0_f64;
    let mut max_vtx_dev = 0.0_f64;
    let mut plane_spread_cells = 0.0_f64;

    for tri in geometry.indices.chunks_exact(3) {
        let [i0, i1, i2] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let v0 = &geometry.vertices[i0];
        let v1 = &geometry.vertices[i1];
        let v2 = &geometry.vertices[i2];

        let p0 = v0.position.map(f64::from);
        let p1 = v1.position.map(f64::from);
        let p2 = v2.position.map(f64::from);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area2_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        if !area2_sq.is_finite() || area2_sq <= 1e-12 {
            continue;
        }
        let area2 = area2_sq.sqrt();
        let inv = 1.0 / area2;
        let area = 0.5 * area2;
        let n_i = [cross[0] * inv, cross[1] * inv, cross[2] * inv];
        let face_dot = (n_i[0] * u[0] + n_i[1] * u[1] + n_i[2] * u[2]).clamp(-1.0, 1.0);
        let face_dev = 1.0 - face_dot;
        face_dev_sq_sum += area * face_dev * face_dev;
        if face_dev > max_face_dev {
            max_face_dev = face_dev;
        }

        let corner_area = area * (1.0 / 3.0);
        for v in [v0, v1, v2] {
            let vp = v.position.map(f64::from);
            let dist =
                ((vp[0] - p_bar[0]) * u[0] + (vp[1] - p_bar[1]) * u[1] + (vp[2] - p_bar[2]) * u[2])
                    .abs();
            if dist > plane_spread_cells {
                plane_spread_cells = dist;
            }
            let vn = v.normal.map(f64::from);
            let vn_len_sq = vn[0] * vn[0] + vn[1] * vn[1] + vn[2] * vn[2];
            if vn_len_sq > 1e-12 {
                let vn_inv = 1.0 / vn_len_sq.sqrt();
                let v_dot = (vn[0] * vn_inv * u[0] + vn[1] * vn_inv * u[1] + vn[2] * vn_inv * u[2])
                    .clamp(-1.0, 1.0);
                let v_dev = 1.0 - v_dot;
                vtx_dev_sq_sum += corner_area * v_dev * v_dev;
                if v_dev > max_vtx_dev {
                    max_vtx_dev = v_dev;
                }
            }
        }
    }

    let face_dev_rms = (face_dev_sq_sum / total_area).sqrt();
    let vtx_dev_rms = (vtx_dev_sq_sum / total_area).sqrt();
    let normal_dev = face_dev_rms
        .max(vtx_dev_rms)
        .max(0.65 * max_face_dev)
        .max(0.5 * max_vtx_dev);

    let ramp = |val: f64, lo: f64, hi: f64| -> f32 {
        if val <= lo {
            MIN_COARSE_ERROR_SCALE
        } else if val >= hi {
            1.0
        } else {
            let t = ((val - lo) / (hi - lo)) as f32;
            MIN_COARSE_ERROR_SCALE + t * (1.0 - MIN_COARSE_ERROR_SCALE)
        }
    };
    let scale_normal = ramp(normal_dev, FLAT_NORMAL_DEV, STEEP_NORMAL_DEV);
    let scale_plane = ramp(
        plane_spread_cells,
        FLAT_PLANE_SPREAD_CELLS,
        STEEP_PLANE_SPREAD_CELLS,
    );
    scale_normal
        .max(scale_plane)
        .clamp(MIN_COARSE_ERROR_SCALE, 1.0)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use voxel::{BlockId, NaturalId};

    use super::*;
    use crate::block_mesh::encode_block_material;

    fn make_nat_vertex(pos: [f32; 3], normal: [f32; 3], mat: u16) -> SurfaceVertex {
        SurfaceVertex {
            position: pos,
            normal,
            materials: [NaturalId(mat), NaturalId(0), NaturalId(0), NaturalId(0)],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    }

    fn build_grid_patch(
        lod_level: u8,
        height_fn: impl Fn(f32, f32) -> (f32, [f32; 3]),
    ) -> SurfaceGeometry {
        let grid_offset = 0.5_f32 / f32::from(1_u16 << lod_level.min(8));
        let n = 32_u32;
        let stride = n + 1;
        let mut vertices = Vec::with_capacity((stride * stride) as usize);
        let mut indices = Vec::with_capacity((n * n * 6) as usize);

        for z in 0..=n {
            for x in 0..=n {
                let px = x as f32 + grid_offset;
                let pz = z as f32 + grid_offset;
                let (py, normal) = height_fn(px, pz);
                vertices.push(make_nat_vertex([px, py, pz], normal, 1));
            }
        }
        for z in 0..n {
            for x in 0..n {
                let i0 = z * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }
        SurfaceGeometry {
            vertices,
            indices,
            enclosed_underground: false,
        }
    }

    fn open_edges_quantized(geom: &SurfaceGeometry) -> BTreeSet<([i64; 3], [i64; 3])> {
        let q = |p: [f32; 3]| -> [i64; 3] {
            [
                (p[0] * 1024.0).round() as i64,
                (p[1] * 1024.0).round() as i64,
                (p[2] * 1024.0).round() as i64,
            ]
        };
        let mut counts: BTreeMap<([i64; 3], [i64; 3]), i32> = BTreeMap::new();
        for tri in geom.indices.chunks_exact(3) {
            let pts = [0, 1, 2].map(|k| q(geom.vertices[tri[k] as usize].position));
            for (a, b) in [(pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0])] {
                let (lo, hi, dir) = if a <= b { (a, b, 1) } else { (b, a, -1) };
                *counts.entry((lo, hi)).or_default() += dir;
            }
        }
        let mut out = BTreeSet::new();
        for ((lo, hi), c) in counts {
            if c != 0 {
                assert!(
                    c == 1 || c == -1,
                    "检测到非流形边: ({lo:?}, {hi:?}) net={c}"
                );
                let edge = if c > 0 { (lo, hi) } else { (hi, lo) };
                out.insert(edge);
            }
        }
        out
    }

    fn boundary_shell_positions(geom: &SurfaceGeometry, lod_level: u8) -> Vec<[i64; 3]> {
        let grid_offset = 0.5_f32 / f32::from(1_u16 << lod_level.min(8));
        let shell_lo = 1.0_f32 + grid_offset + 1e-4;
        let shell_hi = 31.0_f32 - 1e-4;
        let referenced: BTreeSet<u32> = geom.indices.iter().copied().collect();
        let mut pts: Vec<[i64; 3]> = referenced
            .into_iter()
            .map(|vid| geom.vertices[vid as usize])
            .filter(|v| v.position.iter().any(|&c| c <= shell_lo || c >= shell_hi))
            .map(|v| {
                [
                    (v.position[0] * 1024.0).round() as i64,
                    (v.position[1] * 1024.0).round() as i64,
                    (v.position[2] * 1024.0).round() as i64,
                ]
            })
            .collect();
        pts.sort_unstable();
        pts
    }

    fn assert_no_degenerate_or_flipped_against_up(geom: &SurfaceGeometry) {
        assert!(geom.indices.len().is_multiple_of(3));
        for tri in geom.indices.chunks_exact(3) {
            let p = [0, 1, 2].map(|k| geom.vertices[tri[k] as usize].position);
            let n = unit_face_normal(p[0], p[1], p[2]).expect("简化后不可存在退化零面积三角形");
            assert!(
                n[1] > 0.25,
                "高度场网格简化后出现翻转或异常法线: {n:?}, tri={p:?}"
            );
        }
    }

    #[test]
    fn flat_and_gentle_coarse_meshes_simplify_with_watertight_boundaries() {
        // 1. 平坦粗网格：三角形显著减少 (>= 40%)，边界顶点位置/数量 100% 未动，无新增开放边。
        for lod in [1_u8, 2, 3, 4] {
            let mut flat = build_grid_patch(lod, |_, _| (12.25, [0.0, 1.0, 0.0]));
            let before_tris = flat.triangle_count();
            let before_bnd_edges = open_edges_quantized(&flat);
            let before_shell = boundary_shell_positions(&flat, lod);

            let reg_end = flat.indices.len();
            let t0 = std::time::Instant::now();
            let stats = simplify_coarse_surface(&mut flat, lod, reg_end);
            let elapsed_us = t0.elapsed().as_micros();
            let reduction = 1.0 - (stats.triangles_after as f64 / before_tris as f64);
            eprintln!(
                "[simplify flat LOD {lod}] tris: {} -> {} (-{:.1}%), elapsed={elapsed_us}us",
                before_tris,
                stats.triangles_after,
                reduction * 100.0
            );
            assert!(
                reduction >= 0.40,
                "LOD {lod} 平坦网格三角形缩减率不足 40%: {reduction:.3} ({} -> {})",
                before_tris,
                stats.triangles_after
            );
            assert_eq!(open_edges_quantized(&flat), before_bnd_edges);
            assert_eq!(boundary_shell_positions(&flat, lod), before_shell);
            assert_no_degenerate_or_flipped_against_up(&flat);
        }

        // 2. 微曲粗网格（LOD 4 缓坡）：同样显著缩减且严格守恒边界与无翻转。
        let mut gentle = build_grid_patch(4, |x, z| {
            let h = 16.0 + 0.6 * (x * 0.08).sin() + 0.5 * (z * 0.07).cos();
            let dhdx = 0.6 * 0.08 * (x * 0.08).cos();
            let dhdz = -0.5 * 0.07 * (z * 0.07).sin();
            let len = (dhdx * dhdx + 1.0 + dhdz * dhdz).sqrt();
            (h, [-dhdx / len, 1.0 / len, -dhdz / len])
        });
        let before_tris = gentle.triangle_count();
        let before_bnd_edges = open_edges_quantized(&gentle);
        let before_shell = boundary_shell_positions(&gentle, 4);
        let reg_end = gentle.indices.len();
        let t0 = std::time::Instant::now();
        let stats = simplify_coarse_surface(&mut gentle, 4, reg_end);
        let elapsed_us = t0.elapsed().as_micros();
        let reduction = 1.0 - (stats.triangles_after as f64 / before_tris as f64);
        eprintln!(
            "[simplify gentle LOD 4] tris: {} -> {} (-{:.1}%), elapsed={elapsed_us}us",
            before_tris,
            stats.triangles_after,
            reduction * 100.0
        );
        assert!(
            reduction >= 0.40,
            "微曲粗网格三角形缩减率不足 40%: {reduction:.3}"
        );
        assert_eq!(open_edges_quantized(&gentle), before_bnd_edges);
        assert_eq!(boundary_shell_positions(&gentle, 4), before_shell);
        assert_no_degenerate_or_flipped_against_up(&gentle);

        // 3. LOD 0 绝不触发简化。
        let mut l0 = build_grid_patch(0, |_, _| (12.5, [0.0, 1.0, 0.0]));
        let l0_tris = l0.triangle_count();
        let l0_end = l0.indices.len();
        let l0_stats = simplify_coarse_surface(&mut l0, 0, l0_end);
        assert_eq!(l0_stats.collapsed_edges, 0);
        assert_eq!(l0.triangle_count(), l0_tris);
    }

    #[test]
    fn sharp_ridges_block_faces_transition_and_material_seams_are_strictly_protected() {
        // 1. 锐利山脊：x = 16 处 45° 屋脊折角，山脊线顶点位置与数量必须 100% 保留。
        let mut ridge = build_grid_patch(2, |x, _| {
            let y = 20.0 - (x - 16.125).abs() * 0.8;
            let n = if x < 16.0 {
                let len = (0.8_f32 * 0.8 + 1.0).sqrt();
                [-0.8 / len, 1.0 / len, 0.0]
            } else if x > 16.25 {
                let len = (0.8_f32 * 0.8 + 1.0).sqrt();
                [0.8 / len, 1.0 / len, 0.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            (y, n)
        });
        let ridge_verts_before: Vec<[f32; 3]> = ridge
            .vertices
            .iter()
            .filter(|v| (v.position[0] - 16.125).abs() < 0.05)
            .map(|v| v.position)
            .collect();
        assert_eq!(ridge_verts_before.len(), 33);
        let reg_end = ridge.indices.len();
        let ridge_stats = simplify_coarse_surface(&mut ridge, 2, reg_end);
        // 平坦坡面内部仍应简化，但山脊线本身 33 个顶点纹丝不动。
        assert!(ridge_stats.collapsed_edges > 0);
        let ridge_verts_after: Vec<[f32; 3]> = ridge
            .vertices
            .iter()
            .filter(|v| (v.position[0] - 16.125).abs() < 0.05)
            .map(|v| v.position)
            .collect();
        assert_eq!(ridge_verts_after, ridge_verts_before);

        // 2. 硬方块顶点与多材质混合/接缝顶点严格锁死。
        let mut seam_mesh = build_grid_patch(2, |_, _| (12.125, [0.0, 1.0, 0.0]));
        let blk_mat = encode_block_material(BlockId(3));
        let mut protected_positions = Vec::new();
        for v in &mut seam_mesh.vertices {
            let x = v.position[0];
            let z = v.position[2];
            if (10.0..=14.5).contains(&x) && (10.0..=14.5).contains(&z) {
                v.materials[0] = blk_mat;
                protected_positions.push(v.position);
            } else if (x - 20.125).abs() < 0.05 {
                v.materials[1] = NaturalId(2);
                v.weights = [0.6, 0.4, 0.0, 0.0];
                protected_positions.push(v.position);
            } else if x > 20.2 {
                v.materials[0] = NaturalId(2);
                if (x - 21.125).abs() < 0.05 {
                    protected_positions.push(v.position);
                }
            }
        }
        // 额外将尾部部分三角形标记为 regular_index_end 之后的过渡/补帽带，验证其顶点也被 100% 锁死。
        let total_tris = seam_mesh.triangle_count();
        let fake_reg_end = (total_tris - 32) * 3;
        let mut transition_verts = BTreeSet::new();
        for &vid in &seam_mesh.indices[fake_reg_end..] {
            let p = seam_mesh.vertices[vid as usize].position;
            transition_verts.insert([
                (p[0] * 1024.0).round() as i64,
                (p[1] * 1024.0).round() as i64,
                (p[2] * 1024.0).round() as i64,
            ]);
        }

        let _ = simplify_coarse_surface(&mut seam_mesh, 2, fake_reg_end);
        let remaining_pos: BTreeSet<[i64; 3]> = seam_mesh
            .vertices
            .iter()
            .map(|v| {
                [
                    (v.position[0] * 1024.0).round() as i64,
                    (v.position[1] * 1024.0).round() as i64,
                    (v.position[2] * 1024.0).round() as i64,
                ]
            })
            .collect();
        for p in protected_positions {
            let q = [
                (p[0] * 1024.0).round() as i64,
                (p[1] * 1024.0).round() as i64,
                (p[2] * 1024.0).round() as i64,
            ];
            assert!(
                remaining_pos.contains(&q),
                "硬方块/多材质混合/接缝顶点不应被坍缩移除: {p:?}"
            );
        }
        for tq in transition_verts {
            assert!(
                remaining_pos.contains(&tq),
                "regular_index_end 之后的过渡带顶点不应被坍缩移除: {tq:?}"
            );
        }
    }

    #[test]
    fn mc_transvoxel_with_active_transitions_simplifies_and_preserves_transition_band() {
        use voxel::{CHUNK_EDGE_USIZE, NaturalSample};

        use crate::neighborhood::{FIELD_EDGE, HALO};
        use crate::surface::SurfaceScratch;
        use crate::transvoxel::{TransitionFace, TransitionSpec};

        let mut scratch = SurfaceScratch::default();
        let (densities, materials) = scratch.halo_buffers_mut();
        for fz in 0..FIELD_EDGE {
            let z = fz as f32 - HALO as f32;
            for fy in 0..FIELD_EDGE {
                let y = fy as f32 - HALO as f32;
                for fx in 0..FIELD_EDGE {
                    let x = fx as f32 - HALO as f32;
                    let surface_y = 14.25 + 0.5 * (x * 0.09).sin() + 0.4 * (z * 0.09).cos();
                    let signed = (y - surface_y) * 24.0;
                    let d = (128.0 + signed).clamp(0.0, 255.0) as u8;
                    let idx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                    densities[idx] = d;
                    materials[idx] = if d < NaturalSample::SURFACE {
                        NaturalId(1)
                    } else {
                        NaturalId(0)
                    };
                }
            }
        }

        let faces = TransitionFace::NegX.bit() | TransitionFace::PosZ.bit();
        for face in TransitionFace::ALL {
            if (faces & face.bit()) == 0 {
                continue;
            }
            scratch.fill_transition_slab_sparse(face, |fx, fy, fz| {
                let x = fx as f32 * 0.5;
                let y = fy as f32 * 0.5;
                let z = fz as f32 * 0.5;
                let surface_y = 14.25 + 0.5 * (x * 0.09).sin() + 0.4 * (z * 0.09).cos();
                let d = (128.0 + (y - surface_y) * 24.0).clamp(0.0, 255.0) as u8;
                let m = if d < NaturalSample::SURFACE {
                    NaturalId(1)
                } else {
                    NaturalId(0)
                };
                NaturalSample::from_density(d, std::num::NonZeroU16::new(m.0.max(1)).unwrap())
            });
        }

        let mut out = SurfaceGeometry::default();
        scratch.extract_mc_transvoxel_decoded(2, TransitionSpec::uniform(faces), &mut out);
        let reg_end = scratch.regular_index_end();
        assert!(reg_end > 0 && reg_end < out.indices.len());
        let before_tris = out.triangle_count();
        let before_open = open_edges_quantized(&out);
        let before_shell = boundary_shell_positions(&out, 2);

        let t0 = std::time::Instant::now();
        let stats = simplify_coarse_surface(&mut out, 2, reg_end);
        let elapsed_us = t0.elapsed().as_micros();
        let reduction = 1.0 - (stats.triangles_after as f64 / before_tris as f64);
        eprintln!(
            "[simplify mc+transvoxel LOD 2] tris: {before_tris} -> {} (-{:.1}%), elapsed={elapsed_us}us",
            stats.triangles_after,
            reduction * 100.0
        );
        assert!(
            stats.triangles_after < before_tris,
            "真实 MC+Transvoxel 粗块应当成功轻简化: {before_tris} -> {}",
            stats.triangles_after
        );
        assert_eq!(open_edges_quantized(&out), before_open);
        assert_eq!(boundary_shell_positions(&out, 2), before_shell);
        assert_no_degenerate_or_flipped_against_up(&out);
        let _ = CHUNK_EDGE_USIZE;
    }

    #[test]
    fn estimate_coarse_error_scale_distinguishes_flat_steep_cave_and_blocks() {
        // 1. 空网格与 L0 始终返回 1.0。
        let empty = SurfaceGeometry::default();
        assert_eq!(estimate_coarse_error_scale(&empty, 2), 1.0);
        let flat_l0 = build_grid_patch(0, |_, _| (12.5, [0.0, 1.0, 0.0]));
        assert_eq!(estimate_coarse_error_scale(&flat_l0, 0), 1.0);

        // 2. 平坦或极缓自然地面返回接近 0.35 的低误差因子（斜平面同样放宽，零 2D 高度图假设）。
        let flat = build_grid_patch(2, |_, _| (12.25, [0.0, 1.0, 0.0]));
        let flat_scale = estimate_coarse_error_scale(&flat, 2);
        assert!(
            (flat_scale - MIN_COARSE_ERROR_SCALE).abs() < 1e-4,
            "平坦粗网格应返回接近 {MIN_COARSE_ERROR_SCALE}，实测 {flat_scale}"
        );

        let tilted = build_grid_patch(2, |x, _| {
            let len = (0.3_f32 * 0.3 + 1.0).sqrt();
            (10.0 + 0.3 * x, [-0.3 / len, 1.0 / len, 0.0])
        });
        let tilted_scale = estimate_coarse_error_scale(&tilted, 2);
        assert!(
            (tilted_scale - MIN_COARSE_ERROR_SCALE).abs() < 1e-4,
            "平坦斜坡也应返回接近 {MIN_COARSE_ERROR_SCALE}，实测 {tilted_scale}"
        );

        // 3. 陡峭折角/山脊返回 1.0。
        let steep_ridge = build_grid_patch(2, |x, _| {
            let y = 20.0 - (x - 16.125).abs() * 0.8;
            let len = (0.8_f32 * 0.8 + 1.0).sqrt();
            let nx = if x < 16.125 { -0.8 / len } else { 0.8 / len };
            (y, [nx, 1.0 / len, 0.0])
        });
        assert_eq!(estimate_coarse_error_scale(&steep_ridge, 2), 1.0);

        // 4. 盒状闭合洞穴/封闭表面法线四散（r ≈ 0 < 0.70），返回 1.0。
        let cave_box = SurfaceGeometry {
            vertices: vec![
                // 底面 (+Y)
                make_nat_vertex([8.0, 8.0, 8.0], [0.0, 1.0, 0.0], 1),
                make_nat_vertex([16.0, 8.0, 8.0], [0.0, 1.0, 0.0], 1),
                make_nat_vertex([16.0, 8.0, 16.0], [0.0, 1.0, 0.0], 1),
                make_nat_vertex([8.0, 8.0, 16.0], [0.0, 1.0, 0.0], 1),
                // 顶面 (-Y)
                make_nat_vertex([8.0, 16.0, 8.0], [0.0, -1.0, 0.0], 1),
                make_nat_vertex([16.0, 16.0, 8.0], [0.0, -1.0, 0.0], 1),
                make_nat_vertex([16.0, 16.0, 16.0], [0.0, -1.0, 0.0], 1),
                make_nat_vertex([8.0, 16.0, 16.0], [0.0, -1.0, 0.0], 1),
                // 侧面 (+X)
                make_nat_vertex([8.0, 8.0, 8.0], [1.0, 0.0, 0.0], 1),
                make_nat_vertex([8.0, 8.0, 16.0], [1.0, 0.0, 0.0], 1),
                make_nat_vertex([8.0, 16.0, 16.0], [1.0, 0.0, 0.0], 1),
                make_nat_vertex([8.0, 16.0, 8.0], [1.0, 0.0, 0.0], 1),
            ],
            indices: vec![
                0, 2, 1, 0, 3, 2, // +Y
                4, 5, 6, 4, 6, 7, // -Y
                8, 9, 10, 8, 10, 11, // +X
            ],
            enclosed_underground: true,
        };
        assert_eq!(estimate_coarse_error_scale(&cave_box, 2), 1.0);

        // 5. 含硬方块顶点的网格无论多平坦都返回 1.0。
        let mut flat_with_block = flat.clone();
        flat_with_block.vertices[500].materials[0] = encode_block_material(BlockId(3));
        assert_eq!(estimate_coarse_error_scale(&flat_with_block, 2), 1.0);
    }
}
