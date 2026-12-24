use std::collections::BTreeMap;
use std::num::NonZeroU16;

use mesher::{
    ChunkNeighborhood, FIELD_EDGE, FIELD_EDGE2, HALO, SurfaceGeometry, SurfaceScratch,
    TRANSITION_SLAB_UV_EDGE, TRANSITION_SLAB_W_LAYERS, TransitionFace, TransitionSpec,
    extract_mc_transvoxel_into, transition_slab_index,
};
use voxel::{BlockId, CHUNK_EDGE_USIZE, ChunkData, NaturalId, NaturalSample, VoxelSample};

type WorldMesh = (Vec<[f32; 3]>, Vec<[u32; 3]>);

fn sample_chunk_from_sdf(
    origin: [i32; 3],
    step: i32,
    half_offset: f32,
    sdf_fn: impl Fn([f32; 3]) -> (f32, NaturalId),
    block_fn: impl Fn([i32; 3]) -> BlockId,
) -> ChunkData {
    ChunkData::from_fn(|index| {
        let [lx, ly, lz] = index.coords().map(i32::from);
        let wx = origin[0] + lx * step;
        let wy = origin[1] + ly * step;
        let wz = origin[2] + lz * step;
        let pos = [
            wx as f32 + half_offset,
            wy as f32 + half_offset,
            wz as f32 + half_offset,
        ];
        let (dist, mat) = sdf_fn(pos);
        let density = NaturalSample::encode_distance(f64::from(dist / step as f32));
        let nz = NonZeroU16::new(mat.0.max(1)).unwrap();
        let natural = NaturalSample::from_density(density, nz);
        let block = block_fn([wx, wy, wz]);
        VoxelSample {
            natural,
            block,
            ..VoxelSample::AIR
        }
    })
}

/// 填充 L1 粗块 36³ 边带及指定激活过渡面的 69×69×3 细分辨率板条（`ox + 2*k + 0.5` 与 MC+Transvoxel 共享角点精确共点）。
fn fill_l1_halo_and_slabs(
    l1_origin: [i32; 3],
    faces_mask: u8,
    sdf_fn: impl Fn([f32; 3]) -> (f32, NaturalId),
    scratch: &mut SurfaceScratch,
) {
    let step = 2_i32;
    let l1_offset = 0.5_f32;
    let (densities, materials) = scratch.halo_buffers_mut();
    for fz in 0..FIELD_EDGE {
        let wz = l1_origin[2] + (fz as i32 - HALO as i32) * step;
        for fy in 0..FIELD_EDGE {
            let wy = l1_origin[1] + (fy as i32 - HALO as i32) * step;
            let row = FIELD_EDGE * fy + FIELD_EDGE2 * fz;
            for fx in 0..FIELD_EDGE {
                let wx = l1_origin[0] + (fx as i32 - HALO as i32) * step;
                let pos = [
                    wx as f32 + l1_offset,
                    wy as f32 + l1_offset,
                    wz as f32 + l1_offset,
                ];
                let (dist, mat) = sdf_fn(pos);
                let density = NaturalSample::encode_distance(f64::from(dist / step as f32));
                let nz = NonZeroU16::new(mat.0.max(1)).unwrap();
                let s = NaturalSample::from_density(density, nz);
                densities[row + fx] = s.density();
                materials[row + fx] = s.material();
            }
        }
    }

    for face in TransitionFace::ALL {
        if (faces_mask & face.bit()) == 0 {
            continue;
        }
        let (origin, u_dir, v_dir, w_dir) = match face {
            TransitionFace::NegX => ([0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]),
            TransitionFace::PosX => ([64, 0, 0], [0, 0, 1], [0, 1, 0], [-1, 0, 0]),
            TransitionFace::NegY => ([0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]),
            TransitionFace::PosY => ([0, 64, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0]),
            TransitionFace::NegZ => ([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]),
            TransitionFace::PosZ => ([0, 0, 64], [0, 1, 0], [1, 0, 0], [0, 0, -1]),
        };

        let (slab_d, slab_m) = scratch.transition_slab_mut(face);
        for w in 0..TRANSITION_SLAB_W_LAYERS {
            let dw = w as i32 - 1;
            for v in 0..TRANSITION_SLAB_UV_EDGE {
                let dv = v as i32 - 2;
                for u in 0..TRANSITION_SLAB_UV_EDGE {
                    let du = u as i32 - 2;
                    let wx =
                        l1_origin[0] + origin[0] + du * u_dir[0] + dv * v_dir[0] + dw * w_dir[0];
                    let wy =
                        l1_origin[1] + origin[1] + du * u_dir[1] + dv * v_dir[1] + dw * w_dir[1];
                    let wz =
                        l1_origin[2] + origin[2] + du * u_dir[2] + dv * v_dir[2] + dw * w_dir[2];
                    let pos = [wx as f32 + 0.5, wy as f32 + 0.5, wz as f32 + 0.5];
                    let (dist, mat) = sdf_fn(pos);
                    let density = NaturalSample::encode_distance(f64::from(dist));
                    let nz = NonZeroU16::new(mat.0.max(1)).unwrap();
                    let s = NaturalSample::from_density(density, nz);
                    let idx = transition_slab_index(u, v, w);
                    slab_d[idx] = s.density();
                    slab_m[idx] = s.material();
                }
            }
        }
    }
}

fn fill_neighborhood_from_sdf(
    origin: [i32; 3],
    step: i32,
    half_offset: f32,
    sdf_fn: &(impl Fn([f32; 3]) -> (f32, NaturalId) + Copy),
    block_fn: &(impl Fn([i32; 3]) -> BlockId + Copy),
) -> [ChunkData; 27] {
    std::array::from_fn(|slot| {
        let cx = (slot % 3) as i32 - 1;
        let cy = ((slot / 3) % 3) as i32 - 1;
        let cz = (slot / 9) as i32 - 1;
        let o = [
            origin[0] + cx * 32 * step,
            origin[1] + cy * 32 * step,
            origin[2] + cz * 32 * step,
        ];
        sample_chunk_from_sdf(o, step, half_offset, sdf_fn, block_fn)
    })
}

fn assert_valid_vertices(geom: &SurfaceGeometry, min_bound: f32, max_bound: f32) {
    assert_eq!(geom.indices.len() % 3, 0);
    for (vi, v) in geom.vertices.iter().enumerate() {
        for c in v.position {
            assert!(
                c.is_finite() && (min_bound..=max_bound).contains(&c),
                "vertex {vi} position out of bounds [{min_bound}, {max_bound}]: {:?}",
                v.position
            );
        }
        let n_len =
            (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2])
                .sqrt();
        assert!(
            n_len.is_finite() && (n_len - 1.0).abs() < 1e-3,
            "vertex {vi} invalid normal: {:?}",
            v.normal
        );
        let w_sum: f32 = v.weights.iter().sum();
        if v.materials.iter().any(|m| m.0 != 0) {
            assert!(
                (w_sum - 1.0).abs() < 1e-4,
                "vertex {vi} weights sum != 1: {:?}",
                v.weights
            );
        }
    }
}

fn transform_mesh_world(geom: &SurfaceGeometry, origin: [f32; 3], scale: f32) -> WorldMesh {
    let verts = geom
        .vertices
        .iter()
        .map(|v| {
            [
                origin[0] + v.position[0] * scale,
                origin[1] + v.position[1] * scale,
                origin[2] + v.position[2] * scale,
            ]
        })
        .collect();
    let tris = geom
        .indices
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    (verts, tris)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct QuantPos([i32; 3]);

fn qpos(p: [f32; 3]) -> QuantPos {
    QuantPos([
        (p[0] * 1000.0).round() as i32,
        (p[1] * 1000.0).round() as i32,
        (p[2] * 1000.0).round() as i32,
    ])
}

/// 严格全闭盒子水密性校验：域内任意位置（不排除任何边）必须达到 0 开放边。
fn count_all_open_edges_strict(
    meshes: &[WorldMesh],
    bmin: [f32; 3],
    bmax: [f32; 3],
    tol: f32,
) -> usize {
    let strictly_inside = |p: [f32; 3]| {
        p[0] > bmin[0] + tol
            && p[0] < bmax[0] - tol
            && p[1] > bmin[1] + tol
            && p[1] < bmax[1] - tol
            && p[2] > bmin[2] + tol
            && p[2] < bmax[2] - tol
    };
    let mut edge_counts: BTreeMap<(QuantPos, QuantPos), i32> = BTreeMap::new();
    for (verts, tris) in meshes {
        for &[i0, i1, i2] in tris {
            let tri = [verts[i0 as usize], verts[i1 as usize], verts[i2 as usize]];
            for k in 0..3 {
                let a = tri[k];
                let b = tri[(k + 1) % 3];
                let mid = [
                    0.5 * (a[0] + b[0]),
                    0.5 * (a[1] + b[1]),
                    0.5 * (a[2] + b[2]),
                ];
                if !strictly_inside(mid) {
                    continue;
                }
                let qa = qpos(a);
                let qb = qpos(b);
                if qa == qb {
                    continue;
                }
                let (lo, hi, dir) = if qa < qb { (qa, qb, 1) } else { (qb, qa, -1) };
                *edge_counts.entry((lo, hi)).or_default() += dir;
            }
        }
    }
    edge_counts.values().filter(|&&v| v != 0).count()
}

fn point_to_tri_dist(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        let d = sub(p, a);
        return dot(d, d).sqrt();
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        let d = sub(p, b);
        return dot(d, d).sqrt();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let proj = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        let d = sub(p, proj);
        return dot(d, d).sqrt();
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        let d = sub(p, c);
        return dot(d, d).sqrt();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let proj = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        let d = sub(p, proj);
        return dot(d, d).sqrt();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub(c, b);
        let proj = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        let d = sub(p, proj);
        return dot(d, d).sqrt();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let proj = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    let d = sub(p, proj);
    dot(d, d).sqrt()
}

/// 以完全一致的接缝选边与容差计算细网格暴露在接缝平面上的净边界边到粗网格表面的最大几何裂缝（单位：L0 体素）。
fn max_seam_gap_along_plane(
    fine_meshes: &[WorldMesh],
    coarse: &WorldMesh,
    axis: usize,
    seam_coord: f32,
    plane_min: f32,
    plane_max: f32,
    tol: f32,
) -> f32 {
    max_seam_gap_along_plane_uv(
        fine_meshes,
        coarse,
        axis,
        seam_coord,
        plane_min,
        plane_max,
        plane_min,
        plane_max,
        tol,
    )
    .0
}

/// 支持分轴 `(u_min..u_max, v_min..v_max)` 的接缝裂缝统计，同时返回命中的接缝净边界边数量。
#[expect(
    clippy::too_many_arguments,
    reason = "测试辅助函数直接接收分轴接缝过滤区间与容差参数"
)]
fn max_seam_gap_along_plane_uv(
    fine_meshes: &[WorldMesh],
    coarse: &WorldMesh,
    axis: usize,
    seam_coord: f32,
    u_min: f32,
    u_max: f32,
    v_min: f32,
    v_max: f32,
    tol: f32,
) -> (f32, usize) {
    let u_ax = (axis + 1) % 3;
    let v_ax = (axis + 2) % 3;
    let on_seam = |p: [f32; 3]| {
        (p[axis] - seam_coord).abs() <= tol
            && p[u_ax] > u_min + tol
            && p[u_ax] < u_max - tol
            && p[v_ax] > v_min + tol
            && p[v_ax] < v_max - tol
    };
    struct SeamEdge {
        count: i32,
        a: [f32; 3],
        b: [f32; 3],
    }
    let mut seam_edges: BTreeMap<(QuantPos, QuantPos), SeamEdge> = BTreeMap::new();
    for (fverts, ftris) in fine_meshes {
        for &[i0, i1, i2] in ftris {
            let tri = [
                fverts[i0 as usize],
                fverts[i1 as usize],
                fverts[i2 as usize],
            ];
            for k in 0..3 {
                let a = tri[k];
                let b = tri[(k + 1) % 3];
                if on_seam(a) && on_seam(b) {
                    let qa = qpos(a);
                    let qb = qpos(b);
                    if qa == qb {
                        continue;
                    }
                    let (lo, hi, dir, pa, pb) = if qa < qb {
                        (qa, qb, 1, a, b)
                    } else {
                        (qb, qa, -1, b, a)
                    };
                    seam_edges
                        .entry((lo, hi))
                        .and_modify(|e| e.count += dir)
                        .or_insert(SeamEdge {
                            count: dir,
                            a: pa,
                            b: pb,
                        });
                }
            }
        }
    }
    let mut max_gap = 0.0_f32;
    let mut sampled_edges = 0_usize;
    for edge in seam_edges.values() {
        if edge.count == 0 {
            continue;
        }
        sampled_edges += 1;
        let a = edge.a;
        let b = edge.b;
        let mid = [
            0.5 * (a[0] + b[0]),
            0.5 * (a[1] + b[1]),
            0.5 * (a[2] + b[2]),
        ];
        for pt in [a, mid, b] {
            let mut best = f32::INFINITY;
            for &[c0, c1, c2] in &coarse.1 {
                let d = point_to_tri_dist(
                    pt,
                    coarse.0[c0 as usize],
                    coarse.0[c1 as usize],
                    coarse.0[c2 as usize],
                );
                if d < best {
                    best = d;
                }
            }
            if best > max_gap {
                max_gap = best;
            }
        }
    }
    (max_gap, sampled_edges)
}

fn sdf_plane(p: [f32; 3]) -> (f32, NaturalId) {
    (p[1] - 32.0, NaturalId(1))
}

fn sdf_hill_45(p: [f32; 3]) -> (f32, NaturalId) {
    let h = 24.0 + 0.65 * p[0] + 6.0 * (p[2] * 0.12).sin();
    ((p[1] - h) * 0.75, NaturalId(1))
}

fn sdf_cave_overhang(p: [f32; 3]) -> (f32, NaturalId) {
    let terrain = p[1] - (46.0 + 4.0 * (p[2] * 0.09).cos());
    let dx = p[0];
    let dy = p[1] - 28.0 - 3.0 * (p[2] * 0.1).sin();
    let dz = p[2] - 32.0;
    let tunnel = 10.5 - (dy * dy + dz * dz).sqrt() + 1.5 * (dx * 0.15).cos();
    (terrain.max(tunnel), NaturalId(2))
}

fn verify_1_2_seam_for_sdf(name: &str, sdf_fn: impl Fn([f32; 3]) -> (f32, NaturalId) + Copy) {
    let l1_origin = [-64_i32, 0, 0];
    let l0_origins = [[0, 0, 0], [0, 32, 0], [0, 0, 32], [0, 32, 32]];
    let no_blocks = |_: [i32; 3]| BlockId(0);
    let mut scratch = SurfaceScratch::default();

    // MC + Transvoxel（L1 PosX 过渡面 <-> 4×L0 细块，共面于 world x = 0.5，覆盖全范围 [0.5, 64.5]）
    let mut mc_fine_meshes = Vec::with_capacity(4);
    for o in l0_origins {
        let grid = fill_neighborhood_from_sdf(o, 1, 0.5, &sdf_fn, &no_blocks);
        let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
        let nb = ChunkNeighborhood::from_grid(refs).unwrap();
        let mut g = SurfaceGeometry::default();
        extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut g);
        assert_valid_vertices(&g, 0.5, CHUNK_EDGE_USIZE as f32 + 0.5);
        mc_fine_meshes.push(transform_mesh_world(
            &g,
            [o[0] as f32, o[1] as f32, o[2] as f32],
            1.0,
        ));
    }
    fill_l1_halo_and_slabs(l1_origin, TransitionFace::PosX.bit(), sdf_fn, &mut scratch);
    let mut mc_coarse = SurfaceGeometry::default();
    scratch.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut mc_coarse,
    );
    assert_valid_vertices(&mc_coarse, 0.25, CHUNK_EDGE_USIZE as f32 + 0.25);
    let mc_coarse_world = transform_mesh_world(&mc_coarse, [-64.0, 0.0, 0.0], 2.0);

    // 严格校验 3D 内域盒 [-10, 1.5, 1.5]..[10, 63.5, 63.5]（容差 1e-3）
    let mut mc_all = mc_fine_meshes.clone();
    mc_all.push(mc_coarse_world.clone());
    let mc_open = count_all_open_edges_strict(&mc_all, [-10.0, 1.5, 1.5], [10.0, 63.5, 63.5], 1e-3);
    let mc_gap =
        max_seam_gap_along_plane(&mc_fine_meshes, &mc_coarse_world, 0, 0.5, 1.5, 63.5, 1e-3);
    assert_eq!(
        mc_open, 0,
        "[{name}] MC+Transvoxel must have 0 open seam edges, got {mc_open}"
    );
    assert!(
        mc_gap < 1e-3,
        "[{name}] MC+Transvoxel gap must be < 1e-3, got {mc_gap}"
    );
}

#[test]
fn watertight_1_2_lod_seam_check_across_plane_hill_cave_and_quant_boundary() {
    verify_1_2_seam_for_sdf("plane", sdf_plane);
    verify_1_2_seam_for_sdf("hill_45", sdf_hill_45);
    verify_1_2_seam_for_sdf("cave_overhang", sdf_cave_overhang);
    // 反例 ① 回归：SDF = y - 20.51，在共点 y=20.5 处细量化为 127 (<128)、粗量化为 128 (>=128)，不得丢三角留缝！
    verify_1_2_seam_for_sdf("quant_y_20_51", |p| (p[1] - 20.51, NaturalId(1)));
}

#[test]
fn mc_transvoxel_preserves_local_fine_bump_and_inverted_solid_cavity_without_fake_shell() {
    // 1. 正向微凸起：粗块 36³ 全空气（密度混合但均 >=128），仅 PosX 过渡面中心存在 2 格宽微凸起。
    // 2. 反向微空腔（反例回归 ②）：0.85 - dist，粗块 36³ 全实心但密度非单一常量（均 <128），
    //    绝不可把已解包的混合实心岩石误覆写成空气并造出整层假表面！
    let l1_origin = [-64_i32, 0, 0];
    let l0_origins = [[0, 0, 0], [0, 32, 0], [0, 0, 32], [0, 32, 32]];
    let no_blocks = |_: [i32; 3]| BlockId(0);

    for (label, sign) in [("air_bump", 1.0_f32), ("solid_cavity", -1.0_f32)] {
        let sdf = move |p: [f32; 3]| -> (f32, NaturalId) {
            let dx = p[0] - 0.5;
            let dy = p[1] - 31.5;
            let dz = p[2] - 31.5;
            let d = sign * ((dx * dx + dy * dy + dz * dz).sqrt() - 0.85);
            (d, NaturalId(1))
        };

        let mut scratch = SurfaceScratch::default();
        let mut all_meshes = Vec::new();
        for o in l0_origins {
            let grid = fill_neighborhood_from_sdf(o, 1, 0.5, &sdf, &no_blocks);
            let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
            let nb = ChunkNeighborhood::from_grid(refs).unwrap();
            let mut g = SurfaceGeometry::default();
            extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut g);
            all_meshes.push(transform_mesh_world(
                &g,
                [o[0] as f32, o[1] as f32, o[2] as f32],
                1.0,
            ));
        }

        let l1_grid = fill_neighborhood_from_sdf(l1_origin, 2, 0.5, &sdf, &no_blocks);
        let l1_refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&l1_grid[i]));
        let l1_nb = ChunkNeighborhood::from_grid(l1_refs).unwrap();
        fill_l1_halo_and_slabs(l1_origin, TransitionFace::PosX.bit(), sdf, &mut scratch);
        let mut l1_geom = SurfaceGeometry::default();
        extract_mc_transvoxel_into(
            &l1_nb,
            &mut scratch,
            1,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut l1_geom,
        );
        assert!(
            !l1_geom.is_empty(),
            "[{label}] 粗块过渡面必须兜住细分辨率独有局部特征"
        );
        // 核验局部微凸起/微空腔网格被严格限制在球心附近（绝无整块误覆写假壳，顶点数 < 64）
        assert!(
            l1_geom.vertex_count() < 64,
            "[{label}] 局部微特征不应产生整块假表面，verts={}",
            l1_geom.vertex_count()
        );
        let l1_world = transform_mesh_world(&l1_geom, [-64.0, 0.0, 0.0], 2.0);
        for p in &l1_world.0 {
            assert!(
                (p[0] - 0.5).abs() <= 2.5
                    && (p[1] - 31.5).abs() <= 2.5
                    && (p[2] - 31.5).abs() <= 2.5,
                "[{label}] 发现偏离局部微特征的假表面顶点: {p:?}"
            );
        }
        all_meshes.push(l1_world);

        let open =
            count_all_open_edges_strict(&all_meshes, [-10.0, 10.0, 10.0], [10.0, 50.0, 50.0], 1e-3);
        assert_eq!(
            open, 0,
            "[{label}] 局部微特征必须封闭水密，open_edges={open}"
        );
    }
}

fn verify_octree_7_coarse_1_fine_watertight(
    label: &str,
    sdf_fn: impl Fn([f32; 3]) -> (f32, NaturalId) + Copy,
) {
    let no_blocks = |_: [i32; 3]| BlockId(0);
    let mut scratch = SurfaceScratch::default();
    let mut all_meshes: Vec<WorldMesh> = Vec::new();

    // 1. (+X,+Y,+Z) 象限的 2×2×2 = 8 个 L0 细块
    for cz in [0_i32, 32] {
        for cy in [0_i32, 32] {
            for cx in [0_i32, 32] {
                let grid = fill_neighborhood_from_sdf([cx, cy, cz], 1, 0.5, &sdf_fn, &no_blocks);
                let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
                let nb = ChunkNeighborhood::from_grid(refs).unwrap();
                let mut g = SurfaceGeometry::default();
                extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut g);
                all_meshes.push(transform_mesh_world(
                    &g,
                    [cx as f32, cy as f32, cz as f32],
                    1.0,
                ));
            }
        }
    }

    // 2. 其余 7 个 L1 粗块象限（按真实八叉树切面指定每个块的 TransitionSpec）
    let coarse_octants: [([i32; 3], u8); 7] = [
        ([-64, 0, 0], TransitionFace::PosX.bit()),
        ([0, -64, 0], TransitionFace::PosY.bit()),
        ([0, 0, -64], TransitionFace::PosZ.bit()),
        ([-64, -64, 0], 0),
        ([-64, 0, -64], 0),
        ([0, -64, -64], 0),
        ([-64, -64, -64], 0),
    ];

    let mask_for_octant = |origin: [i32; 3]| -> u8 {
        coarse_octants
            .iter()
            .find(|&&(o, _)| o == origin)
            .map_or(0, |&(_, m)| m)
    };

    for &(origin, faces) in &coarse_octants {
        let mut neighbor_faces = [0_u8; 6];
        let step = 64_i32;
        let dirs = [
            (TransitionFace::NegX, [-step, 0, 0]),
            (TransitionFace::PosX, [step, 0, 0]),
            (TransitionFace::NegY, [0, -step, 0]),
            (TransitionFace::PosY, [0, step, 0]),
            (TransitionFace::NegZ, [0, 0, -step]),
            (TransitionFace::PosZ, [0, 0, step]),
        ];
        for (face, d) in dirs {
            let nb_o = [origin[0] + d[0], origin[1] + d[1], origin[2] + d[2]];
            neighbor_faces[face.index()] = mask_for_octant(nb_o);
        }
        for (face, d) in dirs {
            let nb_o = [origin[0] + d[0], origin[1] + d[1], origin[2] + d[2]];
            let in_2x2x2 = [0, -64].contains(&nb_o[0])
                && [0, -64].contains(&nb_o[1])
                && [0, -64].contains(&nb_o[2]);
            if !in_2x2x2 {
                neighbor_faces[face.index()] = faces;
            }
        }

        fill_l1_halo_and_slabs(origin, faces, sdf_fn, &mut scratch);
        let mut g = SurfaceGeometry::default();
        scratch.extract_mc_transvoxel_decoded(
            1,
            TransitionSpec::with_neighbors(faces, neighbor_faces),
            &mut g,
        );
        all_meshes.push(transform_mesh_world(
            &g,
            [origin[0] as f32, origin[1] as f32, origin[2] as f32],
            2.0,
        ));
    }

    // 严格校验 [-32, +32]³ 内部域（完整包含 Z 轴公共棱 (0.5, 0.5, *) 与全部 2/3 面交界棱）0 开放边！
    let open =
        count_all_open_edges_strict(&all_meshes, [-32.0, -32.0, -32.0], [32.0, 32.0, 32.0], 1e-3);
    assert_eq!(
        open, 0,
        "[{label}] 3D 八叉树 7 粗围 1 细棱角交汇处不得存在任何开放边，got {open}"
    );
}

#[test]
fn mc_transvoxel_counterexamples_1_and_2_in_3d_octree_are_watertight() {
    // 1. 反例 ②：斜平面 z = 1.25 + 0.25 * y 绕 Z 轴 3 粗 1 细交界
    verify_octree_7_coarse_1_fine_watertight("octree_slanted_z", |p| {
        (p[2] - (1.25 + 0.25 * p[1]), NaturalId(1))
    });
    // 2. 反例 ① 升级版（跨块 Z 棱异号临界）：p[2] - 20.51，共享 Z 棱上无过渡粗块与 PosY/PosX 过渡块必须零裂缝！
    verify_octree_7_coarse_1_fine_watertight("octree_quant_z_20_51", |p| {
        (p[2] - 20.51, NaturalId(1))
    });
    // 3. 反向量化临界：20.49 - p[2]
    verify_octree_7_coarse_1_fine_watertight("octree_quant_z_20_49_inv", |p| {
        (20.49 - p[2], NaturalId(1))
    });
}

#[test]
fn mc_transvoxel_double_pinched_corner_cell_has_no_folded_overlap_or_open_edges() {
    // 反例 ③ 精确复现：PosZ 块双侧捏合首格 (cu=0, cv=0, mask=1)：
    // 细角 0=96, 1/3=144, 2=208, 6=176, 其余 255；共点粗角 (0,0,32)=112, (0,1,32)=168, (1,0,32)=152，
    // 粗块内部角 (0,0,31)=64（其余粗角 255），常规单元 (0,0,31) 与过渡单元 (0,0) 共享双侧捏合粗边。
    let mut scratch = SurfaceScratch::default();
    {
        let (densities, materials) = scratch.halo_buffers_mut();
        densities.fill(u8::MAX);
        materials.fill(NaturalId(0));
        let set_c = |d: &mut [u8], m: &mut [NaturalId], x: usize, y: usize, z: usize, val: u8| {
            let idx = (x + HALO) + FIELD_EDGE * ((y + HALO) + FIELD_EDGE * (z + HALO));
            d[idx] = val;
            m[idx] = if val < NaturalSample::SURFACE {
                NaturalId(1)
            } else {
                NaturalId(0)
            };
        };
        set_c(densities, materials, 0, 0, 32, 112);
        set_c(densities, materials, 0, 1, 32, 168);
        set_c(densities, materials, 1, 0, 32, 152);
        set_c(densities, materials, 0, 0, 31, 64);
    }
    {
        // PosZ 面基：origin=[0,0,32], u=+Y, v=+X, w=-Z
        let (slab_d, slab_m) = scratch.transition_slab_mut(TransitionFace::PosZ);
        slab_d.fill(u8::MAX);
        slab_m.fill(NaturalId(0));
        let set_f = |d: &mut [u8], m: &mut [NaturalId], fu: usize, fv: usize, val: u8| {
            for w in 0..TRANSITION_SLAB_W_LAYERS {
                let idx = transition_slab_index(fu + 2, fv + 2, w);
                d[idx] = val;
                m[idx] = if val < NaturalSample::SURFACE {
                    NaturalId(1)
                } else {
                    NaturalId(0)
                };
            }
        };
        set_f(slab_d, slab_m, 0, 0, 96);
        set_f(slab_d, slab_m, 1, 0, 144);
        set_f(slab_d, slab_m, 2, 0, 208);
        set_f(slab_d, slab_m, 0, 1, 144);
        set_f(slab_d, slab_m, 0, 2, 176);
    }

    let mut geom = SurfaceGeometry::default();
    // 两侧垂直邻块均为无过渡粗块（neighbor_faces 全 0），触发严格双侧捏合！
    scratch.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::with_neighbors(TransitionFace::PosZ.bit(), [0; 6]),
        &mut geom,
    );
    assert_valid_vertices(&geom, 0.0, CHUNK_EDGE_USIZE as f32 + 0.5);
    assert!(geom.triangle_count() >= 5, "应包含拆分后的常规与过渡三角");

    // 1. 严禁存在任何塌缩在 z = 32.25 (w=0) 面内的共面折叠/反向重叠三角！
    let z_face = 32.0_f32 + 0.25;
    let mut coplanar_w0_tris = 0_usize;
    for tri in geom.indices.chunks_exact(3) {
        let p0 = geom.vertices[tri[0] as usize].position;
        let p1 = geom.vertices[tri[1] as usize].position;
        let p2 = geom.vertices[tri[2] as usize].position;
        if (p0[2] - z_face).abs() < 1e-4
            && (p1[2] - z_face).abs() < 1e-4
            && (p2[2] - z_face).abs() < 1e-4
        {
            coplanar_w0_tris += 1;
        }
    }
    assert_eq!(
        coplanar_w0_tris, 0,
        "双侧捏合角格绝不可产出共面于 w=0 的折叠重叠三角"
    );

    // 2. 块内 (z < z_face - 1e-3, x > 0.25 + 1e-3, y > 0.25 + 1e-3) 抬升中点枢纽与常规单元接缝必须 0 开放边！
    let wm = transform_mesh_world(&geom, [0.0, 0.0, 0.0], 1.0);
    let internal_open = count_all_open_edges_strict(
        &[wm],
        [0.25 + 1e-3, 0.25 + 1e-3, 30.0],
        [2.0, 2.0, z_face - 1e-3],
        0.0,
    );
    assert_eq!(
        internal_open, 0,
        "双侧捏合抬升枢纽与常规单元内部接缝必须 0 开放边，got {internal_open}"
    );
}

#[test]
fn mc_transvoxel_all_six_faces_touching_all_12_edges_and_sparse_slab_equivalence() {
    // 1. 6 面全激活且曲面真实横穿全部 6 个面与全部 12 条粗块外棱（r = 45 > 32*sqrt(2) ≈ 45.25 改为 48 确保横穿全部 12 条棱！），
    //    用完整 3×3×3 外壳的 56 个 L0 细块将 1 个 L1 粗块 [0..64]³ 严丝合缝包裹，全域不做外棱排除校验 0 开放边！
    let center_sdf = |p: [f32; 3]| -> (f32, NaturalId) {
        let dx = p[0] - 32.5;
        let dy = p[1] - 32.5;
        let dz = p[2] - 32.5;
        // 半径 48 的椭球同时横穿 6 个面与 12 条外棱（棱中点距离中心 32*sqrt(2) ≈ 45.25 < 48，8 个角点距离 32*sqrt(3) ≈ 55.4 > 48）。
        let d = (dx * dx + 0.96 * dy * dy + 0.98 * dz * dz).sqrt() - 48.0;
        (d, NaturalId(1))
    };
    let no_blocks = |_: [i32; 3]| BlockId(0);
    let mut scratch = SurfaceScratch::default();

    let mut all_meshes: Vec<WorldMesh> = Vec::new();
    let all_faces_mask = 0b0011_1111_u8;
    fill_l1_halo_and_slabs([0, 0, 0], all_faces_mask, center_sdf, &mut scratch);
    let mut center_g = SurfaceGeometry::default();
    scratch.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::uniform(all_faces_mask),
        &mut center_g,
    );
    assert_valid_vertices(&center_g, 0.25, CHUNK_EDGE_USIZE as f32 + 0.25);
    all_meshes.push(transform_mesh_world(&center_g, [0.0, 0.0, 0.0], 2.0));

    // 生成包裹 [0..64]³ 的完整 4×4×4 扣除中心 2×2×2 = 56 个 L0 细块（完整覆盖 6 面 + 12 棱 + 8 角）！
    for cz in [-32_i32, 0, 32, 64] {
        for cy in [-32_i32, 0, 32, 64] {
            for cx in [-32_i32, 0, 32, 64] {
                if (0..64).contains(&cx) && (0..64).contains(&cy) && (0..64).contains(&cz) {
                    continue;
                }
                let grid =
                    fill_neighborhood_from_sdf([cx, cy, cz], 1, 0.5, &center_sdf, &no_blocks);
                let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
                let nb = ChunkNeighborhood::from_grid(refs).unwrap();
                let mut g = SurfaceGeometry::default();
                extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut g);
                all_meshes.push(transform_mesh_world(
                    &g,
                    [cx as f32, cy as f32, cz as f32],
                    1.0,
                ));
            }
        }
    }

    // 校验完整包围盒 [-16, 80]³（含全部 6 面与全部 12 条外棱，零排除区域！）0 开放边！
    let open =
        count_all_open_edges_strict(&all_meshes, [-16.0, -16.0, -16.0], [80.0, 80.0, 80.0], 1e-3);
    assert_eq!(
        open, 0,
        "6-face + 12-edge full wrap must have 0 open edges across entire [-16,80]^3, got {open}"
    );

    // 2. 稀疏板条剪枝等价性校验：fill_transition_slab_sparse(PosX, true) 必须与全量采样产出位级一致网格！
    for (name, sdf_fn) in [
        ("hill_45", sdf_hill_45 as fn([f32; 3]) -> (f32, NaturalId)),
        (
            "cave_overhang",
            sdf_cave_overhang as fn([f32; 3]) -> (f32, NaturalId),
        ),
    ] {
        let mut s_full = SurfaceScratch::default();
        fill_l1_halo_and_slabs([-64, 0, 0], TransitionFace::PosX.bit(), sdf_fn, &mut s_full);
        let mut g_full = SurfaceGeometry::default();
        s_full.extract_mc_transvoxel_decoded(
            1,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut g_full,
        );

        let mut s_sparse = SurfaceScratch::default();
        fill_l1_halo_and_slabs([-64, 0, 0], 0, sdf_fn, &mut s_sparse);
        let sampled = s_sparse.fill_transition_slab_sparse(TransitionFace::PosX, |dx, dy, dz| {
            let pos = [(-64 + dx) as f32 + 0.5, dy as f32 + 0.5, dz as f32 + 0.5];
            let (dist, mat) = sdf_fn(pos);
            let d = NaturalSample::encode_distance(f64::from(dist));
            NaturalSample::from_density(d, NonZeroU16::new(mat.0.max(1)).unwrap())
        });
        assert!(
            sampled < 14_283 / 2,
            "[{name}] sparse slab should prune >50% of 14283 points, got {sampled}"
        );
        let mut g_sparse = SurfaceGeometry::default();
        s_sparse.extract_mc_transvoxel_decoded(
            1,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut g_sparse,
        );
        assert_eq!(
            g_sparse.vertices.len(),
            g_full.vertices.len(),
            "[{name}] sparse vs full vertex count mismatch"
        );
        assert_eq!(
            g_sparse.indices, g_full.indices,
            "[{name}] sparse vs full indices mismatch"
        );
        for (vi, (va, vb)) in g_sparse
            .vertices
            .iter()
            .zip(g_full.vertices.iter())
            .enumerate()
        {
            assert_eq!(
                va.position, vb.position,
                "[{name}] vertex {vi} pos mismatch"
            );
            assert_eq!(va.normal, vb.normal, "[{name}] vertex {vi} normal mismatch");
            assert_eq!(
                va.materials, vb.materials,
                "[{name}] vertex {vi} mat mismatch"
            );
            assert_eq!(
                va.weights, vb.weights,
                "[{name}] vertex {vi} weight mismatch"
            );
        }
    }

    // 3. ContactSurface 兼容校验
    let grid = fill_neighborhood_from_sdf([0, 0, 0], 1, 0.5, &sdf_hill_45, &|[wx, wy, wz]| {
        if (10..20).contains(&wx) && (18..28).contains(&wy) && (10..20).contains(&wz) {
            BlockId(3)
        } else {
            BlockId(0)
        }
    });
    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
    let nb = ChunkNeighborhood::from_grid(refs).unwrap();

    let mut mc_geom = SurfaceGeometry::default();
    extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut mc_geom);
    assert!(!mc_geom.is_empty());
    assert_valid_vertices(&mc_geom, 0.0, CHUNK_EDGE_USIZE as f32 + 0.5);
}

fn verify_mc_posx_1_2_watertight(
    label: &str,
    sdf_fn: impl Fn([f32; 3]) -> (f32, NaturalId) + Copy,
) -> (Vec<WorldMesh>, WorldMesh) {
    let l1_origin = [-64_i32, 0, 0];
    let l0_origins = [[0, 0, 0], [0, 32, 0], [0, 0, 32], [0, 32, 32]];
    let no_blocks = |_: [i32; 3]| BlockId(0);
    let mut scratch = SurfaceScratch::default();

    let mut fine_meshes = Vec::with_capacity(4);
    for o in l0_origins {
        let grid = fill_neighborhood_from_sdf(o, 1, 0.5, &sdf_fn, &no_blocks);
        let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
        let nb = ChunkNeighborhood::from_grid(refs).unwrap();
        let mut g = SurfaceGeometry::default();
        extract_mc_transvoxel_into(&nb, &mut scratch, 0, TransitionSpec::NONE, &mut g);
        assert_valid_vertices(&g, 0.5, CHUNK_EDGE_USIZE as f32 + 0.5);
        fine_meshes.push(transform_mesh_world(
            &g,
            [o[0] as f32, o[1] as f32, o[2] as f32],
            1.0,
        ));
    }
    fill_l1_halo_and_slabs(l1_origin, TransitionFace::PosX.bit(), sdf_fn, &mut scratch);
    let mut coarse = SurfaceGeometry::default();
    scratch.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut coarse,
    );
    assert_valid_vertices(&coarse, 0.25, CHUNK_EDGE_USIZE as f32 + 0.25);
    let coarse_world = transform_mesh_world(&coarse, [-64.0, 0.0, 0.0], 2.0);

    let mut all = fine_meshes.clone();
    all.push(coarse_world.clone());
    let open = count_all_open_edges_strict(&all, [-10.0, 1.5, 1.5], [10.0, 63.5, 63.5], 1e-3);
    assert_eq!(
        open, 0,
        "[{label}] MC+Transvoxel PosX 1:2 必须 0 开放边，got {open}"
    );
    (fine_meshes, coarse_world)
}

#[test]
fn mc_transvoxel_round3_audit_counterexamples_all_closed_and_non_overlapping() {
    // 反例 ①：SDF = 64.49 - z 在 PosX 末格触发 mask=292 边 13 回退至 pm=[32,32,32]，
    // 必须不发生 materials[46656] 越界且全程 0 开放边。
    verify_mc_posx_1_2_watertight("r3_oob_64_49_minus_z", |p| (64.49 - p[2], NaturalId(1)));

    // 反例 ②：量化临界鞍点 SDF = (|y+z-42.5|-1.5)/sqrt(2) - 0.01，
    // 在 y=z=20.5 处粗角 [128,105,105,150]（cm=6, 常规 mask=60）遇细 mask=255（fcm=7），
    // 必须补发粗面差域封口三角消除 (P, A, Q) 三角孔。
    verify_mc_posx_1_2_watertight("r3_saddle_mask60_vs_255", |p| {
        (
            ((p[1] + p[2] - 42.5).abs() - 1.5) / std::f32::consts::SQRT_2 - 0.01,
            NaturalId(1),
        )
    });
    // 反例 ② 镜像对称（检验其余鞍点旋转与全脸量化临界抵消）：
    verify_mc_posx_1_2_watertight("r3_saddle_mirror_yz", |p| {
        (
            ((p[1] - p[2] + 21.5).abs() - 1.5) / std::f32::consts::SQRT_2 - 0.01,
            NaturalId(1),
        )
    });

    // 反例 ③：SDF = |y - 21.5| - 0.5 触发纯细面 mask=56（含共线顶点 6-8-10），
    // 必须 0 开放边，且粗块纯细面盖帽已抬离 x=0.5、联合网格在 x=0.5 交界面内绝无跳过中间细顶点的长边 T-junction 与共面重叠！
    let (fine_56, coarse_56) = verify_mc_posx_1_2_watertight("r3_mask56_no_tjunction", |p| {
        ((p[1] - 21.5).abs() - 0.5, NaturalId(1))
    });
    assert_eq!(
        count_coplanar_x_tris(&coarse_56, 0.5),
        0,
        "[r3_mask56] 粗块纯细面盖帽应抬离 x=0.5，不得产出贴合交界面的共面三角"
    );
    let mut combined_56 = fine_56;
    combined_56.push(coarse_56.clone());
    assert_no_coplanar_x_overlap("r3_mask56_no_tjunction", &combined_56, 0.5);
    let mut face_verts_56: Vec<[f32; 2]> = Vec::new();
    for &p in &coarse_56.0 {
        if (p[0] - 0.5).abs() < 1e-3 {
            face_verts_56.push([p[2], p[1]]);
        }
    }
    assert!(
        !face_verts_56.is_empty(),
        "[r3_mask56] 必须在 x=0.5 交界面保留细轮廓顶点"
    );
    for &tri in &coarse_56.1 {
        let pts = [
            coarse_56.0[tri[0] as usize],
            coarse_56.0[tri[1] as usize],
            coarse_56.0[tri[2] as usize],
        ];
        // 检查所有落在 x=0.5 平面内的轮廓边 (pts[k], pts[k+1]) 不得跨越中间细顶点
        for k in 0..3 {
            let p_a = pts[k];
            let p_b = pts[(k + 1) % 3];
            if (p_a[0] - 0.5).abs() >= 1e-3 || (p_b[0] - 0.5).abs() >= 1e-3 {
                continue;
            }
            let a = [p_a[2], p_a[1]];
            let b = [p_b[2], p_b[1]];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len_sq = dx * dx + dy * dy;
            if len_sq < 1e-8 {
                continue;
            }
            for &v in &face_verts_56 {
                let t = ((v[0] - a[0]) * dx + (v[1] - a[1]) * dy) / len_sq;
                if t > 0.05 && t < 0.95 {
                    let px = a[0] + t * dx;
                    let py = a[1] + t * dy;
                    let dist_sq = (v[0] - px) * (v[0] - px) + (v[1] - py) * (v[1] - py);
                    assert!(
                        dist_sq > 1e-4,
                        "[r3_mask56] 发现 T-junction 长边 {a:?}->{b:?} 跨越中间顶点 {v:?}"
                    );
                }
            }
        }
    }

    // 反例 ④：纯细面非凸 9 边形 mask=343（细角 3, 5, 7 为球心取 SDF = 0.5 - min_dist），
    // 必须 0 开放边、粗块抬离 x=0.5 无跨网格重叠，且全部抬升细面三角在 (z, y) 投影 2D 有向面积严格同号（目标格 -3.5，含邻格 -5.0）！
    let mut scratch = SurfaceScratch::default();
    let cell_u = 10_usize; // 世界 z = 20.5..=22.5
    let cell_v = 10_usize; // 世界 y = 20.5..=22.5
    let sdf_343 = |p: [f32; 3]| -> (f32, NaturalId) {
        // PosX 面在 x=0.5，(u=+Z, v=+Y)，细格 (cell_u, cell_v) 的 9 个细角位于 z=20.5+fu, y=20.5+fv：
        // 细角 3=(fu=0,fv=1), 5=(fu=2,fv=1), 7=(fu=1,fv=2)
        let base_z = (2 * cell_u) as f32 + 0.5;
        let base_y = (2 * cell_v) as f32 + 0.5;
        let centers = [
            [0.5_f32, base_y + 1.0, base_z + 0.0], // 细角 3
            [0.5_f32, base_y + 1.0, base_z + 2.0], // 细角 5
            [0.5_f32, base_y + 2.0, base_z + 1.0], // 细角 7
        ];
        let mut min_d = f32::INFINITY;
        for c in centers {
            let dx = p[0] - c[0];
            let dy = p[1] - c[1];
            let dz = p[2] - c[2];
            min_d = min_d.min((dx * dx + dy * dy + dz * dz).sqrt());
        }
        (0.5 - min_d, NaturalId(1))
    };
    let (fine_343, coarse_343) = verify_mc_posx_1_2_watertight("r3_mask343_nonconvex", sdf_343);
    assert_eq!(
        count_coplanar_x_tris(&coarse_343, 0.5),
        0,
        "[r3_mask343] 粗块纯细面盖帽应抬离 x=0.5，不得产出贴合交界面的共面三角"
    );
    let mut combined_343 = fine_343;
    combined_343.push(coarse_343.clone());
    assert_no_coplanar_x_overlap("r3_mask343_nonconvex", &combined_343, 0.5);
    let base_z = (2 * cell_u) as f32 + 0.5;
    let base_y = (2 * cell_v) as f32 + 0.5;
    let mut cell_w0_areas: Vec<f32> = Vec::new();
    let mut all_w0_areas: Vec<f32> = Vec::new();
    for &tri in &coarse_343.1 {
        let p0 = coarse_343.0[tri[0] as usize];
        let p1 = coarse_343.0[tri[1] as usize];
        let p2 = coarse_343.0[tri[2] as usize];
        // 仅检位于过渡抬升带 x ∈ [0.35, 0.501] 内的纯细面盖帽三角（在 (z, y) 平面投影面积应保持全负且和不变）
        if [p0, p1, p2].iter().all(|p| p[0] >= 0.35 && p[0] <= 0.501) {
            let a = [p0[2], p0[1]];
            let b = [p1[2], p1[1]];
            let c = [p2[2], p2[1]];
            let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            all_w0_areas.push(area2);
            let in_cell = [p0, p1, p2].iter().all(|p| {
                p[2] >= base_z - 1e-3
                    && p[2] <= base_z + 2.0 + 1e-3
                    && p[1] >= base_y - 1e-3
                    && p[1] <= base_y + 2.0 + 1e-3
            });
            if in_cell {
                cell_w0_areas.push(area2);
            }
        }
    }
    assert!(
        !cell_w0_areas.is_empty(),
        "[r3_mask343] 目标格必须产出非凸 9 边形抬升盖帽三角"
    );
    let pos_count = all_w0_areas.iter().filter(|&&a| a > 1e-6).count();
    let cell_area2: f32 = cell_w0_areas.iter().sum();
    let total_area2: f32 = all_w0_areas.iter().sum();
    assert_eq!(
        pos_count, 0,
        "[r3_mask343] 非凸 9 边形不允许出现反向折叠三角，areas={all_w0_areas:?}"
    );
    assert!(
        (cell_area2 + 3.5).abs() < 0.05,
        "[r3_mask343] 目标格非凸 9 边形投影有向双面积应为 -3.5，got {cell_area2} (areas={cell_w0_areas:?})"
    );
    assert!(
        (total_area2 + 5.0).abs() < 0.05,
        "[r3_mask343] 含 3 个邻格球冠总投影有向双面积应为 -5.0，got {total_area2} (areas={all_w0_areas:?})"
    );

    // 补充检验全脸量化临界 (cm=0, fcm=15)：不仅核验 0 开放边，还直接断言 x=-0.5 共面三角数量与零反向重叠
    let (_, coarse_qpos) = verify_mc_posx_1_2_watertight("r3_full_face_quant_pos", |p| {
        ((p[0] - 0.5) - 0.01, NaturalId(1))
    });
    let qpos_inset_tris = count_coplanar_x_tris(&coarse_qpos, -0.5);
    assert_eq!(
        qpos_inset_tris, 0,
        "[r3_full_face_quant_pos] REG[85] 应被 D(0,15) 完全抵消，x=-0.5 处不得残留共面重叠三角，got {qpos_inset_tris}"
    );
    let (fine_qneg, coarse_qneg) = verify_mc_posx_1_2_watertight("r3_full_face_quant_neg", |p| {
        (-(p[0] - 0.5) - 0.01, NaturalId(1))
    });
    let qneg_inset_tris = count_coplanar_x_tris(&coarse_qneg, -0.5);
    assert_eq!(
        qneg_inset_tris, 2048,
        "[r3_full_face_quant_neg] 全脸封口应在 x=-0.5 处精确产出 2048 片单向三角，got {qneg_inset_tris}"
    );
    let mut qneg_all = fine_qneg;
    qneg_all.push(coarse_qneg);
    assert_no_coplanar_x_overlap("r3_full_face_quant_neg", &qneg_all, -0.5);
    assert_no_coplanar_x_overlap("r3_full_face_quant_neg", &qneg_all, 0.5);

    // 确认 corner_fallback 复用在 McScratch 内，计入 memory_bytes 且二次运行零新增容量
    fill_l1_halo_and_slabs(
        [-64, 0, 0],
        TransitionFace::PosX.bit(),
        |p| (64.49 - p[2], NaturalId(1)),
        &mut scratch,
    );
    let mut g1 = SurfaceGeometry::default();
    scratch.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut g1,
    );
    let mem_after_first = scratch.memory_bytes();
    let mut g2 = SurfaceGeometry::default();
    scratch.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut g2,
    );
    assert_eq!(
        scratch.memory_bytes(),
        mem_after_first,
        "corner_fallback 必须复用 McScratch 缓冲，二次运行零额外堆分配"
    );
}

fn count_coplanar_x_tris(mesh: &WorldMesh, target_x: f32) -> usize {
    mesh.1
        .iter()
        .filter(|tri| {
            tri.iter()
                .all(|&vi| (mesh.0[vi as usize][0] - target_x).abs() < 1e-3)
        })
        .count()
}

fn tri_2d_overlap_area(a: [[f32; 2]; 3], b: [[f32; 2]; 3]) -> f32 {
    let cross = |o: [f32; 2], u: [f32; 2], v: [f32; 2]| -> f32 {
        (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    };
    let ensure_ccw = |t: [[f32; 2]; 3]| -> Vec<[f32; 2]> {
        if cross(t[0], t[1], t[2]) >= 0.0 {
            vec![t[0], t[1], t[2]]
        } else {
            vec![t[0], t[2], t[1]]
        }
    };
    let mut poly = ensure_ccw(a);
    let clip = ensure_ccw(b);
    for i in 0..3 {
        if poly.len() < 3 {
            return 0.0;
        }
        let u = clip[i];
        let v = clip[(i + 1) % 3];
        let mut next = Vec::with_capacity(poly.len() + 1);
        for k in 0..poly.len() {
            let p = poly[k];
            let q = poly[(k + 1) % poly.len()];
            let dp = cross(u, v, p);
            let dq = cross(u, v, q);
            if dp >= -1e-6 {
                next.push(p);
            }
            if (dp > 1e-6 && dq < -1e-6) || (dp < -1e-6 && dq > 1e-6) {
                let t = dp / (dp - dq);
                next.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
        poly = next;
    }
    if poly.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0_f32;
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        area2 += p[0] * q[1] - q[0] * p[1];
    }
    0.5 * area2.abs()
}

/// 严格核验指定 `x = target_x` 平面内（联合粗块与全部 L0 细块网格）任意两片共面三角形互不发生正面积重叠。
fn assert_no_coplanar_x_overlap(label: &str, meshes: &[WorldMesh], target_x: f32) {
    let mut by_cell: std::collections::BTreeMap<(i32, i32), Vec<[[f32; 2]; 3]>> =
        std::collections::BTreeMap::new();
    for mesh in meshes {
        for &tri in &mesh.1 {
            let p0 = mesh.0[tri[0] as usize];
            let p1 = mesh.0[tri[1] as usize];
            let p2 = mesh.0[tri[2] as usize];
            if (p0[0] - target_x).abs() < 1e-3
                && (p1[0] - target_x).abs() < 1e-3
                && (p2[0] - target_x).abs() < 1e-3
            {
                let t2d = [[p0[2], p0[1]], [p1[2], p1[1]], [p2[2], p2[1]]];
                let cx = (t2d[0][0] + t2d[1][0] + t2d[2][0]) / 3.0;
                let cy = (t2d[0][1] + t2d[1][1] + t2d[2][1]) / 3.0;
                let key = (
                    ((cx - 0.5) * 0.5).floor() as i32,
                    ((cy - 0.5) * 0.5).floor() as i32,
                );
                by_cell.entry(key).or_default().push(t2d);
            }
        }
    }
    for (cell, tris) in by_cell {
        for i in 0..tris.len() {
            for j in (i + 1)..tris.len() {
                let ov = tri_2d_overlap_area(tris[i], tris[j]);
                assert!(
                    ov <= 1e-4,
                    "[{label}] x={target_x} cell {cell:?} 发现共面重叠三角: overlap_area={ov} t1={:?} t2={:?}",
                    tris[i],
                    tris[j]
                );
            }
        }
    }
}

#[test]
fn mc_transvoxel_round4_audit_counterexamples_annulus_covered_diff_and_into_parity() {
    // 四轮反例 ①：mask=341（细角 1, 3, 5, 7 四球心取 SDF = r - min_dist，带内孔环形，分别测 r=0.5 与 r=0.25）：
    // 必须 0 开放边、目标格 12 片三角全为负有向面积（r=0.5 时 -6.0，r=0.25 时 -3.5）、联合粗细面零共面重叠！
    let cell_u = 10_usize;
    let cell_v = 10_usize;
    let base_z = (2 * cell_u) as f32 + 0.5;
    let base_y = (2 * cell_v) as f32 + 0.5;
    for (radius, expected_cell_area2) in [(0.5_f32, -6.0_f32), (0.25_f32, -3.5_f32)] {
        let sdf_341 = move |p: [f32; 3]| -> (f32, NaturalId) {
            let centers = [
                [0.5_f32, base_y + 0.0, base_z + 1.0], // 细角 1
                [0.5_f32, base_y + 1.0, base_z + 0.0], // 细角 3
                [0.5_f32, base_y + 1.0, base_z + 2.0], // 细角 5
                [0.5_f32, base_y + 2.0, base_z + 1.0], // 细角 7
            ];
            let mut min_d = f32::INFINITY;
            for c in centers {
                let dx = p[0] - c[0];
                let dy = p[1] - c[1];
                let dz = p[2] - c[2];
                min_d = min_d.min((dx * dx + dy * dy + dz * dz).sqrt());
            }
            (radius - min_d, NaturalId(1))
        };
        let label = format!("r4_mask341_r{radius}");
        let (fine_341, coarse_341) = verify_mc_posx_1_2_watertight(&label, sdf_341);
        assert_eq!(
            count_coplanar_x_tris(&coarse_341, 0.5),
            0,
            "[{label}] 粗块纯细面盖帽应抬离 x=0.5，不得产出贴合交界面的共面三角"
        );
        let mut combined_341 = fine_341;
        combined_341.push(coarse_341.clone());
        assert_no_coplanar_x_overlap(&label, &combined_341, 0.5);
        let mut cell_341_areas = Vec::new();
        let mut all_341_areas = Vec::new();
        for &tri in &coarse_341.1 {
            let p0 = coarse_341.0[tri[0] as usize];
            let p1 = coarse_341.0[tri[1] as usize];
            let p2 = coarse_341.0[tri[2] as usize];
            if [p0, p1, p2].iter().all(|p| p[0] >= 0.35 && p[0] <= 0.501) {
                let a = [p0[2], p0[1]];
                let b = [p1[2], p1[1]];
                let c = [p2[2], p2[1]];
                let area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                all_341_areas.push(area2);
                let in_cell = [p0, p1, p2].iter().all(|p| {
                    p[2] >= base_z - 1e-3
                        && p[2] <= base_z + 2.0 + 1e-3
                        && p[1] >= base_y - 1e-3
                        && p[1] <= base_y + 2.0 + 1e-3
                });
                if in_cell {
                    cell_341_areas.push(area2);
                }
            }
        }
        assert!(
            !cell_341_areas.is_empty(),
            "[{label}] 环形格必须产出抬升盖帽三角"
        );
        assert!(
            all_341_areas.iter().all(|&a| a < -1e-6),
            "[{label}] 全部抬升细面盖帽三角在 (z, y) 投影必须严格负向无反向折叠，areas={all_341_areas:?}"
        );
        let cell_341_sum: f32 = cell_341_areas.iter().sum();
        assert!(
            (cell_341_sum - expected_cell_area2).abs() < 0.05,
            "[{label}] 目标环形格投影有向双面积应为 {expected_cell_area2}，got {cell_341_sum}"
        );
    }

    // 四轮反例 ②：SDF = (x - 0.5 + 0.002*(y - z) - 0.01) / sqrt(1.000008)，
    // y=z=20.5 起格常规 mask=85 以 C1-C2 剖整格、细 mask=447 (cm=0, fcm=11) 补 C0-C1-C3；
    // 必须 0 开放边且联合粗细网格在 x=-0.5 与 x=0.5 平面绝无任何共面重叠！
    let inv_norm = 1.0_f32 / 1.000_008_f32.sqrt();
    let sdf_tilted = move |p: [f32; 3]| -> (f32, NaturalId) {
        (
            (p[0] - 0.5 + 0.002 * (p[1] - p[2]) - 0.01) * inv_norm,
            NaturalId(1),
        )
    };
    let (fine_tilted, coarse_tilted) =
        verify_mc_posx_1_2_watertight("r4_tilted_reg85_vs_0_11", sdf_tilted);
    let mut combined_tilted = fine_tilted;
    combined_tilted.push(coarse_tilted.clone());
    assert_no_coplanar_x_overlap("r4_tilted_reg85_vs_0_11", &combined_tilted, -0.5);
    assert_no_coplanar_x_overlap("r4_tilted_reg85_vs_0_11", &combined_tilted, 0.5);
    // 专门核验 y=z=20.5 目标格（z ∈ [20.5, 22.5], y ∈ [20.5, 22.5]）在 x=-0.5 仅余 1 片净差域三角 (C0, C2, C3)！
    let cell_tilted_inset: Vec<f32> = coarse_tilted
        .1
        .iter()
        .filter_map(|tri| {
            let pts = [
                coarse_tilted.0[tri[0] as usize],
                coarse_tilted.0[tri[1] as usize],
                coarse_tilted.0[tri[2] as usize],
            ];
            let on_inset = pts.iter().all(|p| {
                (p[0] + 0.5).abs() < 1e-3
                    && p[2] >= 20.5 - 1e-3
                    && p[2] <= 22.5 + 1e-3
                    && p[1] >= 20.5 - 1e-3
                    && p[1] <= 22.5 + 1e-3
            });
            if !on_inset {
                return None;
            }
            let a = [pts[0][2], pts[0][1]];
            let b = [pts[1][2], pts[1][1]];
            let c = [pts[2][2], pts[2][1]];
            Some((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        })
        .collect();
    assert_eq!(
        cell_tilted_inset.len(),
        1,
        "[r4_tilted_reg85_vs_0_11] y=z=20.5 格 R\\D 应仅余 1 片净 CW 三角，got {:?}",
        cell_tilted_inset
    );
    assert!(
        (cell_tilted_inset[0] + 4.0).abs() < 0.05,
        "[r4_tilted_reg85_vs_0_11] 半格 CW 三角双面积应为 -4.0 (2x2 世界格一半)，got {}",
        cell_tilted_inset[0]
    );

    // 四轮反例 ③：SDF = |x - 0.5| - 0.01，粗场全空气 (>=128) 且 w=2 全 127 (<128)；
    // extract_mc_transvoxel_into 与 extract_mc_transvoxel_decoded 必须逐顶点属性位级一致产出 2048 片封口，
    // 且法线与几何面法向 -X 同向、材质回退细板条非零（NaturalId(1), weight=1.0）！
    let sdf_sheet = |p: [f32; 3]| -> (f32, NaturalId) { ((p[0] - 0.5).abs() - 0.01, NaturalId(1)) };
    let no_blocks = |_: [i32; 3]| BlockId(0);
    let l1_origin = [-64_i32, 0, 0];
    let l1_grid = fill_neighborhood_from_sdf(l1_origin, 2, 0.5, &sdf_sheet, &no_blocks);
    let l1_refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&l1_grid[i]));
    let l1_nb = ChunkNeighborhood::from_grid(l1_refs).unwrap();

    let mut scratch_into = SurfaceScratch::default();
    fill_l1_halo_and_slabs(
        l1_origin,
        TransitionFace::PosX.bit(),
        sdf_sheet,
        &mut scratch_into,
    );
    let mut g_into = SurfaceGeometry::default();
    extract_mc_transvoxel_into(
        &l1_nb,
        &mut scratch_into,
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut g_into,
    );

    let mut scratch_dec = SurfaceScratch::default();
    fill_l1_halo_and_slabs(
        l1_origin,
        TransitionFace::PosX.bit(),
        sdf_sheet,
        &mut scratch_dec,
    );
    let mut g_dec = SurfaceGeometry::default();
    scratch_dec.extract_mc_transvoxel_decoded(
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut g_dec,
    );

    assert_eq!(
        g_into.triangle_count(),
        2048,
        "[r4_sheet_into] extract_mc_transvoxel_into 不可跳过全 511 封口面，got {}",
        g_into.triangle_count()
    );
    assert_eq!(g_into.indices, g_dec.indices);
    assert_eq!(g_into.vertices.len(), g_dec.vertices.len());
    for (vi, (va, vb)) in g_into
        .vertices
        .iter()
        .zip(g_dec.vertices.iter())
        .enumerate()
    {
        assert_eq!(
            va.position, vb.position,
            "[r4_sheet] vert {vi} pos mismatch"
        );
        assert_eq!(va.normal, vb.normal, "[r4_sheet] vert {vi} normal mismatch");
        assert_eq!(
            va.materials, vb.materials,
            "[r4_sheet] vert {vi} mat mismatch"
        );
        assert_eq!(
            va.weights, vb.weights,
            "[r4_sheet] vert {vi} weight mismatch"
        );
        assert!(
            va.normal[0] < -0.99,
            "[r4_sheet] vert {vi} 法线必须与几何面法向 -X 一致，got {:?}",
            va.normal
        );
        assert_eq!(
            va.materials[0],
            NaturalId(1),
            "[r4_sheet] vert {vi} 必须回退细板条材质 NaturalId(1)"
        );
        assert!(
            (va.weights[0] - 1.0).abs() < 1e-5,
            "[r4_sheet] vert {vi} 主材质权重应为 1.0，got {:?}",
            va.weights
        );
    }
    let into_world = transform_mesh_world(&g_into, [-64.0, 0.0, 0.0], 2.0);
    assert_no_coplanar_x_overlap("r4_sheet_into", &[into_world], -0.5);

    // 五轮反例 ①：跨粗细网格反向重叠构造 SDF = 40.006 - sqrt((x+39.5)² + (y-21.5)² + (z-21.5)²)，
    // y=z=20.5 格细面四角 127 其余 5 点精确 128（mask=325），细块 REG[171,186,174,234] 在 x=0.5 发出 4 片菱形三角；
    // 必须 0 开放边、联合粗细网格在 x=0.5 与 x=-0.5 零共面重叠，且无跨越中心细点 4 的长边 T-junction！
    let sdf_r5_sphere = |p: [f32; 3]| -> (f32, NaturalId) {
        let dx = p[0] + 39.5;
        let dy = p[1] - 21.5;
        let dz = p[2] - 21.5;
        (40.006 - (dx * dx + dy * dy + dz * dz).sqrt(), NaturalId(1))
    };
    let (fine_r5, coarse_r5) =
        verify_mc_posx_1_2_watertight("r5_cross_mesh_mask325", sdf_r5_sphere);
    let mut combined_r5 = fine_r5.clone();
    combined_r5.push(coarse_r5.clone());
    assert_no_coplanar_x_overlap("r5_cross_mesh_mask325", &combined_r5, 0.5);
    assert_no_coplanar_x_overlap("r5_cross_mesh_mask325", &combined_r5, -0.5);
    // 校验联合网格（含抬升粗块三角与 L0 细块三角）所有两端点均位于 x=0.5 交界面的边，均不得跨越中心点 (z=21.5, y=21.5)
    let center_4 = [21.5_f32, 21.5_f32];
    let mut checked_r5_edges = 0_usize;
    for mesh in &combined_r5 {
        for &tri in &mesh.1 {
            let pts = [
                mesh.0[tri[0] as usize],
                mesh.0[tri[1] as usize],
                mesh.0[tri[2] as usize],
            ];
            for k in 0..3 {
                let p_a = pts[k];
                let p_b = pts[(k + 1) % 3];
                if (p_a[0] - 0.5).abs() >= 1e-3 || (p_b[0] - 0.5).abs() >= 1e-3 {
                    continue;
                }
                checked_r5_edges += 1;
                let a = [p_a[2], p_a[1]];
                let b = [p_b[2], p_b[1]];
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let len_sq = dx * dx + dy * dy;
                if len_sq < 1e-8 {
                    continue;
                }
                let t = ((center_4[0] - a[0]) * dx + (center_4[1] - a[1]) * dy) / len_sq;
                if t > 0.05 && t < 0.95 {
                    let px = a[0] + t * dx;
                    let py = a[1] + t * dy;
                    let d2 = (center_4[0] - px).powi(2) + (center_4[1] - py).powi(2);
                    assert!(
                        d2 > 1e-4,
                        "[r5_cross_mesh_mask325] 发现 x=0.5 长边 {a:?}->{b:?} 跨越中心点 4"
                    );
                }
            }
        }
    }
    assert!(
        checked_r5_edges > 0,
        "[r5_cross_mesh_mask325] 必须实际检查到 x=0.5 交界面上的轮廓边"
    );

    // 六轮反例 ①：多激活过渡面共享棱/角处的 3D 非共面自交检查：
    // L1 原点 [0,0,0] 激活 NegX|NegY，SDF = dist((0.5, 0.5, 21.5)) - 0.125（mask=8 与 mask=2 共用 Z 棱）；
    // 以及三面交角 NegX|NegY|NegZ，SDF = dist((0.5, 0.5, 0.5)) - 0.125；
    // 必须零 3D 三角形内部互穿、严格满足各自开楔形分离条件且与外围 L0 细块 0 开放边！
    let verify_multi_face_no_3d_self_intersection = |label: &str,
                                                     active_faces: u8,
                                                     center: [f32; 3],
                                                     sdf_fn: &dyn Fn(
        [f32; 3],
    ) -> (f32, NaturalId)| {
        let mut s = SurfaceScratch::default();
        fill_l1_halo_and_slabs([0, 0, 0], active_faces, sdf_fn, &mut s);
        let mut g = SurfaceGeometry::default();
        s.extract_mc_transvoxel_decoded(1, TransitionSpec::uniform(active_faces), &mut g);
        assert!(
            g.triangle_count() >= 6,
            "[{label}] 必须生成相邻激活过渡面上的抬升三角，got {}",
            g.triangle_count()
        );
        let world_g = transform_mesh_world(&g, [0.0, 0.0, 0.0], 2.0);
        assert_no_3d_triangle_intersections(label, &world_g);

        // 同时校验与共享棱/角外围 L0 细块拼接 0 开放边
        let no_blocks = |_: [i32; 3]| BlockId(0);
        let mut all_meshes = vec![world_g];
        for oz in [-32_i32, 0] {
            for oy in [-32_i32, 0] {
                for ox in [-32_i32, 0] {
                    if ox == 0 && oy == 0 && oz == 0 {
                        continue;
                    }
                    let grid =
                        fill_neighborhood_from_sdf([ox, oy, oz], 1, 0.5, &sdf_fn, &no_blocks);
                    let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(&grid[i]));
                    let nb = ChunkNeighborhood::from_grid(refs).unwrap();
                    let mut fg = SurfaceGeometry::default();
                    extract_mc_transvoxel_into(&nb, &mut s, 0, TransitionSpec::NONE, &mut fg);
                    all_meshes.push(transform_mesh_world(
                        &fg,
                        [ox as f32, oy as f32, oz as f32],
                        1.0,
                    ));
                }
            }
        }
        let open = count_all_open_edges_strict(
            &all_meshes,
            [center[0] - 4.0, center[1] - 4.0, center[2] - 4.0],
            [center[0] + 4.0, center[1] + 4.0, center[2] + 4.0],
            1e-3,
        );
        assert_eq!(
            open, 0,
            "[{label}] 多面共享棱/角抬升后与外围 L0 必须 0 开放边，got {open}"
        );
        g
    };

    let small_sphere = |center: [f32; 3]| {
        move |p: [f32; 3]| -> (f32, NaturalId) {
            let dx = p[0] - center[0];
            let dy = p[1] - center[1];
            let dz = p[2] - center[2];
            ((dx * dx + dy * dy + dz * dz).sqrt() - 0.125, NaturalId(1))
        }
    };
    verify_multi_face_no_3d_self_intersection(
        "r6_2face_negx_negy_z_edge",
        TransitionFace::NegX.bit() | TransitionFace::NegY.bit(),
        [0.5, 0.5, 21.5],
        &small_sphere([0.5, 0.5, 21.5]),
    );
    verify_multi_face_no_3d_self_intersection(
        "r6_3face_negx_negy_negz_corner",
        TransitionFace::NegX.bit() | TransitionFace::NegY.bit() | TransitionFace::NegZ.bit(),
        [0.5, 0.5, 0.5],
        &small_sphere([0.5, 0.5, 0.5]),
    );

    // 七轮收尾项：3 面纯细盖帽 mask = 10（NegX | NegY | NegZ，3 个绕首粗角边缘细中点的 r=0.125 球并集），
    // 验证全部 3 个激活面均进入受垂直面半距离钳制的纯细面抬升路径、且保持零 3D 三角形自交与 0 开放边。
    let mask10_union_sdf = |p: [f32; 3]| -> (f32, NaturalId) {
        let centers = [[1.5_f32, 0.5, 0.5], [0.5, 1.5, 0.5], [0.5, 0.5, 1.5]];
        let mut min_d = f32::INFINITY;
        for c in centers {
            let dx = p[0] - c[0];
            let dy = p[1] - c[1];
            let dz = p[2] - c[2];
            min_d = min_d.min((dx * dx + dy * dy + dz * dz).sqrt() - 0.125);
        }
        (min_d, NaturalId(1))
    };
    let mask10_g = verify_multi_face_no_3d_self_intersection(
        "r7_3face_mask10_pure_fine_cap",
        TransitionFace::NegX.bit() | TransitionFace::NegY.bit() | TransitionFace::NegZ.bit(),
        [0.5, 0.5, 0.5],
        &mask10_union_sdf,
    );
    // 确认 3 个垂直激活面均实际发射了至少一片受垂直面距离钳制的纯细盖帽抬升三角形（三角形全顶点位于
    // 对应面 w ∈ [0, 0.08 * 0.5] 内、含 w=0 外轮廓点与严格抬升点）。
    let mut lifted_hits = [false; 3];
    for tri in mask10_g.indices.chunks_exact(3) {
        let p = [
            mask10_g.vertices[tri[0] as usize].position,
            mask10_g.vertices[tri[1] as usize].position,
            mask10_g.vertices[tri[2] as usize].position,
        ];
        for (axis, hit) in lifted_hits.iter_mut().enumerate() {
            let ws = [p[0][axis] - 0.25, p[1][axis] - 0.25, p[2][axis] - 0.25];
            let all_in_cap_slab = ws.iter().all(|&w| (-1e-4..=0.08 * 0.5 + 1e-4).contains(&w));
            let has_boundary_vert = ws.iter().any(|&w| w.abs() <= 1e-4);
            let has_lifted_vert = ws.iter().any(|&w| w > 1e-4 && w <= 0.08 * 0.5 + 1e-4);
            if all_in_cap_slab && has_boundary_vert && has_lifted_vert {
                *hit = true;
            }
        }
    }
    assert_eq!(
        lifted_hits,
        [true, true, true],
        "[r7_3face_mask10] 全部 3 个激活过渡面均必须命中受垂直面距离钳制的纯细面抬升路径"
    );
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn same_p3(a: [f32; 3], b: [f32; 3]) -> bool {
    let d = sub3(a, b);
    dot3(d, d) < 1e-10
}

/// 严格检测 3D 线段 `(p0, p1)` 是否与三角形 `(v0, v1, v2)` 内部相交（排除共享端点/共享边，覆盖非共面互穿与共面内穿）。
fn segment_pierces_triangle_3d(p0: [f32; 3], p1: [f32; 3], tri: [[f32; 3]; 3]) -> bool {
    let d = sub3(p1, p0);
    let e1 = sub3(tri[1], tri[0]);
    let e2 = sub3(tri[2], tri[0]);
    let h = cross3(d, e2);
    let a = dot3(e1, h);
    if a.abs() > 1e-10 {
        let f = 1.0 / a;
        let s = sub3(p0, tri[0]);
        let u = f * dot3(s, h);
        if !(-1e-5..=1.0 + 1e-5).contains(&u) {
            return false;
        }
        let q = cross3(s, e1);
        let v = f * dot3(d, q);
        if v < -1e-5 || u + v > 1.0 + 1e-5 {
            return false;
        }
        let t = f * dot3(e2, q);
        if t > 1e-4 && t < 1.0 - 1e-4 {
            // 排除仅在三角形顶点处擦碰（实际线段内部穿过三角面内部或边内部均视为真自交）
            let hit = [p0[0] + t * d[0], p0[1] + t * d[1], p0[2] + t * d[2]];
            if !tri.iter().any(|&tv| same_p3(hit, tv)) {
                return true;
            }
        }
        return false;
    }
    // 线段与三角面共面（例如两扇边位于同一 z=21.5 平面内相交于 (3/49, 3/49, 0)）
    let n = cross3(e1, e2);
    let n2 = dot3(n, n);
    if n2 < 1e-12 || dot3(sub3(p0, tri[0]), n).abs() > 1e-5 * n2.sqrt() {
        return false;
    }
    // 检查线段 (p0, p1) 是否与三角形任一条边在两线段内部相交
    for k in 0..3 {
        let q0 = tri[k];
        let q1 = tri[(k + 1) % 3];
        let r = sub3(p1, p0);
        let s = sub3(q1, q0);
        let rxs = cross3(r, s);
        let den = dot3(rxs, rxs);
        if den < 1e-12 {
            continue;
        }
        let qp = sub3(q0, p0);
        let t = dot3(cross3(qp, s), rxs) / den;
        let u = dot3(cross3(qp, r), rxs) / den;
        if t > 1e-4 && t < 1.0 - 1e-4 && u > 1e-4 && u < 1.0 - 1e-4 {
            let hp = [p0[0] + t * r[0], p0[1] + t * r[1], p0[2] + t * r[2]];
            let hq = [q0[0] + u * s[0], q0[1] + u * s[1], q0[2] + u * s[2]];
            if same_p3(hp, hq) {
                return true;
            }
        }
    }
    false
}

fn assert_no_3d_triangle_intersections(label: &str, mesh: &WorldMesh) {
    let tris: Vec<[[f32; 3]; 3]> = mesh
        .1
        .iter()
        .map(|t| {
            [
                mesh.0[t[0] as usize],
                mesh.0[t[1] as usize],
                mesh.0[t[2] as usize],
            ]
        })
        .collect();
    for i in 0..tris.len() {
        for j in (i + 1)..tris.len() {
            let ta = tris[i];
            let tb = tris[j];
            for k in 0..3 {
                assert!(
                    !segment_pierces_triangle_3d(ta[k], ta[(k + 1) % 3], tb),
                    "[{label}] 发现 3D 非共面/共面内部自交: tri_a={ta:?} 边 {k} 穿透 tri_b={tb:?}"
                );
                assert!(
                    !segment_pierces_triangle_3d(tb[k], tb[(k + 1) % 3], ta),
                    "[{label}] 发现 3D 非共面/共面内部自交: tri_b={tb:?} 边 {k} 穿透 tri_a={ta:?}"
                );
            }
        }
    }
}

/// 共享有效 L0 符号 + 异号粗边 1:2 二分定位通用构网夹具（覆盖 L0..=L4 及 1:2 过渡面）。
fn extract_shared_l0_chunk(
    origin_l0: [i128; 3],
    lod_level: u8,
    spec: TransitionSpec,
    mut sample_l0: impl FnMut(i128, i128, i128) -> NaturalSample,
    scratch: &mut SurfaceScratch,
) -> SurfaceGeometry {
    let step = 1_i128 << lod_level;
    {
        let (densities, materials) = scratch.halo_buffers_mut();
        for fz in 0..FIELD_EDGE {
            let wz = origin_l0[2] + (fz as i128 - HALO as i128) * step;
            for fy in 0..FIELD_EDGE {
                let wy = origin_l0[1] + (fy as i128 - HALO as i128) * step;
                let row = FIELD_EDGE * fy + FIELD_EDGE2 * fz;
                for fx in 0..FIELD_EDGE {
                    let wx = origin_l0[0] + (fx as i128 - HALO as i128) * step;
                    let s = sample_l0(wx, wy, wz);
                    densities[row + fx] = s.density();
                    materials[row + fx] = if s.is_inside() {
                        s.material()
                    } else {
                        NaturalId(0)
                    };
                }
            }
        }
    }
    if lod_level > 0 && spec.faces != 0 {
        let fine_level = lod_level - 1;
        let fine_step = 1_i128 << fine_level;
        for face in TransitionFace::ALL {
            if (spec.faces & face.bit()) != 0 {
                scratch.fill_transition_slab_shared_l0(face, fine_level, |dx, dy, dz| {
                    let wx = origin_l0[0] + i128::from(dx) * fine_step;
                    let wy = origin_l0[1] + i128::from(dy) * fine_step;
                    let wz = origin_l0[2] + i128::from(dz) * fine_step;
                    sample_l0(wx, wy, wz)
                });
            }
        }
    }
    let mut out = SurfaceGeometry::default();
    scratch.extract_mc_transvoxel_bisected(lod_level, origin_l0, spec, sample_l0, &mut out);
    out
}

fn natural_from_dist(dist: f32, mat: NaturalId) -> NaturalSample {
    let density = NaturalSample::encode_distance(f64::from(dist));
    let nz = NonZeroU16::new(mat.0.max(1)).unwrap();
    NaturalSample::from_density(density, nz)
}

#[test]
fn shared_l0_sign_and_bisect_eliminates_27tap_corner_sign_divergence_and_stays_watertight() {
    // 复现旧 27-tap 重采样在粗/细共享角点造成双向异号分歧（撕裂过渡面）的高对比反例：
    // 在共享交界面 x=0 附近，斜坡上同时叠加一处 1 格尖脊 (0, 20, 20)（L0 实心、周围多数空气）
    // 与一处紧邻 1 格深凹 (0, 22, 20)（L0 空气、周围多数实心），同一粗格内同时发生双向符号翻转。
    let high_contrast_l0 = |wx: i128, wy: i128, wz: i128| -> NaturalSample {
        if wx == 0 && wy == 20 && wz == 20 {
            return NaturalSample::saturated(NaturalId(1));
        }
        if wx == 0 && wy == 22 && wz == 20 {
            return NaturalSample::AIR;
        }
        // 在 (0, 20, 20) 周围制造窄空气槽、在 (0, 22, 20) 周围制造窄实心壳，
        // 同时叠加真实起伏斜坡与穿界溶洞。
        let px = wx as f32 + 0.5;
        let py = wy as f32 + 0.5;
        let pz = wz as f32 + 0.5;
        if (wx.abs() <= 1) && (wy - 20).abs() <= 1 && (wz - 20).abs() <= 1 {
            return NaturalSample::AIR;
        }
        if (wx.abs() <= 1) && (wy - 22).abs() <= 1 && (wz - 20).abs() <= 1 {
            return NaturalSample::saturated(NaturalId(2));
        }
        let (d_hill, m) = sdf_hill_45([px, py, pz]);
        let (d_cav, _) = sdf_cave_overhang([px, py, pz]);
        natural_from_dist(d_hill.max(d_cav * 0.5), m)
    };

    // 前置证明：旧 27-tap [1,2,1]^3 加权平均确实会在 (0,20,20) 与 (0,22,20) 上产生与 L0 相反的双向符号翻转。
    let avg_27_is_inside = |cx: i128, cy: i128, cz: i128| -> bool {
        let mut sum = 0_u32;
        for dz in -1_i128..=1 {
            let wz = if dz == 0 { 2_u32 } else { 1 };
            for dy in -1_i128..=1 {
                let wy = if dy == 0 { 2_u32 } else { 1 };
                for dx in -1_i128..=1 {
                    let wx = if dx == 0 { 2_u32 } else { 1 };
                    let w = wx * wy * wz;
                    sum += w * u32::from(high_contrast_l0(cx + dx, cy + dy, cz + dz).density());
                }
            }
        }
        sum < 64 * u32::from(NaturalSample::SURFACE)
    };
    assert!(high_contrast_l0(0, 20, 20).is_inside());
    assert!(
        !avg_27_is_inside(0, 20, 20),
        "前置条件：旧 27-tap 在尖脊角点 (0,20,20) 会翻为空气造成异号分歧"
    );
    assert!(!high_contrast_l0(0, 22, 20).is_inside());
    assert!(
        avg_27_is_inside(0, 22, 20),
        "前置条件：旧 27-tap 在深凹角点 (0,22,20) 会翻为实心造成反向异号分歧"
    );

    // 1. 验证 L1 ↔ L0（PosX 过渡面）严格 0 开放边与 0 裂缝
    let mut scratch = SurfaceScratch::default();
    let mut fine_l0 = Vec::new();
    for oz in [0_i128, 32] {
        for oy in [0_i128, 32] {
            let g = extract_shared_l0_chunk(
                [0, oy, oz],
                0,
                TransitionSpec::NONE,
                high_contrast_l0,
                &mut scratch,
            );
            assert_valid_vertices(&g, 0.5, CHUNK_EDGE_USIZE as f32 + 0.5);
            fine_l0.push(transform_mesh_world(&g, [0.0, oy as f32, oz as f32], 1.0));
        }
    }
    let coarse_l1 = extract_shared_l0_chunk(
        [-64, 0, 0],
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        high_contrast_l0,
        &mut scratch,
    );
    assert_valid_vertices(&coarse_l1, 0.25, CHUNK_EDGE_USIZE as f32 + 0.25);
    let coarse_l1_w = transform_mesh_world(&coarse_l1, [-64.0, 0.0, 0.0], 2.0);
    let mut all_l1_l0 = fine_l0.clone();
    all_l1_l0.push(coarse_l1_w.clone());
    let open_l1_l0 =
        count_all_open_edges_strict(&all_l1_l0, [-10.0, 1.5, 1.5], [10.0, 63.5, 63.5], 1e-3);
    let gap_l1_l0 = max_seam_gap_along_plane(&fine_l0, &coarse_l1_w, 0, 0.5, 1.5, 63.5, 1e-3);
    assert_eq!(
        open_l1_l0, 0,
        "[high_contrast L1<->L0] 共享 L0 符号 + 1:2 二分必须严格 0 开放边，got {open_l1_l0}"
    );
    assert!(
        gap_l1_l0 < 1e-3,
        "[high_contrast L1<->L0] 接缝裂缝必须 < 1e-3，got {gap_l1_l0}"
    );

    // 2. 验证 L2 ↔ L1（PosX 过渡面，检验 fine_level=1 过渡细边二分与相邻 L1 常规边二分严格逐位对齐）
    let mut fine_l1 = Vec::new();
    for oz in [0_i128, 64] {
        for oy in [0_i128, 64] {
            let g = extract_shared_l0_chunk(
                [0, oy, oz],
                1,
                TransitionSpec::NONE,
                high_contrast_l0,
                &mut scratch,
            );
            assert_valid_vertices(&g, 0.25, CHUNK_EDGE_USIZE as f32 + 0.25);
            fine_l1.push(transform_mesh_world(&g, [0.0, oy as f32, oz as f32], 2.0));
        }
    }
    let coarse_l2 = extract_shared_l0_chunk(
        [-128, 0, 0],
        2,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        high_contrast_l0,
        &mut scratch,
    );
    assert_valid_vertices(&coarse_l2, 0.125, CHUNK_EDGE_USIZE as f32 + 0.125);
    let coarse_l2_w = transform_mesh_world(&coarse_l2, [-128.0, 0.0, 0.0], 4.0);
    let mut all_l2_l1 = fine_l1.clone();
    all_l2_l1.push(coarse_l2_w.clone());
    let open_l2_l1 =
        count_all_open_edges_strict(&all_l2_l1, [-20.0, 2.5, 2.5], [20.0, 126.5, 126.5], 1e-3);
    let gap_l2_l1 = max_seam_gap_along_plane(&fine_l1, &coarse_l2_w, 0, 0.5, 2.5, 126.5, 1e-3);
    assert_eq!(
        open_l2_l1, 0,
        "[high_contrast L2<->L1] 跨粗层级 1:2 二分过渡必须严格 0 开放边，got {open_l2_l1}"
    );
    assert!(
        gap_l2_l1 < 1e-3,
        "[high_contrast L2<->L1] 接缝裂缝必须 < 1e-3，got {gap_l2_l1}"
    );
}

#[test]
fn shared_l0_bisect_multi_face_shared_edges_corners_and_full_wrap_are_watertight() {
    // 1. 7 粗围 1 细八叉树多面共享棱/角（覆盖 L1↔L0 与 L2↔L1 两个跨尺度层级）
    let slanted_wave_l0 = |wx: i128, wy: i128, wz: i128| -> NaturalSample {
        let px = wx as f32 + 0.5;
        let py = wy as f32 + 0.5;
        let pz = wz as f32 + 0.5;
        let d = (pz - (1.25 + 0.25 * py + 4.5 * (px * 0.08).sin())) * 0.85;
        natural_from_dist(d, NaturalId(1))
    };

    let mut scratch = SurfaceScratch::default();
    for coarse_level in [1_u8, 2_u8] {
        let fine_level = coarse_level - 1;
        let coarse_step = 1_i128 << coarse_level;
        let fine_step = 1_i128 << fine_level;
        let coarse_span = 32 * coarse_step;
        let fine_span = 32 * fine_step;
        let mut all_meshes: Vec<WorldMesh> = Vec::new();

        // (+X,+Y,+Z) 象限 8 个细块
        for cz in [0_i128, fine_span] {
            for cy in [0_i128, fine_span] {
                for cx in [0_i128, fine_span] {
                    let g = extract_shared_l0_chunk(
                        [cx, cy, cz],
                        fine_level,
                        TransitionSpec::NONE,
                        slanted_wave_l0,
                        &mut scratch,
                    );
                    all_meshes.push(transform_mesh_world(
                        &g,
                        [cx as f32, cy as f32, cz as f32],
                        fine_step as f32,
                    ));
                }
            }
        }

        // 其余 7 个粗块象限（共享 3 条正交棱与原点角）
        let coarse_octants: [([i128; 3], u8); 7] = [
            ([-coarse_span, 0, 0], TransitionFace::PosX.bit()),
            ([0, -coarse_span, 0], TransitionFace::PosY.bit()),
            ([0, 0, -coarse_span], TransitionFace::PosZ.bit()),
            ([-coarse_span, -coarse_span, 0], 0),
            ([-coarse_span, 0, -coarse_span], 0),
            ([0, -coarse_span, -coarse_span], 0),
            ([-coarse_span, -coarse_span, -coarse_span], 0),
        ];
        let mask_for = |o: [i128; 3]| -> u8 {
            coarse_octants
                .iter()
                .find(|&&(co, _)| co == o)
                .map_or(0, |&(_, m)| m)
        };
        let dirs = [
            (TransitionFace::NegX, [-coarse_span, 0, 0]),
            (TransitionFace::PosX, [coarse_span, 0, 0]),
            (TransitionFace::NegY, [0, -coarse_span, 0]),
            (TransitionFace::PosY, [0, coarse_span, 0]),
            (TransitionFace::NegZ, [0, 0, -coarse_span]),
            (TransitionFace::PosZ, [0, 0, coarse_span]),
        ];
        for &(origin, faces) in &coarse_octants {
            let mut neighbor_faces = [0_u8; 6];
            for (face, d) in dirs {
                let nb_o = [origin[0] + d[0], origin[1] + d[1], origin[2] + d[2]];
                let in_2x2x2 = [0, -coarse_span].contains(&nb_o[0])
                    && [0, -coarse_span].contains(&nb_o[1])
                    && [0, -coarse_span].contains(&nb_o[2]);
                neighbor_faces[face.index()] = if in_2x2x2 { mask_for(nb_o) } else { faces };
            }
            let g = extract_shared_l0_chunk(
                origin,
                coarse_level,
                TransitionSpec::with_neighbors(faces, neighbor_faces),
                slanted_wave_l0,
                &mut scratch,
            );
            all_meshes.push(transform_mesh_world(
                &g,
                [origin[0] as f32, origin[1] as f32, origin[2] as f32],
                coarse_step as f32,
            ));
        }

        let half_box = (coarse_span / 2) as f32;
        let open = count_all_open_edges_strict(
            &all_meshes,
            [-half_box, -half_box, -half_box],
            [half_box, half_box, half_box],
            1e-3,
        );
        assert_eq!(
            open, 0,
            "[bisect octree L{coarse_level}<->L{fine_level}] 7 粗围 1 细共享棱/角必须 0 开放边，got {open}"
        );
    }

    // 2. 6 面 + 12 外棱全包裹（L2 粗块 [0..128]³ 被 56 个 L1 细块全包裹，椭球横穿全部 6 面与 12 条外棱）
    let ellipsoid_l2 = |wx: i128, wy: i128, wz: i128| -> NaturalSample {
        let dx = wx as f32 + 0.5 - 64.5;
        let dy = wy as f32 + 0.5 - 64.5;
        let dz = wz as f32 + 0.5 - 64.5;
        let d = (dx * dx + 0.96 * dy * dy + 0.98 * dz * dz).sqrt() - 96.0;
        natural_from_dist(d, NaturalId(1))
    };
    let all_faces = 0b0011_1111_u8;
    let center_l2 = extract_shared_l0_chunk(
        [0, 0, 0],
        2,
        TransitionSpec::uniform(all_faces),
        ellipsoid_l2,
        &mut scratch,
    );
    assert!(!center_l2.is_empty());
    let mut wrap_meshes = vec![transform_mesh_world(&center_l2, [0.0, 0.0, 0.0], 4.0)];
    for cz in [-64_i128, 0, 64, 128] {
        for cy in [-64_i128, 0, 64, 128] {
            for cx in [-64_i128, 0, 64, 128] {
                if (0..128).contains(&cx) && (0..128).contains(&cy) && (0..128).contains(&cz) {
                    continue;
                }
                let g = extract_shared_l0_chunk(
                    [cx, cy, cz],
                    1,
                    TransitionSpec::NONE,
                    ellipsoid_l2,
                    &mut scratch,
                );
                wrap_meshes.push(transform_mesh_world(
                    &g,
                    [cx as f32, cy as f32, cz as f32],
                    2.0,
                ));
            }
        }
    }
    let wrap_open = count_all_open_edges_strict(
        &wrap_meshes,
        [-32.0, -32.0, -32.0],
        [160.0, 160.0, 160.0],
        1e-3,
    );
    assert_eq!(
        wrap_open, 0,
        "[bisect L2 6-face+12-edge wrap] 全包裹 6 面 12 棱必须 0 开放边，got {wrap_open}"
    );
}

#[test]
fn shared_l0_bisect_preserves_surface_material_accuracy_and_overlay_parity() {
    // 分层地层场：表层草 (mat=1, depth > -1.2)、次层土 (mat=2, -3.5 < depth <= -1.2)、深层岩 (mat=3, depth <= -3.5)。
    // 地表高度 h = 29.25 + 0.15*x + 2.5*sin(z*0.07)（故意不落在粗格点上，检验 L4 step=16 二分精度与表层草材质）。
    let layered_proc = |wx: i128, wy: i128, wz: i128| -> NaturalSample {
        let px = wx as f32 + 0.5;
        let py = wy as f32 + 0.5;
        let pz = wz as f32 + 0.5;
        let h = 29.25 + 0.15 * px + 2.5 * (pz * 0.07).sin();
        let dist = (py - h) * 0.95;
        let mat = if dist <= -3.5 {
            NaturalId(3)
        } else if dist <= -1.2 {
            NaturalId(2)
        } else {
            NaturalId(1)
        };
        natural_from_dist(dist, mat)
    };

    // 1. L4 (step=16) 粗边二分定位精度与表层材质验收：
    //    粗角点大多深埋岩层 (mat=3)，二分至原生 L0 子边后必须精确落在真实地表并取得表层草 (mat=1)。
    let mut scratch = SurfaceScratch::default();
    let l4_geom = extract_shared_l0_chunk(
        [0, 0, 0],
        4,
        TransitionSpec::NONE,
        layered_proc,
        &mut scratch,
    );
    assert!(!l4_geom.is_empty());
    let mut grass_dom = 0_usize;
    let mut max_surface_err = 0.0_f32;
    for v in &l4_geom.vertices {
        let wx = v.position[0] * 16.0;
        let wy = v.position[1] * 16.0;
        let wz = v.position[2] * 16.0;
        let h = 29.25 + 0.15 * wx + 2.5 * (wz * 0.07).sin();
        max_surface_err = max_surface_err.max((wy - h).abs());
        if v.materials[0] == NaturalId(1) {
            grass_dom += 1;
        }
    }
    assert!(
        max_surface_err < 0.25,
        "L4 异号粗边 1:2 二分定位后交点应贴合真实 L0 等值面 (< 0.25 L0 格)，实测 max_err={max_surface_err}"
    );
    assert!(
        grass_dom * 100 >= l4_geom.vertices.len() * 90,
        "L4 二分交点附近表层材质应以草 (mat=1) 为主，实测 {grass_dom}/{}",
        l4_geom.vertices.len()
    );

    // 2. 未改动 ChunkData 覆写与纯程序化路径在 L1..=L4（含 1:2 过渡面）逐位完全一致
    let chunk_origin = [0_i128, 0, 0];
    let unmodified_chunk = ChunkData::from_fn(|idx| {
        let [lx, ly, lz] = idx.coords().map(i128::from);
        VoxelSample {
            natural: layered_proc(
                chunk_origin[0] + lx,
                chunk_origin[1] + ly,
                chunk_origin[2] + lz,
            ),
            ..VoxelSample::AIR
        }
    });
    let overlay_clean = |wx: i128, wy: i128, wz: i128| -> NaturalSample {
        if (0..32).contains(&wx) && (0..32).contains(&wy) && (0..32).contains(&wz) {
            let local = voxel::LocalPos::new(wx as u8, wy as u8, wz as u8).unwrap();
            return unmodified_chunk.get(local.index()).natural;
        }
        layered_proc(wx, wy, wz)
    };
    for level in 1..=4_u8 {
        let spec = if level <= 2 {
            TransitionSpec::uniform(TransitionFace::PosX.bit())
        } else {
            TransitionSpec::NONE
        };
        let proc_g = extract_shared_l0_chunk([0, 0, 0], level, spec, layered_proc, &mut scratch);
        let ov_g = extract_shared_l0_chunk([0, 0, 0], level, spec, overlay_clean, &mut scratch);
        assert_eq!(
            ov_g.vertices, proc_g.vertices,
            "L{level} 未改动编辑覆写路径顶点必须与纯程序化路径逐位一致"
        );
        assert_eq!(
            ov_g.indices, proc_g.indices,
            "L{level} 未改动编辑覆写路径索引必须与纯程序化路径逐位一致"
        );
    }

    // 3. 真实跨界编辑（在 x=0 交界面附近挖坑 + 堆柱）后，L1↔L0 与 L2↔L1 过渡面仍严格 0 开放边
    let mut edited_chunks: BTreeMap<[i128; 3], ChunkData> = BTreeMap::new();
    for cx in [-1_i128, 0] {
        for cy in [0_i128, 1] {
            for cz in [0_i128, 1] {
                let ox = cx * 32;
                let oy = cy * 32;
                let oz = cz * 32;
                let chunk = ChunkData::from_fn(|idx| {
                    let [lx, ly, lz] = idx.coords().map(i128::from);
                    let wx = ox + lx;
                    let wy = oy + ly;
                    let wz = oz + lz;
                    let mut nat = layered_proc(wx, wy, wz);
                    // 跨 x=0 交界面的 r=3.5 球形挖坑
                    let dx = (wx as f32 + 0.5) - 0.5;
                    let dy = (wy as f32 + 0.5) - 29.5;
                    let dz = (wz as f32 + 0.5) - 20.5;
                    if dx * dx + dy * dy + dz * dz <= 3.5 * 3.5 {
                        nat = NaturalSample::AIR;
                    }
                    // 跨 x=0 交界面的 2×8×2 实心岩柱（覆盖奇数与偶数格点）
                    if (-1..=0).contains(&wx) && (26..=33).contains(&wy) && (36..=37).contains(&wz)
                    {
                        nat = NaturalSample::saturated(NaturalId(3));
                    }
                    VoxelSample {
                        natural: nat,
                        ..VoxelSample::AIR
                    }
                });
                edited_chunks.insert([cx, cy, cz], chunk);
            }
        }
    }
    let edited_sample = |wx: i128, wy: i128, wz: i128| -> NaturalSample {
        let cc = [wx.div_euclid(32), wy.div_euclid(32), wz.div_euclid(32)];
        if let Some(chunk) = edited_chunks.get(&cc) {
            let lx = wx.rem_euclid(32) as u8;
            let ly = wy.rem_euclid(32) as u8;
            let lz = wz.rem_euclid(32) as u8;
            let local = voxel::LocalPos::new(lx, ly, lz).unwrap();
            return chunk.get(local.index()).natural;
        }
        layered_proc(wx, wy, wz)
    };

    let mut fine_l0 = Vec::new();
    for oz in [0_i128, 32] {
        for oy in [0_i128, 32] {
            let g = extract_shared_l0_chunk(
                [0, oy, oz],
                0,
                TransitionSpec::NONE,
                edited_sample,
                &mut scratch,
            );
            fine_l0.push(transform_mesh_world(&g, [0.0, oy as f32, oz as f32], 1.0));
        }
    }
    let coarse_l1 = extract_shared_l0_chunk(
        [-64, 0, 0],
        1,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        edited_sample,
        &mut scratch,
    );
    let mut edited_all = fine_l0;
    edited_all.push(transform_mesh_world(&coarse_l1, [-64.0, 0.0, 0.0], 2.0));
    let edited_open =
        count_all_open_edges_strict(&edited_all, [-10.0, 1.5, 1.5], [10.0, 63.5, 63.5], 1e-3);
    assert_eq!(
        edited_open, 0,
        "[edited overlay L1<->L0] 跨界编辑后 1:2 过渡面必须保持严格 0 开放边，got {edited_open}"
    );

    let mut fine_l1 = Vec::new();
    for oz in [0_i128, 64] {
        for oy in [0_i128, 64] {
            let g = extract_shared_l0_chunk(
                [0, oy, oz],
                1,
                TransitionSpec::NONE,
                edited_sample,
                &mut scratch,
            );
            fine_l1.push(transform_mesh_world(&g, [0.0, oy as f32, oz as f32], 2.0));
        }
    }
    let coarse_l2 = extract_shared_l0_chunk(
        [-128, 0, 0],
        2,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        edited_sample,
        &mut scratch,
    );
    let mut edited_l2_all = fine_l1;
    edited_l2_all.push(transform_mesh_world(&coarse_l2, [-128.0, 0.0, 0.0], 4.0));
    let edited_l2_open = count_all_open_edges_strict(
        &edited_l2_all,
        [-20.0, 2.5, 2.5],
        [20.0, 126.5, 126.5],
        1e-3,
    );
    assert_eq!(
        edited_l2_open, 0,
        "[edited overlay L2<->L1] 跨界编辑后 L2↔L1 过渡面必须保持严格 0 开放边，got {edited_l2_open}"
    );
}

#[test]
fn shared_l0_bisect_l4_l3_cross_origin_matches_seam_bit_exact() {
    // 回归反例：L4 原点 (-512, -512, 0) PosX 接 L3 (0, -256, 0)，密度仅随 y 变化：
    // y < -8 为 0、-8 为 127、-7 为 214、其上 255；两侧对原生子边 y=-8->-7 二分后，
    // 经固定二进位量化必须在跨块原点偏移变换后算出逐比特一致的世界坐标且 0 开放边。
    let rock = NonZeroU16::new(1).unwrap();
    let step_plane_l0 = move |_wx: i128, wy: i128, _wz: i128| -> NaturalSample {
        let d = if wy < -8 {
            0_u8
        } else if wy == -8 {
            127_u8
        } else if wy == -7 {
            214_u8
        } else {
            255_u8
        };
        NaturalSample::from_density(d, rock)
    };

    let mut scratch = SurfaceScratch::default();
    let coarse_l4 = extract_shared_l0_chunk(
        [-512, -512, 0],
        4,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        step_plane_l0,
        &mut scratch,
    );
    assert_valid_vertices(&coarse_l4, 0.03125, CHUNK_EDGE_USIZE as f32 + 0.03125);
    assert!(!coarse_l4.indices.is_empty(), "L4 块应生成非空地表网格");
    let coarse_l4_w = transform_mesh_world(&coarse_l4, [-512.0, -512.0, 0.0], 16.0);

    let mut fine_l3 = Vec::new();
    for oz in [0_i128, 256] {
        for oy in [-512_i128, -256] {
            let g = extract_shared_l0_chunk(
                [0, oy, oz],
                3,
                TransitionSpec::NONE,
                step_plane_l0,
                &mut scratch,
            );
            assert_valid_vertices(&g, 0.0625, CHUNK_EDGE_USIZE as f32 + 0.0625);
            fine_l3.push(transform_mesh_world(&g, [0.0, oy as f32, oz as f32], 8.0));
        }
    }

    // 核验接缝平面 x = 0.5 上，L4 过渡面细边与 L3 (0, -256, 0) 常规边算出的世界 y 坐标逐比特一致。
    let l4_seam_ys: Vec<f32> = coarse_l4_w
        .0
        .iter()
        .filter(|p| (p[0] - 0.5).abs() < 1e-4 && p[2] >= 8.5 && p[2] <= 248.5)
        .map(|p| p[1])
        .collect();
    let l3_seam_ys: Vec<f32> = fine_l3
        .iter()
        .flat_map(|m| m.0.iter())
        .filter(|p| (p[0] - 0.5).abs() < 1e-4 && p[2] >= 8.5 && p[2] <= 248.5)
        .map(|p| p[1])
        .collect();
    assert!(!l4_seam_ys.is_empty(), "L4 接缝面应存在交点");
    assert!(!l3_seam_ys.is_empty(), "L3 接缝面应存在交点");
    let expected_y_bits = l3_seam_ys[0].to_bits();
    assert!(
        l4_seam_ys.iter().all(|y| y.to_bits() == expected_y_bits),
        "L4 与 L3 接缝交点世界 y 必须逐比特一致：l3={:?}, l4={:?}",
        l3_seam_ys[0],
        l4_seam_ys[0]
    );

    let mut all = fine_l3.clone();
    all.push(coarse_l4_w.clone());
    let open = count_all_open_edges_strict(&all, [-40.0, -500.0, 16.5], [40.0, -1.0, 496.5], 1e-3);
    assert_eq!(
        open, 0,
        "[L4<->L3 cross-origin] 接缝必须严格 0 开放边，got {open}"
    );
    let (gap, sampled_edges) = max_seam_gap_along_plane_uv(
        &fine_l3,
        &coarse_l4_w,
        0,
        0.5,
        -500.0,
        -1.0,
        16.5,
        496.5,
        1e-3,
    );
    assert!(
        sampled_edges > 0,
        "[L4<->L3 cross-origin] 接缝裂缝检查必须命中非空净接缝边样本"
    );
    assert!(
        gap < 1e-6,
        "[L4<->L3 cross-origin] 接缝间隙应为 0（无跨块舍入偏差），got {gap} (sampled_edges={sampled_edges})"
    );
}

#[test]
fn shared_l0_bisect_thin_solid_layer_normal_matches_outward_winding() {
    // 回归反例 1：1 体素厚薄实体层 L1 平面 d(y=-1, 0, 1, 2) = (191, 127, 160, 224)，其余为 255。
    // 粗边 y=0->2 二分至原生子边 y=0->1（实心 127 -> 空气 160，朝向 +Y），
    // 即使 y=0 的 6 邻域中心差分 d(1)-d(-1) = 160 - 191 < 0，顶点法线仍须严格朝向 +Y 并与三角形绕序一致。
    let rock = NonZeroU16::new(1).unwrap();
    let thin_plane_l0 = move |_wx: i128, wy: i128, _wz: i128| -> NaturalSample {
        let d = match wy {
            -1 => 191_u8,
            0 => 127_u8,
            1 => 160_u8,
            2 => 224_u8,
            _ => 255_u8,
        };
        NaturalSample::from_density(d, rock)
    };

    let mut scratch = SurfaceScratch::default();
    let geom = extract_shared_l0_chunk(
        [0, 0, 0],
        1,
        TransitionSpec::NONE,
        thin_plane_l0,
        &mut scratch,
    );
    assert_valid_vertices(&geom, 0.25, CHUNK_EDGE_USIZE as f32 + 0.25);
    assert!(
        !geom.indices.is_empty(),
        "L1 薄实体层 y=0..2 必须产出非空顶面网格"
    );
    for (vi, v) in geom.vertices.iter().enumerate() {
        assert!(
            v.normal[1] > 0.99,
            "薄实体层顶面顶点 {vi} 法线必须朝向 +Y，got {:?}",
            v.normal
        );
    }
    for tri in geom.indices.chunks_exact(3) {
        let p0 = geom.vertices[tri[0] as usize].position;
        let p1 = geom.vertices[tri[1] as usize].position;
        let p2 = geom.vertices[tri[2] as usize].position;
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let fnrm = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        assert!(
            fnrm[1] > 0.0,
            "薄实体层顶面三角形绕序应朝 +Y，got face_normal={fnrm:?}"
        );
        for &vid in tri {
            let vn = geom.vertices[vid as usize].normal;
            let dot = vn[0] * fnrm[0] + vn[1] * fnrm[1] + vn[2] * fnrm[2];
            assert!(
                dot > 0.0,
                "薄实体层顶点 {vid} 法线 {vn:?} 与三角形面法线 {fnrm:?} 必须严格同向 (dot={dot})"
            );
        }
    }

    // 回归反例 2：带 X 方向切向密度斜率的连续 1 体素厚薄实体层（y=0 为实心、y=-1 与 y=1 均为空气），
    // 验证轴向反侧跨界被原生子边单侧差分修正后，顶面法线与三角绕序严格同向且同时保留非零切向分量。
    let sloped_thin_l0 = move |wx: i128, wy: i128, _wz: i128| -> NaturalSample {
        let ramp = (wx.clamp(0, 64) as u8) / 2;
        let d = match wy {
            -1 => 200_u8,
            0 => 90_u8.saturating_add(ramp).min(126),
            1 => 150_u8.saturating_add(ramp / 2),
            2 => 224_u8,
            _ => 255_u8,
        };
        NaturalSample::from_density(d, rock)
    };
    let sloped = extract_shared_l0_chunk(
        [0, 0, 0],
        1,
        TransitionSpec::NONE,
        sloped_thin_l0,
        &mut scratch,
    );
    assert_valid_vertices(&sloped, 0.25, CHUNK_EDGE_USIZE as f32 + 0.25);
    assert!(
        !sloped.indices.is_empty(),
        "带切向梯度的薄实体层应生成非空网格"
    );
    assert!(
        sloped.vertices.iter().any(|v| v.normal[0].abs() > 1e-2),
        "修正轴向分量后应保留非零切向梯度分量"
    );
    for (vi, v) in sloped.vertices.iter().enumerate() {
        assert!(
            v.normal[1] > 0.5,
            "带切向梯度的薄实体层顶面顶点 {vi} 法线必须朝向 +Y，got {:?}",
            v.normal
        );
    }
    for tri in sloped.indices.chunks_exact(3) {
        let p0 = sloped.vertices[tri[0] as usize].position;
        let p1 = sloped.vertices[tri[1] as usize].position;
        let p2 = sloped.vertices[tri[2] as usize].position;
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let fnrm = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for &vid in tri {
            let vn = sloped.vertices[vid as usize].normal;
            let dot = vn[0] * fnrm[0] + vn[1] * fnrm[1] + vn[2] * fnrm[2];
            assert!(
                dot > 0.0,
                "带切向梯度的薄实体层顶点 {vid} 法线 {vn:?} 与三角形面法线 {fnrm:?} 必须同向 (dot={dot})"
            );
        }
    }
}
