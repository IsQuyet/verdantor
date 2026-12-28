//! `worldgen`（零构网、零内容包依赖）与 `ContentRegistry` / `mesher` / `LodContentBounds` 之间的薄适配桥。

use content::ContentRegistry;
use mesher::{SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec};
use voxel::{LodCoord, NaturalId};
use worldgen::{
    LodHaloFill, ProceduralL0Sampler, TerrainConfig, TerrainGenerator, TerrainPalette,
    WorldgenScratch,
};

use crate::lod_tree::LodContentBounds;

const _: () = assert!(worldgen::FIELD_HALO == mesher::HALO);
const _: () = assert!(worldgen::FIELD_EDGE == mesher::FIELD_EDGE);
const _: () = assert!(worldgen::FIELD_EDGE2 == mesher::FIELD_EDGE2);

/// 初始化期从只读 [`ContentRegistry`] 解析地形所需的 4 种基础自然材质。
pub fn terrain_palette_from_registry(registry: &ContentRegistry) -> Result<TerrainPalette, String> {
    let resolve = |name: &str| -> Result<NaturalId, String> {
        registry
            .natural_id_by_name(name)
            .filter(|id| id.0 != 0)
            .ok_or_else(|| format!("内容包缺少地形必需自然材质 '{name}'"))
    };
    Ok(TerrainPalette {
        grass: resolve("core:grass")?,
        soil: resolve("core:soil")?,
        rock: resolve("core:rock")?,
        sand: resolve("core:sand")?,
    })
}

/// 从指定 [`ContentRegistry`] 一次性解析地形材质调色板并构造 [`TerrainGenerator`]。
pub fn terrain_generator_from_registry(
    config: TerrainConfig,
    registry: &ContentRegistry,
) -> Result<TerrainGenerator, String> {
    let palette = terrain_palette_from_registry(registry)?;
    TerrainGenerator::with_palette(config, palette)
}

/// 返回当前程序化地形生成器的 3D 每轴内容边界（水平 X/Z 无界，垂直 Y 收缩到解析非均匀带）。
#[must_use]
pub fn terrain_content_bounds(generator: &TerrainGenerator) -> LodContentBounds {
    let (min_y, max_y) = generator.non_uniform_y_bounds_m();
    LodContentBounds::y_band(min_y, max_y)
}

/// 按 LOD 步长直接填充 `SurfaceScratch` 的 36³ 有效 L0 密度与材料边带（纯天空/深岩 O(1) 早退，零 `ChunkData` 分配）。
pub fn fill_lod_halo(
    generator: &TerrainGenerator,
    lod: LodCoord,
    scratch: &mut WorldgenScratch,
    surf_scratch: &mut SurfaceScratch,
) -> bool {
    let (densities, materials) = surf_scratch.halo_buffers_mut();
    !matches!(
        generator
            .fill_lod_halo_into(lod, scratch, densities, materials, false, false)
            .0,
        LodHaloFill::EmptyNoBuffers | LodHaloFill::EmptyWithBuffers(_)
    )
}

/// 始终将 36³ 密度与材料边带填充为确定性程序化有效 L0 基线（供稀疏脏块覆写）。
pub(crate) fn fill_lod_halo_full(
    generator: &TerrainGenerator,
    lod: LodCoord,
    scratch: &mut WorldgenScratch,
    surf_scratch: &mut SurfaceScratch,
) {
    let (densities, materials) = surf_scratch.halo_buffers_mut();
    let _ = generator.fill_lod_halo_into(lod, scratch, densities, materials, true, false);
}

/// 生成指定 LOD 区块的自然曲面网格（共享有效 L0 符号 + 异号粗边 1:2 二分定位）。
///
/// 对完整埋藏于程序化地表高程带以下的未编辑地下粗块（`EnclosedUnderground`），将 `enclosed_underground` 置 `true`，
/// 使其与 L0 零天光块统一走物理完备的零天光免阴影投射路径。
pub fn generate_lod_mesh_into(
    generator: &TerrainGenerator,
    lod: LodCoord,
    gen_scratch: &mut WorldgenScratch,
    surf_scratch: &mut SurfaceScratch,
    spec: TransitionSpec,
    out: &mut SurfaceGeometry,
) {
    out.vertices.clear();
    out.indices.clear();
    out.enclosed_underground = false;
    let Some([ox, oy, oz]) = lod.origin_voxel() else {
        return;
    };
    let origin_l0 = [i128::from(ox), i128::from(oy), i128::from(oz)];
    let has_transitions = lod.level > 0 && spec.faces != 0;

    let (fill, cave_meta) = {
        let (densities, materials) = surf_scratch.halo_buffers_mut();
        generator.fill_lod_halo_into(
            lod,
            gen_scratch,
            densities,
            materials,
            false,
            has_transitions,
        )
    };
    let mut sampler = ProceduralL0Sampler::with_cave_cache(generator, gen_scratch, cave_meta);

    let fill_slabs = |surf: &mut SurfaceScratch, sampler: &mut ProceduralL0Sampler<'_>| {
        if has_transitions {
            let fine_level = lod.level - 1;
            let fine_step = 1_i128 << fine_level;
            for face in TransitionFace::ALL {
                if (spec.faces & face.bit()) != 0 {
                    surf.fill_transition_slab_shared_l0(face, fine_level, |dx, dy, dz| {
                        let wx = origin_l0[0] + i128::from(dx) * fine_step;
                        let wy = origin_l0[1] + i128::from(dy) * fine_step;
                        let wz = origin_l0[2] + i128::from(dz) * fine_step;
                        sampler.sample_natural(wx, wy, wz)
                    });
                }
            }
        }
    };

    match fill {
        LodHaloFill::EmptyNoBuffers => {}
        LodHaloFill::EmptyWithBuffers(coarse_side_is_air) => {
            if has_transitions {
                fill_slabs(surf_scratch, &mut sampler);
                if surf_scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air) {
                    surf_scratch.extract_mc_transvoxel_bisected(
                        lod.level,
                        origin_l0,
                        spec,
                        |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                        out,
                    );
                }
            }
        }
        LodHaloFill::SunlitSurface => {
            fill_slabs(surf_scratch, &mut sampler);
            surf_scratch.extract_mc_transvoxel_bisected(
                lod.level,
                origin_l0,
                spec,
                |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                out,
            );
        }
        LodHaloFill::EnclosedUnderground => {
            fill_slabs(surf_scratch, &mut sampler);
            surf_scratch.extract_mc_transvoxel_bisected(
                lod.level,
                origin_l0,
                spec,
                |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                out,
            );
            out.enclosed_underground = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use mesher::{FIELD_EDGE, SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec};
    use voxel::{CHUNK_SIZE_METERS, ChunkCoord, LocalPos, LodCoord, NaturalId, VOXEL_SIZE_METERS};

    use super::*;
    use crate::lod_tree::{LodContentBounds, LodQuality, LodTree, LodViewParams};

    #[test]
    fn core_default_palette_matches_builtin_content_registry() {
        let from_reg = terrain_palette_from_registry(ContentRegistry::builtin_core())
            .expect("内置官方 core 内容包必包含地形基础自然材质");
        assert_eq!(from_reg, TerrainPalette::CORE_DEFAULT);
    }

    #[test]
    fn content_bounds_and_high_base_height_lod_tree_keep_surface_roots() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let (min_band_m, max_band_m) = generator.non_uniform_y_bounds_m();
        assert_eq!(
            terrain_content_bounds(&generator),
            LodContentBounds::y_band(min_band_m, max_band_m)
        );

        let flat_high_gen = TerrainGenerator::new(TerrainConfig {
            seed: 42,
            base_height: 100_663_296,
            sea_level: 0,
            relief: 0.0,
            caves: false,
        });
        let exact_surface_m = 100_663_296.0_f64 * f64::from(VOXEL_SIZE_METERS);
        let mut tree = LodTree::default();
        let cam_y = exact_surface_m as f32 + 8.0;
        let view = LodViewParams {
            camera_pos: [8.0, cam_y, 8.0],
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 2,
            viewport_height_px: 720.0,
            fov_y_rad: 45.0_f32.to_radians(),
        };
        let _ = tree.update(
            view,
            terrain_content_bounds(&flat_high_gen),
            |node, _, _| flat_high_gen.classify_lod_node(node),
        );
        assert!(
            !tree.desired().is_empty(),
            "大 base_height 平地配置下 LodTree 必须保留地表根节点，不得因 bounds 坍缩为空而漏根"
        );
    }

    #[test]
    fn lod_halo_folds_sky_and_filters_caves_across_levels() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gen_scratch = WorldgenScratch::default();
        let mut surf_scratch = SurfaceScratch::default();

        // L1..L4 天空与深岩 O(1) 早退，不触发 SurfaceScratch 分配。
        for level in 1..=4 {
            assert!(!fill_lod_halo(
                &generator,
                LodCoord::new(level, ChunkCoord::new(0, 4, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
            ));
            assert!(!fill_lod_halo(
                &generator,
                LodCoord::new(level, ChunkCoord::new(0, -6, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
            ));
        }

        // L2 粗尺度自然保留大洞穴几何，深层地下 L2 洞穴块标记 enclosed_underground=true。
        let no_caves = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let mut geom = SurfaceGeometry::default();
        let mut geom_no_caves = SurfaceGeometry::default();
        let mut found_l2_cave = false;
        for cy in -1..=0 {
            for cz in -2..=2 {
                for cx in -2..=2 {
                    let coord = LodCoord::new(2, ChunkCoord::new(cx, cy, cz));
                    generate_lod_mesh_into(
                        &generator,
                        coord,
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom,
                    );
                    generate_lod_mesh_into(
                        &no_caves,
                        coord,
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom_no_caves,
                    );
                    if geom != geom_no_caves {
                        found_l2_cave = true;
                    }
                }
            }
        }
        assert!(
            found_l2_cave,
            "L2 粗尺度必须自然保留经过统一滤波的大洞穴几何，不再与 caves=false 完全等同"
        );

        let plateau_gen = TerrainGenerator::new(TerrainConfig {
            base_height: 180,
            ..TerrainConfig::default()
        });
        let mut found_dark_l2 = false;
        'search_l2: for cz in -2..=2 {
            for cx in -2..=2 {
                generate_lod_mesh_into(
                    &plateau_gen,
                    LodCoord::new(2, ChunkCoord::new(cx, 0, cz)),
                    &mut gen_scratch,
                    &mut surf_scratch,
                    TransitionSpec::NONE,
                    &mut geom,
                );
                if !geom.is_empty() {
                    assert!(
                        geom.enclosed_underground,
                        "完全埋藏于地表以下的 L2 深层洞穴块 ({cx},0,{cz}) 必须标记 enclosed_underground"
                    );
                    found_dark_l2 = true;
                    break 'search_l2;
                }
            }
        }
        assert!(
            found_dark_l2,
            "高原地表之下的 L2 深层洞穴块应产出非空洞穴几何并标记 enclosed_underground"
        );

        // L0..L4 地表块均能直接生成有效网格，且地表块顶点保留天光。
        for level in 0..=4 {
            generate_lod_mesh_into(
                &generator,
                LodCoord::new(level, ChunkCoord::new(0, 0, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
                TransitionSpec::NONE,
                &mut geom,
            );
            assert!(!geom.is_empty(), "L{level} 地表块应产出非空自然曲面");
            assert!(
                !geom.enclosed_underground,
                "L{level} 地表块不应标记为地下封闭零天光块"
            );
        }

        // 完整埋藏于地表以下的未编辑 L1 洞穴块应标记 enclosed_underground=true。
        let mut found_dark_l1 = false;
        'search: for cy in -4..=-2 {
            for cz in -3..=3 {
                for cx in -3..=3 {
                    generate_lod_mesh_into(
                        &generator,
                        LodCoord::new(1, ChunkCoord::new(cx, cy, cz)),
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom,
                    );
                    if !geom.is_empty() {
                        assert!(
                            geom.enclosed_underground,
                            "深层地下封闭 L1 洞穴块 ({cx},{cy},{cz}) 必须标记 enclosed_underground"
                        );
                        found_dark_l1 = true;
                        break 'search;
                    }
                }
            }
        }
        assert!(
            found_dark_l1,
            "应能定位至少一个非空深层地下 L1 洞穴块用于回归验证"
        );

        // 验证 fill_lod_halo_full 在 L1..=L4 均与 sample_l0_voxel 逐格位级一致。
        let mut cached_sampler = ProceduralL0Sampler::new(&generator);
        for level in 1..=4_u8 {
            let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
            let origin = lod.origin_voxel().unwrap();
            let step = 1_i64 << level;
            fill_lod_halo_full(&generator, lod, &mut gen_scratch, &mut surf_scratch);
            let (densities, materials) = surf_scratch.halo_buffers_mut();
            for fz in [2_usize, 10, 20, 33] {
                for fy in [2_usize, 10, 20, 33] {
                    for fx in [2_usize, 10, 20, 33] {
                        let idx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                        let halo = mesher::HALO as i64;
                        let wx = origin[0] + (fx as i64 - halo) * step;
                        let wy = origin[1] + (fy as i64 - halo) * step;
                        let wz = origin[2] + (fz as i64 - halo) * step;
                        let sampled = generator.sample_l0_voxel(wx, wy, wz).natural;
                        let cached = cached_sampler.sample_natural(
                            i128::from(wx),
                            i128::from(wy),
                            i128::from(wz),
                        );
                        assert_eq!(cached, sampled);
                        assert_eq!(sampled.density(), densities[idx]);
                        let expected_mat = if sampled.is_inside() {
                            sampled.material()
                        } else {
                            NaturalId(0)
                        };
                        assert_eq!(expected_mat, materials[idx]);
                    }
                }
            }
        }
    }

    #[test]
    fn procedural_l1_transition_slab_aligns_bit_exact_with_l0_boundary() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let l1 = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
        let mut l1_geom = SurfaceGeometry::default();
        generate_lod_mesh_into(
            &generator,
            l1,
            &mut gs,
            &mut ss,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut l1_geom,
        );
        assert!(!l1_geom.is_empty());

        let (slab_d, slab_m) = ss.transition_slab_mut(TransitionFace::PosX);
        let l0_chunk = generator.generate_chunk_with(ChunkCoord::new(0, 0, 0), &mut gs);
        for z in 0..32_usize {
            for y in 0..32_usize {
                let expected = l0_chunk
                    .get(LocalPos::new(0, y as u8, z as u8).unwrap().index())
                    .natural;
                let s_idx = mesher::transition_slab_index(z + 2, y + 2, 1);
                assert_eq!(
                    slab_d[s_idx],
                    expected.density(),
                    "L1 TransitionSlab (0,{y},{z}) 密度必须与 L0 块逐位一致"
                );
                let expected_mat = if expected.is_inside() {
                    expected.material()
                } else {
                    NaturalId(0)
                };
                assert_eq!(
                    slab_m[s_idx], expected_mat,
                    "L1 TransitionSlab (0,{y},{z}) 材质必须与 L0 块逐位一致"
                );
            }
        }
    }

    #[test]
    fn extreme_base_height_lod_mesh_never_panics_out_of_bounds() {
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: 100_663_296,
            relief: 0.0,
            caves: true,
            ..TerrainConfig::default()
        });
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let mut geom = SurfaceGeometry::default();
        generate_lod_mesh_into(
            &generator,
            LodCoord::new(1, ChunkCoord::new(0, 1_572_863, 0)),
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut geom,
        );
        let _ = generator.sample_l0_voxel(-5, 100_663_288, 64);
    }

    #[test]
    fn procedural_l0_to_l4_transition_seams_are_watertight() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();

        let quant = |p: [f32; 3]| -> [i64; 3] {
            [
                (f64::from(p[0]) * 1000.0).round() as i64,
                (f64::from(p[1]) * 1000.0).round() as i64,
                (f64::from(p[2]) * 1000.0).round() as i64,
            ]
        };
        for fine_level in 0..4_u8 {
            let coarse_level = fine_level + 1;
            let coarse_size_m = CHUNK_SIZE_METERS * (1_u32 << coarse_level) as f32;
            let margin_m = (1_u32 << coarse_level) as f32 * 1.5;
            let mut meshes: Vec<(LodCoord, SurfaceGeometry)> = Vec::new();

            for cy in -1..=0_i64 {
                let coarse = LodCoord::new(coarse_level, ChunkCoord::new(0, cy, 0));
                let mut g_coarse = SurfaceGeometry::default();
                generate_lod_mesh_into(
                    &generator,
                    coarse,
                    &mut gs,
                    &mut ss,
                    TransitionSpec::uniform(TransitionFace::NegX.bit()),
                    &mut g_coarse,
                );
                meshes.push((coarse, g_coarse));
            }
            for fy in -2..2_i64 {
                for fz in 0..2_i64 {
                    let fine = LodCoord::new(fine_level, ChunkCoord::new(-1, fy, fz));
                    let mut g_fine = SurfaceGeometry::default();
                    generate_lod_mesh_into(
                        &generator,
                        fine,
                        &mut gs,
                        &mut ss,
                        TransitionSpec::NONE,
                        &mut g_fine,
                    );
                    meshes.push((fine, g_fine));
                }
            }

            let mut edge_counts: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
            for (lod, geom) in &meshes {
                let orig = lod.origin_voxel().unwrap();
                let step_m = lod.step() as f32 * 0.5;
                let origin_m = [
                    orig[0] as f32 * 0.5,
                    orig[1] as f32 * 0.5,
                    orig[2] as f32 * 0.5,
                ];
                let world_p = |v: [f32; 3]| -> [f32; 3] {
                    [
                        origin_m[0] + v[0] * step_m,
                        origin_m[1] + v[1] * step_m,
                        origin_m[2] + v[2] * step_m,
                    ]
                };
                for tri in geom.indices.chunks_exact(3) {
                    let pts = [
                        world_p(geom.vertices[tri[0] as usize].position),
                        world_p(geom.vertices[tri[1] as usize].position),
                        world_p(geom.vertices[tri[2] as usize].position),
                    ];
                    let qs = [quant(pts[0]), quant(pts[1]), quant(pts[2])];
                    for &(i, j) in &[(0, 1), (1, 2), (2, 0)] {
                        if qs[i] == qs[j] {
                            continue;
                        }
                        let key = if qs[i] < qs[j] {
                            (qs[i], qs[j])
                        } else {
                            (qs[j], qs[i])
                        };
                        *edge_counts.entry(key).or_insert(0) += 1;
                    }
                }
            }

            let y_lo = -f64::from(coarse_size_m) + f64::from(margin_m);
            let y_hi = f64::from(coarse_size_m) - f64::from(margin_m);
            let z_lo = f64::from(margin_m);
            let z_hi = f64::from(coarse_size_m) - f64::from(margin_m);

            let mut seam_edges = 0_usize;
            let mut open_seam_edges = 0_usize;
            for (&(a, b), &cnt) in &edge_counts {
                let mx = (a[0] + b[0]) as f64 * 0.0005;
                let my = (a[1] + b[1]) as f64 * 0.0005;
                let mz = (a[2] + b[2]) as f64 * 0.0005;
                if (mx - 0.25).abs() < 0.05 && my > y_lo && my < y_hi && mz > z_lo && mz < z_hi {
                    seam_edges += 1;
                    if cnt == 1 {
                        open_seam_edges += 1;
                    }
                }
            }
            assert!(
                seam_edges > 0,
                "L{fine_level}↔L{coarse_level} 共享面 x=0.25m 内部必须命中真实接缝边样本"
            );
            assert_eq!(
                open_seam_edges, 0,
                "完整地形场下 L{fine_level}↔L{coarse_level} 过渡接缝（seam_edges={seam_edges}）必须严格水密（0 open edges）"
            );
        }
    }
}
