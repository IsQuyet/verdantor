use mesher::{FIELD_EDGE, SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec};
use voxel::{CHUNK_EDGE, ChunkCoord, ChunkIndex};

use super::{
    noise::{fade, fade_deriv},
    *,
};
use crate::{
    lod::LodCoord,
    lod_tree::{LodContentBounds, RegionClass},
};

#[test]
fn generator_is_deterministic_and_folds_uniform_sky_and_rock() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let surface_a = generator.generate_chunk(ChunkCoord::new(1, 0, -2));
    let surface_b = generator.generate_chunk(ChunkCoord::new(1, 0, -2));
    for idx in ChunkIndex::all() {
        assert_eq!(surface_a.get(idx), surface_b.get(idx));
    }

    let sky = generator.generate_chunk(ChunkCoord::new(0, 4, 0));
    assert_eq!(sky.uniform_value(), Some(VoxelSample::AIR));
    assert_eq!(sky.memory_usage().heap_bytes, 0);

    let rock = generator.generate_chunk(ChunkCoord::new(0, -6, 0));
    assert_eq!(rock.uniform_value(), Some(generator.rock_sample()));
    assert_eq!(rock.memory_usage().heap_bytes, 0);
}

#[test]
fn surface_contains_multiple_materials_and_handles_far_coords() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut seen = [false; 5];
    for cz in -2..=2 {
        for cx in -2..=2 {
            let chunk = generator.generate_chunk(ChunkCoord::new(cx, 0, cz));
            for idx in ChunkIndex::all() {
                let mat = chunk.get(idx).natural.material().0 as usize;
                if mat < seen.len() {
                    seen[mat] = true;
                }
            }
        }
    }
    assert!(seen[1..=4].iter().all(|&present| present));

    let far = generator.generate_chunk(ChunkCoord::new(3_000_000, 0, -3_000_000));
    assert!(far.memory_usage().total_bytes() > 0);
}

#[test]
fn lod_halo_folds_sky_and_filters_caves_across_levels() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut gen_scratch = WorldgenScratch::default();
    let mut surf_scratch = SurfaceScratch::default();

    // L1..L4 天空与深岩 O(1) 早退，不触发 SurfaceScratch 分配。
    for level in 1..=4 {
        assert!(!generator.fill_lod_halo(
            LodCoord::new(level, ChunkCoord::new(0, 4, 0)),
            &mut gen_scratch,
            &mut surf_scratch,
        ));
        assert!(!generator.fill_lod_halo(
            LodCoord::new(level, ChunkCoord::new(0, -6, 0)),
            &mut gen_scratch,
            &mut surf_scratch,
        ));
    }
    assert_eq!(surf_scratch.memory_bytes(), 0);

    // 移除 L3（按层关洞）后：L2 不再强制关闭洞穴，大洞穴在粗尺度直接共享有效 L0 符号自然保留，
    // 同时完整埋藏于地表以下的深层 L2 洞穴块仍标记 enclosed_underground=true。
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
                generator.generate_lod_mesh_into(
                    coord,
                    &mut gen_scratch,
                    &mut surf_scratch,
                    TransitionSpec::NONE,
                    &mut geom,
                );
                no_caves.generate_lod_mesh_into(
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
        "移除 L3 后，L2 粗尺度必须自然保留经过统一滤波的大洞穴几何，不再与 caves=false 完全等同"
    );
    // 高海拔高原场景（地表约 y=180 体素，L2 cy=0 覆盖 y∈[0,128) 完全位于地表之下）验证深层 L2 洞穴块标记 enclosed_underground。
    let plateau_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 180,
        ..TerrainConfig::default()
    });
    let mut found_dark_l2 = false;
    'search_l2: for cz in -2..=2 {
        for cx in -2..=2 {
            plateau_gen.generate_lod_mesh_into(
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
        "移除 L3 后，高原地表之下的 L2 深层洞穴块应产出非空洞穴几何并标记 enclosed_underground"
    );

    // L0..L4 地表块均能直接生成有效网格，且地表块顶点保留天光。
    for level in 0..=4 {
        generator.generate_lod_mesh_into(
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

    // 完整埋藏于地表以下的未编辑 L1 洞穴块应标记 enclosed_underground=true（用于物理免阴影投射）。
    let mut found_dark_l1 = false;
    'search: for cy in -4..=-2 {
        for cz in -3..=3 {
            for cx in -3..=3 {
                generator.generate_lod_mesh_into(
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

    // 验证 fill_lod_halo_full(level) 在 L1..=L4 均与 sample_l0_voxel 共享逐格位级一致的有效 L0 样本，
    // 保证跨层级共享角点严格同号、从源头消除 1:2 过渡面角点异号撕裂。
    let mut cached_sampler = ProceduralL0Sampler::new(&generator);
    for level in 1..=4_u8 {
        let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
        let origin = lod.origin_voxel().unwrap();
        let step = 1_i64 << level;
        generator.fill_lod_halo_full(lod, &mut gen_scratch, &mut surf_scratch);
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
                    assert_eq!(
                        cached, sampled,
                        "ProceduralL0Sampler 必须与 sample_l0_voxel 逐位一致 ({wx},{wy},{wz})"
                    );
                    assert_eq!(
                        sampled.density(),
                        densities[idx],
                        "L{level} fill_lod_halo_full 密度必须与有效 L0 样本逐位一致 ({fx},{fy},{fz})"
                    );
                    let expected_mat = if sampled.is_inside() {
                        sampled.material()
                    } else {
                        NaturalId(0)
                    };
                    assert_eq!(
                        expected_mat, materials[idx],
                        "L{level} fill_lod_halo_full 材质必须与有效 L0 样本逐位一致 ({fx},{fy},{fz})"
                    );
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
    generator.generate_lod_mesh_into(
        l1,
        &mut gs,
        &mut ss,
        TransitionSpec::uniform(TransitionFace::PosX.bit()),
        &mut l1_geom,
    );
    assert!(!l1_geom.is_empty());

    // 验证 L1 PosX 过渡板条交界面 w=1 与 L0 边界 x=0 面逐体素位级一致
    let (slab_d, slab_m) = ss.transition_slab_mut(TransitionFace::PosX);
    let l0_chunk = generator.generate_chunk_with(ChunkCoord::new(0, 0, 0), &mut gs);
    for z in 0..32_usize {
        for y in 0..32_usize {
            let expected = l0_chunk
                .get(voxel::LocalPos::new(0, y as u8, z as u8).unwrap().index())
                .natural;
            // PosX: u=+Z, v=+Y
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
fn height_octave_lipschitz_constant_is_strictly_bounded_below_3_8() {
    const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const GRADS: [[f32; 2]; 8] = [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [S, S],
        [-S, S],
        [S, -S],
        [-S, -S],
    ];
    let mut max_abs_val = 0.0_f32;
    let mut max_abs_deriv = 0.0_f32;
    for &g00 in &GRADS {
        for &g10 in &GRADS {
            for &g01 in &GRADS {
                for &g11 in &GRADS {
                    for iu in 0..=20 {
                        let tx = iu as f32 / 20.0;
                        let fx = fade(tx);
                        let dfx = fade_deriv(tx);
                        for iv in 0..=20 {
                            let tz = iv as f32 / 20.0;
                            let fz = fade(tz);
                            let d00 = g00[0] * tx + g00[1] * tz;
                            let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
                            let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
                            let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);
                            let nx0 = d00 + fx * (d10 - d00);
                            let nx1 = d01 + fx * (d11 - d01);
                            let val = nx0 + fz * (nx1 - nx0);
                            let dnx0_dx = dfx * (d10 - d00) + g00[0] + fx * (g10[0] - g00[0]);
                            let dnx1_dx = dfx * (d11 - d01) + g01[0] + fx * (g11[0] - g01[0]);
                            let d_dx = dnx0_dx + fz * (dnx1_dx - dnx0_dx);
                            max_abs_val = max_abs_val.max(val.abs());
                            max_abs_deriv = max_abs_deriv.max(d_dx.abs());
                        }
                    }
                }
            }
        }
    }
    assert!(
        max_abs_val < 0.75,
        "单倍频噪声幅值上界应严格小于 0.75，实得 {max_abs_val}"
    );
    assert!(
        max_abs_deriv < 3.8,
        "单倍频轴向导数上界应严格小于 3.8，实得 {max_abs_deriv}"
    );
}

#[test]
fn high_relief_3d_lipschitz_pruning_has_zero_false_negatives_and_prunes_valley_sky() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 0,
        sea_level: -400,
        relief: 400.0,
        caves: false,
    });
    let mut scratch = WorldgenScratch::default();
    let (min_band_m, max_band_m) = generator.non_uniform_y_bounds_m();
    assert!(
        max_band_m > 180.0 && min_band_m < -180.0,
        "高起伏山脉全局垂直带应超过 ±180m，实得 [{min_band_m}, {max_band_m}]"
    );

    let mut pruned_air_inside_global = 0_usize;
    let mut pruned_solid_inside_global = 0_usize;
    let mut non_uniform_checked = 0_usize;
    for cz in -3..=3_i64 {
        for cx in -3..=3_i64 {
            for cy in -10..=10_i64 {
                let coord = ChunkCoord::new(cx, cy, cz);
                let min_m = [cx as f32 * 16.0, cy as f32 * 16.0, cz as f32 * 16.0];
                let max_m = [min_m[0] + 16.0, min_m[1] + 16.0, min_m[2] + 16.0];
                let in_global = max_m[1] > min_band_m && min_m[1] < max_band_m;
                let class = generator.classify_region(min_m, max_m);
                let chunk = generator.generate_chunk_with(coord, &mut scratch);
                match chunk.uniform_value() {
                    None => {
                        non_uniform_checked += 1;
                        assert_eq!(
                            class,
                            RegionClass::MaybeSurface,
                            "零漏剪不变量违反：非均匀高起伏块 {coord:?} 被 classify_region 误判为 {class:?}"
                        );
                    }
                    Some(uniform) => {
                        if uniform == VoxelSample::AIR {
                            assert_ne!(
                                class,
                                RegionClass::AlwaysSolid,
                                "纯空块 {coord:?} 不得被误判为 AlwaysSolid"
                            );
                            if in_global && class == RegionClass::AlwaysAir {
                                pruned_air_inside_global += 1;
                            }
                        } else {
                            assert_ne!(
                                class,
                                RegionClass::AlwaysAir,
                                "实心块 {coord:?} 不得被误判为 AlwaysAir"
                            );
                            if in_global && class == RegionClass::AlwaysSolid {
                                pruned_solid_inside_global += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(non_uniform_checked > 0);
    assert!(
        pruned_air_inside_global > 0,
        "高起伏山脉场景中，谷地上空位于全局垂直带内的纯空块应被 classify_region 判为 AlwaysAir"
    );
    assert!(
        pruned_solid_inside_global > 0,
        "高起伏山脉场景中，山峰深底位于全局垂直带内的纯岩块应被 classify_region 判为 AlwaysSolid"
    );
}

#[test]
fn default_classify_region_matches_uniform_sky_and_rock_with_zero_false_negatives() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let (min_band_m, max_band_m) = generator.non_uniform_y_bounds_m();
    assert_eq!(
        generator.content_bounds(),
        LodContentBounds::y_band(min_band_m, max_band_m)
    );

    let mut scratch = WorldgenScratch::default();
    let mut saw_air = 0_usize;
    let mut saw_solid = 0_usize;
    let mut saw_surface = 0_usize;

    for cz in -3..=3_i64 {
        for cx in -3..=3_i64 {
            for cy in -8..=4_i64 {
                let coord = ChunkCoord::new(cx, cy, cz);
                let min_m = [cx as f32 * 16.0, cy as f32 * 16.0, cz as f32 * 16.0];
                let max_m = [min_m[0] + 16.0, min_m[1] + 16.0, min_m[2] + 16.0];
                let class = generator.classify_region(min_m, max_m);
                let chunk = generator.generate_chunk_with(coord, &mut scratch);

                match class {
                    RegionClass::AlwaysAir => {
                        saw_air += 1;
                        assert_eq!(
                            chunk.uniform_value(),
                            Some(VoxelSample::AIR),
                            "AlwaysAir 块 {coord:?} 实际生成必须严格为均匀空气"
                        );
                    }
                    RegionClass::AlwaysWater => {
                        assert_eq!(
                            chunk.uniform_value(),
                            Some(water_sample()),
                            "AlwaysWater 块 {coord:?} 实际生成必须严格为均匀纯水"
                        );
                    }
                    RegionClass::AlwaysSolid => {
                        saw_solid += 1;
                        let uniform = chunk.uniform_value().unwrap_or_else(|| {
                            panic!("AlwaysSolid 块 {coord:?} 实际生成不得包含表面")
                        });
                        assert!(
                            uniform.natural.is_inside() && uniform.liquid == LiquidId(0),
                            "AlwaysSolid 块 {coord:?} 必须为均匀实心岩而非空气或水: {uniform:?}"
                        );
                    }
                    RegionClass::MaybeSurface => {
                        saw_surface += 1;
                    }
                }

                if chunk.uniform_value().is_none() {
                    assert_eq!(
                        class,
                        RegionClass::MaybeSurface,
                        "非均匀块 {coord:?} 不得被 classify_region 漏剪"
                    );
                }
                // is_chunk_uniform_sky 仅检查 32³ 本体，classify_region 需额外覆盖 L0 -2 体素（1.0m）构网 Halo；
                // 当本体下沿扣去 1.0m Halo 后仍高于全局非均匀带上沿时，必须归类为 AlwaysAir。
                if generator.is_chunk_uniform_sky(coord) && min_m[1] - 1.0 >= max_band_m {
                    assert_eq!(
                        class,
                        RegionClass::AlwaysAir,
                        "连同 L0 Halo 均位于纯空天的块 {coord:?} 应归类为 AlwaysAir"
                    );
                }
            }
        }
    }

    assert!(saw_air > 0 && saw_solid > 0 && saw_surface > 0);
    // 极端/非有限输入必须保守返回 MaybeSurface，绝不误剪。
    assert_eq!(
        generator.classify_region([f32::NAN, 100.0, 0.0], [16.0, 116.0, 16.0]),
        RegionClass::MaybeSurface
    );
    assert_eq!(
        generator.classify_region([0.0, f32::NEG_INFINITY, 0.0], [16.0, 16.0, 16.0]),
        RegionClass::MaybeSurface
    );
    // 反向传参 (max < min) 与非立方长条盒同样保持正确分类。
    assert_eq!(
        generator.classify_region([128.0, 200.0, 64.0], [0.0, 100.0, 0.0]),
        RegionClass::AlwaysAir
    );
    assert_eq!(
        generator.classify_region([0.0, -300.0, 0.0], [128.0, -200.0, 32.0]),
        RegionClass::AlwaysSolid
    );
}

#[test]
fn classify_region_covers_l1_to_l4_halo_footprint_and_counterexample() {
    let mut gs = WorldgenScratch::default();
    let mut ss = SurfaceScratch::default();

    // 审计反例：base_height=-4, relief=0, sea_level=-64, caves=false 下，
    // L4(0,0,0) ([0, 256)³) 本体虽在 max_band (-0.75m) 之上，但其 -32 体素 (-16m) 负侧 Halo 穿过地表。
    let counter_gen = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: -4,
        relief: 0.0,
        sea_level: -64,
        caves: false,
    });
    let l4_zero = LodCoord::new(4, ChunkCoord::new(0, 0, 0));
    assert!(
        counter_gen.fill_lod_halo(l4_zero, &mut gs, &mut ss),
        "前置条件：反例配置下 L4(0,0,0) 的构网 Halo 确实穿过地表表面"
    );
    assert_eq!(
        counter_gen.classify_region([0.0, 0.0, 0.0], [256.0, 256.0, 256.0]),
        RegionClass::MaybeSurface,
        "Halo 扩充后执行早退，反例 L4(0,0,0) 必须保守返回 MaybeSurface"
    );

    // 覆盖 L1..=L4 负侧 (-2*step) 与正侧 (+step) 精确 Halo 边界（已清除多余半步长扩充）：
    // 只要 fill_lod_halo 存在表面，classify_region 绝不可返回 AlwaysAir / AlwaysSolid；
    // 安全退离 Halo 范围外则正确剪枝为 AlwaysAir / AlwaysSolid。
    for level in 1..=4_u8 {
        let step = 1_i64 << level;
        let size_m = crate::collision::CHUNK_SIZE_METERS * step as f32;

        // (a) 负侧 Halo：节点 [0, size_m)³ 下沿位于 y=0，最低采样格点位于 -2*step。
        let neg_inside_gen = TerrainGenerator::new(TerrainConfig {
            seed: 7,
            base_height: -(2 * step) + 1,
            relief: 0.0,
            sea_level: -2048,
            caves: false,
        });
        let node_above = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
        assert!(
            neg_inside_gen.fill_lod_halo(node_above, &mut gs, &mut ss),
            "L{level} 负侧 Halo 内地表必须产生表面"
        );
        assert_eq!(
            neg_inside_gen.classify_region([0.0, 0.0, 0.0], [size_m, size_m, size_m]),
            RegionClass::MaybeSurface,
            "L{level} 负侧 Halo 触及地表时不得误判为 AlwaysAir"
        );

        let neg_outside_gen = TerrainGenerator::new(TerrainConfig {
            seed: 7,
            base_height: -(2 * step) - 8,
            relief: 0.0,
            sea_level: -2048,
            caves: false,
        });
        assert!(!neg_outside_gen.fill_lod_halo(node_above, &mut gs, &mut ss));
        assert_eq!(
            neg_outside_gen.classify_region([0.0, 0.0, 0.0], [size_m, size_m, size_m]),
            RegionClass::AlwaysAir,
            "L{level} 负侧 Halo 安全脱离地表上方后应正确判为 AlwaysAir"
        );

        // (b) 正侧 Halo：节点 [-size_m, 0) 上沿位于 y=0，最高采样格点位于 +step。
        let pos_inside_gen = TerrainGenerator::new(TerrainConfig {
            seed: 7,
            base_height: step,
            relief: 0.0,
            sea_level: -2048,
            caves: false,
        });
        let node_below = LodCoord::new(level, ChunkCoord::new(0, -1, 0));
        assert!(
            pos_inside_gen.fill_lod_halo(node_below, &mut gs, &mut ss),
            "L{level} 正侧 Halo 内地表必须产生表面"
        );
        assert_eq!(
            pos_inside_gen.classify_region([0.0, -size_m, 0.0], [size_m, 0.0, size_m]),
            RegionClass::MaybeSurface,
            "L{level} 正侧 Halo 触及地表时不得误判为 AlwaysSolid"
        );

        let pos_outside_gen = TerrainGenerator::new(TerrainConfig {
            seed: 7,
            base_height: step + 12,
            relief: 0.0,
            sea_level: -2048,
            caves: false,
        });
        assert!(!pos_outside_gen.fill_lod_halo(node_below, &mut gs, &mut ss));
        assert_eq!(
            pos_outside_gen.classify_region([0.0, -size_m, 0.0], [size_m, 0.0, size_m]),
            RegionClass::AlwaysSolid,
            "L{level} 正侧 Halo 安全位于地表下方深岩时应正确判为 AlwaysSolid"
        );
    }
}

#[test]
fn classify_region_distinguishes_air_water_and_solid_and_sample_l0_voxel_matches_chunk() {
    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: -80,
        relief: 8.0,
        sea_level: 80,
        caves: false,
    });
    assert_eq!(
        ocean_gen.classify_region([0.0, 64.0, 0.0], [16.0, 80.0, 16.0]),
        RegionClass::AlwaysAir
    );
    assert_eq!(
        ocean_gen.classify_region([0.0, 0.0, 0.0], [16.0, 16.0, 16.0]),
        RegionClass::AlwaysWater,
        "海平面以下且严格高于海底地表的均匀纯水区必须分类为 AlwaysWater，严禁与 AlwaysSolid 混淆"
    );
    assert_eq!(
        ocean_gen.classify_region([0.0, -96.0, 0.0], [16.0, -80.0, 16.0]),
        RegionClass::AlwaysSolid
    );
    assert_eq!(
        ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, 4, 0)),
        Some(VoxelSample::AIR)
    );
    assert_eq!(
        ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, 0, 0)),
        Some(water_sample())
    );
    assert_eq!(
        ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, -6, 0)),
        Some(ocean_gen.rock_sample())
    );

    let default_gen = TerrainGenerator::new(TerrainConfig::default());
    let mut scratch = WorldgenScratch::default();
    for coord in [
        ChunkCoord::new(0, 0, 0),
        ChunkCoord::new(0, -1, 0),
        ChunkCoord::new(0, -4, 0),
        ChunkCoord::new(0, 4, 0),
        ChunkCoord::new(-2, 0, 3),
    ] {
        let chunk = default_gen.generate_chunk_with(coord, &mut scratch);
        let [ox, oy, oz] = coord.origin_voxel().unwrap();
        for z in (0..CHUNK_EDGE).step_by(5) {
            for y in (0..CHUNK_EDGE).step_by(5) {
                for x in (0..CHUNK_EDGE).step_by(5) {
                    let idx = voxel::ChunkIndex::from_coords(x, y, z).unwrap();
                    let from_chunk = chunk.get(idx);
                    let from_point = default_gen.sample_l0_voxel(
                        ox + i64::from(x),
                        oy + i64::from(y),
                        oz + i64::from(z),
                    );
                    assert_eq!(
                        from_point, from_chunk,
                        "sample_l0_voxel 与 generate_chunk_with 在 {coord:?} local=({x},{y},{z}) 不一致"
                    );
                }
            }
        }
    }
}

#[test]
fn extreme_base_height_lod_cave_grid_never_panics_out_of_bounds() {
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: 100_663_296,
        relief: 0.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let mut gs = WorldgenScratch::default();
    let mut ss = SurfaceScratch::default();
    let mut geom = SurfaceGeometry::default();
    generator.generate_lod_mesh_into(
        LodCoord::new(1, ChunkCoord::new(0, 1_572_863, 0)),
        &mut gs,
        &mut ss,
        TransitionSpec::NONE,
        &mut geom,
    );
    let _ = generator.sample_l0_voxel(-5, 100_663_288, 64);
}

#[test]
fn extreme_base_height_classify_and_non_uniform_bounds_stay_conservative() {
    // 1. 问题 A 回归：base_height = 536_870_928, relief = 0, caves = false, sea_level = 0，
    //    L0 (0, 16_777_216, 0) 跨越真实地表 [536_870_912, 536_870_944)；
    //    整数分类接口绝不可误判为 AlwaysSolid，且 f32 classify_region 在超出逐体素分辨域时必须保守退回 MaybeSurface。
    let high_gen = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: 536_870_928,
        sea_level: 0,
        relief: 0.0,
        caves: false,
    });
    let surface_cc = ChunkCoord::new(0, 16_777_216, 0);
    let below_cc = ChunkCoord::new(0, 16_777_215, 0);
    let above_cc = ChunkCoord::new(0, 16_777_217, 0);

    let surface_chunk = high_gen.generate_chunk(surface_cc);
    assert!(
        surface_chunk.uniform_value().is_none(),
        "前置条件：L0 (0, 16_777_216, 0) 必为含地表的混合块"
    );
    assert_eq!(
        high_gen.classify_lod_node(LodCoord::l0(surface_cc)),
        RegionClass::MaybeSurface,
        "整数节点分类不得把大高度混合地表块误判为均匀单态"
    );
    assert_eq!(
        high_gen.classify_chunk_uniform(surface_cc),
        None,
        "classify_chunk_uniform 不得用纯岩替代大高度混合地表块"
    );
    assert_eq!(
        high_gen.classify_chunk_uniform(below_cc),
        Some(high_gen.rock_sample()),
        "地表下方深岩块应精确折叠为均匀岩石"
    );
    assert_eq!(
        high_gen.classify_chunk_uniform(above_cc),
        Some(VoxelSample::AIR),
        "地表上方纯空块应精确折叠为均匀空气"
    );
    let chunk_m = crate::collision::CHUNK_SIZE_METERS;
    let min_m = [0.0_f32, surface_cc.y as f32 * chunk_m, 0.0];
    let max_m = [min_m[0] + chunk_m, min_m[1] + chunk_m, min_m[2] + chunk_m];
    assert_eq!(
        high_gen.classify_region(min_m, max_m),
        RegionClass::MaybeSurface,
        "当 f32 米制边界丧失逐体素分辨精度时，classify_region 必须保守退回 MaybeSurface"
    );

    // 2. 问题 B 回归：base_height = 100_663_296 平地配置下，non_uniform_y_bounds_m 必须向外保守取整、
    //    严格满足 min_m < max_m 并覆盖真实体素带，确保 LodTree 不会视为空区间漏掉地表根。
    let flat_high_gen = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: 100_663_296,
        sea_level: 0,
        relief: 0.0,
        caves: false,
    });
    let (min_band_m, max_band_m) = flat_high_gen.non_uniform_y_bounds_m();
    let exact_surface_m = 100_663_296.0_f64 * f64::from(crate::collision::VOXEL_SIZE_METERS);
    assert!(
        min_band_m.is_finite() && max_band_m.is_finite() && min_band_m < max_band_m,
        "大 base_height 下 non_uniform_y_bounds_m 必须严格满足 min < max，got ({min_band_m}, {max_band_m})"
    );
    assert!(
        f64::from(min_band_m) <= exact_surface_m - 2.25
            && f64::from(max_band_m) >= exact_surface_m + 1.5,
        "non_uniform_y_bounds_m 必须向外完整覆盖真实地表区间，got ({min_band_m}, {max_band_m})"
    );

    let mut tree = crate::lod_tree::LodTree::default();
    let cam_y = exact_surface_m as f32 + 8.0;
    let view = crate::lod_tree::LodViewParams {
        camera_pos: [8.0, cam_y, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 4,
        quality: crate::lod_tree::LodQuality::Medium,
        root_radius: 2,
        viewport_height_px: 720.0,
        fov_y_rad: 45.0_f32.to_radians(),
        ..crate::lod_tree::LodViewParams::default()
    };
    let _ = tree.update(view, flat_high_gen.content_bounds(), |node, _, _| {
        crate::lod_tree::NodeEval::from_class(flat_high_gen.classify_lod_node(node))
    });
    assert!(
        !tree.desired().is_empty(),
        "大 base_height 平地配置下 LodTree 必须保留地表根节点，不得因 bounds 坍缩为空而漏根"
    );
}

#[test]
fn macro_shell_field_preserves_shallow_mouth_and_seals_deep_interior() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let shell_mode = TerrainFieldMode::default_macro_shell();
    let mouth_depth = f32::from(DEFAULT_CAVE_MOUTH_DEPTH_VOXELS);

    // 1. 深腹远低于宏壳洞口封口带（默认 base_height=16、relief=22，y=-120..-64 远深于 -24 体素）必须归类为 DeepInterior，
    //    在 MacroShell 模式下被判定为 AlwaysSolid（L0..L4 零子节点、零体素生成、零构网），而在 Full 模式下仍保留深层洞穴。
    let deep_l0 = LodCoord::l0(ChunkCoord::new(0, -4, 0));
    assert!(matches!(
        generator.classify_macro_shell_lod_node(deep_l0),
        MacroShellClass::DeepInterior { .. }
    ));
    assert_eq!(
        generator.classify_lod_node_in_mode(deep_l0, shell_mode),
        RegionClass::AlwaysSolid
    );
    assert_eq!(
        generator.classify_lod_node_in_mode(deep_l0, TerrainFieldMode::Full),
        RegionClass::MaybeSurface
    );
    let deep_l2 = LodCoord::new(2, ChunkCoord::new(0, -2, 0));
    assert!(matches!(
        generator.classify_macro_shell_lod_node(deep_l2),
        MacroShellClass::DeepInterior { .. }
    ));
    assert_eq!(
        generator.classify_lod_node_in_mode(deep_l2, shell_mode),
        RegionClass::AlwaysSolid
    );

    // 2. 逐体素验证：浅表洞口窄带（d_macro >= -D_mouth + 2.0）与 Full 逐位一致；
    //    深腹内部（d_macro <= -D_mouth - 2.5）即便 Full 有洞穴，MacroShell 也严格封死为饱和实心岩。
    let mut saw_shallow_mouth_air = false;
    let mut saw_sealed_deep_cave = false;
    for wz in -24..24_i64 {
        for wx in -24..24_i64 {
            for wy in -96..32_i64 {
                let d_macro = generator.eval_macro_shell_sdf_at(wx, wy, wz);
                let full = generator.sample_l0_voxel_in_mode(wx, wy, wz, TerrainFieldMode::Full);
                let shell = generator.sample_l0_voxel_in_mode(wx, wy, wz, shell_mode);
                if d_macro >= -mouth_depth + 2.0 {
                    assert_eq!(
                        shell, full,
                        "浅表洞口窄带 ({wx},{wy},{wz}) d_macro={d_macro:.2} 必须与 Full 逐位一致"
                    );
                    if d_macro <= -3.0 && !full.natural.is_inside() {
                        saw_shallow_mouth_air = true;
                    }
                } else if d_macro <= -mouth_depth - 2.5 {
                    assert_eq!(
                        shell.natural.density(),
                        0,
                        "深腹 ({wx},{wy},{wz}) d_macro={d_macro:.2} 在 MacroShell 下必须严格封死为饱和实心岩"
                    );
                    if !full.natural.is_inside() {
                        saw_sealed_deep_cave = true;
                    }
                }
            }
        }
    }
    assert!(
        saw_shallow_mouth_air,
        "测试区域应命中至少一个浅表暴露洞口空气体素（验证洞口自然保留）"
    );
    assert!(
        saw_sealed_deep_cave,
        "测试区域应命中至少一个 Full 存在但 MacroShell 封死的深腹洞穴体素"
    );
}

#[test]
fn macro_shell_l0_to_l4_watertight_and_seals_mixed_coarse_deep_caves() {
    use std::collections::HashMap;

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let shell_mode = TerrainFieldMode::default_macro_shell();
    let mut gs = WorldgenScratch::default();
    let mut ss = SurfaceScratch::default();

    // 1. 跨地表与深腹的混合 L1 粗块（cy = -1 覆盖 y = [-32m, 0m]，既含低谷地表/浅表洞口又含深腹洞穴）：
    //    MacroShell 必须封死下层深腹洞穴，三角形数严格少于 Full，且生成稳定无 NaN。
    let mut total_full_tris = 0_usize;
    let mut total_shell_tris = 0_usize;
    for cz in -1..=1_i64 {
        for cx in -1..=1_i64 {
            let lod = LodCoord::new(1, ChunkCoord::new(cx, -1, cz));
            let mut g_full = SurfaceGeometry::default();
            let mut g_shell = SurfaceGeometry::default();
            generator.generate_lod_mesh_in_mode_into(
                lod,
                TerrainFieldMode::Full,
                &mut gs,
                &mut ss,
                TransitionSpec::NONE,
                &mut g_full,
            );
            generator.generate_lod_mesh_in_mode_into(
                lod,
                shell_mode,
                &mut gs,
                &mut ss,
                TransitionSpec::NONE,
                &mut g_shell,
            );
            total_full_tris += g_full.indices.len() / 3;
            total_shell_tris += g_shell.indices.len() / 3;
        }
    }
    assert!(
        total_shell_tris < total_full_tris,
        "混合地表+深腹 L1 粗块在 MacroShell 下必须封死深腹废洞三角形: shell={total_shell_tris}, full={total_full_tris}"
    );

    // 2. 跨 LOD 水密性：验证全部 4 对相邻层级（L0↔L1、L1↔L2、L2↔L3、L3↔L4）在真实共享边界平面 x = 0.25m
    //    （coarse(0, -1..=0, 0) NegX 过渡面 vs fine(-1, -2..2, 0..2)）使用统一 MacroShell 场时，
    //    必须命中真实缝边样本（seam_edges > 0）且严格 0 条开放边（0 open edges）。
    let quant = |p: [f32; 3]| -> [i64; 3] {
        [
            (f64::from(p[0]) * 1000.0).round() as i64,
            (f64::from(p[1]) * 1000.0).round() as i64,
            (f64::from(p[2]) * 1000.0).round() as i64,
        ]
    };
    for fine_level in 0..4_u8 {
        let coarse_level = fine_level + 1;
        let coarse_size_m = crate::collision::CHUNK_SIZE_METERS * (1_u32 << coarse_level) as f32;
        let margin_m = (1_u32 << coarse_level) as f32 * 1.5;
        let mut meshes: Vec<(LodCoord, SurfaceGeometry)> = Vec::new();

        for cy in -1..=0_i64 {
            let coarse = LodCoord::new(coarse_level, ChunkCoord::new(0, cy, 0));
            let mut g_coarse = SurfaceGeometry::default();
            generator.generate_lod_mesh_in_mode_into(
                coarse,
                shell_mode,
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
                generator.generate_lod_mesh_in_mode_into(
                    fine,
                    shell_mode,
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
            "MacroShell 模式下 L{fine_level}↔L{coarse_level} 过渡接缝（seam_edges={seam_edges}）必须严格水密（0 open edges）"
        );
    }
}
