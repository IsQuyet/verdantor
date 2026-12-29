use voxel::{
    CHUNK_EDGE, CHUNK_SIZE_METERS, ChunkCoord, ChunkIndex, LodCoord, RegionClass, VOXEL_SIZE_METERS,
};

use super::{
    noise::{fade, fade_deriv},
    *,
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
fn lod_halo_folds_sky_and_rock_and_matches_l0_samples_bit_exact() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut gen_scratch = WorldgenScratch::default();
    let mut densities = vec![0_u8; FIELD_VOLUME];
    let mut materials = vec![NaturalId(0); FIELD_VOLUME];

    // L1..L4 天空与深岩 O(1) 早退。
    for level in 1..=4 {
        let (sky_fill, _) = generator.fill_lod_halo_into(
            LodCoord::new(level, ChunkCoord::new(0, 4, 0)),
            &mut gen_scratch,
            &mut densities,
            &mut materials,
            false,
            false,
        );
        assert_eq!(sky_fill, LodHaloFill::EmptyNoBuffers);
        let (rock_fill, _) = generator.fill_lod_halo_into(
            LodCoord::new(level, ChunkCoord::new(0, -6, 0)),
            &mut gen_scratch,
            &mut densities,
            &mut materials,
            false,
            false,
        );
        assert_eq!(rock_fill, LodHaloFill::EmptyNoBuffers);
    }

    // 验证 fill_lod_halo_into(fill_uniform=true) 在 L1..=L4 均与 sample_l0_voxel 共享逐格位级一致的有效 L0 样本。
    let mut cached_sampler = ProceduralL0Sampler::new(&generator);
    for level in 1..=4_u8 {
        let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
        let origin = lod.origin_voxel().unwrap();
        let step = 1_i64 << level;
        let _ = generator.fill_lod_halo_into(
            lod,
            &mut gen_scratch,
            &mut densities,
            &mut materials,
            true,
            false,
        );
        for fz in [2_usize, 10, 20, 33] {
            for fy in [2_usize, 10, 20, 33] {
                for fx in [2_usize, 10, 20, 33] {
                    let idx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                    let halo = FIELD_HALO as i64;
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
                        "L{level} fill_lod_halo_into 密度必须与有效 L0 样本逐位一致 ({fx},{fy},{fz})"
                    );
                    let expected_mat = if sampled.is_inside() {
                        sampled.material()
                    } else {
                        NaturalId(0)
                    };
                    assert_eq!(
                        expected_mat, materials[idx],
                        "L{level} fill_lod_halo_into 材质必须与有效 L0 样本逐位一致 ({fx},{fy},{fz})"
                    );
                }
            }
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
    let (_min_band_m, max_band_m) = generator.non_uniform_y_bounds_m();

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
    assert_eq!(
        generator.classify_region([f32::NAN, 100.0, 0.0], [16.0, 116.0, 16.0]),
        RegionClass::MaybeSurface
    );
    assert_eq!(
        generator.classify_region([0.0, f32::NEG_INFINITY, 0.0], [16.0, 16.0, 16.0]),
        RegionClass::MaybeSurface
    );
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
    let mut densities = vec![0_u8; FIELD_VOLUME];
    let mut materials = vec![NaturalId(0); FIELD_VOLUME];
    let has_surface = |generator: &TerrainGenerator,
                       node: LodCoord,
                       gs: &mut WorldgenScratch,
                       d: &mut [u8],
                       m: &mut [NaturalId]| {
        !matches!(
            generator.fill_lod_halo_into(node, gs, d, m, false, false).0,
            LodHaloFill::EmptyNoBuffers | LodHaloFill::EmptyWithBuffers(_)
        )
    };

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
        has_surface(
            &counter_gen,
            l4_zero,
            &mut gs,
            &mut densities,
            &mut materials
        ),
        "前置条件：反例配置下 L4(0,0,0) 的构网 Halo 确实穿过地表表面"
    );
    assert_eq!(
        counter_gen.classify_region([0.0, 0.0, 0.0], [256.0, 256.0, 256.0]),
        RegionClass::MaybeSurface,
        "Halo 扩充后执行早退，反例 L4(0,0,0) 必须保守返回 MaybeSurface"
    );

    for level in 1..=4_u8 {
        let step = 1_i64 << level;
        let size_m = CHUNK_SIZE_METERS * step as f32;

        let neg_inside_gen = TerrainGenerator::new(TerrainConfig {
            seed: 7,
            base_height: -(2 * step) + 1,
            relief: 0.0,
            sea_level: -2048,
            caves: false,
        });
        let node_above = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
        assert!(
            has_surface(
                &neg_inside_gen,
                node_above,
                &mut gs,
                &mut densities,
                &mut materials
            ),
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
        assert!(!has_surface(
            &neg_outside_gen,
            node_above,
            &mut gs,
            &mut densities,
            &mut materials
        ));
        assert_eq!(
            neg_outside_gen.classify_region([0.0, 0.0, 0.0], [size_m, size_m, size_m]),
            RegionClass::AlwaysAir,
            "L{level} 负侧 Halo 安全脱离地表上方后应正确判为 AlwaysAir"
        );

        let pos_inside_gen = TerrainGenerator::new(TerrainConfig {
            seed: 7,
            base_height: step,
            relief: 0.0,
            sea_level: -2048,
            caves: false,
        });
        let node_below = LodCoord::new(level, ChunkCoord::new(0, -1, 0));
        assert!(
            has_surface(
                &pos_inside_gen,
                node_below,
                &mut gs,
                &mut densities,
                &mut materials
            ),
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
        assert!(!has_surface(
            &pos_outside_gen,
            node_below,
            &mut gs,
            &mut densities,
            &mut materials
        ));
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
                    let idx = ChunkIndex::from_coords(x, y, z).unwrap();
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
    let mut densities = vec![0_u8; FIELD_VOLUME];
    let mut materials = vec![NaturalId(0); FIELD_VOLUME];
    let _ = generator.fill_lod_halo_into(
        LodCoord::new(1, ChunkCoord::new(0, 1_572_863, 0)),
        &mut gs,
        &mut densities,
        &mut materials,
        false,
        false,
    );
    let _ = generator.sample_l0_voxel(-5, 100_663_288, 64);
}

#[test]
fn extreme_base_height_classify_and_non_uniform_bounds_stay_conservative() {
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
    let chunk_m = CHUNK_SIZE_METERS;
    let min_m = [0.0_f32, surface_cc.y as f32 * chunk_m, 0.0];
    let max_m = [min_m[0] + chunk_m, min_m[1] + chunk_m, min_m[2] + chunk_m];
    assert_eq!(
        high_gen.classify_region(min_m, max_m),
        RegionClass::MaybeSurface,
        "当 f32 米制边界丧失逐体素分辨精度时，classify_region 必须保守退回 MaybeSurface"
    );

    let flat_high_gen = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: 100_663_296,
        sea_level: 0,
        relief: 0.0,
        caves: false,
    });
    let (min_band_m, max_band_m) = flat_high_gen.non_uniform_y_bounds_m();
    let exact_surface_m = 100_663_296.0_f64 * f64::from(VOXEL_SIZE_METERS);
    assert!(
        min_band_m.is_finite() && max_band_m.is_finite() && min_band_m < max_band_m,
        "大 base_height 下 non_uniform_y_bounds_m 必须严格满足 min < max，got ({min_band_m}, {max_band_m})"
    );
    assert!(
        f64::from(min_band_m) <= exact_surface_m - 2.25
            && f64::from(max_band_m) >= exact_surface_m + 1.5,
        "non_uniform_y_bounds_m 必须向外完整覆盖真实地表区间，got ({min_band_m}, {max_band_m})"
    );
}

#[test]
fn lod_halo_and_cached_sampler_match_l0_bit_exact_across_biomes_and_levels() {
    use std::time::Instant;

    let configs = [
        ("default_caves", TerrainConfig::default()),
        (
            "alpine_ocean_caves",
            TerrainConfig {
                seed: 0x1234_5678_9ABC_DEF0,
                base_height: -8,
                sea_level: 12,
                relief: 36.0,
                caves: true,
            },
        ),
        (
            "no_caves_high_relief",
            TerrainConfig {
                seed: 99,
                base_height: 4,
                sea_level: -12,
                relief: 48.0,
                caves: false,
            },
        ),
    ];

    let mut scratch = WorldgenScratch::default();
    let mut densities = vec![0_u8; FIELD_VOLUME];
    let mut materials = vec![NaturalId(0); FIELD_VOLUME];
    let mut total_blocks = 0_usize;
    let mut fill_ns = 0_u128;
    let t0 = Instant::now();

    for (label, cfg) in configs {
        let generator = TerrainGenerator::new(cfg);
        let probe_coords = [
            ChunkCoord::new(0, 0, 0),
            ChunkCoord::new(1, 0, -1),
            ChunkCoord::new(-2, -1, 1),
            ChunkCoord::new(0, -3, 0),
            ChunkCoord::new(0, 4, 0),
        ];

        for level in 1..=4_u8 {
            let step = 1_i64 << level;
            let fine_step = 1_i64 << (level - 1);
            for &cc in &probe_coords {
                let lod = LodCoord::new(level, cc);
                let origin = lod.origin_voxel().unwrap();
                let t_fill = Instant::now();
                let (fill, cave_meta) = generator.fill_lod_halo_into(
                    lod,
                    &mut scratch,
                    &mut densities,
                    &mut materials,
                    true,
                    true,
                );
                fill_ns += t_fill.elapsed().as_nanos();
                total_blocks += 1;

                let mut cached_sampler =
                    ProceduralL0Sampler::with_cave_cache(&generator, &scratch, cave_meta);

                for fz in 0..FIELD_EDGE {
                    for fy in 0..FIELD_EDGE {
                        for fx in 0..FIELD_EDGE {
                            let idx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                            let halo = FIELD_HALO as i64;
                            let wx = origin[0] + (fx as i64 - halo) * step;
                            let wy = origin[1] + (fy as i64 - halo) * step;
                            let wz = origin[2] + (fz as i64 - halo) * step;
                            let expected = generator.sample_l0_voxel(wx, wy, wz).natural;
                            let expected_mat = if expected.is_inside() {
                                expected.material()
                            } else {
                                NaturalId(0)
                            };
                            assert_eq!(
                                densities[idx],
                                expected.density(),
                                "{label} L{level} {cc:?} fill={fill:?} 密度在 ({fx},{fy},{fz}) 必须与 sample_l0_voxel 逐位一致"
                            );
                            assert_eq!(
                                materials[idx], expected_mat,
                                "{label} L{level} {cc:?} fill={fill:?} 材质在 ({fx},{fy},{fz}) 必须与 sample_l0_voxel 逐位一致"
                            );

                            // 同时抽检粗格点与过渡面/二分中间细点在 ProceduralL0Sampler::with_cave_cache 下逐位一致。
                            if (fx & 7) == 0 && (fy & 7) == 0 && (fz & 7) == 0 {
                                let sampled = cached_sampler.sample_natural(
                                    i128::from(wx),
                                    i128::from(wy),
                                    i128::from(wz),
                                );
                                assert_eq!(
                                    sampled, expected,
                                    "{label} L{level} 粗格点 ({wx},{wy},{wz}) 缓存采样必须逐位一致"
                                );
                                let fx_mid = wx + fine_step;
                                let fy_mid = wy + 1;
                                let fz_mid = wz + fine_step;
                                let mid_expected =
                                    generator.sample_l0_voxel(fx_mid, fy_mid, fz_mid).natural;
                                let mid_sampled = cached_sampler.sample_natural(
                                    i128::from(fx_mid),
                                    i128::from(fy_mid),
                                    i128::from(fz_mid),
                                );
                                assert_eq!(
                                    mid_sampled, mid_expected,
                                    "{label} L{level} 细格点 ({fx_mid},{fy_mid},{fz_mid}) 缓存采样必须逐位一致"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let fill_avg_us = (fill_ns as f64 / 1000.0) / total_blocks as f64;
    let avg_us = (elapsed_ms * 1000.0) / total_blocks as f64;
    eprintln!(
        "[worldgen bit-exact] verified {total_blocks} coarse 36^3 blocks in {elapsed_ms:.2} ms (fill_lod_halo_into avg {fill_avg_us:.1} us/block, total w/ ref avg {avg_us:.1} us/block)"
    );
}

#[test]
fn macro_classification_preserves_monotonic_inclusion_invariant() {
    let configs = [
        ("default_caves", TerrainConfig::default()),
        (
            "alpine_ocean_caves",
            TerrainConfig {
                seed: 0x1234_5678_9ABC_DEF0,
                base_height: -8,
                sea_level: 12,
                relief: 36.0,
                caves: true,
            },
        ),
        (
            "no_caves",
            TerrainConfig {
                caves: false,
                ..TerrainConfig::default()
            },
        ),
    ];

    for (label, cfg) in configs {
        let generator = TerrainGenerator::new(cfg);
        let (full_min_y, full_max_y) = generator.non_uniform_y_bounds_m();
        let (macro_min_y, macro_max_y) = generator.macro_non_uniform_y_bounds_m();
        assert!(
            macro_min_y >= full_min_y && macro_max_y == full_max_y,
            "{label}: macro y bounds ({macro_min_y}, {macro_max_y}) must stay within full bounds ({full_min_y}, {full_max_y})"
        );
        if !cfg.caves {
            assert_eq!(
                (macro_min_y, macro_max_y),
                (full_min_y, full_max_y),
                "{label}: without caves macro and full y bounds must match"
            );
        }

        let mut saw_cave_solid_to_surface = false;
        for level in 0..=4_u8 {
            for cz in -2..=2_i64 {
                for cx in -2..=2_i64 {
                    for cy in -4..=2_i64 {
                        let node = LodCoord::new(level, ChunkCoord::new(cx, cy, cz));
                        let macro_cls = generator.classify_macro_lod_node(node);
                        let full_cls = generator.classify_lod_node(node);

                        match macro_cls {
                            RegionClass::AlwaysAir
                            | RegionClass::AlwaysWater
                            | RegionClass::MaybeSurface => {
                                assert_eq!(
                                    full_cls, macro_cls,
                                    "{label} {node:?}: macro={macro_cls:?} must equal full={full_cls:?}"
                                );
                            }
                            RegionClass::AlwaysSolid => {
                                assert!(
                                    matches!(
                                        full_cls,
                                        RegionClass::AlwaysSolid | RegionClass::MaybeSurface
                                    ),
                                    "{label} {node:?}: macro=AlwaysSolid became unexpected full={full_cls:?}"
                                );
                                if full_cls == RegionClass::MaybeSurface {
                                    saw_cave_solid_to_surface = true;
                                }
                            }
                        }

                        if let Some(macro_ana) =
                            generator.try_classify_macro_lod_node_analytic(node)
                        {
                            let full_ana = generator.try_classify_lod_node_analytic(node);
                            match macro_ana {
                                RegionClass::AlwaysAir
                                | RegionClass::AlwaysWater
                                | RegionClass::MaybeSurface => {
                                    assert_eq!(full_ana, Some(macro_ana), "{label} {node:?}");
                                }
                                RegionClass::AlwaysSolid => {
                                    assert!(
                                        matches!(
                                            full_ana,
                                            Some(
                                                RegionClass::AlwaysSolid
                                                    | RegionClass::MaybeSurface
                                            )
                                        ),
                                        "{label} {node:?}: analytic macro=AlwaysSolid -> {full_ana:?}"
                                    );
                                }
                            }
                        } else {
                            let macro_loc = generator.classify_macro_lod_node_local(node);
                            let full_loc = generator.classify_lod_node_local(node);
                            match macro_loc {
                                RegionClass::AlwaysAir
                                | RegionClass::AlwaysWater
                                | RegionClass::MaybeSurface => {
                                    assert_eq!(full_loc, macro_loc, "{label} {node:?}");
                                }
                                RegionClass::AlwaysSolid => {
                                    assert!(
                                        matches!(
                                            full_loc,
                                            RegionClass::AlwaysSolid | RegionClass::MaybeSurface
                                        ),
                                        "{label} {node:?}: local macro=AlwaysSolid -> {full_loc:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if cfg.caves {
            assert!(
                saw_cave_solid_to_surface,
                "{label}: expected at least one cave-band node to transition from macro AlwaysSolid to full MaybeSurface"
            );
        }
    }
}

#[test]
fn surface_band_generation_matches_within_12m_and_folds_deep_rock() {
    const BAND_VOXELS: f32 = 24.0;
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
    });
    let mut scratch = WorldgenScratch::default();
    let base_i = i128::from(generator.config().base_height);

    // 1. 地表与浅地下区块：距宏观表面 <= 12m (24 格) 内与 sample_l0_voxel 逐位一致，> 12m 折叠为 rock_sample。
    let mut saw_surface_or_band_voxel = false;
    let mut saw_deep_folded_rock = false;
    for cz in -1..=1_i64 {
        for cx in -1..=1_i64 {
            for cy in -2..=1_i64 {
                let coord = ChunkCoord::new(cx, cy, cz);
                let chunk =
                    generator.generate_chunk_surface_band_with(coord, BAND_VOXELS, &mut scratch);
                let [ox, oy, oz] = coord.origin_voxel().unwrap();
                for idx in ChunkIndex::all() {
                    let [lx, ly, lz] = idx.coords();
                    let wx = ox + i64::from(lx);
                    let wy = oy + i64::from(ly);
                    let wz = oz + i64::from(lz);
                    let (rel_h, inv_norm) =
                        generator.eval_height_at_i128(i128::from(wx), i128::from(wz));
                    let rel_y = (i128::from(wy) - base_i) as f32 + 0.5;
                    let terrain_dist = (rel_y - rel_h) * inv_norm;
                    let actual = chunk.get(idx);
                    if terrain_dist < -BAND_VOXELS {
                        assert_eq!(
                            actual,
                            generator.rock_sample(),
                            "超过 12m 深度体素必须折叠为保守实心岩: {coord:?} local=({lx},{ly},{lz})"
                        );
                        saw_deep_folded_rock = true;
                    } else {
                        let expected = generator.sample_l0_voxel(wx, wy, wz);
                        assert_eq!(
                            actual, expected,
                            "<= 12m 表面带内必须与全量 sample_l0_voxel 逐位一致: {coord:?} local=({lx},{ly},{lz})"
                        );
                        saw_surface_or_band_voxel = true;
                    }
                }
            }
        }
    }
    assert!(saw_surface_or_band_voxel);
    assert!(saw_deep_folded_rock);

    // 2. 洞穴带深处区块（全块深于宏观表面 12m）：全量可能含洞穴，而表面带模式必须 O(1) 折叠为均匀实心岩。
    let mut found_deep_cave_folded = false;
    for cz in -3..=3_i64 {
        for cx in -3..=3_i64 {
            let deep = ChunkCoord::new(cx, -3, cz);
            let full_chunk = generator.generate_chunk_with(deep, &mut scratch);
            let band_chunk =
                generator.generate_chunk_surface_band_with(deep, BAND_VOXELS, &mut scratch);
            assert_eq!(
                band_chunk.uniform_value(),
                Some(generator.rock_sample()),
                "深于 12m 的块 {deep:?} 在表面带模式下必须折叠为均匀实心岩"
            );
            if full_chunk.uniform_value().is_none() {
                found_deep_cave_folded = true;
            }
        }
    }
    assert!(
        found_deep_cave_folded,
        "前置条件：cy = -3 洞穴带内应存在被表面带折叠的真实程序化洞穴块"
    );
}

#[test]
fn fill_lod_halo_surface_band_and_unevaluated_face_mask_are_exact() {
    const BAND_VOXELS: f32 = 24.0;
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
    });
    let rock_mat = generator.palette().rock;
    let mut scratch = WorldgenScratch::default();
    let mut densities = vec![0_u8; FIELD_VOLUME];
    let mut materials = vec![NaturalId(0); FIELD_VOLUME];
    let base_i = i128::from(generator.config().base_height);

    // 1. 验证 L0..=L2 表面带 Halo 填充与 ProceduralL0Sampler::with_surface_band 逐位一致，且 <= 12m 与全量一致。
    for level in 0..=2_u8 {
        let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
        let _fill = generator.fill_lod_halo_surface_band_into(
            lod,
            BAND_VOXELS,
            0,
            &mut scratch,
            &mut densities,
            &mut materials,
        );
        let mut sampler = ProceduralL0Sampler::from_scratch(&generator, &scratch)
            .with_surface_band(Some(BAND_VOXELS));
        let [ox, oy, oz] = lod.origin_voxel().unwrap();
        let step = i128::from(lod.step());
        let halo_ox = i128::from(ox) - 2 * step;
        let halo_oy = i128::from(oy) - 2 * step;
        let halo_oz = i128::from(oz) - 2 * step;

        for fz in 0..FIELD_EDGE {
            let wz = halo_oz + fz as i128 * step;
            for fy in 0..FIELD_EDGE {
                let wy = halo_oy + fy as i128 * step;
                for fx in 0..FIELD_EDGE {
                    let wx = halo_ox + fx as i128 * step;
                    let idx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                    let sampled = sampler.sample_natural(wx, wy, wz);
                    assert_eq!(
                        densities[idx],
                        sampled.density(),
                        "L{level} 表面带密度必须与 ProceduralL0Sampler 一致 ({fx},{fy},{fz})"
                    );
                    let expected_mat = if sampled.is_inside() {
                        sampled.material()
                    } else {
                        NaturalId(0)
                    };
                    assert_eq!(
                        materials[idx], expected_mat,
                        "L{level} 表面带材质必须与 ProceduralL0Sampler 一致 ({fx},{fy},{fz})"
                    );

                    let (rel_h, inv_norm) = generator.eval_height_at_i128(wx, wz);
                    let rel_y = (wy - base_i) as f32 + 0.5;
                    let terrain_dist = (rel_y - rel_h) * inv_norm;
                    if terrain_dist < -BAND_VOXELS {
                        assert_eq!(densities[idx], 0);
                        assert_eq!(materials[idx], rock_mat);
                    } else {
                        let full = generator.sample_l0_voxel_i128(wx, wy, wz).natural;
                        assert_eq!(densities[idx], full.density());
                        let full_mat = if full.is_inside() {
                            full.material()
                        } else {
                            NaturalId(0)
                        };
                        assert_eq!(materials[idx], full_mat);
                    }
                }
            }
        }
    }

    // 2. 验证 unevaluated_face_mask 6 个面精确封住对应外侧 2 层 Halo (< 2 或 >= 34)，且不污染内层。
    let sky_lod = LodCoord::new(1, ChunkCoord::new(0, 4, 0));
    for bit in 0..6_u8 {
        let mask = 1_u8 << bit;
        let fill = generator.fill_lod_halo_surface_band_into(
            sky_lod,
            BAND_VOXELS,
            mask,
            &mut scratch,
            &mut densities,
            &mut materials,
        );
        assert!(
            matches!(fill, LodHaloFill::SunlitSurface),
            "空天块叠加未求值封口面 (bit {bit}) 后必须产生表面穿越而非 EmptyNoBuffers"
        );
        for fz in 0..FIELD_EDGE {
            for fy in 0..FIELD_EDGE {
                for fx in 0..FIELD_EDGE {
                    let on_masked_face = match bit {
                        0 => fx < FIELD_HALO,
                        1 => fx >= FIELD_EDGE - FIELD_HALO,
                        2 => fy < FIELD_HALO,
                        3 => fy >= FIELD_EDGE - FIELD_HALO,
                        4 => fz < FIELD_HALO,
                        _ => fz >= FIELD_EDGE - FIELD_HALO,
                    };
                    let idx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                    if on_masked_face {
                        assert_eq!(
                            (densities[idx], materials[idx]),
                            (0, rock_mat),
                            "bit={bit} 外侧 Halo ({fx},{fy},{fz}) 必须为保守实心岩"
                        );
                    } else {
                        assert_eq!(
                            (densities[idx], materials[idx]),
                            (u8::MAX, NaturalId(0)),
                            "bit={bit} 非封口区域 ({fx},{fy},{fz}) 不得被误覆写"
                        );
                    }
                }
            }
        }
    }
}
