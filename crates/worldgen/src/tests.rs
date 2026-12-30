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
        ..TerrainConfig::default()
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
        ..TerrainConfig::default()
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
            ..TerrainConfig::default()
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
            ..TerrainConfig::default()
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
            ..TerrainConfig::default()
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
            ..TerrainConfig::default()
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
        ..TerrainConfig::default()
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
        ..TerrainConfig::default()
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
        ..TerrainConfig::default()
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
                ..TerrainConfig::default()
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
                ..TerrainConfig::default()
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
                ..TerrainConfig::default()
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
fn macro_classification_with_band_bounds_and_solid_guarantee() {
    const BAND_VOXELS: f32 = 24.0;
    let extreme_cfg = TerrainConfig {
        seed: 0xDEAD_BEEF_1234_5678,
        base_height: 8_000_000,
        sea_level: 0,
        relief: 36.0,
        caves: true,
        ..TerrainConfig::default()
    };
    let extreme_gen = TerrainGenerator::new(extreme_cfg);
    let (full_min, full_max) = extreme_gen.non_uniform_y_bounds_m();
    let (macro_min, macro_max) = extreme_gen.macro_non_uniform_y_bounds_m_with_band(BAND_VOXELS);
    assert!(
        macro_min >= full_min && macro_max <= full_max && macro_min < macro_max,
        "极端 base_height 下 macro_with_band ({macro_min}, {macro_max}) 必须严格位于 full ({full_min}, {full_max}) 内"
    );

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let mut scratch = WorldgenScratch::default();
    let mut densities = vec![0_u8; FIELD_VOLUME];
    let mut materials = vec![NaturalId(0); FIELD_VOLUME];
    let pure_band = LazyVolumeEval {
        surface_band_voxels: BAND_VOXELS,
        active_box_voxels: None,
    };

    for level in 0..=2_u8 {
        for cy in -3..=1_i64 {
            for cz in -1..=1_i64 {
                for cx in -1..=1_i64 {
                    let node = LodCoord::new(level, ChunkCoord::new(cx, cy, cz));
                    let macro_band = generator.classify_macro_lod_node_with_band(node, BAND_VOXELS);
                    let full_cls = generator.classify_lod_node(node);
                    if macro_band != RegionClass::AlwaysSolid {
                        assert_eq!(full_cls, macro_band, "{node:?}");
                    } else {
                        assert!(matches!(
                            full_cls,
                            RegionClass::AlwaysSolid | RegionClass::MaybeSurface
                        ));
                        let (fill, _) = generator.fill_lod_halo_with_lazy_volume(
                            node,
                            Some(pure_band),
                            &mut scratch,
                            &mut densities,
                            &mut materials,
                            true,
                            true,
                        );
                        assert!(
                            matches!(
                                fill,
                                LodHaloFill::EmptyNoBuffers | LodHaloFill::EmptyWithBuffers(false)
                            ),
                            "{node:?} classify_macro_with_band == AlwaysSolid 在表面带下必须全为实心岩，实际 {fill:?}"
                        );
                        assert!(
                            densities.iter().all(|&d| d == 0),
                            "{node:?} 必须 100% 饱和实心岩 density=0"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn lazy_volume_surface_band_and_active_box_are_bit_exact_across_all_paths() {
    const BAND_VOXELS: f32 = 24.0;
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let mut scratch = WorldgenScratch::default();
    let mut densities = vec![0_u8; FIELD_VOLUME];
    let mut materials = vec![NaturalId(0); FIELD_VOLUME];
    let base_i = i128::from(generator.config().base_height);

    // 1. 纯表面带模式：距宏观表面 <= 11m (-22 体素) 与全量逐位一致，> 13m (-26 体素) 折叠为饱和实心岩。
    let pure_band = LazyVolumeEval {
        surface_band_voxels: BAND_VOXELS,
        active_box_voxels: None,
    };
    let mut saw_band_match = false;
    let mut saw_deep_rock = false;
    for cz in -1..=1_i64 {
        for cx in -1..=1_i64 {
            for cy in -2..=1_i64 {
                let coord = ChunkCoord::new(cx, cy, cz);
                let chunk =
                    generator.generate_chunk_with_lazy_volume(coord, pure_band, &mut scratch);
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
                    if terrain_dist <= -BAND_VOXELS - 2.0 {
                        assert_eq!(actual, generator.rock_sample());
                        saw_deep_rock = true;
                    } else if terrain_dist >= -BAND_VOXELS + 2.0 {
                        assert_eq!(actual, generator.sample_l0_voxel(wx, wy, wz));
                        saw_band_match = true;
                    }
                }
            }
        }
    }
    assert!(saw_band_match && saw_deep_rock);

    // 2. ActiveShell（带 active_box_voxels）：验证 L0 与 L1/L2 三条路径（generate_chunk / fill_lod_halo / ProceduralL0Sampler）
    //    在内核 (d_in >= 6) 与全量逐位一致，在外表面及以外 (d_in <= 2) 与纯 SurfaceBand 逐位一致。
    let active_box = ([-64_i128, -96, -64], [96_i128, 32, 96]);
    let shell_lazy = LazyVolumeEval {
        surface_band_voxels: BAND_VOXELS,
        active_box_voxels: Some(active_box),
    };

    for level in 0..=2_u8 {
        let lod = LodCoord::new(level, ChunkCoord::new(-1, -1, -1));
        let (_fill, cave_meta) = generator.fill_lod_halo_with_lazy_volume(
            lod,
            Some(shell_lazy),
            &mut scratch,
            &mut densities,
            &mut materials,
            true,
            true,
        );
        let mut sampler = ProceduralL0Sampler::with_cave_cache(&generator, &scratch, cave_meta)
            .with_lazy_volume(Some(shell_lazy));
        let mut band_sampler =
            ProceduralL0Sampler::new(&generator).with_lazy_volume(Some(pure_band));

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
                    assert_eq!(densities[idx], sampled.density());
                    let expected_mat = if sampled.is_inside() {
                        sampled.material()
                    } else {
                        NaturalId(0)
                    };
                    assert_eq!(materials[idx], expected_mat);

                    let d_in = (wx - active_box.0[0])
                        .min(active_box.1[0] - 1 - wx)
                        .min(wy - active_box.0[1])
                        .min(active_box.1[1] - 1 - wy)
                        .min(wz - active_box.0[2])
                        .min(active_box.1[2] - 1 - wz);
                    if d_in >= 6 {
                        let full = generator.sample_l0_voxel_i128(wx, wy, wz).natural;
                        assert_eq!(densities[idx], full.density());
                    } else if d_in <= 2 {
                        let b = band_sampler.sample_natural(wx, wy, wz);
                        assert_eq!(densities[idx], b.density());
                    }
                }
            }
        }
    }

    // 3. 验证 L0 generate_chunk_with_lazy_volume 与 fill_lod_halo_with_lazy_volume 中心 32³ 逐位一致。
    let shell_c0 = ChunkCoord::new(-2, -3, -2);
    let chunk = generator.generate_chunk_with_lazy_volume(shell_c0, shell_lazy, &mut scratch);
    let _ = generator.fill_lod_halo_with_lazy_volume(
        LodCoord::l0(shell_c0),
        Some(shell_lazy),
        &mut scratch,
        &mut densities,
        &mut materials,
        true,
        false,
    );
    for idx in ChunkIndex::all() {
        let [lx, ly, lz] = idx.coords();
        let f_idx = (usize::from(lx) + FIELD_HALO)
            + FIELD_EDGE
                * ((usize::from(ly) + FIELD_HALO) + FIELD_EDGE * (usize::from(lz) + FIELD_HALO));
        let nat = chunk.get(idx).natural;
        assert_eq!(densities[f_idx], nat.density());
        let expected_mat = if nat.is_inside() {
            nat.material()
        } else {
            NaturalId(0)
        };
        assert_eq!(materials[f_idx], expected_mat);
    }
}

fn reference_col_blocked(
    generator: &TerrainGenerator,
    cx: i64,
    cz: i64,
    cy_lo: i64,
    cy_hi_incl: i64,
    dirty_ys: &[i64],
) -> [u64; 4] {
    let mut scratch = WorldgenScratch::default();
    let mut blocked = [0_u64; 4];
    for cy in cy_lo..=cy_hi_incl {
        if dirty_ys.contains(&cy) {
            continue;
        }
        let chunk = generator.generate_chunk_with(ChunkCoord::new(cx, cy, cz), &mut scratch);
        for lz in 0..16_u8 {
            for lx in 0..16_u8 {
                let bit = usize::from(lx) + 16 * usize::from(lz);
                let word = bit >> 6;
                let mask = 1_u64 << (bit & 63);
                if (blocked[word] & mask) != 0 {
                    continue;
                }
                for ly in 0..16_u8 {
                    let mut solid = 0_u8;
                    for dz in 0..2_u8 {
                        for dy in 0..2_u8 {
                            for dx in 0..2_u8 {
                                let idx =
                                    ChunkIndex::from_coords(lx * 2 + dx, ly * 2 + dy, lz * 2 + dz)
                                        .unwrap();
                                if chunk.get(idx).natural.is_inside() {
                                    solid += 1;
                                }
                            }
                        }
                    }
                    if solid == 8 {
                        blocked[word] |= mask;
                        break;
                    }
                }
            }
        }
    }
    blocked
}

#[test]
fn column_procedural_sky_blocked_mask_matches_chunk_8x8_reference_bit_exact() {
    let configs = [
        (
            "flat",
            TerrainConfig {
                seed: 7,
                base_height: 4,
                sea_level: -16,
                relief: 0.0,
                caves: false,
                ..TerrainConfig::default()
            },
        ),
        ("default_caves", TerrainConfig::default()),
        (
            "steep_ocean_caves",
            TerrainConfig {
                seed: 0x55AA_1234_9876_FEDC,
                base_height: -4,
                sea_level: 18,
                relief: 42.0,
                caves: true,
                ..TerrainConfig::default()
            },
        ),
    ];
    let cols = [(0, 0), (1, -2), (-3, 4), (5, 7)];
    let dirty_cases: &[&[i64]] = &[&[], &[0], &[-1, 0], &[-3, -2, -1, 0, 1, 2]];
    let y_ranges = [(-3, Some(3)), (-2, Some(1)), (0, Some(2)), (4, Some(6))];

    for (label, cfg) in configs {
        let generator = TerrainGenerator::new(cfg);

        // 边界输入：cy_lo > eff_hi 与 remaining_beam == [0; 4] 必须直接返回 [0; 4]。
        assert_eq!(
            generator.column_procedural_sky_blocked_mask(0, 0, 4, Some(2), &[], [u64::MAX; 4]),
            [0; 4],
            "{label}: cy_lo > cy_hi_incl 必须返回 [0; 4]"
        );
        assert_eq!(
            generator.column_procedural_sky_blocked_mask(0, 0, -4, Some(4), &[], [0; 4]),
            [0; 4],
            "{label}: 空 remaining_beam 必须返回 [0; 4]"
        );

        for &(cx, cz) in &cols {
            for &(cy_lo, cy_hi_opt) in &y_ranges {
                let ref_hi = cy_hi_opt.unwrap_or(6);
                for &dirty_ys in dirty_cases {
                    let expected =
                        reference_col_blocked(&generator, cx, cz, cy_lo, ref_hi, dirty_ys);
                    let actual = generator.column_procedural_sky_blocked_mask(
                        cx,
                        cz,
                        cy_lo,
                        cy_hi_opt,
                        dirty_ys,
                        [u64::MAX; 4],
                    );
                    assert_eq!(
                        actual, expected,
                        "{label}: col=({cx},{cz}) y=[{cy_lo},{cy_hi_opt:?}] dirty={dirty_ys:?} 必须与逐块 8/8 参考掩码逐位一致"
                    );
                }
            }

            // 部分 remaining_beam 在含 AlwaysSolid 的深区间（cy_lo = -6）必须严格返回 remaining_beam，
            // 在仅含表面带区间（cy = 0..=2）同样精确屏蔽未请求位。
            let partial_beam = [
                0xAAAA_5555_AAAA_5555,
                0x0F0F_F0F0_0F0F_F0F0,
                0x00FF_00FF_FF00_FF00,
                0x1234_5678_9ABC_DEF0,
            ];
            assert_eq!(
                generator.column_procedural_sky_blocked_mask(
                    cx,
                    cz,
                    -6,
                    Some(2),
                    &[],
                    partial_beam
                ),
                partial_beam,
                "{label}: col=({cx},{cz}) 含 AlwaysSolid 区间下部分 remaining_beam 必须严格返回 remaining_beam"
            );
            let full_ref = reference_col_blocked(&generator, cx, cz, 0, 2, &[]);
            let partial_actual =
                generator.column_procedural_sky_blocked_mask(cx, cz, 0, Some(2), &[], partial_beam);
            let expected_partial = [
                full_ref[0] & partial_beam[0],
                full_ref[1] & partial_beam[1],
                full_ref[2] & partial_beam[2],
                full_ref[3] & partial_beam[3],
            ];
            assert_eq!(
                partial_actual, expected_partial,
                "{label}: col=({cx},{cz}) 部分 remaining_beam 必须逐位一致"
            );
        }

        // 未排序且含重复的 dirty_ys 必须与已排序语义一致。
        let unsorted_dirty = &[1, -2, 0, -2, -1];
        let unsorted_expected = reference_col_blocked(&generator, 1, -2, -3, 3, unsorted_dirty);
        let unsorted_actual = generator.column_procedural_sky_blocked_mask(
            1,
            -2,
            -3,
            Some(3),
            unsorted_dirty,
            [u64::MAX; 4],
        );
        assert_eq!(
            unsorted_actual, unsorted_expected,
            "{label}: 未排序/重复 dirty_ys 必须与逐块参考掩码逐位一致"
        );

        // cy_hi_incl == None 同样需覆盖程序化顶界并与高上界参考一致。
        let unbounded_expected = reference_col_blocked(&generator, 1, -2, -2, 8, &[0]);
        let unbounded_actual =
            generator.column_procedural_sky_blocked_mask(1, -2, -2, None, &[0], [u64::MAX; 4]);
        assert_eq!(
            unbounded_actual, unbounded_expected,
            "{label}: cy_hi_incl=None 必须与无上界参考逐位一致"
        );
    }

    // 1. AlwaysWater 纯水区间不遮挡天光（必须返回 [0; 4]）。
    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: -64,
        sea_level: 128,
        relief: 8.0,
        caves: false,
        ..TerrainConfig::default()
    });
    assert_eq!(
        ocean_gen.classify_lod_node(LodCoord::l0(ChunkCoord::new(0, 1, 0))),
        RegionClass::AlwaysWater
    );
    assert_eq!(
        ocean_gen.column_procedural_sky_blocked_mask(0, 0, 0, Some(3), &[], [u64::MAX; 4]),
        [0; 4],
        "AlwaysWater 纯水区间不得遮挡天光"
    );

    // 2. 高起伏山谷多块跨度（无 AlwaysSolid 跨越多个区块）与逐块 8/8 参考掩码逐位一致。
    let high_relief_gen = TerrainGenerator::new(TerrainConfig {
        seed: 2026,
        base_height: 0,
        sea_level: -128,
        relief: 120.0,
        caves: true,
        ..TerrainConfig::default()
    });
    for &(cx, cz) in &[(0, 0), (2, -3), (-4, 5)] {
        let expected = reference_col_blocked(&high_relief_gen, cx, cz, -4, 6, &[0, 2]);
        let actual = high_relief_gen.column_procedural_sky_blocked_mask(
            cx,
            cz,
            -4,
            Some(6),
            &[0, 2],
            [u64::MAX; 4],
        );
        assert_eq!(
            actual, expected,
            "高起伏多区块山谷 col=({cx},{cz}) 必须与逐块参考掩码逐位一致"
        );
    }
}

#[test]
fn preset_parsing_and_display_roundtrip() {
    for preset in TerrainPreset::ALL {
        let s = preset.as_str();
        assert_eq!(TerrainPreset::from_canonical_str(s), Some(preset));
        assert_eq!(TerrainPreset::parse(s), Some(preset));
        assert_eq!(s.parse::<TerrainPreset>(), Ok(preset));
        assert_eq!(preset.to_string(), s);
        assert!(!preset.label().is_empty());
    }
    // 持久化规范解析必须拒绝短别名与非规范大小写/连字符变体
    assert_eq!(TerrainPreset::parse("SKY"), Some(TerrainPreset::SkyIslands));
    assert_eq!(
        TerrainPreset::parse("epic"),
        Some(TerrainPreset::EpicOverworld)
    );
    assert_eq!(TerrainPreset::parse("overworld"), None);
    assert_eq!(TerrainPreset::from_canonical_str("epic"), None);
    assert_eq!(TerrainPreset::from_canonical_str("epic-overworld"), None);
    assert_eq!(TerrainPreset::from_canonical_str("SKY"), None);
    assert_eq!(TerrainPreset::from_canonical_str("sky-islands"), None);
    assert_eq!(TerrainPreset::from_canonical_str("pillars"), None);
    assert!(TerrainPreset::parse("unknown_preset").is_none());
}

#[test]
fn preset_3d_bit_exact_consistency_across_all_paths() {
    let presets = [
        TerrainPreset::EpicOverworld,
        TerrainPreset::AlpineCanyons,
        TerrainPreset::SkyIslands,
        TerrainPreset::CavernLabyrinth,
        TerrainPreset::CanopyPillars,
    ];
    let lazy_cases = [
        None,
        Some(LazyVolumeEval {
            surface_band_voxels: 0.0,
            active_box_voxels: None,
        }),
        Some(LazyVolumeEval {
            surface_band_voxels: 16.0,
            active_box_voxels: Some(([-32, -96, -32], [64, 64, 64])),
        }),
    ];
    let mut scratch = WorldgenScratch::default();
    let mut densities = vec![0_u8; FIELD_VOLUME];
    let mut materials = vec![NaturalId(0); FIELD_VOLUME];

    for preset in presets {
        let generator = TerrainGenerator::new(TerrainConfig::with_preset(0x1234_5678, preset));
        for lazy in lazy_cases {
            for &coord in &[
                ChunkCoord::new(0, 0, 0),
                ChunkCoord::new(1, -2, -1),
                ChunkCoord::new(-2, 4, 2),
                ChunkCoord::new(0, 7, 0),
            ] {
                let chunk = match lazy {
                    None => generator.generate_chunk_with(coord, &mut scratch),
                    Some(lv) => generator.generate_chunk_with_lazy_volume(coord, lv, &mut scratch),
                };
                let (fill, _) = generator.fill_lod_halo_with_lazy_volume(
                    LodCoord::l0(coord),
                    lazy,
                    &mut scratch,
                    &mut densities,
                    &mut materials,
                    true,
                    false,
                );
                let mut sampler = ProceduralL0Sampler::new(&generator).with_lazy_volume(lazy);
                let [ox, oy, oz] = coord.origin_voxel().unwrap();
                let mut saw_in = false;
                let mut saw_out = false;
                for lz in (0..32_u8).step_by(5) {
                    for ly in (0..32_u8).step_by(5) {
                        for lx in (0..32_u8).step_by(5) {
                            let wx = i128::from(ox) + i128::from(lx);
                            let wy = i128::from(oy) + i128::from(ly);
                            let wz = i128::from(oz) + i128::from(lz);
                            let from_chunk =
                                chunk.get(ChunkIndex::from_coords(lx, ly, lz).unwrap());
                            let from_sampler = sampler.sample_natural(wx, wy, wz);
                            assert_eq!(
                                from_chunk.natural, from_sampler,
                                "{preset:?} lazy={lazy:?} coord={coord:?} ({lx},{ly},{lz}) chunk vs sampler"
                            );
                            if lazy.is_none() {
                                let from_l0 = generator.sample_l0_voxel_i128(wx, wy, wz);
                                assert_eq!(
                                    from_chunk, from_l0,
                                    "{preset:?} coord={coord:?} ({lx},{ly},{lz}) chunk vs sample_l0"
                                );
                            }
                            let idx = (usize::from(lx) + FIELD_HALO)
                                + FIELD_EDGE * (usize::from(ly) + FIELD_HALO)
                                + FIELD_EDGE2 * (usize::from(lz) + FIELD_HALO);
                            assert_eq!(
                                densities[idx],
                                from_chunk.natural.density(),
                                "{preset:?} lazy={lazy:?} halo density mismatch"
                            );
                            if from_chunk.natural.is_inside() {
                                saw_in = true;
                                assert_eq!(materials[idx], from_chunk.natural.material());
                            } else {
                                saw_out = true;
                                assert_eq!(materials[idx], NaturalId(0));
                            }
                        }
                    }
                }
                if saw_in && saw_out {
                    assert_eq!(
                        fill,
                        LodHaloFill::HasSurface,
                        "{preset:?} 含穿越块不得被早退为空"
                    );
                }
            }
        }
    }

    // 补充验证 EpicOverworld 在 L1/L2 粗步长下 fill_epic_overworld_lod_halo 与 ProceduralL0Sampler 逐位一致。
    let epic = TerrainGenerator::new(TerrainConfig::with_preset(
        0x5645_5244_414E_5431,
        TerrainPreset::EpicOverworld,
    ));
    for level in [1_u8, 2_u8] {
        for lazy in lazy_cases {
            for &coord in &[ChunkCoord::new(0, 0, 0), ChunkCoord::new(1, 0, -1)] {
                let lod = LodCoord::new(level, coord);
                let _ = epic.fill_lod_halo_with_lazy_volume(
                    lod,
                    lazy,
                    &mut scratch,
                    &mut densities,
                    &mut materials,
                    true,
                    false,
                );
                let origin = lod.origin_voxel().unwrap();
                let step = i128::from(lod.step());
                let mut sampler = ProceduralL0Sampler::new(&epic).with_lazy_volume(lazy);
                for fz in (0..FIELD_EDGE).step_by(7) {
                    let wz = i128::from(origin[2]) + (fz as i128 - 2) * step;
                    for fy in (0..FIELD_EDGE).step_by(7) {
                        let wy = i128::from(origin[1]) + (fy as i128 - 2) * step;
                        for fx in (0..FIELD_EDGE).step_by(7) {
                            let wx = i128::from(origin[0]) + (fx as i128 - 2) * step;
                            let nat = sampler.sample_natural(wx, wy, wz);
                            let idx = fx + FIELD_EDGE * fy + FIELD_EDGE2 * fz;
                            assert_eq!(
                                densities[idx],
                                nat.density(),
                                "EpicOverworld L{level} lazy={lazy:?} halo density mismatch at ({wx},{wy},{wz})"
                            );
                            let expected_mat = if nat.is_inside() {
                                nat.material()
                            } else {
                                NaturalId(0)
                            };
                            assert_eq!(materials[idx], expected_mat);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn preset_3d_classification_zero_false_negatives_and_orthogonal_geometry() {
    let presets = [
        TerrainPreset::EpicOverworld,
        TerrainPreset::AlpineCanyons,
        TerrainPreset::SkyIslands,
        TerrainPreset::CavernLabyrinth,
        TerrainPreset::CanopyPillars,
    ];

    // 1. 全部 3D 预设在 L0..=L4 跨高度盒子的保守分类（含 macro/band）严格零漏判。
    for preset in presets {
        let generator =
            TerrainGenerator::new(TerrainConfig::with_preset(0x5645_5244_414E_5431, preset));
        let (min_m, max_m) = generator.non_uniform_y_bounds_m();
        assert!(min_m.is_finite() && max_m.is_finite() && max_m > min_m);
        let (m_min_m, m_max_m) = generator.macro_non_uniform_y_bounds_m_with_band(0.0);
        assert!(m_min_m >= min_m && m_max_m <= max_m);

        for level in 0..=3_u8 {
            for cy in [-12_i64, -4, -1, 0, 2, 5, 8, 12, 20] {
                for &(cx, cz) in &[(0, 0), (1, -1), (-2, 1)] {
                    let node = LodCoord::new(level, ChunkCoord::new(cx, cy, cz));
                    let full_class = generator.classify_lod_node(node);
                    let macro_class = generator.classify_macro_lod_node_with_band(node, 0.0);
                    // 单调包含不变量：非 AlwaysSolid 时宏观与全量一致
                    if macro_class != RegionClass::AlwaysSolid {
                        assert_eq!(
                            full_class, macro_class,
                            "{preset:?} {node:?} macro={macro_class:?} vs full={full_class:?}"
                        );
                    }
                    let origin = node.origin_voxel().unwrap();
                    let step = i128::from(node.step());
                    let span = i128::from(CHUNK_EDGE) * step;
                    let verify_class = |class: RegionClass, lazy: Option<LazyVolumeEval>| {
                        if class == RegionClass::MaybeSurface {
                            return;
                        }
                        let mut sampler =
                            ProceduralL0Sampler::new(&generator).with_lazy_volume(lazy);
                        for iz in 0..=4_i128 {
                            let wz =
                                i128::from(origin[2]) - 2 * step + ((span + 3 * step) * iz) / 4;
                            for iy in 0..=4_i128 {
                                let wy =
                                    i128::from(origin[1]) - 2 * step + ((span + 3 * step) * iy) / 4;
                                for ix in 0..=4_i128 {
                                    let wx = i128::from(origin[0]) - 2 * step
                                        + ((span + 3 * step) * ix) / 4;
                                    let nat = sampler.sample_natural(wx, wy, wz);
                                    match class {
                                        RegionClass::AlwaysAir | RegionClass::AlwaysWater => {
                                            assert!(
                                                !nat.is_inside(),
                                                "{preset:?} {node:?} 误判 {class:?} 在 ({wx},{wy},{wz}) 存在实心"
                                            );
                                            if lazy.is_none() {
                                                let v = generator.sample_l0_voxel_i128(wx, wy, wz);
                                                if class == RegionClass::AlwaysAir {
                                                    assert_eq!(v.liquid.0, 0);
                                                } else {
                                                    assert_eq!(v.liquid, WATER_ID);
                                                }
                                            }
                                        }
                                        RegionClass::AlwaysSolid => {
                                            assert!(
                                                nat.is_inside(),
                                                "{preset:?} {node:?} 误判 AlwaysSolid 在 ({wx},{wy},{wz}) 存在空气 (lazy={lazy:?})"
                                            );
                                        }
                                        RegionClass::MaybeSurface => {}
                                    }
                                }
                            }
                        }
                    };
                    verify_class(full_class, None);
                    verify_class(
                        macro_class,
                        Some(LazyVolumeEval {
                            surface_band_voxels: 0.0,
                            active_box_voxels: None,
                        }),
                    );
                }
            }
        }
    }

    // 2. AlpineCanyons：真实存在 > 150m（300 格）大高差山峰与低谷。
    let alpine = TerrainGenerator::new(TerrainConfig::with_preset(
        0x5645_5244_414E_5431,
        TerrainPreset::AlpineCanyons,
    ));
    let mut highest_solid_y = i128::MIN;
    let mut lowest_air_y = i128::MAX;
    for wz in (-512..=512_i128).step_by(32) {
        for wx in (-512..=512_i128).step_by(32) {
            for wy in (-120..=480_i128).step_by(8) {
                let s = alpine.sample_l0_voxel_i128(wx, wy, wz);
                if s.natural.is_inside() {
                    highest_solid_y = highest_solid_y.max(wy);
                } else {
                    lowest_air_y = lowest_air_y.min(wy);
                }
            }
        }
    }
    assert!(
        highest_solid_y - lowest_air_y >= 300,
        "AlpineCanyons 必须具备 >= 150m 高差，实得 solid_max={highest_solid_y}, air_min={lowest_air_y}"
    );

    // 3. SkyIslands：真实存在上方实心、下方纯空的悬空岛，深部为 AlwaysAir，且 3D 天光列遮挡等价并能遮挡下方。
    let sky = TerrainGenerator::new(TerrainConfig::with_preset(
        0x5645_5244_414E_5431,
        TerrainPreset::SkyIslands,
    ));
    assert_eq!(
        sky.classify_lod_node(LodCoord::l0(ChunkCoord::new(0, -10, 0))),
        RegionClass::AlwaysAir,
        "SkyIslands 底部深处必须归类为 AlwaysAir 而非实心岩床"
    );
    assert_eq!(
        sky.coarse_uniform_y_range(-400, -100),
        Some(VoxelSample::AIR),
        "SkyIslands coarse_uniform_y_range 下界必须返回纯空气"
    );
    let mut found_floating_col = None;
    'sky_search: for cz in -4..=4_i64 {
        for cx in -4..=4_i64 {
            let wx = i128::from(cx) * 32 + 16;
            let wz = i128::from(cz) * 32 + 16;
            let mut saw_air_below = false;
            let mut saw_solid_above = false;
            for wy in (-64..=280_i128).step_by(4) {
                let inside = sky.sample_l0_voxel_i128(wx, wy, wz).natural.is_inside();
                if !inside && !saw_solid_above {
                    saw_air_below = true;
                } else if inside && saw_air_below {
                    saw_solid_above = true;
                    break;
                }
            }
            if saw_solid_above {
                found_floating_col = Some((cx, cz));
                break 'sky_search;
            }
        }
    }
    let (sky_cx, sky_cz) = found_floating_col.expect("SkyIslands 必须存在下方悬空的真实浮空岛");
    let sky_blocked =
        sky.column_procedural_sky_blocked_mask(sky_cx, sky_cz, -3, Some(10), &[], [u64::MAX; 4]);
    let sky_ref = reference_col_blocked(&sky, sky_cx, sky_cz, -3, 10, &[]);
    assert_eq!(
        sky_blocked, sky_ref,
        "SkyIslands 浮空岛列 3D 天光遮挡必须与逐块 8/8 参考逐位一致"
    );
    assert!(
        sky_blocked.iter().any(|&w| w != 0),
        "SkyIslands 浮空岛必须实际遮挡其下方空域天光"
    );

    // 4. CavernLabyrinth：深地下存在真实大空腔，且满足宏观 AlwaysSolid vs 全量 MaybeSurface。
    let cavern = TerrainGenerator::new(TerrainConfig::with_preset(
        0x5645_5244_414E_5431,
        TerrainPreset::CavernLabyrinth,
    ));
    let mut found_deep_air = false;
    'cavern_search: for wz in (-128..=128_i128).step_by(8) {
        for wx in (-128..=128_i128).step_by(8) {
            for wy in (-280..=-140_i128).step_by(8) {
                if !cavern.sample_l0_voxel_i128(wx, wy, wz).natural.is_inside() {
                    found_deep_air = true;
                    break 'cavern_search;
                }
            }
        }
    }
    assert!(found_deep_air, "CavernLabyrinth 深地下必须存在真实大空腔");
    let deep_node = LodCoord::l0(ChunkCoord::new(0, -6, 0));
    assert_eq!(
        cavern.classify_macro_lod_node_with_band(deep_node, 0.0),
        RegionClass::AlwaysSolid
    );
    assert_eq!(
        cavern.classify_lod_node(deep_node),
        RegionClass::MaybeSurface
    );

    // 5. CanopyPillars：真实存在地面实心 -> 中层开放空气 -> 上层冠层实心的垂直 3D 镂空结构。
    let canopy = TerrainGenerator::new(TerrainConfig::with_preset(
        0x5645_5244_414E_5431,
        TerrainPreset::CanopyPillars,
    ));
    let mut found_canopy_overhang = false;
    'canopy_search: for wz in (-160..=160_i128).step_by(8) {
        for wx in (-160..=160_i128).step_by(8) {
            let ground = canopy.sample_l0_voxel_i128(wx, -8, wz).natural.is_inside();
            let mid_air = !canopy.sample_l0_voxel_i128(wx, 100, wz).natural.is_inside();
            let upper_solid = (180..=248_i128)
                .step_by(6)
                .any(|wy| canopy.sample_l0_voxel_i128(wx, wy, wz).natural.is_inside());
            if ground && mid_air && upper_solid {
                found_canopy_overhang = true;
                break 'canopy_search;
            }
        }
    }
    assert!(
        found_canopy_overhang,
        "CanopyPillars 必须存在地面 -> 开放空隙 -> 悬空冠层的真 3D 镂空结构"
    );

    // 6. 单调包含不变量与 band_voxels 边界/非有限防御回归（涵盖 caves=false、band=24/64/INF/MAX）。
    let cavern_no_caves = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        preset: TerrainPreset::CavernLabyrinth,
        caves: false,
        ..TerrainConfig::default()
    });
    let node_c = LodCoord::l0(ChunkCoord::new(0, -5, 0));
    assert_eq!(
        cavern_no_caves.classify_lod_node(node_c),
        RegionClass::AlwaysSolid
    );
    assert_eq!(
        cavern_no_caves.classify_macro_lod_node_with_band(node_c, 0.0),
        RegionClass::AlwaysSolid
    );

    let sky_below = LodCoord::new(1, ChunkCoord::new(0, -3, 0));
    assert_eq!(sky.classify_lod_node(sky_below), RegionClass::AlwaysAir);
    assert_eq!(
        sky.classify_macro_lod_node_with_band(sky_below, 24.0),
        RegionClass::AlwaysAir
    );

    let cavern_deep = LodCoord::new(2, ChunkCoord::new(0, -4, 0));
    assert_eq!(
        cavern.classify_lod_node(cavern_deep),
        RegionClass::AlwaysSolid
    );
    for band in [0.0_f32, 24.0, 64.0, f32::MAX, f32::INFINITY, f32::NAN] {
        assert_eq!(
            cavern.classify_macro_lod_node_with_band(cavern_deep, band),
            RegionClass::AlwaysSolid,
            "CavernLabyrinth 深岩在 band={band} 下必须保持单调包含且不得溢出"
        );
        let (bmin, bmax) = cavern.macro_non_uniform_y_bounds_m_with_band(band);
        assert!(bmin.is_finite() && bmax.is_finite() && bmax > bmin);
    }
}

#[test]
fn epic_overworld_biomes_alpine_lakes_arches_caverns_and_sky_mask() {
    let generator = TerrainGenerator::new(TerrainConfig::with_preset(
        0x5645_5244_414E_5431,
        TerrainPreset::EpicOverworld,
    ));
    let pal = generator.palette();

    let mut saw_grass = false;
    let mut saw_soil = false;
    let mut saw_rock = false;
    let mut saw_sand = false;
    let mut saw_snow = false;
    let mut saw_sea_water = false;
    let mut alpine_lake_samples: Vec<[i128; 3]> = Vec::new();
    let mut overhang_col: Option<(i64, i64)> = None;
    let mut highest_solid_y = i128::MIN;
    let mut lowest_surface_air_y = i128::MAX;

    // 1. 大尺度抽样覆盖海岸/平原/雪峰/旱漠/峡谷/高山湖与真 3D 挑檐。
    for wz in (-3072..=3072_i128).step_by(96) {
        for wx in (-3072..=3072_i128).step_by(96) {
            let mut prev_inside = true;
            let mut transitions_above_sea = 0_u32;
            for wy in (-48..=420_i128).step_by(6) {
                let s = generator.sample_l0_voxel_i128(wx, wy, wz);
                let inside = s.natural.is_inside();
                if inside {
                    highest_solid_y = highest_solid_y.max(wy);
                    let m = s.natural.material();
                    if m == pal.grass {
                        saw_grass = true;
                    } else if m == pal.soil {
                        saw_soil = true;
                    } else if m == pal.rock {
                        saw_rock = true;
                    } else if m == pal.sand {
                        saw_sand = true;
                    } else if m == pal.snow {
                        saw_snow = true;
                    }
                } else {
                    if wy >= -48 {
                        lowest_surface_air_y = lowest_surface_air_y.min(wy);
                    }
                    if s.liquid == WATER_ID {
                        if wy < 0 {
                            saw_sea_water = true;
                        } else if wy > 10 && alpine_lake_samples.len() < 128 {
                            alpine_lake_samples.push([wx, wy, wz]);
                        }
                    }
                }
                if wy >= 12 && prev_inside != inside {
                    transitions_above_sea += 1;
                }
                prev_inside = inside;
            }
            if transitions_above_sea >= 3 && overhang_col.is_none() {
                overhang_col = Some((wx.div_euclid(32) as i64, wz.div_euclid(32) as i64));
            }
        }
    }

    assert!(
        highest_solid_y - lowest_surface_air_y >= 240,
        "EpicOverworld 应具备 >= 120m 宏观高差，实得 {highest_solid_y} - {lowest_surface_air_y}"
    );
    assert!(saw_grass, "EpicOverworld 应包含草原植被带");
    assert!(saw_soil, "EpicOverworld 应包含表土层");
    assert!(saw_rock, "EpicOverworld 应包含裸岩陡崖");
    assert!(saw_sand, "EpicOverworld 应包含海滩/旱漠沙地");
    assert!(saw_snow, "EpicOverworld 应包含高海拔积雪带");
    assert!(saw_sea_water, "EpicOverworld 应包含全局海平面海洋水体");

    // 2. 非单一海平面高山湖存在，且整座湖盆与湖坝（含 caves=true）严格水密，四向水平及底部绝无悬空裸露空气。
    assert!(
        !alpine_lake_samples.is_empty(),
        "EpicOverworld 应在海平面之上存在真实高山湖水体"
    );
    let lake_p = alpine_lake_samples[0];
    let mut verified_lake_water = 0_usize;
    for wz in ((lake_p[2] - 48)..=(lake_p[2] + 48)).step_by(2) {
        for wx in ((lake_p[0] - 48)..=(lake_p[0] + 48)).step_by(2) {
            for wy in 58..=77_i128 {
                let cur = generator.sample_l0_voxel_i128(wx, wy, wz);
                if cur.liquid == WATER_ID {
                    verified_lake_water += 1;
                    for [dx, dy, dz] in [
                        [1_i128, 0, 0],
                        [-1, 0, 0],
                        [0, 0, 1],
                        [0, 0, -1],
                        [0, -1, 0],
                    ] {
                        let nb = generator.sample_l0_voxel_i128(wx + dx, wy + dy, wz + dz);
                        assert!(
                            nb.natural.is_inside() || nb.liquid == WATER_ID,
                            "高山湖体素 ({wx},{wy},{wz}) 邻接 ({dx},{dy},{dz}) 出现悬空裸露空气（含洞穴侧穿回归）"
                        );
                    }
                }
            }
        }
    }
    assert!(
        verified_lake_water > 50,
        "高山湖岸带扫描应覆盖足够水体样本，实得 {verified_lake_water}"
    );
    // 同样校验海岸海平面水体（wy < 0，含 caves=true）四向水平及底部绝不被洞穴击穿。
    let mut verified_sea_water = 0_usize;
    for wz in (-1024..=1024_i128).step_by(32) {
        for wx in (-1024..=1024_i128).step_by(32) {
            for wy in (-24..0_i128).step_by(3) {
                let cur = generator.sample_l0_voxel_i128(wx, wy, wz);
                if cur.liquid == WATER_ID {
                    verified_sea_water += 1;
                    for [dx, dy, dz] in [
                        [1_i128, 0, 0],
                        [-1, 0, 0],
                        [0, 0, 1],
                        [0, 0, -1],
                        [0, -1, 0],
                    ] {
                        let nb = generator.sample_l0_voxel_i128(wx + dx, wy + dy, wz + dz);
                        assert!(
                            nb.natural.is_inside() || nb.liquid == WATER_ID,
                            "海水体素 ({wx},{wy},{wz}) 邻接 ({dx},{dy},{dz}) 出现悬空裸露空气（海岸洞穴侧穿回归）"
                        );
                    }
                }
            }
        }
    }
    assert!(
        verified_sea_water > 50,
        "海岸带水密性扫描应覆盖足够海水样本，实得 {verified_sea_water}"
    );
    // 对首个命中的高山湖区块验证保守分类与区块生成不误判为 AlwaysAir。
    let lake_chunk = ChunkCoord::new(
        lake_p[0].div_euclid(32) as i64,
        lake_p[1].div_euclid(32) as i64,
        lake_p[2].div_euclid(32) as i64,
    );
    assert_eq!(
        generator.classify_lod_node(LodCoord::l0(lake_chunk)),
        RegionClass::MaybeSurface,
        "包含高山湖水面的 L0 区块不得被保守分类误判为单态空气"
    );
    let generated_lake = generator.generate_chunk(lake_chunk);
    let local_idx = ChunkIndex::from_coords(
        lake_p[0].rem_euclid(32) as u8,
        lake_p[1].rem_euclid(32) as u8,
        lake_p[2].rem_euclid(32) as u8,
    )
    .unwrap();
    assert_eq!(
        generated_lake.get(local_idx).liquid,
        WATER_ID,
        "高山湖区块列缓存生成路径必须与逐点采样水体逐位一致"
    );

    // 2b. 全局垂直带 [-70m, +264m] 内的局部区间算术剪枝必须在 L0..=L2 上真实生效（绝不空转），且小盒零漏判。
    let mut pruned_air_in_band = 0_usize;
    let mut pruned_solid_in_band = 0_usize;
    for level in 0..=2_u8 {
        for cz in -3..=3_i64 {
            for cx in -3..=3_i64 {
                for cy in [-2_i64, 3, 6, 10] {
                    let node = LodCoord::new(level, ChunkCoord::new(cx, cy, cz));
                    let (min_m, max_m) = (
                        node.coord.y as f32 * node.size_meters(),
                        (node.coord.y + 1) as f32 * node.size_meters(),
                    );
                    if min_m >= -60.0 && max_m <= 250.0 {
                        match generator.classify_macro_lod_node_with_band(node, 0.0) {
                            RegionClass::AlwaysAir => pruned_air_in_band += 1,
                            RegionClass::AlwaysSolid => pruned_solid_in_band += 1,
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    assert!(
        pruned_air_in_band > 0 && pruned_solid_in_band > 0,
        "EpicOverworld 全局垂直带内必须存在真实局部天空与深岩剪枝，实得 air={pruned_air_in_band}, solid={pruned_solid_in_band}"
    );
    // 边长 <= 16 格小盒（含挑檐/山脉/湖坝区）密集逐格零漏判验证。
    for &(bx, by, bz) in &[
        (0_i128, 120, 0),
        (512, 40, -512),
        (lake_p[0] - 8, 64, lake_p[2] - 8),
        (-1024, -40, 768),
    ] {
        let bmin = [bx, by, bz];
        let bmax = [bx + 12, by + 12, bz + 12];
        let cls = generator.classify_voxel_box(bmin, bmax);
        if cls != RegionClass::MaybeSurface {
            for wz in bmin[2]..bmax[2] {
                for wy in bmin[1]..bmax[1] {
                    for wx in bmin[0]..bmax[0] {
                        let v = generator.sample_l0_voxel_i128(wx, wy, wz);
                        match cls {
                            RegionClass::AlwaysAir => {
                                assert!(!v.natural.is_inside() && v.liquid.0 == 0);
                            }
                            RegionClass::AlwaysWater => {
                                assert!(!v.natural.is_inside() && v.liquid == WATER_ID);
                            }
                            RegionClass::AlwaysSolid => assert!(v.natural.is_inside()),
                            RegionClass::MaybeSurface => {}
                        }
                    }
                }
            }
        }
    }

    // 3. 真 3D 宏观悬垂/拱门存在（关闭洞穴仍存在真实多段空气-岩石交替），且 3D 天光列遮挡与逐块 8/8 参考逐位一致。
    let mut macro_cfg =
        TerrainConfig::with_preset(0x5645_5244_414E_5431, TerrainPreset::EpicOverworld);
    macro_cfg.caves = false;
    let macro_gen = TerrainGenerator::new(macro_cfg);
    let mut macro_overhang_col: Option<(i64, i64)> = None;
    'macro_oh: for wz in (-3072..=3072_i128).step_by(64) {
        for wx in (-3072..=3072_i128).step_by(64) {
            let mut prev_in = true;
            let mut trans = 0_u32;
            for wy in (16..=400_i128).step_by(4) {
                let inside = macro_gen
                    .sample_l0_voxel_i128(wx, wy, wz)
                    .natural
                    .is_inside();
                if prev_in != inside {
                    trans += 1;
                }
                prev_in = inside;
            }
            if trans >= 3 {
                macro_overhang_col = Some((wx.div_euclid(32) as i64, wz.div_euclid(32) as i64));
                break 'macro_oh;
            }
        }
    }
    let (oh_cx, oh_cz) = macro_overhang_col
        .or(overhang_col)
        .expect("EpicOverworld 关闭洞穴后仍应存在真实宏观 3D 挑檐/拱门悬空结构");
    assert!(
        macro_overhang_col.is_some(),
        "EpicOverworld 宏观场（caves=false）必须存在真实 3D 挑檐/拱门"
    );
    let blocked =
        generator.column_procedural_sky_blocked_mask(oh_cx, oh_cz, 0, Some(12), &[], [u64::MAX; 4]);
    let reference = reference_col_blocked(&generator, oh_cx, oh_cz, 0, 12, &[]);
    assert_eq!(
        blocked, reference,
        "EpicOverworld 悬挑列 3D 天光遮挡必须与 8/8 参考逐位一致"
    );
    // 额外校验含陡崖法向的 L0 区块缓存生成与逐点采样逐位一致。
    let cliff_chunk = ChunkCoord::new(oh_cx, 4, oh_cz);
    let cliff_data = generator.generate_chunk(cliff_chunk);
    for lz in (0..32_u8).step_by(4) {
        for ly in (0..32_u8).step_by(4) {
            for lx in (0..32_u8).step_by(4) {
                let idx = ChunkIndex::from_coords(lx, ly, lz).unwrap();
                let wx = i128::from(cliff_chunk.x) * 32 + i128::from(lx);
                let wy = i128::from(cliff_chunk.y) * 32 + i128::from(ly);
                let wz = i128::from(cliff_chunk.z) * 32 + i128::from(lz);
                assert_eq!(
                    cliff_data.get(idx),
                    generator.sample_l0_voxel_i128(wx, wy, wz),
                    "EpicOverworld 34x34 邻列法向缓存生成必须与逐点采样逐位一致"
                );
            }
        }
    }

    // 4. 多层地下洞穴存在且服从惰性体积宏观 AlwaysSolid / 全量 MaybeSurface 单调契约。
    let mut found_deep_cave = false;
    'deep_cave: for wz in (-256..=256_i128).step_by(8) {
        for wx in (-256..=256_i128).step_by(8) {
            for wy in (-220..=-144_i128).step_by(6) {
                if !generator
                    .sample_l0_voxel_i128(wx, wy, wz)
                    .natural
                    .is_inside()
                {
                    found_deep_cave = true;
                    break 'deep_cave;
                }
            }
        }
    }
    assert!(
        found_deep_cave,
        "EpicOverworld 深地下必须存在真实连通洞穴空腔"
    );
    let deep_node = LodCoord::l0(ChunkCoord::new(0, -6, 0));
    assert_eq!(
        generator.classify_macro_lod_node_with_band(deep_node, 0.0),
        RegionClass::AlwaysSolid
    );
    assert_eq!(
        generator.classify_lod_node(deep_node),
        RegionClass::MaybeSurface
    );
}
