use std::collections::HashMap;

use super::*;

fn assert_strict_partition(tree: &LodTree) {
    let roots = tree.roots.expect("roots must exist after update");
    let desired = tree.desired();
    assert!(!desired.is_empty(), "desired cut cannot be empty");

    // 1. 任意两叶互不为祖先或后代（0 重叠）。
    for &leaf in desired {
        let mut p = leaf;
        while p.level < roots.level {
            p = p.parent();
            assert!(
                !desired.contains(&p),
                "leaf {leaf:?} overlaps ancestor {p:?}"
            );
        }
    }

    // 2. 所有叶子体积并集严格等于全部根节点体积并集（0 空洞）。
    let top_vol_units = (roots.max[0] - roots.min[0] + 1) as i128
        * (roots.max[1] - roots.min[1] + 1) as i128
        * (roots.max[2] - roots.min[2] + 1) as i128;
    let expected_l0_units = top_vol_units * (1_i128 << (3 * roots.level));

    let mut actual_l0_units = 0_i128;
    for &leaf in desired {
        let span = 1_i64 << leaf.level;
        let root_anc = {
            let mut cur = leaf;
            while cur.level < roots.level {
                cur = cur.parent();
            }
            cur
        };
        assert!(
            root_anc.coord.x >= roots.min[0]
                && root_anc.coord.x <= roots.max[0]
                && root_anc.coord.y >= roots.min[1]
                && root_anc.coord.y <= roots.max[1]
                && root_anc.coord.z >= roots.min[2]
                && root_anc.coord.z <= roots.max[2],
            "leaf {leaf:?} escaped root bounds {roots:?}"
        );
        actual_l0_units += (span as i128).pow(3);
    }
    assert_eq!(
        actual_l0_units, expected_l0_units,
        "leaf volume sum must equal root volume sum"
    );

    // 对小视距额外逐 L0 体素格穷举确认精确覆盖 1 次（0 重叠、0 空洞）。
    if expected_l0_units <= 64_000 {
        let mut counts: HashMap<ChunkCoord, usize> = HashMap::new();
        for &leaf in desired {
            let factor = 1_i64 << leaf.level;
            for dz in 0..factor {
                for dy in 0..factor {
                    for dx in 0..factor {
                        let c = ChunkCoord::new(
                            leaf.coord.x * factor + dx,
                            leaf.coord.y * factor + dy,
                            leaf.coord.z * factor + dz,
                        );
                        *counts.entry(c).or_insert(0) += 1;
                    }
                }
            }
        }
        assert_eq!(counts.len() as i128, expected_l0_units);
        assert!(counts.values().all(|&n| n == 1));
    }
}

fn boxes_overlap(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> bool {
    a_min[0] < b_max[0]
        && a_max[0] > b_min[0]
        && a_min[1] < b_max[1]
        && a_max[1] > b_min[1]
        && a_min[2] < b_max[2]
        && a_max[2] > b_min[2]
}

#[test]
fn octree_cut_partitions_root_grid_with_zero_overlaps_and_zero_holes() {
    let mut tree = LodTree::default();
    for quality in [LodQuality::Low, LodQuality::Medium, LodQuality::High] {
        for max_lod in 0..=MAX_LOD_LEVEL {
            let r = if max_lod == 0 { 2 } else { 3 };
            for pos in [
                [8.0, 15.5, 8.0],
                [312.0, 42.0, -240.0],
                [-120.0, -40.0, 515.0],
            ] {
                let view = LodViewParams {
                    camera_pos: pos,
                    fov_y_rad: 70.0_f32.to_radians(),
                    max_lod,
                    quality,
                    sse_threshold_override: None,
                    root_radius: r,
                };
                tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
                    RegionClass::MaybeSurface
                });
                assert_strict_partition(&tree);
            }
        }
    }

    // 真机 2048m (L4, r=8) 体积和严格一致且包含 L0..=L4。
    let mut full_tree = LodTree::default();
    let full_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: 70.0_f32.to_radians(),
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 8,
    };
    full_tree.update(full_view, LodContentBounds::unbounded(), |_, _, _| {
        RegionClass::MaybeSurface
    });
    assert_strict_partition(&full_tree);
    for lvl in 0..=4 {
        assert!(
            full_tree.desired().iter().any(|l| l.level == lvl),
            "2048m Cut 应包含 L{lvl} 叶子"
        );
    }
}

#[test]
fn canonical_render_cut_has_zero_roaming_inflation() {
    // 复现用户 F10 场景坐标周边 48m 闭环漫游：移除 0.75x 滞回后，回到原坐标时
    // desired 与 desired_l0 必须与冷启动初始 Cut 100% 逐项一致（0% 膨胀）。
    let make_view = |pos: [f32; 3]| LodViewParams {
        camera_pos: pos,
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 8,
    };
    let origin = [-9.10, 6.64, -71.00];
    let mut tree = LodTree::default();
    tree.update(
        make_view(origin),
        LodContentBounds::unbounded(),
        |_, _, _| RegionClass::MaybeSurface,
    );
    assert_strict_partition(&tree);
    let baseline_desired = tree.desired().clone();
    let baseline_l0 = tree.desired_l0().clone();

    let loop_path = [
        [-9.10 + 48.0, 6.64, -71.00],
        [-9.10 + 48.0, 6.64, -71.00 + 48.0],
        [-9.10 - 48.0, 6.64, -71.00 + 48.0],
        [-9.10 - 48.0, 6.64, -71.00 - 48.0],
        origin,
    ];
    for pos in loop_path {
        tree.update(make_view(pos), LodContentBounds::unbounded(), |_, _, _| {
            RegionClass::MaybeSurface
        });
        assert_strict_partition(&tree);
    }

    assert_eq!(
        *tree.desired(),
        baseline_desired,
        "漫游回到原位后 Render Cut 不得残留任何滞回膨胀节点"
    );
    assert_eq!(*tree.desired_l0(), baseline_l0);
}

#[test]
fn omnidirectional_sse_splits_equally_along_all_six_axes() {
    let view = LodViewParams {
        camera_pos: [0.0; 3],
        max_lod: 2,
        root_radius: 5,
        ..LodViewParams::default()
    };
    let mut tree = LodTree::default();
    let mut classify = |_, _, _| RegionClass::MaybeSurface;
    tree.update(view, LodContentBounds::unbounded(), &mut classify);
    // 45°、Medium（τ = 0.007）时 L1 细分距离约 172.4m，六个方向都在同一距离跨越阈值。
    for axis in 0..3 {
        for (offset, split) in [(5, true), (-6, true), (6, false), (-7, false)] {
            let mut coord = [0; 3];
            coord[axis] = offset;
            let probe = LodCoord::new(1, ChunkCoord::new(coord[0], coord[1], coord[2]));
            assert_eq!(tree.is_split(probe), split, "{probe:?}");
            assert_eq!(tree.is_desired(probe), !split, "{probe:?}");
        }
    }
    assert_strict_2_to_1_balance_and_tables(&tree, &mut classify);
    assert!(
        tree.update(view, LodContentBounds::unbounded(), classify)
            .is_empty()
    );
}

#[test]
fn subdivision_strictly_obeys_unified_sse_without_forced_near_l0_ring() {
    // 验证拆除强制近身 L0 圈特权后，近距节点仅在满足 SSE 判据时细分（Low 档 + 较宽 FOV 同样满足站立脚下 L0，
    // 而宽松归一化 SSE 阈值下未达标的邻近节点不再被强制拉入 L0）。
    let mut wide_low_tree = LodTree::default();
    let wide_low_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: 110.0_f32.to_radians(),
        max_lod: 4,
        quality: LodQuality::Low,
        sse_threshold_override: None,
        root_radius: 8,
    };
    wide_low_tree.update(wide_low_view, LodContentBounds::unbounded(), |_, _, _| {
        RegionClass::MaybeSurface
    });
    assert_strict_partition(&wide_low_tree);
    assert!(wide_low_tree.contains_l0(ChunkCoord::new(0, 0, 0)));
    assert!(wide_low_tree.contains_l0(ChunkCoord::new(0, 0, 1)));

    // 宽松归一化 SSE 阈值（τ = 0.25, 45° FOV => L1 细分距离 ~4.83m）：
    // 距相机 8m 的 L1(-1, 0, 0) 不满足 SSE > 0.25，不再受强制 L0 圈特权影响。
    let mut strict_sse_tree = LodTree::default();
    let strict_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        max_lod: 4,
        quality: LodQuality::Low,
        sse_threshold_override: Some(0.25),
        root_radius: 4,
    };
    strict_sse_tree.update(strict_view, LodContentBounds::unbounded(), |_, _, _| {
        RegionClass::MaybeSurface
    });
    assert_strict_partition(&strict_sse_tree);
    assert!(
        strict_sse_tree.contains_l0(ChunkCoord::new(0, 0, 0)),
        "相机所在块仍因极近距离自然细分为 L0"
    );
    assert!(
        !strict_sse_tree.contains_l0(ChunkCoord::new(-1, 0, 0)),
        "SSE 未达阈值时不得存在强制近身 L0 圈特权"
    );
}

#[test]
fn incremental_diff_matches_desired_across_multi_step_moves() {
    let mut tree = LodTree::default();
    let mut incremental = HashSet::new();
    let steps = [
        ([8.0, 15.5, 8.0], 4, LodQuality::Medium),
        ([24.0, 15.5, -16.0], 4, LodQuality::Medium),
        ([128.0, 48.0, -190.0], 4, LodQuality::Medium),
        ([128.0, 48.0, -190.0], 4, LodQuality::High),
        ([140.0, 48.0, -210.0], 3, LodQuality::Low),
        ([-80.0, 10.0, 320.0], 0, LodQuality::Medium),
        ([8.0, 15.5, 8.0], 4, LodQuality::Medium),
    ];

    for (pos, max_lod, quality) in steps {
        let view = LodViewParams {
            camera_pos: pos,
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            max_lod,
            quality,
            sse_threshold_override: None,
            root_radius: 4,
        };
        let diff = tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
            RegionClass::MaybeSurface
        });
        assert_strict_partition(&tree);

        let added_set: HashSet<LodCoord> = diff.added.iter().copied().collect();
        let removed_set: HashSet<LodCoord> = diff.removed.iter().copied().collect();
        assert_eq!(added_set.len(), diff.added.len(), "added 不得重复");
        assert_eq!(removed_set.len(), diff.removed.len(), "removed 不得重复");
        assert!(
            added_set.is_disjoint(&removed_set),
            "added/removed 必须互斥"
        );

        for lod in diff.removed {
            assert!(
                incremental.remove(&lod),
                "removed 节点 {lod:?} 原本必须存在"
            );
        }
        for lod in diff.added {
            assert!(incremental.insert(lod), "added 节点 {lod:?} 原本不得存在");
        }
        assert_eq!(
            incremental,
            *tree.desired(),
            "增量集合必须与 desired 100% 一致"
        );
        assert_eq!(
            tree.desired()
                .iter()
                .filter(|l| l.level == 0)
                .map(|l| l.coord)
                .collect::<HashSet<_>>(),
            *tree.desired_l0()
        );
    }
}

#[test]
fn terrain_band_pruning_stops_deep_rock_subdivision_at_l4() {
    let generator = worldgen::TerrainGenerator::new(worldgen::TerrainConfig::default());
    let (gen_min_y, gen_max_y) = generator.non_uniform_y_bounds_m();
    let content = LodContentBounds::y_band(gen_min_y, gen_max_y);
    let view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 8,
    };
    let mut clean_tree = LodTree::default();
    clean_tree.update(view, content, |_, min_m, max_m| {
        generator.classify_region(min_m, max_m)
    });
    assert_strict_partition(&clean_tree);

    // 严格位于生成器非均匀带之下（扣除粗块正侧 Halo 后仍深埋纯岩区）且无脏块时，绝不能继续细分。
    let dirty_l3 = LodCoord::new(3, ChunkCoord::new(0, -2, 0));
    assert!(
        clean_tree.is_desired(dirty_l3),
        "深岩带外 L3(0,-2,0) (y∈[-256,-128)) 必须停留在 L3 不细分"
    );
    for &leaf in clean_tree.desired() {
        let max_y = (leaf.coord.y + 1) as f32 * leaf.size_meters();
        if max_y <= -128.0 {
            assert!(
                leaf.level >= 3,
                "深岩带外节点 {leaf:?} (max_y={max_y} <= -128.0) 不得细化到 L3 以下"
            );
        }
    }

    // 若该深岩带内存在脏块，则必须允许继续细分以承载玩家编辑。
    let dirty_l2 = LodCoord::new(2, ChunkCoord::new(0, -3, 0));
    let mut dirty_tree = LodTree::default();
    dirty_tree.update(view, content, |node, min_m, max_m| {
        if dirty_l2.has_ancestor(node) || node == dirty_l2 {
            RegionClass::MaybeSurface
        } else {
            generator.classify_region(min_m, max_m)
        }
    });
    assert!(!dirty_tree.is_desired(dirty_l3));
}

#[test]
fn dirty_chunks_use_uniform_1x_sse_and_bypass_terrain_band_pruning() {
    let generator = worldgen::TerrainGenerator::new(worldgen::TerrainConfig::default());
    let content = terrain_content_bounds(&generator);
    // (a) 生成器非均匀带内：节点 L1(0, 0, -10) 在 z ∈ [-320, -288]，距相机 z=8 为 d=296m；
    // 无论干净还是含脏块均按统一 1.0x 归一化 SSE (≈ 0.00408 <= 0.007) 保持 L1；近距节点也遵循同一 1.0x 阈值。
    let far_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -10));
    let view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 8,
    };

    let mut clean_tree = LodTree::default();
    clean_tree.update(view, content, |_, min_m, max_m| {
        generator.classify_region(min_m, max_m)
    });
    assert!(clean_tree.is_desired(far_l1), "296m 处干净节点应停留在 L1");

    let mut dirty_tree = LodTree::default();
    dirty_tree.update(view, content, |node, min_m, max_m| {
        if far_l1.has_ancestor(node) || node == far_l1 {
            RegionClass::MaybeSurface
        } else {
            generator.classify_region(min_m, max_m)
        }
    });
    assert_strict_partition(&dirty_tree);
    assert!(
        dirty_tree.is_desired(far_l1),
        "296m 处含脏块节点应与干净节点使用相同 1.0x SSE 阈值停留在 L1"
    );
    assert_eq!(clean_tree.desired(), dirty_tree.desired());

    // (b) 生成器带外（高空塔楼 & 深岩矿井）：纯有限边界下区外零 L4 粗根；
    // 边界扩展纳入高空区时，干净高空节点由 AlwaysAir 停留在 L4，含脏块时绕过裁剪继续细分。
    let sky_view = LodViewParams {
        camera_pos: [8.0, 220.0, 8.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 8,
    };
    let sky_l4 = LodCoord::new(4, ChunkCoord::new(0, 1, 0)); // y ∈ [256, 512)
    let sky_l3 = LodCoord::new(3, ChunkCoord::new(0, 2, 0)); // y ∈ [256, 384)

    let mut strict_sky = LodTree::default();
    strict_sky.update(sky_view, content, |_, min_m, max_m| {
        generator.classify_region(min_m, max_m)
    });
    assert_strict_partition(&strict_sky);
    assert!(
        !strict_sky.is_desired(sky_l4),
        "严格有限 Y 边界外的高空 L4(0,1,0) 不得生成多余区外粗根"
    );

    let expanded_sky_content = content.merge_axis(1, Some((256.0, 384.0)));
    let mut clean_sky = LodTree::default();
    clean_sky.update(sky_view, expanded_sky_content, |_, min_m, max_m| {
        generator.classify_region(min_m, max_m)
    });
    assert_strict_partition(&clean_sky);
    assert!(
        clean_sky.is_desired(sky_l4),
        "已纳入边界的干净高空 L4(0,1,0) 应由 AlwaysAir 裁剪停留在 L4"
    );

    let mut dirty_sky = LodTree::default();
    dirty_sky.update(sky_view, expanded_sky_content, |node, min_m, max_m| {
        if sky_l3.has_ancestor(node) || node == sky_l3 {
            RegionClass::MaybeSurface
        } else {
            generator.classify_region(min_m, max_m)
        }
    });
    assert_strict_partition(&dirty_sky);
    assert!(
        !dirty_sky.is_desired(sky_l4) && !dirty_sky.is_desired(sky_l3),
        "高空带外含脏块节点必须绕过 AlwaysAir 裁剪并继续细分"
    );

    let deep_l3 = LodCoord::new(3, ChunkCoord::new(0, -2, 0)); // y ∈ [-256, -128)
    let deep_l2 = LodCoord::new(2, ChunkCoord::new(0, -3, 0));
    let mut clean_deep = LodTree::default();
    clean_deep.update(view, content, |_, min_m, max_m| {
        generator.classify_region(min_m, max_m)
    });
    assert!(clean_deep.is_desired(deep_l3));

    let mut dirty_deep = LodTree::default();
    dirty_deep.update(
        view,
        content.merge_axis(1, Some((-256.0, -128.0))),
        |node, min_m, max_m| {
            if deep_l2.has_ancestor(node) || node == deep_l2 {
                RegionClass::MaybeSurface
            } else {
                generator.classify_region(min_m, max_m)
            }
        },
    );
    assert_strict_partition(&dirty_deep);
    assert!(
        !dirty_deep.is_desired(deep_l3),
        "深岩带外含脏块节点必须绕过 AlwaysSolid 裁剪并继续细分"
    );
}

#[test]
fn from_focus_preserves_explicit_projection_without_fabricating_from_radius() {
    let small = LodViewParams::from_focus(
        ChunkCoord::new(1, 2, -3),
        0,
        DEFAULT_FOV_Y_RAD,
        4,
        LodQuality::Medium,
    );
    let large = LodViewParams::from_focus(
        ChunkCoord::new(1, 2, -3),
        12,
        DEFAULT_FOV_Y_RAD,
        4,
        LodQuality::Medium,
    );
    assert_eq!(small.fov_y_rad, DEFAULT_FOV_Y_RAD);
    assert_eq!(large.fov_y_rad, DEFAULT_FOV_Y_RAD);
    assert_eq!(small.sse_threshold_override, None);
    assert_eq!(large.sse_threshold_override, None);
    assert_eq!(small.root_radius, 0);
    assert_eq!(large.root_radius, 12);
}

#[test]
fn wide_fov_maintains_2_to_1_balance_and_transition_spec_matches_finer_neighbors() {
    let generator = worldgen::TerrainGenerator::new(worldgen::TerrainConfig::default());
    let content = terrain_content_bounds(&generator);
    let mut tree = LodTree::default();
    let view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: 110.0_f32.to_radians(),
        max_lod: 4,
        quality: LodQuality::Low,
        sse_threshold_override: None,
        root_radius: 4,
    };
    tree.update(view, content, |_, min_m, max_m| {
        generator.classify_region(min_m, max_m)
    });
    assert_strict_partition(&tree);

    // 所有非均匀节点与同级/父级邻接面均满足 2:1 平衡且 transition_spec 一致。
    for &leaf in tree.desired() {
        let (min_m, max_m) = node_bounds_m(leaf);
        if leaf.level == 0 || !generator.classify_region(min_m, max_m).may_have_surface() {
            continue;
        }
        let spec = tree.transition_spec(leaf);
        for (face, dir) in TRANSITION_FACE_DIRS {
            let Some(nb_c) = leaf.coord.offset(dir[0], dir[1], dir[2]) else {
                continue;
            };
            let nb_same = LodCoord::new(leaf.level, nb_c);
            let has_finer = (spec.faces & face.bit()) != 0;
            assert_eq!(
                has_finer,
                tree.is_split(nb_same),
                "leaf {leaf:?} face {face:?} transition bit mismatch"
            );
            if has_finer {
                // 邻接细面上的 4 个子块必须停在 level - 1，绝不允许跳到 level - 2
                for child in nb_same.children() {
                    let touches_leaf = (dir[0] == 0
                        || (child.coord.x & 1) == i64::from(dir[0] < 0))
                        && (dir[1] == 0 || (child.coord.y & 1) == i64::from(dir[1] < 0))
                        && (dir[2] == 0 || (child.coord.z & 1) == i64::from(dir[2] < 0));
                    if touches_leaf {
                        assert!(
                            !tree.is_split(child),
                            "2:1 balance violated: {leaf:?} borders split child {child:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn o1_altitude_parity_at_4000m_and_minus_1000m_matches_ground_without_root_bloat() {
    let base_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 8,
    };
    // L4 根边长 256m（16 个 L0 块）：+16 根 (+4096m ≈ +4000m 浮空岛) 与 -4 根 (-1024m ≈ -1000m 深地)
    // 保持精确八叉树对齐，验证相对 LOD Cut 与根数 100% 一致。
    let normalize_cut = |tree: &LodTree, root_shift_y: i64| -> HashSet<LodCoord> {
        tree.desired()
            .iter()
            .map(|&lod| {
                let level_shift = root_shift_y << (4 - lod.level);
                LodCoord::new(
                    lod.level,
                    ChunkCoord::new(lod.coord.x, lod.coord.y - level_shift, lod.coord.z),
                )
            })
            .collect()
    };

    // 1. 相同编辑浮岛/地堡结构分别置于 y=+15.5m、y=+4111.5m（默认地表在 0m 之外）、y=-1008.5m：
    let default_gen = worldgen::TerrainGenerator::new(worldgen::TerrainConfig::default());
    let island_l0_base = [
        ChunkCoord::new(0, 0, 0),
        ChunkCoord::new(1, 0, 0),
        ChunkCoord::new(0, 1, 0),
    ];
    let build_island_tree = |root_shift_y: i64, gen_band: Option<(f32, f32)>| {
        let y_shift_m = root_shift_y as f32 * 256.0;
        let l0_shift_y = root_shift_y * 16;
        let edited_boxes: Vec<([f32; 3], [f32; 3])> = island_l0_base
            .iter()
            .map(|c| node_bounds_m(LodCoord::l0(ChunkCoord::new(c.x, c.y + l0_shift_y, c.z))))
            .collect();
        let view = LodViewParams {
            camera_pos: [
                base_view.camera_pos[0],
                base_view.camera_pos[1] + y_shift_m,
                base_view.camera_pos[2],
            ],
            ..base_view
        };
        let root_size_m = CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
        let rcy = (view.camera_pos[1] / root_size_m).floor() as i64;
        let win = (
            rcy.saturating_sub(view.root_radius) as f32 * root_size_m,
            (rcy.saturating_add(view.root_radius) + 1) as f32 * root_size_m,
        );
        let active_y = LodContentBounds::union_intervals_in_window(
            win,
            [gen_band, Some((0.0 + y_shift_m, 32.0 + y_shift_m))],
        );
        let content = LodContentBounds::from_axes(None, active_y, None);
        let mut tree = LodTree::default();
        tree.update(view, content, |_, min_m, max_m| {
            if edited_boxes
                .iter()
                .any(|&(bmin, bmax)| boxes_overlap(min_m, max_m, bmin, bmax))
            {
                RegionClass::MaybeSurface
            } else {
                RegionClass::AlwaysAir
            }
        });
        assert_strict_partition(&tree);
        tree
    };

    let ground_island = build_island_tree(0, None);
    // 高空 +4111.5m 即使同时带有默认地表 generator_y([-63m, +16.3m])，由于超出 2048m 垂直视窗，
    // 也绝不膨胀成 18 层根栈，而是与地面基准完全一致的 1 层根栈（289 根 vs 旧版 5202 根）。
    let sky_island = build_island_tree(16, Some(default_gen.non_uniform_y_bounds_m()));
    let deep_bunker = build_island_tree(-4, None);

    assert_eq!(ground_island.root_y_span(), Some((0, 0)));
    assert_eq!(sky_island.root_y_span(), Some((16, 16)));
    assert_eq!(deep_bunker.root_y_span(), Some((-4, -4)));
    assert_eq!(ground_island.root_count(), sky_island.root_count());
    assert_eq!(ground_island.root_count(), deep_bunker.root_count());
    assert_eq!(
        normalize_cut(&ground_island, 0),
        normalize_cut(&sky_island, 16)
    );
    assert_eq!(
        normalize_cut(&ground_island, 0),
        normalize_cut(&deep_bunker, -4)
    );

    // 2. 精确非对齐坐标 y=+4,000.0m 与 y=-1,000.0m 同样满足严格 3D 划分且垂直根栈紧致（<= 2 层）。
    for exact_y in [4_000.0_f32, -1_000.0_f32] {
        let cy = (exact_y / 16.0).floor() as i64;
        let (ed_min, ed_max) = node_bounds_m(LodCoord::l0(ChunkCoord::new(0, cy, 0)));
        let view = LodViewParams {
            camera_pos: [8.0, exact_y, 8.0],
            ..base_view
        };
        let root_size_m = CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
        let rcy = (view.camera_pos[1] / root_size_m).floor() as i64;
        let win = (
            rcy.saturating_sub(view.root_radius) as f32 * root_size_m,
            (rcy.saturating_add(view.root_radius) + 1) as f32 * root_size_m,
        );
        let active_y = LodContentBounds::union_intervals_in_window(
            win,
            [
                (exact_y > 0.0).then(|| default_gen.non_uniform_y_bounds_m()),
                Some((cy as f32 * 16.0, (cy + 1) as f32 * 16.0)),
            ],
        );
        let mut tree = LodTree::default();
        tree.update(
            view,
            LodContentBounds::from_axes(None, active_y, None),
            |_, min_m, max_m| {
                if boxes_overlap(min_m, max_m, ed_min, ed_max) {
                    RegionClass::MaybeSurface
                } else {
                    RegionClass::AlwaysAir
                }
            },
        );
        assert_strict_partition(&tree);
        let (ry_min, ry_max) = tree.root_y_span().unwrap();
        assert!(
            ry_max - ry_min < 2,
            "y={exact_y}m 垂直根栈不得膨胀，实得 ry={ry_min}..={ry_max}"
        );
        assert!(
            tree.contains_l0(ChunkCoord::new(0, cy, 0)),
            "y={exact_y}m 相机处编辑块必须正常细分至 L0"
        );
    }
}

#[test]
fn vertical_infinite_tower_clamps_xz_roots_and_slides_vertically() {
    // 无尽垂直高塔：X ∈ [0, 256), Z ∈ [0, 256) 严格有界，Y = None 垂直无界随相机滑动。
    let content = LodContentBounds::from_axes(Some((0.0, 256.0)), None, Some((0.0, 256.0)));
    let r = 4_i64;
    let mut tree = LodTree::default();

    for &(cam_x, cam_y, cam_z) in &[
        (2.0_f32, 16.0_f32, 2.0_f32),
        (128.0, 2_048.0, 128.0),
        (250.0, -1_536.0, 250.0),
    ] {
        let view = LodViewParams {
            camera_pos: [cam_x, cam_y, cam_z],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            max_lod: 4,
            quality: LodQuality::Medium,
            sse_threshold_override: None,
            root_radius: r,
        };
        tree.update(view, content, |_, _, _| RegionClass::MaybeSurface);
        assert_strict_partition(&tree);

        let rcy = (cam_y / 256.0).floor() as i64;
        assert_eq!(
            tree.root_axis_span(0),
            Some((0, 0)),
            "X 有限边界 [0, 256) 外不得生成任何 L4 粗根"
        );
        assert_eq!(
            tree.root_axis_span(2),
            Some((0, 0)),
            "Z 有限边界 [0, 256) 外不得生成任何 L4 粗根"
        );
        assert_eq!(
            tree.root_axis_span(1),
            Some((rcy - r, rcy + r)),
            "Y 无界轴必须随相机垂直视窗滑动"
        );
        assert_eq!(tree.root_count(), (2 * r + 1) as usize);

        for &leaf in tree.desired() {
            let (min_m, max_m) = node_bounds_m(leaf);
            assert!(
                min_m[0] >= 0.0 && max_m[0] <= 256.0 && min_m[2] >= 0.0 && max_m[2] <= 256.0,
                "叶子 {leaf:?} 越出塔身 X/Z 有限边界: min={min_m:?}, max={max_m:?}"
            );
        }
        let cam_chunk = view.focus_chunk();
        assert!(
            tree.contains_l0(cam_chunk),
            "相机所在塔身区块 {cam_chunk:?} 必须正常细分至 L0"
        );
    }

    // 相机飞离塔身水平视窗之外后，根网格清空且增量 diff 精确移除全部旧叶。
    let far_view = LodViewParams {
        camera_pos: [10_000.0, 16.0, 10_000.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: r,
    };
    let prev_len = tree.desired().len();
    let diff = tree.update(far_view, content, |_, _, _| RegionClass::MaybeSurface);
    assert_eq!(tree.root_count(), 0);
    assert!(tree.desired().is_empty());
    assert!(tree.desired_l0().is_empty());
    assert!(diff.added.is_empty());
    assert_eq!(diff.removed.len(), prev_len);
}

#[test]
fn single_axis_infinite_train_clamps_yz_and_slides_along_x() {
    // 单轴无尽列车：X = None 沿铁轨无界滑动，Y ∈ [0, 64)、Z ∈ [-64, 64) 严格有限。
    let base_content = LodContentBounds::from_axes(None, Some((0.0, 64.0)), Some((-64.0, 64.0)));
    // merge_box 应保留 X = None 无界，同时将有限轴扩展至额外编辑盒（跨越 ry=0..=1 两层 L4 根）。
    let merged = base_content.merge_box([-500.0, 0.0, -32.0], [500.0, 300.0, 32.0]);
    assert_eq!(merged.x, None);
    assert_eq!(merged.y, Some((0.0, 300.0)));
    assert_eq!(merged.z, Some((-64.0, 64.0)));

    let r = 4_i64;
    let mut base_tree = LodTree::default();
    let mut merged_tree = LodTree::default();
    for &cam_x in &[16.0_f32, 3_072.0_f32, -2_560.0_f32] {
        let view = LodViewParams {
            camera_pos: [cam_x, 16.0, 8.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            max_lod: 4,
            quality: LodQuality::Medium,
            sse_threshold_override: None,
            root_radius: r,
        };
        let rcx = (cam_x / 256.0).floor() as i64;

        base_tree.update(view, base_content, |_, _, _| RegionClass::MaybeSurface);
        assert_strict_partition(&base_tree);
        assert_eq!(base_tree.root_axis_span(0), Some((rcx - r, rcx + r)));
        assert_eq!(base_tree.root_axis_span(1), Some((0, 0)));
        assert_eq!(base_tree.root_axis_span(2), Some((-1, 0)));
        assert_eq!(base_tree.root_count(), (2 * r + 1) as usize * 2);
        assert!(base_tree.contains_l0(view.focus_chunk()));

        merged_tree.update(view, merged, |_, _, _| RegionClass::MaybeSurface);
        assert_strict_partition(&merged_tree);
        assert_eq!(merged_tree.root_axis_span(0), Some((rcx - r, rcx + r)));
        assert_eq!(merged_tree.root_axis_span(1), Some((0, 1)));
        assert_eq!(merged_tree.root_axis_span(2), Some((-1, 0)));
        assert_eq!(merged_tree.root_count(), (2 * r + 1) as usize * 4);
        assert!(merged_tree.contains_l0(view.focus_chunk()));
    }
}

#[test]
fn horizontal_gap_pruning_eliminates_exterior_roots_and_gap_subdivision() {
    // 场景：有限水平塔楼 x ∈ [0, 64), y ∈ [0, 128), z ∈ [0, 64)
    // + 外侧浮空岛平台 x ∈ [320, 448), y ∈ [32, 96), z ∈ [0, 64)，
    // 两者之间存在宽达 256m 的水平空气夹层 x ∈ [64, 320)，另设实心内核验证 AlwaysSolid 同样剪枝。
    let tower_min = [0.0_f32, 0.0, 0.0];
    let tower_max = [64.0_f32, 128.0, 64.0];
    let solid_core_min = [0.0_f32, 0.0, 0.0];
    let solid_core_max = [32.0_f32, 32.0, 32.0];
    let island_min = [320.0_f32, 32.0, 0.0];
    let island_max = [448.0_f32, 96.0, 64.0];

    let outer_bounds =
        LodContentBounds::from_axes(Some((0.0, 448.0)), Some((0.0, 128.0)), Some((0.0, 64.0)));
    let classify = |_node: LodCoord, min_m: [f32; 3], max_m: [f32; 3]| -> RegionClass {
        // 严格位于实心核内部的节点返回 AlwaysSolid（不细分）。
        if min_m[0] >= solid_core_min[0]
            && max_m[0] <= solid_core_max[0]
            && min_m[1] >= solid_core_min[1]
            && max_m[1] <= solid_core_max[1]
            && min_m[2] >= solid_core_min[2]
            && max_m[2] <= solid_core_max[2]
        {
            return RegionClass::AlwaysSolid;
        }
        if boxes_overlap(min_m, max_m, tower_min, tower_max)
            || boxes_overlap(min_m, max_m, island_min, island_max)
        {
            RegionClass::MaybeSurface
        } else {
            RegionClass::AlwaysAir
        }
    };

    for &(cam_pos, expect_tower_l0, expect_island_l0) in &[
        ([56.0_f32, 64.0, 32.0], true, false),
        ([192.0_f32, 64.0, 32.0], false, false),
        ([328.0_f32, 64.0, 32.0], false, true),
    ] {
        let view = LodViewParams {
            camera_pos: cam_pos,
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            max_lod: 4,
            quality: LodQuality::Medium,
            sse_threshold_override: None,
            root_radius: 8,
        };
        let mut tree = LodTree::default();
        tree.update(view, outer_bounds, classify);
        assert_strict_partition(&tree);

        // 1. 外边界外零多余 L4 粗根（外包围盒 [0, 448)×[0, 128)×[0, 64) 严格只占 rx=0..=1, ry=0, rz=0 共 2 根）。
        assert_eq!(tree.root_axis_span(0), Some((0, 1)));
        assert_eq!(tree.root_axis_span(1), Some((0, 0)));
        assert_eq!(tree.root_axis_span(2), Some((0, 0)));
        assert_eq!(tree.root_count(), 2);

        // 2. 塔楼与浮空岛之间的水平空气夹层 x ∈ [64, 320) 内绝不得出现任何 L0 细分！
        for &l0 in tree.desired_l0() {
            let min_x = l0.x as f32 * CHUNK_SIZE_METERS;
            let max_x = min_x + CHUNK_SIZE_METERS;
            assert!(
                !(min_x >= 64.0 && max_x <= 320.0),
                "相机 {cam_pos:?} 下水平空气夹层 [64, 320) 内不得细分出 L0 块 {l0:?} (x=[{min_x}, {max_x}))"
            );
        }

        // 3. 实心核 L1(0, 0, 0) ([0, 32)³) 由 AlwaysSolid 剪枝，即使近距满足 SSE 也不得细分为 L0。
        assert!(
            !tree.contains_l0(ChunkCoord::new(0, 0, 0)),
            "AlwaysSolid 实心核 L1(0,0,0) 内部不得细分为 L0"
        );
        if expect_tower_l0 {
            assert!(
                tree.is_desired(LodCoord::new(1, ChunkCoord::new(0, 0, 0))),
                "近塔楼视角下 AlwaysSolid 实心核应停留在 L1(0,0,0) 不再下分"
            );
        }

        if expect_tower_l0 {
            assert!(
                tree.contains_l0(ChunkCoord::new(3, 4, 2)),
                "近塔楼视角下塔身边界块 (3,4,2) 必须正常细分至 L0"
            );
        }
        if expect_island_l0 {
            assert!(
                tree.contains_l0(ChunkCoord::new(20, 4, 2)),
                "近浮空岛视角下平台块 (20,4,2) 必须正常细分至 L0"
            );
        }
    }
}

#[test]
fn large_coordinate_dirty_lookup_preserves_exact_lod_coord_without_f32_collapse() {
    // 在 X = 536_870_912.0m (2^29) 处，f32 ULP 为 64m，相邻两个 L1 节点 (宽 32m)
    // L1(16_777_216, 0, 0) 与 L1(16_777_217, 0, 0) 的 min_m[0] 浮点值完全坍缩为同一个 f32。
    // LodTree::update 直接向分类回调透传精确整数 LodCoord，确保脏块查询零精度损失。
    let l1_clean = LodCoord::new(1, ChunkCoord::new(16_777_216, 0, 0));
    let l1_dirty = LodCoord::new(1, ChunkCoord::new(16_777_217, 0, 0));
    let dirty_l0 = LodCoord::l0(ChunkCoord::new(33_554_434, 0, 0));
    assert_eq!(dirty_l0.parent(), l1_dirty);
    assert_ne!(dirty_l0.parent(), l1_clean);
    assert_eq!(
        node_bounds_m(l1_clean).0[0],
        node_bounds_m(l1_dirty).0[0],
        "前置条件：两相邻 L1 节点在 f32 下必须共享同一 min_m[0] 以覆盖浮点坍缩回归"
    );

    let view = LodViewParams {
        camera_pos: [536_870_912.0, 16.0, 8.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        max_lod: 2,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 2,
    };
    let mut tree = LodTree::default();
    tree.update(view, LodContentBounds::unbounded(), |node, _, _| {
        if dirty_l0.has_ancestor(node) {
            RegionClass::MaybeSurface
        } else {
            RegionClass::AlwaysAir
        }
    });
    assert_strict_partition(&tree);
    assert!(
        tree.contains_l0(dirty_l0.coord),
        "精确整数 LodCoord 必须命中脏 L1(16_777_217,0,0) 并细分出 L0(33_554_434,0,0)"
    );
    assert!(
        tree.is_desired(l1_clean),
        "相邻干净节点 L1(16_777_216,0,0) 不得因 f32 坐标坍缩被误标为脏块而拆分"
    );
}

#[test]
fn interval_algebra_enforces_half_open_monotonicity_non_finite_unbounded_and_extreme_bounds() {
    let view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 4,
    };

    // 1. 极端负有限区间 (-2e30, -1e30)：saturating_sub(1) 绝不在 debug 下溢出或在 release 回绕为 i64::MAX。
    let extreme = LodContentBounds::from_axes(
        Some((-2.0e30_f32, -1.0e30_f32)),
        Some((0.0, 256.0)),
        Some((0.0, 256.0)),
    );
    let mut tree = LodTree::default();
    tree.update(view, extreme, |_, _, _| RegionClass::MaybeSurface);
    assert_eq!(tree.root_count(), 0);
    assert!(tree.desired().is_empty());

    // 2. 非有限基线轴经 merge_axis 后保持无界（None），与 compute_root_bounds 语义严格一致，绝不静默收窄。
    let non_finite = LodContentBounds::from_axes(
        Some((f32::NEG_INFINITY, 100.0)),
        Some((0.0, f32::INFINITY)),
        Some((f32::NAN, 10.0)),
    );
    let merged_nf = non_finite.merge_box([0.0, 0.0, 0.0], [50.0, 50.0, 50.0]);
    assert_eq!(merged_nf, LodContentBounds::unbounded());
    let mut nf_tree = LodTree::default();
    let mut merged_nf_tree = LodTree::default();
    nf_tree.update(view, non_finite, |_, _, _| RegionClass::MaybeSurface);
    merged_nf_tree.update(view, merged_nf, |_, _, _| RegionClass::MaybeSurface);
    assert_eq!(nf_tree.root_count(), merged_nf_tree.root_count());
    assert_eq!(nf_tree.desired(), merged_nf_tree.desired());

    // 3. 严格半开区间 [lo, hi) 与并集单调性：hi <= lo 视为空集，合并 [256, 256) 与 [0, 256) 永不丢根。
    for empty_interval in [(256.0_f32, 256.0_f32), (100.0, 50.0)] {
        let empty_bounds = LodContentBounds::from_axes(
            Some(empty_interval),
            Some((0.0, 256.0)),
            Some((0.0, 256.0)),
        );
        let mut empty_tree = LodTree::default();
        empty_tree.update(view, empty_bounds, |_, _, _| RegionClass::MaybeSurface);
        assert_eq!(
            empty_tree.root_count(),
            0,
            "空/反向半开区间 {empty_interval:?} 必须产出 0 根"
        );

        assert_eq!(
            LodContentBounds::union_intervals_in_window((0.0, 512.0), [Some(empty_interval)]),
            None,
            "union_intervals_in_window 必须跳过空/反向半开区间 {empty_interval:?}"
        );

        let ab = LodContentBounds::from_axes(Some(empty_interval), None, None)
            .merge_axis(0, Some((0.0, 256.0)));
        let ba = LodContentBounds::from_axes(Some((0.0, 256.0)), None, None)
            .merge_axis(0, Some(empty_interval));
        assert_eq!(ab.x, Some((0.0, 256.0)));
        assert_eq!(ba.x, Some((0.0, 256.0)));
        let mut mono_tree = LodTree::default();
        mono_tree.update(view, ab, |_, _, _| RegionClass::MaybeSurface);
        assert_eq!(mono_tree.root_axis_span(0), Some((0, 0)));
    }
}

fn assert_diff_matches(
    prev_desired: &HashSet<LodCoord>,
    diff: &LodCutDiff,
    cur_desired: &HashSet<LodCoord>,
) {
    let added_set: HashSet<LodCoord> = diff.added.iter().copied().collect();
    let removed_set: HashSet<LodCoord> = diff.removed.iter().copied().collect();
    assert_eq!(added_set.len(), diff.added.len(), "diff.added 不得重复");
    assert_eq!(
        removed_set.len(),
        diff.removed.len(),
        "diff.removed 不得重复"
    );
    assert!(
        added_set.is_disjoint(&removed_set),
        "diff.added 与 diff.removed 必须互斥"
    );

    let mut reconstructed = prev_desired.clone();
    for &lod in &diff.removed {
        assert!(
            reconstructed.remove(&lod),
            "diff.removed 包含原本不存在的叶子 {lod:?}"
        );
    }
    for &lod in &diff.added {
        assert!(
            reconstructed.insert(lod),
            "diff.added 包含原本已存在的叶子 {lod:?}"
        );
    }
    assert_eq!(
        reconstructed, *cur_desired,
        "应用 LodCutDiff 后的集合必须与 desired 100% 一致"
    );
}

fn assert_strict_2_to_1_balance_and_tables(
    tree: &LodTree,
    evaluate: &mut impl FnMut(LodCoord, [f32; 3], [f32; 3]) -> RegionClass,
) {
    assert_strict_partition(tree);
    let roots = tree.roots.expect("roots must exist");

    // 1. desired_l0 与 desired 的 L0 集合严格一致。
    let expected_l0: HashSet<ChunkCoord> = tree
        .desired()
        .iter()
        .filter(|l| l.level == 0)
        .map(|l| l.coord)
        .collect();
    assert_eq!(expected_l0, *tree.desired_l0());

    // 2. split_nodes 与 desired、roots 的树结构一致。
    assert!(tree.split_nodes[0].is_empty(), "split_nodes[0] 必须恒为空");
    for (lvl, bucket) in tree.split_nodes.iter().enumerate() {
        for &coord in bucket {
            let node = LodCoord::new(lvl as u8, coord);
            assert!(
                !tree.is_desired(node),
                "内部节点 {node:?} 不得同时出现在 desired"
            );
            for child in node.children() {
                assert!(
                    tree.is_desired(child) || tree.is_split(child),
                    "内部节点 {node:?} 缺失子节点 {child:?}"
                );
            }
        }
    }
    for rz in roots.min[2]..=roots.max[2] {
        for ry in roots.min[1]..=roots.max[1] {
            for rx in roots.min[0]..=roots.max[0] {
                let root = LodCoord::new(roots.level, ChunkCoord::new(rx, ry, rz));
                assert!(
                    tree.is_desired(root) || tree.is_split(root),
                    "根节点 {root:?} 既不在 desired 也不在 split_nodes"
                );
            }
        }
    }

    // 3. balance_forced 必须是 split_nodes[2..] 的子集。
    for &forced in &tree.balance_forced {
        assert!(
            forced.level >= 2,
            "balance_forced 不应包含 L0/L1 节点: {forced:?}"
        );
        assert!(
            tree.is_split(forced),
            "balance_forced 节点 {forced:?} 必须仍在 split_nodes 中"
        );
    }

    // 4. 全切面严格 2:1 平衡与 transition_spec 一致性。
    for &leaf in tree.desired() {
        if leaf.level < 2 {
            continue;
        }
        let (min_m, max_m) = node_bounds_m(leaf);
        if !evaluate(leaf, min_m, max_m).may_have_surface() {
            continue;
        }
        let spec = tree.transition_spec(leaf);
        for (face, dir) in TRANSITION_FACE_DIRS {
            let Some(nb_c) = leaf.coord.offset(dir[0], dir[1], dir[2]) else {
                continue;
            };
            let nb_same = LodCoord::new(leaf.level, nb_c);
            let has_finer = (spec.faces & face.bit()) != 0;
            assert_eq!(
                has_finer,
                tree.is_split(nb_same),
                "leaf {leaf:?} face {face:?} transition bit mismatch"
            );
            if has_finer {
                for child in nb_same.children() {
                    let touches_leaf = (dir[0] == 0
                        || (child.coord.x & 1) == i64::from(dir[0] < 0))
                        && (dir[1] == 0 || (child.coord.y & 1) == i64::from(dir[1] < 0))
                        && (dir[2] == 0 || (child.coord.z & 1) == i64::from(dir[2] < 0));
                    if touches_leaf {
                        assert!(
                            !tree.is_split(child),
                            "2:1 平衡破坏: {leaf:?} 邻接已拆分次级节点 {child:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cascade_2_to_1_balance_fixes_l3_to_l1_boundary_counterexample() {
    let mut classify = |_, _, _| RegionClass::MaybeSurface;
    let target_view = LodViewParams {
        camera_pos: [87.0, 16.0, 16.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        max_lod: 3,
        quality: LodQuality::Low,
        sse_threshold_override: Some(0.05),
        root_radius: 1,
    };

    // 冷启动直接命中反例位姿。
    let mut cold = LodTree::default();
    let cold_diff = cold.update(target_view, LodContentBounds::unbounded(), &mut classify);
    assert_diff_matches(&HashSet::new(), &cold_diff, cold.desired());
    assert_strict_2_to_1_balance_and_tables(&cold, &mut classify);

    // 验证 x = 128m 边界处 L1(3,0,0) 已拆分为 L0，且其 +X 邻接 L2(2,0,0) 被级联拆分而非残留为 L2 叶。
    let l1_inner = LodCoord::new(1, ChunkCoord::new(3, 0, 0));
    let l2_across = LodCoord::new(2, ChunkCoord::new(2, 0, 0));
    assert!(cold.is_split(l1_inner), "L1(3,0,0) 应满足 SSE 拆分");
    assert!(
        cold.is_split(l2_across),
        "L3(1,0,0) 拆分出的 L2(2,0,0) 必须级联拆分为 L1，不得邻接 L0"
    );
    assert!(
        !cold.is_desired(l2_across),
        "L2(2,0,0) 不得残留在 desired 中直接邻接 L0"
    );

    // 增量路径移入该反例位姿后返回，验证增量 diff 与冷启动完全一致。
    let mut inc = LodTree::default();
    let far_view = LodViewParams {
        camera_pos: [-160.0, 16.0, 16.0],
        ..target_view
    };
    inc.update(far_view, LodContentBounds::unbounded(), &mut classify);
    let prev = inc.desired().clone();
    let inc_diff = inc.update(target_view, LodContentBounds::unbounded(), &mut classify);
    assert_diff_matches(&prev, &inc_diff, inc.desired());
    assert_strict_2_to_1_balance_and_tables(&inc, &mut classify);
    assert_eq!(inc.desired(), cold.desired());
    assert_eq!(inc.balance_forced, cold.balance_forced);
}

#[test]
fn cascade_2_to_1_balance_converges_across_l4_to_l1_and_corner_wraps() {
    // 构造从 L4 -> L3 -> L2 -> L1 的四级级联：
    // τ = 1/6 + 90° FOV 下 L1/L2/L3/L4 细分半径分别为 3m/6m/12m/24m；
    // 相机置于 [223.5, 16.0, 16.0]，使 L1(7,0,0) (x∈[224,256)) 满足 SSE 拆分，
    // 而 x=256m 外侧 L4(1,0,0) 距相机 32.5m >= 24m 不满足 SSE 拆分，只能通过三级级联平衡收口。
    let mut classify = |_, _, _| RegionClass::MaybeSurface;
    let view = LodViewParams {
        camera_pos: [223.5, 16.0, 16.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        max_lod: 4,
        quality: LodQuality::Low,
        sse_threshold_override: Some(1.0 / 6.0),
        root_radius: 1,
    };

    let mut tree = LodTree::default();
    let diff = tree.update(view, LodContentBounds::unbounded(), &mut classify);
    assert_diff_matches(&HashSet::new(), &diff, tree.desired());
    assert_strict_2_to_1_balance_and_tables(&tree, &mut classify);

    // 验证 L4(1,0,0)、L3(2,0,0)、L2(4,0,0) 在 x=256m 边界依次触发三级级联强制拆分。
    assert!(tree.is_split(LodCoord::new(1, ChunkCoord::new(7, 0, 0))));
    assert!(
        tree.balance_forced
            .contains(&LodCoord::new(4, ChunkCoord::new(1, 0, 0)))
    );
    assert!(
        tree.balance_forced
            .contains(&LodCoord::new(3, ChunkCoord::new(2, 0, 0)))
    );
    assert!(
        tree.balance_forced
            .contains(&LodCoord::new(2, ChunkCoord::new(4, 0, 0)))
    );
    // 同时验证由 L2(4,0,0) 跨角向上回推触发的 L3(2,-1,0) 也已拆分为 L2。
    assert!(tree.is_split(LodCoord::new(3, ChunkCoord::new(2, -1, 0))));
}

#[test]
fn patrol_max_lod_3_and_4_motion_retraction_and_cold_start_equivalence() {
    let generator = worldgen::TerrainGenerator::new(worldgen::TerrainConfig::default());
    let bounded_content = terrain_content_bounds(&generator);

    // 生成包含连续平移、跨多级边界、快速折返、远距离场再回归、近身逼近的位姿轨迹。
    let mut poses = Vec::new();
    for step in 0..24 {
        let x = 20.0 + step as f32 * 14.5;
        poses.push([x, 16.0, 16.0]);
    }
    // 折返使 prev_balance 触发连续回缩（含多级平衡互相依赖节点的整体折叠）。
    for step in (0..24).rev() {
        let x = 20.0 + step as f32 * 14.5;
        poses.push([x, 16.0, 16.0]);
    }
    // 远距跃迁将部分 balance_forced 根节点滑出 root_bounds，再跳回并贴近此前平衡边界转为 SSE 拆分。
    poses.extend_from_slice(&[
        [950.0, 16.0, 950.0],
        [223.5, 16.0, 16.0],
        [250.0, 16.0, 16.0],
        [223.5, 16.0, 16.0],
        [190.0, 16.0, 16.0],
        [247.0, 16.0, 16.0],
        [262.0, 16.0, 16.0],
        [87.0, 16.0, 16.0],
        [135.0, 16.0, 16.0],
        [87.0, 16.0, 16.0],
    ]);

    // 确定性 LCG 随机位姿扰动（覆盖三轴对角线与负象限）。
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    for _ in 0..24 {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let px = (((seed >> 16) & 0x3ff) as f32 - 512.0) * 0.75;
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let py = (((seed >> 16) & 0xff) as f32 - 128.0) * 0.5;
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let pz = (((seed >> 16) & 0x3ff) as f32 - 512.0) * 0.75;
        poses.push([px, py, pz]);
    }

    for max_lod in [3_u8, 4_u8] {
        for sse_threshold in [1.0_f32 / 6.0, 0.05_f32] {
            for use_terrain_bounds in [false, true] {
                let mut inc_tree = LodTree::default();
                let content = if use_terrain_bounds {
                    bounded_content
                } else {
                    LodContentBounds::unbounded()
                };
                let mut classify =
                    |_node: LodCoord, min_m: [f32; 3], max_m: [f32; 3]| -> RegionClass {
                        if use_terrain_bounds {
                            generator.classify_region(min_m, max_m)
                        } else {
                            RegionClass::MaybeSurface
                        }
                    };

                for (idx, &pos) in poses.iter().enumerate() {
                    let view = LodViewParams {
                        camera_pos: pos,
                        fov_y_rad: std::f32::consts::FRAC_PI_2,
                        max_lod,
                        quality: LodQuality::Low,
                        sse_threshold_override: Some(sse_threshold),
                        root_radius: 2,
                    };
                    let prev_desired = inc_tree.desired().clone();
                    let diff = inc_tree.update(view, content, &mut classify);

                    assert_diff_matches(&prev_desired, &diff, inc_tree.desired());
                    assert_strict_2_to_1_balance_and_tables(&inc_tree, &mut classify);

                    let mut cold_tree = LodTree::default();
                    cold_tree.update(view, content, &mut classify);
                    assert_strict_2_to_1_balance_and_tables(&cold_tree, &mut classify);

                    assert_eq!(
                        inc_tree.desired(),
                        cold_tree.desired(),
                        "max_lod={max_lod} sse={sse_threshold} bounds={use_terrain_bounds} step={idx} pos={pos:?} desired 与冷启动不一致"
                    );
                    assert_eq!(
                        inc_tree.desired_l0(),
                        cold_tree.desired_l0(),
                        "max_lod={max_lod} sse={sse_threshold} bounds={use_terrain_bounds} step={idx} desired_l0 与冷启动不一致"
                    );
                    assert_eq!(
                        inc_tree.split_nodes, cold_tree.split_nodes,
                        "max_lod={max_lod} sse={sse_threshold} bounds={use_terrain_bounds} step={idx} split_nodes 与冷启动不一致"
                    );
                    assert_eq!(
                        inc_tree.balance_forced, cold_tree.balance_forced,
                        "max_lod={max_lod} sse={sse_threshold} bounds={use_terrain_bounds} step={idx} balance_forced 与冷启动不一致"
                    );
                }
            }
        }
    }
}

#[test]
fn prev_balance_collapses_when_classifier_becomes_clean_uniform() {
    // 1. max_lod = 3 反例位姿：首帧全 MaybeSurface，次帧将 L2(2,0,0) 及其子树转为 AlwaysAir。
    let view_l3 = LodViewParams {
        camera_pos: [87.0, 16.0, 16.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        max_lod: 3,
        quality: LodQuality::Low,
        sse_threshold_override: Some(0.05),
        root_radius: 1,
    };
    let cleared_l2 = LodCoord::new(2, ChunkCoord::new(2, 0, 0));
    let mut classify_all = |_, _, _| RegionClass::MaybeSurface;
    let mut classify_cleared_l2 = |node: LodCoord, _, _| {
        if node.has_ancestor(cleared_l2) {
            RegionClass::AlwaysAir
        } else {
            RegionClass::MaybeSurface
        }
    };

    let mut inc_l3 = LodTree::default();
    inc_l3.update(view_l3, LodContentBounds::unbounded(), &mut classify_all);
    assert!(
        inc_l3.balance_forced.contains(&cleared_l2),
        "前置条件：首帧 L2(2,0,0) 应因 2:1 平衡被强制拆分"
    );

    let prev_desired = inc_l3.desired().clone();
    let diff = inc_l3.update(
        view_l3,
        LodContentBounds::unbounded(),
        &mut classify_cleared_l2,
    );
    assert_diff_matches(&prev_desired, &diff, inc_l3.desired());
    assert_strict_2_to_1_balance_and_tables(&inc_l3, &mut classify_cleared_l2);
    assert!(
        inc_l3.is_desired(cleared_l2),
        "转为 AlwaysAir 后 L2(2,0,0) 必须折回为单一粗叶"
    );
    assert!(
        !inc_l3.balance_forced.contains(&cleared_l2),
        "转为 AlwaysAir 后 L2(2,0,0) 不得残留在 balance_forced"
    );

    let mut cold_l3 = LodTree::default();
    cold_l3.update(
        view_l3,
        LodContentBounds::unbounded(),
        &mut classify_cleared_l2,
    );
    assert_eq!(inc_l3.desired(), cold_l3.desired());
    assert_eq!(inc_l3.desired_l0(), cold_l3.desired_l0());
    assert_eq!(inc_l3.split_nodes, cold_l3.split_nodes);
    assert_eq!(inc_l3.balance_forced, cold_l3.balance_forced);

    // 2. max_lod = 4 四级级联位姿：次帧将 L3(2,0,0) 及其子树（含 L2(4,0,0)）转为 AlwaysAir，
    // 验证 cascade_up 依赖链与关联跨角节点 L3(2,-1,0) 也同步正确回缩，与冷启动完全一致。
    let view_l4 = LodViewParams {
        camera_pos: [223.5, 16.0, 16.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        max_lod: 4,
        quality: LodQuality::Low,
        sse_threshold_override: Some(1.0 / 6.0),
        root_radius: 1,
    };
    let cleared_l3 = LodCoord::new(3, ChunkCoord::new(2, 0, 0));
    let mut classify_cleared_l3 = |node: LodCoord, _, _| {
        if node.has_ancestor(cleared_l3) {
            RegionClass::AlwaysAir
        } else {
            RegionClass::MaybeSurface
        }
    };

    let mut inc_l4 = LodTree::default();
    inc_l4.update(view_l4, LodContentBounds::unbounded(), &mut classify_all);
    assert!(inc_l4.balance_forced.contains(&cleared_l3));
    assert!(
        inc_l4
            .balance_forced
            .contains(&LodCoord::new(2, ChunkCoord::new(4, 0, 0)))
    );

    let prev_l4 = inc_l4.desired().clone();
    let diff_l4 = inc_l4.update(
        view_l4,
        LodContentBounds::unbounded(),
        &mut classify_cleared_l3,
    );
    assert_diff_matches(&prev_l4, &diff_l4, inc_l4.desired());
    assert_strict_2_to_1_balance_and_tables(&inc_l4, &mut classify_cleared_l3);

    let mut cold_l4 = LodTree::default();
    cold_l4.update(
        view_l4,
        LodContentBounds::unbounded(),
        &mut classify_cleared_l3,
    );
    assert_eq!(inc_l4.desired(), cold_l4.desired());
    assert_eq!(inc_l4.desired_l0(), cold_l4.desired_l0());
    assert_eq!(inc_l4.split_nodes, cold_l4.split_nodes);
    assert_eq!(inc_l4.balance_forced, cold_l4.balance_forced);
}

#[test]
fn non_monotonic_clean_parent_collapses_prev_balance_subtree_matching_cold_start() {
    // 非单调分类器回归：仅父盒 L3(2,0,0) 返回 AlwaysAir，其余含其子节点 L2(4,0,0) 仍返回 MaybeSurface。
    // update_existing_node 在 (true, false) 中检测到父节点已均匀后必须直接折叠整棵子树，与冷启动完全一致。
    let view = LodViewParams {
        camera_pos: [223.5, 16.0, 16.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        max_lod: 4,
        quality: LodQuality::Low,
        sse_threshold_override: Some(1.0 / 6.0),
        root_radius: 1,
    };
    let parent_l3 = LodCoord::new(3, ChunkCoord::new(2, 0, 0));
    let child_l2 = LodCoord::new(2, ChunkCoord::new(4, 0, 0));
    let mut classify_all = |_, _, _| RegionClass::MaybeSurface;
    let mut classify_parent_only_air = |node: LodCoord, _, _| {
        if node == parent_l3 {
            RegionClass::AlwaysAir
        } else {
            RegionClass::MaybeSurface
        }
    };

    let mut inc = LodTree::default();
    inc.update(view, LodContentBounds::unbounded(), &mut classify_all);
    assert!(inc.balance_forced.contains(&parent_l3));
    assert!(inc.balance_forced.contains(&child_l2));

    let prev = inc.desired().clone();
    let diff = inc.update(
        view,
        LodContentBounds::unbounded(),
        &mut classify_parent_only_air,
    );
    assert_diff_matches(&prev, &diff, inc.desired());
    assert_strict_2_to_1_balance_and_tables(&inc, &mut classify_parent_only_air);
    assert!(
        inc.is_desired(parent_l3),
        "父节点 L3(2,0,0) 变为 AlwaysAir 后必须折叠为单一粗叶"
    );
    assert!(!inc.is_split(parent_l3));
    assert!(!inc.is_split(child_l2));
    assert!(!inc.balance_forced.contains(&parent_l3));
    assert!(!inc.balance_forced.contains(&child_l2));

    let mut cold = LodTree::default();
    cold.update(
        view,
        LodContentBounds::unbounded(),
        &mut classify_parent_only_air,
    );
    assert_eq!(inc.desired(), cold.desired());
    assert_eq!(inc.desired_l0(), cold.desired_l0());
    assert_eq!(inc.split_nodes, cold.split_nodes);
    assert_eq!(inc.balance_forced, cold.balance_forced);
}

#[test]
fn normalized_sse_thresholds_zoom_and_fine_override_invariants() {
    assert!(LodQuality::High.sse_threshold() < LodQuality::Medium.sse_threshold());
    assert!(LodQuality::Medium.sse_threshold() < LodQuality::Low.sse_threshold());
    assert_eq!(sanitize_sse_threshold_override(None), None);
    assert_eq!(sanitize_sse_threshold_override(Some(f32::NAN)), None);
    assert_eq!(sanitize_sse_threshold_override(Some(f32::INFINITY)), None);
    assert_eq!(
        sanitize_sse_threshold_override(Some(f32::NEG_INFINITY)),
        None
    );
    assert_eq!(
        sanitize_sse_threshold_override(Some(-1.0)),
        Some(MIN_SSE_THRESHOLD)
    );
    assert_eq!(
        sanitize_sse_threshold_override(Some(10.0)),
        Some(MAX_SSE_THRESHOLD)
    );
    // 非有限覆盖不得覆盖当前 quality（如 High）为全局 Medium。
    let high_with_nan = LodViewParams {
        quality: LodQuality::High,
        sse_threshold_override: Some(f32::NAN),
        ..LodViewParams::default()
    };
    assert_eq!(
        high_with_nan.effective_sse_threshold(),
        LodQuality::High.sse_threshold()
    );

    // 1. 望远镜拉近（缩小 fov_y）必须在无视物理分辨率的情况下显著提高远距细分精度：
    // 296m 处的 L1(0, 0, -10) (z ∈ [-320, -288))：
    // - 45° Medium (τ = 0.007, 细分半径 ~172m): 保持 L1；
    // - 15° 望远镜变焦 Medium (细分半径 ~542m): 细分为 L0。
    let probe_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -10));
    let base_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 4,
        ..LodViewParams::default()
    };
    let zoomed_view = LodViewParams {
        fov_y_rad: 15.0_f32.to_radians(),
        ..base_view
    };

    let mut base_tree = LodTree::default();
    let mut zoom_tree = LodTree::default();
    base_tree.update(base_view, LodContentBounds::unbounded(), |_, _, _| {
        RegionClass::MaybeSurface
    });
    zoom_tree.update(zoomed_view, LodContentBounds::unbounded(), |_, _, _| {
        RegionClass::MaybeSurface
    });
    assert_strict_partition(&base_tree);
    assert_strict_partition(&zoom_tree);
    assert!(
        base_tree.is_desired(probe_l1),
        "45° Medium 下 296m 处应停留在 L1"
    );
    assert!(
        !zoom_tree.is_desired(probe_l1),
        "15° 望远镜放大下 296m 处应细化为 L0"
    );
    assert!(zoom_tree.desired_l0().len() > base_tree.desired_l0().len());

    // 2. 精细阈值覆盖单调细化，不受 Low/Medium/High 三档预设束缚。
    let mut prev_l0 = 0_usize;
    for tau in [0.014_f32, 0.008, 0.004] {
        let mut tree = LodTree::default();
        tree.update(
            LodViewParams {
                quality: LodQuality::Low,
                sse_threshold_override: Some(tau),
                ..base_view
            },
            LodContentBounds::unbounded(),
            |_, _, _| RegionClass::MaybeSurface,
        );
        assert_strict_partition(&tree);
        assert!(
            tree.desired_l0().len() > prev_l0,
            "更小归一化 SSE 阈值 τ={tau} 必须单调增加精细 L0 数量"
        );
        prev_l0 = tree.desired_l0().len();
    }
}

#[test]
fn projection_and_lod_changes_match_cold_start_and_preserve_face_balance() {
    let generator = worldgen::TerrainGenerator::new(worldgen::TerrainConfig::default());
    let content = terrain_content_bounds(&generator);
    let mut classify = |node, _, _| generator.classify_lod_node(node);
    let mut inc = LodTree::default();
    let base = LodViewParams {
        root_radius: 2,
        ..LodViewParams::default()
    };
    let wide = LodViewParams {
        fov_y_rad: 75.0_f32.to_radians(),
        ..base
    };
    let fine_override = LodViewParams {
        sse_threshold_override: Some(0.005),
        ..wide
    };
    let low = LodViewParams {
        quality: LodQuality::Low,
        sse_threshold_override: None,
        ..fine_override
    };
    let shallow = LodViewParams { max_lod: 3, ..low };
    let expanded = LodViewParams {
        root_radius: 3,
        ..shallow
    };
    for view in [
        base,
        wide,
        fine_override,
        low,
        shallow,
        expanded,
        LodViewParams {
            camera_pos: [72.0, 20.0, -48.0],
            ..expanded
        },
        LodViewParams {
            camera_pos: [140.0, 24.0, -120.0],
            ..expanded
        },
        base,
    ] {
        let prev = inc.desired().clone();
        let diff = inc.update(view, content, &mut classify);
        assert!(!diff.is_empty(), "应改变切面 {view:?}");
        assert_diff_matches(&prev, &diff, inc.desired());
        assert_strict_2_to_1_balance_and_tables(&inc, &mut classify);
        let mut cold = LodTree::default();
        cold.update(view, content, &mut classify);
        assert_trees_tables_eq(&inc, &cold, &format!("{view:?}"));
    }

    // 非有限投影与阈值参数回退到默认值，应与回到默认视图时的切面完全一致。
    let invalid = LodViewParams {
        fov_y_rad: f32::NAN,
        sse_threshold_override: Some(f32::INFINITY),
        ..base
    };
    assert!(inc.update(invalid, content, classify).is_empty());
}

fn assert_trees_tables_eq(inc: &LodTree, cold: &LodTree, label: &str) {
    assert_eq!(inc.desired(), cold.desired(), "{label} desired 不一致");
    assert_eq!(
        inc.desired_l0(),
        cold.desired_l0(),
        "{label} desired_l0 不一致"
    );
    assert_eq!(
        inc.split_nodes, cold.split_nodes,
        "{label} split_nodes 不一致"
    );
    assert_eq!(
        inc.balance_forced, cold.balance_forced,
        "{label} balance_forced 不一致"
    );
}

#[test]
fn large_disjoint_root_jump_diff_has_no_duplicates_or_cancellation_residues() {
    let mut tree = LodTree::default();
    let mut evaluate = |_, _, _| RegionClass::MaybeSurface;

    let base_view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        max_lod: 3,
        quality: LodQuality::High,
        root_radius: 5, // 11^3 = 1331 个根块，按 SSE 拆分后逾两千叶节点
        ..LodViewParams::default()
    };

    let d0 = tree.update(base_view, LodContentBounds::unbounded(), &mut evaluate);
    assert!(d0.added.len() > 1300);

    // 1. 先大跨度跳变至完全不相交的根网格（先删旧根全树，再加新根全树）。
    let disjoint_view = LodViewParams {
        camera_pos: [4096.0, 16.0, 4096.0],
        ..base_view
    };
    let prev_desired = tree.desired().clone();
    let d1 = tree.update(disjoint_view, LodContentBounds::unbounded(), &mut evaluate);
    assert!(
        d1.removed.len() > 1300 && d1.added.len() > 1300,
        "不相交大跳变应覆盖千级先删后加: removed={}, added={}",
        d1.removed.len(),
        d1.added.len()
    );
    let added_set: HashSet<_> = d1.added.iter().copied().collect();
    let removed_set: HashSet<_> = d1.removed.iter().copied().collect();
    assert_eq!(added_set.len(), d1.added.len(), "diff.added 不得含重复项");
    assert_eq!(
        removed_set.len(),
        d1.removed.len(),
        "diff.removed 不得含重复项"
    );
    assert!(
        added_set.is_disjoint(&removed_set),
        "diff.added 与 diff.removed 不得出现未抵消交集"
    );
    assert_diff_matches(&prev_desired, &d1, tree.desired());
    assert_strict_2_to_1_balance_and_tables(&tree, &mut evaluate);

    // 2. 再在保留部分旧根的同时触发折叠/平衡重拆与大范围平移，验证增量对消与复用 scratch 容量无残留。
    let partial_jump_view = LodViewParams {
        camera_pos: [4352.0, 16.0, 4096.0],
        ..base_view
    };
    let prev2 = tree.desired().clone();
    let d2 = tree.update(
        partial_jump_view,
        LodContentBounds::unbounded(),
        &mut evaluate,
    );
    let added_set2: HashSet<_> = d2.added.iter().copied().collect();
    let removed_set2: HashSet<_> = d2.removed.iter().copied().collect();
    assert_eq!(added_set2.len(), d2.added.len());
    assert_eq!(removed_set2.len(), d2.removed.len());
    assert!(added_set2.is_disjoint(&removed_set2));
    assert_diff_matches(&prev2, &d2, tree.desired());
    assert_strict_2_to_1_balance_and_tables(&tree, &mut evaluate);
}

#[test]
fn adaptive_error_scale_relaxes_far_nodes_protects_64m_near_zone_and_keeps_balance() {
    let target_l1 = LodCoord::new(1, ChunkCoord::new(4, 0, 0)); // x ∈ [128, 160) m
    let mut scales: HashMap<LodCoord, f32> = HashMap::new();
    scales.insert(target_l1, 0.4);
    // 也放宽一个更粗节点 L2(2, 0, 0)（x ∈ [256, 320) m）验证与 2:1 平衡交互。
    let target_l2 = LodCoord::new(2, ChunkCoord::new(4, 0, 0));
    scales.insert(target_l2, 0.4);

    let mut classify = |_, _, _| RegionClass::MaybeSurface;

    // 1. 中远距离（d_min = 120m >= 64m）：默认全精度细分 target_l1，放宽后停留 L1。
    let far_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 4,
    };
    let mut default_tree = LodTree::default();
    default_tree.update(far_view, LodContentBounds::unbounded(), &mut classify);
    assert!(
        default_tree.is_split(target_l1),
        "默认 1.0 精度在 120m 处应细分 L1"
    );

    let mut adaptive_tree = LodTree::default();
    adaptive_tree.update_with_policy(
        far_view,
        LodContentBounds::unbounded(),
        &mut classify,
        LodSplitPolicy {
            error_scale: |n: LodCoord| scales.get(&n).copied().unwrap_or(1.0),
            suppress_refine: |_: LodCoord| false,
        },
    );
    assert!(
        adaptive_tree.is_desired(target_l1),
        "放宽 error_scale=0.4 后在 120m 处应停止细分并保持 L1 叶子"
    );
    assert_strict_partition(&adaptive_tree);
    assert_strict_2_to_1_balance_and_tables(&adaptive_tree, &mut classify);

    // 2. 近身保护圈（d_min = 48m < 64m）：即使 error_scale=0.4 且 suppress_refine=true，也必须强制全精度细分。
    let near_view = LodViewParams {
        camera_pos: [80.0, 15.5, 8.0],
        ..far_view
    };
    let prev = adaptive_tree.desired().clone();
    let diff = adaptive_tree.update_with_policy(
        near_view,
        LodContentBounds::unbounded(),
        &mut classify,
        LodSplitPolicy {
            error_scale: |n: LodCoord| scales.get(&n).copied().unwrap_or(1.0),
            suppress_refine: |n: LodCoord| n == target_l1,
        },
    );
    assert_diff_matches(&prev, &diff, adaptive_tree.desired());
    assert!(
        adaptive_tree.is_split(target_l1),
        "64m 近身保护圈内必须忽略放宽与抑制策略，强制全精度细分"
    );
    assert_strict_partition(&adaptive_tree);
    assert_strict_2_to_1_balance_and_tables(&adaptive_tree, &mut classify);
}

#[test]
fn adaptive_policy_round_trip_has_zero_hysteresis_and_matches_cold_start() {
    let generator = worldgen::TerrainGenerator::new(worldgen::TerrainConfig::default());
    let content = terrain_content_bounds(&generator);
    let mut classify = |node, _, _| generator.classify_lod_node(node);

    let mut scales: HashMap<LodCoord, f32> = HashMap::new();
    for z in -4..=4 {
        for x in -4..=4 {
            scales.insert(LodCoord::new(1, ChunkCoord::new(x, 0, z)), 0.35);
            scales.insert(LodCoord::new(2, ChunkCoord::new(x, 0, z)), 0.45);
        }
    }

    let base_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 3,
    };
    let path = [
        [8.0, 15.5, 8.0],
        [72.0, 20.0, -48.0],
        [164.0, 28.0, -140.0],
        [72.0, 20.0, -48.0],
        [8.0, 15.5, 8.0],
    ];

    let mut inc = LodTree::default();
    let mut first_desired = None;
    for pos in path {
        let view = LodViewParams {
            camera_pos: pos,
            ..base_view
        };
        let prev = inc.desired().clone();
        let diff = inc.update_with_policy(
            view,
            content,
            &mut classify,
            LodSplitPolicy {
                error_scale: |n: LodCoord| scales.get(&n).copied().unwrap_or(1.0),
                suppress_refine: |_: LodCoord| false,
            },
        );
        assert_diff_matches(&prev, &diff, inc.desired());
        assert_strict_partition(&inc);
        assert_strict_2_to_1_balance_and_tables(&inc, &mut classify);

        let mut cold = LodTree::default();
        cold.update_with_policy(
            view,
            content,
            &mut classify,
            LodSplitPolicy {
                error_scale: |n: LodCoord| scales.get(&n).copied().unwrap_or(1.0),
                suppress_refine: |_: LodCoord| false,
            },
        );
        assert_trees_tables_eq(&inc, &cold, &format!("adaptive {pos:?}"));

        if first_desired.is_none() {
            first_desired = Some(inc.desired().clone());
        }
    }

    assert_eq!(
        inc.desired(),
        first_desired.as_ref().unwrap(),
        "同一 error_scale 表下往返移动必须零滞回震荡"
    );
}

#[test]
fn suppress_refine_halts_occluded_coarse_subdivision_with_64m_protect_and_balance() {
    // target_l1: x ∈ [128, 160), y ∈ [0, 32), z ∈ [0, 32)
    let target_l1 = LodCoord::new(1, ChunkCoord::new(4, 0, 0));
    // target_l2: x ∈ [256, 320), y ∈ [0, 64), z ∈ [0, 64)
    let target_l2 = LodCoord::new(2, ChunkCoord::new(4, 0, 0));
    // target_l2 的 x-1 邻居是 L2(3, 0, 0) (x ∈ [192, 256))；当 L2(3, 0, 0) 因距离较近进一步细分至 L0 时，
    // 2:1 水密平衡必须无视 suppress_refine 强拆 target_l2 至 L1。
    let mut classify = |_, _, _| RegionClass::MaybeSurface;

    // 1. 远距（d_min = 120m >= 64m）：默认细分为 L0，但 suppress_refine(target_l1) 使其停留在 L1。
    let far_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        max_lod: 4,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 4,
    };
    let mut default_tree = LodTree::default();
    default_tree.update(far_view, LodContentBounds::unbounded(), &mut classify);
    assert!(default_tree.is_split(target_l1));

    let mut suppressed_tree = LodTree::default();
    suppressed_tree.update_with_policy(
        far_view,
        LodContentBounds::unbounded(),
        &mut classify,
        LodSplitPolicy {
            error_scale: |_| 1.0,
            suppress_refine: |n| n == target_l1 || n == target_l2,
        },
    );
    assert!(
        suppressed_tree.is_desired(target_l1),
        "视锥内持续被遮挡的远距粗节点在 suppress_refine=true 时必须停止细化"
    );
    assert_strict_partition(&suppressed_tree);
    assert_strict_2_to_1_balance_and_tables(&suppressed_tree, &mut classify);

    // 2. 2:1 水密平衡验证：把相机移到 x=188m（距 L2(3,0,0) 仅 4m，距 target_l2 68m >= 64m），
    //    L2(3,0,0) 会细分出紧邻 target_l2 的 L0 节点，2:1 平衡必须无视 suppress_refine 强拆 target_l2。
    let balance_view = LodViewParams {
        camera_pos: [188.0, 15.5, 8.0],
        ..far_view
    };
    let prev_balance = suppressed_tree.desired().clone();
    let balance_diff = suppressed_tree.update_with_policy(
        balance_view,
        LodContentBounds::unbounded(),
        &mut classify,
        LodSplitPolicy {
            error_scale: |_| 1.0,
            suppress_refine: |n| n == target_l2,
        },
    );
    assert_diff_matches(&prev_balance, &balance_diff, suppressed_tree.desired());
    assert!(
        suppressed_tree.is_split(target_l2),
        "2:1 水密平衡必须无视 suppress_refine 强拆被细邻居夹击的粗节点"
    );
    assert_strict_partition(&suppressed_tree);
    assert_strict_2_to_1_balance_and_tables(&suppressed_tree, &mut classify);

    // 3. 近身 64m 保护圈（camera x=80m -> 距 target_l1 48m < 64m）：即使 suppress_refine=true 也绝不抑制。
    let near_view = LodViewParams {
        camera_pos: [80.0, 15.5, 8.0],
        ..far_view
    };
    let prev_near = suppressed_tree.desired().clone();
    let near_diff = suppressed_tree.update_with_policy(
        near_view,
        LodContentBounds::unbounded(),
        &mut classify,
        LodSplitPolicy {
            error_scale: |_| 1.0,
            suppress_refine: |n| n == target_l1,
        },
    );
    assert_diff_matches(&prev_near, &near_diff, suppressed_tree.desired());
    assert!(
        suppressed_tree.is_split(target_l1),
        "64m 近身保护圈内不得抑制细分"
    );
    assert_strict_partition(&suppressed_tree);
    assert_strict_2_to_1_balance_and_tables(&suppressed_tree, &mut classify);
}
