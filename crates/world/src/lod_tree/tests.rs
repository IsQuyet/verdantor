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
            for (pos, fwd) in [
                ([8.0, 15.5, 8.0], [0.0, 0.0, -1.0]),
                ([312.0, 42.0, -240.0], [0.7, -0.3, 0.6]),
                ([-120.0, -40.0, 515.0], [0.0, 1.0, 0.0]),
            ] {
                let view = LodViewParams {
                    camera_pos: pos,
                    camera_forward: fwd,
                    fov_y_rad: 70.0_f32.to_radians(),
                    viewport_height_px: 720.0,
                    max_lod,
                    quality,
                    root_radius: r,
                    ..LodViewParams::default()
                };
                tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
                    NodeEval::from_class(RegionClass::MaybeSurface)
                });
                assert_strict_partition(&tree);
            }
        }
    }

    // 真机 2048m (L4, r=8) 多朝向体积和严格一致且包含 L0..=L4。
    let mut full_tree = LodTree::default();
    let full_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.25, -0.22, -0.94],
        fov_y_rad: 70.0_f32.to_radians(),
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 8,
        ..LodViewParams::default()
    };
    full_tree.update(full_view, LodContentBounds::unbounded(), |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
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
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 8,
        ..LodViewParams::default()
    };
    let origin = [-9.10, 6.64, -71.00];
    let mut tree = LodTree::default();
    tree.update(
        make_view(origin),
        LodContentBounds::unbounded(),
        |_, _, _| NodeEval::from_class(RegionClass::MaybeSurface),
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
            NodeEval::from_class(RegionClass::MaybeSurface)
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
fn omnidirectional_fallback_invariance_and_near_sphere_l0_protection() {
    let mut tree = LodTree::default();
    let dirs = [
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.577, 0.577, 0.577],
        [-0.707, -0.408, 0.577],
    ];

    // 1. 全向模式（zero/invalid camera_forward）下，360° 全向对称且脚下保持 L0。
    let omni_view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 8,
        ..LodViewParams::default()
    };
    tree.update(omni_view, LodContentBounds::unbounded(), |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
    assert_strict_partition(&tree);
    assert_eq!(
        tree.contains_l0(ChunkCoord::new(0, 0, -7)),
        tree.contains_l0(ChunkCoord::new(0, 0, 7))
    );

    // 2. 有向视锥原地任意 90°/180°/360° 转动时，48m 近身球内各方向持续保底为 L0。
    let mut view = omni_view;
    for fwd in dirs {
        view.camera_forward = fwd;
        tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
            NodeEval::from_class(RegionClass::MaybeSurface)
        });
        assert_strict_partition(&tree);
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    tree.contains_l0(ChunkCoord::new(cx, 0, cz)),
                    "朝向 {fwd:?} 下 48m 近身球内 ({cx}, 0, {cz}) 必须保底为 L0"
                );
            }
        }
    }
}

#[test]
fn subdivision_strictly_obeys_unified_sse_without_forced_near_l0_ring() {
    // 验证拆除强制近身 L0 圈特权后，近距节点仅在满足 SSE 判据时细分（Low 档 + 较宽 FOV 同样满足站立脚下 L0，
    // 而小参考视口下 SSE 不足的邻近节点不再被强制拉入 L0）。
    let mut wide_low_tree = LodTree::default();
    let wide_low_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 1.0, 0.0],
        fov_y_rad: 110.0_f32.to_radians(),
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Low,
        root_radius: 8,
        ..LodViewParams::default()
    };
    wide_low_tree.update(wide_low_view, LodContentBounds::unbounded(), |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
    assert_strict_partition(&wide_low_tree);
    assert!(wide_low_tree.contains_l0(ChunkCoord::new(0, 0, 0)));
    assert!(wide_low_tree.contains_l0(ChunkCoord::new(0, 0, 1)));

    // 小参考视口（viewport_height_px = 20.0, Low => focal ≈ 24.1px, split 距离 ~4.39m）：
    // 距相机 8m 的 L1(-1, 0, 0) 不满足 SSE > 5.5，不再受强制 L0 圈特权影响。
    let mut strict_sse_tree = LodTree::default();
    let strict_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 20.0,
        max_lod: 4,
        quality: LodQuality::Low,
        root_radius: 4,
        ..LodViewParams::default()
    };
    strict_sse_tree.update(strict_view, LodContentBounds::unbounded(), |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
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
        ([8.0, 15.5, 8.0], [0.0, 0.0, -1.0], 4_u8, LodQuality::Medium),
        ([24.0, 15.5, -16.0], [1.0, 0.0, 0.0], 4, LodQuality::Medium),
        (
            [128.0, 48.0, -190.0],
            [-0.5, 0.5, 0.7],
            4,
            LodQuality::Medium,
        ),
        ([128.0, 48.0, -190.0], [0.0, 1.0, 0.0], 4, LodQuality::High),
        ([140.0, 48.0, -210.0], [0.0, -1.0, 0.0], 3, LodQuality::Low),
        ([-80.0, 10.0, 320.0], [0.0, 0.0, 1.0], 0, LodQuality::Medium),
        (
            [8.0, 15.5, 8.0],
            [0.25, -0.22, -0.94],
            4,
            LodQuality::Medium,
        ),
    ];

    for (pos, fwd, max_lod, quality) in steps {
        let view = LodViewParams {
            camera_pos: pos,
            camera_forward: fwd,
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod,
            quality,
            root_radius: 4,
            ..LodViewParams::default()
        };
        let diff = tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
            NodeEval::from_class(RegionClass::MaybeSurface)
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
    let generator =
        crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
    let (gen_min_y, gen_max_y) = generator.non_uniform_y_bounds_m();
    let content = LodContentBounds::y_band(gen_min_y, gen_max_y);
    let view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 8,
        ..LodViewParams::default()
    };
    let mut clean_tree = LodTree::default();
    clean_tree.update(view, content, |_, min_m, max_m| {
        NodeEval::from_class(generator.classify_region(min_m, max_m))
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
            NodeEval::from_class(RegionClass::MaybeSurface)
        } else {
            NodeEval::from_class(generator.classify_region(min_m, max_m))
        }
    });
    assert!(!dirty_tree.is_desired(dirty_l3));
}

#[test]
fn dirty_chunks_use_uniform_1x_sse_and_bypass_terrain_band_pruning() {
    let generator =
        crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
    let content = generator.content_bounds();
    // (a) 生成器非均匀带内：节点 L1(0, 0, -10) 在 z ∈ [-320, -288]，距相机 z=8 为 d=296m；
    // 无论干净还是含脏块均按统一 1.0x SSE (≈ 2.94 <= 3.5) 保持 L1；近距节点也遵循同一 1.0x 阈值。
    let far_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -10));
    let view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 8,
        ..LodViewParams::default()
    };

    let mut clean_tree = LodTree::default();
    clean_tree.update(view, content, |_, min_m, max_m| {
        NodeEval::from_class(generator.classify_region(min_m, max_m))
    });
    assert!(clean_tree.is_desired(far_l1), "296m 处干净节点应停留在 L1");

    let mut dirty_tree = LodTree::default();
    dirty_tree.update(view, content, |node, min_m, max_m| {
        if far_l1.has_ancestor(node) || node == far_l1 {
            NodeEval::from_class(RegionClass::MaybeSurface)
        } else {
            NodeEval::from_class(generator.classify_region(min_m, max_m))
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
        camera_forward: [0.0, 1.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 8,
        ..LodViewParams::default()
    };
    let sky_l4 = LodCoord::new(4, ChunkCoord::new(0, 1, 0)); // y ∈ [256, 512)
    let sky_l3 = LodCoord::new(3, ChunkCoord::new(0, 2, 0)); // y ∈ [256, 384)

    let mut strict_sky = LodTree::default();
    strict_sky.update(sky_view, content, |_, min_m, max_m| {
        NodeEval::from_class(generator.classify_region(min_m, max_m))
    });
    assert_strict_partition(&strict_sky);
    assert!(
        !strict_sky.is_desired(sky_l4),
        "严格有限 Y 边界外的高空 L4(0,1,0) 不得生成多余区外粗根"
    );

    let expanded_sky_content = content.merge_axis(1, Some((256.0, 384.0)));
    let mut clean_sky = LodTree::default();
    clean_sky.update(sky_view, expanded_sky_content, |_, min_m, max_m| {
        NodeEval::from_class(generator.classify_region(min_m, max_m))
    });
    assert_strict_partition(&clean_sky);
    assert!(
        clean_sky.is_desired(sky_l4),
        "已纳入边界的干净高空 L4(0,1,0) 应由 AlwaysAir 裁剪停留在 L4"
    );

    let mut dirty_sky = LodTree::default();
    dirty_sky.update(sky_view, expanded_sky_content, |node, min_m, max_m| {
        if sky_l3.has_ancestor(node) || node == sky_l3 {
            NodeEval::from_class(RegionClass::MaybeSurface)
        } else {
            NodeEval::from_class(generator.classify_region(min_m, max_m))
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
        NodeEval::from_class(generator.classify_region(min_m, max_m))
    });
    assert!(clean_deep.is_desired(deep_l3));

    let mut dirty_deep = LodTree::default();
    dirty_deep.update(
        view,
        content.merge_axis(1, Some((-256.0, -128.0))),
        |node, min_m, max_m| {
            if deep_l2.has_ancestor(node) || node == deep_l2 {
                NodeEval::from_class(RegionClass::MaybeSurface)
            } else {
                NodeEval::from_class(generator.classify_region(min_m, max_m))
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
        DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        4,
        LodQuality::Medium,
    );
    let large = LodViewParams::from_focus(
        ChunkCoord::new(1, 2, -3),
        12,
        DEFAULT_FOV_Y_RAD,
        DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        4,
        LodQuality::Medium,
    );
    assert_eq!(small.viewport_height_px, DEFAULT_SSE_VIEWPORT_HEIGHT_PX);
    assert_eq!(large.viewport_height_px, DEFAULT_SSE_VIEWPORT_HEIGHT_PX);
    assert_eq!(small.fov_y_rad, DEFAULT_FOV_Y_RAD);
    assert_eq!(small.root_radius, 0);
    assert_eq!(large.root_radius, 12);
}

#[test]
fn wide_fov_maintains_2_to_1_balance_and_transition_spec_matches_finer_neighbors() {
    let generator =
        crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
    let content = generator.content_bounds();
    let mut tree = LodTree::default();
    let view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: 110.0_f32.to_radians(),
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Low,
        root_radius: 4,
        ..LodViewParams::default()
    };
    tree.update(view, content, |_, min_m, max_m| {
        NodeEval::from_class(generator.classify_region(min_m, max_m))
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
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 8,
        ..LodViewParams::default()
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
    let default_gen =
        crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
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
                NodeEval::from_class(RegionClass::MaybeSurface)
            } else {
                NodeEval::from_class(RegionClass::AlwaysAir)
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
                    NodeEval::from_class(RegionClass::MaybeSurface)
                } else {
                    NodeEval::from_class(RegionClass::AlwaysAir)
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
            camera_forward: [0.0, 1.0, 0.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: r,
            ..LodViewParams::default()
        };
        tree.update(view, content, |_, _, _| {
            NodeEval::from_class(RegionClass::MaybeSurface)
        });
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
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: r,
        ..LodViewParams::default()
    };
    let prev_len = tree.desired().len();
    let diff = tree.update(far_view, content, |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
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
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: r,
            ..LodViewParams::default()
        };
        let rcx = (cam_x / 256.0).floor() as i64;

        base_tree.update(view, base_content, |_, _, _| {
            NodeEval::from_class(RegionClass::MaybeSurface)
        });
        assert_strict_partition(&base_tree);
        assert_eq!(base_tree.root_axis_span(0), Some((rcx - r, rcx + r)));
        assert_eq!(base_tree.root_axis_span(1), Some((0, 0)));
        assert_eq!(base_tree.root_axis_span(2), Some((-1, 0)));
        assert_eq!(base_tree.root_count(), (2 * r + 1) as usize * 2);
        assert!(base_tree.contains_l0(view.focus_chunk()));

        merged_tree.update(view, merged, |_, _, _| {
            NodeEval::from_class(RegionClass::MaybeSurface)
        });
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
    let classify = |_node: LodCoord, min_m: [f32; 3], max_m: [f32; 3]| -> NodeEval {
        // 严格位于实心核内部的节点返回 AlwaysSolid（不细分）。
        if min_m[0] >= solid_core_min[0]
            && max_m[0] <= solid_core_max[0]
            && min_m[1] >= solid_core_min[1]
            && max_m[1] <= solid_core_max[1]
            && min_m[2] >= solid_core_min[2]
            && max_m[2] <= solid_core_max[2]
        {
            return NodeEval::from_class(RegionClass::AlwaysSolid);
        }
        if boxes_overlap(min_m, max_m, tower_min, tower_max)
            || boxes_overlap(min_m, max_m, island_min, island_max)
        {
            NodeEval::from_class(RegionClass::MaybeSurface)
        } else {
            NodeEval::from_class(RegionClass::AlwaysAir)
        }
    };

    for &(cam_pos, expect_tower_l0, expect_island_l0) in &[
        ([56.0_f32, 64.0, 32.0], true, false),
        ([192.0_f32, 64.0, 32.0], false, false),
        ([328.0_f32, 64.0, 32.0], false, true),
    ] {
        let view = LodViewParams {
            camera_pos: cam_pos,
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 8,
            ..LodViewParams::default()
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
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        max_lod: 2,
        quality: LodQuality::Medium,
        root_radius: 2,
        ..LodViewParams::default()
    };
    let mut tree = LodTree::default();
    tree.update(view, LodContentBounds::unbounded(), |node, _, _| {
        if dirty_l0.has_ancestor(node) {
            NodeEval::from_class(RegionClass::MaybeSurface)
        } else {
            NodeEval::from_class(RegionClass::AlwaysAir)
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
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 4,
        ..LodViewParams::default()
    };

    // 1. 极端负有限区间 (-2e30, -1e30)：saturating_sub(1) 绝不在 debug 下溢出或在 release 回绕为 i64::MAX。
    let extreme = LodContentBounds::from_axes(
        Some((-2.0e30_f32, -1.0e30_f32)),
        Some((0.0, 256.0)),
        Some((0.0, 256.0)),
    );
    let mut tree = LodTree::default();
    tree.update(view, extreme, |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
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
    nf_tree.update(view, non_finite, |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
    merged_nf_tree.update(view, merged_nf, |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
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
        empty_tree.update(view, empty_bounds, |_, _, _| {
            NodeEval::from_class(RegionClass::MaybeSurface)
        });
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
        mono_tree.update(view, ab, |_, _, _| {
            NodeEval::from_class(RegionClass::MaybeSurface)
        });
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
    evaluate: &mut impl FnMut(LodCoord, [f32; 3], [f32; 3]) -> NodeEval,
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
        if !evaluate(leaf, min_m, max_m).class.may_have_surface() {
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
    let mut classify = |_, _, _| NodeEval::from_class(RegionClass::MaybeSurface);
    let target_view = LodViewParams {
        camera_pos: [87.0, 16.0, 16.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        viewport_height_px: 110.0,
        max_lod: 3,
        quality: LodQuality::Low,
        root_radius: 1,
        ..LodViewParams::default()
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
    // Low (5.5) + 90° + 33px 下 L1/L2/L3/L4 细分半径分别为 3m/6m/12m/24m；
    // 相机置于 [223.5, 16.0, 16.0]，使 L1(7,0,0) (x∈[224,256)) 满足 SSE 拆分，
    // 而 x=256m 外侧 L4(1,0,0) 距相机 32.5m >= 24m 不满足 SSE 拆分，只能通过三级级联平衡收口。
    let mut classify = |_, _, _| NodeEval::from_class(RegionClass::MaybeSurface);
    let view = LodViewParams {
        camera_pos: [223.5, 16.0, 16.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        viewport_height_px: 33.0,
        max_lod: 4,
        quality: LodQuality::Low,
        root_radius: 1,
        ..LodViewParams::default()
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
    let generator =
        crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
    let bounded_content = generator.content_bounds();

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
        for viewport_height_px in [33.0_f32, 110.0_f32] {
            for use_terrain_bounds in [false, true] {
                let mut inc_tree = LodTree::default();
                let content = if use_terrain_bounds {
                    bounded_content
                } else {
                    LodContentBounds::unbounded()
                };
                let mut classify =
                    |_node: LodCoord, min_m: [f32; 3], max_m: [f32; 3]| -> NodeEval {
                        if use_terrain_bounds {
                            NodeEval::from_class(generator.classify_region(min_m, max_m))
                        } else {
                            NodeEval::from_class(RegionClass::MaybeSurface)
                        }
                    };

                for (idx, &pos) in poses.iter().enumerate() {
                    let view = LodViewParams {
                        camera_pos: pos,
                        camera_forward: [1.0, 0.0, 0.0],
                        fov_y_rad: std::f32::consts::FRAC_PI_2,
                        viewport_height_px,
                        max_lod,
                        quality: LodQuality::Low,
                        root_radius: 2,
                        ..LodViewParams::default()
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
                        "max_lod={max_lod} vh={viewport_height_px} bounds={use_terrain_bounds} step={idx} pos={pos:?} desired 与冷启动不一致"
                    );
                    assert_eq!(
                        inc_tree.desired_l0(),
                        cold_tree.desired_l0(),
                        "max_lod={max_lod} vh={viewport_height_px} bounds={use_terrain_bounds} step={idx} desired_l0 与冷启动不一致"
                    );
                    assert_eq!(
                        inc_tree.split_nodes, cold_tree.split_nodes,
                        "max_lod={max_lod} vh={viewport_height_px} bounds={use_terrain_bounds} step={idx} split_nodes 与冷启动不一致"
                    );
                    assert_eq!(
                        inc_tree.balance_forced, cold_tree.balance_forced,
                        "max_lod={max_lod} vh={viewport_height_px} bounds={use_terrain_bounds} step={idx} balance_forced 与冷启动不一致"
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
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        viewport_height_px: 110.0,
        max_lod: 3,
        quality: LodQuality::Low,
        root_radius: 1,
        ..LodViewParams::default()
    };
    let cleared_l2 = LodCoord::new(2, ChunkCoord::new(2, 0, 0));
    let mut classify_all = |_, _, _| NodeEval::from_class(RegionClass::MaybeSurface);
    let mut classify_cleared_l2 = |node: LodCoord, _, _| {
        if node.has_ancestor(cleared_l2) {
            NodeEval::from_class(RegionClass::AlwaysAir)
        } else {
            NodeEval::from_class(RegionClass::MaybeSurface)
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
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        viewport_height_px: 33.0,
        max_lod: 4,
        quality: LodQuality::Low,
        root_radius: 1,
        ..LodViewParams::default()
    };
    let cleared_l3 = LodCoord::new(3, ChunkCoord::new(2, 0, 0));
    let mut classify_cleared_l3 = |node: LodCoord, _, _| {
        if node.has_ancestor(cleared_l3) {
            NodeEval::from_class(RegionClass::AlwaysAir)
        } else {
            NodeEval::from_class(RegionClass::MaybeSurface)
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
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        viewport_height_px: 33.0,
        max_lod: 4,
        quality: LodQuality::Low,
        root_radius: 1,
        ..LodViewParams::default()
    };
    let parent_l3 = LodCoord::new(3, ChunkCoord::new(2, 0, 0));
    let child_l2 = LodCoord::new(2, ChunkCoord::new(4, 0, 0));
    let mut classify_all = |_, _, _| NodeEval::from_class(RegionClass::MaybeSurface);
    let mut classify_parent_only_air = |node: LodCoord, _, _| {
        if node == parent_l3 {
            NodeEval::from_class(RegionClass::AlwaysAir)
        } else {
            NodeEval::from_class(RegionClass::MaybeSurface)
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
fn balanced_tau_split_px_and_2k_vs_720p_projection_difference() {
    assert_eq!(LodQuality::High.tau_split_px(), 2.5);
    assert_eq!(LodQuality::Medium.tau_split_px(), 3.5);
    assert_eq!(LodQuality::Low.tau_split_px(), 5.5);

    // 296m 处的 L1(0, 0, -10) (z ∈ [-320, -288))：
    // - 720p Medium (focal ≈ 869px, tau = 3.5): sse = 869 / 296 ≈ 2.94 <= 3.5 -> 保持 L1；
    // - 1440p Medium (focal ≈ 1738px, tau = 3.5): sse = 1738 / 296 ≈ 5.87 > 3.5 -> 细分为 L0。
    let probe_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -10));
    let view_720p = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 4,
        ..LodViewParams::default()
    };
    let view_2k = LodViewParams {
        viewport_height_px: 1440.0,
        ..view_720p
    };

    let mut tree_720p = LodTree::default();
    let mut tree_2k = LodTree::default();
    tree_720p.update(view_720p, LodContentBounds::unbounded(), |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
    tree_2k.update(view_2k, LodContentBounds::unbounded(), |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
    assert_strict_partition(&tree_720p);
    assert_strict_partition(&tree_2k);

    assert!(tree_720p.is_desired(probe_l1), "720p 下 296m 处应停留在 L1");
    assert!(!tree_2k.is_desired(probe_l1), "2K 下 296m 处应细化为 L0");
    assert!(tree_2k.desired_l0().len() > tree_720p.desired_l0().len());
}

#[test]
fn frustum_offscreen_coarsening_guard_angle_near_omni_and_invalid_forward() {
    let base_view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        camera_up: [0.0, 1.0, 0.0],
        fov_y_rad: DEFAULT_FOV_Y_RAD,
        aspect_ratio: 16.0 / 9.0,
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 4,
    };

    let mut tree = LodTree::default();
    tree.update(base_view, LodContentBounds::unbounded(), |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
    assert_strict_partition(&tree);

    // 1. 视锥正前方 104m (L1(0, 0, -4), z ∈ [-128, -96))：SSE ≈ 8.36 > 3.5 -> 细分为 L0。
    let front_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -4));
    assert!(!tree.is_desired(front_l1), "视锥正前方 104m 应细分为 L0");

    // 2. 视锥正后方 120m (L1(0, 0, 4), z ∈ [128, 160))：SSE ≈ 7.24 <= 4 * 3.5 = 14.0 -> 降级保留 L1。
    let back_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, 4));
    assert!(
        tree.is_desired(back_l1),
        "视锥正后方 120m 应降级保留 L1 粗壳"
    );

    // 3. +15° 安全护边测试：45° 水平半视角约 36.36°，+15° 后约 51.36°；
    //    L1(2, 0, -3) (x ∈ [64, 96), z ∈ [-96, -64)) 距相机最正角点约 42° < 51.36° 且 d ≈ 92m，
    //    虽然超出原始 36.36° 水平视锥，但仍在护边内，按 1× 阈值细分；
    //    而正侧方 90° L1(4, 0, 0) (x ∈ [128, 160), z ∈ [0, 32)) 位于护边外 (d=120m)，保留为 L1。
    let guard_l1 = LodCoord::new(1, ChunkCoord::new(2, 0, -3));
    let side_l1 = LodCoord::new(1, ChunkCoord::new(4, 0, 0));
    assert!(
        !tree.is_desired(guard_l1),
        "+15° 安全护边内节点应按 1× 阈值细分"
    );
    assert!(tree.is_desired(side_l1), "+15° 护边外正侧节点应降级保留 L1");

    // 4. 48m 近身球 360° 保底：正后方 L1(0, 0, 1) (z ∈ [32, 64), d_min = 24m <= 48m) 必须细分为 L0。
    assert!(tree.contains_l0(ChunkCoord::new(0, 0, 2)));
    assert!(tree.contains_l0(ChunkCoord::new(0, 0, 3)));

    // 5. 非法 / 零 camera_forward（以及共线 camera_up）安全回退，绝不崩溃且零 forward 时全向对称。
    for bad_fwd in [
        [0.0, 0.0, 0.0],
        [f32::NAN, 0.0, -1.0],
        [f32::INFINITY, 0.0, 0.0],
    ] {
        let mut omni_tree = LodTree::default();
        let omni_view = LodViewParams {
            camera_forward: bad_fwd,
            ..base_view
        };
        omni_tree.update(omni_view, LodContentBounds::unbounded(), |_, _, _| {
            NodeEval::from_class(RegionClass::MaybeSurface)
        });
        assert_strict_partition(&omni_tree);
        assert!(
            !omni_tree.is_desired(back_l1),
            "非法/零 forward {bad_fwd:?} 应退化为全向，后方同距处对称细化"
        );
    }

    let mut collinear_tree = LodTree::default();
    collinear_tree.update(
        LodViewParams {
            camera_forward: [0.0, 1.0, 0.0],
            camera_up: [0.0, 1.0, 0.0],
            ..base_view
        },
        LodContentBounds::unbounded(),
        |_, _, _| NodeEval::from_class(RegionClass::MaybeSurface),
    );
    assert_strict_partition(&collinear_tree);
}

#[test]
fn multi_step_move_and_large_rotations_match_cold_start_and_2_to_1_balance() {
    let generator =
        crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
    let content = generator.content_bounds();
    let mut evaluate = |_node: LodCoord, min_m: [f32; 3], max_m: [f32; 3]| -> NodeEval {
        NodeEval::from_class(generator.classify_region(min_m, max_m))
    };

    let steps = [
        (
            [8.0_f32, 16.0, 8.0],
            [0.0_f32, 0.0, -1.0],
            [0.0_f32, 1.0, 0.0],
            16.0 / 9.0,
        ),
        (
            [8.0, 16.0, 8.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            16.0 / 9.0,
        ), // +90°
        (
            [8.0, 16.0, 8.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            16.0 / 9.0,
        ), // 180°
        (
            [72.0, 20.0, -48.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            21.0 / 9.0,
        ), // 移动 + 90° + 超宽比
        (
            [140.0, 24.0, -120.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            4.0 / 3.0,
        ), // 移动 + 180° + 窄比
        (
            [140.0, 24.0, -120.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            16.0 / 9.0,
        ), // 仰视 90°
        (
            [8.0, 16.0, 8.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            16.0 / 9.0,
        ), // 俯视 180°
    ];

    let mut inc_tree = LodTree::default();
    for (idx, &(pos, fwd, up, aspect)) in steps.iter().enumerate() {
        let view = LodViewParams {
            camera_pos: pos,
            camera_forward: fwd,
            camera_up: up,
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            aspect_ratio: aspect,
            viewport_height_px: 1080.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 4,
        };
        let prev = inc_tree.desired().clone();
        let diff = inc_tree.update(view, content, &mut evaluate);
        assert_diff_matches(&prev, &diff, inc_tree.desired());
        assert_strict_2_to_1_balance_and_tables(&inc_tree, &mut evaluate);

        let mut cold_tree = LodTree::default();
        cold_tree.update(view, content, &mut evaluate);
        assert_strict_2_to_1_balance_and_tables(&cold_tree, &mut evaluate);

        assert_eq!(
            inc_tree.desired(),
            cold_tree.desired(),
            "step {idx} desired 不一致"
        );
        assert_eq!(
            inc_tree.desired_l0(),
            cold_tree.desired_l0(),
            "step {idx} desired_l0 不一致"
        );
        assert_eq!(
            inc_tree.split_nodes, cold_tree.split_nodes,
            "step {idx} split_nodes 不一致"
        );
        assert_eq!(
            inc_tree.balance_forced, cold_tree.balance_forced,
            "step {idx} balance_forced 不一致"
        );
    }
}

#[test]
fn content_geometric_error_scales_flat_vs_steep_and_protects_dirty_chunks() {
    use crate::worldgen::{TerrainConfig, TerrainFieldMode, TerrainGenerator};

    let flat_gen = TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 6,
        sea_level: 0,
        relief: 0.0,
        caves: false,
    });
    let steep_gen = TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 6,
        sea_level: -64,
        relief: 40.0,
        caves: false,
    });

    // 1. 验证平坦地形评估返回 MIN_GEOM_ERROR_SCALE (~0.30)，陡峭地形返回更高 error_scale。
    let probe_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -4)); // z ∈ [-128, -96), d_min = 104m
    let flat_eval = flat_gen.evaluate_lod_node_in_mode(probe_l1, TerrainFieldMode::Full);
    assert!(flat_eval.class.may_have_surface());
    assert!(
        (flat_eval.error_scale - MIN_GEOM_ERROR_SCALE).abs() < 1e-4,
        "平坦地形 error_scale 应落到 MIN_GEOM_ERROR_SCALE (0.30)，实得 {}",
        flat_eval.error_scale
    );

    let mut max_steep_scale = 0.0_f32;
    for cz in -6..-2 {
        for cx in -3..=3 {
            let e = steep_gen.evaluate_lod_node_in_mode(
                LodCoord::new(1, ChunkCoord::new(cx, 0, cz)),
                TerrainFieldMode::Full,
            );
            if e.class.may_have_surface() {
                max_steep_scale = max_steep_scale.max(e.error_scale);
            }
        }
    }
    assert!(
        max_steep_scale > 0.85,
        "陡峭起伏地形必须产生高几何误差缩放（> 0.85），实得 {max_steep_scale}"
    );

    // 2. 相同距离 104m (720p, Medium: base_sse ≈ 8.36 > 3.5)：
    //    - 平坦地形 (scale = 0.30): 8.36 * 0.30 = 2.51 <= 3.5 -> 保持 L1；
    //    - 同处若为玩家编辑脏块 (error_scale = 1.0): 8.36 * 1.0 = 8.36 > 3.5 -> 细分为 L0；
    //    - 陡峭地形在同距视锥前方产生显著更多 L0 细节块。
    let view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        viewport_height_px: 720.0,
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 4,
        ..LodViewParams::default()
    };

    let mut flat_tree = LodTree::default();
    flat_tree.update(view, flat_gen.content_bounds(), |node, _, _| {
        flat_gen.evaluate_lod_node_in_mode(node, TerrainFieldMode::Full)
    });
    assert_strict_partition(&flat_tree);
    assert!(
        flat_tree.is_desired(probe_l1),
        "104m 处纯平坦 L1 应因低几何误差停留在 L1"
    );

    let mut dirty_tree = LodTree::default();
    dirty_tree.update(view, flat_gen.content_bounds(), |node, _, _| {
        if node == probe_l1 || probe_l1.has_ancestor(node) {
            NodeEval::from_class(RegionClass::MaybeSurface)
        } else {
            flat_gen.evaluate_lod_node_in_mode(node, TerrainFieldMode::Full)
        }
    });
    assert_strict_partition(&dirty_tree);
    assert!(
        !dirty_tree.is_desired(probe_l1),
        "104m 处玩家编辑脏块必须保持 error_scale = 1.0 并细分为 L0"
    );

    let mut steep_tree = LodTree::default();
    steep_tree.update(view, steep_gen.content_bounds(), |node, _, _| {
        steep_gen.evaluate_lod_node_in_mode(node, TerrainFieldMode::Full)
    });
    assert_strict_partition(&steep_tree);
    assert!(
        steep_tree.desired_l0().len() > flat_tree.desired_l0().len(),
        "陡峭地形应比平坦地形保留更多 L0 细节 (steep={}, flat={})",
        steep_tree.desired_l0().len(),
        flat_tree.desired_l0().len()
    );
}

#[test]
fn suppress_subdivision_keeps_coarse_fallback_and_still_balances_watertight() {
    let view = LodViewParams {
        camera_pos: [87.0, 16.0, 16.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        viewport_height_px: 110.0,
        max_lod: 3,
        quality: LodQuality::Low,
        root_radius: 1,
        ..LodViewParams::default()
    };

    // 1. 若 L1(3,0,0) 自身也抑制细分（无相邻更细子块迫使平衡），则保留为粗叶兜底。
    let l1_inner = LodCoord::new(1, ChunkCoord::new(3, 0, 0));
    let mut suppressed_tree = LodTree::default();
    suppressed_tree.update(view, LodContentBounds::unbounded(), |node, _, _| {
        let mut eval = NodeEval::from_class(RegionClass::MaybeSurface);
        if node == l1_inner {
            eval.suppress_subdivision = true;
        }
        eval
    });
    assert_strict_partition(&suppressed_tree);
    assert!(
        suppressed_tree.is_desired(l1_inner),
        "suppress_subdivision = true 且无 2:1 平衡迫使时应保留粗节点兜底"
    );

    // 2. 若仅对 L2(2,0,0) 设置 suppress_subdivision = true，但邻块 L1(3,0,0) 拆分为 L0，
    //    由于 is_clean_uniform 仅检查 !class.may_have_surface()，L2(2,0,0) 仍须被 2:1 平衡强拆以保水密。
    let balanced_l2 = LodCoord::new(2, ChunkCoord::new(2, 0, 0));
    let mut evaluate_l2_suppressed = |node: LodCoord, _, _| {
        let mut eval = NodeEval::from_class(RegionClass::MaybeSurface);
        if node == balanced_l2 {
            eval.suppress_subdivision = true;
        }
        eval
    };
    let mut balanced_tree = LodTree::default();
    balanced_tree.update(
        view,
        LodContentBounds::unbounded(),
        &mut evaluate_l2_suppressed,
    );
    assert_strict_2_to_1_balance_and_tables(&balanced_tree, &mut evaluate_l2_suppressed);
    assert!(
        balanced_tree.is_split(balanced_l2) && balanced_tree.balance_forced.contains(&balanced_l2),
        "邻块触发 2:1 平衡时，suppress_subdivision = true 的表面节点仍须强制裂开保水密"
    );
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
fn incremental_suppress_subdivision_prevents_4_to_1_and_matches_cold() {
    let suppressed_b = LodCoord::new(2, ChunkCoord::new(1, 0, 0));
    let content = LodContentBounds {
        x: Some((0.0, 256.0)),
        y: Some((0.0, 128.0)),
        z: Some((0.0, 128.0)),
    };
    let mut evaluate = |node: LodCoord, _, _| {
        let mut eval = NodeEval::from_class(RegionClass::MaybeSurface);
        if node == suppressed_b {
            eval.suppress_subdivision = true;
        }
        eval
    };

    let view1 = LodViewParams {
        camera_pos: [48.0, 16.0, 16.0],
        camera_forward: [0.0, 0.0, 0.0],
        fov_y_rad: std::f32::consts::FRAC_PI_2,
        viewport_height_px: 132.0,
        max_lod: 3,
        quality: LodQuality::Low,
        root_radius: 1,
        ..LodViewParams::default()
    };
    let view2 = LodViewParams {
        camera_pos: [78.0, 16.0, 16.0],
        ..view1
    };

    let mut inc = LodTree::default();
    let d1 = inc.update(view1, content, &mut evaluate);
    assert_diff_matches(&HashSet::new(), &d1, inc.desired());
    assert_strict_2_to_1_balance_and_tables(&inc, &mut evaluate);

    let prev_desired = inc.desired().clone();
    let d2 = inc.update(view2, content, &mut evaluate);
    assert_diff_matches(&prev_desired, &d2, inc.desired());
    assert_strict_2_to_1_balance_and_tables(&inc, &mut evaluate);

    let mut cold = LodTree::default();
    cold.update(view2, content, &mut evaluate);
    assert_strict_2_to_1_balance_and_tables(&cold, &mut evaluate);
    assert_trees_tables_eq(&inc, &cold, "suppress_subdivision 移动增量 vs 冷启动");
}

#[test]
fn incremental_nonmonotonic_error_scale_matches_same_view_and_cold() {
    let low_scale_l2 = LodCoord::new(2, ChunkCoord::new(3, 0, 0));
    let mut evaluate = |node: LodCoord, _, _| {
        if node == low_scale_l2 {
            NodeEval::with_error_scale(RegionClass::MaybeSurface, MIN_GEOM_ERROR_SCALE)
        } else {
            NodeEval::from_class(RegionClass::MaybeSurface)
        }
    };
    let view = LodViewParams {
        camera_pos: [8.0, 16.0, 8.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: 45.0_f32.to_radians(),
        viewport_height_px: 720.0,
        max_lod: 2,
        quality: LodQuality::Medium,
        root_radius: 3,
        ..LodViewParams::default()
    };

    let mut tree = LodTree::default();
    let d1 = tree.update(view, LodContentBounds::unbounded(), &mut evaluate);
    assert_diff_matches(&HashSet::new(), &d1, tree.desired());
    assert_strict_2_to_1_balance_and_tables(&tree, &mut evaluate);

    let first_desired = tree.desired().clone();
    let first_l0 = tree.desired_l0().clone();
    let first_split = tree.split_nodes.clone();
    let first_balance = tree.balance_forced.clone();

    let d2 = tree.update(view, LodContentBounds::unbounded(), &mut evaluate);
    assert!(
        d2.added.is_empty() && d2.removed.is_empty(),
        "相同视口二次 update 不应产生多余变更: added={}, removed={}",
        d2.added.len(),
        d2.removed.len()
    );
    assert_diff_matches(&first_desired, &d2, tree.desired());
    assert_strict_2_to_1_balance_and_tables(&tree, &mut evaluate);
    assert_eq!(tree.desired(), &first_desired, "二次刷新 desired 不一致");
    assert_eq!(tree.desired_l0(), &first_l0, "二次刷新 desired_l0 不一致");
    assert_eq!(tree.split_nodes, first_split, "二次刷新 split_nodes 不一致");
    assert_eq!(
        tree.balance_forced, first_balance,
        "二次刷新 balance_forced 不一致"
    );

    let mut cold = LodTree::default();
    cold.update(view, LodContentBounds::unbounded(), &mut evaluate);
    assert_trees_tables_eq(&tree, &cold, "非单调 error_scale 增量 vs 冷启动");
}

#[test]
fn incremental_rotation_and_movement_with_nonmonotonic_error_scale_and_suppression_matches_cold() {
    let mut evaluate = |node: LodCoord, _, _| {
        let h = node.coord.x.wrapping_mul(73_856_093)
            ^ node.coord.y.wrapping_mul(19_349_663)
            ^ node.coord.z.wrapping_mul(83_492_791)
            ^ i64::from(node.level);
        let mod_v = h.rem_euclid(7);
        if mod_v == 0 {
            NodeEval {
                class: RegionClass::MaybeSurface,
                error_scale: 1.0,
                suppress_subdivision: true,
            }
        } else if mod_v <= 3 {
            NodeEval::with_error_scale(RegionClass::MaybeSurface, MIN_GEOM_ERROR_SCALE)
        } else {
            NodeEval::from_class(RegionClass::MaybeSurface)
        }
    };

    let steps = [
        ([0.0, 20.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        ([12.0, 20.0, -18.0], [0.7, 0.0, -0.7], [0.0, 1.0, 0.0]),
        ([40.0, 24.0, -48.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([64.0, 28.0, -32.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([24.0, 18.0, 16.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([48.0, 22.0, -8.0], [0.5, -0.4, 0.7], [0.2, 0.9, 0.0]),
        ([0.0, 20.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
    ];

    let mut inc = LodTree::default();
    for (idx, &(pos, fwd, up)) in steps.iter().enumerate() {
        let view = LodViewParams {
            camera_pos: pos,
            camera_forward: fwd,
            camera_up: up,
            fov_y_rad: 70.0_f32.to_radians(),
            aspect_ratio: 16.0 / 9.0,
            viewport_height_px: 720.0,
            max_lod: 3,
            quality: LodQuality::Medium,
            root_radius: 2,
        };
        let prev_desired = inc.desired().clone();
        let diff = inc.update(view, LodContentBounds::unbounded(), &mut evaluate);
        assert_diff_matches(&prev_desired, &diff, inc.desired());
        assert_strict_2_to_1_balance_and_tables(&inc, &mut evaluate);

        let mut cold = LodTree::default();
        cold.update(view, LodContentBounds::unbounded(), &mut evaluate);
        assert_strict_2_to_1_balance_and_tables(&cold, &mut evaluate);
        assert_trees_tables_eq(&inc, &cold, &format!("混合非单调 step {idx}"));
    }
}

#[test]
fn frustum_fifth_halfspace_excludes_behind_camera_under_wide_fov_and_large_guard() {
    let view = LodViewParams {
        camera_pos: [64.0, 73.0, -1.0],
        camera_forward: [0.0, 0.0, -1.0],
        camera_up: [
            -std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
        ],
        fov_y_rad: 120.0_f32.to_radians(),
        aspect_ratio: 1.0,
        viewport_height_px: 720.0,
        max_lod: 3,
        quality: LodQuality::Low,
        root_radius: 2,
    };

    let target_l3 = LodCoord::new(3, ChunkCoord::new(0, 1, 0));
    let (min_m, max_m) = node_bounds_m(target_l3);
    let frustum = LodFrustum::from_view(view);
    assert!(
        !frustum.intersects_aabb(min_m, max_m),
        "完全在相机背后的 L3(0,1,0) 必须被第 5 个前半空间平面严格剔除"
    );

    let mut tree = LodTree::default();
    tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
        NodeEval::from_class(RegionClass::MaybeSurface)
    });
    assert_strict_partition(&tree);
    let behind_l2_lower = LodCoord::new(2, ChunkCoord::new(0, 2, 0));
    let behind_l2_upper = LodCoord::new(2, ChunkCoord::new(0, 3, 0));
    let behind_far_l3 = LodCoord::new(3, ChunkCoord::new(0, 1, 1));
    assert!(
        tree.balance_forced.contains(&target_l3) && tree.balance_forced.contains(&behind_l2_lower),
        "相机背后的 L3(0,1,0) 及其紧邻 y=128 的 L2(0,2,0) 只能因近身 L0 触发 2:1 平衡而被迫拆分，绝不得主动细化"
    );
    assert!(
        tree.is_desired(behind_l2_upper),
        "相机背后不接邻近身 L0 的 L2(0,3,0) 必须保持为粗叶"
    );
    assert!(
        tree.is_desired(behind_far_l3),
        "相机背后的 L3(0,1,1) 应使用 4× 视锥外粗壳阈值而保持不误裂"
    );

    // 即使双轴含护边均 >= 85°，仍应保留前方半空间裁剪，绝不退化为全向放行。
    let wide_view = LodViewParams {
        fov_y_rad: 150.0_f32.to_radians(),
        aspect_ratio: 2.5,
        ..view
    };
    let wide_frustum = LodFrustum::from_view(wide_view);
    assert!(
        !wide_frustum.intersects_aabb(min_m, max_m),
        "双轴含护边 >= 85° 时，严格位于相机背后的 AABB 仍须判定为视锥外"
    );
    assert!(
        wide_frustum.intersects_aabb([0.0, 0.0, -128.0], [128.0, 128.0, -2.0]),
        "位于相机前方的 AABB 应判定为视锥内"
    );
}

#[test]
fn default_terrain_l1_to_l4_has_gentle_and_steep_error_scales_and_protects_dirty() {
    use crate::lod_overlay::LodOverlay;
    use crate::worldgen::{MacroShellClass, TerrainConfig, TerrainFieldMode, TerrainGenerator};

    let terrain = TerrainGenerator::new(TerrainConfig::default());
    for lod in 1..=4_u8 {
        let mut min_scale = f32::INFINITY;
        let mut max_scale = 0.0_f32;
        let mut surface_count = 0_usize;
        for cy in -2..=2 {
            for cz in -12..=12 {
                for cx in -12..=12 {
                    let node = LodCoord::new(lod, ChunkCoord::new(cx, cy, cz));
                    let (shell, scale) = terrain.eval_macro_shell_lod_node_local(node);
                    if shell == MacroShellClass::SurfaceBand {
                        surface_count += 1;
                        min_scale = min_scale.min(scale);
                        max_scale = max_scale.max(scale);
                    }
                }
            }
        }
        assert!(surface_count > 0, "L{lod} 未找到 SurfaceBand 节点");
        assert!(
            min_scale <= 0.65,
            "默认地形 L{lod} 应存在平缓低误差节点 (<= 0.65)，实测 min_scale={min_scale} (count={surface_count})"
        );
        assert!(
            max_scale >= 0.85,
            "默认地形 L{lod} 应存在陡峭/海岸线高误差节点 (>= 0.85)，实测 max_scale={max_scale} (count={surface_count})"
        );
    }

    // 验证编辑脏块（LodOverlay）强制返回 error_scale = 1.0，绝不被平缓误差降粗。
    let probe = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let mut overlay = LodOverlay::default();
    overlay.register_stored_coords(&[ChunkCoord::new(0, 0, 0)], 4);
    assert!(overlay.has_dirty_in_node(probe));
    let eval = if overlay.has_dirty_in_node(probe) {
        NodeEval::from_class(RegionClass::MaybeSurface)
    } else {
        terrain.evaluate_lod_node_in_mode(probe, TerrainFieldMode::Full)
    };
    assert_eq!(eval.error_scale, 1.0);
}
