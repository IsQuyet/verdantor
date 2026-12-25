use super::{
    super::{scheduling::InFlightL0Mesh, *},
    fixtures::{TempWorldDir, lod_config, m1_config, view_params, wait_idle},
};
use crate::{
    content::ContentRegistry,
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::LodQuality,
    storage::WorldStorage,
    worldgen::{TerrainConfig, TerrainGenerator},
};
use std::{sync::Arc, time::Duration, time::Instant};
use voxel::{CHUNK_EDGE, CHUNK_VOLUME, ChunkCoord, VoxelSample, WorldVoxel};

#[test]
fn local_collision_readiness_ignores_distant_backlog_and_blocks_on_local_remesh_or_fault() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 8, 0));
    let view = view_params(
        [8.0, 12.0, 8.0],
        [0.0, 1.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        8,
    );
    streamer.update_view(view);
    let _ = wait_idle(&mut streamer);

    let local_min = [7.0, 1.0, 7.0];
    let local_max = [9.0, 4.0, 9.0];
    assert!(streamer.is_aabb_collision_ready(local_min, local_max));

    // 1. 远处积压大量在途与待流式任务时，局部碰撞就绪判定必须立即放行（零全局阻塞）。
    for i in 10..260_i64 {
        let far = ChunkCoord::new(i, 0, i);
        streamer
            .scheduling
            .push_pending_gen_for_test(false, 1_000_000 + i128::from(i), far);
        streamer
            .scheduling
            .insert_in_flight_gen(far, 10_000 + i as u64);
        streamer
            .scheduling
            .push_pending_lod_regular(1_000_000, LodCoord::new(2, ChunkCoord::new(i, 0, 0)));
    }
    assert!(!streamer.is_idle());
    assert!(
        streamer.is_aabb_collision_ready(local_min, local_max),
        "远处存在大量流式积压时，局部碰撞就绪不得被阻塞"
    );

    // 2. 局部块进入构网/重算中时必须暂缓，完成后立即恢复就绪。
    let local_coord = ChunkCoord::new(0, 0, 0);
    let local_rev = streamer.surface_input_rev(local_coord);
    streamer.scheduling.insert_in_flight_mesh(
        local_coord,
        InFlightL0Mesh {
            ticket: 99_999,
            key: DeliveryKey::L0Full {
                input_rev: local_rev,
            },
            physics_producer: false,
        },
    );
    assert!(
        !streamer.is_aabb_collision_ready(local_min, local_max),
        "局部块在途重构网期间必须暂缓"
    );
    streamer.scheduling.remove_in_flight_mesh(local_coord);
    assert!(streamer.is_aabb_collision_ready(local_min, local_max));

    // 3. 局部块发生故障时，绝不能当作安全空空气通行。
    streamer
        .residency
        .insert_fault_for_test(local_coord, "injected read fault".to_owned());
    assert!(
        !streamer.is_aabb_collision_ready(local_min, local_max),
        "局部故障块不得被误判为可安全通行的碰撞空气"
    );
}

#[test]
fn staged_l0_refinement_shares_collider_immediately_without_premature_render_swap() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 64, 0));
    // 1. 先停在远景让粗祖先 L4(0, 0, 0) [0..256m] 交付（d=1144m => SSE≈6.07 < 7.0 保持 L4）。
    streamer.update_view(view_params(
        [1400.0, 16.0, 8.0],
        [-1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        8,
    ));
    let _ = wait_idle(&mut streamer);
    let l4_anc = LodCoord::new(4, ChunkCoord::new(0, 0, 0));
    assert!(streamer.is_delivered(l4_anc));

    // 2. 切回 [8, 16, 8] 触发 L4 -> L0 细化，但限制只推进近处少数块且让远处兄弟块仍未生成。
    streamer.set_in_flight_limits(16, 16);
    streamer.update_view(view_params(
        [8.0, 16.0, 8.0],
        [0.0, 0.0, -1.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        6,
    ));

    let local_coord = ChunkCoord::new(0, 0, 0);
    let local_l0 = LodCoord::l0(local_coord);
    let mut staged_events = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !streamer.delivery.staged_contains(local_l0) && !streamer.is_delivered(local_l0) {
        assert!(Instant::now() < deadline, "近处 L0 未能完成构网");
        streamer.poll(&mut staged_events);
        std::thread::sleep(Duration::from_millis(1));
    }

    // 若祖先仍在等待远处子孙未释放，局部 L0 应停留在 staged_meshes 而非 delivered[0]，
    // 但碰撞器与局部碰撞就绪判定必须已经生效。
    assert!(
        !streamer.scheduling.pending_gen_is_empty()
            || !streamer.scheduling.is_in_flight_gen_empty(),
        "测试场景需保持远处子孙未全部就绪以观察暂存态"
    );
    assert!(streamer.delivery.staged_contains(local_l0));
    assert!(streamer.is_delivered(l4_anc));
    assert!(!streamer.is_delivered(local_l0));
    assert!(
        !staged_events
            .iter()
            .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == local_l0)),
        "渲染层不得在祖先释放前提前派发 L0 MeshReady 造成父子重叠"
    );
    assert!(
        streamer.collider().contains(local_coord),
        "暂存态 L0 必须立即共享 Arc<SurfaceGeometry> 给碰撞器"
    );
    assert!(
        streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]),
        "脚下 L0 已构网暂存时局部碰撞必须立即就绪"
    );

    // 3. 若暂存态 L0 在祖先释放前被移出期望集卸载，必须同步清理对应碰撞体。
    streamer.update_view(view_params(
        [1400.0, 16.0, 8.0],
        [-1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        8,
    ));
    assert!(!streamer.delivery.staged_contains(local_l0));
    assert!(!streamer.collider().contains(local_coord));
}

#[test]
fn high_speed_fall_slope_slide_intercepts_faulted_neighbor_via_sweep_aabb() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    streamer.update_view(view_params(
        [15.2, 6.0, 8.0],
        [0.0, 0.0, -1.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    ));
    let _ = wait_idle(&mut streamer);

    // 将邻块 (1, 0, 0) 标记为故障块前，(0, 0, 0) 完整健康就绪；
    // 邻块故障后 (0, 0, 0) 因无法获取完整 27 邻域必须显式暴露为 Faulted，绝不伪装正常 Loading。
    assert!(streamer.is_chunk_collision_ready(ChunkCoord::new(0, 0, 0)));
    let fault_nb = ChunkCoord::new(1, 0, 0);
    streamer
        .residency
        .insert_fault_for_test(fault_nb, "fault neighbor".to_owned());
    assert_eq!(
        streamer.chunk_collision_readiness(ChunkCoord::new(0, 0, 0)),
        AabbCollisionReadiness::Faulted
    );

    // 角色位于 x=15.2m，以 45 m/s 纯垂直下落（dt=0.05），若命中法线 (0.8, 0.6, 0) 陡坡可切向滑入邻块 x>16.0m；
    // character_sweep_aabb 必须严格包络故障邻块并由 is_aabb_collision_ready 拦截移动。
    let state = crate::character::CharacterState {
        feet_pos: [15.2, 6.0, 8.0],
        velocity: [0.0, -45.0, 0.0],
        grounded: false,
        ground_normal: [0.0, 1.0, 0.0],
    };
    let (smin, smax) = crate::character::character_sweep_aabb(
        &state,
        crate::character::CharacterInput::default(),
        0.05,
    );
    assert!(smax[0] > 16.0);
    assert_eq!(
        streamer.aabb_collision_readiness(smin, smax),
        AabbCollisionReadiness::Faulted,
        "高速下落可能切向侧滑进入故障邻块时，局部碰撞就绪必须立即报告 Faulted"
    );
    assert!(
        !streamer.is_aabb_collision_ready(smin, smax),
        "高速下落可能切向侧滑进入故障邻块时，局部碰撞就绪必须拦截移动"
    );
}

#[test]
fn aabb_collision_readiness_distinguishes_ready_loading_and_faulted_with_fault_precedence() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    let cross_min = [15.0, 4.0, 7.5];
    let cross_max = [17.0, 6.0, 8.5];
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Loading,
        "首次 update_view 前必须处于 Loading"
    );

    streamer.update_view(view_params(
        [16.0, 8.0, 8.0],
        [0.0, 0.0, -1.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    ));
    let _ = wait_idle(&mut streamer);

    let left = ChunkCoord::new(0, 0, 0);
    let right = ChunkCoord::new(1, 0, 0);
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Ready
    );
    assert!(streamer.is_aabb_collision_ready(cross_min, cross_max));

    // 仅左块处于构网中：报告 Loading。
    let left_rev = streamer.surface_input_rev(left);
    streamer.scheduling.insert_in_flight_mesh(
        left,
        InFlightL0Mesh {
            ticket: 11,
            key: DeliveryKey::L0Full {
                input_rev: left_rev,
            },
            physics_producer: false,
        },
    );
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Loading
    );
    assert!(!streamer.is_aabb_collision_ready(cross_min, cross_max));

    // 左块仍在 Loading 且右块为 Faulted：故障优先级高于正常加载，绝不被提前的 Loading 掩盖。
    streamer
        .residency
        .insert_fault_for_test(right, "corrupt right chunk".to_owned());
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted
    );
    assert!(!streamer.is_aabb_collision_ready(cross_min, cross_max));

    // 反转顺序（左块 Faulted、右块 Loading）：同样返回 Faulted。
    streamer.residency.remove_fault_for_test(right);
    streamer.scheduling.remove_in_flight_mesh(left);
    let right_rev = streamer.surface_input_rev(right);
    streamer.scheduling.insert_in_flight_mesh(
        right,
        InFlightL0Mesh {
            ticket: 12,
            key: DeliveryKey::L0Full {
                input_rev: right_rev,
            },
            physics_producer: false,
        },
    );
    streamer
        .residency
        .insert_fault_for_test(left, "corrupt left chunk".to_owned());
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted
    );
}

#[test]
fn pure_liquid_edit_skips_l0_remesh_and_no_view_aabb_matches_chunk_readiness() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());

    // 1. 纯 liquid 编辑与撤销不推进表面版本、不重构 L0 几何、不替换 Arc，同时保留液体摘要语义。
    {
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        let center = ChunkCoord::new(0, 0, 0);
        streamer.update_focus(center, 1);
        let _ = wait_idle(&mut streamer);

        let arc_before = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
        let rev_before = streamer.surface_input_rev(center);
        let _ = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0);
        let bvh_before = streamer.collider().built_bvh_count();

        let air_voxel = WorldVoxel::new(16, 30, 16);
        let orig_sample = streamer.sample_voxel([16, 30, 16]).unwrap();
        let liquid_sample = VoxelSample {
            liquid: voxel::LiquidId(1),
            ..orig_sample
        };
        assert_ne!(orig_sample.liquid, liquid_sample.liquid);

        let (outcome, undo) = streamer
            .commit_vdb_edits(&[(air_voxel, liquid_sample)])
            .unwrap();
        assert_eq!(outcome.modified_voxels, 1);
        assert!(outcome.dirty_chunks.is_empty());
        assert_eq!(streamer.surface_input_rev(center), rev_before);
        assert!(
            Arc::ptr_eq(streamer.shared_l0_geometry(center).unwrap(), &arc_before),
            "纯液体编辑不得触发无关 L0 几何重建与 Arc 替换"
        );
        assert_eq!(streamer.collider().built_bvh_count(), bvh_before);
        assert_eq!(
            streamer.sample_voxel([16, 30, 16]).unwrap().liquid,
            voxel::LiquidId(1)
        );
        assert!(
            streamer
                .query_box_summary([16, 30, 16], [1, 1, 1])
                .flags
                .contains(voxel::SummaryFlags::FLUID_ACTIVE)
        );

        let undo_outcome = streamer.apply_vdb_undo(undo).unwrap();
        assert!(undo_outcome.dirty_chunks.is_empty());
        assert_eq!(streamer.surface_input_rev(center), rev_before);
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(center).unwrap(),
            &arc_before
        ));
        assert_eq!(
            streamer.sample_voxel([16, 30, 16]).unwrap().liquid,
            orig_sample.liquid
        );
    }

    // 2. view == None 时单块 chunk_collision_readiness 与 aabb_collision_readiness 口径严格统一。
    {
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        assert!(streamer.scheduling.view().is_none());
        let target = ChunkCoord::new(0, 0, 0);
        let inner_min = [7.0, 7.0, 7.0];
        let inner_max = [8.0, 8.0, 8.0];
        assert_eq!(
            streamer.chunk_collision_readiness(target),
            AabbCollisionReadiness::Loading
        );
        assert_eq!(
            streamer.aabb_collision_readiness(inner_min, inner_max),
            AabbCollisionReadiness::Loading
        );

        let _ = streamer.retain_l0_collision(target);
        let _ = wait_idle(&mut streamer);
        assert_eq!(
            streamer.chunk_collision_readiness(target),
            AabbCollisionReadiness::Ready
        );
        assert_eq!(
            streamer.aabb_collision_readiness(inner_min, inner_max),
            AabbCollisionReadiness::Ready,
            "view=None 且包围盒完全落在已保活块内时，AABB 就绪必须与单块一致返回 Ready"
        );
        assert_eq!(
            streamer.aabb_collision_readiness([15.5, 7.0, 7.0], [16.5, 8.0, 8.0]),
            AabbCollisionReadiness::Loading,
            "view=None 且包围盒跨入未保活邻块时仍必须返回 Loading"
        );
    }
}

#[test]
fn pure_water_and_cleared_air_are_ready_without_freeze_while_solid_stays_distinct() {
    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: -80,
        relief: 8.0,
        sea_level: 80,
        caves: false,
    });
    let dir = TempWorldDir::new("m8_32_water_cleared_air");

    let storage = Arc::new(
        WorldStorage::create_new(
            dir.path(),
            crate::WorldMeta::with_seed(ocean_gen.config().seed),
        )
        .unwrap(),
    );
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut streamer = WorldStreamer::with_storage(ocean_gen, StreamerConfig::default(), storage)
        .with_content(content);

    // 1. 无视觉视锥下，纯空气与均匀纯水均直接 Ready 且零保活，均匀实心岩仍保持区分（不归入无表面快路径）。
    let sky_cc = ChunkCoord::new(0, 4, 0);
    let water_cc = ChunkCoord::new(0, 0, 0);
    let solid_cc = ChunkCoord::new(0, -6, 0);
    assert_eq!(
        streamer.chunk_collision_readiness(sky_cc),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(
        streamer.chunk_collision_readiness(solid_cc),
        AabbCollisionReadiness::Loading,
        "均匀实心岩不得与纯水混淆归入无表面快路径"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
        AabbCollisionReadiness::Ready,
        "均匀纯水区步行扫掠必须立即 Ready 绝不冻结"
    );
    assert_eq!(streamer.walk_collision_retained_count(), 0);
    let water_ray = streamer.raycast_aim([8.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
    assert_eq!(water_ray.readiness, AabbCollisionReadiness::Ready);
    assert!(water_ray.hit.is_none());
    assert_eq!(streamer.raycast_collision_retained_count(), 0);
    assert!(streamer.is_idle());

    // 2. 已清空空域：在空天块放置砖块产生脏表面时转为 Loading，清除回纯空气后即使保留持久化脏索引仍立即 Ready。
    let sky_orig = sky_cc.origin_voxel().unwrap();
    let brick_voxel = WorldVoxel::new(sky_orig[0] + 8, sky_orig[1] + 8, sky_orig[2] + 8);
    let (_, undo) = streamer
        .commit_vdb_edits(&[(
            brick_voxel,
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert!(streamer.has_persisted_dirty(sky_cc));
    assert_eq!(
        streamer.chunk_collision_readiness(sky_cc),
        AabbCollisionReadiness::Loading,
        "空天块存在未折叠脏表面时不得判为无表面 Ready"
    );

    let _ = streamer.apply_vdb_undo(undo).unwrap();
    assert!(
        streamer.has_persisted_dirty(sky_cc),
        "清空回纯空气后持久化脏索引仍保留"
    );
    assert_eq!(
        streamer.chunk_collision_readiness(sky_cc),
        AabbCollisionReadiness::Ready,
        "已清空回纯空气的空域不得因历史持久化脏索引而冻结"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.0, 68.0, 7.0], [9.0, 71.0, 9.0]),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(streamer.walk_collision_retained_count(), 0);

    // 3. 故障最高优先级：邻域存在故障块时，即使本体处于纯水/纯空气也必须返回 Faulted。
    let water_nb = ChunkCoord::new(1, 0, 0);
    streamer
        .residency
        .insert_fault_for_test(water_nb, "injected water neighbor fault".to_owned());
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Faulted
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
        AabbCollisionReadiness::Faulted
    );

    drop(streamer);
}

#[test]
fn walk_on_demand_collision_under_coarse_visual_loads_shared_l0_without_lod_split_and_releases_on_leave()
 {
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(flat_gen, lod_config(MAX_LOD_LEVEL, 16, 0));

    // 视觉相机悬停在远方，确保目标地表块 (0, 0, 0) 严格处于粗视觉节点覆盖下（非 L0）。
    let target = ChunkCoord::new(0, 0, 0);
    let coarse_view = view_params(
        [240.0, 120.0, 240.0],
        [-1.0, -0.5, -1.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(coarse_view);
    let mut ev = wait_idle(&mut streamer);
    assert!(
        !streamer.is_desired_l0(target),
        "测试前置：目标地表块必须由粗视觉节点覆盖而非视觉 L0"
    );
    assert!(!streamer.collider().contains(target));
    let desired_before: Vec<LodCoord> = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .collect();

    // 1. 步行扫掠覆盖目标地表：用 L0MeshPauseGate 确定性冻结构建期，验证返回 Loading 防止穿透。
    let sweep_min = [7.4, 3.6, 7.4];
    let sweep_max = [8.6, 6.2, 8.6];
    let hook = L0MeshTestHook::new();
    let gate = hook.install_gate(target);
    streamer.set_mesh_test_hook(Arc::clone(&hook));
    assert_eq!(
        streamer.prepare_walk_collision_aabb(sweep_min, sweep_max),
        AabbCollisionReadiness::Loading
    );
    assert!(streamer.is_l0_collision_retained(target));
    assert!(streamer.walk_collision_retained_count() >= 1);

    // 2. 放开后台构网收敛：必须写入碰撞器与共享槽，且全程不修改视觉 LodTree、不发出任何视觉网格换挡事件。
    ev.clear();
    gate.release();
    streamer.wait_until_idle(&mut ev);
    let visual_mesh_events = ev
        .iter()
        .filter(|e| {
            matches!(
                e,
                WorldEvent::MeshReady { .. }
                    | WorldEvent::MeshSwap(_)
                    | WorldEvent::MeshUnloaded(_)
            )
        })
        .count();
    assert_eq!(
        visual_mesh_events, 0,
        "按需物理 L0 供给严禁触发任何视觉网格交付/换挡/卸载事件"
    );
    let desired_after: Vec<LodCoord> = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .collect();
    assert_eq!(
        desired_after, desired_before,
        "按需物理 L0 供给严禁修改视觉 LodTree 或触发 2:1 平衡扩散"
    );
    assert!(!streamer.is_desired_l0(target));

    assert_eq!(
        streamer.prepare_walk_collision_aabb(sweep_min, sweep_max),
        AabbCollisionReadiness::Ready
    );
    assert!(streamer.collider().contains(target));
    let shared = streamer
        .shared_l0_geometry(target)
        .expect("就绪后应写入共享 L0 几何槽");
    assert!(!shared.is_empty());

    // 真实角色胶囊步进落在 y=4.0m 地表，绝不穿透。
    let mut ch = crate::CharacterState::new([8.0, 5.2, 8.0]);
    for _ in 0..90 {
        crate::step_character(
            &mut ch,
            crate::CharacterInput::default(),
            1.0 / 60.0,
            streamer.collider(),
        );
    }
    assert!(ch.grounded, "角色应稳定站立在按需供给的 L0 碰撞地表上");
    assert!(
        (ch.feet_pos[1] - 4.0).abs() < 0.08,
        "角色不得穿透地表，feet_y={}",
        ch.feet_pos[1]
    );

    // 3. 步行扫掠移入纯空气高空离开目标块：及时释放保活与碰撞体（不演变为常驻物理球）。
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.4, 80.0, 7.4], [8.6, 82.0, 8.6]),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(streamer.walk_collision_retained_count(), 0);
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(
        !streamer.collider().contains(target),
        "离开查询范围且视觉未持有时必须及时释放碰撞体"
    );
}

#[test]
fn raycast_aim_truncates_on_unready_or_faulted_near_wall_supplies_on_demand_and_skips_surface_free()
{
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        sea_level: -128,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer =
        WorldStreamer::new(flat_gen, lod_config(MAX_LOD_LEVEL, 16, 0)).with_content(content);

    // 在空天 y=48m 构造两堵平行的砖墙：
    // - 近墙位于 near=(0, 3, 0) 的 x=12m（voxel x=24）
    // - 后墙位于 far=(1, 3, 0) 的 x=18m（voxel x=36）
    // 射线起点 [9.0, 52.0, 8.0] 沿 +X 射程 12m（覆盖 x in [9, 21]）。
    let near = ChunkCoord::new(0, 3, 0);
    let far = ChunkCoord::new(1, 3, 0);
    let mut wall_edits = Vec::new();
    for vy in 100..=108_i64 {
        for vz in 12..=20_i64 {
            wall_edits.push((
                WorldVoxel::new(24, vy, vz),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            ));
            wall_edits.push((
                WorldVoxel::new(36, vy, vz),
                VoxelSample {
                    block: brick,
                    ..VoxelSample::AIR
                },
            ));
        }
    }
    let _ = streamer.commit_vdb_edits(&wall_edits).unwrap();

    // 仅让后墙 far 就绪（手动保活），近墙 near 保持未加载且暂停构网。
    let _ = streamer.retain_l0_collision(far);
    let mut ev = wait_idle(&mut streamer);
    assert!(streamer.collider().contains(far));
    assert!(!streamer.collider().contains(near));

    // 1. 射线遇到未就绪近墙：用 L0MeshPauseGate 确定性暂停近墙构网，验证截断拒绝采纳后墙命中并触发近墙按需供给。
    let hook = L0MeshTestHook::new();
    let gate = hook.install_gate(near);
    streamer.set_mesh_test_hook(Arc::clone(&hook));
    let origin = [9.0, 52.25, 8.25];
    let dir = [1.0, 0.0, 0.0];
    let blocked = streamer.raycast_aim(origin, dir, 12.0);
    assert_eq!(
        blocked.readiness,
        AabbCollisionReadiness::Loading,
        "近墙未就绪时必须返回 Loading"
    );
    assert!(
        blocked.hit.is_none(),
        "近墙未就绪时严禁穿透截断点误选已就绪后墙，实际 hit={:?}",
        blocked.hit
    );
    assert!(
        streamer.is_l0_collision_retained(near),
        "射线截断同时必须触发近墙按需 L0 碰撞供给"
    );

    // 2. 放开构网使近墙收敛：不改视觉树，再次射线准确命中近墙（x ≈ 12m）而非后墙（x ≈ 18m）。
    gate.release();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(ev.is_empty(), "射线按需供给不应产生视觉渲染事件");
    let hit_near = streamer.raycast_aim(origin, dir, 12.0);
    assert_eq!(hit_near.readiness, AabbCollisionReadiness::Ready);
    let h = hit_near.hit.expect("近墙就绪后射线应准确命中近墙");
    assert!(
        (h.point_m[0] - 12.0).abs() < 0.2,
        "应命中近墙 x≈12m 而非后墙，实际 point={:?}",
        h.point_m
    );

    // 3. 移开视线射向纯空气高空：直接跳过无表面块返回 Ready + None，并立即释放射线保活。
    let sky_miss = streamer.raycast_aim([8.0, 120.0, 8.0], [0.0, 1.0, 0.0], 12.0);
    assert_eq!(sky_miss.readiness, AabbCollisionReadiness::Ready);
    assert!(sky_miss.hit.is_none());
    assert_eq!(streamer.raycast_collision_retained_count(), 0);
    assert!(!streamer.is_l0_collision_retained(near));
    assert!(!streamer.collider().contains(near));

    // 4. 故障近墙：即使后墙已就绪，射线遇故障近墙也必须截断并返回 Faulted，拒绝误选后墙。
    streamer
        .residency
        .insert_fault_for_test(near, "injected near wall fault".to_owned());
    let faulted = streamer.raycast_aim(origin, dir, 12.0);
    assert_eq!(faulted.readiness, AabbCollisionReadiness::Faulted);
    assert!(
        faulted.hit.is_none(),
        "故障近墙同样必须截断射线、拒绝采纳后墙命中"
    );
}

#[test]
fn visual_unload_preserves_walk_and_raycast_holds_independently_and_releases_when_both_clear() {
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(flat_gen, lod_config(MAX_LOD_LEVEL, 16, 0));
    let target = ChunkCoord::new(0, 0, 0);

    // 1. 视觉先加载目标 L0 地表块，记录共享 Arc 指针。
    streamer.update_view(view_params(
        [8.0, 6.0, 8.0],
        [0.0, -1.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    ));
    let mut ev = wait_idle(&mut streamer);
    assert!(streamer.is_desired_l0(target));
    let visual_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());

    // 2. 步行与瞄准射线同时持有 target（零拷贝复用同一 Arc）。
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.4, 3.8, 7.4], [8.6, 5.8, 8.6]),
        AabbCollisionReadiness::Ready
    );
    let aim = streamer.raycast_aim([8.0, 7.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
    assert!(aim.hit.is_some());
    assert!(streamer.walk_collision_retained_count() >= 1);
    assert!(streamer.raycast_collision_retained_count() >= 1);
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(target).unwrap(),
        &visual_arc
    ));

    // 3. 视觉移至远处卸载 target：碰撞几何与共享 Arc 必须原位保留，不被回收。
    ev.clear();
    streamer.update_view(view_params(
        [400.0, 120.0, 400.0],
        [0.0, -1.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    ));
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.is_desired_l0(target));
    assert!(
        streamer.collider().contains(target),
        "视觉卸载时物理/交互仍在持有该块，绝不得回收碰撞几何"
    );
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(target).unwrap(),
        &visual_arc
    ));

    // 4. 释放射线需求不得误撤步行保活；再重取射线并释放步行，射线保活同样不受误撤。
    streamer.clear_raycast_collision_demand();
    assert_eq!(streamer.raycast_collision_retained_count(), 0);
    assert!(streamer.is_l0_collision_retained(target));
    assert!(streamer.collider().contains(target));
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(target).unwrap(),
        &visual_arc
    ));

    let aim_again = streamer.raycast_aim([8.0, 7.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(aim_again.readiness, AabbCollisionReadiness::Ready);
    assert!(aim_again.hit.is_some());
    streamer.clear_walk_collision_demand();
    assert_eq!(streamer.walk_collision_retained_count(), 0);
    assert!(streamer.is_l0_collision_retained(target));
    assert!(streamer.collider().contains(target));

    // 5. 全部物理/交互消费者均释放且视觉未持有时，立即回收碰撞几何。
    streamer.clear_raycast_collision_demand();
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(
        !streamer.collider().contains(target),
        "所有消费者释放后必须及时回收碰撞体避免常驻膨胀"
    );
}

#[test]
fn clearing_liquid_in_deep_pure_water_stays_ready_without_meshing() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: -80,
        relief: 8.0,
        sea_level: 80,
        caves: false,
    });
    let hook = L0MeshTestHook::new();
    let mut streamer =
        WorldStreamer::new(ocean_gen, StreamerConfig::default()).with_content(content);
    streamer.set_mesh_test_hook(Arc::clone(&hook));

    let water_cc = ChunkCoord::new(0, 0, 0);
    let orig = water_cc.origin_voxel().unwrap();

    // 1. 深层纯水中心整块清空液体为纯空气（周边 26 邻块仍为均匀纯水）：
    //    natural 与 block 均无固体表面变化，仅 liquid 列偏离基线。
    let mut clear_edits = Vec::with_capacity(CHUNK_VOLUME);
    for dz in 0..i64::from(CHUNK_EDGE) {
        for dy in 0..i64::from(CHUNK_EDGE) {
            for dx in 0..i64::from(CHUNK_EDGE) {
                clear_edits.push((
                    WorldVoxel::new(orig[0] + dx, orig[1] + dy, orig[2] + dz),
                    VoxelSample::AIR,
                ));
            }
        }
    }
    let (outcome, _undo) = streamer.commit_vdb_edits(&clear_edits).unwrap();
    assert_eq!(outcome.modified_voxels, CHUNK_VOLUME);
    assert!(outcome.dirty_chunks.is_empty());
    assert!(
        streamer.residency.is_active_dirty(water_cc),
        "整块液体变化仍应保留在 active_dirty_l0 供流体/摘要追踪"
    );
    assert!(
        !streamer.residency.is_active_surface_dirty(water_cc),
        "纯液体清空不得污染固体表面脏集合 active_surface_dirty_l0"
    );

    // 禁用纯视觉构网且无视觉槽时，Walk 与瞄准射线均应直接 Ready 且零构网。
    streamer.set_in_flight_limits(16, 0);
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
        AabbCollisionReadiness::Ready,
        "纯水深处清空中心块液体后 Walk 必须立即 Ready 绝不冻结"
    );
    assert_eq!(streamer.walk_collision_retained_count(), 0);
    let aim = streamer.raycast_aim([8.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
    assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
    assert!(aim.hit.is_none());
    assert_eq!(streamer.raycast_collision_retained_count(), 0);
    assert_eq!(hook.build_count(water_cc), 0);
    assert!(streamer.is_idle());

    // 2. 若在已清空纯水块内真实放置一块硬砖，则立刻进入 active_surface_dirty_l0 并判为 Loading；
    //    破坏该砖块回到纯空气后再次立即恢复 Ready。
    let brick_voxel = WorldVoxel::new(orig[0] + 16, orig[1] + 16, orig[2] + 16);
    let (_, brick_undo) = streamer
        .commit_vdb_edits(&[(
            brick_voxel,
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Loading
    );
    let _ = streamer.apply_vdb_undo(brick_undo).unwrap();
    assert_eq!(
        streamer.chunk_collision_readiness(water_cc),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(hook.build_count(water_cc), 0);
}

#[test]
fn reopen_with_liquid_only_mixed_neighbor_keeps_deep_water_walk_and_raycast_ready() {
    let dir = TempWorldDir::new("m8_32_reopen_liquid_mixed");

    let ocean_gen = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: -80,
        relief: 8.0,
        sea_level: 80,
        caves: false,
    });
    let t_water = ChunkCoord::new(0, 0, 0);
    let n_mixed_liq = ChunkCoord::new(1, 0, 0);
    let t_cleared = ChunkCoord::new(2, 0, 0);

    // 1. 保存前：t_water 保持纯水，n_mixed_liq 仅清一格 liquid，t_cleared 整块清为空气；三者均无固体表面。
    {
        let storage = Arc::new(
            WorldStorage::create_new(
                dir.path(),
                crate::WorldMeta::with_seed(ocean_gen.config().seed),
            )
            .unwrap(),
        );
        let mut streamer =
            WorldStreamer::with_storage(ocean_gen, StreamerConfig::default(), Arc::clone(&storage));
        let n_orig = n_mixed_liq.origin_voxel().unwrap();
        let _ = streamer
            .commit_vdb_edits(&[(
                WorldVoxel::new(n_orig[0] + 4, n_orig[1] + 4, n_orig[2] + 4),
                VoxelSample::AIR,
            )])
            .unwrap();

        let c_orig = t_cleared.origin_voxel().unwrap();
        let mut clear_all = Vec::with_capacity(CHUNK_VOLUME);
        for dz in 0..i64::from(CHUNK_EDGE) {
            for dy in 0..i64::from(CHUNK_EDGE) {
                for dx in 0..i64::from(CHUNK_EDGE) {
                    clear_all.push((
                        WorldVoxel::new(c_orig[0] + dx, c_orig[1] + dy, c_orig[2] + dz),
                        VoxelSample::AIR,
                    ));
                }
            }
        }
        let _ = streamer.commit_vdb_edits(&clear_all).unwrap();
        assert!(streamer.residency.is_active_dirty(n_mixed_liq));
        assert!(!streamer.residency.is_active_surface_dirty(n_mixed_liq));
        assert_eq!(
            streamer.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
            AabbCollisionReadiness::Ready
        );
        streamer.shutdown().unwrap();
    }

    // 2. 冷重开后：无视觉槽且禁用构网，首次 Walk 与瞄准射线必须直接 Ready，不误判 Loading 或触发构网。
    let reopened_storage = Arc::new(WorldStorage::open_existing(dir.path()).unwrap());
    let hook = L0MeshTestHook::new();
    let mut reopened =
        WorldStreamer::with_storage(ocean_gen, StreamerConfig::default(), reopened_storage);
    reopened.set_mesh_test_hook(Arc::clone(&hook));
    reopened.set_in_flight_limits(16, 0);

    assert!(reopened.residency.is_active_dirty(n_mixed_liq));
    assert!(
        !reopened.residency.is_active_surface_dirty(n_mixed_liq),
        "冷重开启动窥探必须保留仅液体混合块的固体单态事实，不得误入 active_surface_dirty_l0"
    );
    assert!(!reopened.residency.is_active_surface_dirty(t_cleared));
    assert_eq!(
        reopened.prepare_walk_collision_aabb([7.0, 6.0, 7.0], [9.0, 9.0, 9.0]),
        AabbCollisionReadiness::Ready,
        "冷重开后紧邻仅液体混合邻块的深水块首次 Walk 必须立即 Ready"
    );
    assert_eq!(
        reopened.prepare_walk_collision_aabb([39.0, 6.0, 7.0], [41.0, 9.0, 9.0]),
        AabbCollisionReadiness::Ready,
        "冷重开后紧邻仅液体混合邻块的整块清空气深水块首次 Walk 必须立即 Ready"
    );
    let aim = reopened.raycast_aim([12.0, 8.0, 8.0], [1.0, 0.0, 0.0], 12.0);
    assert_eq!(aim.readiness, AabbCollisionReadiness::Ready);
    assert!(aim.hit.is_none());
    assert_eq!(reopened.walk_collision_retained_count(), 0);
    assert_eq!(reopened.raycast_collision_retained_count(), 0);
    assert_eq!(hook.build_count(t_water), 0);
    assert_eq!(hook.build_count(n_mixed_liq), 0);
    assert_eq!(hook.build_count(t_cleared), 0);
    assert!(reopened.is_idle());

    // 3. 验证纯物理供给到包路径同样折叠 active_surface_dirty_l0（无须等待视觉安装）。
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let mut reopened = reopened.with_content(content);
    let t_orig = t_water.origin_voxel().unwrap();
    let _ = reopened
        .commit_vdb_edits(&[(
            WorldVoxel::new(t_orig[0] + 16, t_orig[1] + 16, t_orig[2] + 16),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    // 模拟 n_mixed_liq 曾被保守标入 active_surface_dirty_l0，通过 t_water 的纯物理供给加载 n_mixed_liq 到包后应自动折叠。
    reopened
        .residency
        .insert_active_surface_dirty_for_test(n_mixed_liq);
    let _ = reopened.retain_l0_collision(t_water);
    let _ = wait_idle(&mut reopened);
    assert!(
        !reopened.residency.is_active_surface_dirty(n_mixed_liq),
        "纯物理供给 Gen 到包必须同步折叠固体匹配基线的仅液体混合块"
    );
    drop(reopened);
}
