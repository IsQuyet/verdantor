use super::{
    super::{scheduling::InFlightL0Mesh, *},
    fixtures::{
        TempWorldDir, brick_id, create_persisted_streamer, lod_config, m1_config,
        seed_corrupt_chunk_storage, view_params, wait_idle,
    },
};
use crate::{
    collision::aabb_overhang_chunk_bounds,
    content::ContentRegistry,
    lighting::ChunkLightSummary,
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::LodQuality,
    storage::WorldStorage,
    worldgen::{TerrainConfig, TerrainGenerator},
};
use mesher::SurfaceGeometry;
use std::sync::Arc;
use voxel::{BlockId, ChunkCoord, ChunkData, LocalPos, NaturalId, VoxelSample, WorldVoxel};

#[test]
fn faulted_chunk_does_not_fallback_to_procedural_and_blocks_edits_without_overwrite() {
    let dir = TempWorldDir::new("streamer_fault");

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let bad_coord = ChunkCoord::new(1, 0, 0);
    let brick = brick_id();
    let rock = ContentRegistry::builtin_core()
        .natural_id_by_name("core:rock")
        .unwrap();

    let storage = seed_corrupt_chunk_storage(
        dir.path(),
        generator,
        bad_coord,
        b"VDCK_CORRUPT_IN_STREAMER",
    );
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage);
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = wait_idle(&mut streamer);

    assert!(streamer.is_chunk_faulted(bad_coord));
    assert!(
        streamer.chunk(bad_coord).is_none(),
        "故障块严禁回退插入程序化地形"
    );
    assert!(
        streamer
            .faulted_chunks()
            .iter()
            .any(|(c, _)| *c == bad_coord)
    );
    // 邻块必须继续正常加载构网，不能因故障邻块而死锁。
    assert!(streamer.chunk(ChunkCoord::new(0, 0, 0)).is_some());

    // 任何针对故障块或其交叉事务的编辑都必须干净失败且绝不覆写存储记录。
    let bad_origin = bad_coord.origin_voxel().unwrap();
    let bad_vox = [bad_origin[0] + 4, bad_origin[1] + 10, bad_origin[2] + 4];
    assert_eq!(streamer.edit_block(bad_vox, brick).modified_voxels, 0);
    assert_eq!(
        streamer.place_natural_voxel(bad_vox, rock).modified_voxels,
        0
    );
    let boundary_sphere_center = [
        bad_origin[0] as f32 * crate::VOXEL_SIZE_METERS,
        (bad_origin[1] + 10) as f32 * crate::VOXEL_SIZE_METERS,
        (bad_origin[2] + 10) as f32 * crate::VOXEL_SIZE_METERS,
    ];
    assert_eq!(
        streamer
            .edit_natural_sphere(boundary_sphere_center, 2.0, 255, NaturalId(0))
            .modified_voxels,
        0
    );

    streamer.shutdown().unwrap();

    let inspection = crate::storage::inspect_world_storage(dir.path()).unwrap();
    assert_eq!(inspection.corrupt_chunks.len(), 1);
    assert_eq!(inspection.corrupt_chunks[0].coord, bad_coord);
}

#[test]
fn distant_lod_fault_propagates_to_l0_approach_without_stalling_neighbors() {
    let dir = TempWorldDir::new("lod_fault_l0");

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let bad_coord = ChunkCoord::new(1, 0, 0);
    let brick = brick_id();
    let storage =
        seed_corrupt_chunk_storage(dir.path(), generator, bad_coord, b"VDCK_DISTANT_LOD_FAULT");
    let mut streamer = WorldStreamer::with_storage(generator, lod_config(2, 16, 0), storage);

    // 1. 先停留在远景（bad_coord 在 L1/L2 覆盖内、不在 L0 内）：LodOverlay 访问坏块，绝不伪造程序化远景进 mesh_cache。
    let mut ev = Vec::new();
    streamer.update_focus(ChunkCoord::new(11, 0, 0), 2);
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.scheduling.lod_tree().contains_l0(bad_coord));
    assert!(streamer.is_chunk_faulted(bad_coord));
    let affected_l1 = LodCoord::l0(bad_coord).parent();
    let affected_spec = streamer.scheduling.lod_tree().transition_spec(affected_l1);
    assert!(
        streamer
            .scheduling
            .mesh_cache_mut()
            .get(affected_l1, affected_spec)
            .is_none(),
        "含故障块的 LOD 节点不得把程序化假网格写入 mesh_cache"
    );

    // 2. 走近进入 L0 范围：邻块必须正常构网收敛（不卡在 needs_mesh），坏块不回退也不允许编辑覆写。
    ev.clear();
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.chunk(bad_coord).is_none());
    assert!(streamer.chunk(ChunkCoord::new(0, 0, 0)).is_some());
    assert!(streamer.is_delivered(LodCoord::l0(ChunkCoord::new(0, 0, 0))));
    assert!(streamer.scheduling.needs_mesh_is_empty());

    let bad_origin = bad_coord.origin_voxel().unwrap();
    assert_eq!(
        streamer
            .edit_block(
                [bad_origin[0] + 2, bad_origin[1] + 8, bad_origin[2] + 2],
                brick
            )
            .modified_voxels,
        0
    );
    streamer.shutdown().unwrap();
}

#[test]
fn sync_edit_preempting_in_flight_fault_chunk_wakes_waiting_neighbors_and_converges() {
    let dir = TempWorldDir::new("sync_preempt_fault");

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let good_coord = ChunkCoord::new(0, 0, 0);
    let bad_coord = ChunkCoord::new(1, 0, 0);
    let brick = brick_id();
    let storage =
        seed_corrupt_chunk_storage(dir.path(), generator, bad_coord, b"VDCK_SYNC_PREEMPT_FAULT");
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(1, 0), storage);
    streamer.update_focus(good_coord, 1);
    streamer.clear_pending_gen();
    streamer.scheduling.in_flight_gen_clear_for_test();
    for c in streamer.residency.clone_l0_mesh_closures_for_test() {
        streamer.cancel_l0_mesh(c);
    }

    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                let nb = ChunkCoord::new(dx, dy, dz);
                if nb == bad_coord {
                    continue;
                }
                streamer.insert_chunk(nb, Arc::new(generator.generate_chunk(nb)));
            }
        }
    }
    // 模拟 bad_coord 正在后台加载、邻块 good_coord 因等待它而停留在 needs_mesh。
    streamer.scheduling.insert_in_flight_gen(bad_coord, 999);
    streamer.schedule_l0_mesh(good_coord, false);
    assert!(streamer.scheduling.needs_mesh_contains(good_coord));
    assert!(!streamer.scheduling.ready_mesh_contains(good_coord));

    // 同步编辑抢占坏块：ensure_l0_chunk 必须通知等待邻块立刻重算就绪并进入 ready_mesh。
    let bad_origin = bad_coord.origin_voxel().unwrap();
    let outcome = streamer.edit_block(
        [bad_origin[0] + 2, bad_origin[1] + 8, bad_origin[2] + 2],
        brick,
    );
    assert_eq!(outcome.modified_voxels, 0);
    assert!(streamer.is_chunk_faulted(bad_coord));
    assert!(!streamer.scheduling.has_in_flight_gen(bad_coord));
    assert!(!streamer.scheduling.needs_mesh_contains(good_coord));
    assert!(streamer.scheduling.ready_mesh_contains(good_coord));

    let _ = wait_idle(&mut streamer);
    assert!(streamer.scheduling.needs_mesh_is_empty());
    assert!(streamer.is_delivered(LodCoord::l0(good_coord)));
    streamer.shutdown().unwrap();
}

#[test]
fn sync_edit_clears_in_flight_mesh_without_permanent_stall() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
    streamer.update_view(view_params(
        [8.0, 16.0, 8.0],
        [0.0, 0.0, -1.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    ));
    let _ = wait_idle(&mut streamer);

    let coord = ChunkCoord::new(0, 0, 0);
    let stale_rev = streamer.surface_input_rev(coord);
    streamer.scheduling.insert_in_flight_mesh(
        coord,
        InFlightL0Mesh {
            ticket: 77_777,
            key: DeliveryKey::L0Full {
                input_rev: stale_rev,
            },
            physics_producer: false,
        },
    );
    assert!(!streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]));

    let origin = coord.origin_voxel().unwrap();
    let out = streamer.edit_block([origin[0] + 8, origin[1] + 8, origin[2] + 8], BlockId(1));
    assert!(out.modified_voxels > 0);
    assert!(
        !streamer.scheduling.has_in_flight_mesh(coord),
        "同步编辑必须取消旧在途构网任务"
    );
    assert!(
        streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]),
        "同步编辑完成后局部碰撞必须立刻恢复就绪"
    );

    // 模拟失效票据的旧后台构网包延迟返回：不得重新阻塞就绪状态。
    streamer.handle_done(WorkerDone::Mesh {
        coord,
        ticket: 77_777,
        key: DeliveryKey::L0Full {
            input_rev: stale_rev,
        },
        geometry: None,
    });
    assert!(streamer.is_aabb_collision_ready([7.5, 1.0, 7.5], [8.5, 12.0, 8.5]));
}

#[test]
fn aabb_collision_readiness_reports_storage_fault_before_view_and_over_loading() {
    let dir = TempWorldDir::new("aabb_fault_readiness");

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let bad_coord = ChunkCoord::new(1, 0, 0);
    let storage = seed_corrupt_chunk_storage(
        dir.path(),
        generator,
        bad_coord,
        b"VDCK_CORRUPT_AABB_PRE_VIEW",
    );
    assert!(
        storage.load_chunk(bad_coord).is_err(),
        "损坏区块记录读取必须失败并登记为存储故障块"
    );
    assert!(storage.is_chunk_faulted(bad_coord));

    let mut streamer = WorldStreamer::with_storage(generator, StreamerConfig::default(), storage);
    assert!(streamer.scheduling.view().is_none());

    // 非有限坐标维持 Loading，不越界扫描。
    assert_eq!(
        streamer.aabb_collision_readiness([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]),
        AabbCollisionReadiness::Loading
    );
    assert_eq!(
        streamer.aabb_collision_readiness([0.0, 0.0, 0.0], [f32::INFINITY, 1.0, 1.0]),
        AabbCollisionReadiness::Loading
    );

    // view.is_none() 时，仅覆盖健康块的有限包围盒返回 Loading；覆盖已故障块的包围盒必须与单块查询一致返回 Faulted。
    // 选择与 bad_coord=(1,0,0) 无邻接的 (-1,0,0) 作为完整健康对比区；(0,0,0) 因邻接故障块而邻域不完整。
    let clean_min = [-12.0, 4.0, 7.5];
    let clean_max = [-10.0, 6.0, 8.5];
    let adjacent_min = [4.0, 4.0, 7.5];
    let adjacent_max = [6.0, 6.0, 8.5];
    let cross_min = [15.0, 4.0, 7.5];
    let cross_max = [17.0, 6.0, 8.5];
    assert_eq!(
        streamer.aabb_collision_readiness(clean_min, clean_max),
        AabbCollisionReadiness::Loading
    );
    assert_eq!(
        streamer.chunk_collision_readiness(bad_coord),
        AabbCollisionReadiness::Faulted
    );
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted,
        "view.is_none() 不得掩盖存储层已标记的故障块"
    );

    // 建立视锥但尚未就绪（左块处于正常 Loading）：跨界包围盒仍以 Faulted 优先。
    streamer.set_in_flight_limits(1, 0);
    streamer.update_view(view_params(
        [-8.0, 8.0, 8.0],
        [1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        3,
    ));
    assert_eq!(
        streamer.aabb_collision_readiness(clean_min, clean_max),
        AabbCollisionReadiness::Loading
    );
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted
    );

    // 待流式器稳定后：邻域完整的健康区 (-1,0,0) Ready，紧邻故障块的 (0,0,0) 因邻域不完整不得报 Ready，
    // 涉及故障块的跨界包围盒仍恒定 Faulted。
    streamer.set_in_flight_limits(64, 64);
    let _ = wait_idle(&mut streamer);
    assert_eq!(
        streamer.aabb_collision_readiness(clean_min, clean_max),
        AabbCollisionReadiness::Ready
    );
    assert_eq!(
        streamer.aabb_collision_readiness(adjacent_min, adjacent_max),
        AabbCollisionReadiness::Faulted,
        "紧邻故障块的区块因依赖故障邻居不可获取完整 27 邻域，必须显式暴露 Faulted 而非伪装正常 Loading"
    );
    assert_eq!(
        streamer.aabb_collision_readiness(cross_min, cross_max),
        AabbCollisionReadiness::Faulted
    );

    // 显式释放流式器与存储句柄后再清理临时目录。
    drop(streamer);
}

#[test]
fn authoritative_read_and_pick_voxel_work_without_l0_residency_and_block_faulted_chunks() {
    let dir = TempWorldDir::new("auth_read_pick");

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = brick_id();

    // 1. 零视觉 L0 驻留（view=None）时，权威只读与射线选格可直接命中程序化自然地表。
    let cold_streamer = WorldStreamer::new(generator, m1_config(4, 0));
    assert!(cold_streamer.chunks().is_empty());
    let mut surface_y = None;
    for wy in -32..=64_i64 {
        let cur = cold_streamer.sample_voxel([8, wy, 8]).unwrap();
        let above = cold_streamer.sample_voxel([8, wy + 1, 8]).unwrap();
        if cur.natural.is_inside() && !above.natural.is_inside() {
            surface_y = Some(wy);
            break;
        }
    }
    let sy = surface_y.expect("默认地形在 (8, *, 8) 必须存在地表");
    let hit_m = [
        (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
        (sy as f32 + 1.0) * crate::VOXEL_SIZE_METERS,
        (8.0 + 0.5) * crate::VOXEL_SIZE_METERS,
    ];
    let nat_pick = cold_streamer
        .pick_voxel(hit_m, [0.0, 1.0, 0.0], false)
        .expect("零 L0 驻留时自然选格必须经权威只读路径成功");
    assert_eq!(nat_pick.break_coord, [8, sy, 8]);
    assert!(!nat_pick.is_block);

    // 2. 持久化冷块（离开视觉 L0 驻留表并刷盘释压后）：权威只读与硬方块选格仍精确命中落盘方块。
    let (_storage, mut streamer) =
        create_persisted_streamer(dir.path(), generator, lod_config(2, 16, 0));
    let brick_vox = [8_i64, sy + 2, 8];
    let brick_cc = ChunkCoord::from_world_voxel(brick_vox[0], brick_vox[1], brick_vox[2]);
    let (_, _) = streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(brick_vox[0], brick_vox[1], brick_vox[2]),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    streamer.flush_storage().unwrap();
    streamer.update_focus(ChunkCoord::new(60, 0, 0), 1);
    let _ = wait_idle(&mut streamer);
    assert!(
        streamer.chunk(brick_cc).is_none(),
        "移远后 brick_cc 必须离开视觉 L0 驻留表"
    );
    assert_eq!(
        streamer.sample_voxel(brick_vox).map(|s| s.block),
        Some(brick)
    );
    let brick_top_m = [
        (brick_vox[0] as f32 + 0.5) * crate::VOXEL_SIZE_METERS,
        (brick_vox[1] as f32 + 1.0) * crate::VOXEL_SIZE_METERS,
        (brick_vox[2] as f32 + 0.5) * crate::VOXEL_SIZE_METERS,
    ];
    let picked_block = streamer
        .pick_voxel(brick_top_m, [0.0, 1.0, 0.0], true)
        .expect("冷持久化硬方块在无 L0 驻留时也必须能被 pick_voxel 命中");
    assert_eq!(picked_block.break_coord, brick_vox);
    assert_eq!(
        picked_block.place_coord,
        [brick_vox[0], brick_vox[1] + 1, brick_vox[2]]
    );
    assert!(picked_block.is_block);

    let fake_hit = crate::collision::RaycastHit {
        distance: 2.0,
        point_m: brick_top_m,
        normal: [0.0, 1.0, 0.0],
        is_block: true,
        hit_voxel: brick_vox,
        place_voxel: [brick_vox[0], brick_vox[1] + 1, brick_vox[2]],
    };
    let picked_from_hit = streamer
        .pick_voxel_from_hit(fake_hit)
        .expect("pick_voxel_from_hit 必须经权威只读路径命中冷持久化方块");
    assert_eq!(picked_from_hit.break_coord, brick_vox);
    streamer.shutdown().unwrap();

    // 3. 故障块绝不回退程序化地形：sample_voxel / read_voxel_box / pick_voxel 均拒绝伪造。
    crate::storage::inject_corrupt_chunk_record_for_test(dir.path(), brick_cc, b"VDCK_AUTH_FAULT");
    let bad_storage = Arc::new(WorldStorage::open_existing(dir.path()).unwrap());
    let bad_streamer = WorldStreamer::with_storage(generator, m1_config(4, 0), bad_storage);
    assert!(bad_streamer.sample_voxel(brick_vox).is_none());
    let mut box_buf = Vec::new();
    assert!(!bad_streamer.read_voxel_box(brick_vox, [2, 2, 2], &mut box_buf));
    assert!(box_buf.is_empty());
    assert!(
        bad_streamer
            .pick_voxel(brick_top_m, [0.0, 1.0, 0.0], true)
            .is_none()
    );
    bad_streamer.shutdown().unwrap();
}

#[test]
fn in_flight_gen_never_overwrites_vdb_edit_or_undo() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = brick_id();
    let target_cc = ChunkCoord::new(0, 4, 0);
    let [ox, oy, oz] = target_cc.origin_voxel().unwrap();
    let target_v = WorldVoxel::new(ox + 4, oy + 4, oz + 4);
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    // 1. 无存储下 update_focus 派发在途生成任务，poll 前执行 commit_vdb_edits：
    //    旧基线生成回传绝不得覆写 VDB 权威写入，也不得误折叠活跃脏索引。
    let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
    streamer.update_focus(target_cc, 0);
    assert!(
        streamer.scheduling.has_in_flight_gen(target_cc)
            || streamer.scheduling.pending_gen_set_contains(target_cc)
    );
    // 若尚未派发则模拟在途票据，覆盖“已发出但尚未回传”的精确竞态窗口。
    if !streamer.scheduling.has_in_flight_gen(target_cc) {
        streamer.scheduling.remove_pending_gen(target_cc);
        let ticket = streamer.scheduling.alloc_ticket();
        streamer.scheduling.insert_in_flight_gen(target_cc, ticket);
        let stale_chunk = Arc::new(ChunkData::uniform(VoxelSample::AIR));
        let stale_summary = ChunkLightSummary::extract(&stale_chunk, &streamer.content);
        let _ = streamer.done_tx.send(WorkerDone::Gen {
            coord: target_cc,
            ticket,
            data: stale_chunk,
            summary: Some(stale_summary),
        });
    }
    let (_, undo) = streamer
        .commit_vdb_edits(&[(target_v, brick_sample)])
        .expect("无故障提交必须成功");
    let mut ev = wait_idle(&mut streamer);

    assert_eq!(
        streamer.sample_voxel([target_v.x, target_v.y, target_v.z]),
        Some(brick_sample),
        "在途旧基线生成回传绝不得覆写已提交的 VDB 编辑"
    );
    let lp = LocalPos::from_world_voxel(target_v.x, target_v.y, target_v.z);
    assert_eq!(
        streamer
            .chunk(target_cc)
            .expect("目标 L0 块必须正常收敛驻留")
            .get(lp.index()),
        brick_sample
    );
    assert!(streamer.has_active_dirty_in_node(LodCoord::l0(target_cc)));

    // 2. 再次模拟带旧编辑载荷的在途票据后执行 apply_vdb_undo：撤销回纯空必须保持生效。
    let _ = streamer.remove_chunk(target_cc);
    let stale_ticket = streamer.scheduling.alloc_ticket();
    streamer
        .scheduling
        .insert_in_flight_gen(target_cc, stale_ticket);
    let stale_edited = Arc::new(streamer.residency.vdb_get_chunk32(target_cc));
    let stale_summary = ChunkLightSummary::extract(&stale_edited, &streamer.content);
    let _ = streamer.done_tx.send(WorkerDone::Gen {
        coord: target_cc,
        ticket: stale_ticket,
        data: stale_edited,
        summary: Some(stale_summary),
    });
    streamer.apply_vdb_undo(undo).expect("无冲突撤销必须成功");
    streamer.wait_until_idle(&mut ev);
    assert_eq!(
        streamer.sample_voxel([target_v.x, target_v.y, target_v.z]),
        Some(VoxelSample::AIR),
        "在途旧生成结果绝不得覆写已生效的 VDB 撤销"
    );
    assert!(!streamer.has_active_dirty_in_node(LodCoord::l0(target_cc)));
}

#[test]
fn vdb_commit_and_undo_return_explicit_chunk_fault_errors_without_fabrication() {
    let dir = TempWorldDir::new("vdb_fault_err");

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let brick = brick_id();
    let target_cc = ChunkCoord::new(0, 4, 0);
    let [ox, oy, oz] = target_cc.origin_voxel().unwrap();
    let target_v = WorldVoxel::new(ox + 2, oy + 2, oz + 2);
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    let storage = Arc::new(
        WorldStorage::create_new(
            dir.path(),
            crate::WorldMeta::with_seed(generator.config().seed),
        )
        .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(8, 0), storage);
    let (_, undo) = streamer
        .commit_vdb_edits(&[(target_v, brick_sample)])
        .unwrap();
    streamer.flush_storage().unwrap();
    // 令该块成为已落盘冷块并从内存 VDB 驱逐，随后模拟底层故障块。
    streamer.evict_persisted_cold_vdb();
    assert!(!streamer.residency.vdb_contains(target_cc));
    streamer
        .residency
        .insert_fault_for_test(target_cc, "simulated disk crc failure".to_owned());

    // 1. commit_vdb_edits 遇故障块必须返回显式 ChunkFaultError，严禁静默返回 Ok(空提交)。
    let commit_err = streamer
        .commit_vdb_edits(&[(target_v, VoxelSample::AIR)])
        .expect_err("故障块提交不得静默伪装为空提交");
    assert_eq!(commit_err.coord, target_cc);
    assert!(commit_err.reason.contains("simulated disk crc failure"));

    // 2. apply_vdb_undo 遇故障块必须返回 VdbUndoError::ChunkFaulted，严禁编造 VoxelModified。
    let undo_err = streamer
        .apply_vdb_undo(undo)
        .expect_err("故障块撤销不得伪造体素值冲突");
    assert!(
        matches!(
            undo_err,
            VdbUndoError::ChunkFaulted(ChunkFaultError { coord, ref reason })
                if coord == target_cc && reason.contains("simulated disk crc failure")
        ),
        "故障块撤销必须返回显式 VdbUndoError::ChunkFaulted: {undo_err:?}"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn persisted_evicted_cold_neighbor_matches_resident_geometry_and_culls_seam_brick_face() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());

    let center = ChunkCoord::new(0, 0, 0);
    let hot_a = ChunkCoord::new(1, 0, 0);
    let cold_b = ChunkCoord::new(2, 0, 0);

    // 统计 hot_a 局部体素 (31, 28, 16) 在 +X 边界（局部 x=32.0, y∈[28,29], z∈[16,17]）处朝 +X 的贴合面顶点数。
    // 注意：SurfaceGeometry 顶点坐标为局部体素单位 [0..=32]，绝非世界米。
    let count_pos_x_seam_brick_verts = |geom: &SurfaceGeometry| -> usize {
        geom.vertices
            .iter()
            .filter(|v| {
                (v.position[0] - 32.0).abs() < 1e-4
                    && v.position[1] >= 28.0 - 1e-4
                    && v.position[1] <= 29.0 + 1e-4
                    && v.position[2] >= 16.0 - 1e-4
                    && v.position[2] <= 17.0 + 1e-4
                    && v.normal[0] > 0.5
            })
            .count()
    };

    // 1. 正对照（无邻砖）：仅在 A(x=31) 放砖时，边界 x=32.0 必须存在非零朝 +X 砖面顶点。
    {
        let mut ctrl =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        ctrl.update_focus(center, 1);
        let _ = wait_idle(&mut ctrl);
        let _ = ctrl.edit_block([63, 28, 16], brick);
        let ctrl_geom = ctrl.shared_l0_geometry(hot_a).unwrap();
        assert!(
            count_pos_x_seam_brick_verts(ctrl_geom) >= 4,
            "无邻砖正对照在局部 x=32.0 处必须保留完整朝 +X 砖面（至少 4 顶点）"
        );
    }

    // 2. 常驻参考世界：A 与 B 同时驻留，B(x=0) 有邻砖、A(x=31) 有边界砖且随后编辑 A 内部体素 (48, 28, 16)。
    let resident_ref_geom = {
        let mut r =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        r.update_focus(hot_a, 1);
        let _ = wait_idle(&mut r);
        assert!(r.residency.has_chunk(hot_a));
        assert!(r.residency.has_chunk(cold_b));
        let _ = r
            .commit_vdb_edits(&[
                (WorldVoxel::new(64, 28, 16), brick_sample),
                (WorldVoxel::new(63, 28, 16), brick_sample),
                (WorldVoxel::new(48, 28, 16), brick_sample),
            ])
            .unwrap();
        Arc::clone(r.shared_l0_geometry(hot_a).unwrap())
    };
    assert_eq!(
        count_pos_x_seam_brick_verts(&resident_ref_geom),
        0,
        "常驻参考世界在 A(x=31) 与 B(x=0) 砖块贴合面处不得多出朝 +X 内侧面"
    );

    // 3. 持久化并淘汰冷盘编辑邻居 B，随后仅驻留 A 并编辑 A 内部：
    // 同步重构必须从冷盘读取权威 B，与 B 常驻时几何逐顶点/逐索引完全一致且贴合面精确剔除。
    let dir = TempWorldDir::new("cold_neighbor_seam");

    let storage = Arc::new(
        WorldStorage::create_new(
            dir.path(),
            crate::WorldMeta::with_seed(generator.config().seed),
        )
        .unwrap(),
    );
    let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage)
        .with_content(Arc::clone(&content));

    // 写 B(x=0) 邻砖与 A(x=31) 边界砖并落盘。
    streamer.update_focus(hot_a, 1);
    let mut ev = wait_idle(&mut streamer);
    let _ = streamer
        .commit_vdb_edits(&[
            (WorldVoxel::new(64, 28, 16), brick_sample),
            (WorldVoxel::new(63, 28, 16), brick_sample),
        ])
        .unwrap();
    streamer.flush_storage().unwrap();

    // 切回焦点 center(radius=1)：hot_a 保持驻留，cold_b 被彻底淘汰出 chunks 与内存 vdb。
    streamer.update_focus(center, 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.residency.has_chunk(hot_a));
    assert!(!streamer.residency.has_chunk(cold_b));
    assert!(
        !streamer.residency.vdb_contains(cold_b),
        "已落盘邻居 B 必须已从内存 VDB 淘汰进入纯冷盘状态"
    );

    // 在冷盘邻居 B 缺席内存的状态下编辑热块 A 内部 (48, 28, 16)：
    let outcome = streamer.edit_block([48, 28, 16], brick);
    assert_eq!(outcome.modified_voxels, 1);
    let rebuilt_with_cold_b = Arc::clone(
        streamer
            .shared_l0_geometry(hot_a)
            .expect("冷盘邻居重构后热块 A 必须仍为完整有效共享几何"),
    );
    assert_eq!(
        count_pos_x_seam_brick_verts(&rebuilt_with_cold_b),
        0,
        "淘汰冷盘编辑邻居 B 后再改热块 A 内部，贴合面仍必须精确剔除"
    );
    assert_eq!(
        rebuilt_with_cold_b.vertices, resident_ref_geom.vertices,
        "冷盘邻居重构后顶点数据必须与 B 常驻时逐顶点严格一致"
    );
    assert_eq!(
        rebuilt_with_cold_b.indices, resident_ref_geom.indices,
        "冷盘邻居重构后三角形索引必须与 B 常驻时严格一致"
    );

    // 4. 暂存放行校验：若 staged_meshes 中的 L0 槽位印记已因版本递增失效，
    // flush_ready_transitions 绝不得放行过期暂存网格。
    let stale_geom = Arc::clone(&rebuilt_with_cold_b);
    let edge_lod = LodCoord::l0(hot_a);
    let stale_key = streamer.desired_delivery_key(edge_lod);
    streamer.delivery.remove_delivered_raw_for_test(edge_lod);
    streamer
        .delivery
        .insert_staged(edge_lod, stale_key, Arc::clone(&stale_geom));
    streamer.bump_surface_input_revs([hot_a]);
    ev.clear();
    streamer.flush_ready_transitions(&mut ev);
    assert!(
        !streamer.delivery.is_delivered(edge_lod),
        "过期暂存 L0 网格绝不得被 flush_ready_transitions 放行交付"
    );
    assert!(
        !ev.iter()
            .any(|e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == edge_lod)),
        "过期暂存 L0 网格不得发出 MeshReady"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn neighbor_chunk_fault_isolates_degraded_visual_from_collider_lru_and_exposes_faulted() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let good = ChunkCoord::new(0, 0, 0);
    let bad = ChunkCoord::new(1, 0, 0);

    // 1. 先健康保活 good，随后邻块 bad 记录故障：
    // 故障降级视觉仍允许收敛不死锁，但绝不进入 l0_geometries、collider（裸 raycast 不可命中）或 LRU，
    // 且受影响邻块显式暴露 Faulted 而非永不结束的 Loading。
    {
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.update_focus(good, 1);
        let mut ev = wait_idle(&mut streamer);

        assert_eq!(
            streamer.retain_l0_collision(good),
            AabbCollisionReadiness::Ready,
            "健康邻域下 good 保活应立即 Ready"
        );
        assert!(streamer.has_valid_physics_l0(good));
        assert!(
            streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .is_some(),
            "健康时裸 raycast 应命中 good 地表"
        );
        let rev_before = streamer.surface_input_rev(good);

        streamer.record_faulted_chunk_and_refresh_neighbors(bad, "neighbor io fault".to_owned());
        ev.clear();
        streamer.wait_until_idle(&mut ev);

        assert!(
            streamer.surface_input_rev(good) > rev_before,
            "记录故障块时必须推进受影响 3×3×3 邻域的表面输入版本"
        );
        assert!(
            streamer.is_delivered(LodCoord::l0(good)),
            "邻接故障块的降级视觉仍应正常收敛交付给渲染层"
        );
        assert!(
            !streamer.physics.has_l0_geometry(good),
            "故障降级视觉绝不得写入 l0_geometries"
        );
        assert!(
            !streamer.collider().contains(good),
            "故障降级视觉绝不得进入 WorldCollider"
        );
        assert!(
            streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .is_none(),
            "裸 collider().raycast() 绝不得打中故障降级假面"
        );
        assert!(!streamer.has_valid_physics_l0(good));
        assert!(!streamer.is_l0_collision_retained(good));
        assert!(streamer.shared_l0_geometry(good).is_none());
        assert_eq!(
            streamer.chunk_collision_readiness(good),
            AabbCollisionReadiness::Faulted,
            "依赖故障邻居的区块必须显式暴露 Faulted，绝不伪装正常 Loading"
        );
        assert_eq!(
            streamer.retain_l0_collision(good),
            AabbCollisionReadiness::Faulted,
            "存在故障邻居时 retain_l0_collision 必须显式返回 Faulted"
        );

        // 卸载后存在故障邻居的降级视觉绝不得入 LRU。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(!streamer.scheduling.mesh_cache().contains_l0(good));
    }

    // 2. 持久化冷损坏邻块 bad：物理保活 good 经异步单飞发现冷盘邻块损坏后，
    // 必须干净收敛、显式暴露 Faulted，且绝不入 collider 或 LRU。
    {
        let dir = TempWorldDir::new("neighbor_fault_retain");

        {
            let storage = WorldStorage::create_new(
                dir.path(),
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap();
            storage.mark_dirty(bad, Arc::new(generator.generate_chunk(bad)));
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(dir.path(), bad, b"VDCK_NB_FAULT");

        let storage = Arc::new(WorldStorage::open_existing(dir.path()).unwrap());
        let mut streamer = WorldStreamer::with_storage(generator, m1_config(16, 0), storage);
        let initial = streamer.retain_l0_collision(good);
        assert_ne!(initial, AabbCollisionReadiness::Ready);
        let _ = wait_idle(&mut streamer);

        assert!(streamer.is_chunk_faulted(bad));
        assert!(!streamer.is_l0_collision_retained(good));
        assert!(!streamer.has_valid_physics_l0(good));
        assert!(!streamer.collider().contains(good));
        assert_eq!(
            streamer.chunk_collision_readiness(good),
            AabbCollisionReadiness::Faulted,
            "冷损坏邻块暴露后 good 必须为 Faulted，绝不永久 Loading"
        );
        assert_eq!(
            streamer.retain_l0_collision(good),
            AabbCollisionReadiness::Faulted
        );
        assert!(!streamer.scheduling.mesh_cache().contains_l0(good));
        streamer.shutdown().unwrap();
    }
}

#[test]
fn readonly_cold_sample_fault_while_pending_gen_converges_closure_and_reports_faulted() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let center = ChunkCoord::new(0, 0, 0);
    let bad = ChunkCoord::new(1, 0, 0);

    let dir = TempWorldDir::new("readonly_fault_pending");

    let storage = seed_corrupt_chunk_storage(dir.path(), generator, bad, b"VDCK_READONLY_FAULT");
    let cfg = StreamerConfig {
        max_in_flight_gen: 1,
        max_in_flight_mesh: 4,
        unload_hysteresis: 0,
        max_lod: 0,
    };
    let mut streamer = WorldStreamer::with_storage(generator, cfg, storage);
    streamer.update_focus(center, 1);

    // max_gen=1 时 center(dist=0) 先占满唯一 Gen 槽，bad(dist=1) 必然仍在 pending_gen 排队。
    assert!(
        streamer.scheduling.pending_gen_set_contains(bad),
        "bad 应尚在 pending_gen 中等待加载"
    );
    assert!(
        !streamer.residency.is_local_chunk_faulted(bad),
        "调用只读冷查询前 streamer 尚未感知 bad 损坏"
    );

    // 通过 &self 只读冷查询率先发现坏盘：storage 登记 faulted_chunks 并递增 faulted_seq。
    assert!(
        streamer.sample_chunk(bad).is_none(),
        "只读冷查询 bad 遇底层坏盘必须返回 None 并记录故障"
    );

    // 随后驱动收敛：不得因 pending_gen 静默跳过而导致闭包/needs_mesh 永久滞留或 wait_until_idle 卡死。
    let _ = wait_idle(&mut streamer);

    assert!(
        streamer.is_idle(),
        "只读发现坏盘后调度器必须干净收敛至 idle"
    );
    assert!(streamer.scheduling.pending_gen_is_empty());
    assert!(streamer.scheduling.pending_gen_set_is_empty());
    assert!(streamer.scheduling.needs_mesh_is_empty());
    assert!(streamer.scheduling.ready_mesh_is_empty());
    assert!(streamer.residency.l0_mesh_closures_is_empty());
    assert!(streamer.residency.supply_refcounts_is_empty());
    assert!(streamer.residency.supply_is_empty());
    assert!(streamer.residency.is_local_chunk_faulted(bad));
    assert!(streamer.is_chunk_faulted(bad));
    assert_eq!(
        streamer.chunk_collision_readiness(bad),
        AabbCollisionReadiness::Faulted
    );
    assert_eq!(
        streamer.chunk_collision_readiness(center),
        AabbCollisionReadiness::Faulted,
        "受坏邻块影响的中心块必须显式报告 Faulted"
    );
    assert!(!streamer.collider().contains(bad));
    assert!(!streamer.collider().contains(center));
    assert!(!streamer.physics.has_l0_geometry(center));
    assert!(
        streamer.is_delivered(LodCoord::l0(center)),
        "受坏邻块影响的中心块降级视觉应正常收敛交付"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn sync_vdb_edit_touching_unloaded_retained_corrupt_neighbor_faults_without_panic() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let focus = ChunkCoord::new(0, 0, 0);
    let healthy_b = ChunkCoord::new(1, 0, 0);
    let bad_a = ChunkCoord::new(2, 0, 0);

    let dir = TempWorldDir::new("sync_edit_center_fault");

    let storage =
        seed_corrupt_chunk_storage(dir.path(), generator, bad_a, b"VDCK_CENTER_FAULT_SYNC");
    let cfg = StreamerConfig {
        max_in_flight_gen: 1,
        max_in_flight_mesh: 4,
        unload_hysteresis: 0,
        max_lod: 0,
    };
    let mut streamer =
        WorldStreamer::with_storage(generator, cfg, storage).with_content(Arc::clone(&content));
    streamer.update_focus(focus, 2);

    // 首次 poll 前唯一生成槽已被更近的 focus=(0,0,0) 占住，对视觉需求内的坏块 A 保活仍应为 Loading。
    assert!(streamer.is_desired_l0(bad_a));
    assert!(!streamer.residency.has_chunk(bad_a));
    assert_eq!(
        streamer.retain_l0_collision(bad_a),
        AabbCollisionReadiness::Loading,
        "唯一生成槽被更近健康块占住时，首次 poll 前保活坏块 A 应处于 Loading"
    );
    assert!(!streamer.is_chunk_faulted(bad_a));

    // 立即对健康块 B=(1,0,0) 紧贴 A 的边界世界体素 (63,28,16) 经 VDB 放砖：
    // A 因保活且为边界脏块进入同步重建目标，首次读盘失败缺中心块时绝不可进入构网提取或 panic。
    let border_in_b = WorldVoxel::new(63, 28, 16);
    assert_eq!(
        ChunkCoord::from_world_voxel(border_in_b.x, border_in_b.y, border_in_b.z),
        healthy_b
    );
    let (outcome, _undo) = streamer
        .commit_vdb_edits(&[(border_in_b, brick_sample)])
        .expect("对健康块 B 写入不得报错");
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        streamer.is_chunk_faulted(bad_a),
        "同步重建首次读坏中心块 A 后必须立即登记为故障"
    );

    let _ = wait_idle(&mut streamer);

    assert!(streamer.is_idle(), "故障后流式调度队列必须完整收敛至 idle");
    assert!(streamer.scheduling.pending_gen_is_empty());
    assert!(streamer.scheduling.pending_gen_set_is_empty());
    assert!(streamer.scheduling.needs_mesh_is_empty());
    assert!(streamer.scheduling.ready_mesh_is_empty());
    assert!(streamer.residency.l0_mesh_closures_is_empty());
    assert!(streamer.residency.supply_refcounts_is_empty());
    assert!(streamer.residency.supply_is_empty());
    assert_eq!(
        streamer.chunk_collision_readiness(bad_a),
        AabbCollisionReadiness::Faulted,
        "坏块 A 必须显式报告 Faulted"
    );
    assert_eq!(
        streamer.chunk_collision_readiness(healthy_b),
        AabbCollisionReadiness::Faulted,
        "邻接坏块 A 的健康块 B 必须显式报告 Faulted"
    );
    assert!(!streamer.collider().contains(bad_a));
    assert!(!streamer.collider().contains(healthy_b));
    assert!(!streamer.physics.has_l0_geometry(bad_a));
    assert!(!streamer.physics.has_l0_geometry(healthy_b));
    assert!(streamer.is_delivered(LodCoord::l0(bad_a)));
    assert!(streamer.is_delivered(LodCoord::l0(healthy_b)));
    streamer.shutdown().unwrap();
}

#[test]
fn prepare_walk_collision_aabb_reports_faulted_when_dispatch_syncs_storage_fault() {
    let dir = TempWorldDir::new("m8_32_walk_dispatch_fault");

    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let target = ChunkCoord::new(0, 0, 0);
    let bad_nb = ChunkCoord::new(1, 0, 0);
    let storage =
        seed_corrupt_chunk_storage(dir.path(), flat_gen, bad_nb, b"VDCK_CORRUPT_WALK_DISPATCH");
    let mut streamer =
        WorldStreamer::with_storage(flat_gen, StreamerConfig::default(), Arc::clone(&storage));

    // 1. 模拟初检时尚未故障、在派发同步阶段发现坏块并清空唯一 walk_l0_demand 条目的边界路径：
    //    先通过一次单块扫掠让 target 进入 walk_l0_demand（此时 bad_nb 尚未在存储层触发读错）。
    let sweep_min = [7.4, 3.6, 7.4];
    let sweep_max = [8.6, 6.2, 8.6];
    let (min_c, max_c) = aabb_overhang_chunk_bounds(sweep_min, sweep_max);
    assert_eq!(min_c, [0, 0, 0]);
    assert_eq!(max_c, [0, 0, 0]);
    assert!(!storage.is_chunk_faulted(bad_nb));

    // 触发后台存储读错发布（storage 标记 bad_nb 故障，但 streamer 尚未同步）；
    // 随后 dispatch_pending 内部同步该故障并清理唯一 walk_l0_demand 项，最终重判绝不得因空集误报 Ready。
    streamer.physics.insert_walk_demand_for_test(target);
    streamer.add_physics_hold(target, PHYSICS_HOLD_WALK);
    assert!(storage.load_chunk(bad_nb).is_err());
    assert!(storage.is_chunk_faulted(bad_nb));
    streamer.dispatch_pending();
    assert!(
        streamer.physics.is_walk_empty(),
        "派发同步故障后唯一 walk_l0_demand 条目已被清理"
    );
    assert_eq!(
        streamer.evaluate_aabb_chunks_readiness_and_cleanup_faults(min_c, max_c),
        AabbCollisionReadiness::Faulted,
        "即使 walk_l0_demand 被故障清理为空，也必须按完整原始扫掠范围返回 Faulted 绝不误报 Ready"
    );

    // 2. 端到端完整路径：重新打开未读过坏块的 storage，让 prepare_walk_collision_aabb 触发后台 gen 读取坏邻块；
    //    首次返回 Loading，待后台 gen 读错落盘标记后下一次调用立即返回 Faulted（绝不返回 Ready）。
    drop(streamer);
    drop(storage);
    let storage2 = Arc::new(WorldStorage::open_existing(dir.path()).unwrap());
    let mut streamer2 =
        WorldStreamer::with_storage(flat_gen, StreamerConfig::default(), Arc::clone(&storage2));
    let first = streamer2.prepare_walk_collision_aabb(sweep_min, sweep_max);
    assert!(
        matches!(
            first,
            AabbCollisionReadiness::Loading | AabbCollisionReadiness::Faulted
        ),
        "首次遇到含坏邻块区域只允许 Loading 或 Faulted，绝不允许 Ready"
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let state = streamer2.prepare_walk_collision_aabb(sweep_min, sweep_max);
        assert_ne!(
            state,
            AabbCollisionReadiness::Ready,
            "坏邻块派发读错全过程绝不可误报 Ready"
        );
        if state == AabbCollisionReadiness::Faulted {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "等待后台存储故障暴露超时"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(streamer2.physics.is_walk_empty());
    assert!(!streamer2.collider().contains(target));

    drop(streamer2);
    drop(storage2);
}

#[test]
fn adjacent_l0_chunks_faulting_simultaneously_or_sequentially_before_poll_both_deliver_degraded() {
    let generator = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let bad_a = ChunkCoord::new(1, 0, 0);
    let bad_b = ChunkCoord::new(1, 0, 1);
    let lod_a = LodCoord::l0(bad_a);
    let lod_b = LodCoord::l0(bad_b);

    let seed_two_corrupt_storage = |dir: &std::path::Path| -> Arc<WorldStorage> {
        {
            let storage =
                WorldStorage::create_new(dir, crate::WorldMeta::with_seed(generator.config().seed))
                    .expect("create storage");
            storage.mark_dirty(bad_a, Arc::new(generator.generate_chunk(bad_a)));
            storage.mark_dirty(bad_b, Arc::new(generator.generate_chunk(bad_b)));
            storage.flush_and_shutdown().unwrap();
        }
        crate::storage::inject_corrupt_chunk_record_for_test(dir, bad_a, b"VDCK_CORRUPT_ADJ_A");
        crate::storage::inject_corrupt_chunk_record_for_test(dir, bad_b, b"VDCK_CORRUPT_ADJ_B");
        Arc::new(WorldStorage::open_existing(dir).expect("reopen storage"))
    };

    for sequential_before_poll in [false, true] {
        let tag = if sequential_before_poll {
            "adj_fault_seq"
        } else {
            "adj_fault_batch"
        };
        let dir = TempWorldDir::new(tag);
        let storage = seed_two_corrupt_storage(dir.path());
        let mut streamer =
            WorldStreamer::with_storage(generator, m1_config(8, 0), Arc::clone(&storage));
        // 冻结后台派发，构造首次 poll() 前的确定性故障窗口。
        streamer.set_in_flight_limits(0, 0);
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        assert!(streamer.is_desired(lod_a) && streamer.is_desired(lod_b));
        assert!(!streamer.is_delivered(lod_a) && !streamer.is_delivered(lod_b));

        if sequential_before_poll {
            // 跨次先后相邻故障：先触发 bad_a 故障并同步进 staged_meshes，poll() 前再触发 bad_b 故障并同步。
            assert!(storage.load_chunk(bad_a).is_err());
            assert!(streamer.sync_storage_faults());
            assert!(
                streamer.is_staged_key_current(lod_a),
                "bad_a 首次故障同步后应暂存当前版本的故障降级空网格"
            );

            assert!(storage.load_chunk(bad_b).is_err());
            assert!(streamer.sync_storage_faults());
        } else {
            // 同批同时故障：首次 poll() 前两块相邻损坏块均已触发存储层故障，一次 sync_storage_faults 批量同步。
            assert!(storage.load_chunk(bad_a).is_err());
            assert!(storage.load_chunk(bad_b).is_err());
            assert!(streamer.sync_storage_faults());
        }

        // 两块在 poll() 前均必须以最新版本号留在 staged_meshes 中，且绝不得假 idle。
        assert!(
            streamer.is_staged_key_current(lod_a),
            "相邻故障后 bad_a 必须以最新 surface_input_rev 保留在 staged_meshes 中 (seq={sequential_before_poll})"
        );
        assert!(
            streamer.is_staged_key_current(lod_b),
            "相邻故障后 bad_b 必须以最新 surface_input_rev 保留在 staged_meshes 中 (seq={sequential_before_poll})"
        );
        assert!(
            !streamer.is_idle(),
            "poll() 消费故障降级暂存前严禁假 idle (seq={sequential_before_poll})"
        );

        // 恢复派发并完整收敛：两块均必须完成故障降级空交付、无假 idle、spatial_demand_counts 零欠账。
        streamer.set_in_flight_limits(16, 16);
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);

        assert!(streamer.is_idle());
        for (coord, lod) in [(bad_a, lod_a), (bad_b, lod_b)] {
            assert!(streamer.is_chunk_faulted(coord));
            assert!(
                streamer.is_delivered(lod),
                "相邻故障块 {coord:?} 最终必须完成降级交付 (seq={sequential_before_poll})"
            );
            assert!(
                streamer.is_delivered_key_current(lod),
                "相邻故障块 {coord:?} 交付键必须匹配最新版本号 (seq={sequential_before_poll})"
            );
            assert!(
                matches!(
                    streamer.delivered_key(lod),
                    Some(DeliveryKey::L0FaultDegraded { .. })
                ),
                "相邻故障块 {coord:?} 交付键必须为 L0FaultDegraded (seq={sequential_before_poll})"
            );
            assert!(!streamer.delivered_non_empty(lod));
            assert!(
                ev.iter().any(|e| match e {
                    WorldEvent::MeshReady { coord: c, geometry } =>
                        *c == lod && geometry.is_empty(),
                    WorldEvent::MeshSwap(batch) =>
                        batch.install.iter().any(|(c, g)| *c == lod && g.is_empty()),
                    _ => false,
                }),
                "poll() 事件流中必须包含故障块 {coord:?} 的降级空网格交付 (seq={sequential_before_poll})"
            );
        }
        let (desired_total, delivered_target) = streamer.spatial_demand_counts();
        assert!(desired_total > 0);
        assert_eq!(
            delivered_target, desired_total,
            "相邻多块故障收敛后 spatial_demand_counts 必须零欠账 (seq={sequential_before_poll})"
        );
        streamer.assert_transition_index_consistent();

        drop(streamer);
        drop(storage);
    }
}

#[test]
fn poisoned_storage_forbids_cold_eviction_and_never_reverts_to_old_disk_a() {
    let dir = TempWorldDir::new("poison_no_evict_ab");
    let reg = ContentRegistry::builtin_core();
    let brick = reg.block_id_by_name("core:brick").unwrap();
    let wood = reg.block_id_by_name("core:wood").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let storage = Arc::new(
        WorldStorage::create_new(
            dir.path(),
            crate::WorldMeta::with_seed(generator.config().seed),
        )
        .expect("create storage"),
    );
    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_lod: 1,
            unload_hysteresis: 0,
            ..m1_config(16, 1)
        },
        Arc::clone(&storage),
    );
    let c0 = ChunkCoord::new(0, 0, 0);
    let sky_cc = ChunkCoord::new(0, 2, 0);
    let vox_a = [4, 24, 4];
    let vox_b = [8, 24, 4];
    let sky_vox = [4, 68, 4];

    // 1. 先向两块写入版本 A 并确认完整落盘：
    //    - c0: 非均匀砖块 A，后续改为另一非均匀木块 B；
    //    - sky_cc: 非均匀砖块 A，后续拆回与程序化空气基线一致的均匀态 B。
    streamer.update_focus(c0, 1);
    let _ = wait_idle(&mut streamer);
    assert_eq!(streamer.edit_block(vox_a, brick).modified_voxels, 1);
    assert_eq!(streamer.edit_block(sky_vox, brick).modified_voxels, 1);
    streamer.flush_storage().expect("flush version A");
    assert!(storage.is_chunk_persisted_clean(c0));
    assert!(storage.is_chunk_persisted_clean(sky_cc));
    assert!(!storage.is_poisoned());
    assert!(storage.poison_reason().is_none());

    // 2. 在 EditTxGuard 屏障内写入新版本 B，再不提交直接 drop 确定性触发会话毒锁（清空 pending 而盘上仍留旧版 A）。
    {
        let tx = storage.begin_edit_tx();
        assert_eq!(streamer.edit_block(vox_b, wood).modified_voxels, 1);
        assert_eq!(
            streamer
                .edit_block(sky_vox, crate::BLOCK_AIR)
                .modified_voxels,
            1
        );
        drop(tx);
    }
    assert!(storage.is_poisoned());
    assert!(streamer.is_storage_poisoned());
    assert!(storage.poison_reason().is_some());
    assert!(streamer.storage_poison_reason().is_some());
    assert_eq!(storage.pending_dirty_count(), 0);
    assert!(!storage.is_chunk_persisted_clean(c0));
    assert!(!storage.is_chunk_persisted_clean(sky_cc));
    // 对照前提：底层磁盘仍保留旧版 A，防止测试空转。
    let disk_c0 = storage.load_chunk(c0).unwrap().unwrap();
    let disk_sky = storage.load_chunk(sky_cc).unwrap().unwrap();
    assert_eq!(
        disk_c0
            .get(LocalPos::from_world_voxel(vox_b[0], vox_b[1], vox_b[2]).index())
            .block,
        crate::BLOCK_AIR
    );
    assert_eq!(
        disk_sky
            .get(LocalPos::from_world_voxel(sky_vox[0], sky_vox[1], sky_vox[2]).index())
            .block,
        brick
    );
    assert!(storage.flush().is_err());

    // 3. 移远视角触发 remove_chunk 与显式冷淘汰入口，内存版本 B 必须原样保留在 VDB 与 LodOverlay 中。
    streamer.update_focus(ChunkCoord::new(40, 0, 40), 1);
    let _ = wait_idle(&mut streamer);
    streamer.residency.evict_persisted_cold_for_test(&storage);
    streamer.evict_persisted_cold_vdb();

    assert!(!streamer.residency.has_chunk(c0));
    assert!(!streamer.residency.has_chunk(sky_cc));
    assert!(streamer.residency.vdb_contains(c0));
    assert!(streamer.residency.is_vdb_cold_retained(c0));
    assert!(streamer.residency.vdb_contains(sky_cc));
    assert!(streamer.residency.is_vdb_cold_retained(sky_cc));
    assert_eq!(streamer.residency.vdb_get_voxel(vox_b).block, wood);
    assert_eq!(
        streamer.residency.vdb_get_voxel(sky_vox).block,
        crate::BLOCK_AIR
    );
    let cached_c0 = streamer
        .residency
        .lod_overlay()
        .get_cached_chunk(c0)
        .expect("poisoned storage must retain version B in LodOverlay cache");
    assert_eq!(
        cached_c0
            .get(LocalPos::from_world_voxel(vox_b[0], vox_b[1], vox_b[2]).index())
            .block,
        wood
    );
    let overlay_job = streamer
        .residency
        .lod_overlay()
        .prepare_lod_job(LodCoord::new(1, ChunkCoord::new(0, 0, 0)), Some(&storage))
        .expect("c0 overlay job must remain active");
    let mut overlay_geom = SurfaceGeometry::default();
    let mut gen_scratch = crate::worldgen::WorldgenScratch::default();
    let mut surf_scratch = mesher::SurfaceScratch::default();
    let overlay_faults = overlay_job.generate_in_mode_into(
        streamer.generator(),
        crate::worldgen::TerrainFieldMode::Full,
        &mut gen_scratch,
        &mut surf_scratch,
        mesher::TransitionSpec::NONE,
        &mut overlay_geom,
    );
    assert!(overlay_faults.is_empty());
    assert!(
        overlay_geom
            .vertices
            .iter()
            .any(|v| { mesher::decode_block_material(v.materials[0]) == Some(wood) }),
        "LodOverlay rebuild must keep version B (wood) rather than falling back to disk A"
    );

    // 4. 移远态点查与折返重载点查均必须严格返回 B 而绝不退回旧盘 A。
    assert_eq!(streamer.sample_voxel(vox_b).unwrap().block, wood);
    assert_eq!(
        streamer.sample_voxel(sky_vox).unwrap().block,
        crate::BLOCK_AIR
    );
    streamer.update_focus(c0, 1);
    let _ = wait_idle(&mut streamer);
    assert_eq!(streamer.sample_voxel(vox_b).unwrap().block, wood);
    assert_eq!(
        streamer
            .sample_chunk(c0)
            .unwrap()
            .get(LocalPos::from_world_voxel(vox_b[0], vox_b[1], vox_b[2]).index())
            .block,
        wood
    );
    assert_eq!(
        streamer.sample_voxel(sky_vox).unwrap().block,
        crate::BLOCK_AIR
    );
    assert_eq!(
        streamer
            .sample_chunk(sky_cc)
            .unwrap()
            .get(LocalPos::from_world_voxel(sky_vox[0], sky_vox[1], sky_vox[2]).index())
            .block,
        crate::BLOCK_AIR
    );

    streamer.shutdown_discard();
}

#[test]
fn poisoned_storage_freezes_all_write_and_undo_paths_with_read_only_browsing_intact() {
    let dir = TempWorldDir::new("poison_readonly_freeze");
    let reg = ContentRegistry::builtin_core();
    let brick = reg.block_id_by_name("core:brick").unwrap();
    let wood = reg.block_id_by_name("core:wood").unwrap();
    let rock = reg.natural_id_by_name("core:rock").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let storage = Arc::new(
        WorldStorage::create_new(
            dir.path(),
            crate::WorldMeta::with_seed(generator.config().seed),
        )
        .expect("create storage"),
    );
    let mut streamer =
        WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage));
    let c0 = ChunkCoord::new(0, 0, 0);
    streamer.update_focus(c0, 1);
    let _ = wait_idle(&mut streamer);

    // 准备有效 EditUndo、破坏目标与自然表面目标。
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let (_, saved_undo) = streamer
        .commit_vdb_edits(&[(WorldVoxel::new(4, 24, 4), brick_sample)])
        .expect("healthy commit_vdb_edits");
    assert_eq!(streamer.edit_block([6, 24, 4], brick).modified_voxels, 1);
    let ground_hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .expect("ground hit");
    let picked = streamer
        .pick_voxel_from_hit(ground_hit)
        .expect("picked ground");
    assert!(!picked.is_block);

    let mut inv = crate::SpatialInventory::default();
    assert_eq!(inv.add_item("core:brick", 16, reg), 0);
    let place_req = crate::PlacementRequest {
        item_id: "core:brick".to_owned(),
        anchor: picked.place_coord,
        place_normal: ground_hit.normal,
        context: crate::PlacementContext::default(),
    };

    // 确定性触发会话毒锁。
    {
        let tx = storage.begin_edit_tx();
        assert_eq!(streamer.edit_block([7, 24, 4], brick).modified_voxels, 1);
        drop(tx);
    }
    assert!(streamer.is_storage_poisoned());

    let vdb_gen_before = streamer.vdb().generation();
    let chunk_before = streamer.sample_chunk(c0).unwrap();
    let inv_before = inv.total_count("core:brick");

    // 全部写入口与撤销入口均必须拒绝修改且保持零 VDB/chunks/背包变化。
    assert_eq!(streamer.edit_block([8, 24, 4], wood).modified_voxels, 0);
    assert_eq!(
        streamer
            .place_natural_voxel([8, 24, 5], rock)
            .modified_voxels,
        0
    );
    let (brk_out, brk_mined) = streamer.break_voxel([6, 24, 4], reg);
    assert_eq!(brk_out.modified_voxels, 0);
    assert!(brk_mined.is_none());
    let (nat_out, nat_mined) = streamer.break_natural_voxel(picked.break_coord, reg);
    assert_eq!(nat_out.modified_voxels, 0);
    assert!(nat_mined.is_none());
    assert_eq!(
        streamer
            .edit_natural_sphere([8.25, 16.0, 8.25], 2.0, 255, rock)
            .modified_voxels,
        0
    );
    let vdb_err = streamer
        .commit_vdb_edits(&[(WorldVoxel::new(9, 24, 4), brick_sample)])
        .expect_err("poisoned commit_vdb_edits must reject");
    assert!(vdb_err.reason.contains("poisoned"), "got: {vdb_err}");
    assert!(
        streamer.commit_vdb_edits(&[]).is_err(),
        "poisoned empty commit_vdb_edits must reject"
    );
    let undo_err = streamer
        .apply_vdb_undo(saved_undo)
        .expect_err("poisoned apply_vdb_undo must reject");
    assert!(
        matches!(undo_err, VdbUndoError::StoragePoisoned(_)),
        "expected StoragePoisoned, got: {undo_err:?}"
    );
    assert!(matches!(
        crate::execute_placement_transaction(
            &mut inv,
            crate::PlayMode::Survival,
            &mut streamer,
            None,
            reg,
            &place_req,
            None,
        ),
        crate::PlacementOutcome::StoragePoisoned
    ));
    let inactive_tx = storage.begin_edit_tx();
    assert!(matches!(
        crate::execute_placement_transaction(
            &mut inv,
            crate::PlayMode::Survival,
            &mut streamer,
            None,
            reg,
            &place_req,
            Some(&inactive_tx),
        ),
        crate::PlacementOutcome::StoragePoisoned
    ));
    assert!(matches!(
        crate::execute_placement_transaction(
            &mut inv,
            crate::PlayMode::Creative,
            &mut streamer,
            None,
            reg,
            &place_req,
            None,
        ),
        crate::PlacementOutcome::StoragePoisoned
    ));
    assert_eq!(
        crate::execute_sdf_sculpt(
            &mut streamer,
            picked.break_coord,
            crate::SculptMode::Smooth,
            2,
            0.85
        )
        .modified_voxels,
        0
    );

    assert_eq!(streamer.vdb().generation(), vdb_gen_before);
    let chunk_after = streamer.sample_chunk(c0).unwrap();
    assert!(
        voxel::ChunkIndex::all().all(|idx| chunk_after.get(idx) == chunk_before.get(idx)),
        "poisoned write/undo paths must leave chunk data unchanged"
    );
    assert_eq!(inv.total_count("core:brick"), inv_before);

    // 只读浏览、移动视图与碰撞查询继续正常工作。
    streamer.update_focus(ChunkCoord::new(2, 0, 0), 1);
    let _ = wait_idle(&mut streamer);
    assert!(streamer.sample_chunk(ChunkCoord::new(2, 0, 0)).is_some());
    streamer.update_focus(c0, 1);
    let _ = wait_idle(&mut streamer);
    assert!(
        streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .is_some()
    );
    assert_eq!(streamer.sample_voxel([7, 24, 4]).unwrap().block, brick);

    streamer.shutdown_discard();
}

#[test]
fn concurrent_poison_at_enqueue_gate_keeps_vdb_chunks_collider_and_inventory_unmodified() {
    let reg = ContentRegistry::builtin_core();
    let brick = reg.block_id_by_name("core:brick").unwrap();
    let wood = reg.block_id_by_name("core:wood").unwrap();
    let rock = reg.natural_id_by_name("core:rock").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let wood_sample = VoxelSample {
        block: wood,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());

    let arm_poison_at_gate =
        |storage: &WorldStorage, seed_coord: ChunkCoord, seed_chunk: Arc<ChunkData>| {
            storage.set_test_before_enqueue_hook(move |s| {
                // 嵌套 EditTxGuard 在持有脏批时直接 drop，可在有无外层事务守卫时均确定性触发真实 poison_session。
                let inner = s.begin_edit_tx();
                s.mark_dirty(seed_coord, seed_chunk);
                drop(inner);
            });
        };
    let setup = |tag: &str| {
        let dir = TempWorldDir::new(tag);
        let storage = Arc::new(
            WorldStorage::create_new(
                dir.path(),
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .expect("create storage"),
        );
        let mut streamer =
            WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage));
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
        let _ = wait_idle(&mut streamer);
        (dir, storage, streamer)
    };
    let poison_seed_cc = ChunkCoord::new(9, 9, 9);
    let poison_seed_chunk = Arc::new(ChunkData::uniform(brick_sample));
    let same_chunk =
        |a: &ChunkData, b: &ChunkData| voxel::ChunkIndex::all().all(|idx| a.get(idx) == b.get(idx));

    // 1. commit_vdb_edits（热块 & 冷块）：入队门瞬时毒锁必须返回 Err 且保持 VDB/generation/chunks/collider 全零修改。
    for (tag, target_v, is_cold) in [
        ("gate_vdb_hot", WorldVoxel::new(4, 24, 4), false),
        ("gate_vdb_cold", WorldVoxel::new(4, 68, 4), true),
    ] {
        let (_dir, storage, mut streamer) = setup(tag);
        let cc = ChunkCoord::from_world_voxel(target_v.x, target_v.y, target_v.z);
        assert_eq!(!streamer.residency.has_chunk(cc), is_cold);
        let vdb_gen_before = streamer.vdb().generation();
        let was_vdb_present = streamer.residency.vdb_contains(cc);
        let was_vdb_cold = streamer.residency.is_vdb_cold_retained(cc);
        let chunk_before = streamer.sample_chunk(cc).unwrap();
        let ray_before = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0);
        let pending_before = storage.pending_dirty_count();

        arm_poison_at_gate(&storage, poison_seed_cc, Arc::clone(&poison_seed_chunk));
        let err = streamer
            .commit_vdb_edits(&[(target_v, brick_sample)])
            .expect_err("poison at enqueue gate must reject commit_vdb_edits");
        assert!(err.reason.contains("poisoned"), "got: {err}");
        assert!(storage.is_poisoned());
        assert_eq!(storage.pending_dirty_count(), pending_before);
        assert_eq!(streamer.vdb().generation(), vdb_gen_before);
        assert_eq!(streamer.residency.vdb_contains(cc), was_vdb_present);
        assert_eq!(streamer.residency.is_vdb_cold_retained(cc), was_vdb_cold);
        assert_eq!(
            streamer
                .sample_voxel([target_v.x, target_v.y, target_v.z])
                .unwrap()
                .block,
            crate::BLOCK_AIR
        );
        assert!(same_chunk(
            &streamer.sample_chunk(cc).unwrap(),
            &chunk_before
        ));
        assert_eq!(
            streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0),
            ray_before
        );
        streamer.shutdown_discard();
    }

    // 2. apply_vdb_undo（热块 & 冷块）：入队门瞬时毒锁必须返回 Err(StoragePoisoned) 且全零修改。
    for (tag, target_v) in [
        ("gate_undo_hot", WorldVoxel::new(5, 24, 5)),
        ("gate_undo_cold", WorldVoxel::new(5, 68, 5)),
    ] {
        let (_dir, storage, mut streamer) = setup(tag);
        let cc = ChunkCoord::from_world_voxel(target_v.x, target_v.y, target_v.z);
        let (_, undo) = streamer
            .commit_vdb_edits(&[(target_v, wood_sample)])
            .expect("seed undo edit");
        streamer.flush_storage().expect("flush seed undo edit");
        if tag == "gate_undo_cold" {
            streamer.evict_persisted_cold_vdb();
            assert!(!streamer.residency.has_chunk(cc));
            assert!(
                !streamer.residency.vdb_contains(cc),
                "冷撤销测试前必须真实从内存 VDB 淘汰，确保走未物化冷页 fallback 路径"
            );
        }
        assert_eq!(
            streamer
                .sample_voxel([target_v.x, target_v.y, target_v.z])
                .unwrap()
                .block,
            wood
        );
        let was_vdb_present = streamer.residency.vdb_contains(cc);
        let was_vdb_cold = streamer.residency.is_vdb_cold_retained(cc);
        let vdb_gen_before = streamer.vdb().generation();
        let chunk_before = streamer.sample_chunk(cc).unwrap();
        let hot_before = streamer.residency.chunk(cc).map(|c| c.as_ref().clone());

        arm_poison_at_gate(&storage, poison_seed_cc, Arc::clone(&poison_seed_chunk));
        let err = streamer
            .apply_vdb_undo(undo)
            .expect_err("poison at enqueue gate must reject apply_vdb_undo");
        assert!(
            matches!(err, VdbUndoError::StoragePoisoned(_)),
            "expected StoragePoisoned, got: {err:?}"
        );
        assert!(storage.is_poisoned());
        assert_eq!(storage.pending_dirty_count(), 0);
        assert_eq!(streamer.vdb().generation(), vdb_gen_before);
        assert_eq!(streamer.residency.vdb_contains(cc), was_vdb_present);
        assert_eq!(streamer.residency.is_vdb_cold_retained(cc), was_vdb_cold);
        assert_eq!(
            streamer
                .sample_voxel([target_v.x, target_v.y, target_v.z])
                .unwrap()
                .block,
            wood
        );
        assert!(same_chunk(
            &streamer.sample_chunk(cc).unwrap(),
            &chunk_before
        ));
        if let Some(prev_hot) = hot_before {
            assert!(same_chunk(streamer.residency.chunk(cc).unwrap(), &prev_hot));
        }
        streamer.shutdown_discard();
    }

    // 3. execute_placement_transaction（Survival + 活跃 EditTxGuard）：入队门瞬时毒锁必须返回 StoragePoisoned 且零扣料、零改地形/碰撞体。
    {
        let (_dir, storage, mut streamer) = setup("gate_placement");
        let ground_hit = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .expect("ground hit");
        let picked = streamer.pick_voxel_from_hit(ground_hit).expect("picked");
        let cc = ChunkCoord::from_world_voxel(
            picked.place_coord[0],
            picked.place_coord[1],
            picked.place_coord[2],
        );
        let mut inv = crate::SpatialInventory::default();
        assert_eq!(inv.add_item("core:brick", 12, reg), 0);
        let req = crate::PlacementRequest {
            item_id: "core:brick".to_owned(),
            anchor: picked.place_coord,
            place_normal: ground_hit.normal,
            context: crate::PlacementContext::default(),
        };
        let vdb_gen_before = streamer.vdb().generation();
        let chunk_before = streamer.sample_chunk(cc).unwrap();
        let ray_before = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0);
        let tx = storage.begin_edit_tx();

        arm_poison_at_gate(&storage, poison_seed_cc, Arc::clone(&poison_seed_chunk));
        let outcome = crate::execute_placement_transaction(
            &mut inv,
            crate::PlayMode::Survival,
            &mut streamer,
            None,
            reg,
            &req,
            Some(&tx),
        );
        assert!(
            matches!(outcome, crate::PlacementOutcome::StoragePoisoned),
            "expected StoragePoisoned, got: {outcome:?}"
        );
        assert!(storage.is_poisoned());
        assert_eq!(storage.pending_dirty_count(), 0);
        assert_eq!(inv.total_count("core:brick"), 12);
        assert_eq!(streamer.vdb().generation(), vdb_gen_before);
        assert_eq!(
            streamer.sample_voxel(picked.place_coord).unwrap().block,
            crate::BLOCK_AIR
        );
        assert!(same_chunk(
            &streamer.sample_chunk(cc).unwrap(),
            &chunk_before
        ));
        assert!(same_chunk(
            streamer.residency.chunk(cc).unwrap(),
            &chunk_before
        ));
        assert_eq!(
            streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0),
            ray_before
        );
        drop(tx);
        streamer.shutdown_discard();
    }

    // 4. break_voxel / edit_block / execute_sdf_sculpt：入队门瞬时毒锁均必须零修改且返回空语义。
    {
        let (_dir, storage, mut streamer) = setup("gate_break_edit_sculpt");
        let brick_vox = [6, 24, 6];
        let cc = ChunkCoord::from_world_voxel(brick_vox[0], brick_vox[1], brick_vox[2]);
        assert_eq!(streamer.edit_block(brick_vox, brick).modified_voxels, 1);
        streamer.flush_storage().expect("flush brick");
        let vdb_gen_before = streamer.vdb().generation();
        let chunk_before = streamer.sample_chunk(cc).unwrap();
        let ray_before = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0);

        arm_poison_at_gate(&storage, poison_seed_cc, Arc::clone(&poison_seed_chunk));
        let (brk_out, mined) = streamer.break_voxel(brick_vox, reg);
        assert_eq!(brk_out.modified_voxels, 0);
        assert!(mined.is_none());
        assert!(storage.is_poisoned());
        assert_eq!(streamer.sample_voxel(brick_vox).unwrap().block, brick);
        assert_eq!(streamer.vdb().generation(), vdb_gen_before);
        assert!(same_chunk(
            &streamer.sample_chunk(cc).unwrap(),
            &chunk_before
        ));
        assert_eq!(
            streamer
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0),
            ray_before
        );
        streamer.shutdown_discard();
    }
    {
        let (_dir, storage, mut streamer) = setup("gate_sculpt");
        let ground_hit = streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .expect("ground hit");
        let picked = streamer.pick_voxel_from_hit(ground_hit).expect("picked");
        let cc = ChunkCoord::from_world_voxel(
            picked.break_coord[0],
            picked.break_coord[1],
            picked.break_coord[2],
        );
        assert_eq!(
            streamer
                .place_natural_voxel(picked.place_coord, rock)
                .modified_voxels,
            1
        );
        streamer.flush_storage().expect("flush mound");
        let vdb_gen_before = streamer.vdb().generation();
        let chunk_before = streamer.sample_chunk(cc).unwrap();

        arm_poison_at_gate(&storage, poison_seed_cc, Arc::clone(&poison_seed_chunk));
        let sculpt_out = crate::execute_sdf_sculpt(
            &mut streamer,
            picked.place_coord,
            crate::SculptMode::Smooth,
            2,
            0.85,
        );
        assert_eq!(sculpt_out.modified_voxels, 0);
        assert!(storage.is_poisoned());
        assert_eq!(streamer.vdb().generation(), vdb_gen_before);
        assert!(same_chunk(
            &streamer.sample_chunk(cc).unwrap(),
            &chunk_before
        ));
        streamer.shutdown_discard();
    }
}

#[test]
fn concurrent_fault_at_enqueue_gate_rejects_whole_batch_without_ok_or_revert() {
    let reg = ContentRegistry::builtin_core();
    let brick = reg.block_id_by_name("core:brick").unwrap();
    let wood = reg.block_id_by_name("core:wood").unwrap();
    let wood_sample = VoxelSample {
        block: wood,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let x_cc = ChunkCoord::new(0, 0, 0);
    let y_cc = ChunkCoord::new(1, 0, 0);
    let vox_x = WorldVoxel::new(4, 24, 4);
    let vox_y = WorldVoxel::new(36, 24, 4);
    let same_chunk =
        |a: &ChunkData, b: &ChunkData| voxel::ChunkIndex::all().all(|idx| a.get(idx) == b.get(idx));

    // 1. commit_vdb_edits：无事务/无暂存状态下两块 (X, Y) 预检通过后，入队门瞬间并发 load_chunk(X) 标坏块。
    {
        let dir = TempWorldDir::new("gate_fault_vdb_commit");
        let (x_chunk, y_chunk) = {
            let s1 = Arc::new(
                WorldStorage::create_new(
                    dir.path(),
                    crate::WorldMeta::with_seed(generator.config().seed),
                )
                .expect("create storage"),
            );
            let mut st1 = WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&s1));
            st1.update_focus(x_cc, 1);
            let _ = wait_idle(&mut st1);
            assert_eq!(
                st1.edit_block([vox_x.x, vox_x.y, vox_x.z], brick)
                    .modified_voxels,
                1
            );
            assert_eq!(
                st1.edit_block([vox_y.x, vox_y.y, vox_y.z], brick)
                    .modified_voxels,
                1
            );
            st1.flush_storage().expect("flush version A");
            let xc = st1.sample_chunk(x_cc).unwrap();
            let yc = st1.sample_chunk(y_cc).unwrap();
            st1.shutdown().expect("shutdown s1");
            (xc, yc)
        };
        crate::storage::inject_corrupt_chunk_record_for_test(
            dir.path(),
            x_cc,
            b"VDCK_CORRUPT_ENQUEUE_GATE_X",
        );

        let storage = Arc::new(WorldStorage::open_existing(dir.path()).expect("reopen"));
        let mut streamer =
            WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage));
        // 预先将健康快照 X/Y 置入热驻留与 VDB，避免预检期触盘，让故障精准在入队门瞬间并发暴露。
        streamer.insert_chunk(x_cc, Arc::new(x_chunk.clone()));
        streamer.insert_chunk(y_cc, Arc::new(y_chunk.clone()));
        assert!(!streamer.is_chunk_faulted(x_cc));
        assert!(!streamer.is_chunk_faulted(y_cc));
        assert_eq!(storage.pending_dirty_count(), 0);

        let vdb_gen_before = streamer.vdb().generation();
        storage.set_test_before_enqueue_hook(move |s| {
            let load_err = s
                .load_chunk(x_cc)
                .expect_err("corrupt X record must fault on concurrent read");
            assert_eq!(load_err.kind(), std::io::ErrorKind::InvalidData);
        });
        let err = streamer
            .commit_vdb_edits(&[(vox_x, wood_sample), (vox_y, wood_sample)])
            .expect_err("unpaired faulted X at enqueue gate must reject entire batch");
        assert_eq!(err.coord, x_cc);
        assert!(
            !err.reason.contains("storage poisoned"),
            "unpaired chunk fault must not masquerade as poison: {err}"
        );
        assert!(!storage.is_poisoned());
        assert_eq!(storage.pending_dirty_count(), 0);
        assert!(streamer.is_chunk_faulted(x_cc));
        assert!(!streamer.is_chunk_faulted(y_cc));
        assert!(!streamer.residency.vdb_contains(x_cc));
        assert!(!streamer.residency.has_chunk(x_cc));
        assert!(streamer.sample_voxel([vox_x.x, vox_x.y, vox_x.z]).is_none());
        assert_eq!(streamer.vdb().generation(), vdb_gen_before + 1);
        assert!(same_chunk(&streamer.sample_chunk(y_cc).unwrap(), &y_chunk));
        assert!(same_chunk(
            streamer.residency.chunk(y_cc).unwrap(),
            &y_chunk
        ));
        assert_eq!(
            streamer
                .residency
                .vdb_get_voxel([vox_y.x, vox_y.y, vox_y.z])
                .block,
            brick
        );
        assert_eq!(
            storage
                .load_chunk(y_cc)
                .unwrap()
                .unwrap()
                .get(LocalPos::from_world_voxel(vox_y.x, vox_y.y, vox_y.z).index())
                .block,
            brick
        );
        streamer.shutdown_discard();
    }

    // 2. apply_vdb_undo：无事务/无暂存状态下两块 (X, Y) 预检通过后，入队门瞬间 X 被并发标故障。
    {
        let dir = TempWorldDir::new("gate_fault_vdb_undo");
        let storage = Arc::new(
            WorldStorage::create_new(
                dir.path(),
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .expect("create storage"),
        );
        let mut streamer =
            WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&storage));
        streamer.update_focus(x_cc, 1);
        let _ = wait_idle(&mut streamer);
        assert_eq!(
            streamer
                .edit_block([vox_x.x, vox_x.y, vox_x.z], brick)
                .modified_voxels,
            1
        );
        assert_eq!(
            streamer
                .edit_block([vox_y.x, vox_y.y, vox_y.z], brick)
                .modified_voxels,
            1
        );
        streamer.flush_storage().expect("flush version A");
        let (_, undo_xy) = streamer
            .commit_vdb_edits(&[(vox_x, wood_sample), (vox_y, wood_sample)])
            .expect("commit version B spanning X and Y");
        streamer.flush_storage().expect("flush version B");
        let y_before = streamer.sample_chunk(y_cc).unwrap();
        let vdb_gen_before = streamer.vdb().generation();

        storage.set_test_before_enqueue_hook(move |s| {
            s.mark_chunk_faulted_for_test(x_cc, "concurrent corrupt record on X");
        });
        let err = streamer
            .apply_vdb_undo(undo_xy)
            .expect_err("unpaired faulted X at enqueue gate must reject entire undo batch");
        assert!(
            matches!(
                err,
                VdbUndoError::ChunkFaulted(ChunkFaultError { coord, .. }) if coord == x_cc
            ),
            "expected VdbUndoError::ChunkFaulted(X), got: {err:?}"
        );
        assert!(!storage.is_poisoned());
        assert_eq!(storage.pending_dirty_count(), 0);
        assert!(streamer.is_chunk_faulted(x_cc));
        assert!(!streamer.is_chunk_faulted(y_cc));
        assert!(!streamer.residency.vdb_contains(x_cc));
        assert!(!streamer.residency.has_chunk(x_cc));
        assert!(streamer.sample_voxel([vox_x.x, vox_x.y, vox_x.z]).is_none());
        assert_eq!(streamer.vdb().generation(), vdb_gen_before + 1);
        assert!(same_chunk(&streamer.sample_chunk(y_cc).unwrap(), &y_before));
        assert!(same_chunk(
            streamer.residency.chunk(y_cc).unwrap(),
            &y_before
        ));
        assert_eq!(
            streamer
                .residency
                .vdb_get_voxel([vox_y.x, vox_y.y, vox_y.z])
                .block,
            wood
        );
        // 移远并冷淘汰 Y 后折返，确认 Y 与磁盘一致保留版本 B (wood)，绝不发生半批分裂或回退。
        streamer.update_focus(ChunkCoord::new(40, 0, 40), 1);
        let _ = wait_idle(&mut streamer);
        streamer.evict_persisted_cold_vdb();
        streamer.update_focus(y_cc, 0);
        let _ = wait_idle(&mut streamer);
        assert_eq!(
            streamer
                .sample_voxel([vox_y.x, vox_y.y, vox_y.z])
                .unwrap()
                .block,
            wood
        );
        streamer.shutdown_discard();
    }
}

#[test]
fn unreconciled_async_batch_drop_never_evicts_healthy_sibling_back_to_old_disk_a() {
    let reg = ContentRegistry::builtin_core();
    let brick = reg.block_id_by_name("core:brick").unwrap();
    let wood = reg.block_id_by_name("core:wood").unwrap();
    let stone = reg.block_id_by_name("core:stone").unwrap();
    let wood_sample = VoxelSample {
        block: wood,
        ..VoxelSample::AIR
    };
    let stone_sample = VoxelSample {
        block: stone,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let x_cc = ChunkCoord::new(0, 0, 0);
    let y_cc = ChunkCoord::new(1, 0, 0);
    let z_cc = ChunkCoord::new(2, 0, 0);
    let vox_x = WorldVoxel::new(4, 24, 4);
    let vox_y = WorldVoxel::new(36, 24, 4);
    let vox_z = WorldVoxel::new(68, 24, 4);

    let seed_corrupt_x_world = |tag: &str| {
        let dir = TempWorldDir::new(tag);
        let (x_chunk, y_chunk, z_chunk) = {
            let s1 = Arc::new(
                WorldStorage::create_new(
                    dir.path(),
                    crate::WorldMeta::with_seed(generator.config().seed),
                )
                .expect("create storage"),
            );
            let mut st1 = WorldStreamer::with_storage(generator, m1_config(16, 0), Arc::clone(&s1));
            st1.update_focus(y_cc, 1);
            let _ = wait_idle(&mut st1);
            assert_eq!(
                st1.edit_block([vox_x.x, vox_x.y, vox_x.z], brick)
                    .modified_voxels,
                1
            );
            assert_eq!(
                st1.edit_block([vox_y.x, vox_y.y, vox_y.z], brick)
                    .modified_voxels,
                1
            );
            assert_eq!(
                st1.edit_block([vox_z.x, vox_z.y, vox_z.z], brick)
                    .modified_voxels,
                1
            );
            st1.flush_storage().expect("flush version A");
            let xc = st1.sample_chunk(x_cc).unwrap();
            let yc = st1.sample_chunk(y_cc).unwrap();
            let zc = st1.sample_chunk(z_cc).unwrap();
            st1.shutdown().expect("shutdown s1");
            (xc, yc, zc)
        };
        crate::storage::inject_corrupt_chunk_record_for_test(
            dir.path(),
            x_cc,
            b"VDCK_CORRUPT_ASYNC_UNRECONCILED_X",
        );
        let storage = Arc::new(WorldStorage::open_existing(dir.path()).expect("reopen"));
        let mut streamer = WorldStreamer::with_storage(
            generator,
            StreamerConfig {
                max_lod: 1,
                unload_hysteresis: 0,
                ..m1_config(16, 1)
            },
            Arc::clone(&storage),
        );
        streamer.insert_chunk(x_cc, Arc::new(x_chunk));
        streamer.insert_chunk(y_cc, Arc::new(y_chunk));
        streamer.insert_chunk(z_cc, Arc::new(z_chunk));
        // 让 X/Y/Z 纳入 lod_tree 期望集，确保后续移远视角真实触发 remove_chunk(Y) 路径。
        streamer.update_focus(y_cc, 1);
        assert!(!streamer.is_chunk_faulted(x_cc));
        assert!(storage.is_chunk_persisted_clean(y_cc));
        (dir, storage, streamer)
    };

    // 1. 整批原子中止路径（atomic_aborted && !paired_atomic_abort）：
    //    无事务批量写入 (X, Y) 在入队期通过，后台落盘验盘发现 X 损坏并整批丢弃记录 Unreconciled。
    {
        let (_dir, storage, mut streamer) = seed_corrupt_x_world("async_unreconciled_abort");
        let (out, _undo) = streamer
            .commit_vdb_edits(&[(vox_x, wood_sample), (vox_y, wood_sample)])
            .expect("enqueue succeeds before background disk verify");
        assert_eq!(out.modified_voxels, 2);

        let flush_err = streamer
            .flush_storage()
            .expect_err("background verify must reject corrupt X batch");
        assert_eq!(flush_err.kind(), std::io::ErrorKind::InvalidData);
        // 即便二次 flush 消费并清空 last_error，Y 仍不得被误判为已干净落盘。
        storage
            .flush()
            .expect("subsequent flush returns Ok after last_error drained");
        assert!(!storage.is_poisoned());
        assert_eq!(storage.pending_dirty_count(), 0);
        assert!(
            !storage.is_chunk_persisted_clean(y_cc),
            "dropped sibling Y must never be reported persisted clean"
        );
        // 对照前提：盘上 Y 仍为旧版 A (brick)。
        assert_eq!(
            storage
                .load_chunk(y_cc)
                .unwrap()
                .unwrap()
                .get(LocalPos::from_world_voxel(vox_y.x, vox_y.y, vox_y.z).index())
                .block,
            brick
        );

        // 移远并显式冷淘汰，再折返点查：内存新版 B (wood) 必须原样保留而绝不退回旧盘 A。
        streamer.update_focus(ChunkCoord::new(40, 0, 40), 1);
        let _ = wait_idle(&mut streamer);
        streamer.residency.evict_persisted_cold_for_test(&storage);
        streamer.evict_persisted_cold_vdb();
        assert!(!streamer.residency.has_chunk(y_cc));
        assert!(streamer.residency.vdb_contains(y_cc));
        assert!(streamer.residency.is_vdb_cold_retained(y_cc));
        assert_eq!(
            streamer
                .residency
                .lod_overlay()
                .get_cached_chunk(y_cc)
                .expect("unreconciled Y must remain in LodOverlay cache")
                .get(LocalPos::from_world_voxel(vox_y.x, vox_y.y, vox_y.z).index())
                .block,
            wood
        );
        assert_eq!(
            streamer
                .sample_voxel([vox_y.x, vox_y.y, vox_y.z])
                .unwrap()
                .block,
            wood
        );
        streamer.update_focus(y_cc, 0);
        let _ = wait_idle(&mut streamer);
        assert_eq!(
            streamer
                .sample_voxel([vox_y.x, vox_y.y, vox_y.z])
                .unwrap()
                .block,
            wood
        );

        // 后续健康单块批次实际提交 Y 后，unreconciled 状态正常清除并恢复可淘汰。
        assert_eq!(
            streamer
                .edit_block([vox_y.x, vox_y.y, vox_y.z], stone)
                .modified_voxels,
            1
        );
        streamer.flush_storage().expect("healthy Y re-flush");
        assert!(storage.is_chunk_persisted_clean(y_cc));
        streamer.shutdown_discard();
    }

    // 2. 部分批拒收路径（!atomic_aborted）：
    //    同轮刷盘内 Batch 1 (X, Y=wood) 因 X 坏块被丢弃，而 Batch 2 (Z=stone) 正常落盘；
    //    此时 Y 同样必须保持 is_chunk_persisted_clean(Y) == false 且绝不退回旧盘 A。
    {
        let (_dir, storage, mut streamer) = seed_corrupt_x_world("async_unreconciled_partial");
        let _ = streamer
            .commit_vdb_edits(&[(vox_x, wood_sample), (vox_y, wood_sample)])
            .expect("batch 1 (X, Y) enqueued");
        let _ = streamer
            .commit_vdb_edits(&[(vox_z, stone_sample)])
            .expect("batch 2 (Z) enqueued");

        let flush_err = streamer
            .flush_storage()
            .expect_err("partial batch rejection must surface Unreconciled error");
        assert_eq!(flush_err.kind(), std::io::ErrorKind::InvalidData);
        storage
            .flush()
            .expect("subsequent flush returns Ok after last_error drained");
        assert!(!storage.is_poisoned());
        assert_eq!(storage.pending_dirty_count(), 0);
        assert!(storage.is_chunk_persisted_clean(z_cc));
        assert!(
            !storage.is_chunk_persisted_clean(y_cc),
            "partially dropped sibling Y must remain unreconciled"
        );
        assert_eq!(
            storage
                .load_chunk(z_cc)
                .unwrap()
                .unwrap()
                .get(LocalPos::from_world_voxel(vox_z.x, vox_z.y, vox_z.z).index())
                .block,
            stone
        );
        assert_eq!(
            storage
                .load_chunk(y_cc)
                .unwrap()
                .unwrap()
                .get(LocalPos::from_world_voxel(vox_y.x, vox_y.y, vox_y.z).index())
                .block,
            brick
        );

        streamer.update_focus(ChunkCoord::new(40, 0, 40), 1);
        let _ = wait_idle(&mut streamer);
        streamer.residency.evict_persisted_cold_for_test(&storage);
        streamer.evict_persisted_cold_vdb();
        assert_eq!(
            streamer
                .sample_voxel([vox_y.x, vox_y.y, vox_y.z])
                .unwrap()
                .block,
            wood
        );
        streamer.shutdown_discard();
    }
}
