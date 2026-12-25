use super::{
    super::*,
    fixtures::{lod_config, m1_config, view_params, view_params_vh, wait_idle},
};
use crate::{
    content::ContentRegistry,
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::{LodQuality, LodViewParams},
    worldgen::{TerrainConfig, TerrainGenerator},
};
use mesher::SurfaceGeometry;
use std::{sync::Arc, time::Duration};
use voxel::{ChunkCoord, VoxelSample, WorldVoxel};

#[test]
fn cross_consumer_physics_retention_shares_arc_across_visual_unload_and_invalidates_on_edit() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

    let target = ChunkCoord::new(0, 0, 0);
    streamer.update_focus(target, 2);
    let mut ev = wait_idle(&mut streamer);
    let render_arc1 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(!render_arc1.is_empty());

    // 1. 物理消费者保活 target：与渲染直接共享同一 Arc，并触发一次射线以懒建 BVH。
    assert_eq!(
        streamer.retain_l0_collision(target),
        AabbCollisionReadiness::Ready,
        "已完整就绪的健康块保活应立即返回 Ready 并共享几何"
    );
    let phys_arc1 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(Arc::ptr_eq(&phys_arc1, &render_arc1));
    assert!(streamer.is_l0_collision_retained(target));
    assert!(
        streamer
            .collider()
            .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
            .is_some()
    );
    let bvh_count_before_unload = streamer.collider().built_bvh_count();
    assert!(bvh_count_before_unload >= 1);

    // 2. 视觉卸载 target，同时主动清空 LRU 缓存以证明复用来自跨消费者共享槽位而非 LRU。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    streamer.mesh_cache.clear();

    assert!(!streamer.delivered[0].contains_key(&target));
    assert!(streamer.is_l0_collision_retained(target));
    assert_eq!(
        streamer.chunk_collision_readiness(target),
        AabbCollisionReadiness::Ready
    );
    assert!(streamer.collider().contains(target));
    assert_eq!(
        streamer.collider().built_bvh_count(),
        1,
        "视觉卸载期间物理仍持有，碰撞体与已懒建 BVH 必须保留"
    );

    // 3. 视觉重新进入 target：零构网直接复用物理持有的同一 Arc，BVH 不被重置。
    streamer.update_focus(target, 2);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    let delivered_arc = ev
        .iter()
        .find_map(|e| match e {
            WorldEvent::MeshReady { coord, geometry } if *coord == LodCoord::l0(target) => {
                Some(Arc::clone(geometry))
            }
            WorldEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .find(|(c, _)| *c == LodCoord::l0(target))
                .map(|(_, g)| Arc::clone(g)),
            _ => None,
        })
        .expect("视觉重入必须投递 target 的 MeshReady");
    assert!(
        Arc::ptr_eq(&delivered_arc, &phys_arc1),
        "视觉卸载但物理持有期间输入未变，视觉重入必须直接复用同一 Arc"
    );
    assert_eq!(streamer.collider().built_bvh_count(), 1);

    // 4. 再次视觉卸载，期间经 VDB 编辑 target：物理持有槽位自动失效并刷新碰撞体，
    // 随后视觉重入直接共享刷新后的新 Arc。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.delivered[0].contains_key(&target));

    let edit_v = WorldVoxel::new(16, 28, 16);
    let _ = streamer
        .commit_vdb_edits(&[(
            edit_v,
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    let phys_arc2 = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(!Arc::ptr_eq(&phys_arc1, &phys_arc2));
    let post_edit_hit = streamer
        .collider()
        .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
        .expect("视觉卸载期编辑后物理碰撞体必须立即命中新砖块");
    assert!(post_edit_hit.is_block);
    assert_eq!(post_edit_hit.hit_voxel, [16, 28, 16]);

    streamer.update_focus(target, 2);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(target).unwrap(),
        &phys_arc2
    ));
    assert!(Arc::ptr_eq(
        streamer.collider().get(target).unwrap().geometry(),
        &phys_arc2
    ));

    // 5. 视觉卸载后释放物理保活：碰撞体回收，且完整有效的新网格自动回填至 LRU。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.mesh_cache.contains_l0(target));
    streamer.release_l0_collision(target);
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(!streamer.collider().contains(target));
    assert!(
        streamer.mesh_cache.contains_l0(target),
        "最后一位消费者释放后，完整且有效的 L0 网格应回填至 MeshLruCache"
    );
}

#[test]
fn single_flight_l0_mesh_deduplicates_queued_running_and_pending_poll_with_exact_build_count_one() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let target = ChunkCoord::new(0, 0, 0);
    let target_lod = LodCoord::l0(target);
    let collect_l0_mesh_events = |events: &[WorldEvent]| -> Vec<Arc<SurfaceGeometry>> {
        let mut out = Vec::new();
        for e in events {
            match e {
                WorldEvent::MeshReady { coord, geometry } if *coord == target_lod => {
                    out.push(Arc::clone(geometry));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (c, g) in &batch.install {
                        if *c == target_lod {
                            out.push(Arc::clone(g));
                        }
                    }
                }
                _ => {}
            }
        }
        out
    };
    let drive_until = |streamer: &mut WorldStreamer,
                       ev: &mut Vec<WorldEvent>,
                       pred: &dyn Fn(&WorldStreamer) -> bool| {
        streamer.poll(ev);
        while !pred(streamer) {
            let done = streamer
                .done_rx
                .recv()
                .expect("等待后台任务推进时通道不得提前关闭");
            let mut flush = streamer.handle_done(done, ev);
            while let Ok(more) = streamer.done_rx.try_recv() {
                flush |= streamer.handle_done(more, ev);
            }
            flush |= streamer.dispatch_pending(ev);
            if flush {
                streamer.flush_ready_transitions(ev);
            }
        }
    };

    // 态 1：已排队（ready_mesh，物理保底槽已满且视觉背压）时物理申请 -> 合并等待并提升优先级，绝不另起同步构网，最终构建次数严格为 1。
    {
        let hook = L0MeshTestHook::new();
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        streamer.set_in_flight_limits(16, 0);
        streamer.update_focus(target, 0);
        let mut ev = Vec::new();
        drive_until(&mut streamer, &mut ev, &|s| s.ready_mesh.contains(&target));
        assert_eq!(hook.build_count(target), 0);

        // 占满视觉背压下物理保底槽，验证 target 仍停留在 ready_mesh 合并等待且提升优先级。
        let blockers = [ChunkCoord::new(100, 0, 0), ChunkCoord::new(101, 0, 0)];
        for (idx, &b) in blockers.iter().enumerate() {
            streamer.physics_l0_demand.insert(b, PHYSICS_HOLD_MANUAL);
            streamer.in_flight_mesh.insert(
                b,
                InFlightL0Mesh {
                    ticket: 90_000 + idx as u64,
                    key: DeliveryKey::L0Full { input_rev: 0 },
                    physics_producer: true,
                },
            );
        }

        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Loading,
            "已排队状态下物理申请必须合并进入 single-flight，绝不另起同步构网"
        );
        assert_eq!(hook.build_count(target), 0);
        assert!(streamer.priority_l0_mesh.contains(&target));

        for b in blockers {
            streamer.physics_l0_demand.remove(&b);
            streamer.in_flight_mesh.remove(&b);
        }
        streamer.set_in_flight_limits(16, 16);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            hook.build_count(target),
            1,
            "已排队态合并后实际构网次数必须严格为 1"
        );
        let delivered = collect_l0_mesh_events(&ev);
        assert_eq!(delivered.len(), 1);
        let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(Arc::ptr_eq(&delivered[0], &shared));
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &shared
        ));
        assert_eq!(
            streamer.chunk_collision_readiness(target),
            AabbCollisionReadiness::Ready
        );
    }

    // 态 2：正在后台执行（worker 确定性暂停在 L0MeshPauseGate 内）时物理申请 -> 合并等待同一在途任务，零死锁、零二次构网。
    {
        let hook = L0MeshTestHook::new();
        let gate = hook.install_gate(target);
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        streamer.update_focus(target, 0);
        let mut ev = Vec::new();
        drive_until(&mut streamer, &mut ev, &|s| {
            s.in_flight_mesh.contains_key(&target)
        });
        gate.wait_entered();
        assert_eq!(hook.build_count(target), 0);

        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Loading,
            "正在执行态下物理申请必须合并等待同一在途任务，不得另起构网"
        );
        assert!(streamer.is_l0_collision_retained(target));
        assert_eq!(hook.build_count(target), 0);

        gate.release();
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            hook.build_count(target),
            1,
            "正在执行态合并后实际构网次数必须严格为 1"
        );
        let delivered = collect_l0_mesh_events(&ev);
        assert_eq!(delivered.len(), 1);
        let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(Arc::ptr_eq(&delivered[0], &shared));
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &shared
        ));
    }

    // 态 3：已完成待 poll 接收（worker 已 send 回包进通道，主线程尚未 poll）时物理申请 -> 直接收割复用，绝不启动新构网。
    {
        let hook = L0MeshTestHook::new();
        let gate = hook.install_gate(target);
        let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
        streamer.set_mesh_test_hook(Arc::clone(&hook));
        streamer.update_focus(target, 0);
        let mut ev = Vec::new();
        drive_until(&mut streamer, &mut ev, &|s| {
            s.in_flight_mesh.contains_key(&target)
        });
        gate.wait_entered();
        gate.release();
        gate.wait_sent();
        assert_eq!(hook.build_count(target), 1);

        assert_eq!(
            streamer.retain_l0_collision(target),
            AabbCollisionReadiness::Ready,
            "已完成待 poll 态下物理申请必须直接复用已就绪结果，绝不启动第二遍构网"
        );
        let shared_immediate = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(Arc::ptr_eq(
            streamer.collider().get(target).unwrap().geometry(),
            &shared_immediate
        ));

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert_eq!(
            hook.build_count(target),
            1,
            "已完成待 poll 态复用后实际构网次数必须严格保持为 1"
        );
        let delivered = collect_l0_mesh_events(&ev);
        assert_eq!(delivered.len(), 1);
        assert!(Arc::ptr_eq(&delivered[0], &shared_immediate));
    }
}

#[test]
fn visual_unload_during_in_flight_l0_mesh_keeps_producer_alive_for_retained_physics() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let target = ChunkCoord::new(0, 0, 0);
    let hook = L0MeshTestHook::new();
    let gate = hook.install_gate(target);

    let mut streamer = WorldStreamer::new(generator, m1_config(16, 0));
    streamer.set_mesh_test_hook(Arc::clone(&hook));
    streamer.update_focus(target, 0);
    let mut ev = Vec::new();
    streamer.poll(&mut ev);
    while !streamer.in_flight_mesh.contains_key(&target) {
        let done = streamer.done_rx.recv().unwrap();
        let mut flush = streamer.handle_done(done, &mut ev);
        while let Ok(more) = streamer.done_rx.try_recv() {
            flush |= streamer.handle_done(more, &mut ev);
        }
        flush |= streamer.dispatch_pending(&mut ev);
        if flush {
            streamer.flush_ready_transitions(&mut ev);
        }
    }
    gate.wait_entered();

    // 1. 后台构网执行期间，物理申请合并进同一个 single-flight 任务。
    assert_eq!(
        streamer.retain_l0_collision(target),
        AabbCollisionReadiness::Loading
    );
    assert!(streamer.is_l0_collision_retained(target));

    // 2. 视觉在后台构网完成前远移卸载 target：任务必须继续为物理存活，绝不可被视觉卸载取消或丢弃回包。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    assert!(!streamer.is_desired_l0(target));
    assert!(
        streamer.in_flight_mesh.contains_key(&target),
        "视觉卸载但物理仍持有时，在途单飞构网任务必须继续存活"
    );

    // 3. 放行后台任务并收敛：物理最终收到完整有效结果（绝不永久 Loading），且不向已卸载视觉错发 MeshReady。
    gate.release();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_idle());
    assert_eq!(hook.build_count(target), 1);
    assert!(!streamer.delivered[0].contains_key(&target));
    assert!(
        !ev.iter().any(|e| matches!(
            e,
            WorldEvent::MeshReady { coord, .. } if *coord == LodCoord::l0(target)
        )),
        "视觉已卸载后不得再向视觉层错发 MeshReady"
    );
    assert_eq!(
        streamer.chunk_collision_readiness(target),
        AabbCollisionReadiness::Ready,
        "物理仍持有时最终必须收敛为 Ready，绝不可永久停在 Loading"
    );
    let phys_geom = Arc::clone(
        streamer
            .shared_l0_geometry(target)
            .expect("物理保活最终必须获得有效共享几何"),
    );
    assert!(!phys_geom.is_empty());
    assert!(Arc::ptr_eq(
        streamer.collider().get(target).unwrap().geometry(),
        &phys_geom
    ));
}

#[test]
fn cold_edit_refreshes_retained_stale_delivered_and_invalidates_queued_lru_mesh_ready() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());

    // 1. stale_delivered（体素已卸、visual_held 仍在）先物理保活再冷编辑，随后粗化完成最终卸载视觉：
    // 冷编辑必须立即刷新共享几何与碰撞体；粗化卸载视觉不得移除仍保活的碰撞体。
    {
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        let near_view = view_params_vh(
            [8.0, 12.0, 8.0],
            [0.0, 0.0, -1.0],
            360.0,
            1,
            LodQuality::Low,
            4,
        );
        let far_view = LodViewParams {
            camera_pos: [72.0, 12.0, 8.0],
            ..near_view
        };
        streamer.update_view(near_view);
        let mut ev = wait_idle(&mut streamer);

        streamer.set_in_flight_limits(16, 0);
        streamer.update_view(far_view);
        let candidate = streamer
            .stale_delivered
            .iter()
            .copied()
            .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
            .find(|&c| {
                streamer
                    .l0_geometries
                    .get(&c)
                    .is_some_and(|s| !s.geometry.is_empty())
            })
            .expect("应存在进入 stale_delivered 的完整非空 L0 块");
        assert!(!streamer.chunks.contains_key(&candidate));

        assert_eq!(
            streamer.retain_l0_collision(candidate),
            AabbCollisionReadiness::Ready,
            "stale_delivered 健康完整块保活必立即 Ready"
        );
        let retained_before = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());
        assert!(streamer.l0_geometries[&candidate].visual_held);
        assert!(streamer.l0_geometries[&candidate].physics_held);

        let orig = candidate.origin_voxel().unwrap();
        let edit_v = WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16);
        let _ = streamer
            .commit_vdb_edits(&[(edit_v, brick_sample)])
            .unwrap();

        let retained_after = Arc::clone(
            streamer
                .shared_l0_geometry(candidate)
                .expect("保活中的 stale_delivered 块冷编辑后必须立即刷新为有效完整几何"),
        );
        assert!(!Arc::ptr_eq(&retained_before, &retained_after));
        assert_eq!(
            streamer.chunk_collision_readiness(candidate),
            AabbCollisionReadiness::Ready
        );
        let ray_origin = [
            (edit_v.x as f32 + 0.5) * 0.5,
            (edit_v.y as f32 + 4.0) * 0.5,
            (edit_v.z as f32 + 0.5) * 0.5,
        ];
        let hit = streamer
            .collider()
            .raycast(ray_origin, [0.0, -1.0, 0.0], 8.0)
            .expect("冷编辑后碰撞体必须立即命中新砖块而非旧面");
        assert!(hit.is_block);
        assert_eq!(hit.hit_voxel, [edit_v.x, edit_v.y, edit_v.z]);

        // 恢复构网并让粗化完成最终卸载视觉：视觉卸载且物理保活与新碰撞体完整保留。
        streamer.set_in_flight_limits(16, 16);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            !streamer.delivered[0].contains_key(&candidate),
            "粗化完成后 stale_delivered 视觉槽位必须正常卸载而不泄漏"
        );
        assert!(streamer.is_l0_collision_retained(candidate));
        assert!(Arc::ptr_eq(
            streamer.shared_l0_geometry(candidate).unwrap(),
            &retained_after
        ));
        let hit_after_unload = streamer
            .collider()
            .raycast(ray_origin, [0.0, -1.0, 0.0], 8.0)
            .expect("粗化最终卸载视觉后仍保活的碰撞体不得被移除");
        assert!(hit_after_unload.is_block);
        assert_eq!(hit_after_unload.hit_voxel, [edit_v.x, edit_v.y, edit_v.z]);
    }

    // 2. LRU 命中后首次 poll 前冷编辑：必须使 pending_events 中已排队的旧 MeshReady 失效，
    // 绝不在 poll() 时发出编辑前旧 Arc，并最终交付新几何。
    {
        let mut streamer =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        let target = ChunkCoord::new(0, 0, 0);
        let target_lod = LodCoord::l0(target);
        streamer.update_focus(target, 1);
        let mut ev = wait_idle(&mut streamer);
        let arc_old = Arc::clone(streamer.shared_l0_geometry(target).unwrap());

        // 远移卸载进入 LRU。
        streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(streamer.mesh_cache.contains_l0(target));

        // 折返命中 LRU（旧 MeshReady 已排入 pending_events，但尚未 poll 且 chunks 无 target）。
        streamer.update_focus(target, 1);
        assert!(!streamer.chunks.contains_key(&target));
        assert!(streamer.pending_events.iter().any(|e| matches!(
            e,
            PendingEvent::Other(WorldEvent::MeshReady { coord, geometry })
                if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
        )));

        // 首次 poll 前经 VDB 冷编辑 target（含编辑已激活脏块从而不触发 coverage_changed 的纯冷路径）：
        let edit_v = WorldVoxel::new(16, 28, 16);
        let _ = streamer
            .commit_vdb_edits(&[(edit_v, brick_sample)])
            .unwrap();
        assert!(
            !streamer.pending_events.iter().any(|e| matches!(
                e,
                PendingEvent::Other(WorldEvent::MeshReady { coord, geometry })
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
            )),
            "冷编辑必须立即撤销 pending_events 中已排队的编辑前旧 MeshReady"
        );
        assert!(
            streamer
                .collider()
                .get(target)
                .is_none_or(|c| !Arc::ptr_eq(c.geometry(), &arc_old)),
            "冷编辑后碰撞体绝不得残留编辑前旧 Arc"
        );

        ev.clear();
        streamer.wait_until_idle(&mut ev);
        assert!(
            !ev.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry }
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_old)
            )),
            "LRU 命中后首次 poll 前冷编辑绝不得再发出编辑前旧 MeshReady"
        );
        let fresh_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
        assert!(!Arc::ptr_eq(&fresh_arc, &arc_old));
        let hit = streamer
            .collider()
            .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
            .expect("收敛后碰撞体必须命中新砖块");
        assert!(hit.is_block);
        assert_eq!(hit.hit_voxel, [16, 28, 16]);

        // 再验证一次：target 命中 LRU 后仍在后台生成（不在 chunks），首次 poll 前冷编辑其 +X 邻块边界
        // (x=32，跨界影响 target 但不把 target 自身装入 chunks)：旧待发 MeshReady 与旧碰撞体必须立即失效清空。
        let mut s2 =
            WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));
        s2.update_focus(target, 1);
        ev.clear();
        s2.wait_until_idle(&mut ev);
        let arc_init = Arc::clone(s2.shared_l0_geometry(target).unwrap());

        s2.update_focus(ChunkCoord::new(100, 0, 0), 0);
        ev.clear();
        s2.wait_until_idle(&mut ev);
        assert!(s2.mesh_cache.contains_l0(target));

        s2.update_focus(target, 1);
        assert!(!s2.chunks.contains_key(&target));
        assert!(s2.pending_events.iter().any(|e| matches!(
            e,
            PendingEvent::Other(WorldEvent::MeshReady { coord, geometry })
                if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
        )));

        // 在 +X 邻块 (1, 0, 0) 的 x=0 (world x=32) 放砖，跨界使 target 表面输入失效。
        let border_nb_v = WorldVoxel::new(32, 28, 16);
        let _ = s2.commit_vdb_edits(&[(border_nb_v, brick_sample)]).unwrap();
        assert!(!s2.chunks.contains_key(&target));
        assert!(s2.shared_l0_geometry(target).is_none());
        assert_eq!(
            s2.chunk_collision_readiness(target),
            AabbCollisionReadiness::Loading
        );
        assert!(!s2.collider().contains(target));
        assert!(
            !s2.pending_events.iter().any(|e| matches!(
                e,
                PendingEvent::Other(WorldEvent::MeshReady { coord, geometry })
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
            )),
            "跨界冷编辑后必须立即清空 pending_events 中已排队的旧 MeshReady"
        );

        ev.clear();
        s2.wait_until_idle(&mut ev);
        assert!(
            !ev.iter().any(|e| matches!(
                e,
                WorldEvent::MeshReady { coord, geometry }
                    if *coord == target_lod && Arc::ptr_eq(geometry, &arc_init)
            )),
            "后续 poll 绝不得发出编辑前旧 MeshReady"
        );
        let arc_rebuilt = Arc::clone(s2.shared_l0_geometry(target).unwrap());
        assert!(!Arc::ptr_eq(&arc_rebuilt, &arc_init));
        assert_eq!(
            s2.chunk_collision_readiness(target),
            AabbCollisionReadiness::Ready
        );
    }
}

#[test]
fn stale_pending_mesh_swap_after_unload_and_cold_edit_never_revives_slot_or_collider() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));

    let target = ChunkCoord::new(0, 0, 0);
    let target_lod = LodCoord::l0(target);
    streamer.update_focus(target, 1);
    let mut ev = wait_idle(&mut streamer);
    let old_arc = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(!old_arc.is_empty());

    // 1. 模拟尚未 poll 消费的历史待发 MeshSwap 仍留在 pending_events 中，随后相机远移卸载 target（无物理保活）。
    let target_key = streamer.desired_delivery_key(target_lod);
    let parent_lod = target_lod.parent();
    let parent_key = DeliveryKey::coarse(
        crate::worldgen::TerrainFieldMode::Full,
        mesher::TransitionSpec::NONE,
        0,
    );
    streamer.pending_events.push(PendingEvent::MeshSwap {
        batch: MeshSwapBatch {
            install: vec![(target_lod, Arc::clone(&old_arc))],
            unload: vec![parent_lod],
        },
        rollback: super::super::delivery_key::PendingSwapRollback {
            unload: vec![(
                parent_lod,
                super::super::delivery_key::SwapUnloadRollback {
                    delivered: DeliveredNode::new(parent_key, true),
                    refresh: None,
                },
            )],
            install: vec![(
                target_lod,
                super::super::delivery_key::SwapInstallRollback {
                    key: target_key,
                    prev_delivered: None,
                },
            )],
        },
    });
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    assert!(!streamer.delivered[0].contains_key(&target));
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(!streamer.l0_geometries.contains_key(&target));
    assert!(!streamer.collider().contains(target));

    // 2. 在历史 MeshSwap 尚未 poll 前对已卸载的 target 执行冷编辑：
    // 严禁复活无视觉/物理消费者的共享几何槽位与碰撞体，同时历史 MeshSwap 中不得残留过期旧 Arc。
    let _ = streamer
        .commit_vdb_edits(&[(WorldVoxel::new(16, 28, 16), brick_sample)])
        .unwrap();
    assert!(
        !streamer.l0_geometries.contains_key(&target),
        "历史待发 MeshSwap 遇卸载后冷编辑绝不得复活共享几何槽位"
    );
    assert!(
        !streamer.collider().contains(target),
        "历史待发 MeshSwap 遇卸载后冷编辑绝不得复活幽灵碰撞体"
    );
    assert!(streamer.shared_l0_geometry(target).is_none());
    assert!(
        !streamer.pending_events.iter().any(|e| {
            e.as_mesh_swap().is_some_and(|batch| {
                batch
                    .install
                    .iter()
                    .any(|(c, g)| *c == target_lod && Arc::ptr_eq(g, &old_arc))
            })
        }),
        "历史待发 MeshSwap 中不得继续携带冷编辑前的过期旧 Arc"
    );

    // 3. 完整排空并收敛后，仍无任何共享槽与碰撞体泄漏。
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(!streamer.l0_geometries.contains_key(&target));
    assert!(!streamer.collider().contains(target));
}

#[test]
fn sync_edit_with_coverage_change_builds_new_version_strictly_once() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let cfg = StreamerConfig {
        max_in_flight_gen: 16,
        max_in_flight_mesh: 1,
        unload_hysteresis: 0,
        max_lod: 1,
    };
    let mut streamer = WorldStreamer::new(generator, cfg).with_content(Arc::clone(&content));
    // WorldStreamer::new 会把初始 max_in_flight_mesh 钳位到 >= 1，须通过 set_in_flight_limits 真正冻结构网。
    streamer.set_in_flight_limits(16, 0);

    let view = view_params_vh(
        [8.0, 12.0, 8.0],
        [0.0, 0.0, -1.0],
        360.0,
        1,
        LodQuality::Low,
        4,
    );
    let target = ChunkCoord::new(0, 0, 0);
    let target_lod = LodCoord::l0(target);
    streamer.update_view(view);
    let mut ev = Vec::new();
    while !streamer.pending_gen.is_empty() || !streamer.in_flight_gen.is_empty() {
        ev.clear();
        streamer.poll(&mut ev);
        if !streamer.in_flight_gen.is_empty() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    assert!(streamer.chunks.contains_key(&target));
    assert!(
        streamer.ready_mesh.contains(&target),
        "max_mesh=0 且全部 27 邻块生成完毕后，target 必须滞留在 ready_mesh 待派发"
    );
    assert!(
        !streamer.active_dirty_l0.contains(&target),
        "首次编辑前 target 尚未进入 active_dirty_l0"
    );
    // 占满视觉背压下的物理保底槽，使 retain_l0_collision(target) 在编辑前保持滞留 ready_mesh，
    // 从而精确验证随后放开并发后 edit_block 期间 reconcile_view 不会抢先派发同版本异步构网。
    let phys_blockers = [ChunkCoord::new(100, 0, 0), ChunkCoord::new(101, 0, 0)];
    for (idx, &b) in phys_blockers.iter().enumerate() {
        streamer.physics_l0_demand.insert(b, PHYSICS_HOLD_MANUAL);
        streamer.in_flight_mesh.insert(
            b,
            InFlightL0Mesh {
                ticket: 91_000 + idx as u64,
                key: DeliveryKey::L0Full { input_rev: 0 },
                physics_producer: true,
            },
        );
    }
    assert_eq!(
        streamer.retain_l0_collision(target),
        AabbCollisionReadiness::Loading,
        "物理保底槽已满时物理保活 target 应保持 Loading 并维持 ready_mesh 就绪状态"
    );
    assert!(streamer.ready_mesh.contains(&target));
    assert!(streamer.is_l0_collision_retained(target));
    assert!(!streamer.in_flight_mesh.contains_key(&target));

    // 安装构网钩子与门控，随后释放占位并放开构网并发但不调用 poll：
    // 若 edit_block 期间 reconcile_view 抢先向后台派发同版本异步任务，
    // 后台 worker 将触发 gate.on_spawned / on_enter_and_wait，并在放行后造成新版本构网计数变为 2。
    let hook = L0MeshTestHook::new();
    let gate = hook.install_gate(target);
    streamer.set_mesh_test_hook(Arc::clone(&hook));
    for b in phys_blockers {
        streamer.physics_l0_demand.remove(&b);
        streamer.in_flight_mesh.remove(&b);
    }
    streamer.set_in_flight_limits(16, 16);

    // 1. 立即首次编辑 target 触发 active_dirty_l0 新增（coverage_changed = true）：
    // 同步热路径必须独占构建新版本严格 1 次，且不向后台并发派发同版本构网。
    let outcome = streamer.edit_block([16, 28, 16], brick);
    assert_eq!(outcome.modified_voxels, 1);
    assert!(
        streamer.active_dirty_l0.contains(&target),
        "首次编辑后应写入 active_dirty_l0 并触发 coverage_changed"
    );
    assert!(
        !streamer.in_flight_mesh.contains_key(&target),
        "同步编辑已完成新版本构建，严禁并发在后台启动同版本异步构网"
    );
    let shared_after_place = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(
        outcome
            .updated_meshes
            .iter()
            .any(|(lod, g)| *lod == target_lod && Arc::ptr_eq(g, &shared_after_place))
    );
    assert!(Arc::ptr_eq(
        streamer.collider().get(target).unwrap().geometry(),
        &shared_after_place
    ));

    // 放行并显式等待所有曾被 spawn 的后台 worker（含可能被删票的孤儿任务）真正结束，
    // 随后再驱动主状态机收敛，确保新版本构网计数严格为 1。
    gate.release();
    gate.wait_all_sent();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    gate.wait_all_sent();
    assert_eq!(
        gate.spawned_count(),
        0,
        "同步编辑与覆盖变更期间绝不可向后台派发同一新版本的异步构网任务"
    );
    assert_eq!(
        hook.build_count(target),
        1,
        "所有已派发后台任务实际结束后，新版本构网计数必须严格为 1"
    );

    // 2. 再次编辑回原空气块触发 active_dirty_l0 折叠（再次 coverage_changed = true）：
    // 新版本同样必须严格只构建 1 次。
    let outcome_clear = streamer.edit_block([16, 28, 16], VoxelSample::AIR.block);
    assert_eq!(outcome_clear.modified_voxels, 1);
    assert!(!streamer.in_flight_mesh.contains_key(&target));
    gate.wait_all_sent();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    gate.wait_all_sent();
    assert_eq!(gate.spawned_count(), 0);
    assert_eq!(hook.build_count(target), 2);
}

#[test]
fn retained_stale_delivered_cold_edit_and_immediate_foldback_emits_fresh_visual_event() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(16, 0)).with_content(Arc::clone(&content));

    let near_view = view_params_vh(
        [8.0, 12.0, 8.0],
        [0.0, 0.0, -1.0],
        360.0,
        1,
        LodQuality::Low,
        4,
    );
    let far_view = LodViewParams {
        camera_pos: [72.0, 12.0, 8.0],
        ..near_view
    };

    streamer.update_view(near_view);
    let mut ev = wait_idle(&mut streamer);

    // 1. 冻结构网并切远，使非空冷 L0 块进入 stale_delivered（体素已卸、视觉仍在屏等待粗化）。
    streamer.set_in_flight_limits(16, 0);
    streamer.update_view(far_view);
    ev.clear();
    streamer.poll(&mut ev);

    let candidate = streamer
        .stale_delivered
        .iter()
        .copied()
        .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
        .find(|&c| {
            !streamer.chunks.contains_key(&c)
                && streamer.delivered[0].contains_key(&c)
                && streamer
                    .l0_geometries
                    .get(&c)
                    .is_some_and(|s| !s.geometry.is_empty())
        })
        .expect("应存在处于 stale_delivered 的非空冷 L0 块");
    let candidate_lod = LodCoord::l0(candidate);
    let old_geom = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());

    // 2. 物理保活后对该冷块执行冷编辑，随后立刻回折回 near_view 并放开构网。
    assert_eq!(
        streamer.retain_l0_collision(candidate),
        AabbCollisionReadiness::Ready
    );
    let orig = candidate.origin_voxel().unwrap();
    let edit_v = WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16);
    let _ = streamer
        .commit_vdb_edits(&[(edit_v, brick_sample)])
        .unwrap();
    let fresh_geom = Arc::clone(streamer.shared_l0_geometry(candidate).unwrap());
    assert!(!Arc::ptr_eq(&old_geom, &fresh_geom));

    streamer.update_view(near_view);
    streamer.set_in_flight_limits(16, 16);
    let foldback_events = wait_idle(&mut streamer);

    // 3. 核验前端实际收到的视觉事件流：必须收到 candidate 的最新几何事件，绝不可停留在编辑前旧网格。
    let mut last_visual_geom: Option<Arc<SurfaceGeometry>> = None;
    for event in &foldback_events {
        match event {
            WorldEvent::MeshReady { coord, geometry } if *coord == candidate_lod => {
                last_visual_geom = Some(Arc::clone(geometry));
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in &batch.install {
                    if *coord == candidate_lod {
                        last_visual_geom = Some(Arc::clone(geometry));
                    }
                }
            }
            _ => {}
        }
    }
    let emitted = last_visual_geom.expect(
        "物理保活的 stale_delivered 块冷编辑并立即回折后，必须向渲染层发出最新视觉更新事件",
    );
    assert!(
        Arc::ptr_eq(&emitted, &fresh_geom),
        "发出的视觉几何必须与冷编辑后的最新共享几何完全同源，而非旧几何"
    );
    assert!(!Arc::ptr_eq(&emitted, &old_geom));
    assert!(streamer.is_delivered(candidate_lod));
    assert!(streamer.is_idle());
}

#[test]
fn visual_mesh_backpressure_allows_walk_and_raycast_on_demand_l0_without_visual_dispatch() {
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(flat_gen, lod_config(MAX_LOD_LEVEL, 16, 0));
    let walk_target = ChunkCoord::new(0, 0, 0);
    let ray_target = ChunkCoord::new(2, 0, 0);

    // 视觉相机悬停远处，确保 walk_target 与 ray_target 仅由粗视觉节点覆盖。
    streamer.update_view(view_params(
        [240.0, 120.0, 240.0],
        [-1.0, -0.5, -1.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    ));
    let mut ev = wait_idle(&mut streamer);
    assert!(!streamer.is_desired_l0(walk_target));
    assert!(!streamer.is_desired_l0(ray_target));

    // 持续施加视觉 GPU 打包/安装背压（max_mesh == 0），同时制造一笔待派发纯视觉移动队列，
    // 校验纯视觉构网被阻断，而 Walk 与瞄准射线按需 L0 仍在持续背压下正常推进就绪。
    streamer.set_in_flight_limits(16, 0);
    streamer.update_view(view_params(
        [272.0, 20.0, 240.0],
        [-1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    ));
    let desired_under_bp: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    assert!(!streamer.is_desired_l0(walk_target));
    assert!(!streamer.is_desired_l0(ray_target));

    // 1. 持续视觉背压下：Walk 冷地表按需推进就绪。
    let walk_min = [7.4, 3.6, 7.4];
    let walk_max = [8.6, 6.2, 8.6];
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    ev.clear();
    loop {
        let state = streamer.prepare_walk_collision_aabb(walk_min, walk_max);
        streamer.poll(&mut ev);
        if state == AabbCollisionReadiness::Ready {
            break;
        }
        assert_eq!(state, AabbCollisionReadiness::Loading);
        assert!(
            std::time::Instant::now() < deadline,
            "持续视觉背压下 Walk 冷地表不得卡死"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(streamer.collider().contains(walk_target));

    // 2. 持续视觉背压下：12m 瞄准射线对另一处冷地表按需推进就绪并精准命中 y=4.0m。
    let ray_origin = [40.0, 8.0, 8.0];
    let ray_dir = [0.0, -1.0, 0.0];
    let hit = loop {
        let out = streamer.raycast_aim(ray_origin, ray_dir, 12.0);
        streamer.poll(&mut ev);
        if out.readiness == AabbCollisionReadiness::Ready {
            break out.hit.expect("持续视觉背压下瞄准射线就绪后应命中真实地表");
        }
        assert_eq!(out.readiness, AabbCollisionReadiness::Loading);
        assert!(
            std::time::Instant::now() < deadline,
            "持续视觉背压下瞄准射线不得卡死"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    assert!((hit.point_m[1] - 4.0).abs() < 0.1);
    assert!(streamer.collider().contains(ray_target));

    // 3. 验证全程未修改视觉 LodTree，且纯视觉构网确实仍处于背压暂停态（未突破 GPU 视觉背压）。
    let desired_after: Vec<LodCoord> = streamer.lod_tree.desired().iter().copied().collect();
    assert_eq!(desired_after, desired_under_bp);
    assert!(
        ev.iter().all(|e| !matches!(
            e,
            WorldEvent::MeshReady { coord, .. }
                if *coord == LodCoord::l0(walk_target) || *coord == LodCoord::l0(ray_target)
        )),
        "冷地表物理按需构网不得向视觉层发出网格事件"
    );
    assert_eq!(
        streamer.in_flight_lod.len(),
        0,
        "视觉背压 max_mesh=0 下不得派发粗视觉 LOD 构网"
    );
    assert!(
        !streamer.pending_lod.is_empty() || !streamer.ready_mesh.is_empty(),
        "视觉背压期间纯视觉待构网队列应保持受限而非被物理槽突破"
    );
}

#[test]
fn releasing_in_flight_physics_demand_preserves_single_flight_for_next_consumer() {
    let flat_gen = TerrainGenerator::new(TerrainConfig {
        base_height: 8,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let target = ChunkCoord::new(0, 0, 0);
    let orphan = ChunkCoord::new(2, 0, 0);
    let hook = L0MeshTestHook::new();
    let target_gate = hook.install_gate(target);
    let orphan_gate = hook.install_gate(orphan);

    let mut streamer = WorldStreamer::new(flat_gen, lod_config(MAX_LOD_LEVEL, 16, 0));
    streamer.set_mesh_test_hook(Arc::clone(&hook));

    let drive_until = |s: &mut WorldStreamer, pred: &dyn Fn(&WorldStreamer) -> bool| {
        let mut ev = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !pred(s) {
            assert!(
                std::time::Instant::now() < deadline,
                "等待在途构网进入暂停门超时"
            );
            s.poll(&mut ev);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };

    // 1. 射线消费者触发 target 后台构网并停在 L0MeshPauseGate 内。
    let first_ray = streamer.raycast_aim([8.0, 8.0, 8.0], [0.0, -1.0, 0.0], 12.0);
    assert_eq!(first_ray.readiness, AabbCollisionReadiness::Loading);
    drive_until(&mut streamer, &|s| s.in_flight_mesh.contains_key(&target));
    target_gate.wait_entered();
    let orig_ticket = streamer.in_flight_mesh[&target].ticket;
    assert_eq!(hook.build_count(target), 0);

    // 2. 射线移开释放需求：消费者持有归零，但在途单飞票据保留不被撤销。
    streamer.clear_raycast_collision_demand();
    assert!(!streamer.is_l0_collision_retained(target));
    assert!(
        streamer.in_flight_mesh.contains_key(&target),
        "释放消费者需求时不得删除已在后台运行的同输入 in_flight_mesh 票据"
    );

    // 3. 步行消费者以相同输入接手：直接重挂同一在途票据，不另起第二遍构网。
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.4, 3.6, 7.4], [8.6, 6.2, 8.6]),
        AabbCollisionReadiness::Loading
    );
    assert!(streamer.is_l0_collision_retained(target));
    assert_eq!(
        streamer.in_flight_mesh[&target].ticket, orig_ticket,
        "接手同输入任务必须复用原在途票据"
    );

    // 4. 放行暂停门并收敛：严格仅构网一次，且共享槽与碰撞体共用同一 Arc。
    target_gate.release();
    let mut ev = wait_idle(&mut streamer);
    assert_eq!(
        hook.build_count(target),
        1,
        "跨消费者交接同输入任务必须严格仅构建一次"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb([7.4, 3.6, 7.4], [8.6, 6.2, 8.6]),
        AabbCollisionReadiness::Ready
    );
    let shared = Arc::clone(streamer.shared_l0_geometry(target).unwrap());
    assert!(Arc::ptr_eq(
        streamer.collider().get(target).unwrap().geometry(),
        &shared
    ));

    // 5. 孤儿在途任务场景：释放后无人接手，放行后自然收敛回填 LRU，不安装碰撞体且后续复用零二次构网。
    assert_eq!(
        streamer.retain_l0_collision(orphan),
        AabbCollisionReadiness::Loading
    );
    drive_until(&mut streamer, &|s| s.in_flight_mesh.contains_key(&orphan));
    orphan_gate.wait_entered();
    streamer.release_l0_collision(orphan);
    assert!(streamer.in_flight_mesh.contains_key(&orphan));
    orphan_gate.release();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.is_idle());
    assert_eq!(hook.build_count(orphan), 1);
    assert!(!streamer.collider().contains(orphan));
    assert_eq!(
        streamer.retain_l0_collision(orphan),
        AabbCollisionReadiness::Ready,
        "孤儿在途回包顺带入 LRU 后，后续消费者应直接零拷贝复用"
    );
    assert_eq!(hook.build_count(orphan), 1);
}

#[test]
fn orphan_physics_producers_remain_bounded_under_visual_backpressure_and_reattach_single_flight() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let sky_gen = TerrainGenerator::new(TerrainConfig {
        base_height: -64,
        relief: 0.0,
        sea_level: -128,
        caves: false,
        ..TerrainConfig::default()
    });
    let hook = L0MeshTestHook::new();
    let targets = [
        ChunkCoord::new(0, 3, 0),
        ChunkCoord::new(2, 3, 0),
        ChunkCoord::new(4, 3, 0),
        ChunkCoord::new(6, 3, 0),
    ];
    let gates: Vec<_> = targets.iter().map(|&c| hook.install_gate(c)).collect();

    let mut streamer = WorldStreamer::new(sky_gen, StreamerConfig::default()).with_content(content);
    streamer.set_mesh_test_hook(Arc::clone(&hook));

    // 四个互不重叠的独立砖块，其 26 邻域均为纯空气，数据闭包立即可构网。
    let mut edits = Vec::new();
    for &cc in &targets {
        let o = cc.origin_voxel().unwrap();
        edits.push((
            WorldVoxel::new(o[0] + 16, o[1] + 16, o[2] + 16),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        ));
    }
    let _ = streamer.commit_vdb_edits(&edits).unwrap();

    // 持续视觉背压（max_mesh == 0），验证孤儿在途物理生产者不提前返还配额，在途数严格 <= 2。
    streamer.set_in_flight_limits(16, 0);

    let aim_at = |s: &mut WorldStreamer, cc: ChunkCoord| -> AimRaycastOutcome {
        let cx = cc.x as f32 * crate::collision::CHUNK_SIZE_METERS + 8.25;
        let cy = cc.y as f32 * crate::collision::CHUNK_SIZE_METERS + 11.0;
        let cz = cc.z as f32 * crate::collision::CHUNK_SIZE_METERS + 8.25;
        s.raycast_aim([cx, cy, cz], [0.0, -1.0, 0.0], 12.0)
    };

    // 1. 瞄准 t0 与 t1 并逐一移开成孤儿：两者占满 MIN_PHYSICS_MESH_IN_FLIGHT = 2。
    assert_eq!(
        aim_at(&mut streamer, targets[0]).readiness,
        AabbCollisionReadiness::Loading
    );
    gates[0].wait_entered();
    let t0_ticket = streamer.in_flight_mesh[&targets[0]].ticket;
    streamer.clear_raycast_collision_demand();
    assert!(!streamer.is_l0_collision_retained(targets[0]));
    assert!(streamer.in_flight_mesh.contains_key(&targets[0]));

    assert_eq!(
        aim_at(&mut streamer, targets[1]).readiness,
        AabbCollisionReadiness::Loading
    );
    // 兼容 RAYON_NUM_THREADS=1：t0 已占住唯一工作线程时，仅断言 t1 已同步派发并登记在途票据，
    // 不等待第二个工作线程实际进入门控（多线程下 gates[1] 仍会拦住 t1 直到统一放行）。
    assert_eq!(gates[1].spawned_count(), 1);
    assert!(streamer.in_flight_mesh.contains_key(&targets[1]));
    streamer.clear_raycast_collision_demand();
    assert!(!streamer.is_l0_collision_retained(targets[1]));
    assert_eq!(streamer.in_flight_mesh.len(), 2);

    // 2. 持续切换瞄准 t2、t3：由于孤儿 t0/t1 仍在后台运行，不得越界继续派发。
    assert_eq!(
        aim_at(&mut streamer, targets[2]).readiness,
        AabbCollisionReadiness::Loading
    );
    streamer.clear_raycast_collision_demand();
    assert_eq!(
        aim_at(&mut streamer, targets[3]).readiness,
        AabbCollisionReadiness::Loading
    );
    assert_eq!(
        streamer.in_flight_mesh.len(),
        2,
        "孤儿在途物理任务未回包前绝不得返还保底配额导致无界派发"
    );
    assert_eq!(gates[2].spawned_count(), 0);
    assert_eq!(gates[3].spawned_count(), 0);
    assert!(!streamer.in_flight_mesh.contains_key(&targets[2]));
    assert!(!streamer.in_flight_mesh.contains_key(&targets[3]));
    assert!(streamer.ready_mesh.contains(&targets[3]));

    // 3. 步行重挂同目标 t0：复用原在途票据且仍不增派。
    let t0_min = [7.4, 55.5, 7.4];
    let t0_max = [8.6, 57.5, 8.6];
    assert_eq!(
        streamer.prepare_walk_collision_aabb(t0_min, t0_max),
        AabbCollisionReadiness::Loading
    );
    assert_eq!(streamer.in_flight_mesh[&targets[0]].ticket, t0_ticket);
    assert_eq!(streamer.in_flight_mesh.len(), 2);

    // 4. 放行全部暂停门并在持续 max_mesh == 0 下收敛：t0 仅构建一次、t1 孤儿干净收敛、t3 随后获槽就绪。
    for g in &gates {
        g.release();
    }
    let mut ev = Vec::new();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !streamer.is_idle() {
        assert!(
            std::time::Instant::now() < deadline,
            "持续 max_mesh == 0 下放行后最终应全部收敛"
        );
        streamer.poll(&mut ev);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    assert_eq!(
        hook.build_count(targets[0]),
        1,
        "同目标重挂必须严格只构建一次"
    );
    assert_eq!(hook.build_count(targets[1]), 1);
    assert_eq!(
        hook.build_count(targets[2]),
        0,
        "未派发且已放弃的 t2 不得浪费构建"
    );
    assert_eq!(
        hook.build_count(targets[3]),
        1,
        "释放槽位后仍活跃的 t3 必须获槽收敛"
    );
    assert_eq!(
        streamer.prepare_walk_collision_aabb(t0_min, t0_max),
        AabbCollisionReadiness::Ready
    );
    let t3_hit = aim_at(&mut streamer, targets[3]);
    assert_eq!(t3_hit.readiness, AabbCollisionReadiness::Ready);
    assert!(t3_hit.hit.is_some());
    assert!(!streamer.collider().contains(targets[1]));
}
