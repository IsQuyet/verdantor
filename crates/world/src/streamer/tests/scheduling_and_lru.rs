use super::{
    super::{delivery_key::DeliveredNode, scheduling::InFlightL0Mesh, *},
    fixtures::{
        TempWorldDir, brick_id, create_persisted_streamer, lod_config, m1_config, view_params,
        view_params_vh, wait_idle,
    },
};
use crate::{
    content::ContentRegistry,
    lighting::ChunkLightSummary,
    lod::{LodCoord, MAX_LOD_LEVEL},
    lod_tree::{LodQuality, LodTree, LodViewParams},
    mesh_cache::L0GeometryStamp,
    storage::WorldStorage,
    worldgen::{TerrainConfig, TerrainGenerator},
};
use mesher::SurfaceGeometry;
use std::{collections::HashMap, collections::HashSet, sync::Arc, time::Duration};
use voxel::{ChunkCoord, ChunkData, LocalPos, RegionSummary, VoxelSample, WorldVoxel};

#[test]
fn thread_budget_scales_without_oversubscription_across_topologies() {
    for &cpus in &[1_usize, 2, 4, 6, 8, 12, 16, 24, 32, 64] {
        let b = compute_thread_budget(cpus);
        assert!(b.bevy_io >= 1 && b.bevy_io <= 2);
        assert!(b.bevy_async_compute >= 1 && b.bevy_async_compute <= 3);
        assert!(b.bevy_compute >= 1 && b.bevy_compute <= 8);
        assert!(b.world_workers >= 1 && b.world_workers <= MAX_WORLD_WORKER_THREADS);
        if cpus >= 6 {
            let active_cpu_threads = 2 + b.bevy_async_compute + b.bevy_compute + b.world_workers;
            assert!(
                active_cpu_threads <= cpus,
                "cpus={cpus} 时活跃计算线程({active_cpu_threads})不得超额订阅"
            );
        }
    }
    assert_eq!(
        resolve_worker_threads(None, 16),
        compute_thread_budget(16).world_workers
    );
    assert_eq!(resolve_worker_threads(Some("6"), 16), 6);
    assert_eq!(
        resolve_worker_threads(Some("0"), 16),
        compute_thread_budget(16).world_workers
    );
}

#[test]
fn incremental_reconcile_ignores_360_rotation_and_matches_full_desired_on_move() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 16, 2));
    let mut view = view_params(
        [8.0, 15.5, 8.0],
        [0.0, 0.0, -1.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    );
    streamer.update_view(view);
    let mut live = HashSet::new();
    let mut ev = Vec::new();
    while !streamer.is_idle() {
        ev.clear();
        streamer.poll(&mut ev);
        for event in ev.drain(..) {
            match event {
                WorldEvent::MeshReady { coord, .. } => {
                    live.insert(coord);
                }
                WorldEvent::MeshUnloaded(coord) => {
                    assert!(live.remove(&coord));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, _) in batch.install {
                        live.insert(coord);
                    }
                    for coord in batch.unload {
                        assert!(live.remove(&coord));
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
        if !streamer.is_idle() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    let apply_ev = |live: &mut HashSet<LodCoord>, events: &mut Vec<WorldEvent>| {
        for event in events.drain(..) {
            match event {
                WorldEvent::MeshReady { coord, .. } => {
                    live.insert(coord);
                }
                WorldEvent::MeshUnloaded(coord) => {
                    assert!(live.remove(&coord));
                }
                WorldEvent::MeshSwap(batch) => {
                    for (coord, _) in batch.install {
                        live.insert(coord);
                    }
                    for coord in batch.unload {
                        assert!(live.remove(&coord));
                    }
                }
                WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
            }
        }
    };

    // 全向模式（camera_forward = 0）下，绕原点变 up 不触发重调度；
    // 切换为有向视锥后原地 90°/180°/360° 转动朝向应正确按新视锥增量收敛且与冷启动一致。
    let mut omni_view = view_params(
        [8.0, 15.5, 8.0],
        [0.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    );
    streamer.update_view(omni_view);
    ev = wait_idle(&mut streamer);
    apply_ev(&mut live, &mut ev);
    assert_eq!(live, *streamer.scheduling.lod_tree().desired());

    omni_view.camera_up = [0.0, 1.0, 0.0];
    streamer.update_view(omni_view);
    assert!(streamer.is_idle());

    view.camera_forward = [0.0, 0.0, -1.0];
    streamer.update_view(view);
    ev = wait_idle(&mut streamer);
    apply_ev(&mut live, &mut ev);
    assert_eq!(live, *streamer.scheduling.lod_tree().desired());

    for fwd in [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ] {
        view.camera_forward = fwd;
        streamer.update_view(view);
        while !streamer.is_idle() {
            ev.clear();
            streamer.poll(&mut ev);
            apply_ev(&mut live, &mut ev);
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(live, *streamer.scheduling.lod_tree().desired());
    }

    // 连续位移增量协调，完成后已交付集合与 loaded L0 严格一致。
    for pos in [[32.0, 15.5, -24.0], [72.0, 22.0, -64.0], [16.0, 15.5, 8.0]] {
        view.camera_pos = pos;
        streamer.update_view(view);
        while !streamer.is_idle() {
            ev.clear();
            streamer.poll(&mut ev);
            for event in ev.drain(..) {
                match event {
                    WorldEvent::MeshReady { coord, .. } => {
                        live.insert(coord);
                    }
                    WorldEvent::MeshUnloaded(coord) => {
                        assert!(live.remove(&coord));
                    }
                    WorldEvent::MeshSwap(batch) => {
                        for (coord, _) in batch.install {
                            live.insert(coord);
                        }
                        for coord in batch.unload {
                            assert!(live.remove(&coord));
                        }
                    }
                    WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
                }
            }
            if !streamer.is_idle() {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        assert_eq!(live, *streamer.scheduling.lod_tree().desired());
        let expected_resident_l0: HashSet<ChunkCoord> = streamer
            .scheduling
            .lod_tree()
            .desired_l0()
            .iter()
            .copied()
            .filter(|&c| !streamer.is_l0_pruned_visual(c))
            .collect();
        assert_eq!(
            streamer.chunks().keys().copied().collect::<HashSet<_>>(),
            expected_resident_l0
        );
        for (&pruned, node) in streamer.delivery.delivered_bucket(0) {
            if node.key.is_l0_pruned() {
                assert!(
                    streamer.is_l0_deep_interior_pruned(pruned),
                    "深腹剪枝交付节点 {pruned:?} 必须确属深腹剪枝"
                );
            }
        }
        assert!(streamer.delivery.staged_is_empty());
        assert!(streamer.delivery.stale_is_empty());
    }
}

#[test]
fn interactive_poll_respects_time_budget_and_emits_initial_light_tiles() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
    for i in 0..20_i64 {
        let coord = ChunkCoord::new(i, 4, 0);
        let air = Arc::new(ChunkData::uniform(voxel::VoxelSample::AIR));
        let summary = ChunkLightSummary::extract(&air, &content);
        streamer.insert_chunk(coord, air);
        if streamer.lighting.upsert_summary(coord, summary) {
            streamer.lighting.push_pending_dirty(coord);
        }
    }
    assert_eq!(streamer.lighting.pending_dirty_len(), 20);
    assert_eq!(streamer.lighting.light().unpushed_tile_count(), 20);

    // 传入 0ns 墙钟预算：严格保证至少推进 1 微批（2 颗种子），且停止后剩余种子留待下帧。
    let mut ev = Vec::new();
    streamer.poll_with_budget(&mut ev, Some(Duration::ZERO));
    assert_eq!(
        streamer.lighting.pending_dirty_len(),
        20 - LIGHT_MICRO_BATCH_SEEDS
    );
    assert!(streamer.lighting.light().unpushed_tile_count() <= 20 - LIGHT_MICRO_BATCH_SEEDS);
    assert!(
        ev.iter()
            .filter(|e| matches!(e, WorldEvent::LightUpdated(_)))
            .count()
            >= LIGHT_MICRO_BATCH_SEEDS
    );
    assert!(!streamer.is_idle());

    // wait_until_idle 必须全量排空并清零待推送光照切片计数。
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.lighting.pending_dirty_is_empty());
    assert!(!streamer.lighting.light().has_unpushed_tiles());
    assert!(streamer.is_idle());
}

#[test]
fn decoupled_mesh_runs_without_waiting_for_light_and_uniform_empty_short_circuits() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
    let origin = ChunkCoord::new(0, 8, 0);
    streamer.set_in_flight_limits(8, 0);
    streamer.update_focus(origin, 0);
    streamer.clear_pending_gen();
    streamer.scheduling.in_flight_gen_clear_for_test();

    let air = Arc::new(ChunkData::uniform(voxel::VoxelSample::AIR));
    let summary = ChunkLightSummary::extract(&air, &content);
    streamer.insert_chunk(origin, air);
    assert!(streamer.lighting.upsert_summary(origin, summary));
    streamer.lighting.push_pending_dirty(origin);
    streamer.schedule_l0_mesh(origin, false);

    // 光照与几何已解耦：未算光时即可直接进入 ready_mesh，且全均匀空气块主线程 O(1) 短路不进 Rayon。
    assert!(streamer.scheduling.ready_mesh_contains(origin));
    streamer.set_in_flight_limits(8, 8);
    let mut ev = Vec::new();
    streamer.poll(&mut ev);
    assert!(
        streamer.scheduling.in_flight_mesh_is_empty(),
        "全均匀空块不得派发到 Rayon 线程池"
    );
    assert!(streamer.is_delivered(LodCoord::l0(origin)));
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::MeshReady { coord, geometry } if *coord == LodCoord::l0(origin) && geometry.is_empty()))
    );
}

#[test]
fn dirty_neighbor_during_in_flight_mesh_requeues_instead_of_dropping() {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(8, 0)).with_content(Arc::clone(&content));
    let origin = ChunkCoord::new(0, 0, 0);
    streamer.update_focus(origin, 0);
    streamer.clear_pending_gen();
    streamer.scheduling.in_flight_gen_clear_for_test();
    streamer.cancel_l0_mesh(origin);

    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                let nb = ChunkCoord::new(dx, dy, dz);
                let chunk = Arc::new(generator.generate_chunk(nb));
                if nb == origin {
                    let summary = ChunkLightSummary::extract(&chunk, &content);
                    streamer.insert_chunk(nb, chunk);
                    let _ = streamer.lighting.upsert_summary(nb, summary);
                    let _ = streamer.lighting.light_mut().relight_dirty(&[nb]);
                } else {
                    streamer.residency.insert_supply_for_test(nb, chunk);
                }
            }
        }
    }

    // 模拟 origin 正在后台构网（携带旧输入版本），期间输入版本推进。
    let old_rev = streamer.surface_input_rev(origin);
    streamer.scheduling.insert_in_flight_mesh(
        origin,
        InFlightL0Mesh {
            ticket: 42,
            key: DeliveryKey::L0Full { input_rev: old_rev },
            physics_producer: false,
        },
    );
    streamer.bump_surface_input_revs([origin]);

    // 过期构建完成包到达时必须由统一输入印记自动识别失效：丢弃旧几何并重新排入 ready_mesh。
    streamer.handle_done(WorkerDone::Mesh {
        coord: origin,
        ticket: 42,
        key: DeliveryKey::L0Full { input_rev: old_rev },
        geometry: None,
    });
    assert!(
        !streamer.delivery.staged_contains(LodCoord::l0(origin)),
        "过期印记的在途构网结果不得暂存或交付给渲染层"
    );
    assert!(streamer.scheduling.ready_mesh_contains(origin));
}

#[test]
fn boundary_pacing_reuses_mesh_lru_with_zero_inflation_and_invalidates_on_edit() {
    let content = ContentRegistry::builtin_core_arc();
    let stone = content.block_id_by_name("core:stone").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(1, 0)).with_content(Arc::clone(&content));
    let make_view =
        |x: f32| view_params([x, 12.0, 8.0], [0.0, 0.0, -1.0], 1, LodQuality::Medium, 2);

    let mut ev = Vec::new();
    streamer.update_view(make_view(8.0));
    streamer.wait_until_idle(&mut ev);
    let baseline_l0 = streamer.delivery.delivered_bucket(0).clone();
    let baseline_l1 = streamer.delivery.delivered_bucket(1).clone();
    let mut live_arcs: HashMap<LodCoord, Arc<SurfaceGeometry>> = HashMap::new();
    for e in ev.drain(..) {
        match e {
            WorldEvent::MeshReady { coord, geometry } => {
                live_arcs.insert(coord, geometry);
            }
            WorldEvent::MeshUnloaded(coord) => {
                live_arcs.remove(&coord);
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in batch.install {
                    live_arcs.insert(coord, geometry);
                }
                for coord in batch.unload {
                    live_arcs.remove(&coord);
                }
            }
            WorldEvent::LightUpdated(_) | WorldEvent::LightUnloaded(_) => {}
        }
    }
    let baseline_arcs = live_arcs.clone();

    // 向 +X 走出 24m 使边缘 L0 合并为 L1，再退回原点：应直接命中 MeshLruCache 并复现原 Arc（0 膨胀）。
    streamer.update_view(make_view(32.0));
    streamer.wait_until_idle(&mut ev);
    ev.clear();
    let hits_before_return = streamer.scheduling.mesh_cache().hits();
    streamer.update_view(make_view(8.0));
    streamer.wait_until_idle(&mut ev);

    assert_eq!(
        streamer.delivery.delivered_bucket(0),
        &baseline_l0,
        "返回原点后 L0 不得膨胀"
    );
    assert_eq!(
        streamer.delivery.delivered_bucket(1),
        &baseline_l1,
        "返回原点后 L1 不得膨胀"
    );
    assert!(
        streamer.scheduling.mesh_cache().hits() > hits_before_return,
        "边界折返必须命中 CPU MeshLruCache"
    );
    let mut ptr_reused = 0_usize;
    for e in ev.drain(..) {
        match e {
            WorldEvent::MeshReady { coord, geometry } => {
                if let Some(orig) = baseline_arcs.get(&coord)
                    && !orig.is_empty()
                    && Arc::ptr_eq(orig, &geometry)
                {
                    ptr_reused += 1;
                }
            }
            WorldEvent::MeshSwap(batch) => {
                for (coord, geometry) in batch.install {
                    if let Some(orig) = baseline_arcs.get(&coord)
                        && !orig.is_empty()
                        && Arc::ptr_eq(orig, &geometry)
                    {
                        ptr_reused += 1;
                    }
                }
            }
            _ => {}
        }
    }
    assert!(
        ptr_reused > 0,
        "折返恢复的网格必须复用原 Arc<SurfaceGeometry> 以触发客户端 GPU 零上传恢复"
    );

    // 编辑原点区块后，缓存必须精确失效；走远再返回不得复现旧网格。
    let edit_coord = ChunkCoord::new(0, 0, 0);
    let pre_edit_arc = baseline_arcs
        .get(&LodCoord::l0(edit_coord))
        .cloned()
        .expect("原点 L0 应已交付");
    let edit_out = streamer.edit_block([4, 16, 4], stone);
    assert_eq!(edit_out.modified_voxels, 1);
    let expected_stamp = streamer.authoritative_complete_stamp(edit_coord).unwrap();
    assert!(
        streamer
            .scheduling
            .mesh_cache_mut()
            .get_l0(edit_coord, expected_stamp)
            .is_none(),
        "编辑后受影响 L0 的缓存条目必须立刻失效"
    );
    let mut edit_ev = Vec::new();
    streamer.poll(&mut edit_ev);
    let post_edit_arc = edit_ev
        .iter()
        .find_map(|ev| match ev {
            WorldEvent::MeshReady { coord, geometry } if *coord == LodCoord::l0(edit_coord) => {
                Some(Arc::clone(geometry))
            }
            WorldEvent::MeshSwap(b) => b
                .install
                .iter()
                .find(|(c, _)| *c == LodCoord::l0(edit_coord))
                .map(|(_, g)| Arc::clone(g)),
            _ => None,
        })
        .expect("编辑后原点 L0 应经 poll() 交付新几何");
    assert!(!Arc::ptr_eq(&pre_edit_arc, &post_edit_arc));
}

#[test]
fn shutdown_discard_stops_storage_writer_before_waiting_for_in_flight_tasks() {
    let dir = TempWorldDir::new("streamer_discard");

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let (storage, mut streamer) = create_persisted_streamer(dir.path(), generator, m1_config(8, 0));
    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let _ = wait_idle(&mut streamer);

    let stone = ContentRegistry::builtin_core()
        .block_id_by_name("core:stone")
        .unwrap();
    let held_done_tx = streamer.done_tx.clone();
    let out = streamer.edit_block([4, 16, 4], stone);
    assert_eq!(out.modified_voxels, 1);

    let handle = std::thread::spawn(move || streamer.shutdown_discard());

    // While `held_done_tx` keeps `teardown_channels_and_take_storage()` waiting on
    // in-flight Rayon tasks, `shutdown_discard` must have already stopped the storage
    // writer and discarded pending dirty chunks.
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    let mut writer_stopped = false;
    while std::time::Instant::now() < deadline {
        if storage
            .save_checkpoint_blocking(crate::storage::SaveCheckpoint {
                chunks: Vec::new(),
                meta: storage.meta(),
                player: None,
            })
            .is_err_and(|e| e.to_string().contains("closed"))
        {
            writer_stopped = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        writer_stopped,
        "storage writer must stop before in-flight tasks drain"
    );
    assert!(
        !handle.is_finished(),
        "shutdown_discard should still be waiting on held_done_tx"
    );

    drop(held_done_tx);
    handle.join().unwrap();
    drop(storage);

    let reopened = WorldStorage::open_existing(dir.path()).unwrap();
    assert_eq!(reopened.saved_chunk_count(), 0);
    reopened.flush_and_shutdown().unwrap();
}

#[test]
fn cold_chunk_eviction_releases_resident_payload_and_reloads_from_redb() {
    let dir = TempWorldDir::new("cold_evict");

    let generator = TerrainGenerator::new(TerrainConfig::default());
    let (storage, mut streamer) =
        create_persisted_streamer(dir.path(), generator, lod_config(2, 32, 0));

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    let mut ev = wait_idle(&mut streamer);

    let brick = brick_id();
    let hit = streamer
        .collider()
        .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
        .unwrap();
    let target = hit.place_voxel;
    let target_cc = ChunkCoord::from_world_voxel(target[0], target[1], target[2]);
    let target_lp = LocalPos::from_world_voxel(target[0], target[1], target[2]);
    assert_eq!(streamer.edit_block(target, brick).modified_voxels, 1);
    assert!(streamer.residency.lod_overlay().cached_chunk_count() > 0);

    // 刷盘确认落盘，随后移出 L0 范围并触发远景 L1/L2 构网，验证冷块载荷从热内存彻底释放。
    streamer.flush_storage().unwrap();
    assert_eq!(streamer.pending_dirty_chunks(), 0);
    streamer.update_focus(ChunkCoord::new(10, 0, 0), 1);
    streamer.wait_until_idle(&mut ev);

    assert!(streamer.chunk(target_cc).is_none());
    assert_eq!(streamer.pending_dirty_chunks(), 0);
    assert_eq!(
        streamer.residency.lod_overlay().cached_chunk_count(),
        0,
        "已落盘且卸载的冷块载荷必须从 LodOverlay 缓存释放"
    );
    assert!(storage.saved_chunk_coords().contains(&target_cc));

    // 再移远使所有 L0 与之无关后返回原焦点，确认从 world.redb 无损重载。
    streamer.update_focus(ChunkCoord::new(80, 0, 0), 1);
    streamer.wait_until_idle(&mut ev);
    assert_eq!(streamer.residency.lod_overlay().cached_chunk_count(), 0);

    streamer.update_focus(ChunkCoord::new(0, 0, 0), 1);
    streamer.wait_until_idle(&mut ev);
    let reloaded = streamer.chunk(target_cc).expect("返回原区域应从 redb 重载");
    assert_eq!(reloaded.get(target_lp.index()).block, brick);
}

#[test]
fn streamer_o1_sky_island_at_4000m_and_deep_mine_at_minus_1000m() {
    let brick = brick_id();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());

    // 1. 浮空岛 y = +4,000m (cy = 250): 垂直根栈不得向 0m 地表膨胀，且可直接就地建造并生成碰撞体。
    let sky_view = view_params(
        [8.0, 4_000.0, 8.0],
        [0.0, -1.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(sky_view);
    let mut ev = wait_idle(&mut streamer);
    let (sky_ry_min, sky_ry_max) = streamer.scheduling.lod_tree().root_y_span().unwrap();
    assert!(
        sky_ry_max - sky_ry_min < 2,
        "+4000m 浮空岛垂直根栈应仅 1-2 层，实得 {sky_ry_min}..={sky_ry_max}"
    );
    let sky_chunk = ChunkCoord::new(0, 250, 0);
    let sky_origin = sky_chunk.origin_voxel().unwrap();
    let sky_edit = streamer.edit_block(
        [sky_origin[0] + 4, sky_origin[1] + 4, sky_origin[2] + 4],
        brick,
    );
    assert_eq!(sky_edit.modified_voxels, 1);
    assert!(streamer.collider().contains(sky_chunk));

    // 2. 深地矿洞 y = -1,000m (cy = -63): 同样可直接就地建造/挖掘并保持紧凑垂直根栈。
    let deep_view = LodViewParams {
        camera_pos: [8.0, -1_000.0, 8.0],
        root_radius: 2,
        ..sky_view
    };
    ev.clear();
    streamer.update_view(deep_view);
    streamer.wait_until_idle(&mut ev);
    let (deep_ry_min, deep_ry_max) = streamer.scheduling.lod_tree().root_y_span().unwrap();
    assert!(
        deep_ry_max - deep_ry_min < 2,
        "-1000m 深地垂直根栈应仅 1-2 层，实得 {deep_ry_min}..={deep_ry_max}"
    );
    let deep_chunk = ChunkCoord::new(0, -63, 0);
    let deep_origin = deep_chunk.origin_voxel().unwrap();
    let deep_edit = streamer.edit_block(
        [deep_origin[0] + 4, deep_origin[1] + 4, deep_origin[2] + 4],
        brick,
    );
    assert_eq!(deep_edit.modified_voxels, 1);
    assert!(streamer.collider().contains(deep_chunk));
}

#[test]
fn query_box_summary_matches_between_hot_and_cold_on_flat_rock_and_i64_max() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 3,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, m1_config(4, 0));
    let expected_rock =
        RegionSummary::from_uniform(generator.rock_sample(), streamer.vdb().emissive_rules());

    // 1. 全冷态查询跨块 2 格饱和岩：不得因保守 classify_region 误报 Mixed 或 FLUID_ACTIVE。
    let cold_summary = streamer.query_box_summary([31, -1, 0], [2, 1, 1]);
    assert_eq!(
        cold_summary, expected_rock,
        "全冷态跨块 2 格饱和岩必须精确返回均匀实心岩且无 FLUID_ACTIVE 误报"
    );

    // 2. 半热半冷态（仅左块热加载）：摘要必须与全冷态完全一致。
    let c0 = ChunkCoord::new(0, -1, 0);
    let c1 = ChunkCoord::new(1, -1, 0);
    streamer.insert_chunk(c0, Arc::new(generator.generate_chunk(c0)));
    assert_eq!(
        streamer.query_box_summary([31, -1, 0], [2, 1, 1]),
        expected_rock,
        "半热半冷态跨块摘要必须与全冷态完全一致"
    );

    // 3. 全热态：摘要必须与冷态/半热态逐位一致。
    streamer.insert_chunk(c1, Arc::new(generator.generate_chunk(c1)));
    assert_eq!(
        streamer.query_box_summary([31, -1, 0], [2, 1, 1]),
        expected_rock
    );

    // 4. i64::MAX 边界冷盒读不得发生 origin + 32 整数溢出。
    let mut buf = Vec::new();
    assert!(streamer.read_voxel_box([i64::MAX, 0, 0], [1, 1, 1], &mut buf));
    assert_eq!(buf.len(), 1);
    assert_eq!(buf[0], generator.sample_l0_voxel(i64::MAX, 0, 0));

    assert!(streamer.read_voxel_box([i64::MAX, 0, 0], [2, 1, 1], &mut buf));
    assert_eq!(buf.len(), 2);
    assert_eq!(buf[0], generator.sample_l0_voxel(i64::MAX, 0, 0));
    assert_eq!(buf[1], VoxelSample::AIR);
}

#[test]
fn reopen_folding_matches_runtime_for_boundary_band_uniform_rock_chunk() {
    let dir = TempWorldDir::new("reopen_fold_rock");

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 3,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let cc = ChunkCoord::new(0, -1, 0);
    // 前置核实：该块因含 Halo/normalizer 保守边界不被 classify_chunk_uniform 命中，但实生成整块为均匀岩。
    assert!(generator.classify_chunk_uniform(cc).is_none());
    assert_eq!(
        generator.generate_chunk(cc).uniform_value(),
        Some(generator.rock_sample())
    );

    let (_storage, mut streamer) =
        create_persisted_streamer(dir.path(), generator, lod_config(2, 8, 0));
    let brick = brick_id();
    let (_, undo) = streamer
        .commit_vdb_edits(&[(
            WorldVoxel::new(4, -4, 4),
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();
    assert!(streamer.has_active_dirty_in_node(LodCoord::l0(cc)));
    streamer.apply_vdb_undo(undo).unwrap();
    assert!(
        !streamer.has_active_dirty_in_node(LodCoord::l0(cc)),
        "运行时撤销回均匀基线岩块后必须折叠"
    );
    streamer.shutdown().unwrap();

    // 重开世界（零视觉加载）：必须与运行时保持一致折叠，不得重新污染远景覆盖。
    let reopened_storage = Arc::new(WorldStorage::open_existing(dir.path()).unwrap());
    assert!(reopened_storage.saved_chunk_coords().contains(&cc));
    let reopened = WorldStreamer::with_storage(generator, lod_config(2, 8, 0), reopened_storage);
    assert!(reopened.has_persisted_dirty(cc));
    assert!(
        !reopened.has_active_dirty_in_node(LodCoord::l0(cc))
            && !reopened.has_active_dirty_in_node(LodCoord::l0(cc).parent()),
        "重开世界对边界带均匀基线块必须与运行时一致折叠"
    );
    reopened.shutdown().unwrap();
}

#[test]
fn undo_triggered_cut_shrink_does_not_cache_stale_l0_mesh_in_lru() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 41,
        base_height: -64,
        relief: 0.0,
        sea_level: -64,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, m1_config(4, 1));
    let brick = brick_id();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };

    // 1. 视角置于 [8, 4167, 8]（max_lod=1, root_radius=2, 45° / 720p Medium，距 L1 盒 39m），
    // 纯空天写入 [16, 8208, 16] 处 1 块砖并收敛：脏覆盖细化至 L0 并交付砖块网格与碰撞体。
    let far_view = LodViewParams {
        camera_pos: [8.0, 4167.0, 8.0],
        camera_forward: [0.0, -1.0, 0.0],
        fov_y_rad: crate::DEFAULT_FOV_Y_RAD,
        viewport_height_px: crate::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 2,
        ..LodViewParams::default()
    };
    streamer.update_view(far_view);
    let mut ev = wait_idle(&mut streamer);

    let target_v = WorldVoxel::new(16, 8208, 16);
    let target_cc = ChunkCoord::from_world_voxel(16, 8208, 16);
    assert_eq!(target_cc, ChunkCoord::new(0, 256, 0));
    let (_, undo) = streamer
        .commit_vdb_edits(&[(target_v, brick_sample)])
        .unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        streamer
            .delivery
            .delivered_bucket(0)
            .contains_key(&target_cc),
        "脏块覆盖应在 39m 处细化并交付 L0"
    );
    assert!(
        streamer
            .shared_l0_geometry(target_cc)
            .is_some_and(|g| !g.is_empty()),
        "写砖后目标 L0 必须包含非空渲染网格"
    );
    assert!(
        streamer.collider().get(target_cc).is_some(),
        "写砖后目标 L0 必须具备有效碰撞体"
    );

    // 2. 原地撤销并收敛：折叠触发 Cut 收缩，退出 L0 的旧砖块几何绝不可回流至 mesh_cache LRU。
    streamer.apply_vdb_undo(undo).unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        !streamer
            .delivery
            .delivered_bucket(0)
            .contains_key(&target_cc),
        "原地撤销折叠后 Cut 应收缩并卸载目标 L0"
    );
    assert!(
        !streamer.scheduling.mesh_cache().contains_l0(target_cc),
        "撤销触发 Cut 收缩时旧砖块 L0 几何绝不能写回 mesh_cache LRU"
    );
    assert!(
        streamer.collider().get(target_cc).is_none(),
        "卸载后碰撞体必须已同步清空"
    );

    // 3. 靠近至 [8, 4104, 8]：移除相机强制 L0 球后纯空高空应保持零多余 L0 块；
    //    再在同父 L1 兄弟块 (1, 256, 0) 放砖将 target_cc 重新拉回 L0 切面，验证绝不从 LRU 复活旧砖网格或碰撞体。
    let near_view = LodViewParams {
        camera_pos: [8.0, 4104.0, 8.0],
        ..far_view
    };
    streamer.update_view(near_view);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        !streamer
            .delivery
            .delivered_bucket(0)
            .contains_key(&target_cc),
        "移除相机强制 L0 球后，纯空高空靠近至 [8, 4104, 8] 不应强拆多余 L0 块"
    );
    let sibling_v = WorldVoxel::new(32 + 16, 8208, 16);
    let _ = streamer
        .commit_vdb_edits(&[(sibling_v, brick_sample)])
        .unwrap();
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        streamer
            .delivery
            .delivered_bucket(0)
            .contains_key(&target_cc),
        "同父 L1 兄弟块放砖后目标块应重新进入 L0 交付集合"
    );
    assert!(
        streamer
            .shared_l0_geometry(target_cc)
            .is_some_and(|g| g.is_empty()),
        "靠近撤销区域后绝不可复活旧砖块渲染网格"
    );
    assert!(
        !ev.iter().any(|e| matches!(
            e,
            WorldEvent::MeshReady { coord, geometry, .. }
                if *coord == LodCoord::l0(target_cc) && !geometry.is_empty()
        )),
        "靠近撤销区域后事件流中不得出现非空旧砖块 MeshReady"
    );
    assert!(
        streamer.collider().get(target_cc).is_none(),
        "靠近撤销区域后绝不可复活旧砖块碰撞体"
    );
    let ray_hit = streamer
        .collider()
        .raycast([8.25, 4106.0, 8.25], [0.0, -1.0, 0.0], 8.0);
    assert!(ray_hit.is_none(), "撤销位置射线检测必须完全落空");
}

#[test]
fn coarsening_work_makes_progress_under_near_backlog_and_cold_load_stays_nearest_first() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 8, 2));

    // 1. 纯冷加载（无 stale_delivered 粗化滞留）时，LOD 队列必须严格保持由近及远顺序。
    let initial_view = view_params_vh(
        [8.0, 16.0, 8.0],
        [1.0, 0.0, 0.0],
        720.0,
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        3,
    );
    streamer.set_in_flight_limits(0, 0);
    streamer.reconcile_view_inner(initial_view, false, false);
    assert_eq!(streamer.scheduling.pending_lod().coarsen_len(), 0);
    let mut cold_probe = streamer.scheduling.pending_lod().clone();
    let mut prev_dist2 = -1_i128;
    let mut cold_count = 0_usize;
    while let Some(coord) = cold_probe.pop_fair(false) {
        let d2 = world_distance_sq(streamer.scheduling.focus_chunk(), coord);
        assert!(
            d2 >= prev_dist2,
            "纯冷加载下 LOD 出队必须保持由近及远：{d2} < {prev_dist2}"
        );
        prev_dist2 = d2;
        cold_count += 1;
    }
    assert!(cold_count > 10);

    // 2. 建立稳态在屏切面后大步前移，同时制造近景常规积压与远景粗化滞留。
    streamer.scheduling.clear_pending_lod_for_test();
    let initial_desired: Vec<LodCoord> = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .collect();
    for lod in initial_desired {
        let key = streamer.desired_delivery_key(lod);
        streamer.upsert_delivered(lod, DeliveredNode::new(key, lod.level > 0));
    }
    let moved_view = LodViewParams {
        camera_pos: [320.0, 16.0, 8.0],
        ..initial_view
    };
    streamer.delivery.reset_coarsening_priority_rebuilds();
    streamer.reconcile_view_inner(moved_view, false, false);
    assert_eq!(
        streamer.delivery.coarsening_priority_rebuilds(),
        1,
        "多层级大步前移整批仅允许触发 1 次粗化优先级依赖传播"
    );
    streamer.assert_transition_index_consistent();

    assert!(
        streamer.scheduling.pending_lod().coarsen_len() > 0
            && streamer.scheduling.pending_lod().regular_len() > 0,
        "前移视图必须同时产生远景粗化任务（{}）与近景常规任务（{}）",
        streamer.scheduling.pending_lod().coarsen_len(),
        streamer.scheduling.pending_lod().regular_len()
    );

    // 3. 在存在更近常规积压的有限并发配额下，远景粗化与常规任务均须立即获得推进，绝不被近景积压饿死。
    streamer.set_in_flight_limits(4, 6);
    streamer.scheduling.clear_ready_mesh_for_test();
    streamer.dispatch_pending();
    let in_flight_coarsen = streamer.scheduling.count_in_flight_coarsen();
    let in_flight_regular = streamer.scheduling.in_flight_lod_len() - in_flight_coarsen;
    assert!(
        in_flight_coarsen > 0 && in_flight_regular > 0,
        "存在近景积压时，远景粗化与近景常规任务必须同时取得进展：coarsen={in_flight_coarsen}, regular={in_flight_regular}"
    );
}

#[test]
fn coarsening_transitive_two_hop_spec_dependency_is_promoted_over_near_backlog() {
    use super::super::transition::TransitionAction;
    use crate::lod_tree::TRANSITION_FACE_DIRS;

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 19,
        base_height: 8,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, lod_config(1, 4, 0));
    let content = streamer.generator.content_bounds();

    // 探测真实 2-hop 粗化方格场景：C 粗化，直接邻块 B 失过渡面，二跳邻块 D 仅失 neighbor_faces 位
    // 且表面穿共棱形成 Deliver(C) -> UpdateSpec(B) -> UpdateSpec(D)。
    let mut found = None;
    for vh in [120.0_f32, 160.0, 200.0, 240.0, 280.0] {
        let view1 = view_params_vh(
            [16.0, 4.0, 16.0],
            [1.0, 0.0, 0.0],
            vh,
            1,
            LodQuality::Medium,
            3,
        );
        let mut t1 = crate::lod_tree::LodTree::default();
        let _ = t1.update(view1, content, |_, min_m, max_m| {
            crate::NodeEval::from_class(generator.classify_region(min_m, max_m))
        });
        for dz in [16.0_f32, 24.0, 32.0, 48.0] {
            let view2 = LodViewParams {
                camera_pos: [16.0, 4.0, 16.0 + dz],
                ..view1
            };
            let mut t2 = crate::lod_tree::LodTree::default();
            let _ = t2.update(view2, content, |_, min_m, max_m| {
                crate::NodeEval::from_class(generator.classify_region(min_m, max_m))
            });
            for &c in t2.desired() {
                if c.level != 1 || c.coord.y != 0 || t1.is_desired(c) {
                    continue;
                }
                if !c.children().into_iter().all(|ch| t1.is_desired(ch)) {
                    continue;
                }
                for (_, dir_b) in TRANSITION_FACE_DIRS {
                    if dir_b[1] != 0 {
                        continue;
                    }
                    let Some(bc) = c.coord.offset(dir_b[0], dir_b[1], dir_b[2]) else {
                        continue;
                    };
                    let b = LodCoord::new(1, bc);
                    if !t1.is_desired(b) || !t2.is_desired(b) {
                        continue;
                    }
                    let b_old = t1.transition_spec(b);
                    let b_new = t2.transition_spec(b);
                    if b_old.faces == b_new.faces {
                        continue;
                    }
                    for (_, dir_d) in TRANSITION_FACE_DIRS {
                        if dir_d[1] != 0 {
                            continue;
                        }
                        let Some(dc) = b.coord.offset(dir_d[0], dir_d[1], dir_d[2]) else {
                            continue;
                        };
                        let d = LodCoord::new(1, dc);
                        let manhattan_cd = (d.coord.x - c.coord.x).abs()
                            + (d.coord.y - c.coord.y).abs()
                            + (d.coord.z - c.coord.z).abs();
                        if manhattan_cd != 2 || !t1.is_desired(d) || !t2.is_desired(d) {
                            continue;
                        }
                        let d_old = t1.transition_spec(d);
                        let d_new = t2.transition_spec(d);
                        if d_old.faces == d_new.faces && d_old != d_new {
                            found = Some((view1, view2, c, b, d));
                            break;
                        }
                    }
                    if found.is_some() {
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        if found.is_some() {
            break;
        }
    }
    let (view1, view2, c, b, d) = found
        .expect("平地 L1 切面应存在 C 粗化、B 失过渡面、D 仅失 neighbor_faces 的 2-hop 方格拓扑");

    // 按 view1 建立全量已交付态，再切换至 view2（冻结派发）。
    let _ =
        streamer
            .scheduling
            .lod_tree_mut_for_test()
            .update(view1, content, |_, min_m, max_m| {
                crate::NodeEval::from_class(streamer.generator.classify_region(min_m, max_m))
            });
    streamer.scheduling.set_view(view1);
    streamer
        .scheduling
        .set_focus_chunk(ChunkCoord::new(1, 0, 1));
    for lod in streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .collect::<Vec<_>>()
    {
        let key = streamer.desired_delivery_key(lod);
        streamer.upsert_delivered(lod, DeliveredNode::new(key, lod.level > 0));
    }

    streamer.set_in_flight_limits(0, 0);
    streamer.delivery.reset_coarsening_priority_rebuilds();
    streamer.reconcile_view_inner(view2, false, false);

    // 验证同批存在多个（K >= 3）失配待改面粗块时，整批仅触发常数次（严格 1 次）粗化优先级全图重建，绝不随 K 线性膨胀。
    let batch_mismatched = streamer.delivery.pending_spec_updates().len();
    assert!(
        batch_mismatched >= 3,
        "回归场景同批应包含多个失配粗块以覆盖批量入队路径，实得 {batch_mismatched}"
    );
    assert_eq!(
        streamer.delivery.coarsening_priority_rebuilds(),
        1,
        "同批 {batch_mismatched} 个失配粗块入队仅允许在批末触发 1 次粗化优先级依赖传播，不得逐块重建"
    );

    // 验证真实换挡依赖链确为 2-hop：Deliver(C) -> UpdateSpec(B) -> UpdateSpec(D)（D 非 C 直接邻居）。
    let mut c_deps = Vec::new();
    streamer.push_action_dependencies(TransitionAction::Deliver(c), &mut |dep| c_deps.push(dep));
    assert!(c_deps.contains(&TransitionAction::UpdateSpec(b)));
    assert!(!c_deps.contains(&TransitionAction::UpdateSpec(d)));
    let mut b_deps = Vec::new();
    streamer.push_action_dependencies(TransitionAction::UpdateSpec(b), &mut |dep| b_deps.push(dep));
    assert!(b_deps.contains(&TransitionAction::UpdateSpec(d)));

    assert!(
        streamer.coarsening_priority_level(d).is_some(),
        "二跳传递依赖 D 必须通过依赖传播获得粗化优先级，避免被近景 regular 积压饿死整批"
    );
    assert!(streamer.scheduling.pending_lod_contains(d));
    // 验证 D 已被归类到 coarsen 队列而非留在 regular 队列。
    let mut probe = streamer.scheduling.pending_lod().clone();
    let mut found_in_coarsen = false;
    while probe.coarsen_len() > 0 {
        if probe.pop_fair(true) == Some(d) {
            found_in_coarsen = true;
            break;
        }
    }
    assert!(
        found_in_coarsen,
        "二跳传递依赖 D 必须进入 coarsen 队列而非留在 regular 队列"
    );
}

#[test]
fn refine_subtree_leaf_swap_refreshes_coarsening_priority_and_matches_full_propagation() {
    use super::super::transition::TransitionAction;

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 11,
        base_height: 8,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, lod_config(2, 4, 0));
    let content = streamer.generator.content_bounds();

    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, 4.0, 16.0],
        camera_forward: [1.0, 0.0, 0.0],
        fov_y_rad: crate::DEFAULT_FOV_Y_RAD,
        viewport_height_px: 60.0,
        max_lod: 2,
        quality: LodQuality::Medium,
        root_radius: 3,
        ..LodViewParams::default()
    };

    // 1. x=4 建切面，仅标记 L1(1,0,0) 与非空 R=L2(1,0,0) 已交付并填当前 spec。
    let v0 = make_view(4.0);
    let _ = streamer
        .scheduling
        .lod_tree_mut_for_test()
        .update(v0, content, |_, min_m, max_m| {
            crate::NodeEval::from_class(streamer.generator.classify_region(min_m, max_m))
        });
    streamer.scheduling.set_view(v0);
    streamer
        .scheduling
        .set_focus_chunk(ChunkCoord::new(0, 0, 1));

    let stale_child = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    let refine_r = LodCoord::new(2, ChunkCoord::new(1, 0, 0));
    let coarsen_c = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
    let target_d = LodCoord::new(1, ChunkCoord::new(3, 0, 0));
    assert!(streamer.is_desired(stale_child) && streamer.is_desired(refine_r));

    for lod in [stale_child, refine_r] {
        let key = streamer.desired_delivery_key(lod);
        streamer.upsert_delivered(lod, DeliveredNode::new(key, true));
    }

    // 2. 冻结派发依次增量移至 x=124、x=151：
    //    C=L2(0,0,0) 两次均需粗化且 Deliver(C)->Refine(R) 持续成立，
    //    而第二次移动中 R 内 D=L1(3,0,0) 由分裂变为目标粗叶（既无 stale 增删也无在屏改面）。
    streamer.set_in_flight_limits(0, 0);
    streamer.delivery.reset_coarsening_priority_rebuilds();
    streamer.reconcile_view_inner(make_view(124.0), false, false);
    assert_eq!(streamer.delivery.coarsening_priority_rebuilds(), 1);
    assert!(streamer.is_desired(coarsen_c) && streamer.stale_ancestor_count(coarsen_c) > 0);
    assert!(streamer.delivery.is_stale(refine_r) && streamer.is_eligible_refine(refine_r));
    assert!(!streamer.is_desired(target_d));

    streamer.delivery.reset_coarsening_priority_rebuilds();
    streamer.reconcile_view_inner(make_view(151.0), false, false);
    assert_eq!(
        streamer.delivery.coarsening_priority_rebuilds(),
        1,
        "Refine 子树换叶批次仍须保持批末严格 1 次粗化优先级重建"
    );

    let mut c_deps = Vec::new();
    streamer.push_action_dependencies(TransitionAction::Deliver(coarsen_c), &mut |dep| {
        c_deps.push(dep);
    });
    assert!(
        c_deps.contains(&TransitionAction::Refine(refine_r)),
        "前置拓扑校验：x=151 下 Deliver(C) 必须继续依赖 Refine(R)"
    );
    assert!(
        streamer.is_desired(target_d) && target_d.has_ancestor(refine_r),
        "前置拓扑校验：x=151 下 D=L1(3,0,0) 必须转为 Refine(R) 的目标粗叶"
    );
    assert_eq!(
        streamer.coarsening_priority_level(target_d),
        Some(2),
        "Refine(R) 子树换叶产生的新目标粗叶 D 必须立即获得粗化优先级 Some(2)"
    );
    assert!(streamer.scheduling.pending_lod_contains(target_d));

    let mut probe = streamer.scheduling.pending_lod().clone();
    let mut found_in_coarsen = false;
    while probe.coarsen_len() > 0 {
        if probe.pop_fair(true) == Some(target_d) {
            found_in_coarsen = true;
            break;
        }
    }
    assert!(
        found_in_coarsen,
        "Refine(R) 新目标粗叶 D 必须归类进 coarsen 队列而非留在 regular 队列"
    );

    // 验证增量路径得到的整张 coarsening_priorities 与全量重算完全一致。
    let incremental_priorities = streamer.delivery.coarsening_priorities().clone();
    streamer.refresh_coarsening_priorities();
    assert_eq!(
        &incremental_priorities,
        streamer.delivery.coarsening_priorities(),
        "三视点增量路径的粗化优先级映射必须与全量传播结果逐项一致"
    );
}

#[test]
fn single_lod_slot_alternates_coarsen_and_regular_without_starvation() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 4, 2));
    let content = streamer.generator.content_bounds();

    let initial_view = view_params_vh(
        [8.0, 16.0, 8.0],
        [1.0, 0.0, 0.0],
        720.0,
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        3,
    );
    let _ = streamer.scheduling.lod_tree_mut_for_test().update(
        initial_view,
        content,
        |_, min_m, max_m| {
            crate::NodeEval::from_class(streamer.generator.classify_region(min_m, max_m))
        },
    );
    streamer.scheduling.set_view(initial_view);
    streamer
        .scheduling
        .set_focus_chunk(ChunkCoord::new(0, 1, 0));
    for lod in streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .collect::<Vec<_>>()
    {
        let key = streamer.desired_delivery_key(lod);
        streamer.upsert_delivered(lod, DeliveredNode::new(key, lod.level > 0));
    }

    // 移动视角同时产生多个 coarsen 与 regular 粗任务。
    streamer.set_in_flight_limits(0, 0);
    let moved_view = LodViewParams {
        camera_pos: [320.0, 16.0, 8.0],
        ..initial_view
    };
    streamer.reconcile_view_inner(moved_view, false, false);
    assert!(
        streamer.scheduling.pending_lod().coarsen_len() >= 2
            && streamer.scheduling.pending_lod().regular_len() >= 2
    );

    // 模拟 max_in_flight_mesh=2 且 L0 持续占用 1 槽：每轮仅剩 1 个 LOD 空槽且平手 (0 == 0)。
    streamer.set_in_flight_limits(4, 2);
    streamer.scheduling.clear_ready_mesh_for_test();
    let held_l0 = ChunkCoord::new(999, 0, 999);
    streamer.scheduling.insert_in_flight_mesh(
        held_l0,
        InFlightL0Mesh {
            ticket: 42_000,
            key: DeliveryKey::L0Full { input_rev: 0 },
            physics_producer: false,
        },
    );

    let mut coarsen_dispatched = 0_usize;
    let mut regular_dispatched = 0_usize;
    for _ in 0..4 {
        streamer.dispatch_pending();
        assert_eq!(
            streamer.scheduling.in_flight_lod_len(),
            1,
            "单 LOD 槽位下每轮必须恰好派发 1 个粗任务"
        );
        let (coord, meta) = streamer.scheduling.in_flight_lod_first_for_test();
        if meta.is_coarsening {
            coarsen_dispatched += 1;
        } else {
            regular_dispatched += 1;
        }
        // 模拟该单槽任务完成，释放唯一 LOD 槽位进入下一轮平手竞争。
        streamer.scheduling.remove_in_flight_lod(coord);
    }

    assert!(
        coarsen_dispatched >= 2 && regular_dispatched >= 2,
        "单 LOD 槽连续平手竞争下 coarsen 与 regular 必须交替取得进展（coarsen={coarsen_dispatched}, regular={regular_dispatched}）"
    );
}

#[test]
fn lod_reserve_maintains_in_flight_lod_under_steady_l0_slot_trickle() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 4, 2));
    streamer.set_in_flight_limits(4, 6);

    let view = view_params_vh(
        [8.0, 16.0, 8.0],
        [1.0, 0.0, 0.0],
        720.0,
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    );
    let content = streamer.generator.content_bounds();
    let _ = streamer
        .scheduling
        .lod_tree_mut_for_test()
        .update(view, content, |_, min_m, max_m| {
            crate::NodeEval::from_class(streamer.generator.classify_region(min_m, max_m))
        });
    streamer.scheduling.set_view(view);
    streamer
        .scheduling
        .set_focus_chunk(ChunkCoord::new(0, 1, 0));

    // 选取若干真实期望 L0 与粗节点作为候选队列。
    let l0_candidates: Vec<ChunkCoord> = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .filter(|n| n.level == 0)
        .map(|n| n.coord)
        .take(8)
        .collect();
    let lod_candidates: Vec<LodCoord> = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .filter(|n| {
            n.level > 0
                && streamer
                    .generator
                    .classify_lod_node_in_mode(*n, streamer.desired_lod_field_mode(*n))
                    .may_have_surface()
        })
        .take(4)
        .collect();
    assert!(l0_candidates.len() >= 6 && lod_candidates.len() >= 3);

    // 为前 6 个 L0 准备可立即派发的 3×3×3 邻域数据。
    for &cc in &l0_candidates[..6] {
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    let nb = cc.offset(dx, dy, dz).unwrap();
                    if !streamer.residency.has_chunk(nb) {
                        let data = Arc::new(streamer.generator.generate_chunk(nb));
                        streamer.insert_chunk(nb, data);
                    }
                }
            }
        }
    }

    // 模拟稳态每帧仅释放 2 槽：当前已有 4 个 L0 在途（visual_mesh_slots = 2 < 4），in_flight_lod = 0。
    for (idx, &cc) in l0_candidates[..4].iter().enumerate() {
        streamer.scheduling.insert_in_flight_mesh(
            cc,
            InFlightL0Mesh {
                ticket: 1_000 + idx as u64,
                key: DeliveryKey::L0Full {
                    input_rev: streamer.surface_input_rev(cc),
                },
                physics_producer: false,
            },
        );
    }
    // 准备 2 个就绪 L0 与 3 个待构网粗节点同时竞争这 2 个空槽。
    for &cc in &l0_candidates[4..6] {
        streamer.scheduling.mark_mesh_ready(cc);
        streamer.scheduling.insert_raw_needs_mesh_for_test(cc);
    }
    for &lod in &lod_candidates[..3] {
        streamer.enqueue_pending_lod(lod, streamer.scheduling.focus_chunk(), false);
    }
    streamer.scheduling.sort_pending_lod_all();

    streamer.dispatch_pending();
    assert_eq!(
        streamer.scheduling.in_flight_lod_len(),
        2,
        "即使单帧仅释放 2 个空槽（< 4），按 max_in_flight_mesh=6 的保底目标也必须立刻补齐 2 个在途 LOD，杜绝被 L0 饿死"
    );

    // 当 in_flight_lod 已达保底目标 2 且再释放 1 个 L0 槽时，新空槽必须交回给 L0，保证近景 L0 不被反向饿死。
    streamer.scheduling.remove_in_flight_mesh(l0_candidates[0]);
    let before_l0_in_flight = streamer.scheduling.in_flight_mesh_len();
    streamer.dispatch_pending();
    assert_eq!(streamer.scheduling.in_flight_lod_len(), 2);
    assert_eq!(
        streamer.scheduling.in_flight_mesh_len(),
        before_l0_in_flight + 1,
        "LOD 在途数已满足保底目标时，新空槽应优先交给 L0"
    );
}

#[test]
fn l0_edit_reentry_invalidates_self_and_border_neighbor_in_lru_while_keeping_untouched_reusable() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

    let center = ChunkCoord::new(0, 0, 0);
    let pos_x = ChunkCoord::new(1, 0, 0);
    let neg_x = ChunkCoord::new(-1, 0, 0);

    // root_radius = 2 使 center / pos_x / neg_x 均处于内部，具备完整 3×3×3 邻域。
    streamer.update_focus(center, 2);
    let mut ev = wait_idle(&mut streamer);

    let center_before = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
    let pos_x_before = Arc::clone(streamer.shared_l0_geometry(pos_x).unwrap());
    let neg_x_before = Arc::clone(streamer.shared_l0_geometry(neg_x).unwrap());
    assert!(!center_before.is_empty());
    assert!(!neg_x_before.is_empty());

    // 远移卸载：完整邻域的三块均进入 MeshLruCache。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.scheduling.mesh_cache().contains_l0(center));
    assert!(streamer.scheduling.mesh_cache().contains_l0(pos_x));
    assert!(streamer.scheduling.mesh_cache().contains_l0(neg_x));

    // 缓存驻留期间编辑 center 的 +X 边界体素 (x = 31)：影响 center 与 pos_x，不影响 neg_x。
    let border_v = WorldVoxel::new(31, 28, 16);
    let (_, _undo) = streamer
        .commit_vdb_edits(&[(
            border_v,
            VoxelSample {
                block: brick,
                ..VoxelSample::AIR
            },
        )])
        .unwrap();

    // 重入原焦点：center 与 pos_x 必须失效重建，neg_x 必须直接复用原 Arc。
    streamer.update_focus(center, 2);
    ev.clear();
    streamer.wait_until_idle(&mut ev);

    let center_after = Arc::clone(streamer.shared_l0_geometry(center).unwrap());
    let pos_x_after = Arc::clone(streamer.shared_l0_geometry(pos_x).unwrap());
    let neg_x_after = Arc::clone(streamer.shared_l0_geometry(neg_x).unwrap());

    assert!(
        !Arc::ptr_eq(&center_before, &center_after),
        "编辑自身后重入不得复用旧网格"
    );
    assert!(
        !Arc::ptr_eq(&pos_x_before, &pos_x_after),
        "编辑跨块边界后受影响邻块重入不得复用旧网格"
    );
    assert!(
        Arc::ptr_eq(&neg_x_before, &neg_x_after),
        "未受边界编辑影响的邻块重入应直接复用 LRU 原 Arc"
    );
    let hit = streamer
        .collider()
        .raycast([15.75, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
        .expect("重入后碰撞体必须命中新落下的边界砖块");
    assert!(hit.is_block);
    assert_eq!(hit.hit_voxel, [31, 28, 16]);
}

#[test]
fn hysteresis_and_stale_delivered_foldback_rebuilds_after_edit_and_reuses_unchanged() {
    let content = ContentRegistry::builtin_core_arc();
    let brick = content.block_id_by_name("core:brick").unwrap();
    let brick_sample = VoxelSample {
        block: brick,
        ..VoxelSample::AIR
    };
    let generator = TerrainGenerator::new(TerrainConfig::default());

    // 1. max_lod=0 滞回区：未编辑折返零构网直接复用；滞回期间编辑后折返自动识别并保持 render/collider 同源。
    let mut hyst =
        WorldStreamer::new(generator, m1_config(32, 2)).with_content(Arc::clone(&content));
    let center = ChunkCoord::new(0, 0, 0);
    hyst.update_focus(center, 1);
    let mut ev = wait_idle(&mut hyst);
    let arc_init = Arc::clone(hyst.shared_l0_geometry(center).unwrap());
    assert!(!arc_init.is_empty());

    // 移出 desired 但仍在 hysteresis_l0 内，再未编辑折返：零构网、零 MeshReady、Arc 指针完全不变。
    hyst.update_focus(ChunkCoord::new(-2, 0, 0), 1);
    assert!(hyst.scheduling.hysteresis_contains(center));
    ev.clear();
    hyst.wait_until_idle(&mut ev);
    ev.clear();
    hyst.update_focus(center, 1);
    hyst.wait_until_idle(&mut ev);
    assert!(
        !ev.iter().any(
            |e| matches!(e, WorldEvent::MeshReady { coord, .. } if *coord == LodCoord::l0(center))
        ),
        "滞回区未编辑折返不得重复构网并重发 MeshReady"
    );
    assert!(Arc::ptr_eq(
        hyst.shared_l0_geometry(center).unwrap(),
        &arc_init
    ));

    // 再次退入滞回区，期间编辑 center 自身并折返：必须交付新几何且碰撞与渲染同源。
    hyst.update_focus(ChunkCoord::new(-2, 0, 0), 1);
    hyst.wait_until_idle(&mut ev);
    assert!(hyst.scheduling.hysteresis_contains(center));
    let _ = hyst
        .commit_vdb_edits(&[(WorldVoxel::new(16, 28, 16), brick_sample)])
        .unwrap();
    ev.clear();
    hyst.update_focus(center, 1);
    hyst.wait_until_idle(&mut ev);
    let arc_edited = Arc::clone(hyst.shared_l0_geometry(center).unwrap());
    assert!(!Arc::ptr_eq(&arc_init, &arc_edited));
    assert!(Arc::ptr_eq(
        hyst.collider().get(center).unwrap().geometry(),
        &arc_edited
    ));
    let hit = hyst
        .collider()
        .raycast([8.25, 16.0, 8.25], [0.0, -1.0, 0.0], 8.0)
        .expect("滞回区编辑折返后必须命中新砖块");
    assert!(hit.is_block);
    assert_eq!(hit.hit_voxel, [16, 28, 16]);

    // 2. max_lod=1 待粗化滞留区（stale_delivered）：chunk 已卸载但旧网格仍滞留时编辑并折返，
    // 必须立即判失效（不可报 Ready），折返后自动重载重建而非复用旧网格。
    let mut stale_s =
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
    stale_s.update_view(near_view);
    ev.clear();
    stale_s.wait_until_idle(&mut ev);

    // 冻结构网并切换至 far_view，挑选一个实际进入 stale_delivered 的完整非空 L0 块。
    stale_s.set_in_flight_limits(16, 0);
    stale_s.update_view(far_view);
    let candidate = stale_s
        .delivery
        .stale_delivered()
        .iter()
        .copied()
        .filter_map(|lod| (lod.level == 0).then_some(lod.coord))
        .find(|&c| stale_s.physics.l0_geometry_is_non_empty(c))
        .expect("切换至 far_view 后应存在进入 stale_delivered 的完整非空 L0 块");
    let stale_before = Arc::clone(stale_s.shared_l0_geometry(candidate).unwrap());
    assert!(!stale_s.residency.has_chunk(candidate));

    // 滞留期间经 VDB 编辑该块：统一印记立即判失效，碰撞就绪降级为 Loading 且 shared_l0_geometry 返回 None。
    let orig = candidate.origin_voxel().unwrap();
    let _ = stale_s
        .commit_vdb_edits(&[(
            WorldVoxel::new(orig[0] + 16, orig[1] + 28, orig[2] + 16),
            brick_sample,
        )])
        .unwrap();
    assert_eq!(
        stale_s.chunk_collision_readiness(candidate),
        AabbCollisionReadiness::Loading,
        "滞留区编辑失效后不得继续以过期网格报告 Ready"
    );
    assert!(stale_s.shared_l0_geometry(candidate).is_none());

    // 恢复构网并立刻折返 near_view：必须自动重载重建，绝不复用编辑前旧 Arc，且同步补推光照切片。
    stale_s.set_in_flight_limits(16, 16);
    ev.clear();
    stale_s.update_view(near_view);
    stale_s.wait_until_idle(&mut ev);

    let stale_after = Arc::clone(stale_s.shared_l0_geometry(candidate).unwrap());
    assert!(
        !Arc::ptr_eq(&stale_before, &stale_after),
        "stale_delivered 期间编辑后折返必须自动重建新几何"
    );
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == candidate)),
        "stale_delivered 折返重载后必须推送光照切片"
    );
    assert_eq!(
        stale_s.chunk_collision_readiness(candidate),
        AabbCollisionReadiness::Ready
    );
}

#[test]
fn l0_input_closure_builds_complete_edge_chunks_at_radius_1_and_allows_walking_across_border() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, m1_config(32, 0));

    let center = ChunkCoord::new(0, 0, 0);
    let edge = ChunkCoord::new(1, 0, 0);
    let outer_supply = ChunkCoord::new(2, 0, 0);

    // --radius 1 --lod-max 0：外侧非均匀邻居 outer_supply 无视觉需求，但 G->D 闭包自动供给数据，
    // 边缘目标块 edge 直接产出完整 27 邻域有效几何，绝不产残缺临时网格。
    streamer.update_focus(center, 1);
    let mut ev = wait_idle(&mut streamer);

    assert!(streamer.residency.has_chunk(edge));
    assert!(
        !streamer.residency.has_chunk(outer_supply),
        "纯数据供给块不得进入视觉驻留 chunks"
    );
    assert!(
        !streamer.is_desired_l0(outer_supply),
        "纯数据供给块绝不得递归加入视觉需求"
    );
    assert!(
        !streamer
            .delivery
            .delivered_bucket(0)
            .contains_key(&outer_supply),
        "纯数据供给块绝不得生成网格并交付视觉"
    );
    assert!(
        !streamer.collider().contains(outer_supply),
        "纯数据供给块绝不得生成碰撞体"
    );
    assert!(
        streamer.residency.supply_is_empty() && streamer.residency.supply_refcounts_is_empty(),
        "收敛后纯数据供给缓存与引用计数必须全部归零回收"
    );

    let edge_at_r1 = Arc::clone(
        streamer
            .shared_l0_geometry(edge)
            .expect("radius=1 边缘块必须通过完整 27 邻域认证"),
    );
    assert!(!edge_at_r1.is_empty());
    assert_eq!(
        streamer.chunk_collision_readiness(edge),
        AabbCollisionReadiness::Ready
    );

    // 与直接把焦点放在 edge（视觉全覆盖其 27 邻域）构建的参考几何逐顶点/逐索引比对完全一致。
    let mut ref_streamer = WorldStreamer::new(generator, m1_config(32, 0));
    ref_streamer.update_focus(edge, 1);
    let _ = wait_idle(&mut ref_streamer);
    let edge_ref = ref_streamer.shared_l0_geometry(edge).unwrap();
    assert_eq!(edge_at_r1.vertices, edge_ref.vertices);
    assert_eq!(edge_at_r1.indices, edge_ref.indices);

    // 角色在 x=15.8m（扫掠 AABB 跨越 center 与 edge 边界）必须报告 Ready 且步行跨界不冻结。
    let ground_y = streamer
        .collider()
        .raycast([15.8, 32.0, 8.0], [0.0, -1.0, 0.0], 48.0)
        .expect("x=15.8m 处必须命中有效地表")
        .point_m[1];
    let mut char_state = crate::CharacterState {
        feet_pos: [15.8, ground_y + 0.05, 8.0],
        velocity: [4.0, 0.0, 0.0],
        grounded: true,
        ground_normal: [0.0, 1.0, 0.0],
    };
    let input = crate::CharacterInput {
        move_xz: [1.0, 0.0],
        ..Default::default()
    };
    let (smin, smax) = crate::character_sweep_aabb(&char_state, input, 1.0 / 60.0);
    assert!(smin[0] < 16.0 && smax[0] > 16.0);
    assert_eq!(
        streamer.aabb_collision_readiness(smin, smax),
        AabbCollisionReadiness::Ready,
        "radius=1 lod_max=0 跨界扫掠 AABB 必须立即 Ready，不得冻结"
    );
    for _ in 0..15 {
        crate::step_character(&mut char_state, input, 1.0 / 60.0, streamer.collider());
    }
    assert!(
        char_state.feet_pos[0] > 16.05,
        "角色应顺利跨过 x=16.0m 区块边界而不冻结，实际 x={}",
        char_state.feet_pos[0]
    );

    // 远移卸载：完整边缘块与中心块均可正常回填 MeshLruCache，折返直接复用同一 Arc。
    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.scheduling.mesh_cache().contains_l0(center));
    assert!(streamer.scheduling.mesh_cache().contains_l0(edge));

    streamer.update_focus(center, 1);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(Arc::ptr_eq(
        streamer.shared_l0_geometry(edge).unwrap(),
        &edge_at_r1
    ));
}

#[test]
fn light_tiles_push_consistently_across_cache_restore_and_hysteresis_foldback() {
    let content = ContentRegistry::builtin_core_arc();
    let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer =
        WorldStreamer::new(generator, m1_config(32, 0)).with_content(Arc::clone(&content));

    // 1. 聚焦地表与深岩混合区，确保同时包含非空亮区 (0, 0, 0) 与深层纯暗实心块 (0, -3, 0)。
    let lit_chunk = ChunkCoord::new(0, 0, 0);
    let dark_chunk = ChunkCoord::new(0, -3, 0);
    streamer.update_focus(ChunkCoord::new(0, -1, 0), 2);
    let mut ev = wait_idle(&mut streamer);
    assert!(streamer.shared_l0_geometry(lit_chunk).is_some());
    assert!(streamer.shared_l0_geometry(dark_chunk).is_some());

    // 在 lit_chunk 放置灯笼石产生明确 RGB 光照，再整体远移卸载使两者进入 LRU 并发出 LightUnloaded。
    let _ = streamer.edit_block([16, 26, 16], lantern);
    let lit_arc_before = Arc::clone(streamer.shared_l0_geometry(lit_chunk).unwrap());

    streamer.update_focus(ChunkCoord::new(100, 0, 0), 0);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(streamer.scheduling.mesh_cache().contains_l0(lit_chunk));
    assert!(streamer.scheduling.mesh_cache().contains_l0(dark_chunk));
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUnloaded(c) if *c == lit_chunk))
    );
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUnloaded(c) if *c == dark_chunk))
    );

    // 2. 折返触发 LRU 缓存恢复：几何零构网复用原 Arc，同时亮块与纯暗块均不得遗漏首次 LightUpdated 推送。
    streamer.update_focus(ChunkCoord::new(0, -1, 0), 2);
    ev.clear();
    streamer.wait_until_idle(&mut ev);
    assert!(
        Arc::ptr_eq(
            streamer.shared_l0_geometry(lit_chunk).unwrap(),
            &lit_arc_before
        ),
        "缓存恢复应零构网复用原 Arc"
    );
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == lit_chunk)),
        "缓存恢复后发光块必须重新推送光照切片"
    );
    assert!(
        ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == dark_chunk)),
        "缓存恢复后纯暗实心块同样必须推送首次光照切片以覆写环形槽位"
    );
    assert!(
        streamer.light_sample_at(lit_chunk, [8, 13, 8]).unwrap()[0] > 0,
        "缓存恢复后灯笼石 RGB 光照值必须保持一致"
    );
    assert!(!streamer.lighting.light().has_unpushed_tiles());
    assert!(streamer.is_idle());

    // 3. 真正 unload_hysteresis > 0 滞回区编辑折返光照切片推送回归：
    // 退入滞回区未编辑折返零冗余推送；滞回期间放置光源或挖通深层暗块后必须立即推送光照切片且折返保持一致。
    let mut hyst =
        WorldStreamer::new(generator, m1_config(32, 2)).with_content(Arc::clone(&content));
    hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
    ev.clear();
    hyst.wait_until_idle(&mut ev);
    assert!(hyst.residency.has_chunk(lit_chunk));
    assert!(hyst.residency.has_chunk(dark_chunk));

    // 移出 desired 但留在滞回区 (hysteresis_l0)：chunks 与光照仍在驻留，未编辑折返不重推。
    hyst.update_focus(ChunkCoord::new(-3, -1, 0), 2);
    ev.clear();
    hyst.wait_until_idle(&mut ev);
    assert!(hyst.scheduling.hysteresis_contains(lit_chunk));
    assert!(hyst.scheduling.hysteresis_contains(dark_chunk));

    ev.clear();
    hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
    hyst.wait_until_idle(&mut ev);
    assert!(
        !ev.iter()
            .any(|e| matches!(e, WorldEvent::LightUpdated(t) if t.coord == lit_chunk || t.coord == dark_chunk)),
        "滞回区未编辑折返不得重复推送光照切片"
    );

    // 再次退入滞回区，期间同时在 lit_chunk 放灯笼石、在深层纯暗块 dark_chunk 挖出空气洞改变不透明掩码。
    hyst.update_focus(ChunkCoord::new(-3, -1, 0), 2);
    ev.clear();
    hyst.wait_until_idle(&mut ev);
    assert!(hyst.scheduling.hysteresis_contains(lit_chunk));
    assert!(hyst.scheduling.hysteresis_contains(dark_chunk));

    let dark_orig = dark_chunk.origin_voxel().unwrap();
    let (edit_outcome, _) = hyst
        .commit_vdb_edits(&[
            (
                WorldVoxel::new(16, 26, 16),
                VoxelSample {
                    block: lantern,
                    ..VoxelSample::AIR
                },
            ),
            (
                WorldVoxel::new(dark_orig[0] + 8, dark_orig[1] + 8, dark_orig[2] + 8),
                VoxelSample::AIR,
            ),
        ])
        .unwrap();
    assert!(
        edit_outcome
            .updated_lights
            .iter()
            .any(|t| t.coord == lit_chunk),
        "滞回区放置灯笼石必须立即推送 lit_chunk 光照切片"
    );
    assert!(
        edit_outcome
            .updated_lights
            .iter()
            .any(|t| t.coord == dark_chunk),
        "滞回区深层暗块挖洞改变 opaque 掩码必须立即推送 dark_chunk 光照切片"
    );

    // 折返焦点并收敛：光源 RGB 光照保持一致，无未推送残留且达到 idle。
    ev.clear();
    hyst.update_focus(ChunkCoord::new(0, -1, 0), 2);
    hyst.wait_until_idle(&mut ev);
    assert!(
        hyst.light_sample_at(lit_chunk, [8, 13, 8]).unwrap()[0] > 0,
        "滞回区编辑折返后灯笼石 RGB 光照必须保持生效"
    );
    assert!(!hyst.lighting.light().has_unpushed_tiles());
    assert!(hyst.is_idle());
}

#[test]
fn cold_start_boundary_emissive_and_deep_rock_edits_push_complete_light_tiles() {
    let content = ContentRegistry::builtin_core_arc();
    let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
    let stone = content.block_id_by_name("core:stone").unwrap();
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 17,
        base_height: 10,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 16, 0))
        .with_content(Arc::clone(&content));

    let view = LodViewParams::from_focus(
        ChunkCoord::new(0, 0, 0),
        2,
        std::f32::consts::FRAC_PI_4,
        720.0,
        MAX_LOD_LEVEL,
        LodQuality::Medium,
    );
    streamer.update_view(view);
    assert!(
        streamer.chunks().is_empty(),
        "冷启动首次编辑前 chunks 必须为空"
    );

    // 1. 边界发光块（x=28 毗邻 +X 邻块 (1,0,0)）：必须物化邻域并同帧推送 (0,0,0) 与 (1,0,0) 完整点光。
    let emit_out = streamer.edit_block([28, 20, 16], lantern);
    assert_eq!(emit_out.modified_voxels, 1);
    let c0 = ChunkCoord::new(0, 0, 0);
    let c1 = ChunkCoord::new(1, 0, 0);
    assert!(
        emit_out.updated_lights.iter().any(|t| t.coord == c0),
        "编辑块自身光照切片必须推送"
    );
    let nb_tile = emit_out
        .updated_lights
        .iter()
        .find(|t| t.coord == c1)
        .expect("冷启动首次放置 x=28 发光块必须同步推送 +X 邻块点光切片");
    match &nb_tile.data {
        crate::LightTileData::Dense { rgba, .. } => {
            let idx = 16 * (10 + 16 * 8);
            let px = &rgba[idx * 4..idx * 4 + 4];
            assert!(
                px[0] > 0 || px[1] > 0 || px[2] > 0,
                "+X 邻块毗邻单元必须含非零点光: {px:?}"
            );
        }
        other => panic!("+X 邻块应为 Dense 点光切片: {other:?}"),
    }
    assert!(!streamer.lighting.light().has_unpushed_tiles());

    // 2. 深岩块 (0, -3, 0)（原 AlwaysSolid 未加载）首次替换石头块：必须立即推送全暗瓦片。
    let deep = ChunkCoord::new(0, -3, 0);
    let deep_orig = deep.origin_voxel().unwrap();
    let deep_out = streamer.edit_block(
        [deep_orig[0] + 10, deep_orig[1] + 10, deep_orig[2] + 10],
        stone,
    );
    assert_eq!(deep_out.modified_voxels, 1);
    let deep_tile = deep_out
        .updated_lights
        .iter()
        .find(|t| t.coord == deep)
        .expect("深岩块首次修改必须立即推送暗瓦片以覆盖环形槽位默认天光");
    assert!(!deep_tile.has_skylight);
    assert_eq!(
        deep_tile.data,
        crate::LightTileData::Uniform {
            rgba: [0, 0, 0, 0],
            valid: 0,
        }
    );

    // 3. 在深岩块 (0, -3, 0) 内再挖空一个 2×2×2 暗洞（顶部有地表块 (0,0,0) 遮挡天光）：
    //    必须产出全暗（sky == 0）且带有效掩码的 Dense 暗瓦片。
    let mut carve_edits = Vec::new();
    for dz in 14..16_i64 {
        for dy in 14..16_i64 {
            for dx in 14..16_i64 {
                carve_edits.push((
                    WorldVoxel::new(deep_orig[0] + dx, deep_orig[1] + dy, deep_orig[2] + dz),
                    VoxelSample::AIR,
                ));
            }
        }
    }
    let (cave_out, _) = streamer.commit_vdb_edits(&carve_edits).unwrap();
    let cave_tile = cave_out
        .updated_lights
        .iter()
        .find(|t| t.coord == deep)
        .expect("深岩挖洞必须立即推送暗洞瓦片");
    assert!(!cave_tile.has_skylight);
    match &cave_tile.data {
        crate::LightTileData::Dense { rgba, .. } => {
            assert!(
                rgba.chunks_exact(4).all(|px| px[3] == 0),
                "深岩暗洞在有地表封顶时绝不得漏入天光"
            );
        }
        other => panic!("深岩挖空 1m 单元应产出 Dense 暗洞切片: {other:?}"),
    }
    assert!(!streamer.lighting.light().has_unpushed_tiles());
}

#[test]
fn cold_start_boundary_emissive_under_dy2_roof_pushes_point_light_without_sky_leak() {
    let dir = TempWorldDir::new("m8_33_dy2_roof_emissive");

    let content = ContentRegistry::builtin_core_arc();
    let lantern = content.block_id_by_name("core:lantern_stone").unwrap();
    // base_height=70：y=0/y=1 为地下岩层，y=2（64..96）含 64..70 实心岩顶封盖，距编辑块 dy=+2。
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 17,
        base_height: 70,
        relief: 0.0,
        sea_level: 0,
        caves: false,
    });

    // 1. 预置贯通 (0,0,0)/(1,0,0)/(0,1,0)/(1,1,0) 的地下洞室（y=12..64 挖空，保留 y=64..70 完整地表封顶）。
    {
        let storage = Arc::new(
            WorldStorage::create_new(
                dir.path(),
                crate::WorldMeta::with_seed(generator.config().seed),
            )
            .unwrap(),
        );
        let mut setup =
            WorldStreamer::with_storage(generator, StreamerConfig::default(), Arc::clone(&storage))
                .with_content(Arc::clone(&content));
        let mut carve = Vec::new();
        for z in 12..20_i64 {
            for y in 12..64_i64 {
                for x in 26..38_i64 {
                    carve.push((WorldVoxel::new(x, y, z), VoxelSample::AIR));
                }
            }
        }
        let (out, _) = setup.commit_vdb_edits(&carve).unwrap();
        assert!(out.modified_voxels > 0);
        setup.shutdown().unwrap();
    }

    // 2. 冷启动空视图：chunks 为空，(0,0,0)..(1,2,0) 均为期望 L0 目标，首次在边界 x=30 放自发光方块。
    let storage = Arc::new(WorldStorage::open_existing(dir.path()).unwrap());
    let mut streamer =
        WorldStreamer::with_storage(generator, lod_config(MAX_LOD_LEVEL, 16, 0), storage)
            .with_content(content);

    let view = LodViewParams::from_focus(
        ChunkCoord::new(0, 1, 0),
        3,
        std::f32::consts::FRAC_PI_4,
        720.0,
        MAX_LOD_LEVEL,
        LodQuality::High,
    );
    streamer.update_view(view);
    assert!(
        streamer.chunks().is_empty(),
        "冷启动首次编辑前 chunks 必须为空"
    );
    let c0 = ChunkCoord::new(0, 0, 0);
    let c1 = ChunkCoord::new(1, 0, 0);
    let roof1 = ChunkCoord::new(1, 2, 0);
    assert!(streamer.is_visual_l0_target(c0));
    assert!(streamer.is_visual_l0_target(c1));
    assert!(streamer.is_visual_l0_target(ChunkCoord::new(1, 1, 0)));
    assert!(streamer.is_visual_l0_target(roof1));

    let emit_out = streamer.edit_block([30, 16, 16], lantern);
    assert_eq!(emit_out.modified_voxels, 1);
    assert!(
        !streamer.chunks().contains_key(&roof1),
        "天光列顶遮挡解耦后，编辑热路径绝不得再通过 sky_cols 同步向上物化 dy=+2 地表封顶 (1,2,0)"
    );

    let c0_tile = emit_out
        .updated_lights
        .iter()
        .find(|t| t.coord == c0)
        .expect("编辑块 (0,0,0) 必须同步推送点光切片");
    assert!(
        !c0_tile.has_skylight,
        "地下洞室 (0,0,0) 有地表封顶，绝不得漏入天光"
    );
    match &c0_tile.data {
        crate::LightTileData::Dense { rgba, .. } => {
            assert!(
                rgba.chunks_exact(4).all(|px| px[3] == 0),
                "(0,0,0) 所有单元天光分量必须为 0"
            );
            // x=28, y=16, z=16 -> 光照格 (14, 8, 8)
            let idx = 14 + 16 * (8 + 16 * 8);
            let px = &rgba[idx * 4..idx * 4 + 4];
            assert!(
                px[0] > 0 || px[1] > 0 || px[2] > 0,
                "(0,0,0) 洞室内必须含非零点光: {px:?}"
            );
        }
        other => panic!("(0,0,0) 应为 Dense 点光切片: {other:?}"),
    }

    let c1_tile = emit_out
        .updated_lights
        .iter()
        .find(|t| t.coord == c1)
        .expect("+X 邻块 (1,0,0) 必须同步推送点光切片");
    assert!(
        !c1_tile.has_skylight,
        "地下洞室 +X 邻块 (1,0,0) 在 dy=+2 地表封顶下绝不得漏入天光"
    );
    match &c1_tile.data {
        crate::LightTileData::Dense { rgba, .. } => {
            assert!(
                rgba.chunks_exact(4).all(|px| px[3] == 0),
                "+X 邻块 (1,0,0) 所有单元天光分量必须为 0（防 dy>=2 封顶漏扫）"
            );
            // x=32, y=16, z=16 -> 光照格 (0, 8, 8)
            let idx = 16 * (8 + 16 * 8);
            let px = &rgba[idx * 4..idx * 4 + 4];
            assert!(
                px[0] > 0 || px[1] > 0 || px[2] > 0,
                "+X 邻块 (1,0,0) 毗邻洞室单元必须含非零点光: {px:?}"
            );
        }
        other => panic!("+X 邻块 (1,0,0) 应为 Dense 点光切片: {other:?}"),
    }
    assert!(!streamer.lighting.light().has_unpushed_tiles());
    streamer.shutdown().unwrap();
}

#[test]
fn macro_shell_prunes_distant_deep_interior_while_keeping_near_field_physics_and_vdb_breakthrough()
{
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 4,
        },
    );
    let mut events = Vec::new();
    let surface_view = LodViewParams {
        camera_pos: [8.0, 24.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 2,
        viewport_height_px: 720.0,
        fov_y_rad: 60.0_f32.to_radians(),
        ..LodViewParams::default()
    };
    streamer.update_view(surface_view);
    streamer.wait_until_idle(&mut events);
    let (desired_cnt, delivered_cnt) = streamer.spatial_demand_counts();
    assert_eq!(
        desired_cnt, delivered_cnt,
        "稳态收敛后含 MacroShell 与深腹剪枝 L0 的 spatial_demand_counts 必须 100% 计为已交付"
    );

    // 1. 远距深腹节点（距相机 > NEAR_FIELD_FULL_RADIUS_M 且深埋于 -D_mouth 以下）必须被 MacroShell 剪枝：
    //    不被细分为 L0，也不生成 L0 权威体素块或非空深洞网格。
    let far_deep = ChunkCoord::new(6, -5, 6);
    assert!(
        !streamer.chunks().contains_key(&far_deep),
        "远距深腹块 {far_deep:?} 未进入近身完整域也未编辑，不得生成 ChunkData"
    );
    assert!(
        !streamer.scheduling.lod_tree().contains_l0(far_deep),
        "远距深腹块 {far_deep:?} 应被八叉树深腹剪枝拦截，不得细分为 L0"
    );
    let far_deep_l2 = LodCoord::new(2, ChunkCoord::new(2, -2, 2));
    assert_eq!(
        streamer.desired_lod_field_mode(far_deep_l2),
        crate::worldgen::TerrainFieldMode::default_macro_shell()
    );
    assert_eq!(
        generator.classify_lod_node_in_mode(
            far_deep_l2,
            crate::worldgen::TerrainFieldMode::default_macro_shell()
        ),
        crate::lod_tree::RegionClass::AlwaysSolid
    );

    // 2. 物理/交互独立性：对原本被深腹剪枝的块施加物理保活（retain_l0_collision）时，
    //    必须立即跳过视觉宏壳剪枝、生成完整 Full L0 碰撞网格并注册 WorldCollider。
    let phys_deep = ChunkCoord::new(6, -4, 0);
    assert!(!streamer.chunks().contains_key(&phys_deep));
    let _ = streamer.retain_l0_collision(phys_deep);
    events.clear();
    streamer.wait_until_idle(&mut events);
    assert!(
        streamer.is_chunk_collision_ready(phys_deep),
        "物理需求必须独立于视觉 MacroShell 剪枝，按需完成深腹权威 Full L0 碰撞构建"
    );
    assert!(
        streamer.is_l0_collision_retained(phys_deep),
        "深腹物理保活必须保留完整权威碰撞槽"
    );

    // 3. VDB 编辑击穿：在远距深腹块 far_deep 内挖空一个洞室后，该块立即切回 Full 域并保持可交互与可构网。
    let orig = far_deep.origin_voxel().unwrap();
    let mut carve = Vec::new();
    for dz in 10..22_i64 {
        for dy in 10..22_i64 {
            for dx in 10..22_i64 {
                carve.push((
                    voxel::WorldVoxel::new(orig[0] + dx, orig[1] + dy, orig[2] + dz),
                    VoxelSample::AIR,
                ));
            }
        }
    }
    let (edit_out, _undo) = streamer.commit_vdb_edits(&carve).unwrap();
    assert_eq!(edit_out.modified_voxels, carve.len());
    assert_eq!(
        streamer.desired_lod_field_mode(LodCoord::l0(far_deep)),
        crate::worldgen::TerrainFieldMode::Full,
        "VDB 编辑后的深腹块必须自动切入 Full 域"
    );
    assert!(!streamer.is_l0_deep_interior_pruned(far_deep));
    events.clear();
    streamer.wait_until_idle(&mut events);
    streamer.shutdown().unwrap();
}

#[test]
fn skylight_decoupled_from_visual_l0_blocks_deep_cave_and_updates_on_open_and_roof() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: 32,
        sea_level: 0,
        relief: 0.0,
        caves: false,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 0,
        },
    );

    // 1. 深地下 y = -80m (cy = -5，地表在 y = 16m 即 cy = 1)，仅加载洞室所在块 (0, -5, 0)，
    //    视觉未加载任何上方 L0 封顶块 (cy = -4..=1)。
    //    故意将本块顶面一直挖通至 dy = 31（无任何自身岩顶！），唯一遮挡完全依赖未驻留的上方程序化岩层。
    //    首编与 poll()/wait_until_idle() 收敛后均必须严格保持 0 漏光，且严禁向上物化 cy = -4..=1。
    let deep_cc = ChunkCoord::new(0, -5, 0);
    let mut events = Vec::new();
    streamer.update_focus(deep_cc, 0);
    streamer.wait_until_idle(&mut events);
    assert!(streamer.chunks().contains_key(&deep_cc));
    for upper_cy in -4..=1_i64 {
        assert!(
            !streamer
                .chunks()
                .contains_key(&ChunkCoord::new(0, upper_cy, 0))
        );
    }
    let deep_orig = deep_cc.origin_voxel().unwrap();
    let mut deep_carve = Vec::new();
    for dz in 8..24_i64 {
        for dy in 8..32_i64 {
            for dx in 8..24_i64 {
                deep_carve.push((
                    voxel::WorldVoxel::new(deep_orig[0] + dx, deep_orig[1] + dy, deep_orig[2] + dz),
                    VoxelSample::AIR,
                ));
            }
        }
    }
    let (deep_out, _undo) = streamer.commit_vdb_edits(&deep_carve).unwrap();
    assert_eq!(deep_out.modified_voxels, deep_carve.len());
    for upper_cy in -4..=1_i64 {
        assert!(
            !streamer
                .chunks()
                .contains_key(&ChunkCoord::new(0, upper_cy, 0)),
            "编辑热路径严禁向上同步物化封顶块 (0, {upper_cy}, 0)"
        );
    }
    assert_eq!(
        streamer
            .lighting
            .light()
            .sample_cell(deep_cc, [8, 12, 8])
            .unwrap()[3],
        0,
        "深地下 y=-80m 无自身岩顶洞室在首编时天光必须严格为 0（完全由未驻留程序化岩层遮挡）"
    );
    if let Some(deep_tile) = deep_out.updated_lights.iter().find(|t| t.coord == deep_cc) {
        assert!(
            !deep_tile.has_skylight,
            "深地下洞室推送的光照切片绝不得含天光"
        );
    }
    events.clear();
    streamer.wait_until_idle(&mut events);
    assert_eq!(
        streamer
            .lighting
            .light()
            .sample_cell(deep_cc, [8, 12, 8])
            .unwrap()[3],
        0,
        "poll()/wait_until_idle 收敛后深地下无自身岩顶洞室仍必须严格为 0 天光"
    );
    for upper_cy in -4..=1_i64 {
        assert!(
            !streamer
                .chunks()
                .contains_key(&ChunkCoord::new(0, upper_cy, 0)),
            "收敛后仍不得因天光计算拉起上方视觉 L0 块 (0, {upper_cy}, 0)"
        );
    }

    // 2. 跨块山顶开天窗贯通照亮底部 + 高空冷块封顶：
    //    仅加载下层洞室块 lower_cc = (2, -1, 2)（y = -16m..0m），上方地表块 upper_cc = (2, 0, 2)
    //    （base_height=32，y = 0..16m 全实心岩）完全不驻留于视觉 L0 集。
    let lower_cc = ChunkCoord::new(2, -1, 2);
    let upper_cc = ChunkCoord::new(2, 0, 2);
    streamer.update_focus(lower_cc, 0);
    events.clear();
    streamer.wait_until_idle(&mut events);
    assert!(streamer.chunks().contains_key(&lower_cc));
    assert!(!streamer.chunks().contains_key(&upper_cc));

    // 将 lower_cc 挖通至块顶（dy = 8..32，无自身顶盖），初始受未驻留 upper_cc 岩层遮挡 -> 天光为 0。
    let l_orig = lower_cc.origin_voxel().unwrap();
    let mut room_edits = Vec::new();
    for dz in 10..22_i64 {
        for dy in 8..32_i64 {
            for dx in 10..22_i64 {
                room_edits.push((
                    voxel::WorldVoxel::new(l_orig[0] + dx, l_orig[1] + dy, l_orig[2] + dz),
                    VoxelSample::AIR,
                ));
            }
        }
    }
    let _ = streamer.commit_vdb_edits(&room_edits).unwrap();
    assert_eq!(
        streamer
            .lighting
            .light()
            .sample_cell(lower_cc, [8, 10, 8])
            .unwrap()[3],
        0,
        "未开天窗时跨块受未驻留 upper_cc 岩层遮挡，底部洞室天光应为 0"
    );

    // 跨块在未驻留的 upper_cc = (2, 0, 2) 整块凿穿 6x6 天窗（dy = 0..32） -> 底部 lower_cc 立即贯通照亮至 15。
    let u_orig = upper_cc.origin_voxel().unwrap();
    let mut skylight_shaft = Vec::new();
    for dz in 13..19_i64 {
        for dy in 0..32_i64 {
            for dx in 13..19_i64 {
                skylight_shaft.push((
                    voxel::WorldVoxel::new(u_orig[0] + dx, u_orig[1] + dy, u_orig[2] + dz),
                    VoxelSample::AIR,
                ));
            }
        }
    }
    let _ = streamer.commit_vdb_edits(&skylight_shaft).unwrap();
    assert!(
        !streamer.chunks().contains_key(&upper_cc),
        "跨块冷开窗不应强行将 upper_cc 拉入视觉 L0"
    );
    assert_eq!(
        streamer
            .lighting
            .light()
            .sample_cell(lower_cc, [8, 10, 8])
            .unwrap()[3],
        15,
        "跨块高空凿穿山顶天窗后，底部 lower_cc 洞室正下方天光必须贯通升至 15"
    );

    // 在更高空冷块 (2, 3, 2)（不处于视觉 L0 内）搭建 1m 厚 32x32 封顶盖板 -> VDB 摘要立即挡住底部天光。
    let high_roof_cc = ChunkCoord::new(2, 3, 2);
    assert!(
        !streamer.chunks().contains_key(&high_roof_cc),
        "高空封顶块应处于视觉 L0 之外"
    );
    let hr_orig = high_roof_cc.origin_voxel().unwrap();
    let brick = VoxelSample {
        natural: voxel::NaturalSample::AIR,
        block: voxel::BlockId(1),
        liquid: voxel::LiquidId(0),
    };
    let mut roof_edits = Vec::new();
    for dy in 0..2_i64 {
        for dz in 0..32_i64 {
            for dx in 0..32_i64 {
                roof_edits.push((
                    voxel::WorldVoxel::new(hr_orig[0] + dx, hr_orig[1] + dy, hr_orig[2] + dz),
                    brick,
                ));
            }
        }
    }
    let _ = streamer.commit_vdb_edits(&roof_edits).unwrap();
    assert!(
        !streamer.chunks().contains_key(&high_roof_cc),
        "冷高空封顶编辑不应强行加载视觉 L0 块"
    );
    assert_eq!(
        streamer
            .lighting
            .light()
            .sample_cell(lower_cc, [8, 10, 8])
            .unwrap()[3],
        0,
        "头顶高空冷封顶盖板后，VDB 摘要必须立即使底部洞室天光归 0"
    );
    let _ = streamer.relight_dirty_chunks(&[lower_cc]);
    let tiles = streamer.lighting.light_mut().drain_unpushed_tile_updates();
    assert!(
        tiles.iter().all(|t| t.coord != lower_cc || !t.has_skylight),
        "无视觉 L0 高空封顶块时，VDB 摘要仍必须保持底部洞室 0 漏光"
    );
    assert_eq!(
        streamer
            .lighting
            .light()
            .sample_cell(lower_cc, [8, 10, 8])
            .unwrap()[3],
        0,
        "重算后底部洞室天光仍必须严格为 0"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn pruning_emits_light_unloaded_clears_full_collider_and_set_max_lod_zero_restores_full() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: 0,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
    );
    // 构造大视口 + High 质量 + root_radius=5，使 L0(0,-2,0) 在相机从 x=8m 横移到 x=72m（64m）后仍停留在 desired_l0，
    // 且后续切换 set_max_lod(0) 时仍严格留在交集 desired_l0 内，完整验证 Full -> pruned -> Full 闭环。
    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, 8.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 2,
        quality: LodQuality::High,
        root_radius: 5,
        viewport_height_px: 2160.0,
        fov_y_rad: 30.0_f32.to_radians(),
        ..LodViewParams::default()
    };
    let target = ChunkCoord::new(0, -2, 0);
    let mut events = Vec::new();
    streamer.update_view(make_view(8.0));
    streamer.wait_until_idle(&mut events);
    assert!(
        streamer.scheduling.lod_tree().contains_l0(target),
        "前置条件：近身时 L0(0,-2,0) 必须在 desired_l0"
    );
    assert!(
        streamer.chunks().contains_key(&target),
        "前置条件：近身时 L0(0,-2,0) 必须已驻留 ChunkData"
    );
    assert_eq!(
        streamer.delivered_field_mode(LodCoord::l0(target)),
        Some(crate::worldgen::TerrainFieldMode::Full)
    );
    let (d0, r0) = streamer.spatial_demand_counts();
    assert_eq!(d0, r0, "初始稳态 spatial_demand_counts 必须 0 欠账");

    // 横移 64m：target 离开 48m 近身域但仍留在 desired_l0，触发深腹剪枝。
    events.clear();
    streamer.update_view(make_view(72.0));
    streamer.wait_until_idle(&mut events);
    assert!(
        streamer.scheduling.lod_tree().contains_l0(target),
        "横移 64m 后 L0(0,-2,0) 仍应停留在 desired_l0 以验证原地剪枝路径"
    );
    assert!(
        streamer.is_l0_pruned_visual(target),
        "L0(0,-2,0) 离开近身域后必须转入深腹剪枝交付键"
    );
    assert!(
        !streamer.chunks().contains_key(&target),
        "原地剪枝后 L0(0,-2,0) 必须从视觉 chunks 卸载"
    );
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, WorldEvent::LightUnloaded(c) if *c == target)),
        "原地剪枝卸载 chunk 时必须正常发出 WorldEvent::LightUnloaded"
    );
    assert!(
        !streamer.collider().contains(target) && !streamer.physics.has_l0_geometry(target),
        "原地剪枝后必须清除旧 Full 碰撞槽，不得因 delivered 早退残留"
    );
    let (_, target_ready, target_has_geom, _, _) = streamer.probe_point_coverage([8.0, -24.0, 8.0]);
    assert!(target_ready, "剪枝空壳块在稳态下应判定为已交付");
    assert!(
        !target_has_geom,
        "剪枝空壳不得被 probe_point_coverage 误判为非空几何"
    );
    let (d1, r1) = streamer.spatial_demand_counts();
    assert_eq!(d1, r1, "横移剪枝稳态后 spatial_demand_counts 必须 0 欠账");

    // 切换 max_lod = 0：原剪枝块 L0(0,-2,0) 严格留在交集 desired_l0 内，且必须恢复为完整 Full 与驻留 ChunkData。
    events.clear();
    streamer.set_max_lod(0);
    streamer.wait_until_idle(&mut events);
    assert!(
        streamer.scheduling.lod_tree().contains_l0(target),
        "set_max_lod(0) 后原深腹剪枝块 L0(0,-2,0) 必须严格留在 desired_l0 交集中以验证原地恢复 Full"
    );
    assert!(
        !streamer.is_l0_pruned_visual(target),
        "set_max_lod(0) 后原剪枝块 L0(0,-2,0) 必须退出深腹剪枝态"
    );
    assert!(
        streamer.chunks().contains_key(&target),
        "set_max_lod(0) 后原剪枝块 L0(0,-2,0) 必须重新物化 ChunkData"
    );
    assert_eq!(
        streamer.delivered_field_mode(LodCoord::l0(target)),
        Some(crate::worldgen::TerrainFieldMode::Full),
        "set_max_lod(0) 后原剪枝块 L0(0,-2,0) 必须恢复为 Full 模式"
    );
    assert!(
        !streamer
            .scheduling
            .lod_tree()
            .desired_l0()
            .iter()
            .any(|&c| streamer.is_l0_pruned_visual(c)),
        "set_max_lod(0) 后任何活跃 L0 均不得遗留在深腹剪枝态"
    );
    for &c in streamer.scheduling.lod_tree().desired_l0() {
        assert_eq!(
            streamer.delivered_field_mode(LodCoord::l0(c)),
            Some(crate::worldgen::TerrainFieldMode::Full),
            "set_max_lod(0) 后活跃 L0 {c:?} 必须全部切回 Full 模式"
        );
    }
    let (d2, r2) = streamer.spatial_demand_counts();
    assert_eq!(
        d2, r2,
        "set_max_lod(0) 稳态后 spatial_demand_counts 必须 0 欠账"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn physics_release_and_shell_gen_arrival_keep_zero_undelivered_and_no_stale_full_slot() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: 0,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
    );
    let view = LodViewParams {
        camera_pos: [72.0, 8.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 2,
        quality: LodQuality::High,
        root_radius: 2,
        viewport_height_px: 2160.0,
        fov_y_rad: 30.0_f32.to_radians(),
        ..LodViewParams::default()
    };
    let mut events = Vec::new();
    streamer.update_view(view);
    streamer.wait_until_idle(&mut events);

    // 1. 远端仍在 desired_l0 的深腹剪枝块 (0, -2, 0)：施加物理保活后切为 Full 并建立碰撞槽；
    //    释放最后一份物理保活后立即退回剪枝空壳、清理旧 Full 碰撞槽、且 spatial_demand_counts 为 0 欠账。
    let deep_target = ChunkCoord::new(0, -2, 0);
    assert!(streamer.scheduling.lod_tree().contains_l0(deep_target));
    assert!(streamer.is_l0_pruned_visual(deep_target));

    let _ = streamer.retain_l0_collision(deep_target);
    events.clear();
    streamer.wait_until_idle(&mut events);
    assert!(streamer.is_chunk_collision_ready(deep_target));
    assert!(!streamer.is_l0_pruned_visual(deep_target));

    streamer.release_l0_collision(deep_target);
    events.clear();
    streamer.wait_until_idle(&mut events);
    assert!(
        streamer.is_l0_pruned_visual(deep_target),
        "释放最后一份远端物理保活后，远端深腹视觉 L0 必须切回深腹剪枝态"
    );
    assert!(
        !streamer.collider().contains(deep_target)
            && !streamer.physics.has_l0_geometry(deep_target),
        "切回剪枝空壳后不得残留旧 Full 碰撞槽"
    );

    // 2. 远端仍在 desired_l0 的跨地表+深腹 MacroShell L0 块 (0, -1, 0)：
    //    Shell 已交付且 Gen 到包后绝不得注册 Full 27 邻域闭包或覆写为 Full 模式。
    let shell_target = ChunkCoord::new(0, -1, 0);
    assert!(streamer.scheduling.lod_tree().contains_l0(shell_target));
    assert!(streamer.use_l0_macro_shell_mesh(shell_target));
    assert_eq!(
        streamer.delivered_field_mode(LodCoord::l0(shell_target)),
        Some(crate::worldgen::TerrainFieldMode::default_macro_shell()),
        "远端跨深洞 L0 块在 Gen 到包后必须保持 MacroShell 模式，不得被 Full 覆写"
    );
    assert!(
        !streamer.physics.has_l0_geometry(shell_target)
            && !streamer.residency.is_l0_mesh_closure_member(shell_target),
        "MacroShell L0 块绝不得在 Gen 到包后注册冗余 Full 27 邻域闭包"
    );

    let (d, r) = streamer.spatial_demand_counts();
    assert_eq!(d, r, "全流程收敛后 spatial_demand_counts 必须严格 0 欠账");
    streamer.shutdown().unwrap();
}

#[test]
fn mode_flip_survives_deadband_focus_move_and_stale_full_mesh_never_overwrites_shell() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: 0,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
    );
    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, 8.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 2,
        quality: LodQuality::High,
        root_radius: 2,
        viewport_height_px: 2160.0,
        fov_y_rad: 30.0_f32.to_radians(),
        ..LodViewParams::default()
    };

    // 1. 在 x=72m 收敛，使 L0(0,-1,0) 交付为 MacroShell，随后构造一个过时在途 Full 回包，
    //    确认 handle_done 复核当前有效目标场模式后绝不覆写已交付的 Shell 且不残留 Full 碰撞槽。
    let mut events = Vec::new();
    streamer.update_view(make_view(72.0));
    streamer.wait_until_idle(&mut events);
    let shell_c = ChunkCoord::new(0, -1, 0);
    let shell_lod = LodCoord::l0(shell_c);
    assert!(streamer.scheduling.lod_tree().contains_l0(shell_c));
    assert!(streamer.use_l0_macro_shell_mesh(shell_c));
    assert_eq!(
        streamer.delivered_field_mode(shell_lod),
        Some(crate::worldgen::TerrainFieldMode::default_macro_shell())
    );

    let stale_ticket = 999_999_u64;
    let rev = streamer.surface_input_rev(shell_c);
    streamer.scheduling.insert_in_flight_mesh(
        shell_c,
        InFlightL0Mesh {
            ticket: stale_ticket,
            key: DeliveryKey::L0Full { input_rev: rev },
            physics_producer: false,
        },
    );
    streamer.handle_done(super::super::WorkerDone::Mesh {
        coord: shell_c,
        ticket: stale_ticket,
        key: DeliveryKey::L0Full { input_rev: rev },
        geometry: Some(Arc::clone(&streamer.empty_geometry)),
    });
    assert_eq!(
        streamer.delivered_field_mode(shell_lod),
        Some(crate::worldgen::TerrainFieldMode::default_macro_shell()),
        "过时 Full 回包落地前必须复核当前有效场模式，严禁覆盖已切回的 Shell"
    );
    assert!(
        !streamer.physics.has_l0_geometry(shell_c) && !streamer.collider().contains(shell_c),
        "被拒绝的过时 Full 回包不得写入 l0_geometries 或 collider"
    );

    // 2. 验证 pending_lod.retain 在相机真实跨焦点格（x=95 -> 97，跨越 x=96m 边界）
    //    但仍在 8m 滞回死区内（near_field_moved == false）时，保留仅因场模式变更排队的粗块。
    events.clear();
    streamer.update_view(make_view(95.0));
    streamer.wait_until_idle(&mut events);
    let prev_focus = streamer.scheduling.focus_chunk();
    let prev_anchor = streamer.scheduling.near_field_anchor();
    assert_eq!(prev_focus.x, 5, "前置条件：x=95m 焦点格应为 x=5");
    assert_eq!(
        prev_anchor,
        Some([95.0, 8.0, 8.0]),
        "前置条件：从 72m 移至 95m 后 near_field_anchor 应刷新至 95m"
    );
    let mode_flip_coarse = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .find(|n| {
            n.level > 0
                && streamer.is_delivered(*n)
                && streamer.desired_lod_field_mode(*n)
                    == crate::worldgen::TerrainFieldMode::default_macro_shell()
        })
        .expect("应存在已交付的远距 MacroShell 粗块");
    streamer.set_in_flight_limits(1, 0);
    let mode_flip_node = streamer.delivered_node(mode_flip_coarse).unwrap();
    streamer.upsert_delivered(
        mode_flip_coarse,
        DeliveredNode::new(
            mode_flip_node
                .key
                .with_coarse_field_mode(crate::worldgen::TerrainFieldMode::Full),
            mode_flip_node.non_empty,
        ),
    );
    streamer.enqueue_pending_lod(mode_flip_coarse, streamer.scheduling.focus_chunk(), false);
    assert!(streamer.scheduling.pending_lod_contains(mode_flip_coarse));
    // 横移 2m（95m -> 97m）：真实跨过焦点格边界 x=96m（focus_chunk.x: 5 -> 6），同时保持在 8m 滞回死区内。
    streamer.update_view(make_view(97.0));
    assert_ne!(
        streamer.scheduling.focus_chunk(),
        prev_focus,
        "位移 95m -> 97m 必须真实跨过焦点格边界，确保进入 reconcile_view_inner 而非早退"
    );
    assert_eq!(
        streamer.scheduling.near_field_anchor(),
        prev_anchor,
        "位移 2m <= 8m 滞回死区，near_field_anchor 必须保持不变"
    );
    assert!(
        streamer.is_desired(mode_flip_coarse),
        "待测粗块跨格微移后仍应留在 desired 集合内"
    );
    assert!(
        streamer.scheduling.pending_lod_contains(mode_flip_coarse),
        "跨焦点格但在 8m 死区内的微移不得在 pending_lod.retain 中丢弃仅因场模式变更排队的粗块"
    );
    streamer.set_in_flight_limits(8, 8);
    events.clear();
    streamer.wait_until_idle(&mut events);
    let (d, r) = streamer.spatial_demand_counts();
    assert_eq!(
        d, r,
        "恢复构网槽并收敛后 spatial_demand_counts 必须严格 0 欠账"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn turnaround_flight_converges_with_zero_undelivered_target_chunks() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414e_5431,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 6,
            max_in_flight_mesh: 6,
            unload_hysteresis: 0,
            max_lod: 4,
        },
    );
    let make_view = |pos: [f32; 3]| LodViewParams {
        camera_pos: pos,
        camera_forward: [0.2474, -0.2182, -0.9437],
        max_lod: 4,
        quality: LodQuality::Medium,
        root_radius: 8,
        viewport_height_px: 1440.0,
        fov_y_rad: 45.0_f32.to_radians(),
        ..LodViewParams::default()
    };
    let mut events = Vec::new();
    let start = [8.0_f32, 15.5, 8.0];
    let dir = [0.2474_f32, 0.0, -0.9689];
    streamer.update_view(make_view(start));
    streamer.wait_until_idle(&mut events);
    // 0.5m 细步进单向飞行 + 折返（覆盖 8m 死区内外切换、staged_lod_modes 清理与表面免重构 spec 晋升），
    // 收敛后必须严格满足 undelivered_target_chunks == 0。
    for step in 1..=400 {
        let dist = step as f32 * 0.5;
        let pos = [start[0] + dir[0] * dist, start[1], start[2] + dir[2] * dist];
        streamer.update_view(make_view(pos));
        events.clear();
        streamer.poll(&mut events);
    }
    for step in (0..400).rev() {
        let dist = step as f32 * 0.5;
        let pos = [start[0] + dir[0] * dist, start[1], start[2] + dir[2] * dist];
        streamer.update_view(make_view(pos));
        events.clear();
        streamer.poll(&mut events);
    }
    events.clear();
    streamer.wait_until_idle(&mut events);
    let (desired, delivered) = streamer.spatial_demand_counts();
    if desired != delivered {
        let mut samples = Vec::new();
        for &lod in streamer.scheduling.lod_tree().desired() {
            if !streamer.is_target_delivered_desired(lod) {
                samples.push(format!(
                    "{lod:?} deliv={:?} staged={:?} desired_key={:?} l0_slot={} in_fl_l0={} in_fl_lod={} chunk={}",
                    streamer.delivered_key(lod),
                    streamer.staged_key(lod),
                    streamer.desired_delivery_key(lod),
                    lod.level == 0 && streamer.physics.has_l0_geometry(lod.coord),
                    lod.level == 0 && streamer.scheduling.has_in_flight_mesh(lod.coord),
                    lod.level > 0 && streamer.scheduling.has_in_flight_lod(lod),
                    lod.level == 0 && streamer.chunks().contains_key(&lod.coord),
                ));
                if samples.len() >= 10 {
                    break;
                }
            }
        }
        panic!(
            "turnaround 收敛后仍存在 {} 个未交付目标块 (desired={desired}, delivered={delivered}):\n{}",
            desired - delivered,
            samples.join("\n")
        );
    }
    streamer.shutdown().unwrap();
}

#[test]
fn coarse_mode_and_spec_bounce_without_poll_never_drops_producer() {
    // 复现路径：已交付 (MacroShell, old_spec) -> 切到 (Full, new_spec) 在途 -> 未 poll 立即折返 (MacroShell, new_spec)。
    // 撤掉异模式在途票据后必须按 (field_mode, spec, pending_refresh) 统一补排，杜绝 L1(0,-1,0) 卡在旧 spec。
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: -4,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 1,
        },
    );
    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, -1.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 3,
        viewport_height_px: 175.0,
        fov_y_rad: 90.0_f32.to_radians(),
        ..LodViewParams::default()
    };
    let target = LodCoord::new(1, ChunkCoord::new(0, -1, 0));
    let mut events = Vec::new();
    streamer.update_view(make_view(100.0));
    streamer.wait_until_idle(&mut events);
    assert!(
        streamer.is_desired(target),
        "前置条件：x=100 时 L1(0,-1,0) 必须在 desired 集合中"
    );
    let initial_spec = streamer.scheduling.lod_tree().transition_spec(target);
    assert_eq!(
        streamer.delivered_field_mode(target),
        Some(crate::worldgen::TerrainFieldMode::default_macro_shell()),
        "前置条件：x=100 时 L1(0,-1,0) 应为 MacroShell 模式"
    );

    // 充足槽位下连续两次 update_view(75) -> update_view(85)（中间不 poll）：
    // 先把 L1(0,-1,0) 切入 (Full, new_spec) 在途，再立刻折返回 (MacroShell, new_spec)。
    streamer.update_view(make_view(75.0));
    let mid_spec = streamer.scheduling.lod_tree().transition_spec(target);
    assert_eq!(
        streamer.desired_lod_field_mode(target),
        crate::worldgen::TerrainFieldMode::Full,
        "前置条件：x=75 时 L1(0,-1,0) 必须进入 Full 近身域"
    );
    assert!(
        streamer
            .scheduling
            .in_flight_lod_get(target)
            .is_some_and(|meta| {
                meta.key.field_mode() == crate::worldgen::TerrainFieldMode::Full
                    && meta.key.coarse_spec() == Some(mid_spec)
            }),
        "前置条件：update_view(75) 必须为 L1(0,-1,0) 派发 (Full, new_spec) 在途任务"
    );
    streamer.update_view(make_view(85.0));
    let expected_spec = streamer.scheduling.lod_tree().transition_spec(target);
    assert_eq!(
        expected_spec, mid_spec,
        "前置条件：x=85 折返后 L1(0,-1,0) 应维持与 x=75 相同的 new_spec"
    );
    assert_ne!(
        expected_spec, initial_spec,
        "前置条件：折返到 x=85 后 L1(0,-1,0) 的 TransitionSpec 必须相对 x=100 发生变化"
    );
    assert_eq!(
        streamer.desired_lod_field_mode(target),
        crate::worldgen::TerrainFieldMode::default_macro_shell(),
        "前置条件：x=85 时 L1(0,-1,0) 目标场模式必须回到 MacroShell"
    );

    events.clear();
    streamer.wait_until_idle(&mut events);
    assert_eq!(
        streamer.delivered_spec(target),
        Some(expected_spec),
        "折返收敛后 L1(0,-1,0) 必须收敛到最新 TransitionSpec，严禁因撤票漏补排停留在旧 spec"
    );
    assert_eq!(
        streamer.delivered_field_mode(target),
        Some(crate::worldgen::TerrainFieldMode::default_macro_shell()),
        "折返收敛后 L1(0,-1,0) 必须保持 MacroShell 模式"
    );
    let (desired, delivered) = streamer.spatial_demand_counts();
    assert_eq!(
        desired, delivered,
        "折返收敛后 spatial_demand_counts 必须严格 0 欠账"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn vdb_undo_folding_back_to_baseline_restores_macro_shell_and_clears_full_slot() {
    // 复现路径：远端 MacroShell L0(0,-1,0) 因邻块 (0,0,0) 在 (16,0,16) 放置方块临时切入 Full；
    // 随后 apply_vdb_undo 将 (0,0,0) 折叠回干净基线时，同步编辑交付必须严格遵循折叠后的 MacroShell 模式，
    // 不得撤掉 Shell 后误交付 Full 并残留旧 Full 碰撞槽。
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: -4,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
    );
    let view = LodViewParams {
        camera_pos: [72.0, 8.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 2,
        quality: LodQuality::High,
        root_radius: 2,
        viewport_height_px: 2160.0,
        fov_y_rad: 30.0_f32.to_radians(),
        ..LodViewParams::default()
    };
    let target = ChunkCoord::new(0, -1, 0);
    let target_lod = LodCoord::l0(target);
    let mut events = Vec::new();
    streamer.update_view(view);
    streamer.wait_until_idle(&mut events);
    assert!(streamer.scheduling.lod_tree().contains_l0(target));
    assert!(streamer.use_l0_macro_shell_mesh(target));
    assert_eq!(
        streamer.delivered_field_mode(target_lod),
        Some(crate::worldgen::TerrainFieldMode::default_macro_shell()),
        "前置条件：稳态下远端 L0(0,-1,0) 必须处于 MacroShell 模式"
    );
    assert!(
        !streamer.physics.has_l0_geometry(target) && !streamer.collider().contains(target),
        "前置条件：稳态 MacroShell L0(0,-1,0) 不应持有 Full 碰撞槽"
    );

    // 在世界体素 (16, 0, 16)（chunk (0,0,0) 底面 y=0，dirty_set 同时覆盖 (0,-1,0)）放置硬方块。
    let (_, undo) = streamer
        .commit_vdb_edits(&[(
            voxel::WorldVoxel::new(16, 0, 16),
            VoxelSample {
                block: BlockId(1),
                ..VoxelSample::AIR
            },
        )])
        .expect("放置方块应成功");
    events.clear();
    streamer.wait_until_idle(&mut events);
    assert!(
        !streamer.use_l0_macro_shell_mesh(target),
        "邻块变脏期间 L0(0,-1,0) 必须切为 Full 场模式"
    );
    assert_eq!(
        streamer.delivered_field_mode(target_lod),
        Some(crate::worldgen::TerrainFieldMode::Full),
        "邻块变脏稳态下 L0(0,-1,0) 应交付为 Full 模式"
    );

    // 撤销该方块，(0,0,0) 折叠回干净基线：L0(0,-1,0) 必须退回 MacroShell 并彻底释放旧 Full 碰撞槽。
    streamer
        .apply_vdb_undo(undo)
        .expect("apply_vdb_undo 应成功");
    events.clear();
    streamer.wait_until_idle(&mut events);
    assert!(
        streamer.use_l0_macro_shell_mesh(target),
        "撤销折叠回基线后 L0(0,-1,0) 目标场模式必须重新满足 MacroShell"
    );
    assert_eq!(
        streamer.delivered_field_mode(target_lod),
        Some(crate::worldgen::TerrainFieldMode::default_macro_shell()),
        "撤销折叠回基线后 L0(0,-1,0) 必须退回 MacroShell，不得被同步编辑交付覆写回 Full"
    );
    assert!(
        !streamer.physics.has_l0_geometry(target) && !streamer.collider().contains(target),
        "撤销退回 MacroShell 后旧 Full 碰撞槽与几何缓存必须彻底清除"
    );
    let (desired, delivered) = streamer.spatial_demand_counts();
    assert_eq!(
        desired, delivered,
        "撤销折叠收敛后 spatial_demand_counts 必须严格 0 欠账"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn out_of_view_deep_interior_undo_never_prunes_or_emits_phantom_mesh() {
    // 复现路径：对视距外纯岩块 L0(100,-10,0) 的世界体素 (3216,-304,16) 写入 AIR 后立即 apply_vdb_undo；
    // 折叠回干净基线时绝不得对非 desired L0 触发 reconcile_single_l0_field_mode，
    // 严禁写入 pruned_visual_l0 / delivered 或发出幽灵空 MeshReady。
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: -4,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 2,
        },
    );
    let view = LodViewParams {
        camera_pos: [72.0, 8.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 2,
        quality: LodQuality::High,
        root_radius: 2,
        viewport_height_px: 2160.0,
        fov_y_rad: 30.0_f32.to_radians(),
        ..LodViewParams::default()
    };
    let cold_coord = ChunkCoord::new(100, -10, 0);
    let cold_lod = LodCoord::l0(cold_coord);
    let mut events = Vec::new();
    streamer.update_view(view);
    streamer.wait_until_idle(&mut events);
    assert!(
        !streamer.scheduling.lod_tree().contains_l0(cold_coord),
        "前置条件：L0(100,-10,0) 必须位于当前视距外"
    );

    let (_, undo) = streamer
        .commit_vdb_edits(&[(voxel::WorldVoxel::new(3216, -304, 16), VoxelSample::AIR)])
        .expect("视距外纯岩块写入 AIR 应成功");
    events.clear();
    streamer.wait_until_idle(&mut events);

    events.clear();
    let _outcome = streamer
        .apply_vdb_undo(undo)
        .expect("视距外 apply_vdb_undo 应成功");
    streamer.wait_until_idle(&mut events);

    assert!(
        !streamer.is_l0_pruned_visual(cold_coord),
        "视距外纯岩块撤销折叠后绝不得进入深腹剪枝态"
    );
    assert!(
        !streamer.is_delivered(cold_lod),
        "视距外纯岩块撤销折叠后绝不得进入 delivered"
    );
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, WorldEvent::MeshReady { coord, .. } if *coord == cold_lod)),
        "视距外纯岩块撤销折叠后不得发出幽灵 MeshReady"
    );
    let (desired, delivered) = streamer.spatial_demand_counts();
    assert_eq!(
        desired, delivered,
        "视距外撤销后 spatial_demand_counts 必须保持严格 0 欠账"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn cold_load_matching_in_flight_coarse_ticket_is_preserved_across_anchor_move() {
    // 复现路径：冷加载 x=100 派发 L1(0,-1,0) 的 (MacroShell, NONE) 在途任务后，
    // 不 poll 即移至 x=110（触发 near_field_moved）；因目标仍为 (MacroShell, NONE) 且无刷新，
    // reconcile_near_field_mode_flips 必须保留原有效在途票据，不得因 current_mode == None 重复撤派。
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 42,
        base_height: -4,
        sea_level: -64,
        relief: 0.0,
        caves: true,
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 1024,
            unload_hysteresis: 0,
            max_lod: 1,
        },
    );
    let make_view = |cam_x: f32| LodViewParams {
        camera_pos: [cam_x, -1.0, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        max_lod: 1,
        quality: LodQuality::Medium,
        root_radius: 3,
        viewport_height_px: 175.0,
        fov_y_rad: 90.0_f32.to_radians(),
        ..LodViewParams::default()
    };
    let target = LodCoord::new(1, ChunkCoord::new(0, -1, 0));

    streamer.update_view(make_view(100.0));
    assert!(
        streamer.is_desired(target),
        "前置条件：x=100 时 L1(0,-1,0) 必须在 desired 中"
    );
    assert_eq!(
        streamer.scheduling.lod_tree().transition_spec(target),
        mesher::TransitionSpec::NONE,
        "前置条件：x=100 时 L1(0,-1,0) 的 spec 应为 NONE"
    );
    assert_eq!(
        streamer.desired_lod_field_mode(target),
        crate::worldgen::TerrainFieldMode::default_macro_shell(),
        "前置条件：x=100 时 L1(0,-1,0) 应为 MacroShell 模式"
    );
    assert!(!streamer.residency.lod_overlay().has_refresh(target));
    let initial_ticket = streamer
        .scheduling
        .in_flight_lod_get(target)
        .expect("前置条件：充足构网槽下 x=100 必须已为 L1(0,-1,0) 派发在途任务")
        .ticket;

    // 不 poll 直接移至 x=110（超过 8m 滞回，触发 near_field_moved）。
    streamer.update_view(make_view(110.0));
    assert!(
        streamer.is_desired(target),
        "前置条件：x=110 时 L1(0,-1,0) 仍必须在 desired 中"
    );
    assert_eq!(
        streamer.scheduling.lod_tree().transition_spec(target),
        mesher::TransitionSpec::NONE,
        "前置条件：x=110 时 L1(0,-1,0) 的 spec 仍应为 NONE"
    );
    assert_eq!(
        streamer.desired_lod_field_mode(target),
        crate::worldgen::TerrainFieldMode::default_macro_shell(),
        "前置条件：x=110 时 L1(0,-1,0) 仍应为 MacroShell 模式"
    );
    assert!(!streamer.residency.lod_overlay().has_refresh(target));
    let after_move_ticket = streamer
        .scheduling
        .in_flight_lod_get(target)
        .expect("有效匹配在途任务不得在跨锚点移动时被撤销")
        .ticket;
    assert_eq!(
        after_move_ticket, initial_ticket,
        "冷加载未交付但 (field_mode, spec, refresh_rev) 完全匹配的在途票据必须严格保持不变，严禁重复撤派"
    );

    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    let (desired, delivered) = streamer.spatial_demand_counts();
    assert_eq!(
        desired, delivered,
        "收敛后 spatial_demand_counts 必须严格 0 欠账"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn wait_until_idle_drains_more_than_two_empty_short_circuit_batches_without_in_flight_work() {
    // 复现纯高空 max_lod=0 半径 4（9^3 = 729 块 > 2 * 256 单轮空短路上限）：
    // 先冻结构网等待 729 块生成与光照排空，再解冻调 wait_until_idle，必须持续本地推进至完整收敛而不触发断言或卡死。
    let cfg = TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    };
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(cfg),
        StreamerConfig {
            max_in_flight_gen: 64,
            max_in_flight_mesh: 8,
            max_lod: 0,
            ..StreamerConfig::default()
        },
    );
    streamer.set_in_flight_limits(64, 0);
    let focus = ChunkCoord::new(0, 250, 0);
    streamer.update_view(LodViewParams::from_focus(
        focus,
        4,
        std::f32::consts::FRAC_PI_4,
        720.0,
        0,
        LodQuality::Medium,
    ));

    let mut events = Vec::new();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        streamer.poll_with_budget(&mut events, None);
        if streamer.scheduling.pending_gen_is_empty()
            && streamer.scheduling.is_in_flight_gen_empty()
            && streamer.lighting.pending_dirty_is_empty()
            && !streamer.lighting.light().has_unpushed_tiles()
            && streamer.scheduling.ready_mesh_len()
                > 2 * super::super::MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "等待纯空高空块进入 ready_mesh 超时: desired={}, ready={}, pending_gen={}, in_flight_gen={}, light_dirty={}, unpushed={}",
            streamer.scheduling.lod_tree().desired().len(),
            streamer.scheduling.ready_mesh_len(),
            streamer.scheduling.pending_gen_len(),
            streamer.scheduling.in_flight_gen_len(),
            streamer.lighting.pending_dirty_len(),
            streamer.lighting.light().has_unpushed_tiles(),
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        streamer.scheduling.ready_mesh_len()
            > 2 * super::super::MAX_EMPTY_SHORT_CIRCUIT_PER_DISPATCH,
        "前置条件：待短路纯空块数应超过两轮单次短路上限，当前 {}",
        streamer.scheduling.ready_mesh_len()
    );

    streamer.set_in_flight_limits(64, 8);
    streamer.wait_until_idle(&mut events);
    assert!(streamer.is_idle(), "解冻后 wait_until_idle 必须完整收敛");
    let (desired, delivered) = streamer.spatial_demand_counts();
    assert_eq!(
        desired, delivered,
        "729 块纯高空短路收敛后 spatial_demand_counts 必须 0 欠账"
    );
    streamer.shutdown().unwrap();
}

#[test]
fn node_shell_cache_hits_on_incremental_moves_and_matches_uncached_cut_and_diff() {
    use crate::LodContentBounds;
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 16, 2));
    let mut uncached_tree = LodTree::default();
    let mut prev_uncached_desired: std::collections::HashSet<LodCoord> =
        std::collections::HashSet::new();
    let shell_mode = TerrainFieldMode::default_macro_shell();
    let use_macro_shell = generator.config().caves;

    let build_content = |s: &WorldStreamer, view: LodViewParams| -> LodContentBounds {
        if view.max_lod == 0 {
            return LodContentBounds::unbounded();
        }
        let root_size_m = crate::collision::CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
        let gen_bounds = s.generator.content_bounds();
        let mut active = [None; 3];
        for (axis, slot) in active.iter_mut().enumerate() {
            let Some(gen_interval) = gen_bounds.axis(axis) else {
                continue;
            };
            let rc = (view.camera_pos[axis] / root_size_m).floor() as i64;
            let view_min_m = rc.saturating_sub(view.root_radius) as f32 * root_size_m;
            let view_max_m =
                (rc.saturating_add(view.root_radius).saturating_add(1)) as f32 * root_size_m;
            let camera_margin = (axis == 1).then_some((
                view.camera_pos[1] - CAMERA_ROOT_VERT_MARGIN_M,
                view.camera_pos[1] + CAMERA_ROOT_VERT_MARGIN_M,
            ));
            let dirty_interval = s.residency.lod_overlay().dirty_axis_bounds_in_range_m(
                axis,
                view_min_m,
                view_max_m,
                view.max_lod,
            );
            let merged = LodContentBounds::union_intervals_in_window(
                (view_min_m, view_max_m),
                [Some(gen_interval), dirty_interval, camera_margin],
            )
            .unwrap_or((0.0, 0.0));
            *slot = Some(merged);
        }
        LodContentBounds::from_axes(active[0], active[1], active[2])
    };

    // 预热初始视图，之后统计稳态 1.5m 移动/折返/降档恢复时的缓存命中率与 Cut/Diff 一致性。
    let initial = view_params(
        [8.0, 14.0, 8.0],
        [1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        4,
    );
    streamer.update_view(initial);
    let init_content = build_content(&streamer, initial);
    let init_anchor = streamer.scheduling.near_field_anchor();
    let _ = uncached_tree.update(initial, init_content, |node, min_m, max_m| {
        if !use_macro_shell
            || init_anchor.is_none_or(|a| WorldStreamer::is_box_in_near_field(a, min_m, max_m))
        {
            crate::lod_tree::NodeEval::from_class(
                generator.classify_lod_node_in_mode(node, TerrainFieldMode::Full),
            )
        } else {
            crate::lod_tree::NodeEval::from_class(
                generator.classify_lod_node_in_mode(node, shell_mode),
            )
        }
    });
    assert_eq!(
        streamer.scheduling.lod_tree().desired(),
        uncached_tree.desired()
    );
    prev_uncached_desired.clone_from(uncached_tree.desired());

    streamer.scheduling.reset_node_shell_cache_counters();
    let mut positions: Vec<([f32; 3], u8)> = Vec::new();
    let mut pos = [8.0_f32, 14.0, 8.0];
    for _ in 0..24 {
        pos[0] += 1.5;
        positions.push((pos, MAX_LOD_LEVEL));
    }
    for _ in 0..10 {
        pos[0] -= 1.5;
        pos[2] += 1.5;
        positions.push((pos, MAX_LOD_LEVEL));
    }
    positions.push((pos, 0));
    positions.push(([pos[0] + 16.0, pos[1], pos[2]], 0));
    positions.push(([pos[0] + 16.0, pos[1], pos[2]], MAX_LOD_LEVEL));

    for (cam, max_lod) in positions {
        let view = view_params(cam, [1.0, 0.0, 0.0], max_lod, LodQuality::Medium, 4);
        streamer.update_view(view);
        let content = build_content(&streamer, view);
        let anchor = streamer.scheduling.near_field_anchor();
        let use_shell = max_lod > 0 && use_macro_shell;
        let uncached_diff = uncached_tree.update(view, content, |node, min_m, max_m| {
            if !use_shell
                || anchor.is_none_or(|a| WorldStreamer::is_box_in_near_field(a, min_m, max_m))
            {
                crate::lod_tree::NodeEval::from_class(
                    generator.classify_lod_node_in_mode(node, TerrainFieldMode::Full),
                )
            } else {
                crate::lod_tree::NodeEval::from_class(
                    generator.classify_lod_node_in_mode(node, shell_mode),
                )
            }
        });
        assert_eq!(
            streamer.scheduling.lod_tree().desired(),
            uncached_tree.desired(),
            "缓存路径与无缓存直接求值 Cut 在 {cam:?} (max_lod={max_lod}) 必须逐位一致"
        );
        let cached_added: std::collections::HashSet<LodCoord> = streamer
            .scheduling
            .last_cut_diff()
            .added
            .iter()
            .copied()
            .collect();
        let cached_removed: std::collections::HashSet<LodCoord> = streamer
            .scheduling
            .last_cut_diff()
            .removed
            .iter()
            .copied()
            .collect();
        let uncached_added: std::collections::HashSet<LodCoord> =
            uncached_diff.added.iter().copied().collect();
        let uncached_removed: std::collections::HashSet<LodCoord> =
            uncached_diff.removed.iter().copied().collect();
        assert_eq!(
            streamer.scheduling.last_cut_diff().added.len(),
            cached_added.len(),
            "缓存路径 diff.added 不得包含重复节点"
        );
        assert_eq!(
            streamer.scheduling.last_cut_diff().removed.len(),
            cached_removed.len(),
            "缓存路径 diff.removed 不得包含重复节点"
        );
        assert_eq!(
            cached_added, uncached_added,
            "缓存路径与无缓存直接求值 diff.added 在 {cam:?} (max_lod={max_lod}) 必须完全一致"
        );
        assert_eq!(
            cached_removed, uncached_removed,
            "缓存路径与无缓存直接求值 diff.removed 在 {cam:?} (max_lod={max_lod}) 必须完全一致"
        );
        for &n in &uncached_added {
            assert!(!prev_uncached_desired.contains(&n));
            assert!(streamer.scheduling.lod_tree().is_desired(n));
        }
        for &n in &uncached_removed {
            assert!(prev_uncached_desired.contains(&n));
            assert!(!streamer.scheduling.lod_tree().is_desired(n));
        }
        prev_uncached_desired.clone_from(uncached_tree.desired());
    }

    let (hits, misses) = {
        let (_, hits, misses, _) = streamer.scheduling.node_shell_cache_stats();
        (hits, misses)
    };
    assert!(
        hits > misses.saturating_mul(10),
        "增量移动与切换下节点分类缓存应大幅消除重复求值，实得 hits={hits}, misses={misses}"
    );
    streamer.shutdown_discard();
}

#[test]
fn node_shell_cache_never_masks_dynamic_edits_or_undo_collapse() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 16, 2));
    let brick = brick_id();
    let shell_mode = TerrainFieldMode::default_macro_shell();

    let view = view_params(
        [8.0, 14.0, 8.0],
        [1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        3,
    );
    streamer.update_view(view);
    let _ = wait_idle(&mut streamer);

    // 1. 选定一个位于局部谷地上空、未命中全局高空早退而是实际落入热缓存的纯空气节点。
    let air_coord = (0_i64..=2)
        .flat_map(|cy| {
            (-8_i64..=8).flat_map(move |cx| (-8_i64..=8).map(move |cz| ChunkCoord::new(cx, cy, cz)))
        })
        .find(|&c| {
            let node = LodCoord::l0(c);
            generator
                .try_classify_macro_shell_lod_node_analytic(node)
                .is_none()
                && generator
                    .classify_lod_node_in_mode(node, TerrainFieldMode::Full)
                    .is_air()
        })
        .expect("应存在需局部包络分类的纯空 L0 区块");
    let air_node = LodCoord::l0(air_coord);
    assert!(
        streamer
            .classify_lod_node_cached(air_node, TerrainFieldMode::Full)
            .is_air()
    );
    assert!(streamer.scheduling.node_shell_cache_hot_contains(air_node));

    // 2. 选定一个位于近身域之外且在 MacroShell 下被判为 AlwaysSolid 的深腹节点（优先选取落入局部热缓存的块）。
    let deep_candidates: Vec<ChunkCoord> = (6_i64..=12)
        .flat_map(|cx| (-5_i64..=-1).map(move |cy| ChunkCoord::new(cx, cy, 0)))
        .filter(|&c| {
            let node = LodCoord::l0(c);
            !streamer.is_lod_in_near_field(node)
                && generator
                    .classify_lod_node_in_mode(node, shell_mode)
                    .is_solid()
        })
        .collect();
    let deep_coord = deep_candidates
        .iter()
        .copied()
        .find(|&c| {
            generator
                .try_classify_macro_shell_lod_node_analytic(LodCoord::l0(c))
                .is_none()
        })
        .or_else(|| deep_candidates.first().copied())
        .expect("应存在远景 MacroShell 深腹 AlwaysSolid 区块");
    let deep_node = LodCoord::l0(deep_coord);
    assert!(
        streamer
            .classify_lod_node_cached(deep_node, shell_mode)
            .is_solid()
    );
    if generator
        .try_classify_macro_shell_lod_node_analytic(deep_node)
        .is_none()
    {
        assert!(streamer.scheduling.node_shell_cache_hot_contains(deep_node));
    }
    assert!(streamer.is_l0_deep_interior_pruned(deep_coord));

    let air_origin = air_coord.origin_voxel().unwrap();
    let deep_origin = deep_coord.origin_voxel().unwrap();
    let (_, air_undo) = streamer
        .commit_vdb_edits(&[(
            voxel::WorldVoxel::new(air_origin[0] + 16, air_origin[1] + 16, air_origin[2] + 16),
            voxel::VoxelSample {
                natural: voxel::NaturalSample::AIR,
                block: brick,
                liquid: voxel::LiquidId(0),
            },
        )])
        .expect("编辑纯空块应成功");
    let (_, deep_undo) = streamer
        .commit_vdb_edits(&[(
            voxel::WorldVoxel::new(
                deep_origin[0] + 16,
                deep_origin[1] + 16,
                deep_origin[2] + 16,
            ),
            voxel::VoxelSample::AIR,
        )])
        .expect("编辑深腹块应成功");

    assert!(
        streamer.residency.lod_overlay().has_dirty_in_node(air_node),
        "纯空块编辑必须击穿缓存并登记活跃脏叠层"
    );
    assert!(
        streamer
            .residency
            .lod_overlay()
            .has_dirty_in_node(deep_node),
        "深腹块编辑必须击穿缓存并登记活跃脏叠层"
    );
    assert!(
        !streamer.is_l0_deep_interior_pruned(deep_coord),
        "被编辑的深腹块绝不得继续被缓存剪枝"
    );

    // 撤销并等待折叠回基线均匀态。
    streamer
        .apply_vdb_undo(air_undo)
        .expect("撤销纯空块编辑应成功");
    streamer
        .apply_vdb_undo(deep_undo)
        .expect("撤销深腹块编辑应成功");
    let _ = wait_idle(&mut streamer);

    assert!(
        !streamer.residency.lod_overlay().has_dirty_in_node(air_node),
        "撤销纯空块编辑后应折叠清除活跃脏标记"
    );
    assert!(
        !streamer
            .residency
            .lod_overlay()
            .has_dirty_in_node(deep_node),
        "撤销深腹块编辑后应折叠清除活跃脏标记"
    );
    assert!(
        streamer.is_l0_deep_interior_pruned(deep_coord),
        "撤销深腹块编辑后应恢复 MacroShell 深腹剪枝判定"
    );
    streamer.shutdown_discard();
}

#[test]
fn node_shell_cache_stays_strictly_bounded_across_long_one_way_travel() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 8, 2));

    let mut pos = [8.0_f32, 14.0, 8.0];
    streamer.update_view(view_params(
        pos,
        [1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::Medium,
        2,
    ));
    let origin_probe = LodCoord::new(2, ChunkCoord::new(0, 0, 0));
    let _ = streamer.classify_lod_node_cached(origin_probe, TerrainFieldMode::Full);
    assert!(
        streamer
            .scheduling
            .node_shell_cache_hot_contains(origin_probe)
    );

    let mut peak_len = 0_usize;
    // 单向行进 2048m（跨越 8 个 L4 根格），验证离窗条目被实时回收且缓存不随距离线性增长。
    for _ in 0..128 {
        pos[0] += 16.0;
        streamer.update_view(view_params(
            pos,
            [1.0, 0.0, 0.0],
            MAX_LOD_LEVEL,
            LodQuality::Medium,
            2,
        ));
        let cache_len = streamer.scheduling.node_shell_cache_len();
        peak_len = peak_len.max(cache_len);
        assert!(cache_len <= ViewScheduler::NODE_SHELL_CACHE_CAP);
    }

    let (final_len, origin_still_cached) = (
        streamer.scheduling.node_shell_cache_len(),
        streamer.scheduling.node_shell_cache_contains(origin_probe),
    );
    assert!(
        !origin_still_cached,
        "单向移动 2048m 后起点根格的节点缓存条目必须已被回收"
    );
    assert!(
        final_len <= peak_len && final_len < 16_384,
        "small-view 长距离探索后节点缓存应紧随活跃视窗保持有界: final={final_len}, peak={peak_len}"
    );

    // 验证双世代硬上限即使在单根网格内强行灌入超量条目也绝不越界。
    ViewScheduler::verify_node_shell_cache_cap_for_test();

    // 验证 teardown 彻底释放节点缓存（从非空归零并清除 last_roots）。
    assert!(
        streamer.scheduling.node_shell_cache_len() > 0,
        "前置条件：teardown 前节点缓存应非空"
    );
    let storage = streamer.teardown_channels_and_take_storage();
    assert_eq!(
        streamer.scheduling.node_shell_cache_len(),
        0,
        "teardown 后节点缓存必须归零"
    );
    assert!(
        streamer.scheduling.node_shell_cache_last_roots_is_none(),
        "teardown 后 last_roots 必须清空"
    );
    drop(storage);
    drop(streamer);
}

#[test]
fn cold_loaded_uniform_dirty_fold_reconciles_far_field_coarse_and_l0_keys() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let shell_mode = TerrainFieldMode::default_macro_shell();
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 32, 2));
    let view = view_params(
        [8.0, 14.0, 8.0],
        [1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::High,
        4,
    );
    streamer.update_view(view);
    let _ = wait_idle(&mut streamer);

    // 1. 确定性挑选稳定处于粗叶区间的远场粗叶（已为 MaybeSurface，登记内部脏块不会改变其分类或触发拆分，
    //    且区分 Full / MacroShell），并选择不触及同层邻块边带的基线均匀 L0 区块，消除 HashSet 遍历随机性。
    let mut coarse_candidates: Vec<LodCoord> = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .filter(|&lod| {
            lod.level >= 2
                && !streamer.is_lod_in_near_field(lod)
                && generator
                    .classify_lod_node_in_mode(lod, shell_mode)
                    .may_have_surface()
                && generator.may_have_deep_caves_beyond_mouth(
                    lod,
                    crate::worldgen::DEFAULT_CAVE_MOUTH_DEPTH_VOXELS,
                )
        })
        .collect();
    coarse_candidates
        .sort_unstable_by_key(|lod| (lod.level, lod.coord.z, lod.coord.y, lod.coord.x));
    let (far_lod, dirty_coarse_c, coarse_base_chunk) = coarse_candidates
        .into_iter()
        .find_map(|lod| {
            let factor = 1_i64 << lod.level;
            for dz in 1..(factor - 1) {
                for dy in 1..(factor - 1) {
                    for dx in 1..(factor - 1) {
                        let c = ChunkCoord::new(
                            lod.coord.x * factor + dx,
                            lod.coord.y * factor + dy,
                            lod.coord.z * factor + dz,
                        );
                        let mut affects_sibling = false;
                        crate::lod_overlay::for_each_affected_lod(c, MAX_LOD_LEVEL, |a| {
                            if a.level == lod.level && a != lod {
                                affects_sibling = true;
                            }
                        });
                        if !affects_sibling && let Some(uni) = generator.classify_chunk_uniform(c) {
                            return Some((lod, c, Arc::new(ChunkData::uniform(uni))));
                        }
                    }
                }
            }
            None
        })
        .expect("应存在稳定处于粗叶区间且包含内部基线均匀 L0 的远场粗叶");

    // 2. 单独验证远场 L0 邻居在关联历史脏块冷加载折叠后立即由 L0Full 重对账回 L0Pruned。
    let far_l0_c = ChunkCoord::new(6, -5, 0);
    let far_l0_nb = ChunkCoord::new(6, -5, 1);
    assert!(!streamer.is_lod_in_near_field(LodCoord::l0(far_l0_c)));
    assert!(!streamer.is_lod_in_near_field(LodCoord::l0(far_l0_nb)));
    assert!(
        generator
            .classify_lod_node_in_mode(LodCoord::l0(far_l0_c), shell_mode)
            .is_solid()
    );
    assert!(
        generator
            .classify_lod_node_in_mode(LodCoord::l0(far_l0_nb), shell_mode)
            .is_solid()
    );
    let l0_base_uni = generator
        .classify_chunk_uniform(far_l0_c)
        .expect("cy = -5 深岩块必为基线均匀岩体");
    let l0_base_chunk = Arc::new(ChunkData::uniform(l0_base_uni));

    // 先仅对 far_lod 内部脏块执行真实 wait_idle，验证远场粗叶确以 Full 交付。
    streamer
        .residency
        .register_dirty_for_test(dirty_coarse_c, MAX_LOD_LEVEL);
    streamer.reconcile_view(view, true);
    let _ = wait_idle(&mut streamer);

    assert!(
        streamer.scheduling.lod_tree().is_desired(far_lod),
        "far_lod 应保持在期望切面内"
    );
    assert_eq!(
        streamer.delivered_key(far_lod).map(DeliveryKey::field_mode),
        Some(TerrainFieldMode::Full),
        "脏覆盖未折叠前远场粗叶必须按 Full 交付"
    );

    // 模拟 far_l0_c 尚未回包但邻居 far_l0_nb 因 3x3x3 邻域脏标记已先按 L0Full 交付。
    streamer
        .residency
        .register_dirty_for_test(far_l0_c, MAX_LOD_LEVEL);
    streamer.reconcile_view_inner(view, true, false);
    assert!(
        streamer.scheduling.lod_tree().contains_l0(far_l0_c)
            && streamer.scheduling.lod_tree().contains_l0(far_l0_nb),
        "脏覆盖未折叠前 far_l0_c 及其邻块应强制裂入 desired_l0()"
    );
    let nb_full_key = streamer.desired_delivery_key(LodCoord::l0(far_l0_nb));
    assert!(
        matches!(nb_full_key, DeliveryKey::L0Full { .. }),
        "脏覆盖未折叠前远场 L0 邻块目标键必为 L0Full"
    );
    let nb_stamp = L0GeometryStamp::new(streamer.surface_input_rev(far_l0_nb));
    streamer.install_complete_l0_slot(
        far_l0_nb,
        &Arc::clone(&streamer.empty_geometry),
        nb_stamp,
        true,
        false,
    );
    streamer.upsert_delivered(
        LodCoord::l0(far_l0_nb),
        DeliveredNode::new(nb_full_key, false),
    );

    // 模拟远端供给与 L0 冷加载回包触发 maybe_fold_loaded_uniform_dirty。
    for (coord, data, keep_supply) in [
        (dirty_coarse_c, coarse_base_chunk, true),
        (far_l0_c, l0_base_chunk, false),
    ] {
        if keep_supply {
            streamer.residency.insert_supply_ref_for_test(coord, 1);
        }
        let ticket = streamer.scheduling.alloc_ticket();
        streamer.scheduling.insert_in_flight_gen(coord, ticket);
        let summary = (!keep_supply)
            .then(|| crate::lighting::ChunkLightSummary::extract(&data, &streamer.content));
        streamer.handle_done(WorkerDone::Gen {
            coord,
            ticket,
            data,
            summary,
        });
        if keep_supply {
            streamer.residency.remove_supply_ref_for_test(coord);
            streamer.residency.remove_supply_for_test(coord);
        }
    }
    let _ = wait_idle(&mut streamer);

    assert!(!streamer.residency.lod_overlay().has_dirty_in_node(far_lod));
    assert_eq!(
        streamer.desired_delivery_key(far_lod).field_mode(),
        shell_mode
    );
    assert_eq!(
        streamer.delivered_key(far_lod),
        Some(streamer.desired_delivery_key(far_lod)),
        "冷加载折叠后远场粗叶必须立即重对账回 MacroShell，不得残留 Full"
    );
    for l0_c in [far_l0_c, far_l0_nb] {
        assert_eq!(
            streamer.desired_delivery_key(LodCoord::l0(l0_c)),
            DeliveryKey::L0Pruned {
                field_mode: shell_mode
            }
        );
        assert_eq!(
            streamer.delivered_key(LodCoord::l0(l0_c)),
            Some(streamer.desired_delivery_key(LodCoord::l0(l0_c))),
            "冷加载折叠后远场深腹 L0 ({l0_c:?}) 必须立即重对账回 L0Pruned，不得残留 L0Full"
        );
    }

    // 再跨 8m 近场锚点滞回移动，确认收敛后全部期望节点均无交付键漂移。
    streamer.update_view(view_params(
        [17.0, 14.0, 8.0],
        [1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::High,
        4,
    ));
    let _ = wait_idle(&mut streamer);
    for &lod in streamer.scheduling.lod_tree().desired() {
        assert_eq!(
            streamer.delivered_key(lod),
            Some(streamer.desired_delivery_key(lod)),
            "锚点平移收敛后节点 {lod:?} 交付键必须严格对齐目标"
        );
    }
    streamer.shutdown_discard();
}

#[test]
fn gen_fold_to_l0_pruned_skips_chunks_and_light_and_wakes_waiting_physics_neighbor() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let shell_mode = TerrainFieldMode::default_macro_shell();
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 32, 2));
    let view = view_params(
        [8.0, 14.0, 8.0],
        [1.0, 0.0, 0.0],
        MAX_LOD_LEVEL,
        LodQuality::High,
        4,
    );
    streamer.update_view(view);
    let _ = wait_idle(&mut streamer);

    // 远场深岩 L0（MacroShell 判为 AlwaysSolid）作为残留历史脏块强制裂入 desired_l0，
    // 紧邻的 phys_nb 作为物理保活块仅缺 pruned_c 一块数据。
    let pruned_c = ChunkCoord::new(6, -5, 0);
    let phys_nb = ChunkCoord::new(6, -5, 1);
    assert!(!streamer.is_lod_in_near_field(LodCoord::l0(pruned_c)));
    assert!(
        generator
            .classify_lod_node_in_mode(LodCoord::l0(pruned_c), shell_mode)
            .is_solid()
    );
    let base_uni = generator
        .classify_chunk_uniform(pruned_c)
        .expect("cy = -5 深岩块必为基线均匀岩体");
    let base_chunk = Arc::new(ChunkData::uniform(base_uni));

    streamer
        .residency
        .register_dirty_for_test(pruned_c, MAX_LOD_LEVEL);
    streamer.reconcile_view_inner(view, true, false);
    assert!(streamer.scheduling.lod_tree().contains_l0(pruned_c));

    // 仅给 phys_nb 的其余 26 个邻域槽位补齐数据，留下 pruned_c 作为唯一缺失供给。
    for dz in -1_i64..=1 {
        for dy in -1_i64..=1 {
            for dx in -1_i64..=1 {
                let nb = phys_nb.offset(dx, dy, dz).unwrap();
                if nb == pruned_c || streamer.residency.has_chunk(nb) {
                    continue;
                }
                let data = Arc::new(generator.generate_chunk(nb));
                streamer.residency.insert_supply_for_test(nb, data);
            }
        }
    }
    streamer.physics.insert_demand_for_test(phys_nb, 1);
    streamer.schedule_l0_mesh(phys_nb, true);
    assert!(
        streamer.scheduling.needs_mesh_contains(phys_nb)
            && !streamer.scheduling.ready_mesh_contains(phys_nb),
        "前置条件：phys_nb 必须正在等待唯一缺失块 pruned_c"
    );
    assert!(streamer.residency.has_supply_ref(pruned_c));
    assert!(!streamer.residency.has_chunk(pruned_c));

    let ticket = streamer.scheduling.alloc_ticket();
    streamer.scheduling.insert_in_flight_gen(pruned_c, ticket);
    let summary = crate::lighting::ChunkLightSummary::extract(&base_chunk, &streamer.content);
    streamer.handle_done(WorkerDone::Gen {
        coord: pruned_c,
        ticket,
        data: base_chunk,
        summary: Some(summary),
    });

    assert!(
        !streamer.residency.has_chunk(pruned_c),
        "经 Gen 回包折叠为 L0Pruned 后绝不得写入视觉 chunks"
    );
    assert!(
        streamer.light_sample_at(pruned_c, [0, 0, 0]).is_none(),
        "经 Gen 回包折叠为 L0Pruned 后绝不得写入 light"
    );
    assert!(
        streamer.scheduling.ready_mesh_contains(phys_nb)
            && !streamer.scheduling.needs_mesh_contains(phys_nb),
        "pruned_c 折叠剪枝后仍必须唤醒等待其数据的物理保活邻块 phys_nb"
    );

    let _ = wait_idle(&mut streamer);
    assert_eq!(
        streamer.chunk_collision_readiness(phys_nb),
        AabbCollisionReadiness::Ready
    );
    assert!(streamer.is_l0_pruned_visual(pruned_c));
    assert!(!streamer.residency.has_chunk(pruned_c));
    assert!(streamer.light_sample_at(pruned_c, [0, 0, 0]).is_none());

    streamer.release_l0_collision(phys_nb);
    assert!(
        !streamer.residency.has_supply_chunk(pruned_c)
            && !streamer.residency.has_supply_ref(pruned_c),
        "物理保活释放后供给缓存与引用计数必须彻底回收"
    );
    streamer.shutdown_discard();
}

#[test]
fn gen_supply_only_fold_releases_last_refcount_without_orphan_supply_chunk() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let shell_mode = TerrainFieldMode::default_macro_shell();
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 32, 2));
    // High 质量 720p 45° FOV 下 L1 拆分半径约 193.1m；相机置于 x=-2.0, y=-144.0 时，
    // L1(5,-5,0) [160..192m) 裂出 L0 inner_c=(11,-9,0)，而紧邻的 L1(6,-5,0) [192..224m)
    // 距离 194m > 193.1m，即使含脏块也保持为未裂开 L1 叶子，使 outer_c=(12,-9,0) 天然处于 desired_l0 之外。
    let view = view_params_vh(
        [-2.0, -144.0, 8.0],
        [1.0, 0.0, 0.0],
        400.0,
        MAX_LOD_LEVEL,
        LodQuality::High,
        4,
    );
    let inner_c = ChunkCoord::new(11, -9, 0);
    let outer_c = ChunkCoord::new(12, -9, 0);
    let base_uni = generator
        .classify_chunk_uniform(outer_c)
        .expect("outer_c 深岩块必为基线均匀岩体");
    let base_chunk = Arc::new(ChunkData::uniform(base_uni));

    streamer
        .residency
        .register_dirty_for_test(outer_c, MAX_LOD_LEVEL);
    streamer.reconcile_view_inner(view, true, false);

    assert!(!streamer.is_lod_in_near_field(LodCoord::l0(inner_c)));
    assert!(
        generator
            .classify_lod_node_in_mode(LodCoord::l0(inner_c), shell_mode)
            .is_solid()
    );
    assert!(
        streamer.scheduling.lod_tree().contains_l0(inner_c),
        "inner_c 应落入 L1 裂开后的 desired_l0()"
    );
    assert!(
        !streamer.scheduling.lod_tree().contains_l0(outer_c),
        "outer_c 应位于未裂开 L1 叶子内（不在 desired_l0()）"
    );
    assert_eq!(
        streamer.desired_delivery_key(LodCoord::l0(inner_c)),
        DeliveryKey::L0Full {
            input_rev: streamer.surface_input_rev(inner_c)
        }
    );

    streamer.clear_pending_gen();
    streamer.scheduling.clear_needs_mesh_for_test();
    streamer.scheduling.clear_ready_mesh_for_test();
    streamer.residency.clear_closures_and_supply_refs_for_test();
    streamer.schedule_l0_mesh(inner_c, false);
    assert_eq!(streamer.residency.supply_ref_get(outer_c), Some(&1));

    // 纯供给 Gen 回包（summary = None）：折叠后 inner_c 转为 L0Pruned 并撤销对 outer_c 的最后一份引用。
    let ticket = streamer.scheduling.alloc_ticket();
    streamer.scheduling.insert_in_flight_gen(outer_c, ticket);
    streamer.handle_done(WorkerDone::Gen {
        coord: outer_c,
        ticket,
        data: base_chunk,
        summary: None,
    });

    assert!(
        !streamer.residency.has_supply_ref(outer_c),
        "纯供给折叠后应撤销 inner_c 的唯一供给引用"
    );
    assert!(
        !streamer.residency.has_supply_chunk(outer_c),
        "最后一份引用撤空后 l0_supply_chunks 绝不得残留无引用 outer_c"
    );
    assert!(!streamer.residency.has_chunk(outer_c));
    assert!(streamer.light_sample_at(outer_c, [0, 0, 0]).is_none());
    let _ = wait_idle(&mut streamer);
    assert_eq!(
        streamer.delivered_key(LodCoord::l0(inner_c)),
        Some(DeliveryKey::L0Pruned {
            field_mode: shell_mode
        })
    );
    streamer.shutdown_discard();
}

#[test]
fn near_field_anchor_incremental_flip_converges_without_mode_drift() {
    let generator = TerrainGenerator::new(TerrainConfig::default());
    let mut streamer = WorldStreamer::new(generator, lod_config(MAX_LOD_LEVEL, 32, 2));

    let waypoints = [
        [8.0_f32, 14.0, 8.0],
        [20.0, 14.0, 8.0],
        [36.0, 14.0, 12.0],
        [18.0, 14.0, 8.0],
        [52.0, 14.0, -8.0],
    ];
    for pos in waypoints {
        streamer.update_view(view_params(
            pos,
            [1.0, 0.0, 0.0],
            MAX_LOD_LEVEL,
            LodQuality::Medium,
            2,
        ));
        let _ = wait_idle(&mut streamer);
        for &lod in streamer.scheduling.lod_tree().desired() {
            let target = streamer.desired_delivery_key(lod);
            assert_eq!(
                streamer.delivered_key(lod),
                Some(target),
                "近场锚点增量切换至 {pos:?} 并收敛后，节点 {lod:?} 交付键必须严格对齐目标"
            );
        }
    }
    streamer.shutdown_discard();
}
