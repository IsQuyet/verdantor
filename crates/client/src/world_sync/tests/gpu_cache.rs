use bevy::render::MainWorld;
use bevy::render::mesh::RenderMesh;
use bevy::render::render_asset::RenderAssets;

use super::super::*;
use super::harness::{SyncHarness, sample_geometry, sample_packed};

#[test]
fn gpu_lru_parks_hidden_restores_same_arc_invalidates_new_arc_and_clears() {
    let mut h = SyncHarness::new(false);

    let coord = LodCoord::new(1, ChunkCoord::new(2, 0, -1));
    let cached_arc = sample_geometry();
    h.finish_pack_arc(coord, &cached_arc);
    h.step_ecs();
    let orig_entity = h.sync.installed[&coord].entity;
    assert_eq!(h.sync.visible_mesh_count(), 1);
    let packed_bytes = h.sync.installed[&coord].gpu_bytes;
    assert_eq!(h.sync.resident_gpu_bytes(), packed_bytes);

    // 卸载时上游仍持有强引用 -> 隐藏泊入 GPU LRU，不销毁实体与网格；resident_gpu_bytes 必须仍计入。
    h.sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
    h.step_ecs();
    assert_eq!(h.sync.visible_mesh_count(), 0);
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);
    assert_eq!(h.sync.resident_gpu_bytes(), packed_bytes);
    assert_eq!(
        *h.world.entity(orig_entity).get::<Visibility>().unwrap(),
        Visibility::Hidden
    );

    // 上游折返返回同一 Arc -> 直接 O(1) 恢复原实体并切回 Visibility::Inherited（零打包）。
    h.sync.apply_world_event(WorldEvent::MeshReady {
        coord,
        geometry: Arc::clone(&cached_arc),
    });
    assert!(
        h.sync.pending_pack.is_empty(),
        "GPU LRU 命中不得重新入队打包"
    );
    h.step_ecs();
    assert_eq!(h.sync.installed[&coord].entity, orig_entity);
    assert_eq!(h.sync.gpu_lru_restores_total, 1);
    assert_eq!(
        *h.world.entity(orig_entity).get::<Visibility>().unwrap(),
        Visibility::Inherited
    );

    // 再次泊入后，上游发来新编辑后的不同 Arc -> 淘汰旧缓存实体并走新打包路径。
    h.sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
    h.step_ecs();
    let edited_arc = sample_geometry();
    h.sync.apply_world_event(WorldEvent::MeshReady {
        coord,
        geometry: Arc::clone(&edited_arc),
    });
    assert!(h.sync.pending_pack.contains_key(&coord));
    h.step_ecs();
    assert!(
        h.world.get_entity(orig_entity).is_err(),
        "新 Arc 到达后旧缓存实体必须销毁"
    );

    // 再次安装并泊入后执行 clear_all -> 零 TerrainChunk 实体与 Mesh 资产残留。
    h.finish_pack_arc(coord, &edited_arc);
    h.step_ecs();
    h.sync.apply_world_event(WorldEvent::MeshUnloaded(coord));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);

    h.clear_all();
    assert!(h.sync.gpu_lru.entries.is_empty());
    assert_eq!(h.world.resource::<Assets<Mesh>>().len(), 0);
    let mut q = h.world.query_filtered::<Entity, With<TerrainChunk>>();
    assert_eq!(q.iter(&h.world).count(), 0);
}

#[test]
fn cpu_mesh_cache_bytes_reports_real_streamer_mesh_lru_bytes() {
    let mut streamer = WorldStreamer::new(
        TerrainGenerator::new(TerrainConfig::default()),
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    );
    let mut events = Vec::new();
    let origin = ChunkCoord::new(0, 0, 0);
    streamer.update_focus(origin, 2);
    streamer.wait_until_idle(&mut events);

    let mut sync = WorldSyncState::new(false);
    sync.last_stats = streamer.stats();
    assert_eq!(
        sync.cpu_mesh_cache_bytes(),
        sync.last_stats.mesh_cache_bytes
    );

    // 向 +X 移动使部分边缘网格离开当前 Render Cut 并落入 CPU MeshLruCache，验证直接上报真实字节数。
    events.clear();
    streamer.update_focus(ChunkCoord::new(4, 0, 0), 2);
    streamer.wait_until_idle(&mut events);
    sync.last_stats = streamer.stats();
    assert!(sync.last_stats.mesh_cache_bytes > 0);
    assert_eq!(
        sync.cpu_mesh_cache_bytes(),
        sync.last_stats.mesh_cache_bytes
    );
}

#[test]
fn mesh_inventory_skips_traversal_when_no_consumer_and_collects_on_demand() {
    let mut h = SyncHarness::new(false);

    let coord = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    let packed = sample_packed();
    let expected_gpu_bytes = packed.stats.gpu_bytes;
    h.install_fresh(coord, packed);
    h.step_ecs();
    assert_eq!(h.sync.resident_gpu_bytes(), expected_gpu_bytes);

    // 再安装一块进入待替换批次暂留与一块泊入 gpu_lru：resident_gpu_bytes 必须严格覆盖全部驻留网格。
    let sup_coord = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    let sup_packed = sample_packed();
    let sup_bytes = sup_packed.stats.gpu_bytes;
    h.install_fresh(sup_coord, sup_packed);
    h.step_ecs();
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(LodCoord::l0(ChunkCoord::new(2, 0, 0)), sample_geometry())],
            unload: vec![sup_coord],
        }));
    assert_eq!(h.sync.superseded_count(), 1);

    let lru_coord = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
    let lru_arc = sample_geometry();
    let lru_bytes = h.finish_pack_arc(lru_coord, &lru_arc);
    h.step_ecs();
    h.sync
        .apply_world_event(WorldEvent::MeshUnloaded(lru_coord));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);
    assert_eq!(
        h.sync.resident_gpu_bytes(),
        expected_gpu_bytes + sup_bytes + lru_bytes
    );

    let telemetry = Arc::new(RenderTelemetry::default());
    let mut mw = MainWorld::default();
    *mw = h.world;
    let mut render_world = World::new();
    render_world.insert_resource(mw);
    render_world.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)));
    render_world.init_resource::<ExtractedTerrainMeshes>();
    render_world.insert_resource(RenderAssets::<RenderMesh>::default());

    let mut extract_sched = Schedule::new(ExtractSchedule);
    extract_sched.add_systems(extract_terrain_meshes);
    let mut render_sched = Render::base_schedule();
    render_sched.add_systems(collect_render_metrics);

    // 1. 无活跃消费者（HUD 隐藏 + 非基准 + 非录制）：连续多帧执行零次全量地形网格盘点遍历，且 fresh 为 false。
    for _ in 0..5 {
        extract_sched.run(&mut render_world);
        render_sched.run(&mut render_world);
        let extracted = render_world.resource::<ExtractedTerrainMeshes>();
        assert!(!extracted.collect_inventory);
        assert!(extracted.meshes.is_empty());
        assert!(!telemetry.gpu_geom_bytes_is_fresh());
    }
    assert_eq!(telemetry.mesh_inventory_passes(), 0);

    // 2. HUD 打开时：按需执行地形网格提取并置位 gpu_geom_bytes_fresh=true。
    telemetry.set_hud_inventory_active(true);
    extract_sched.run(&mut render_world);
    render_sched.run(&mut render_world);
    {
        let extracted = render_world.resource::<ExtractedTerrainMeshes>();
        assert!(extracted.collect_inventory);
        assert_eq!(extracted.meshes.len(), 3);
    }
    assert_eq!(telemetry.mesh_inventory_passes(), 1);
    assert!(telemetry.gpu_geom_bytes_is_fresh());

    // 3. HUD 再次隐藏：立即使 gpu_geom_bytes_fresh=false，开启基准继续盘点，基准结束后停止盘点并清 fresh。
    telemetry.set_hud_inventory_active(false);
    assert!(!telemetry.gpu_geom_bytes_is_fresh());
    telemetry.set_bench_inventory_active(true);
    extract_sched.run(&mut render_world);
    render_sched.run(&mut render_world);
    assert_eq!(telemetry.mesh_inventory_passes(), 2);
    assert!(telemetry.gpu_geom_bytes_is_fresh());

    telemetry.set_bench_inventory_active(false);
    assert!(!telemetry.gpu_geom_bytes_is_fresh());
    extract_sched.run(&mut render_world);
    render_sched.run(&mut render_world);
    assert_eq!(telemetry.mesh_inventory_passes(), 2);
    assert!(!telemetry.gpu_geom_bytes_is_fresh());
    assert!(
        render_world
            .resource::<ExtractedTerrainMeshes>()
            .meshes
            .is_empty()
    );
}

#[test]
fn resident_gpu_bytes_conserves_across_restored_and_pending_despawn_backlog() {
    let mut h = SyncHarness::new(false);

    // 1. 安装 4 个带 Arc 的区块并卸载入 gpu_lru，再同时命中返回使其跨帧滞留于 pending_install(Restored)。
    let arcs: Vec<_> = (0..4).map(|_| sample_geometry()).collect();
    for (i, arc) in arcs.iter().enumerate() {
        let coord = LodCoord::new(1, ChunkCoord::new(i as i64, 0, 0));
        h.finish_pack_arc(coord, arc);
    }
    // 单帧预算 3 个：先分 2 帧安装全部 4 个。
    h.step_ecs();
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());
    h.step_ecs();
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());
    assert_eq!(h.sync.installed.len(), 4);

    for i in 0..4 {
        h.sync
            .apply_world_event(WorldEvent::MeshUnloaded(LodCoord::new(
                1,
                ChunkCoord::new(i, 0, 0),
            )));
    }
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 4);
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());

    for (i, arc) in arcs.iter().enumerate() {
        h.sync.apply_world_event(WorldEvent::MeshReady {
            coord: LodCoord::new(1, ChunkCoord::new(i as i64, 0, 0)),
            geometry: Arc::clone(arc),
        });
    }
    assert_eq!(h.sync.pending_install.len(), 4);
    // 预算 3 个 -> 第 1 帧恢复 3 个，剩 1 个 Restored 跨帧滞留于 pending_install。
    h.step_ecs();
    assert_eq!(h.sync.pending_install.len(), 1);
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());
    h.step_ecs();
    assert!(h.sync.pending_install.is_empty());
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());

    // 2. 安装 15 个无弱引用快并全部卸载，制造 >12 个 pending_despawn 跨帧积压。
    for i in 0..15 {
        h.install_fresh(LodCoord::l0(ChunkCoord::new(i, 0, 1)), sample_packed());
    }
    for _ in 0..5 {
        h.step_ecs();
        assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());
    }
    assert!(h.sync.pending_install.is_empty());

    for i in 0..15 {
        h.sync
            .apply_world_event(WorldEvent::MeshUnloaded(LodCoord::l0(ChunkCoord::new(
                i, 0, 1,
            ))));
    }
    assert_eq!(h.sync.pending_despawn_count(), 15);
    // 第 1 帧受 INTERACTIVE_DESPAWN_CAP=12 限制保留 >=3 个跨帧积压实体，守恒值必须仍与存活实体精确相等。
    h.step_ecs();
    assert!(h.sync.pending_despawn_count() >= 3);
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());

    // 排空剩余 pending_despawn 后继续精确相等。
    h.step_ecs();
    assert_eq!(h.sync.pending_despawn_count(), 0);
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());
}

#[test]
fn clear_all_removes_only_tracked_terrain_meshes_and_preserves_unrelated_meshes() {
    let mut h = SyncHarness::new(false);

    // 非地形 Mesh 资产与非地形实体（模拟 Gizmo / 预览网格）。
    let non_terrain_handle = h
        .world
        .resource_mut::<Assets<Mesh>>()
        .add(Mesh::from(Cuboid::default()));
    let non_terrain_entity = h
        .world
        .spawn((Transform::default(), Mesh3d(non_terrain_handle.clone())))
        .id();

    let mut terrain_handles = Vec::new();

    // 1. installed
    let c_inst = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    h.install_fresh(c_inst, sample_packed());
    h.step_ecs();
    terrain_handles.push(h.sync.installed[&c_inst].mesh.clone());

    // 2. 待替换批次暂留
    let c_sup = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    h.install_fresh(c_sup, sample_packed());
    h.step_ecs();
    terrain_handles.push(h.sync.installed[&c_sup].mesh.clone());
    h.sync
        .apply_world_event(WorldEvent::MeshSwap(MeshSwapBatch {
            install: vec![(LodCoord::l0(ChunkCoord::new(2, 0, 0)), sample_geometry())],
            unload: vec![c_sup],
        }));
    assert!(h.sync.is_pending_swap_unload(c_sup));

    // 3. gpu_lru
    let c_lru = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
    let arc_lru = sample_geometry();
    h.finish_pack_arc(c_lru, &arc_lru);
    h.step_ecs();
    terrain_handles.push(h.sync.installed[&c_lru].mesh.clone());
    h.sync.apply_world_event(WorldEvent::MeshUnloaded(c_lru));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);

    // 4. pending_install (Restored)
    let c_restored = LodCoord::new(1, ChunkCoord::new(2, 0, 0));
    let arc_restored = sample_geometry();
    h.finish_pack_arc(c_restored, &arc_restored);
    h.step_ecs();
    terrain_handles.push(h.sync.installed[&c_restored].mesh.clone());
    h.sync
        .apply_world_event(WorldEvent::MeshUnloaded(c_restored));
    h.step_ecs();
    h.sync.apply_world_event(WorldEvent::MeshReady {
        coord: c_restored,
        geometry: Arc::clone(&arc_restored),
    });
    assert!(matches!(
        h.sync.pending_install.get(&c_restored),
        Some(PendingInstallItem::Restored(_))
    ));

    // 5. pending_despawn
    let c_despawn = LodCoord::l0(ChunkCoord::new(0, 0, 2));
    h.install_fresh(c_despawn, sample_packed());
    h.step_ecs();
    terrain_handles.push(h.sync.installed[&c_despawn].mesh.clone());
    h.sync
        .apply_world_event(WorldEvent::MeshUnloaded(c_despawn));
    assert_eq!(h.sync.pending_despawn.len(), 1);
    assert!(h.sync.resident_gpu_bytes() > 0);

    h.clear_all();

    let meshes = h.world.resource::<Assets<Mesh>>();
    for handle in &terrain_handles {
        assert!(meshes.get(handle).is_none(), "地形网格资产必须全部释放");
    }
    assert!(
        meshes.get(&non_terrain_handle).is_some(),
        "非地形网格资产在 clear_all 后必须完整保留"
    );
    assert_eq!(meshes.len(), 1);
    assert!(h.world.get_entity(non_terrain_entity).is_ok());
    assert_eq!(
        h.world
            .query_filtered::<Entity, With<TerrainChunk>>()
            .iter(&h.world)
            .count(),
        0
    );
    assert_eq!(h.sync.resident_gpu_bytes(), 0);
    assert!(h.sync.installed.is_empty());
    assert!(h.sync.pending_swaps.is_empty());
    assert!(h.sync.coord_to_swap.is_empty());
    assert_eq!(h.sync.superseded_count(), 0);
    assert!(h.sync.gpu_lru.entries.is_empty());
    assert!(h.sync.pending_install.is_empty());
    assert!(h.sync.pending_despawn.is_empty());
}

#[test]
fn empty_geom_evict_gpu_lru_counts_only_when_detailed_profiling_enabled() {
    let mut h = SyncHarness::new(false);
    let c_off = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let arc_off = sample_geometry();
    h.finish_pack_arc(c_off, &arc_off);
    h.step_ecs();
    h.sync.apply_world_event(WorldEvent::MeshUnloaded(c_off));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);

    // 默认关闭精细剖析时：空几何驱逐不得累积剖析计数。
    assert!(!h.sync.detailed_profiling());
    h.sync.apply_world_event(WorldEvent::MeshReady {
        coord: c_off,
        geometry: Arc::new(SurfaceGeometry::default()),
    });
    assert_eq!(h.sync.gpu_lru.entries.len(), 0);
    assert_eq!(h.sync.frame_profile_accum.gpu_lru_evicted, 0);

    // 开启精细剖析后：空几何驱逐必须补齐 gpu_lru_evicted 计数，不漏计。
    h.sync.set_detailed_profiling(true);
    let c_on = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    let arc_on = sample_geometry();
    h.finish_pack_arc(c_on, &arc_on);
    h.step_ecs();
    h.sync.apply_world_event(WorldEvent::MeshUnloaded(c_on));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);
    h.sync.frame_profile_accum = SyncFrameProfileAccum::default();
    h.sync.apply_world_event(WorldEvent::MeshReady {
        coord: c_on,
        geometry: Arc::new(SurfaceGeometry::default()),
    });
    assert_eq!(h.sync.gpu_lru.entries.len(), 0);
    assert_eq!(h.sync.frame_profile_accum.gpu_lru_evicted, 1);
}
