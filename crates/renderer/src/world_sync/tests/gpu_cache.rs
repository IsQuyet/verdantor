use bevy::render::MainWorld;

use super::super::*;
use super::harness::{SyncHarness, sample_geometry, sample_packed};

#[test]
fn gpu_lru_parks_hidden_restores_same_arc_invalidates_new_arc_and_clears() {
    let mut h = SyncHarness::new(false);

    let coord = LodCoord::new(1, ChunkCoord::new(2, 0, -1));
    let cached_arc = sample_geometry();
    h.finish_pack_arc(coord, &cached_arc);
    h.step_ecs();
    assert_eq!(
        h.world.entities().len(),
        h.baseline_entities,
        "禁止为地形块创建 ECS 实体"
    );
    let orig_slot = h.sync.installed[&coord].slot_id;
    assert!(h.sync.installed[&coord].slot_gpu.is_active());
    assert_eq!(h.sync.visible_mesh_count(), 1);
    let packed_bytes = h.sync.installed[&coord].gpu_bytes;
    assert_eq!(h.sync.resident_gpu_bytes(), packed_bytes);

    // 卸载时上游仍持有强引用 -> 隐藏泊入 GPU LRU，槽位 FLAG_ACTIVE 清零，resident_gpu_bytes 必须仍计入。
    h.apply_event(WorldEvent::MeshUnloaded(coord));
    h.step_ecs();
    assert_eq!(h.world.entities().len(), h.baseline_entities);
    assert_eq!(h.sync.visible_mesh_count(), 0);
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);
    assert_eq!(h.sync.resident_gpu_bytes(), packed_bytes);
    assert!(!h.sync.gpu_lru.entries[&coord].chunk.slot_gpu.is_active());

    // 上游折返返回同一 Arc -> 直接 O(1) 恢复原槽位并置回 FLAG_ACTIVE（零打包、零上传）。
    h.apply_event(WorldEvent::MeshReady {
        coord,
        geometry: Arc::clone(&cached_arc),
    });
    assert!(
        h.sync.pending_pack.is_empty(),
        "GPU LRU 命中不得重新入队打包"
    );
    h.step_ecs();
    assert_eq!(h.sync.installed[&coord].slot_id, orig_slot);
    assert!(h.sync.installed[&coord].slot_gpu.is_active());
    assert_eq!(h.sync.gpu_lru_restores_total, 1);

    // 再次泊入后，上游发来新编辑后的不同 Arc -> 立即在 Arena 释放旧缓存槽位并走新打包路径。
    h.apply_event(WorldEvent::MeshUnloaded(coord));
    h.step_ecs();
    let edited_arc = sample_geometry();
    h.apply_event(WorldEvent::MeshReady {
        coord,
        geometry: Arc::clone(&edited_arc),
    });
    assert!(h.sync.pending_pack.contains_key(&coord));
    assert_eq!(h.sync.gpu_lru.entries.len(), 0);
    assert_eq!(h.arena().stats_snapshot().active_slots, 0);
    assert_eq!(h.sync.resident_gpu_bytes(), 0);

    // 再次安装并泊入后执行 clear_all -> 零 ECS 实体与 Arena 槽位残留。
    h.finish_pack_arc(coord, &edited_arc);
    h.step_ecs();
    h.apply_event(WorldEvent::MeshUnloaded(coord));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);

    h.clear_all();
    assert!(h.sync.gpu_lru.entries.is_empty());
    assert_eq!(h.arena().stats_snapshot().active_slots, 0);
    assert_eq!(h.world.entities().len(), h.baseline_entities);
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
    h.apply_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(LodCoord::l0(ChunkCoord::new(2, 0, 0)), sample_geometry())],
        unload: vec![sup_coord],
    }));
    assert_eq!(h.sync.superseded_count(), 1);

    let lru_coord = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
    let lru_arc = sample_geometry();
    let lru_bytes = h.finish_pack_arc(lru_coord, &lru_arc);
    h.step_ecs();
    h.apply_event(WorldEvent::MeshUnloaded(lru_coord));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);
    assert_eq!(
        h.sync.resident_gpu_bytes(),
        expected_gpu_bytes + sup_bytes + lru_bytes
    );

    let telemetry = Arc::new(RenderTelemetry::default());
    let mut mw = MainWorld::default();
    *mw = h.world;
    mw.insert_resource(h.sync);
    let mut render_world = World::new();
    render_world.insert_resource(mw);
    render_world.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)));
    render_world.init_resource::<ExtractedTerrainMeshes>();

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
        assert_eq!(extracted.draw_count, 0);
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
        assert_eq!(extracted.draw_count, 3);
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
    assert_eq!(
        render_world.resource::<ExtractedTerrainMeshes>().draw_count,
        0
    );
}

#[test]
fn resident_gpu_bytes_conserves_across_restored_and_immediate_arena_unloads() {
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
        h.apply_event(WorldEvent::MeshUnloaded(LodCoord::new(
            1,
            ChunkCoord::new(i, 0, 0),
        )));
    }
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 4);
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());

    for (i, arc) in arcs.iter().enumerate() {
        h.apply_event(WorldEvent::MeshReady {
            coord: LodCoord::new(1, ChunkCoord::new(i as i64, 0, 0)),
            geometry: Arc::clone(arc),
        });
    }
    assert_eq!(h.sync.pending_install.len(), 4);
    // 预算 3 个 -> 第 1 帧恢复 3 个，剩 1 个 Restored 跨帧滞留于 pending_install，总驻留块数仍必须精确报告为 4。
    h.step_ecs();
    assert_eq!(h.sync.pending_install.len(), 1);
    assert_eq!(h.sync.resident_chunk_count(), 4);
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());
    h.step_ecs();
    assert!(h.sync.pending_install.is_empty());
    assert_eq!(h.sync.resident_chunk_count(), 4);
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());

    // 2. 安装 15 个无弱引用块并一次性全部卸载：零 ECS 实体、无延迟销毁积压，立即 O(1) 交还 Arena 延迟释放队列。
    for i in 0..15 {
        h.install_fresh(LodCoord::l0(ChunkCoord::new(i, 0, 1)), sample_packed());
    }
    for _ in 0..5 {
        h.step_ecs();
        assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());
    }
    assert!(h.sync.pending_install.is_empty());

    for i in 0..15 {
        h.apply_event(WorldEvent::MeshUnloaded(LodCoord::l0(ChunkCoord::new(
            i, 0, 1,
        ))));
    }
    assert_eq!(h.sync.resident_chunk_count(), 4);
    assert_eq!(h.sync.resident_gpu_bytes(), h.live_ecs_bytes());
    assert_eq!(h.world.entities().len(), h.baseline_entities);
    assert_eq!(h.arena().stats_snapshot().vertex.pending_free_count, 15);
}

#[test]
fn clear_all_removes_only_tracked_terrain_meshes_and_preserves_unrelated_meshes() {
    let mut h = SyncHarness::new(false);
    h.world.insert_resource(Assets::<Mesh>::default());

    // 非地形 Mesh 资产与非地形实体（模拟 Gizmo / 预览网格）。
    let non_terrain_handle = h
        .world
        .resource_mut::<Assets<Mesh>>()
        .add(Mesh::from(Cuboid::default()));
    let non_terrain_entity = h
        .world
        .spawn((Transform::default(), Mesh3d(non_terrain_handle.clone())))
        .id();
    let entities_before_terrain = h.world.entities().len();

    let mut terrain_slots = Vec::new();

    // 1. installed
    let c_inst = LodCoord::l0(ChunkCoord::new(0, 0, 0));
    h.install_fresh(c_inst, sample_packed());
    h.step_ecs();
    terrain_slots.push(h.sync.installed[&c_inst].slot_id);

    // 2. 待替换批次暂留
    let c_sup = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    h.install_fresh(c_sup, sample_packed());
    h.step_ecs();
    terrain_slots.push(h.sync.installed[&c_sup].slot_id);
    h.apply_event(WorldEvent::MeshSwap(MeshSwapBatch {
        install: vec![(LodCoord::l0(ChunkCoord::new(2, 0, 0)), sample_geometry())],
        unload: vec![c_sup],
    }));
    assert!(h.sync.is_pending_swap_unload(c_sup));

    // 3. gpu_lru
    let c_lru = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
    let arc_lru = sample_geometry();
    h.finish_pack_arc(c_lru, &arc_lru);
    h.step_ecs();
    terrain_slots.push(h.sync.installed[&c_lru].slot_id);
    h.apply_event(WorldEvent::MeshUnloaded(c_lru));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);

    // 4. pending_install (Restored)
    let c_restored = LodCoord::new(1, ChunkCoord::new(2, 0, 0));
    let arc_restored = sample_geometry();
    h.finish_pack_arc(c_restored, &arc_restored);
    h.step_ecs();
    terrain_slots.push(h.sync.installed[&c_restored].slot_id);
    h.apply_event(WorldEvent::MeshUnloaded(c_restored));
    h.step_ecs();
    h.apply_event(WorldEvent::MeshReady {
        coord: c_restored,
        geometry: Arc::clone(&arc_restored),
    });
    assert!(matches!(
        h.sync.pending_install.get(&c_restored),
        Some(PendingInstallItem::Restored(_))
    ));
    assert!(h.sync.resident_gpu_bytes() > 0);
    assert_eq!(terrain_slots.len(), 4);
    assert_eq!(
        h.world.entities().len(),
        entities_before_terrain,
        "除唯一非地形实体外不得存在任何地形 ECS 实体"
    );

    h.clear_all();

    let meshes = h.world.resource::<Assets<Mesh>>();
    assert!(
        meshes.get(&non_terrain_handle).is_some(),
        "非地形网格资产在 clear_all 后必须完整保留"
    );
    assert_eq!(meshes.len(), 1);
    assert!(h.world.get_entity(non_terrain_entity).is_ok());
    assert_eq!(h.world.entities().len(), entities_before_terrain);
    assert_eq!(h.arena().stats_snapshot().active_slots, 0);
    assert_eq!(h.arena().stats_snapshot().total_pool_count(), 0);
    assert_eq!(h.sync.resident_gpu_bytes(), 0);
    assert!(h.sync.installed.is_empty());
    assert!(h.sync.pending_swaps.is_empty());
    assert!(h.sync.coord_to_swap.is_empty());
    assert_eq!(h.sync.superseded_count(), 0);
    assert!(h.sync.gpu_lru.entries.is_empty());
    assert!(h.sync.pending_install.is_empty());
}

#[test]
fn empty_geom_evict_gpu_lru_counts_only_when_detailed_profiling_enabled() {
    let mut h = SyncHarness::new(false);
    let c_off = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let arc_off = sample_geometry();
    h.finish_pack_arc(c_off, &arc_off);
    h.step_ecs();
    h.apply_event(WorldEvent::MeshUnloaded(c_off));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);

    // 默认关闭精细剖析时：空几何驱逐不得累积剖析计数。
    assert!(!h.sync.detailed_profiling());
    h.apply_event(WorldEvent::MeshReady {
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
    h.apply_event(WorldEvent::MeshUnloaded(c_on));
    h.step_ecs();
    assert_eq!(h.sync.gpu_lru.entries.len(), 1);
    h.sync.frame_profile_accum = SyncFrameProfileAccum::default();
    h.apply_event(WorldEvent::MeshReady {
        coord: c_on,
        geometry: Arc::new(SurfaceGeometry::default()),
    });
    assert_eq!(h.sync.gpu_lru.entries.len(), 0);
    assert_eq!(h.sync.frame_profile_accum.gpu_lru_evicted, 1);
}

#[test]
fn render_telemetry_reads_uploaded_gpu_pools_and_real_draw_table_without_double_counting() {
    use bevy::core_pipeline::core_3d::{Opaque3d, Opaque3dBatchSetKey, Opaque3dBinKey};
    use bevy::pbr::{Shadow, ShadowBatchSetKey, ShadowBinKey};
    use bevy::render::batching::gpu_preprocessing::GpuPreprocessingMode;
    use bevy::render::mesh::allocator::MeshSlabId;
    use bevy::render::render_phase::{
        BinnedRenderPhaseType, DrawFunctionId, InputUniformIndex, ViewBinnedRenderPhases,
    };
    use bevy::render::render_resource::CachedRenderPipelineId;
    use bevy::render::sync_world::MainEntity;
    use bevy::render::view::RetainedViewEntity;

    let arena = SharedTerrainArena::default();
    let expected_bytes = arena.with_bridge(|b| {
        let (_, a0, _) = b.upload_chunk(
            vec![0_u8; 64],
            vec![0_u8; 12],
            4,
            6,
            false,
            ChunkCoord::new(0, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            true,
        );
        let (_, a1, _) = b.upload_chunk(
            vec![0_u8; 48],
            vec![0_u8; 8],
            3,
            4,
            false,
            ChunkCoord::new(1, 0, 0),
            Vec3::ZERO,
            Vec3::splat(16.0),
            0,
            false,
        );
        a0.gpu_bytes() + a1.gpu_bytes()
    });

    // 模拟 TerrainGpuPools 仅已完成 1 块上传（另 1 块仍在 CPU 待上传队列，不得提前报就绪！），
    // 且当帧新增 0 块、释放 3 块，验证 steady state 不会把存量 active_slots 误报为 render_mesh_adds。
    let gpu_pools = crate::arena::TerrainGpuPools {
        uploaded_active_slots: 1,
        uploaded_geom_bytes: 76,
        uploaded_pool_count: 2,
        uploaded_capacity_bytes: 1024,
        uploaded_added_chunks: 0,
        uploaded_freed_chunks: 3,
        ..default()
    };
    assert!(expected_bytes > 76);

    // 模拟真实 Draw Table：先处于管线未就绪被 Skip（执行计数为 0），验证不得误报正地形批次数。
    let draw_table = crate::arena_render::TerrainViewDrawTable::default();

    let telemetry = Arc::new(RenderTelemetry::default());
    telemetry.set_bench_inventory_active(true);

    let mut render_world = World::new();
    render_world.insert_resource(arena);
    render_world.insert_resource(gpu_pools);
    render_world.insert_resource(draw_table);
    render_world.insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)));
    let mut extracted_meshes = ExtractedTerrainMeshes::default();
    extracted_meshes.collect_inventory = true;
    extracted_meshes.frame_seq = 7;
    extracted_meshes.world_epoch = 3;
    render_world.insert_resource(extracted_meshes);
    render_world.init_resource::<RenderCpuFrameTimer>();

    // 相位内同时放入地形 NonMesh 代理项（不得重复计数！）与一个非地形 NonMesh 项（必须计入 +1）。
    let rve = RetainedViewEntity::new(Entity::from_raw_u32(1).unwrap().into(), None, 0);
    let mut opaque_phases = ViewBinnedRenderPhases::<Opaque3d>::default();
    opaque_phases.prepare_for_new_frame(rve, GpuPreprocessingMode::None);
    let opaque_phase = opaque_phases.get_mut(&rve).unwrap();
    opaque_phase.add(
        Opaque3dBatchSetKey {
            pipeline: CachedRenderPipelineId::INVALID,
            draw_function: DrawFunctionId(0),
            material_bind_group_index: Some(0),
            slabs: bevy::render::mesh::allocator::MeshSlabs {
                vertex_slab_id: MeshSlabId::default(),
                index_slab_id: Some(MeshSlabId::default()),
                ..default()
            },
            lightmap_slab: None,
        },
        Opaque3dBinKey {
            asset_id: bevy::asset::UntypedAssetId::Uuid {
                type_id: std::any::TypeId::of::<crate::material::TerrainMaterial>(),
                uuid: bevy::asset::uuid::Uuid::from_u128(1),
            },
        },
        (
            Entity::from_raw_u32(0x4000_0000).unwrap(),
            MainEntity::from(Entity::from_raw_u32(0x4000_0000).unwrap()),
        ),
        InputUniformIndex(0),
        BinnedRenderPhaseType::NonMesh,
    );
    opaque_phase.add(
        Opaque3dBatchSetKey {
            pipeline: CachedRenderPipelineId::INVALID,
            draw_function: DrawFunctionId(1),
            material_bind_group_index: None,
            slabs: bevy::render::mesh::allocator::MeshSlabs::default(),
            lightmap_slab: None,
        },
        Opaque3dBinKey {
            asset_id: bevy::asset::UntypedAssetId::Uuid {
                type_id: std::any::TypeId::of::<StandardMaterial>(),
                uuid: bevy::asset::uuid::Uuid::from_u128(2),
            },
        },
        (
            Entity::from_raw_u32(99).unwrap(),
            MainEntity::from(Entity::from_raw_u32(99).unwrap()),
        ),
        InputUniformIndex(0),
        BinnedRenderPhaseType::NonMesh,
    );
    render_world.insert_resource(opaque_phases);

    let mut shadow_phases = ViewBinnedRenderPhases::<Shadow>::default();
    for cascade in 0..4_u32 {
        let sv_rve = RetainedViewEntity::new(
            Entity::from_raw_u32(10 + cascade).unwrap().into(),
            None,
            cascade,
        );
        shadow_phases.prepare_for_new_frame(sv_rve, GpuPreprocessingMode::None);
        shadow_phases.get_mut(&sv_rve).unwrap().add(
            ShadowBatchSetKey {
                pipeline: CachedRenderPipelineId::INVALID,
                draw_function: DrawFunctionId(0),
                material_bind_group_index: None,
                slabs: bevy::render::mesh::allocator::MeshSlabs {
                    vertex_slab_id: MeshSlabId::default(),
                    index_slab_id: Some(MeshSlabId::default()),
                    ..default()
                },
            },
            ShadowBinKey {
                asset_id: bevy::asset::UntypedAssetId::Uuid {
                    type_id: std::any::TypeId::of::<crate::material::TerrainMaterial>(),
                    uuid: bevy::asset::uuid::Uuid::from_u128(1),
                },
            },
            (
                Entity::from_raw_u32(0x4000_0000).unwrap(),
                MainEntity::from(Entity::from_raw_u32(0x4000_0000).unwrap()),
            ),
            InputUniformIndex(0),
            BinnedRenderPhaseType::NonMesh,
        );
    }
    render_world.insert_resource(shadow_phases);

    let mut sched = Render::base_schedule();
    sched.add_systems(
        (
            mark_mesh_alloc_end,
            collect_render_metrics,
            record_render_cpu_end,
        )
            .chain(),
    );
    mark_render_cpu_start_for_test(&mut render_world);
    sched.run(&mut render_world);

    // 1. 管线未就绪被 Skip 时：地形绘制计数与桶数必须为 0，仅保留非地形 NonMesh (1)。
    let skip_snap = telemetry.snapshot();
    assert_eq!(skip_snap.gpu_ready_meshes, 1);
    assert_eq!(skip_snap.gpu_geom_bytes, 76);
    assert_eq!(skip_snap.main_opaque_batches, 1);
    assert_eq!(
        telemetry
            .published_metrics_snapshot()
            .terrain_prepass_batches,
        0
    );
    assert_eq!(skip_snap.main_opaque_bins, 0);
    assert_eq!(skip_snap.shadow_batches, 0);

    // 2. 实际发射绘制命令后记账（无 MDI 回退：主通道 1 桶共 5 次绘制 / 阴影 12 次）。
    {
        let table = render_world.resource::<crate::arena_render::TerrainViewDrawTable>();
        table.record_executed_batch(crate::arena_render::TERRAIN_PASS_OPAQUE, 5);
        table.record_executed_batch(crate::arena_render::TERRAIN_PASS_SHADOW, 12);
    }
    mark_render_cpu_start_for_test(&mut render_world);
    sched.run(&mut render_world);

    let snap = telemetry.snapshot();
    // 必须上报已上传 GPU 的真实水位（1 块 / 76 B），而非主世界提前入队的 2 块。
    assert_eq!(snap.gpu_ready_meshes, 1);
    assert_eq!(snap.gpu_geom_bytes, 76);
    // 真实批次数 = 实际发射的地形绘制 (5) + 非地形 NonMesh (1) = 6，地形代理项不得重复计入；
    // main_opaque_bins 仅计真实桶/批次数（此处 1 桶，不得把分块数 5 混入 bins）。
    assert_eq!(snap.main_opaque_batches, 6);
    assert_eq!(snap.main_opaque_bins, 1);
    assert_eq!(snap.shadow_views, 4);
    assert_eq!(snap.shadow_batches, 12);
    assert_eq!(snap.metrics_frame_seq, 7);
    assert_eq!(snap.metrics_world_epoch, 3);

    let mut samples = [RenderCpuSample::default(); RENDER_CPU_RING_CAP];
    let n = telemetry.drain_render_timing_samples(&mut samples);
    assert_eq!(n, 2);
    assert_eq!(samples[1].displaced_keys, 0);
    assert_eq!(samples[1].slab_count, 2);
    assert_eq!(samples[1].slabs_bytes, 1024);
    assert_eq!(samples[1].extracted_mesh_adds, 0);
    assert_eq!(samples[1].extracted_mesh_removes, 3);
    assert_eq!(samples[1].gpu_geom_bytes, Some(76));

    // 3. 单池双阶段：主通道与预通道各提交两次，主通道仍然只有一个地形桶。
    {
        let mut table = render_world.resource_mut::<crate::arena_render::TerrainViewDrawTable>();
        table.clear(true);
        table.record_executed_batch(crate::arena_render::TERRAIN_PASS_OPAQUE, 42);
        table
            .executed_main_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        table.record_executed_batch(crate::arena_render::TERRAIN_PASS_PREPASS, 42);
        table.record_executed_batch(crate::arena_render::TERRAIN_PASS_PREPASS, 42);
    }
    mark_render_cpu_start_for_test(&mut render_world);
    sched.run(&mut render_world);
    let mdi_snap = telemetry.snapshot();
    assert_eq!(mdi_snap.main_opaque_batches, 3);
    assert_eq!(
        telemetry
            .published_metrics_snapshot()
            .terrain_prepass_batches,
        2
    );
    assert_eq!(mdi_snap.main_opaque_bins, 1);
}

#[test]
fn test_apply_mesh_event_defer_install_keeps_arena_none_bytes_symmetric() {
    let mut sync = WorldSyncState::new(false);
    let c = LodCoord::l0(ChunkCoord::new(3, 4, 5));

    // 1. 延迟安装入待处理队列后直接卸载：模拟字节与块数必须严格归零，不得下溢。
    sync.test_apply_mesh_event(
        WorldEvent::MeshReady {
            coord: c,
            geometry: sample_geometry(),
        },
        true,
    );
    assert_eq!(sync.resident_chunk_count(), 1);
    assert_eq!(sync.resident_gpu_bytes(), 4096);

    sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(c), true);
    assert_eq!(sync.resident_chunk_count(), 0);
    assert_eq!(sync.resident_gpu_bytes(), 0);

    // 2. 连续同坐标覆写后再排空安装并卸载：不得下溢或重复累加。
    sync.test_apply_mesh_event(
        WorldEvent::MeshReady {
            coord: c,
            geometry: sample_geometry(),
        },
        true,
    );
    sync.test_apply_mesh_event(
        WorldEvent::MeshReady {
            coord: c,
            geometry: sample_geometry(),
        },
        true,
    );
    assert_eq!(sync.resident_chunk_count(), 1);
    assert_eq!(sync.resident_gpu_bytes(), 4096);

    sync.test_drain_pending_installs(usize::MAX);
    assert_eq!(sync.resident_chunk_count(), 1);
    assert_eq!(sync.resident_gpu_bytes(), 4096);

    sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(c), true);
    assert_eq!(sync.resident_chunk_count(), 0);
    assert_eq!(sync.resident_gpu_bytes(), 0);
}

fn mark_render_cpu_start_for_test(world: &mut World) {
    let mut s = Schedule::default();
    s.add_systems(mark_render_cpu_start);
    s.run(world);
}
