use std::collections::HashSet;

use content::ContentRegistry;
use voxel::{BlockId, ChunkCoord, ChunkData, LodCoord, VoxelSample};
use world::VoxelWorld;
use worldgen::{TerrainConfig, TerrainGenerator};

use super::*;
use crate::lod_tree::LodViewParams;

fn setup_flat_world() -> (TerrainGenerator, Arc<ContentRegistry>, VoxelWorld) {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 7,
        base_height: 16,
        sea_level: 0,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let world = VoxelWorld::new(generator, content.emissive_rules());
    (generator, content, world)
}

fn core_brick(content: &ContentRegistry) -> BlockId {
    content.block_id_by_name("core:brick").expect("core:brick")
}

fn collect_installed_lods(events: &[VisualEvent]) -> HashSet<LodCoord> {
    let mut installed = HashSet::new();
    for ev in events {
        match ev {
            VisualEvent::MeshReady { coord, .. } => {
                installed.insert(*coord);
            }
            VisualEvent::MeshSwap(batch) => {
                for (coord, _) in &batch.install {
                    installed.insert(*coord);
                }
            }
            VisualEvent::MeshUnloaded(_)
            | VisualEvent::LightUpdated(_)
            | VisualEvent::LightUnloaded(_) => {}
        }
    }
    installed
}

#[test]
fn visual_streamer_streams_voxel_world_and_shuts_down_cleanly() {
    let (generator, content, world) = setup_flat_world();
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 1,
            ..Default::default()
        },
    );
    streamer.update_focus(&world, ChunkCoord::new(0, 0, 0), 1);

    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    let has_non_empty = events.iter().any(|ev| match ev {
        VisualEvent::MeshReady { mesh, .. } => mesh.is_some(),
        VisualEvent::MeshSwap(batch) => batch.install.iter().any(|(_, m)| m.is_some()),
        VisualEvent::MeshUnloaded(_)
        | VisualEvent::LightUpdated(_)
        | VisualEvent::LightUnloaded(_) => false,
    });
    assert!(has_non_empty, "应至少交付一个非空视觉网格");
    assert!(streamer.is_idle());
    assert!(streamer.stats().lod_chunks.iter().sum::<usize>() > 0);
    streamer.shutdown();
}

#[test]
fn cross_chunk_edit_delivers_both_l0_sides_in_single_poll() {
    let (generator, content, mut world) = setup_flat_world();
    let brick = core_brick(&content);
    let mut streamer = VisualStreamer::new(
        generator,
        Arc::clone(&content),
        VisualStreamerConfig {
            max_lod: 0,
            ..Default::default()
        },
    );

    // 使用不触发后台异步派发的纯切面协调，精确构造“A 已物化且已交付，B 为目标 L0 但尚未物化”的跨块边界场景。
    let view = LodViewParams::from_focus(
        ChunkCoord::new(0, 0, 0),
        1,
        crate::lod_tree::DEFAULT_FOV_Y_RAD,
        0,
        LodQuality::Medium,
    );
    streamer.reconcile_view_inner(&world, view, true, false);

    let chunk_a = ChunkCoord::new(0, 0, 0);
    let chunk_b = ChunkCoord::new(1, 0, 0);
    assert!(streamer.is_desired_l0(chunk_a));
    assert!(streamer.is_desired_l0(chunk_b));

    let data_a = world.sample_chunk(chunk_a).expect("sample A");
    let summary_a = ChunkLightSummary::extract(&data_a, &content);
    streamer.insert_chunk_with_origin(chunk_a, data_a, residency::ChunkGenOrigin::Authoritative);
    streamer
        .lighting
        .upsert_summary_and_mark_dirty(chunk_a, summary_a);
    assert!(streamer.residency.has_chunk(chunk_a));
    assert!(!streamer.residency.has_chunk(chunk_b));

    let report = world
        .edit_block([31, 20, 16], brick)
        .expect("cross-chunk border edit");
    assert!(report.dirty_chunks.contains(&chunk_a));
    assert!(report.dirty_chunks.contains(&chunk_b));

    let _ = streamer.notify_world_edits(&world, &report);

    let mut events = Vec::new();
    streamer.poll(&world, &mut events);
    let installed = collect_installed_lods(&events);
    assert!(
        installed.contains(&LodCoord::l0(chunk_a)),
        "单次 poll 必须同时交付已物化侧 chunk_a，实得 {installed:?}"
    );
    assert!(
        installed.contains(&LodCoord::l0(chunk_b)),
        "单次 poll 必须同时交付仅受 Halo 影响的未物化侧 chunk_b，实得 {installed:?}"
    );
    assert!(
        streamer.residency.has_chunk(chunk_b),
        "notify_world_edits 应已同步物化受影响的视觉 L0 目标 chunk_b"
    );
    streamer.shutdown();
}

#[test]
fn notify_world_edits_does_not_drain_unrelated_light_backlog() {
    let (generator, content, mut world) = setup_flat_world();
    let brick = core_brick(&content);
    let mut streamer = VisualStreamer::new(
        generator,
        Arc::clone(&content),
        VisualStreamerConfig {
            max_lod: 0,
            ..Default::default()
        },
    );
    streamer.update_focus(&world, ChunkCoord::new(0, 0, 0), 1);

    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    // 在无关远端区块登记一条未消费的光照积压任务。
    let far = ChunkCoord::new(64, 0, 64);
    let far_chunk = Arc::new(ChunkData::uniform(VoxelSample::AIR));
    let far_summary = ChunkLightSummary::extract(&far_chunk, &content);
    streamer.insert_chunk_with_origin(far, far_chunk, residency::ChunkGenOrigin::Authoritative);
    streamer
        .lighting
        .upsert_summary_and_mark_dirty(far, far_summary);
    assert!(!streamer.lighting.pending_dirty_is_empty());

    let report = world.edit_block([10, 20, 10], brick).expect("local edit");
    let updated_lights = streamer.notify_world_edits(&world, &report);

    assert!(
        !updated_lights.iter().any(|u| u.coord == far),
        "notify_world_edits 不得顺带求解并回传无关远端光照积压项 {far:?}"
    );
    assert!(
        !streamer.lighting.pending_dirty_is_empty(),
        "notify_world_edits 绝不能抽空全局积压光照队列"
    );

    // 后续全量 poll 仍可正常消化该远端积压项并收敛到 idle。
    events.clear();
    streamer.poll_with_budget(&world, Duration::MAX, &mut events);
    assert!(
        streamer.lighting.pending_dirty_is_empty(),
        "常规 poll 应正常消化保留下来的远端积压项"
    );
    assert!(
        events
            .iter()
            .any(|ev| matches!(ev, VisualEvent::LightUpdated(u) if u.coord == far)),
        "常规 poll 应最终发射被保留远端区块的 LightUpdated"
    );
    streamer.shutdown();
}

#[test]
fn stale_l0_mesh_done_after_newer_edit_is_discarded_without_overwriting() {
    let (generator, content, mut world) = setup_flat_world();
    let brick = core_brick(&content);
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 0,
            ..Default::default()
        },
    );
    let view = LodViewParams::from_focus(
        ChunkCoord::new(0, 0, 0),
        0,
        crate::lod_tree::DEFAULT_FOV_Y_RAD,
        0,
        LodQuality::Medium,
    );
    streamer.reconcile_view_inner(&world, view, true, false);

    let coord = ChunkCoord::new(0, 0, 0);
    let stale_rev = world.surface_input_rev(coord);
    let stale_key = DeliveryKey::L0Full {
        input_rev: stale_rev,
        volume_tag: streamer.node_volume_tag(&world, LodCoord::l0(coord)),
    };
    let stale_ticket = streamer.scheduling.alloc_ticket();
    streamer.scheduling.insert_in_flight_mesh(
        coord,
        scheduling::InFlightL0Mesh {
            ticket: stale_ticket,
            key: stale_key,
        },
    );

    // 权威世界发生新编辑导致 surface_input_rev 递增，随后旧构网回包迟到。
    let _ = world.edit_block([4, 16, 4], brick).expect("newer edit");
    assert_ne!(world.surface_input_rev(coord), stale_rev);

    let stale_geom = SurfaceGeometry {
        vertices: vec![
            mesher::SurfaceVertex {
                position: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                materials: [
                    voxel::NaturalId(1),
                    voxel::NaturalId(0),
                    voxel::NaturalId(0),
                    voxel::NaturalId(0),
                ],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            mesher::SurfaceVertex {
                position: [1.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                materials: [
                    voxel::NaturalId(1),
                    voxel::NaturalId(0),
                    voxel::NaturalId(0),
                    voxel::NaturalId(0),
                ],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
            mesher::SurfaceVertex {
                position: [0.0, 0.0, 1.0],
                normal: [0.0, 1.0, 0.0],
                materials: [
                    voxel::NaturalId(1),
                    voxel::NaturalId(0),
                    voxel::NaturalId(0),
                    voxel::NaturalId(0),
                ],
                weights: [1.0, 0.0, 0.0, 0.0],
            },
        ],
        indices: vec![0, 1, 2],
    };
    let mut scratch = MeshPackScratch::default();
    let stale_mesh = pack_terrain_mesh(&stale_geom, &mut scratch).map(Arc::new);
    streamer.handle_done(
        &world,
        WorkerDone::Mesh {
            coord,
            ticket: stale_ticket,
            key: stale_key,
            mesh: stale_mesh,
        },
    );

    assert!(
        !streamer.is_delivered(LodCoord::l0(coord))
            && !streamer.delivery.staged_contains(LodCoord::l0(coord)),
        "过期 input_rev 的迟到构网结果不得进入已交付或暂存队列"
    );
    streamer.shutdown();
}

#[test]
fn lighting_scheduler_dedups_dirty_chunks_and_pops_nearest_to_focus() {
    let content = ContentRegistry::builtin_core_arc();
    let air_summary = ChunkLightSummary::extract(&ChunkData::uniform(VoxelSample::AIR), &content);
    let solid_summary = ChunkLightSummary::extract(
        &ChunkData::uniform(VoxelSample {
            block: core_brick(&content),
            ..VoxelSample::AIR
        }),
        &content,
    );

    let mut sched = lighting_state::LightingScheduler::new();
    let c0 = ChunkCoord::new(0, 0, 0);
    let c1 = ChunkCoord::new(1, 0, 0);
    let c2 = ChunkCoord::new(3, 0, 0);
    let c3 = ChunkCoord::new(5, 0, 0);
    let c4 = ChunkCoord::new(8, 0, 0);
    let c_mid = ChunkCoord::new(2, 0, 0);

    // 交替写入摘要使同一区块坐标多次触发脏标入队，验证去重集合阻止重复弹出。
    sched.upsert_summary_and_mark_dirty(c4, air_summary.clone());
    sched.upsert_summary_and_mark_dirty(c1, air_summary.clone());
    sched.upsert_summary_and_mark_dirty(c3, air_summary.clone());
    sched.upsert_summary_and_mark_dirty(c1, solid_summary.clone());
    sched.upsert_summary_and_mark_dirty(c0, air_summary.clone());
    sched.upsert_summary_and_mark_dirty(c2, air_summary.clone());
    sched.upsert_summary_and_mark_dirty(c4, solid_summary);

    let focus_a = ChunkCoord::new(0, 0, 0);
    assert!(sched.prepare_interactive_dirty(focus_a, |_| true));
    let mut batch = Vec::new();
    sched.pop_interactive_batch(&mut batch, |_| true);
    assert_eq!(batch, vec![c0, c1], "首微批应去重并按距 focus_a 最近弹出");

    // 焦点未变时插入新的更近脏块，无需全表重排仍应优先弹出更近块。
    sched.upsert_summary_and_mark_dirty(c_mid, air_summary);
    assert!(sched.prepare_interactive_dirty(focus_a, |_| true));
    batch.clear();
    sched.pop_interactive_batch(&mut batch, |_| true);
    assert_eq!(batch, vec![c_mid, c2], "同焦点新入队脏块应立即参与最近优先");

    // 焦点移动后，应按新焦点距离重排并优先弹出 c4 再弹出 c3。
    let focus_b = ChunkCoord::new(8, 0, 0);
    assert!(sched.prepare_interactive_dirty(focus_b, |_| true));
    batch.clear();
    sched.pop_interactive_batch(&mut batch, |_| true);
    assert_eq!(batch, vec![c4, c3], "焦点变更后应按新焦点由近到远弹出");
    assert!(sched.pending_dirty_is_empty());
}

#[test]
fn update_view_for_poll_plus_poll_matches_update_view() {
    let (generator, content, world) = setup_flat_world();
    let cfg = VisualStreamerConfig {
        max_lod: 2,
        ..Default::default()
    };
    let mut direct = VisualStreamer::new(generator, Arc::clone(&content), cfg);
    let mut deferred = VisualStreamer::new(generator, content, cfg);

    let view1 = LodViewParams::from_focus(
        ChunkCoord::new(0, 0, 0),
        2,
        crate::lod_tree::DEFAULT_FOV_Y_RAD,
        2,
        LodQuality::Medium,
    );

    let mut events_direct = Vec::new();
    direct.update_view(&world, view1);
    direct.poll_with_budget(&world, Duration::MAX, &mut events_direct);
    direct.wait_until_idle(&world, &mut events_direct);

    let mut events_deferred = Vec::new();
    deferred.update_view_for_poll(&world, view1);
    let pre_poll_stats = deferred.stats();
    assert_eq!(
        (pre_poll_stats.in_flight_gen, pre_poll_stats.in_flight_mesh),
        (0, 0),
        "update_view_for_poll 不应在 poll 前提前派发后台任务"
    );
    deferred.poll_with_budget(&world, Duration::MAX, &mut events_deferred);
    deferred.wait_until_idle(&world, &mut events_deferred);

    assert_eq!(
        direct.scheduling.lod_tree().desired(),
        deferred.scheduling.lod_tree().desired()
    );
    assert_eq!(
        direct.spatial_demand_counts(&world),
        deferred.spatial_demand_counts(&world)
    );
    assert_eq!(direct.stats().lod_chunks, deferred.stats().lod_chunks);
    assert_eq!(
        collect_installed_lods(&events_direct),
        collect_installed_lods(&events_deferred)
    );

    // 移动视图切面后再次验证等价性。
    let view2 = LodViewParams {
        camera_pos: [48.0, 20.0, 32.0],
        ..view1
    };
    events_direct.clear();
    events_deferred.clear();
    direct.update_view(&world, view2);
    direct.poll_with_budget(&world, Duration::MAX, &mut events_direct);
    direct.wait_until_idle(&world, &mut events_direct);

    deferred.update_view_for_poll(&world, view2);
    deferred.poll_with_budget(&world, Duration::MAX, &mut events_deferred);
    deferred.wait_until_idle(&world, &mut events_deferred);

    assert_eq!(
        direct.scheduling.lod_tree().desired(),
        deferred.scheduling.lod_tree().desired()
    );
    assert_eq!(
        direct.spatial_demand_counts(&world),
        deferred.spatial_demand_counts(&world)
    );
    assert_eq!(direct.stats().lod_chunks, deferred.stats().lod_chunks);

    direct.shutdown();
    deferred.shutdown();
}

#[test]
fn pending_lod_prioritizes_blank_high_levels_before_backed_and_preserves_l0_floor_quota() {
    use crate::visual_streamer::delivery_key::DeliveredNode;

    // 1. 直接验证 PendingLodQueue 排序契约：空白无兜底粗节点 (L4 -> L3 -> L1) 优先于已有粗壳兜底的细化节点。
    let mut queue = scheduler::PendingLodQueue::default();
    let backed_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, 0));
    let blank_l1 = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
    let blank_l3 = LodCoord::new(3, ChunkCoord::new(0, 0, 0));
    let blank_l4 = LodCoord::new(4, ChunkCoord::new(0, 0, 0));

    // 即使 backed_l1 距离更近且先入队，空白粗节点仍按 Reverse(level) 优先弹出，且 backed_l1 最后弹出。
    queue.push_regular(true, 0, 1, backed_l1);
    queue.push_regular(false, 0, 100, blank_l1);
    queue.push_regular(false, 0, 400, blank_l3);
    queue.push_regular(false, 0, 900, blank_l4);
    assert!(queue.has_blank());

    assert_eq!(queue.pop_fair(false), Some(blank_l4));
    assert_eq!(queue.pop_fair(false), Some(blank_l3));
    assert_eq!(queue.pop_fair(false), Some(blank_l1));
    assert!(!queue.has_blank());
    assert_eq!(queue.pop_fair(false), Some(backed_l1));
    assert_eq!(queue.pop_fair(false), None);

    // 2. 端到端验证：有已交付粗壳祖先兜底的节点与无兜底空白节点并存时，
    //    空白粗节点优先于兜底细节点、L4/L3 优先于同条件 L1，且近景 L0 保底配额不被饿死。
    let (generator, content, world) = setup_flat_world();
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_in_flight_gen: 8,
            max_in_flight_mesh: 8,
            unload_hysteresis: 0,
            max_lod: 4,
        },
    );
    let view = LodViewParams {
        camera_pos: [8.0, 20.0, 8.0],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 4,
        quality: LodQuality::Low,
        sse_threshold_override: None,
        root_radius: 6,
    };
    streamer.reconcile_view_inner(&world, view, true, false);

    // 找一个 desired 中的地表 L1 节点，假定其 L3 祖先已在屏作为旧粗壳兜底（stale_delivered）。
    let desired_l1 = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .find(|&lod| lod.level == 1 && streamer.classify_lod_node_cached(lod).may_have_surface())
        .expect("应存在带地表表面的 desired L1 节点");
    assert!(
        streamer
            .scheduling
            .lod_tree()
            .desired()
            .iter()
            .any(|&lod| lod.level >= 3 && streamer.classify_lod_node_cached(lod).may_have_surface()),
        "测试视图应包含 L3/L4 地表空白粗节点"
    );
    let backed_anc = desired_l1.parent().parent();
    assert_eq!(backed_anc.level, 3);
    let dummy_key = DeliveryKey::coarse(
        mesher::TransitionSpec::NONE,
        streamer.residency.coarse_content_rev(backed_anc),
        streamer.node_volume_tag(&world, backed_anc),
    );
    streamer
        .delivery
        .insert_delivered(backed_anc, DeliveredNode::new(dummy_key, true));
    streamer.insert_stale_delivered(backed_anc);
    streamer.scheduling.mark_pending_lod_reclassify_dirty();

    // 确保同时存在至少两个就绪 L0 地表构网任务与若干 pending_gen，以验证近景 L0 保底配额不被饿死。
    let mut ready_l0_count = 0_usize;
    let desired_l0s: Vec<ChunkCoord> = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .filter(|lod| lod.level == 0 && streamer.classify_lod_node_cached(**lod).may_have_surface())
        .map(|lod| lod.coord)
        .collect();
    for coord in desired_l0s.into_iter().take(4) {
        for dz in -1_i64..=1 {
            for dy in -1_i64..=1 {
                for dx in -1_i64..=1 {
                    if let Some(nb) = coord.offset(dx, dy, dz)
                        && !streamer.residency.has_chunk(nb)
                    {
                        let data = world.sample_chunk(nb).expect("sample nb");
                        streamer.install_loaded_l0_chunk(
                            &world,
                            nb,
                            data,
                            None,
                            residency::ChunkGenOrigin::Authoritative,
                        );
                    }
                }
            }
        }
        streamer.scheduling.mark_mesh_ready(coord);
        ready_l0_count += 1;
    }
    assert!(
        ready_l0_count >= 2,
        "测试场景应至少准备 2 个就绪地表 L0 构网任务"
    );

    streamer.reclassify_and_sort_pending_lod(streamer.scheduling.focus_chunk());
    assert!(
        streamer.scheduling.has_pending_blank_lod(),
        "应存在无兜底空白粗节点"
    );

    streamer.dispatch_pending(&world);
    let stats = streamer.stats();
    assert!(
        stats.in_flight_mesh >= 1,
        "存在空白粗节点时仍必须为近景 L0 保留保底构网配额，实得 {stats:?}"
    );
    assert!(
        streamer.scheduling.in_flight_lod_len() > streamer.scheduling.in_flight_mesh_len(),
        "空白粗节点存在时大部分构网槽位应优先分配给粗层铺底，实得 lod={} vs l0={}",
        streamer.scheduling.in_flight_lod_len(),
        streamer.scheduling.in_flight_mesh_len()
    );
    assert!(
        stats.in_flight_gen >= 1 && stats.in_flight_gen <= 4,
        "存在空白粗节点时 pending_gen 应受限流配额（max_in_flight_gen / 2）约束且保底不被饿死，实得 {}",
        stats.in_flight_gen
    );
    let dispatched_lods = streamer.scheduling.in_flight_lod_keys();
    let max_dispatched_lvl = dispatched_lods.iter().map(|l| l.level).max().unwrap_or(0);
    assert!(
        max_dispatched_lvl >= 3,
        "首批派发的空白粗节点应包含 L3/L4 高层级节点，实得 {dispatched_lods:?}"
    );
    assert!(
        !dispatched_lods.contains(&desired_l1),
        "有粗壳兜底的 L1 细化节点不得先于空白高层节点派发"
    );

    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);
    assert!(streamer.is_idle());
    streamer.shutdown();
}

#[test]
fn scheduling_frustum_prioritizes_in_frustum_queues_and_converges_to_idle() {
    use std::f32::consts::FRAC_PI_4;

    let (generator, content, world) = setup_flat_world();
    let mut streamer = VisualStreamer::new(
        generator,
        Arc::clone(&content),
        VisualStreamerConfig {
            max_in_flight_gen: 2,
            max_in_flight_mesh: 2,
            unload_hysteresis: 0,
            max_lod: 2,
        },
    );
    let mut ref_streamer = VisualStreamer::new(
        generator,
        Arc::clone(&content),
        VisualStreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 2,
        },
    );

    let view = LodViewParams {
        camera_pos: [8.0, 20.0, 8.0],
        fov_y_rad: FRAC_PI_4,
        max_lod: 2,
        quality: LodQuality::Low,
        sse_threshold_override: None,
        root_radius: 2,
    };
    let frustum = SchedulingFrustum::from_perspective(
        ChunkCoord::default(),
        view.camera_pos,
        bevy::math::Quat::IDENTITY,
        FRAC_PI_4,
        16.0 / 9.0,
        0.25,
        2000.0,
    )
    .expect("valid frustum");

    // 1. 验证 PendingGenQueue / ready_mesh / LightingScheduler 同距离视锥内先于视锥外。
    let front = ChunkCoord::new(0, 0, -4);
    let back = ChunkCoord::new(0, 0, 4);
    assert_eq!(frustum.tier_for_chunk(front), 0);
    assert_eq!(frustum.tier_for_chunk(back), 1);

    streamer.update_frustum(Some(frustum));
    let focus = ChunkCoord::new(0, 1, 0);
    streamer.scheduling.set_focus_chunk(focus);
    // 故意先入队背向区块，再入队前向区块。
    assert!(streamer.scheduling.enqueue_gen(back));
    assert!(streamer.scheduling.enqueue_gen(front));
    assert_eq!(streamer.scheduling.pop_pending_gen(), Some(front));
    assert_eq!(streamer.scheduling.pop_pending_gen(), Some(back));

    streamer.scheduling.mark_mesh_ready(back);
    streamer.scheduling.mark_mesh_ready(front);
    let sorted_ready = streamer.scheduling.take_sorted_ready_mesh_scratch(focus);
    assert_eq!(sorted_ready[0].2, front);
    assert_eq!(sorted_ready[1].2, back);
    streamer.scheduling.restore_ready_mesh_scratch(sorted_ready);
    streamer.scheduling.remove_pending_mesh(front);
    streamer.scheduling.remove_pending_mesh(back);

    let air_summary = ChunkLightSummary::extract(&ChunkData::uniform(VoxelSample::AIR), &content);
    streamer
        .lighting
        .upsert_summary_and_mark_dirty(back, air_summary.clone());
    streamer
        .lighting
        .upsert_summary_and_mark_dirty(front, air_summary);
    assert!(streamer.lighting.prepare_interactive_dirty(focus, |_| true));
    let mut light_batch = Vec::new();
    streamer
        .lighting
        .pop_interactive_batch(&mut light_batch, |_| true);
    assert_eq!(light_batch, vec![front, back]);
    streamer.lighting.clear_pending_and_sky_cache();

    // 2. 端到端切面调度与完全收敛等价性：视锥外任务最终全部完成且 LodTree/交付统计完全等价。
    streamer.reconcile_view_inner(&world, view, true, false);
    streamer.update_frustum(Some(frustum));
    streamer.dispatch_pending(&world);
    for lod in streamer.scheduling.in_flight_lod_keys() {
        assert_eq!(
            frustum.tier_for_lod(lod),
            0,
            "受限槽位下首批派发应优先命中外扩视锥内节点: {lod:?}"
        );
    }

    let mut events_frustum = Vec::new();
    streamer.wait_until_idle(&world, &mut events_frustum);
    assert!(streamer.is_idle());

    let mut events_ref = Vec::new();
    ref_streamer.update_view(&world, view);
    ref_streamer.wait_until_idle(&world, &mut events_ref);
    assert!(ref_streamer.is_idle());

    assert_eq!(
        streamer.scheduling.lod_tree().desired(),
        ref_streamer.scheduling.lod_tree().desired()
    );
    assert_eq!(
        streamer.spatial_demand_counts(&world),
        ref_streamer.spatial_demand_counts(&world)
    );
    assert_eq!(streamer.stats().lod_chunks, ref_streamer.stats().lod_chunks);

    streamer.shutdown();
    ref_streamer.shutdown();
}

#[test]
fn update_frustum_threshold_and_coarsening_priority_propagation() {
    use std::f32::consts::{FRAC_PI_4, PI};

    let (generator, content, world) = setup_flat_world();
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 2,
            ..Default::default()
        },
    );
    let view = LodViewParams {
        camera_pos: [8.0, 20.0, 8.0],
        fov_y_rad: FRAC_PI_4,
        max_lod: 2,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 2,
    };
    streamer.update_view(&world, view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);
    let desired_before = streamer.scheduling.lod_tree().desired().clone();

    let make_frustum = |yaw_rad: f32| {
        SchedulingFrustum::from_perspective(
            ChunkCoord::default(),
            view.camera_pos,
            bevy::math::Quat::from_rotation_y(yaw_rad),
            FRAC_PI_4,
            16.0 / 9.0,
            0.25,
            2000.0,
        )
        .unwrap()
    };

    let f0 = make_frustum(0.0);
    let f_small = make_frustum(2.0_f32.to_radians());
    let f_turn = make_frustum(PI);

    streamer.update_frustum(Some(f0));
    assert_eq!(streamer.scheduling_frustum(), Some(f0));

    // < 5° 微小抖动不得替换视锥，也不得触发重切。
    streamer.update_frustum(Some(f_small));
    assert_eq!(streamer.scheduling_frustum(), Some(f0));
    assert_eq!(streamer.scheduling.lod_tree().desired(), &desired_before);

    // > 5° 旋转更新视锥并置脏调度队列，同时绝不触发 LodTree 重切。
    let front = ChunkCoord::new(0, 0, -4);
    let back = ChunkCoord::new(0, 0, 4);
    let focus = ChunkCoord::new(0, 1, 0);
    streamer.scheduling.set_focus_chunk(focus);
    assert!(streamer.scheduling.enqueue_gen(front));
    assert!(streamer.scheduling.enqueue_gen(back));
    assert_eq!(streamer.scheduling.pop_pending_gen(), Some(front));
    assert!(streamer.scheduling.enqueue_gen(front));

    streamer.update_frustum(Some(f_turn));
    assert_eq!(streamer.scheduling_frustum(), Some(f_turn));
    assert_eq!(
        streamer.scheduling.lod_tree().desired(),
        &desired_before,
        "纯旋转更新调度视锥绝不得触发 LodTree::update 重切"
    );
    assert_eq!(
        streamer.scheduling.pop_pending_gen(),
        Some(back),
        "旋转 180° 后待生成堆应按新视锥优先弹出背转后的前向区块"
    );

    // 验证 refresh_coarsening_priorities 会把视锥边缘内粗化根的 frustum_tier=0 传播到视锥外依赖邻居。
    let (root, nb, dir, opp_face) = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .filter(|lod| lod.level > 0)
        .find_map(|r| {
            for (face, d) in [
                (mesher::TransitionFace::NegX, [1_i64, 0, 0]),
                (mesher::TransitionFace::PosX, [-1_i64, 0, 0]),
                (mesher::TransitionFace::NegZ, [0_i64, 0, 1]),
                (mesher::TransitionFace::PosZ, [0_i64, 0, -1]),
            ] {
                if let Some(nc) = r.coord.offset(d[0], d[1], d[2]) {
                    let nb = LodCoord::new(r.level, nc);
                    if streamer.is_desired(nb) {
                        return Some((r, nb, d, face));
                    }
                }
            }
            None
        })
        .expect("LodTree 中应存在同层水平邻接的粗尺度节点对");
    let edge_m = voxel::CHUNK_SIZE_METERS * (1_u32 << root.level) as f32;
    let rc = bevy::math::Vec3::new(
        (root.coord.x as f32 + 0.5) * edge_m,
        (root.coord.y as f32 + 0.5) * edge_m,
        (root.coord.z as f32 + 0.5) * edge_m,
    );
    let dir_v = bevy::math::Vec3::new(dir[0] as f32, dir[1] as f32, dir[2] as f32);
    let cam_pos = (rc - dir_v * (edge_m * 1.4)).to_array();
    let rot = bevy::math::Quat::from_rotation_arc(-bevy::math::Vec3::Z, -dir_v);
    let edge_frustum = SchedulingFrustum::from_perspective(
        ChunkCoord::default(),
        cam_pos,
        rot,
        FRAC_PI_4,
        16.0 / 9.0,
        0.25,
        2000.0,
    )
    .unwrap();
    assert_eq!(edge_frustum.tier_for_lod(root), 0);
    assert_eq!(edge_frustum.tier_for_lod(nb), 1);

    streamer.update_frustum(Some(edge_frustum));
    let child = root.children()[0];
    let dummy_l1 = DeliveryKey::coarse(
        mesher::TransitionSpec::NONE,
        streamer.residency.coarse_content_rev(child),
        streamer.node_volume_tag(&world, child),
    );
    streamer
        .delivery
        .insert_delivered(child, delivery_key::DeliveredNode::new(dummy_l1, true));
    streamer.insert_stale_delivered(child);
    let _ = streamer.delivery.remove_delivered(root);

    // 邻居 nb 已交付的过渡面规格与当前期望（面向 root 的面 opp_face）不同，构成 root 的 UpdateSpec 依赖。
    let cur_nb_spec = streamer.scheduling.lod_tree().transition_spec(nb);
    let old_nb_spec = mesher::TransitionSpec {
        faces: cur_nb_spec.faces ^ opp_face.bit(),
        neighbor_faces: cur_nb_spec.neighbor_faces,
    };
    streamer.delivery.insert_delivered(
        nb,
        delivery_key::DeliveredNode::new(
            DeliveryKey::coarse(
                old_nb_spec,
                streamer.residency.coarse_content_rev(nb),
                streamer.node_volume_tag(&world, nb),
            ),
            true,
        ),
    );
    assert!(streamer.sync_pending_spec_update(nb));
    streamer.refresh_coarsening_priorities();
    assert_eq!(
        streamer
            .delivery
            .coarsening_priority(nb, edge_frustum.tier_for_lod(nb))
            .map(|p| p.frustum_tier),
        Some(0),
        "被视锥内粗化根依赖的视锥外邻居必须自动继承 frustum_tier=0"
    );

    streamer.shutdown();
}

#[test]
fn enqueue_pending_lod_sort_immediately_refreshes_dirty_coarsen_priorities_without_blank_pollution()
{
    use crate::visual_streamer::delivery_key::DeliveredNode;

    let (generator, content, world) = setup_flat_world();
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 2,
            ..Default::default()
        },
    );
    let view = LodViewParams {
        camera_pos: [8.0, 20.0, 8.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        max_lod: 2,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 4,
    };
    streamer.update_view(&world, view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    let root = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .find(|lod| lod.level == 2)
        .expect("LodTree 应包含 L2 节点");
    let focus = streamer.scheduling.focus_chunk();
    let child = root.children()[0];
    let dummy_child_key = DeliveryKey::coarse(
        mesher::TransitionSpec::NONE,
        streamer.residency.coarse_content_rev(child),
        streamer.node_volume_tag(&world, child),
    );
    streamer
        .delivery
        .insert_delivered(child, DeliveredNode::new(dummy_child_key, true));
    streamer.insert_stale_delivered(child);
    let _ = streamer.delivery.remove_delivered(root);
    assert!(!streamer.delivery.is_lod_backed(root));

    // 先刷新一次粗化优先级表，使后续脏标刷新时该节点优先级值不变。
    streamer.refresh_coarsening_priorities();
    assert!(streamer.scheduling.pending_lod_is_empty());

    // 场景 1：pending_lod 先前为空且 coarsening_priorities_dirty == true 时重入队。
    streamer.delivery.mark_coarsening_priorities_dirty();
    streamer.enqueue_pending_lod(root, focus, true);
    assert!(streamer.scheduling.pending_lod_in_coarsen(root));
    assert!(
        !streamer.scheduling.has_pending_blank_lod(),
        "粗化节点重入队不得误入 regular 堆并污染 blank_count"
    );

    // 场景 2：pending_lod 先前包含同焦点非脏节点且 coarsening_priorities_dirty == true 时重入队。
    assert!(streamer.scheduling.remove_pending_lod(root));
    let other_l2 = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .find(|&lod| lod.level == 2 && lod != root)
        .expect("LodTree 应存在第二个 L2 节点");
    assert!(streamer.delivery.is_lod_backed(other_l2));
    streamer.enqueue_pending_lod(other_l2, focus, false);
    assert!(!streamer.scheduling.pending_lod_needs_reclassify(focus));

    streamer.delivery.mark_coarsening_priorities_dirty();
    streamer.enqueue_pending_lod(root, focus, true);
    assert!(streamer.scheduling.pending_lod_in_coarsen(root));
    assert!(
        !streamer.scheduling.has_pending_blank_lod(),
        "同焦点非脏队列下重入队粗化节点也不得误置 blank_count"
    );

    streamer.shutdown();
}

#[test]
fn on_lod_delivered_desired_leaf_skips_reclassify_while_stale_l2_unload_marks_dirty() {
    use crate::visual_streamer::delivery_key::DeliveredNode;

    let (generator, content, world) = setup_flat_world();
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 2,
            ..Default::default()
        },
    );
    let view = LodViewParams {
        camera_pos: [8.0, 20.0, 8.0],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 2,
        quality: LodQuality::Low,
        sse_threshold_override: None,
        root_radius: 4,
    };
    streamer.reconcile_view_inner(&world, view, true, false);
    let focus = streamer.scheduling.focus_chunk();
    streamer.reclassify_and_sort_pending_lod(focus);
    assert!(!streamer.scheduling.pending_lod_is_empty());
    assert!(!streamer.scheduling.pending_lod_reclassify_dirty());

    let desired_l2 = streamer
        .scheduling
        .lod_tree()
        .desired()
        .iter()
        .copied()
        .filter(|&lod| lod.level == 2 && streamer.classify_lod_node_cached(lod).may_have_surface())
        .min_by_key(|&lod| world_distance_sq(focus, lod))
        .expect("初始视图应包含带地表表面的 desired L2 叶节点");
    let l2_key = DeliveryKey::coarse(
        streamer.scheduling.lod_tree().transition_spec(desired_l2),
        streamer.residency.coarse_content_rev(desired_l2),
        streamer.node_volume_tag(&world, desired_l2),
    );
    streamer.upsert_delivered(desired_l2, DeliveredNode::new(l2_key, true));
    assert!(
        !streamer.scheduling.pending_lod_reclassify_dirty(),
        "交付常规期望粗叶节点不得触发 pending_lod 全表重分类脏标"
    );

    // 切到更高品质并收紧归一化 SSE 阈值，使距离最近的 desired_l2 分裂为更细期望子粗节点。
    let finer_view = LodViewParams {
        quality: LodQuality::High,
        sse_threshold_override: Some(LodQuality::High.sse_threshold() / 3.0),
        ..view
    };
    streamer.reconcile_view_inner(&world, finer_view, false, false);
    assert!(!streamer.is_desired(desired_l2));
    assert!(
        desired_l2
            .children()
            .into_iter()
            .any(|c| streamer.is_desired(c) && streamer.scheduling.pending_lod_contains(c)),
        "分裂后应存在待建期望 L1 后代位于 pending_lod"
    );
    streamer.reclassify_and_sort_pending_lod(streamer.scheduling.focus_chunk());
    assert!(!streamer.scheduling.pending_lod_reclassify_dirty());

    assert!(streamer.remove_delivered(desired_l2).is_some());
    assert!(
        streamer.scheduling.pending_lod_reclassify_dirty(),
        "卸载作为待细化后代祖先的 L2+ 旧粗节点必须触发 pending_lod 重分类"
    );

    streamer.shutdown();
}

#[test]
fn scheduling_frustum_far_clip_change_exceeds_update_threshold() {
    use std::f32::consts::FRAC_PI_4;

    let (generator, content, _world) = setup_flat_world();
    let mut streamer = VisualStreamer::new(generator, content, VisualStreamerConfig::default());

    let make_frustum = |near: f32, far: f32| {
        SchedulingFrustum::from_perspective(
            ChunkCoord::default(),
            [8.0, 20.0, 8.0],
            bevy::math::Quat::IDENTITY,
            FRAC_PI_4,
            16.0 / 9.0,
            near,
            far,
        )
        .expect("valid frustum")
    };

    let f_base = make_frustum(0.25, 200.0);
    let f_tiny_far = make_frustum(0.25, 201.0);
    let f_expanded_far = make_frustum(0.25, 600.0);
    let f_shifted_near = make_frustum(2.5, 200.0);

    assert!(!f_base.exceeds_update_threshold(&f_tiny_far));
    assert!(f_base.exceeds_update_threshold(&f_expanded_far));
    assert!(f_base.exceeds_update_threshold(&f_shifted_near));

    streamer.update_frustum(Some(f_base));
    assert_eq!(streamer.scheduling_frustum(), Some(f_base));

    streamer.update_frustum(Some(f_expanded_far));
    assert_eq!(
        streamer.scheduling_frustum(),
        Some(f_expanded_far),
        "原地拉大 far_clip 超过阈值时必须替换调度视锥"
    );

    streamer.shutdown();
}

#[test]
fn coarse_mesh_dirty_overlay_preserves_transition_slabs_and_blocks() {
    use mesher::{SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec};
    use worldgen::WorldgenScratch;

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 24.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let brick = core_brick(&content);
    let world = VoxelWorld::new(generator, content.emissive_rules());
    let mut gen_scratch = WorldgenScratch::default();
    let mut surf_scratch = SurfaceScratch::default();

    // 1. 以程序化基线子块作为“无差异脏叠加”对照，验证 Overlay 路径（含 CaveGridMeta 复用、
    //    相交面 OverlayL0Sampler 与不相交面纯程序化采样）与纯程序化路径逐顶点逐索引一致。
    let spec_multi = TransitionSpec {
        faces: TransitionFace::NegX.bit()
            | TransitionFace::PosX.bit()
            | TransitionFace::NegZ.bit()
            | TransitionFace::PosZ.bit(),
        neighbor_faces: [0; 6],
    };
    for level in [1_u8, 2_u8] {
        let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
        let mut proc_out = SurfaceGeometry::default();
        coarse_mesh::generate_lod_mesh_into(
            &generator,
            lod,
            &mut gen_scratch,
            &mut surf_scratch,
            spec_multi,
            volume_state::NodeVolumeTag::FullVolume,
            &mut proc_out,
        );
        assert!(
            !proc_out.indices.is_empty(),
            "前置条件：默认起伏地表 L{level}(0,0,0) 应产出非空网格"
        );

        let child_c0 = ChunkCoord::new(0, 0, 0);
        let child_far = ChunkCoord::new(1, 0, 1);
        let baseline_c0 = world.sample_chunk(child_c0).expect("sample c0");
        let baseline_far = world.sample_chunk(child_far).expect("sample c_far");
        let job = coarse_mesh::CoarseMeshJob::from_entries_for_test(
            lod,
            vec![
                (child_c0, Some(baseline_c0)),
                (child_far, Some(baseline_far)),
            ],
        );
        let mut overlay_out = SurfaceGeometry::default();
        coarse_mesh::CoarseMeshJob::run_or_procedural(
            Some(job),
            &generator,
            lod,
            &mut gen_scratch,
            &mut surf_scratch,
            spec_multi,
            volume_state::NodeVolumeTag::FullVolume,
            &mut overlay_out,
        );
        assert_eq!(
            overlay_out.vertices.len(),
            proc_out.vertices.len(),
            "L{level} 无差异脏叠加顶点数必须与纯程序化逐一一致"
        );
        assert_eq!(
            overlay_out.indices, proc_out.indices,
            "L{level} 无差异脏叠加索引必须与纯程序化逐位一致"
        );
        for (vi, (ov, pv)) in overlay_out
            .vertices
            .iter()
            .zip(proc_out.vertices.iter())
            .enumerate()
        {
            assert_eq!(
                ov.position, pv.position,
                "L{level} 顶点 {vi} 位置必须与纯程序化一致"
            );
            assert_eq!(
                ov.normal, pv.normal,
                "L{level} 顶点 {vi} 法线必须与纯程序化一致"
            );
            assert_eq!(
                ov.materials, pv.materials,
                "L{level} 顶点 {vi} 材质必须与纯程序化一致"
            );
            assert_eq!(
                ov.weights, pv.weights,
                "L{level} 顶点 {vi} 权重必须与纯程序化一致"
            );
        }
    }

    // 2. 真实权威编辑（自然雕刻 + 硬方块）：验证 CoarseMeshJob::prepare 从 VoxelWorld 读取脏载荷后，
    //    在 L1 与 L2（含 2×2×2 集群满足 L2 方块阈值 >= 8）均产出自然地形与硬方块复合网格。
    let mut dirty_world = VoxelWorld::new(generator, content.emissive_rules());
    let _ = dirty_world
        .edit_natural_sphere([4.0, 3.5, 4.0], 2.5, -96, generator.palette().rock)
        .expect("carve natural");
    for dz in 0..2 {
        for dy in 0..2 {
            for dx in 0..2 {
                let _ = dirty_world
                    .edit_block([6 + dx, 14 + dy, 6 + dz], brick)
                    .expect("place block");
            }
        }
    }
    let empty_cache = bevy::platform::collections::HashMap::default();
    let mut pack_scratch = MeshPackScratch::default();
    for level in [1_u8, 2_u8] {
        let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
        let job =
            coarse_mesh::CoarseMeshJob::prepare(&dirty_world, &empty_cache, &empty_cache, lod)
                .expect("应生成 CoarseMeshJob");
        let mut overlay_out = SurfaceGeometry::default();
        coarse_mesh::CoarseMeshJob::run_or_procedural(
            Some(job),
            &generator,
            lod,
            &mut gen_scratch,
            &mut surf_scratch,
            spec_multi,
            volume_state::NodeVolumeTag::FullVolume,
            &mut overlay_out,
        );
        assert!(
            !overlay_out.indices.is_empty(),
            "L{level} 含自然雕刻与硬方块的脏叠加应产出非空网格"
        );
        let packed = pack_terrain_mesh(&overlay_out, &mut pack_scratch).expect("packed mesh");
        assert!(
            packed.has_block_material(),
            "L{level} 脏叠加后的粗网格必须显现硬方块材质"
        );
    }
}

#[test]
fn coarse_error_scale_writes_back_relaxes_cut_and_invalidates_on_edit() {
    let (generator, content, mut world) = setup_flat_world();
    let brick = core_brick(&content);
    let mut streamer = VisualStreamer::new(
        generator,
        Arc::clone(&content),
        VisualStreamerConfig {
            max_lod: 2,
            ..Default::default()
        },
    );

    let target_l1 = LodCoord::new(1, ChunkCoord::new(4, 0, 0)); // x ∈ [128, 160) m
    let far_view = LodViewParams {
        camera_pos: [-150.0, 15.5, 8.0],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 2,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 6,
    };
    streamer.update_view(&world, far_view);
    assert!(
        streamer.is_desired(target_l1),
        "远距冷启动时 target_l1 应作为 L1 叶子构网"
    );

    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    let recorded_scale = streamer.scheduling.coarse_error_scale(target_l1);
    assert!(
        recorded_scale < 0.5,
        "平坦地形粗节点构网后应回写低 error_scale，实测 {recorded_scale}"
    );

    // 推进到 120m（>= 64m 保护圈）：默认 1.0 会裂开，但放宽后的 ~0.35 保持 L1 不无谓细化。
    let mid_view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        ..far_view
    };
    streamer.update_view(&world, mid_view);
    assert!(
        streamer.is_desired(target_l1),
        "已记录低 error_scale 的平坦 L1 在 120m 处应保持放宽"
    );

    // 在该粗节点区域放置硬方块编辑：coarse_error_scales 自动清零并立即恢复 1.0 全精度细分。
    let report = world
        .edit_block([260, 16, 16], brick)
        .expect("place block inside target_l1");
    assert!(report.affected_lods.contains(&target_l1));
    let _ = streamer.notify_world_edits(&world, &report);

    assert_eq!(
        streamer.scheduling.coarse_error_scale(target_l1),
        1.0,
        "编辑受影响粗节点后 coarse_error_scales 必须立即清零恢复默认 1.0"
    );
    assert!(
        streamer.scheduling.lod_tree().is_split(target_l1),
        "恢复 1.0 精度后 120m 处的 target_l1 必须当帧细分"
    );

    // 退回远距使 target_l1 重新以带硬方块的粗节点构网，其 error_scale 必须保持 1.0 保护建筑。
    streamer.update_view(&world, far_view);
    events.clear();
    streamer.wait_until_idle(&world, &mut events);
    assert_eq!(
        streamer.scheduling.coarse_error_scale(target_l1),
        1.0,
        "含硬方块编辑的粗节点重构网后必须保持 1.0 保护"
    );
    streamer.shutdown();
}

#[test]
fn distant_deep_caves_stay_unevaluated_and_switch_to_full_volume_on_approach() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let world = VoxelWorld::new(generator, content.emissive_rules());

    // 确定性定位一个处于深地下（含 12m 表面带余量宏观 AlwaysSolid）但全量 f_final 存在真实洞穴表面的 L0 块。
    let mut deep_cave_coord = None;
    'search: for cz in -4..=4_i64 {
        for cx in -4..=4_i64 {
            let c = ChunkCoord::new(cx, -4, cz);
            if generator.classify_macro_lod_node_with_band(LodCoord::l0(c), 24.0)
                != voxel::RegionClass::AlwaysSolid
            {
                continue;
            }
            let slots: [Option<Arc<ChunkData>>; 27] = std::array::from_fn(|slot| {
                let dx = (slot % 3) as i64 - 1;
                let dy = ((slot / 3) % 3) as i64 - 1;
                let dz = (slot / 9) as i64 - 1;
                let nb = c.offset(dx, dy, dz)?;
                Some(Arc::new(generator.generate_chunk(nb)))
            });
            if !is_guaranteed_empty_l0(&slots) && build_l0_mesh(c, &slots).1.is_some() {
                deep_cave_coord = Some(c);
                break 'search;
            }
        }
    }
    let deep_cave_coord = deep_cave_coord.expect("前置条件：cy = -4 内应存在非空真实洞穴 L0 块");
    let deep_center_m = [
        (deep_cave_coord.x as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
        (deep_cave_coord.y as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
        (deep_cave_coord.z as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
    ];

    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 2,
            ..Default::default()
        },
    );

    // 1. 相机位于 240m 外地表：深洞区域必须保持 Unevaluated（零分裂、零生成、零网格）。
    let far_view = LodViewParams {
        camera_pos: [deep_center_m[0] + 240.0, 20.0, deep_center_m[2]],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 2,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 5,
    };
    streamer.update_view(&world, far_view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    let deep_l0 = LodCoord::l0(deep_cave_coord);
    assert_eq!(
        streamer.node_volume_tag(&world, deep_l0),
        volume_state::NodeVolumeTag::Unevaluated
    );
    let covering = streamer
        .desired_covering_node(deep_l0)
        .expect("远距视野应覆盖深洞所在粗节点");
    assert_eq!(
        streamer.node_volume_tag(&world, covering),
        volume_state::NodeVolumeTag::Unevaluated
    );
    assert!(
        !streamer.delivered_non_empty(covering),
        "Unevaluated 深洞覆盖节点不得生成任何视觉网格"
    );
    assert!(
        !streamer.residency.has_chunk(deep_cave_coord),
        "Unevaluated 深洞 L0 块不得触发任何体素生成"
    );

    // 2. 相机移动到该深地下洞穴内部（进入 ActiveBox 内核）：无缝切换为 FullVolume 并生成真实洞穴网格。
    let cave_view = LodViewParams {
        camera_pos: deep_center_m,
        ..far_view
    };
    streamer.update_view(&world, cave_view);
    events.clear();
    streamer.wait_until_idle(&world, &mut events);

    assert_eq!(
        streamer.node_volume_tag(&world, deep_l0),
        volume_state::NodeVolumeTag::FullVolume
    );
    assert!(
        streamer.is_desired_l0(deep_cave_coord),
        "进入 ActiveBox 后深洞 L0 块应进入期望精细切面"
    );
    assert!(
        streamer.residency.has_chunk(deep_cave_coord),
        "进入 ActiveBox 后深洞 L0 块应完成真实体素加载"
    );
    assert!(
        streamer.delivered_non_empty(deep_l0),
        "进入 ActiveBox 后深洞 L0 块必须交付非空真实洞穴网格"
    );

    streamer.shutdown();
}

#[test]
fn active_shell_to_full_volume_and_surface_band_neighbor_remesh_seamlessly() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let world = VoxelWorld::new(generator, content.emissive_rules());

    // 找到一对沿 +X 相邻的深地下洞穴块 (c_eval, c_nb)，交界处两侧均为洞穴空气，
    // 确保 c_eval 处于 ActiveBox +X 壳层时封口，前移后 c_eval 进入 FullVolume 内核、c_nb 进入 ActiveShell。
    let mut pair = None;
    'search: for cz in -8..=8_i64 {
        for cx in -8..=8_i64 {
            let c_eval = ChunkCoord::new(cx, -3, cz);
            let c_nb = c_eval.offset(1, 0, 0).unwrap();
            if generator.classify_macro_lod_node_with_band(LodCoord::l0(c_eval), 24.0)
                != voxel::RegionClass::AlwaysSolid
                || generator.classify_macro_lod_node_with_band(LodCoord::l0(c_nb), 24.0)
                    != voxel::RegionClass::AlwaysSolid
            {
                continue;
            }
            let d_eval = generator.generate_chunk(c_eval);
            let d_nb = generator.generate_chunk(c_nb);
            let mut has_open_seam = false;
            for lz in 1..31_u8 {
                for ly in 1..31_u8 {
                    let s_left = d_eval.get(voxel::LocalPos::new(31, ly, lz).unwrap().index());
                    let s_right = d_nb.get(voxel::LocalPos::new(0, ly, lz).unwrap().index());
                    if !s_left.natural.is_inside() && !s_right.natural.is_inside() {
                        has_open_seam = true;
                        break;
                    }
                }
                if has_open_seam {
                    break;
                }
            }
            if has_open_seam {
                pair = Some((c_eval, c_nb));
                break 'search;
            }
        }
    }
    let (c_eval, c_nb) = pair.expect("前置条件：cy = -3 应存在跨 +X 边界连通的深洞邻块对");
    let center_y_m = (c_eval.y as f32 + 0.5) * voxel::CHUNK_SIZE_METERS;
    let center_z_m = (c_eval.z as f32 + 0.5) * voxel::CHUNK_SIZE_METERS;

    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 0,
            unload_hysteresis: 0,
            ..Default::default()
        },
    );

    // 1. 令 anchor = c_eval.offset(-4, 0, 0)：c_eval 处于 ActiveBox +X 壳层（ActiveShell），c_nb 在盒外（Unevaluated）。
    let anchor_before = c_eval
        .offset(-volume_state::ACTIVE_BOX_HALF_EXTENT_CHUNKS, 0, 0)
        .unwrap();
    let edge_before = LodViewParams {
        camera_pos: [
            (anchor_before.x as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
            center_y_m,
            center_z_m,
        ],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 0,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 6,
    };
    streamer.update_view(&world, edge_before);
    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    let eval_lod = LodCoord::l0(c_eval);
    let nb_lod = LodCoord::l0(c_nb);
    assert!(matches!(
        streamer.node_volume_tag(&world, eval_lod),
        volume_state::NodeVolumeTag::ActiveShell { .. }
    ));
    assert_eq!(
        streamer.node_volume_tag(&world, nb_lod),
        volume_state::NodeVolumeTag::Unevaluated
    );
    assert!(
        !streamer.residency.has_chunk(c_nb),
        "Unevaluated 邻块不得触发生成"
    );
    assert!(
        !streamer.residency.has_supply_ref(c_nb),
        "严禁为 Unevaluated 邻块登记供给引用"
    );

    let key_before = streamer.delivered_key(eval_lod).expect("c_eval 应已交付");
    let mesh_before = events
        .iter()
        .rev()
        .find_map(|e| match e {
            VisualEvent::MeshReady { coord, mesh } if *coord == eval_lod => mesh.clone(),
            VisualEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .find(|(c, _)| *c == eval_lod)
                .and_then(|(_, m)| m.clone()),
            _ => None,
        })
        .expect("ActiveShell 壳层 c_eval 应交付带平滑封口的非空网格");

    // 2. 相机前移 1 块：c_nb 进入 ActiveShell，c_eval 进入 FullVolume 内核，重网拆除旧封口并交付 c_nb。
    let anchor_after = anchor_before.offset(1, 0, 0).unwrap();
    let edge_after = LodViewParams {
        camera_pos: [
            (anchor_after.x as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
            center_y_m,
            center_z_m,
        ],
        ..edge_before
    };
    streamer.update_view(&world, edge_after);
    events.clear();
    streamer.wait_until_idle(&world, &mut events);

    assert_eq!(
        streamer.node_volume_tag(&world, eval_lod),
        volume_state::NodeVolumeTag::FullVolume
    );
    assert!(matches!(
        streamer.node_volume_tag(&world, nb_lod),
        volume_state::NodeVolumeTag::ActiveShell { .. }
    ));
    let key_after = streamer
        .delivered_key(eval_lod)
        .expect("重网后 c_eval 应处于已交付状态");
    assert_ne!(
        key_before, key_after,
        "ActiveShell -> FullVolume 后 c_eval 的 DeliveryKey (volume_tag) 必须更新"
    );
    assert!(
        streamer.delivered_non_empty(nb_lod),
        "进入 ActiveShell 后 c_nb 必须交付非空洞穴网格"
    );

    let remeshed_arc = events
        .iter()
        .rev()
        .find_map(|e| match e {
            VisualEvent::MeshReady { coord, mesh } if *coord == eval_lod => Some(mesh.clone()),
            VisualEvent::MeshSwap(batch) => batch
                .install
                .iter()
                .find(|(c, _)| *c == eval_lod)
                .map(|(_, m)| m.clone()),
            _ => None,
        })
        .expect("volume_tag 变化后必须重新交付 c_eval 网格以拆除旧封口");

    let expected_slots: [Option<Arc<ChunkData>>; 27] = std::array::from_fn(|slot| {
        let dx = (slot % 3) as i64 - 1;
        let dy = ((slot / 3) % 3) as i64 - 1;
        let dz = (slot / 9) as i64 - 1;
        let nb = c_eval.offset(dx, dy, dz)?;
        Some(Arc::new(generator.generate_chunk(nb)))
    });
    let expected_after = build_l0_mesh(c_eval, &expected_slots).1;
    match (remeshed_arc, expected_after) {
        (Some(actual), Some(expected)) => {
            assert_eq!(actual.vertex_count, expected.vertex_count);
            assert_eq!(actual.index_count, expected.index_count);
            assert_ne!(
                actual.index_count, mesh_before.index_count,
                "拆除壳层封口前后网格索引数应发生变化"
            );
        }
        (None, None) => {}
        (a, b) => panic!(
            "重网后空/非空必须与全量邻域构网一致: actual={}, expected={}",
            a.is_some(),
            b.is_some()
        ),
    }

    streamer.shutdown();
}

#[test]
fn distant_dirty_edit_uses_surface_band_baseline_and_overlays_real_edits() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let brick = core_brick(&content);
    let mut world = VoxelWorld::new(generator, content.emissive_rules());

    let mut streamer = VisualStreamer::new(
        generator,
        Arc::clone(&content),
        VisualStreamerConfig {
            max_lod: 2,
            ..Default::default()
        },
    );

    // 相机在 [0, -20, 0]，视野半径覆盖到 289m 外的深矿节点 [200, -80, 200] m。
    let view = LodViewParams {
        camera_pos: [0.0, -20.0, 0.0],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 2,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 5,
    };
    streamer.update_view(&world, view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    let edit_voxel = [400_i64, -160_i64, 400_i64];
    let edit_c0 = ChunkCoord::from_world_voxel(edit_voxel[0], edit_voxel[1], edit_voxel[2]);
    let edit_l0 = LodCoord::l0(edit_c0);
    let cov_before = streamer
        .desired_covering_node(edit_l0)
        .expect("远距深矿区域应在根窗口覆盖范围内");
    assert_eq!(
        streamer.node_volume_tag(&world, cov_before),
        volume_state::NodeVolumeTag::Unevaluated
    );
    assert!(!streamer.delivered_non_empty(cov_before));

    // 在 285m 外的深矿区域（[200, -80, 200] m）挖出空室并放置硬方块：
    // 远端非 ActiveBox 节点的程序化基线仍保持 SurfaceBand，脏块由 VDB 完整叠加，不打开未封口程序化虫洞。
    let r1 = world
        .edit_natural_sphere([200.0, -80.0, 200.0], 6.0, -120, generator.palette().rock)
        .expect("carve distant deep room");
    let _ = streamer.notify_world_edits(&world, &r1);
    let r2 = world
        .edit_block(edit_voxel, brick)
        .expect("place distant deep brick");
    let _ = streamer.notify_world_edits(&world, &r2);

    events.clear();
    streamer.wait_until_idle(&world, &mut events);

    assert_eq!(
        streamer.node_volume_tag(&world, edit_l0),
        volume_state::NodeVolumeTag::SurfaceBand
    );
    let cov_after = streamer
        .desired_covering_node(edit_l0)
        .expect("脏编辑后应仍处于期望切面");
    assert_eq!(
        streamer.node_volume_tag(&world, cov_after),
        volume_state::NodeVolumeTag::SurfaceBand
    );
    assert!(
        streamer.delivered_non_empty(cov_after),
        "远处深矿脏编辑节点必须叠加 VDB 并交付非空网格"
    );

    streamer.shutdown();
}

#[test]
fn lazy_volume_six_faces_and_vertical_transition_are_watertight() {
    use std::collections::BTreeMap;
    use worldgen::LazyVolumeEval;

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct QPos([i32; 3]);

    let qpos = |p: [f32; 3]| -> QPos {
        QPos([
            (p[0] * 1024.0).round() as i32,
            (p[1] * 1024.0).round() as i32,
            (p[2] * 1024.0).round() as i32,
        ])
    };
    let count_open_edges = |world_meshes: &[&SurfaceGeometry], offsets: &[[f32; 3]]| -> usize {
        let mut edge_counts: BTreeMap<(QPos, QPos), i32> = BTreeMap::new();
        for (geom, off) in world_meshes.iter().zip(offsets.iter()) {
            for tri in geom.indices.chunks_exact(3) {
                let p = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                let v = p.map(|idx| {
                    let vp = geom.vertices[idx].position;
                    [vp[0] + off[0], vp[1] + off[1], vp[2] + off[2]]
                });
                for k in 0..3 {
                    let qa = qpos(v[k]);
                    let qb = qpos(v[(k + 1) % 3]);
                    if qa == qb {
                        continue;
                    }
                    let (lo, hi, dir) = if qa < qb { (qa, qb, 1) } else { (qb, qa, -1) };
                    *edge_counts.entry((lo, hi)).or_default() += dir;
                }
            }
        }
        edge_counts.values().filter(|&&c| c != 0).count()
    };

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let mut gen_scratch = WorldgenScratch::default();
    let mut surf_scratch = SurfaceScratch::default();

    // 场景 A：2×2×2 深地下活动盒在全 6 个方向均存在洞穴穿透边界，被 Unevaluated 实心岩包围。
    // 实测 mesher::extract_mc_transvoxel_into / extract_surface_into 构网后零开放边且 6 向均有封口三角形。
    let active_min_c = [0_i64, -4, 0];
    let active_box = (
        [
            active_min_c[0] as i128 * 32,
            active_min_c[1] as i128 * 32,
            active_min_c[2] as i128 * 32,
        ],
        [
            (active_min_c[0] + 2) as i128 * 32,
            (active_min_c[1] + 2) as i128 * 32,
            (active_min_c[2] + 2) as i128 * 32,
        ],
    );
    let lazy_eval = LazyVolumeEval {
        surface_band_voxels: 24.0,
        active_box_voxels: Some(active_box),
    };
    let rock_chunk = Arc::new(ChunkData::uniform(generator.rock_sample()));
    let mut box_chunks: std::collections::HashMap<ChunkCoord, Arc<ChunkData>> =
        std::collections::HashMap::new();
    for dz in 0..2_i64 {
        for dy in 0..2_i64 {
            for dx in 0..2_i64 {
                let c = ChunkCoord::new(
                    active_min_c[0] + dx,
                    active_min_c[1] + dy,
                    active_min_c[2] + dz,
                );
                let data = Arc::new(generator.generate_chunk_with_lazy_volume(
                    c,
                    lazy_eval,
                    &mut gen_scratch,
                ));
                box_chunks.insert(c, data);
            }
        }
    }

    let mut geoms = Vec::new();
    let mut offsets = Vec::new();
    let mut face_sealed = [false; 6];
    let (bmin, bmax) = active_box;
    for &c in box_chunks.keys() {
        let refs_owned: [Arc<ChunkData>; 27] = std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let nb = c.offset(dx, dy, dz).unwrap();
            box_chunks
                .get(&nb)
                .cloned()
                .unwrap_or_else(|| Arc::clone(&rock_chunk))
        });
        let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(refs_owned[i].as_ref()));
        let nb_grid = mesher::ChunkNeighborhood::from_grid(refs).unwrap();
        let mut geom = SurfaceGeometry::default();
        mesher::extract_mc_transvoxel_into(
            &nb_grid,
            &mut surf_scratch,
            0,
            mesher::TransitionSpec::NONE,
            &mut geom,
        );
        let [ox, oy, oz] = c.origin_voxel().unwrap();
        let off = [ox as f32, oy as f32, oz as f32];
        for v in &geom.vertices {
            let wx = v.position[0] + off[0];
            let wy = v.position[1] + off[1];
            let wz = v.position[2] + off[2];
            if wx <= bmin[0] as f32 + 6.5 {
                face_sealed[0] = true;
            }
            if wx >= bmax[0] as f32 - 6.5 {
                face_sealed[1] = true;
            }
            if wy <= bmin[1] as f32 + 6.5 {
                face_sealed[2] = true;
            }
            if wy >= bmax[1] as f32 - 6.5 {
                face_sealed[3] = true;
            }
            if wz <= bmin[2] as f32 + 6.5 {
                face_sealed[4] = true;
            }
            if wz >= bmax[2] as f32 - 6.5 {
                face_sealed[5] = true;
            }
        }
        geoms.push(geom);
        offsets.push(off);
    }
    let geom_refs: Vec<&SurfaceGeometry> = geoms.iter().collect();
    let total_tris: usize = geoms.iter().map(|g| g.indices.len() / 3).sum();
    assert!(total_tris > 0, "2×2×2 深洞活动盒必须产生有效网格");
    assert_eq!(
        face_sealed, [true; 6],
        "Evaluated <-> Unevaluated 全 6 个方向（含 -X/-Y/-Z）必须均产生闭合封口三角形: {face_sealed:?}"
    );
    assert_eq!(
        count_open_edges(&geom_refs, &offsets),
        0,
        "全 6 向封口与块间接缝必须严格零开放边（水密守恒）"
    );

    // 场景 B：垂直 1:2 Transvoxel 过渡面（L1 在上方 + 4 个 L0 在下方，共有 -Y 过渡面）水密验证。
    let l1 = LodCoord::new(1, ChunkCoord::new(0, -2, 0)); // [0, 64) x [-128, -64) x [0, 64)
    let trans_box = ([0_i128, -160, 0], [64_i128, -64, 64]);
    let trans_lazy = LazyVolumeEval {
        surface_band_voxels: 24.0,
        active_box_voxels: Some(trans_box),
    };
    let spec_neg_y = mesher::TransitionSpec::uniform(mesher::TransitionFace::NegY.bit());
    let (_fill, cave_meta) = {
        let (dens, mats) = surf_scratch.halo_buffers_mut();
        generator.fill_lod_halo_with_lazy_volume(
            l1,
            Some(trans_lazy),
            &mut gen_scratch,
            dens,
            mats,
            false,
            true,
        )
    };
    let mut sampler =
        worldgen::ProceduralL0Sampler::with_cave_cache(&generator, &gen_scratch, cave_meta)
            .with_lazy_volume(Some(trans_lazy));
    let l1_origin = l1.origin_voxel().unwrap();
    let l1_origin_i128 = [
        i128::from(l1_origin[0]),
        i128::from(l1_origin[1]),
        i128::from(l1_origin[2]),
    ];
    surf_scratch.fill_transition_slab_shared_l0(mesher::TransitionFace::NegY, 0, |dx, dy, dz| {
        sampler.sample_natural(
            l1_origin_i128[0] + i128::from(dx),
            l1_origin_i128[1] + i128::from(dy),
            l1_origin_i128[2] + i128::from(dz),
        )
    });
    let mut l1_geom = SurfaceGeometry::default();
    surf_scratch.extract_mc_transvoxel_bisected(
        1,
        l1_origin_i128,
        spec_neg_y,
        |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
        &mut l1_geom,
    );

    let mut l0_bot_chunks = std::collections::HashMap::new();
    for cz in 0..2_i64 {
        for cx in 0..2_i64 {
            let c = ChunkCoord::new(cx, -5, cz);
            let data = Arc::new(generator.generate_chunk_with_lazy_volume(
                c,
                trans_lazy,
                &mut gen_scratch,
            ));
            l0_bot_chunks.insert(c, data);
        }
    }
    let mut combined_geoms = vec![l1_geom];
    let mut combined_offsets = vec![[
        l1_origin[0] as f32,
        l1_origin[1] as f32,
        l1_origin[2] as f32,
    ]];
    for &c in l0_bot_chunks.keys() {
        let refs_owned: [Arc<ChunkData>; 27] = std::array::from_fn(|slot| {
            let dx = (slot % 3) as i64 - 1;
            let dy = ((slot / 3) % 3) as i64 - 1;
            let dz = (slot / 9) as i64 - 1;
            let nb = c.offset(dx, dy, dz).unwrap();
            if let Some(chunk) = l0_bot_chunks.get(&nb) {
                Arc::clone(chunk)
            } else if nb.y == -4 && (0..2).contains(&nb.x) && (0..2).contains(&nb.z) {
                Arc::new(generator.generate_chunk_with_lazy_volume(
                    nb,
                    trans_lazy,
                    &mut gen_scratch,
                ))
            } else {
                Arc::clone(&rock_chunk)
            }
        });
        let refs: [Option<&ChunkData>; 27] = std::array::from_fn(|i| Some(refs_owned[i].as_ref()));
        let nb_grid = mesher::ChunkNeighborhood::from_grid(refs).unwrap();
        let mut geom = SurfaceGeometry::default();
        mesher::extract_surface_into(&nb_grid, &mut surf_scratch, &mut geom);
        let [ox, oy, oz] = c.origin_voxel().unwrap();
        combined_geoms.push(geom);
        combined_offsets.push([ox as f32, oy as f32, oz as f32]);
    }
    let combined_refs: Vec<&SurfaceGeometry> = combined_geoms.iter().collect();
    let combined_tris: usize = combined_geoms.iter().map(|g| g.indices.len() / 3).sum();
    assert!(
        combined_tris > 0,
        "垂直 1:2 Transvoxel 过渡场景必须产生有效网格"
    );
    assert_eq!(
        count_open_edges(&combined_refs, &combined_offsets),
        0,
        "垂直 1:2 Transvoxel 过渡面与 L0 拼接及 6 向封口必须严格零开放边"
    );
}

#[test]
fn underground_outside_surface_band_skips_far_and_materializes_inside_active_box() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 40, // 地表位于 y = 40 * 0.5 = 20.0m
        sea_level: -10,
        relief: 0.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let world = VoxelWorld::new(generator, content.emissive_rules());

    // 找到一个 cy = 0（y ∈ [0, 16m)，距地表 20m 仅 4m..20m）在浅地下 4m..12m（wy ∈ [16, 31]）含真实洞穴空气的区块。
    let mut shallow_coord = None;
    'search: for cz in -8..=8_i64 {
        for cx in -8..=8_i64 {
            let c = ChunkCoord::new(cx, 0, cz);
            let data = generator.generate_chunk(c);
            let mut has_shallow_cave_air = false;
            for lz in 4..28_u8 {
                for lx in 4..28_u8 {
                    for ly in 20..32_u8 {
                        let s = data.get(voxel::LocalPos::new(lx, ly, lz).unwrap().index());
                        if !s.natural.is_inside() {
                            has_shallow_cave_air = true;
                            break;
                        }
                    }
                    if has_shallow_cave_air {
                        break;
                    }
                }
                if has_shallow_cave_air {
                    break;
                }
            }
            if has_shallow_cave_air {
                shallow_coord = Some(c);
                break 'search;
            }
        }
    }
    let shallow_coord = shallow_coord.expect("前置条件：y=20m 地形下 cy=0 应存在浅层洞穴通道");
    let shallow_l0 = LodCoord::l0(shallow_coord);

    assert_ne!(
        generator.classify_macro_lod_node_with_band(shallow_l0, 24.0),
        voxel::RegionClass::AlwaysSolid,
        "距地表 4m..12m 的 cy=0 区块在 band=24 格下不得被误判为 AlwaysSolid"
    );
    assert_eq!(
        generator.classify_macro_lod_node_with_band(shallow_l0, 0.0),
        voxel::RegionClass::AlwaysSolid,
        "距地表 >= 4m 的 cy=0 区块在 band=0 格下应归类为 AlwaysSolid"
    );

    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 0,
            ..Default::default()
        },
    );
    let far_cam = [
        (shallow_coord.x as f32 + 0.5) * voxel::CHUNK_SIZE_METERS + 250.0,
        25.0,
        (shallow_coord.z as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
    ];
    let view = LodViewParams {
        camera_pos: far_cam,
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 0,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 20,
    };
    streamer.update_view(&world, view);
    let expected_far_tag = if generator.classify_macro_lod_node_with_band(
        shallow_l0,
        volume_state::VISUAL_SURFACE_DETAIL_BAND_VOXELS,
    ) == voxel::RegionClass::AlwaysSolid
    {
        volume_state::NodeVolumeTag::Unevaluated
    } else {
        volume_state::NodeVolumeTag::SurfaceBand
    };
    assert_eq!(
        streamer.node_volume_tag(&world, shallow_l0),
        expected_far_tag,
        "活动盒外浅地下区块的分类必须与当前默认表面带一致"
    );

    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);
    assert_eq!(
        streamer.delivered_non_empty(shallow_l0),
        expected_far_tag != volume_state::NodeVolumeTag::Unevaluated,
        "活动盒外交付状态必须与表面带裁剪策略一致"
    );

    // 相机靠近进入 ActiveBox 内核后，同一地下洞穴块必须转为 FullVolume 并交付完整网格。
    let near_cam = [
        (shallow_coord.x as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
        (shallow_coord.y as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
        (shallow_coord.z as f32 + 0.5) * voxel::CHUNK_SIZE_METERS,
    ];
    streamer.update_view(
        &world,
        LodViewParams {
            camera_pos: near_cam,
            ..view
        },
    );
    assert_eq!(
        streamer.node_volume_tag(&world, shallow_l0),
        volume_state::NodeVolumeTag::FullVolume,
        "进入 ActiveBox 内核后必须转为 FullVolume"
    );
    events.clear();
    streamer.wait_until_idle(&world, &mut events);
    assert!(
        streamer.delivered_non_empty(shallow_l0),
        "进入 ActiveBox 后地下洞穴块必须交付完整网格"
    );

    streamer.shutdown();
}

#[test]
fn active_box_boundary_pacing_converges_with_zero_supply_leaks() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let world = VoxelWorld::new(generator, content.emissive_rules());
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 0,
            unload_hysteresis: 0,
            ..Default::default()
        },
    );

    let view_a = LodViewParams {
        camera_pos: [15.0, -48.0, 8.0], // anchor.x = 0
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 0,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 6,
    };
    streamer.update_view(&world, view_a);
    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    // 暂停构网并前移跨过边界（anchor.x = 0 -> 1），让边界新入盒深洞块进入 needs_mesh / 登记供给闭包；
    // 随后在异步回包前立刻退回原点，反复来回踱步测试。
    streamer.set_in_flight_limits(1, 0);
    let view_b = LodViewParams {
        camera_pos: [17.0, -48.0, 8.0], // anchor.x = 1
        ..view_a
    };
    for _ in 0..4 {
        let mut step_events = Vec::new();
        streamer.update_view_for_poll(&world, view_b);
        streamer.poll_with_budget(
            &world,
            std::time::Duration::from_millis(1),
            &mut step_events,
        );
        streamer.update_view_for_poll(&world, view_a);
        streamer.poll_with_budget(
            &world,
            std::time::Duration::from_millis(1),
            &mut step_events,
        );
    }

    // 恢复正常并发预算并等待收敛：绝不卡死在 needs_mesh / pending_gen，且所有 Unevaluated 块供给计数为 0。
    streamer.set_in_flight_limits(64, 64);
    events.clear();
    streamer.wait_until_idle(&world, &mut events);
    assert!(streamer.is_idle(), "来回踱步后必须完全收敛到 idle");

    for dz in -6..=6_i64 {
        for dy in -6..=2_i64 {
            for dx in -6..=6_i64 {
                let c = ChunkCoord::new(dx, -3 + dy, dz);
                if streamer
                    .node_volume_tag(&world, LodCoord::l0(c))
                    .is_unevaluated()
                {
                    assert!(
                        !streamer.residency.has_supply_ref(c),
                        "Unevaluated 块 {c:?} 残留 supply_refcounts 泄漏"
                    );
                    assert!(
                        !streamer.residency.has_chunk(c),
                        "Unevaluated 块 {c:?} 残留视觉驻留块"
                    );
                    assert!(
                        streamer.residency.get_supply_chunk(c).is_none(),
                        "Unevaluated 块 {c:?} 残留供给块缓存"
                    );
                }
            }
        }
    }

    streamer.shutdown();
}

#[test]
fn sub_16m_cross_chunk_step_and_distant_boundary_edit_neighbor_preserved() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let mut world = VoxelWorld::new(generator, content.emissive_rules());
    let mut streamer = VisualStreamer::new(
        generator,
        Arc::clone(&content),
        VisualStreamerConfig {
            max_lod: 0,
            unload_hysteresis: 0,
            ..Default::default()
        },
    );

    // 1. 单步 <= 16m 跨块移动（分别测 0.2m 微跨块与 15.9m 单步跨块）：无漏扫，壳层与内核切换完整对账。
    let v0 = LodViewParams {
        camera_pos: [15.9, -48.0, 8.0], // anchor.x = 0
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 0,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 6,
    };
    streamer.update_view(&world, v0);
    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);

    // 0.2m 跨块 -> anchor.x = 1
    let v1 = LodViewParams {
        camera_pos: [16.1, -48.0, 8.0],
        ..v0
    };
    streamer.update_view(&world, v1);
    events.clear();
    streamer.wait_until_idle(&world, &mut events);
    assert_eq!(
        streamer.node_volume_tag(&world, LodCoord::l0(ChunkCoord::new(5, -3, 0))),
        volume_state::NodeVolumeTag::ActiveShell {
            rel_min_chunk: [-8, -4, -4]
        },
        "0.2m 跨块后 x=5 必须切入 ActiveShell"
    );
    assert_eq!(
        streamer.node_volume_tag(&world, LodCoord::l0(ChunkCoord::new(4, -3, 0))),
        volume_state::NodeVolumeTag::FullVolume,
        "0.2m 跨块后原壳层 x=4 必须进入 FullVolume 内核"
    );

    // 再从 16.1m 单步移动 15.9m 到 32.0m（anchor.x = 1 -> 2）
    let v2 = LodViewParams {
        camera_pos: [32.0, -48.0, 8.0],
        ..v0
    };
    streamer.update_view(&world, v2);
    events.clear();
    streamer.wait_until_idle(&world, &mut events);
    assert_eq!(
        streamer.node_volume_tag(&world, LodCoord::l0(ChunkCoord::new(6, -3, 0))),
        volume_state::NodeVolumeTag::ActiveShell {
            rel_min_chunk: [-8, -4, -4]
        },
        "单步 15.9m 跨块后 x=6 必须切入 ActiveShell"
    );
    assert_eq!(
        streamer.node_volume_tag(&world, LodCoord::l0(ChunkCoord::new(5, -3, 0))),
        volume_state::NodeVolumeTag::FullVolume,
        "单步 15.9m 跨块后原壳层 x=5 必须进入 FullVolume 内核"
    );
    assert!(streamer.is_target_delivered_desired(&world, LodCoord::l0(ChunkCoord::new(5, -3, 0))));

    // 2. 64m..248m 远端深地下跨块边界编辑：编辑 (10, -4, 0) -X 边缘（world_x = 320），
    //    使纯未写入 VDB 的 -X 邻块 (9, -4, 0) 进入 dirty_chunks：绝不得被 Unevaluated 误杀！
    streamer.update_view(
        &world,
        LodViewParams {
            camera_pos: [0.0, 20.0, 0.0],
            root_radius: 12,
            ..v0
        },
    );
    events.clear();
    streamer.wait_until_idle(&world, &mut events);

    let nb_coord = ChunkCoord::new(9, -4, 0);
    assert_eq!(
        streamer.node_volume_tag(&world, LodCoord::l0(nb_coord)),
        volume_state::NodeVolumeTag::Unevaluated
    );

    // 在 [160.9, -56.25, 8.25]（体素 x=321.8）挖出半径 0.3m（reach=2.1 格）的自然球空腔：
    // 影响 x=320（cx=10 左边界）至空气，绝不写入 x=319（cx=9），但会令邻块 cx=9 进入 dirty_chunks 且边界产出表面。
    let mut last_report = None;
    for _ in 0..3 {
        let rep = world
            .edit_natural_sphere([160.9, -56.25, 8.25], 0.3, 255, generator.palette().rock)
            .expect("carve distant boundary sphere");
        let _ = streamer.notify_world_edits(&world, &rep);
        last_report = Some(rep);
    }
    let report = last_report.unwrap();
    assert!(
        report.dirty_chunks.contains(&nb_coord),
        "前置条件：跨块边界编辑必须将邻块 {nb_coord:?} 纳入 dirty_chunks"
    );
    assert!(
        !world.vdb_has_chunk(nb_coord),
        "前置条件：邻块 {nb_coord:?} 本身未被直接写入 VDB"
    );

    let _ = streamer.notify_world_edits(&world, &report);
    events.clear();
    streamer.wait_until_idle(&world, &mut events);

    assert_eq!(
        streamer.node_volume_tag(&world, LodCoord::l0(nb_coord)),
        volume_state::NodeVolumeTag::SurfaceBand,
        "160m 远处跨块边界编辑的邻块 {nb_coord:?} 必须转为 SurfaceBand，绝不能被 Unevaluated 误杀"
    );
    assert!(
        streamer.delivered_non_empty(LodCoord::l0(nb_coord)),
        "跨块边界编辑的邻块 {nb_coord:?} 必须产出包含跨块编辑空腔的非空视觉网格"
    );

    streamer.shutdown();
}

#[test]
fn high_altitude_4000m_and_deep_mine_neg1000m_cold_l1_overlay_regression() {
    use std::collections::HashMap;
    use std::sync::RwLock;
    use world::{ChunkUniformSummary, ColdChunkSource};

    struct TestColdSource {
        chunks: RwLock<HashMap<ChunkCoord, Arc<ChunkData>>>,
    }

    impl ColdChunkSource for TestColdSource {
        fn load_chunk(&self, coord: ChunkCoord) -> std::io::Result<Option<Arc<ChunkData>>> {
            Ok(self.chunks.read().unwrap().get(&coord).cloned())
        }

        fn saved_chunk_coords(&self) -> Vec<ChunkCoord> {
            self.chunks.read().unwrap().keys().copied().collect()
        }

        fn peek_uniform_summary(
            &self,
            coords: &[ChunkCoord],
        ) -> HashMap<ChunkCoord, ChunkUniformSummary> {
            let guard = self.chunks.read().unwrap();
            coords
                .iter()
                .filter_map(|&c| {
                    guard.get(&c).map(|data| {
                        (
                            c,
                            ChunkUniformSummary {
                                full: data.uniform_value(),
                                solid: data.solid_uniform_value(),
                            },
                        )
                    })
                })
                .collect()
        }

        fn is_readonly(&self) -> bool {
            false
        }

        fn readonly_reason(&self) -> Option<String> {
            None
        }
    }

    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 20.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let brick = core_brick(&content);

    // 1. 第一阶段：在高空 4000m (wy=8000) 与深矿 -1000m (wy=-2000) 编辑后“落盘”到冷源。
    let mut world_write = VoxelWorld::new(generator, content.emissive_rules());
    let _ = world_write
        .edit_block([4, 8000, 4], brick)
        .expect("high altitude edit");
    let _ = world_write
        .edit_natural_sphere([4.0, -1000.0, 4.0], 4.0, 120, generator.palette().rock)
        .expect("deep mine carve");
    let _ = world_write
        .edit_block([4, -2000, 4], brick)
        .expect("deep mine brick");
    let saved: HashMap<ChunkCoord, Arc<ChunkData>> = world_write
        .take_dirty_chunks_for_checkpoint()
        .into_iter()
        .collect();
    let cold_source = Arc::new(TestColdSource {
        chunks: RwLock::new(saved),
    });

    // 2. 第二阶段：冷重启创建全新 VoxelWorld 与全新 VisualStreamer（内存中 VDB 为空）。
    let cold_world = VoxelWorld::with_cold_source(generator, content.emissive_rules(), cold_source);
    let high_l0 = LodCoord::l0(ChunkCoord::from_world_voxel(4, 8000, 4));
    let deep_l0 = LodCoord::l0(ChunkCoord::from_world_voxel(4, -2000, 4));
    let high_l1 = high_l0.parent();
    let deep_l1 = deep_l0.parent();

    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 1,
            ..Default::default()
        },
    );

    // 相机处于距高空结构 120m 外的 L1 远景窗口（位于 ActiveBox 外，SurfaceBand 基线 + 冷块源叠加）
    let high_view = LodViewParams {
        camera_pos: [120.0, 4000.0, 0.0],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 1,
        quality: LodQuality::Low,
        sse_threshold_override: Some(0.22),
        root_radius: 6,
    };
    streamer.update_view(&cold_world, high_view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&cold_world, &mut events);
    assert!(
        streamer.is_desired(high_l1),
        "冷重启后高空 4000m L1 节点必须被切面覆盖"
    );
    assert_eq!(
        streamer.node_volume_tag(&cold_world, high_l1),
        volume_state::NodeVolumeTag::SurfaceBand
    );
    assert!(
        streamer.delivered_non_empty(high_l1),
        "冷重启高空 4000m L1 叠加必须交付非空网格"
    );

    // 相机切换到距深矿 -1000m 结构 120m 外的 L1 远景窗口（位于 ActiveBox 外）
    let deep_view = LodViewParams {
        camera_pos: [120.0, -1000.0, 0.0],
        ..high_view
    };
    streamer.update_view(&cold_world, deep_view);
    events.clear();
    streamer.wait_until_idle(&cold_world, &mut events);
    assert!(
        streamer.is_desired(deep_l1),
        "冷重启后深矿 -1000m L1 节点必须被切面覆盖"
    );
    assert_eq!(
        streamer.node_volume_tag(&cold_world, deep_l1),
        volume_state::NodeVolumeTag::SurfaceBand
    );
    assert!(
        streamer.delivered_non_empty(deep_l1),
        "冷重启深矿 -1000m L1 叠加必须交付非空网格（绝不被 Unevaluated 屏蔽）"
    );

    streamer.shutdown();
}

#[test]
fn unevaluated_transition_with_pending_supply_ref_wakes_outer_needs_mesh_without_leak() {
    let generator = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 0.0,
        caves: true,
        ..TerrainConfig::default()
    });
    let content = ContentRegistry::builtin_core_arc();
    let world = VoxelWorld::new(generator, content.emissive_rules());
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 1,
            max_in_flight_gen: 1,
            max_in_flight_mesh: 1,
            unload_hysteresis: 0,
        },
    );

    // 场景 A（活动盒移动）：平地地表 y = 3.0m（cy = 0）始终为盒外 SurfaceBand，
    // 其下方紧邻块 cy = -1（y ∈ [-16, 0)）在默认 band=0 下距地表 >= 3m，盒外宏观归类为 AlwaysSolid。
    // 令 anchor = (0, -5, 0)（活动盒 y ∈ [-9..=-1]）：coord = (0, -1, 0) 为盒顶 ActiveShell，
    // 上方 nb = (0, 0, 0) 为盒外 SurfaceBand；相机下移 1 块后 coord 瞬间退回 Unevaluated。
    let r = volume_state::ACTIVE_BOX_HALF_EXTENT_CHUNKS;
    let anchor_y_a = -1 - r;
    let view_a = LodViewParams {
        camera_pos: [8.0, anchor_y_a as f32 * 16.0 + 8.0, 8.0],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 1,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 3,
    };
    let coord_a = ChunkCoord::new(0, -1, 0);
    let nb_a = ChunkCoord::new(0, 0, 0);
    // 用 update_view_for_poll 建立切面与 needs_mesh/supply_ref 闭包而不等待后台生成完成（had_visual=false, had_supply=false）
    streamer.update_view_for_poll(&world, view_a);
    assert!(
        streamer.scheduling.lod_tree().contains_l0(nb_a),
        "盒外地表块 nb_a 必须在 L0 切面内"
    );
    assert!(
        !streamer
            .node_volume_tag(&world, LodCoord::l0(nb_a))
            .is_unevaluated()
    );
    assert!(
        !streamer
            .node_volume_tag(&world, LodCoord::l0(coord_a))
            .is_unevaluated()
    );
    assert!(
        !streamer.residency.has_chunk(coord_a)
            && streamer.residency.get_supply_chunk(coord_a).is_none()
    );
    let _ = streamer.schedule_l0_mesh_deferred(&world, nb_a);
    assert!(
        streamer.residency.has_supply_ref(coord_a),
        "nb_a 等待未生成的 ActiveShell 块 coord_a 时必须已登记 supply_ref"
    );

    // 相机下移 1 块，使 coord_a 脱离活动盒退回 Unevaluated：
    let view_b = LodViewParams {
        camera_pos: [8.0, (anchor_y_a - 1) as f32 * 16.0 + 8.0, 8.0],
        ..view_a
    };
    streamer.update_view_for_poll(&world, view_b);
    assert!(
        streamer
            .node_volume_tag(&world, LodCoord::l0(coord_a))
            .is_unevaluated(),
        "活动盒下移后 coord_a 必须变为 Unevaluated"
    );
    assert!(
        !streamer.residency.has_supply_ref(coord_a),
        "未生成完的 ActiveShell 块转 Unevaluated 后必须唤醒外侧 nb_a 并彻底释放 supply_ref"
    );
    let mut events = Vec::new();
    streamer.wait_until_idle(&world, &mut events);
    assert!(streamer.is_idle());
    assert!(!streamer.residency.has_supply_ref(coord_a));

    // 场景 B（远端编辑撤销）：在 ActiveBox 外纯实心深地下块 C=(6, -3, 0) 放置硬方块使其上方邻块 N1=(6, -2, 0) 升格为 SurfaceBand，
    // 令盒外 N2=(6, -1, 0) 等待未生成完的 N1，随后将 C 恢复为 BLOCK_AIR（折叠回均匀深岩基线清除脏索引）使 N1 退回 Unevaluated，
    // 验证 edits.rs 刷新 flipped_l0 邻块闭包后 N1 零泄漏且可收敛至 is_idle()。
    streamer.shutdown();
    let generator_b = TerrainGenerator::new(TerrainConfig {
        seed: 0x5645_5244_414E_5431,
        base_height: 6,
        sea_level: 0,
        relief: 0.0,
        caves: false,
        ..TerrainConfig::default()
    });
    let content_b = ContentRegistry::builtin_core_arc();
    let mut world = VoxelWorld::new(generator_b, content_b.emissive_rules());
    let mut streamer = VisualStreamer::new(
        generator_b,
        content_b,
        VisualStreamerConfig {
            max_lod: 1,
            max_in_flight_gen: 1,
            max_in_flight_mesh: 1,
            unload_hysteresis: 0,
        },
    );
    let far_view = LodViewParams {
        camera_pos: [8.0, 8.0, 8.0], // anchor = (0, 0, 0), 盒 x ∈ [-4..=4]
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 1,
        quality: LodQuality::Medium,
        sse_threshold_override: None,
        root_radius: 4,
    };
    streamer.update_view(&world, far_view);
    events.clear();
    streamer.wait_until_idle(&world, &mut events);

    let c_edit = ChunkCoord::new(6, -2, 0);
    let n1 = ChunkCoord::new(6, -1, 0);
    let n2 = ChunkCoord::new(6, 0, 0);
    assert!(streamer.scheduling.lod_tree().contains_l0(n2));
    assert!(
        streamer
            .node_volume_tag(&world, LodCoord::l0(n1))
            .is_unevaluated()
    );

    let edit_vox = [6 * 32 + 16, -2 * 32 + 16, 16];
    let rep_place = world.edit_block(edit_vox, BlockId(1)).unwrap();
    let _ = streamer.notify_world_edits(&world, &rep_place);
    assert!(
        !streamer
            .node_volume_tag(&world, LodCoord::l0(n1))
            .is_unevaluated(),
        "远端深地下编辑应通过 3×3×3 脏邻域将 N1 升格"
    );
    // 模拟 N1 尚未生成完成而 N2 已在 needs_mesh 中为其登记 supply_ref
    let _ = streamer.remove_chunk(&world, n1);
    streamer.residency.remove_supply_chunk(n1);
    streamer.scheduling.remove_in_flight_gen(n1);
    streamer.scheduling.remove_pending_gen_fast(n1);
    let _ = streamer.schedule_l0_mesh_deferred(&world, n2);
    assert!(streamer.residency.has_supply_ref(n1));

    // 撤销 C 的编辑（恢复为 BLOCK_AIR），使 N1 退回 Unevaluated
    let rep_undo = world.edit_block(edit_vox, voxel::BlockId(0)).unwrap();
    let _ = streamer.notify_world_edits(&world, &rep_undo);
    assert!(
        streamer
            .node_volume_tag(&world, LodCoord::l0(n1))
            .is_unevaluated(),
        "撤销远端编辑后 N1 必须退回 Unevaluated"
    );
    assert!(
        !streamer.residency.has_supply_ref(n1),
        "edits.rs 必须刷新 flipped_l0 邻块闭包并释放 N1 的 supply_ref"
    );
    let _ = c_edit;
    events.clear();
    streamer.wait_until_idle(&world, &mut events);
    assert!(streamer.is_idle());
    assert!(!streamer.residency.has_supply_ref(n1));

    streamer.shutdown();
}

#[test]
fn all_3d_presets_generate_valid_l0_to_l2_meshes_via_streamer() {
    use worldgen::{TerrainPalette, TerrainPreset};

    assert_eq!(
        crate::terrain_palette_from_registry(ContentRegistry::builtin_core()),
        Ok(TerrainPalette::CORE_DEFAULT),
        "TerrainPalette::CORE_DEFAULT 必须与内置 core 内容包自然材质槽位逐项对齐"
    );
    // 最小自定义内容包缺失 core:snow 时，terrain_palette_from_registry 必须安全回退至 rock。
    let minimal_pack = r#"
id = "test"
name = "Minimal Test Pack"
version = "0.1.0"
"#;
    let minimal_materials = r#"
[[materials]]
id = "core:grass"
display_name = "Grass"
forms = ["natural"]
base_color = [0.2, 0.4, 0.1]
roughness = 0.8
uv_scale = 0.5
hardness = 0.5
[[materials]]
id = "core:soil"
display_name = "Soil"
forms = ["natural"]
base_color = [0.3, 0.2, 0.1]
roughness = 0.9
uv_scale = 0.5
hardness = 0.6
[[materials]]
id = "core:rock"
display_name = "Rock"
forms = ["natural"]
base_color = [0.3, 0.3, 0.3]
roughness = 0.8
uv_scale = 0.5
hardness = 2.0
[[materials]]
id = "core:sand"
display_name = "Sand"
forms = ["natural"]
base_color = [0.7, 0.6, 0.4]
roughness = 0.9
uv_scale = 0.5
hardness = 0.5
"#;
    let minimal_reg = ContentRegistry::from_toml_strs(minimal_pack, minimal_materials)
        .expect("minimal 4-material pack should parse");
    let min_pal = crate::terrain_palette_from_registry(&minimal_reg)
        .expect("minimal pack should resolve palette with snow fallback");
    assert_eq!(min_pal.snow, min_pal.rock);

    let presets = [
        TerrainPreset::EpicOverworld,
        TerrainPreset::AlpineCanyons,
        TerrainPreset::SkyIslands,
        TerrainPreset::CavernLabyrinth,
        TerrainPreset::CanopyPillars,
    ];
    for preset in presets {
        let generator =
            TerrainGenerator::new(TerrainConfig::with_preset(0x5645_5244_414E_5431, preset));
        let content = ContentRegistry::builtin_core_arc();
        let world = VoxelWorld::new(generator, content.emissive_rules());
        let mut streamer = VisualStreamer::new(
            generator,
            content,
            VisualStreamerConfig {
                max_lod: 2,
                unload_hysteresis: 0,
                ..Default::default()
            },
        );
        let view = LodViewParams {
            camera_pos: [8.0, 24.0, 8.0],
            fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
            max_lod: 2,
            quality: LodQuality::Low,
            sse_threshold_override: Some(0.023),
            root_radius: 1,
        };
        streamer.update_view(&world, view);
        let mut events = Vec::new();
        streamer.wait_until_idle(&world, &mut events);
        assert!(streamer.is_idle(), "{preset:?} 必须收敛至 idle");

        let mut non_empty_meshes = 0_usize;
        for ev in &events {
            let mut check_mesh = |mesh: &crate::mesh_pack::PackedTerrainMesh| {
                if mesh.vertex_count > 0 {
                    non_empty_meshes += 1;
                }
                assert!(
                    mesh.aabb.center.is_finite() && mesh.aabb.half_extents.is_finite(),
                    "{preset:?} AABB 包含非有限值"
                );
                assert_eq!(mesh.index_count % 3, 0);
                let vcount = mesh.vertex_count;
                if mesh.index_is_u32 {
                    for idx_b in mesh.index_bytes[..(mesh.index_count as usize * 4)].chunks_exact(4)
                    {
                        let i = u32::from_le_bytes([idx_b[0], idx_b[1], idx_b[2], idx_b[3]]);
                        assert!(i < vcount, "{preset:?} u32 索引越界 {i} >= {vcount}");
                    }
                } else {
                    for idx_b in mesh.index_bytes[..(mesh.index_count as usize * 2)].chunks_exact(2)
                    {
                        let i = u32::from(u16::from_le_bytes([idx_b[0], idx_b[1]]));
                        assert!(i < vcount, "{preset:?} u16 索引越界 {i} >= {vcount}");
                    }
                }
            };
            match ev {
                VisualEvent::MeshReady { mesh: Some(m), .. } => check_mesh(m),
                VisualEvent::MeshSwap(batch) => {
                    for (_, m) in &batch.install {
                        if let Some(m) = m {
                            check_mesh(m);
                        }
                    }
                }
                _ => {}
            }
        }
        assert!(
            non_empty_meshes > 0,
            "{preset:?} 在 L0..L2 流式视图下必须产出有效非空网格"
        );
        streamer.shutdown();
    }
}

#[test]
fn set_lod_quality_clears_active_sse_threshold_override_including_same_tier() {
    let (generator, content, world) = setup_flat_world();
    let mut streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_lod: 2,
            ..Default::default()
        },
    );
    let base_view = LodViewParams {
        camera_pos: [8.0, 20.0, 8.0],
        fov_y_rad: crate::lod_tree::DEFAULT_FOV_Y_RAD,
        max_lod: 2,
        quality: LodQuality::Medium,
        sse_threshold_override: Some(0.0025),
        root_radius: 4,
    };
    streamer.reconcile_view_inner(&world, base_view, true, false);
    let overridden_l0 = streamer.scheduling.lod_tree().desired_l0().len();

    // 同档位（Medium）调用 set_lod_quality 也必须解除精细覆盖并立即按 Medium 预设重算切面。
    streamer.set_lod_quality(&world, LodQuality::Medium);
    let after_same = streamer.scheduling.view().expect("view present");
    assert_eq!(after_same.quality, LodQuality::Medium);
    assert_eq!(after_same.sse_threshold_override, None);
    let medium_l0 = streamer.scheduling.lod_tree().desired_l0().len();
    assert!(
        medium_l0 < overridden_l0,
        "解除 0.0025 精细覆盖回到 Medium (0.007) 后应缩减 L0 细分数量: {medium_l0} vs {overridden_l0}"
    );

    // 异档位（Low）调用同样清除覆盖并切换到 Low 切面。
    streamer.reconcile_view_inner(&world, base_view, true, false);
    streamer.set_lod_quality(&world, LodQuality::Low);
    let after_low = streamer.scheduling.view().expect("view present");
    assert_eq!(after_low.quality, LodQuality::Low);
    assert_eq!(after_low.sse_threshold_override, None);
    assert!(streamer.scheduling.lod_tree().desired_l0().len() < medium_l0);
    streamer.shutdown();
}
