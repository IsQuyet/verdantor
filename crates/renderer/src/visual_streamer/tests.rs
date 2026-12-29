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
        crate::lod_tree::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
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
    streamer.insert_chunk(chunk_a, data_a);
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
    streamer.insert_chunk(far, far_chunk);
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
        crate::lod_tree::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
        0,
        LodQuality::Medium,
    );
    streamer.reconcile_view_inner(&world, view, true, false);

    let coord = ChunkCoord::new(0, 0, 0);
    let stale_rev = world.surface_input_rev(coord);
    let stale_key = DeliveryKey::L0Full {
        input_rev: stale_rev,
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
        enclosed_underground: false,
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
        crate::lod_tree::DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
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
