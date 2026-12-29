#[cfg(any(feature = "gpu-timing", test))]
use bevy::diagnostic::DiagnosticsStore;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use voxel::{CHUNK_SIZE_METERS, ChunkCoord, LodCoord, MAX_LOD_LEVEL};
use world::VoxelWorld;

use renderer::camera::{CameraState, FlyCamera, ViewConfig};
use renderer::telemetry::MainCpuFrameTimer;
use renderer::visual_streamer::VisualStreamer;
use renderer::world_sync::{ActiveVoxelWorld, SharedRenderTelemetry, VisualHost, WorldSyncState};

/// 基准阶段边界对固定空间参考点的覆盖分类结果（仅基准自检路径使用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpatialProbeStatus {
    TargetPrecisionReady,
    ValidParentFallback,
    ValidEmptyAir,
    MissingOrOverlapping,
}

/// 基准阶段边界的唯一空间需求与目标交付对账快照（仅基准自检路径使用）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct SpatialDemandSnapshot {
    pub(crate) desired_chunks: usize,
    pub(crate) streamer_delivered_target_chunks: usize,
    pub(crate) delivered_target_chunks: usize,
    pub(crate) undelivered_target_chunks: usize,
}

/// 只读汇总当前唯一空间需求数与目标交付完成块数（仅基准阶段边界调用）。
pub(crate) fn spatial_demand_snapshot(
    sync: &WorldSyncState,
    world: Option<&VoxelWorld>,
    streamer: Option<&VisualStreamer>,
) -> SpatialDemandSnapshot {
    let (Some(world), Some(streamer)) = (world, streamer) else {
        let mut queued = 0_usize;
        sync.visit_queued_target_chunks(|_| queued += 1);
        let installed = sync.visible_mesh_count();
        let desired = installed + queued;
        return SpatialDemandSnapshot {
            desired_chunks: desired,
            streamer_delivered_target_chunks: desired,
            delivered_target_chunks: installed,
            undelivered_target_chunks: queued,
        };
    };

    let (desired_chunks, streamer_delivered_target_chunks) = streamer.spatial_demand_counts(world);
    let mut client_queued_target = 0_usize;
    sync.visit_queued_target_chunks(|coord| {
        if streamer.is_target_delivered_desired(world, coord) {
            client_queued_target += 1;
        }
    });
    let delivered_target_chunks =
        streamer_delivered_target_chunks.saturating_sub(client_queued_target);
    let undelivered_target_chunks = desired_chunks.saturating_sub(delivered_target_chunks);
    SpatialDemandSnapshot {
        desired_chunks,
        streamer_delivered_target_chunks,
        delivered_target_chunks,
        undelivered_target_chunks,
    }
}

/// 只读抽查单个世界坐标参考点的流式交付覆盖状态（仅基准阶段边界调用，零堆分配）。
pub(crate) fn probe_spatial_point(
    sync: &WorldSyncState,
    world_pos_m: [f32; 3],
    world: Option<&VoxelWorld>,
    streamer: Option<&VisualStreamer>,
) -> SpatialProbeStatus {
    let l0_coord = ChunkCoord::new(
        (world_pos_m[0] / CHUNK_SIZE_METERS).floor() as i64,
        (world_pos_m[1] / CHUNK_SIZE_METERS).floor() as i64,
        (world_pos_m[2] / CHUNK_SIZE_METERS).floor() as i64,
    );
    let l0 = LodCoord::l0(l0_coord);

    let mut visible_count = 0_usize;
    let mut visible_node = None;
    let mut cur = l0;
    loop {
        if sync.is_chunk_installed(cur) {
            visible_count += 1;
            visible_node = Some(cur);
        }
        if cur.level >= MAX_LOD_LEVEL {
            break;
        }
        cur = cur.parent();
    }
    if visible_count > 1 {
        return SpatialProbeStatus::MissingOrOverlapping;
    }

    let (Some(world), Some(streamer)) = (world, streamer) else {
        let mut any_queued = false;
        let mut q = l0;
        loop {
            if sync.is_chunk_queued(q) {
                any_queued = true;
                break;
            }
            if q.level >= MAX_LOD_LEVEL {
                break;
            }
            q = q.parent();
        }
        if any_queued {
            return if visible_count == 1 {
                SpatialProbeStatus::ValidParentFallback
            } else {
                SpatialProbeStatus::MissingOrOverlapping
            };
        }
        if let Some(vis) = visible_node {
            return if !sync.is_pending_swap_unload(vis) {
                SpatialProbeStatus::TargetPrecisionReady
            } else {
                SpatialProbeStatus::ValidParentFallback
            };
        }
        return SpatialProbeStatus::MissingOrOverlapping;
    };

    let (desired, target_streamer_ready, target_has_geometry, streamer_cover_count, is_point_air) =
        streamer.probe_point_coverage(world, world_pos_m);
    if streamer_cover_count > 1 {
        return SpatialProbeStatus::MissingOrOverlapping;
    }
    let Some(target) = desired else {
        return if is_point_air && visible_count == 0 {
            SpatialProbeStatus::ValidEmptyAir
        } else {
            SpatialProbeStatus::MissingOrOverlapping
        };
    };

    let target_queued = sync.is_chunk_queued(target);
    if target_streamer_ready && !target_queued {
        if target_has_geometry {
            match visible_node {
                Some(vis)
                    if vis == target
                        && sync.is_chunk_installed(target)
                        && !sync.is_pending_swap_unload(target) =>
                {
                    SpatialProbeStatus::TargetPrecisionReady
                }
                Some(vis) if vis.level > target.level => SpatialProbeStatus::ValidParentFallback,
                None | Some(_) => SpatialProbeStatus::MissingOrOverlapping,
            }
        } else {
            match visible_node {
                None => {
                    if is_point_air {
                        SpatialProbeStatus::ValidEmptyAir
                    } else {
                        SpatialProbeStatus::TargetPrecisionReady
                    }
                }
                Some(vis) if vis.level > target.level => SpatialProbeStatus::ValidParentFallback,
                Some(_) => SpatialProbeStatus::MissingOrOverlapping,
            }
        }
    } else {
        match visible_node {
            Some(vis) if vis.level > target.level => SpatialProbeStatus::ValidParentFallback,
            Some(vis) if vis == target && sync.is_chunk_installed(target) => {
                SpatialProbeStatus::ValidParentFallback
            }
            Some(vis) if vis.level < target.level => SpatialProbeStatus::ValidParentFallback,
            Some(_) => SpatialProbeStatus::MissingOrOverlapping,
            None => {
                if !target_has_geometry && is_point_air && streamer_cover_count == 1 {
                    SpatialProbeStatus::ValidEmptyAir
                } else {
                    SpatialProbeStatus::MissingOrOverlapping
                }
            }
        }
    }
}

use super::config::{
    BenchStage, EXPLORE_SEGMENT_DISTANCE_M, EXPLORE_TARGET_DISTANCE_M, MOVING_TARGET_DISTANCE_L0_M,
    MOVING_TARGET_DISTANCE_LOD_M, ROOT_JITTER_HALF_SPAN_M, ROOT_JITTER_SPAN_M,
    ROOT_JITTER_TARGET_DISTANCE_M, TURNAROUND_LEG_DISTANCE_M,
};
use super::render_bridge::SharedGpuAdapterDetails;
use super::report_model::{
    BenchPhase, DeliveryLegSnapshot, PipelineEndSnapshot, SamplePhase, SpatialProbeSummary,
};
use super::runner::{BenchRunner, MoveSampleCtx};
use super::stats::{DeliveryProbeTracker, ExploreSegmentTracker, MovingTracker};

/// 在 `BenchScheduleStep::Move` 按统一单调时钟边界采集并结算 warmup/steady/移动路由帧耗、位移、队列计数与相机步进。
#[expect(
    clippy::too_many_arguments,
    reason = "统一在 BenchScheduleStep::Move 边界对齐帧耗采样、轨迹锚定、位移推进与跨段计数结算"
)]
pub(super) fn step_benchmark_move(
    mut runner: ResMut<BenchRunner>,
    sync: Res<WorldSyncState>,
    voxel_world: Option<NonSend<ActiveVoxelWorld>>,
    visual_host: Option<NonSend<VisualHost>>,
    telemetry: Res<SharedRenderTelemetry>,
    adapter_details: Res<SharedGpuAdapterDetails>,
    cam_state: Res<CameraState>,
    view_config: Res<ViewConfig>,
    main_timer: Option<Res<MainCpuFrameTimer>>,
    #[cfg(any(feature = "gpu-timing", test))] diag_store: Option<Res<DiagnosticsStore>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
) {
    if runner.phase == BenchPhase::Done || runner.finalized {
        return;
    }

    let now_ns = runner.current_monotonic_ns(&telemetry);
    if runner.tick_seq == 0 {
        runner.started_ns = now_ns;
        runner.stage_cold_start_ns = now_ns;
    }
    runner.tick_seq += 1;

    let frame_seq = main_timer
        .as_deref()
        .map_or(runner.tick_seq, MainCpuFrameTimer::current_seq);
    runner.current_frame_seq = frame_seq;

    let (diag_seq, seq_src) = match main_timer.as_deref() {
        Some(t) => (
            t.last_completed_seq()
                .unwrap_or_else(|| t.current_seq().saturating_sub(1)),
            "main_cpu_frame_timer (completed N-1)",
        ),
        None => (
            runner.tick_seq.saturating_sub(1),
            "bench_tick_fallback (tick-1)",
        ),
    };
    runner.current_diag_seq = diag_seq;
    runner.diag_seq_source = seq_src;
    let focused = windows.single().ok().map(|w| w.focused);
    runner.record_bench_spike(main_timer.as_deref(), focused, sync.world_epoch());

    let Some(stage) = runner.current_stage() else {
        return;
    };
    let has_render_app = adapter_details.has_render_app();
    let render = telemetry.0.snapshot();
    let resident_gpu_bytes_est = sync.resident_gpu_bytes();
    let world_ref = voxel_world.as_deref().and_then(|w| w.0.as_ref());
    let streamer_ref = visual_host.as_deref().and_then(|h| h.streamer.as_ref());

    match runner.phase {
        BenchPhase::WarmupAnchor => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.flush_gpu_pass_baseline(diag_store.as_deref());
            runner.warmup_accum.begin_window(frame_seq, now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.phase = BenchPhase::WarmupMeasure;
        }
        BenchPhase::WarmupMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Warmup, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
                has_render_app,
                resident_gpu_bytes_est,
            };
            runner.push_sample(stage, SamplePhase::Warmup, 0, 0.0, &ctx);
            let warmup_elapsed_ms = runner
                .warmup_accum
                .start_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
            if warmup_elapsed_ms >= runner.config.warmup_secs * 1000.0
                && runner.warmup_accum.sample_count >= runner.config.warmup_min_frames.max(1)
            {
                runner.warmup_accum.close_window(now_ns, diag_seq, &sync);
                runner.warmup_closed_this_frame = true;
                runner.stage_ready_to_advance = true;
            }
        }
        BenchPhase::StableAnchor => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.flush_gpu_pass_baseline(diag_store.as_deref());
            runner.steady_accum.begin_window(frame_seq, now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.phase = BenchPhase::StableMeasure;
        }
        BenchPhase::StableMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Steady, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
                has_render_app,
                resident_gpu_bytes_est,
            };
            runner.push_sample(stage, SamplePhase::Steady, 0, 0.0, &ctx);
            let steady_elapsed_ms = runner
                .steady_accum
                .start_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
            if steady_elapsed_ms >= runner.config.steady_secs * 1000.0
                && runner.steady_accum.sample_count > 0
            {
                runner.steady_accum.close_window(now_ns, diag_seq, &sync);
                runner.steady_closed_this_frame = true;
                runner.stage_ready_to_advance = true;
            }
        }
        BenchPhase::MovingAnchor => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.flush_gpu_pass_baseline(diag_store.as_deref());
            runner.mv.start_pose = Some(cam_state.world_meters(camera.translation));
            runner.moving_accum.begin_window(frame_seq, now_ns, &sync);
            runner.phase_last_sample_ns = Some(now_ns);
            runner.mv.current_lap = runner.mv.laps_completed + 1;
            runner.mv.lap_distance_m = 0.0;
            runner.dest_wait_started_ns = None;
            runner.probe.move_start_lru_restores = sync.gpu_lru_restores_total;
            match stage {
                BenchStage::Straight => {
                    runner.phase = BenchPhase::MovingMeasure;
                }
                BenchStage::Explore => {
                    runner.explore_tracker = ExploreSegmentTracker::new(
                        EXPLORE_TARGET_DISTANCE_M,
                        EXPLORE_SEGMENT_DISTANCE_M,
                    );
                    runner.phase = BenchPhase::MovingMeasure;
                }
                BenchStage::Turnaround => {
                    runner.outbound_accum.begin_window(frame_seq, now_ns, &sync);
                    runner.outbound_mv = MovingTracker {
                        current_lap: 1,
                        start_pose: runner.mv.start_pose,
                        ..MovingTracker::default()
                    };
                    runner.return_mv = MovingTracker::default();
                    runner.phase = BenchPhase::OutboundMeasure;
                }
                BenchStage::RootJitter => {
                    let root_size_m = renderer::mesh_pack::CHUNK_SIZE_METERS
                        * (1_u32 << view_config.lod_max) as f32;
                    let start_world = cam_state.world_meters_f32(camera.translation);
                    let boundary_z = (start_world[2] / root_size_m).round() * root_size_m;
                    let z_start = boundary_z + ROOT_JITTER_HALF_SPAN_M;
                    camera.translation.z = cam_state
                        .local_from_world([start_world[0], start_world[1], z_start])
                        .z;
                    runner.probe.root_boundary_z_m = boundary_z;
                    runner.probe.jitter_phase_m = 0.0;
                    runner.probe.jitter_last_side = 1;
                    runner.probe.jitter_crossings = 0;
                    runner.probe.jitter_max_excursion_m = 0.0;
                    runner.phase = BenchPhase::MovingMeasure;
                }
                _ => {}
            }
        }
        BenchPhase::MovingMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Moving, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let speed_mps = runner.config.speed_for_stage(stage);

            let prev_dist = runner.mv.lap_distance_m;
            let (step, target_dist) = match stage {
                BenchStage::RootJitter => {
                    let step = advance_root_jitter(
                        &mut camera,
                        &cam_state,
                        speed_mps,
                        Some(dt_ms),
                        &mut runner.probe,
                    );
                    (step, ROOT_JITTER_TARGET_DISTANCE_M)
                }
                BenchStage::Explore => (
                    advance_bench_flight(&mut camera, speed_mps, Some(dt_ms)),
                    EXPLORE_TARGET_DISTANCE_M,
                ),
                _ => (
                    advance_bench_flight(&mut camera, speed_mps, Some(dt_ms)),
                    moving_target_distance(view_config.lod_max),
                ),
            };
            runner.mv.lap_distance_m += step;
            runner.mv.total_distance_m += step;
            runner.world_dirty = true;

            let overshoot = (runner.mv.lap_distance_m - target_dist).max(0.0);
            let pos_m = cam_state.world_meters(camera.translation);
            let lap = runner.mv.current_lap;
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
                has_render_app,
                resident_gpu_bytes_est,
            };
            runner.push_sample(stage, SamplePhase::Moving, lap, overshoot, &ctx);
            if stage == BenchStage::Explore {
                let stats = sync.stats();
                let main_cpu_ms = main_timer
                    .as_deref()
                    .filter(|t| t.last_completed_seq().is_some())
                    .map(|t| f64::from(t.last_completed_ms()));
                let gpu_resident_bytes =
                    if telemetry.0.gpu_geom_bytes_is_fresh() || render.gpu_geom_bytes > 0 {
                        render.gpu_geom_bytes
                    } else {
                        sync.resident_gpu_bytes()
                    };
                runner.explore_tracker.record_frame(
                    prev_dist,
                    dt_ms,
                    main_cpu_ms,
                    stats.total_chunk_bytes,
                    stats.loaded_chunks,
                    gpu_resident_bytes,
                    sync.cpu_mesh_cache_bytes(),
                );
            }
            if runner.mv.lap_distance_m >= target_dist {
                runner.mv.laps_completed += 1;
                runner.mv.last_lap_overshoot_m = overshoot;
                runner.mv.total_overshoot_m += overshoot;
                runner.moving_accum.close_window(now_ns, diag_seq, &sync);
                runner.moving_closed_this_frame = true;
                runner.probe.gpu_lru_restores_during_move = sync
                    .gpu_lru_restores_total
                    .saturating_sub(runner.probe.move_start_lru_restores);
                if matches!(stage, BenchStage::RootJitter | BenchStage::Explore) {
                    let anchor = [pos_m[0] as f32, pos_m[1] as f32, pos_m[2] as f32];
                    runner.probe.move_end = Some(capture_delivery_leg_snapshot(
                        &sync,
                        world_ref,
                        streamer_ref,
                        anchor,
                        *view_config,
                    ));
                    runner.begin_catch_up(now_ns, anchor, &sync);
                } else {
                    runner.enter_settling_destination(now_ns, main_timer.as_deref());
                }
            }
        }
        BenchPhase::OutboundMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Outbound, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let speed_mps = runner.config.speed_for_stage(stage);
            let step = advance_bench_flight(&mut camera, speed_mps, Some(dt_ms));
            runner.outbound_mv.lap_distance_m += step;
            runner.outbound_mv.total_distance_m += step;
            runner.mv.lap_distance_m += step;
            runner.mv.total_distance_m += step;
            runner.world_dirty = true;

            let overshoot =
                (runner.outbound_mv.lap_distance_m - TURNAROUND_LEG_DISTANCE_M).max(0.0);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
                has_render_app,
                resident_gpu_bytes_est,
            };
            runner.push_sample(stage, SamplePhase::Outbound, 1, overshoot, &ctx);
            if runner.outbound_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M {
                runner.outbound_mv.laps_completed = 1;
                runner.outbound_mv.last_lap_overshoot_m = overshoot;
                runner.outbound_mv.total_overshoot_m = overshoot;
                runner.outbound_accum.close_window(now_ns, diag_seq, &sync);
                runner.outbound_closed_this_frame = true;
                let anchor = [pos_m[0] as f32, pos_m[1] as f32, pos_m[2] as f32];
                runner.probe.outbound_end = Some(capture_delivery_leg_snapshot(
                    &sync,
                    world_ref,
                    streamer_ref,
                    anchor,
                    *view_config,
                ));
                camera.rotation = Quat::from_euler(
                    EulerRot::YXZ,
                    runner.config.start_yaw + std::f32::consts::PI,
                    runner.config.start_pitch,
                    0.0,
                );
                runner
                    .return_accum
                    .begin_window(frame_seq.saturating_add(1), now_ns, &sync);
                runner.return_mv = MovingTracker {
                    current_lap: 1,
                    start_pose: Some(pos_m),
                    ..MovingTracker::default()
                };
                runner.phase = BenchPhase::ReturnMeasure;
            }
        }
        BenchPhase::ReturnMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::Return, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let speed_mps = runner.config.speed_for_stage(stage);
            let step = advance_bench_flight_dir(
                &mut camera,
                -bench_flight_forward(),
                speed_mps,
                Some(dt_ms),
            );
            runner.return_mv.lap_distance_m += step;
            runner.return_mv.total_distance_m += step;
            runner.mv.lap_distance_m += step;
            runner.mv.total_distance_m += step;

            let overshoot = (runner.return_mv.lap_distance_m - TURNAROUND_LEG_DISTANCE_M).max(0.0);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
                has_render_app,
                resident_gpu_bytes_est,
            };
            runner.push_sample(stage, SamplePhase::Return, 1, overshoot, &ctx);
            if runner.return_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M {
                runner.return_mv.laps_completed = 1;
                runner.return_mv.last_lap_overshoot_m = overshoot;
                runner.return_mv.total_overshoot_m = overshoot;
                runner.mv.laps_completed = 1;
                runner.mv.lap_distance_m =
                    runner.outbound_mv.lap_distance_m + runner.return_mv.lap_distance_m;
                runner.mv.total_distance_m = runner.mv.lap_distance_m;
                runner.mv.last_lap_overshoot_m = overshoot;
                runner.mv.total_overshoot_m = runner.outbound_mv.total_overshoot_m + overshoot;
                runner.return_accum.close_window(now_ns, diag_seq, &sync);
                runner.moving_accum.close_window(now_ns, diag_seq, &sync);
                runner.return_closed_this_frame = true;
                runner.moving_closed_this_frame = true;
                runner.probe.gpu_lru_restores_during_move = sync
                    .gpu_lru_restores_total
                    .saturating_sub(runner.probe.move_start_lru_restores);
                let anchor = [pos_m[0] as f32, pos_m[1] as f32, pos_m[2] as f32];
                runner.probe.return_end = Some(capture_delivery_leg_snapshot(
                    &sync,
                    world_ref,
                    streamer_ref,
                    anchor,
                    *view_config,
                ));
                runner.begin_catch_up(now_ns, anchor, &sync);
            }
        }
        BenchPhase::CatchUpMeasure => {
            #[cfg(any(feature = "gpu-timing", test))]
            runner.collect_gpu_pass_for_phase(stage, SamplePhase::CatchUp, diag_store.as_deref());
            let dt_ms = runner
                .phase_last_sample_ns
                .map_or(0.0, |prev| now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            runner.phase_last_sample_ns = Some(now_ns);
            let pos_m = cam_state.world_meters(camera.translation);
            let ctx = MoveSampleCtx {
                now_ns,
                dt_ms,
                pos_m,
                focused,
                main_timer: main_timer.as_deref(),
                sync: &sync,
                render: &render,
                has_render_app,
                resident_gpu_bytes_est,
            };
            runner.push_sample(stage, SamplePhase::CatchUp, 0, 0.0, &ctx);

            let settled_done = runner.probe.global_settle_ms.is_some()
                && runner.probe.catch_up_settled_ticks >= 1
                && (runner.probe.coverage_recovery_ms.is_some()
                    || runner.probe.catch_up_settled_ticks >= 2);
            if settled_done {
                let anchor = runner.probe.catch_up_anchor_pos_m.unwrap_or([
                    pos_m[0] as f32,
                    pos_m[1] as f32,
                    pos_m[2] as f32,
                ]);
                let final_snap = capture_delivery_leg_snapshot(
                    &sync,
                    world_ref,
                    streamer_ref,
                    anchor,
                    *view_config,
                );
                if final_snap.spatial_probes.all_target_or_valid_empty() {
                    if runner.probe.coverage_recovery_ms.is_none() {
                        let elapsed_ms = runner
                            .probe
                            .catch_up_start_ns
                            .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0);
                        runner.probe.coverage_recovery_ms = Some(elapsed_ms);
                    }
                } else if stage == BenchStage::Explore {
                    // 最终收敛快照未达全覆盖时，禁止沿用早期瞬态首次恢复时间戳掩盖退化。
                    runner.probe.coverage_recovery_ms = None;
                }
                runner.probe.catch_up_end = Some(final_snap);
                runner.catch_up_accum.close_window(now_ns, diag_seq, &sync);
                runner.catch_up_closed_this_frame = true;
                runner.enter_settling_destination(now_ns, main_timer.as_deref());
            }
        }
        BenchPhase::SettlingDestination => {
            runner.dest_settled_moves += 1;
        }
        BenchPhase::ColdLoad
        | BenchPhase::MovingLapReset
        | BenchPhase::EditSetup
        | BenchPhase::EditSettle
        | BenchPhase::EditBlockOps
        | BenchPhase::EditWaitBlockBatches
        | BenchPhase::EditSculptOps
        | BenchPhase::EditWaitFinish
        | BenchPhase::PersistSetup
        | BenchPhase::PersistSettle
        | BenchPhase::PersistBlockOps
        | BenchPhase::PersistSculptOp
        | BenchPhase::PersistWaitFinish
        | BenchPhase::Done => {}
    }
}

#[inline]
pub(super) const fn moving_target_distance(lod_max: u8) -> f32 {
    if lod_max > 0 {
        MOVING_TARGET_DISTANCE_LOD_M
    } else {
        MOVING_TARGET_DISTANCE_L0_M
    }
}

#[inline]
pub(super) fn bench_flight_forward() -> Vec3 {
    Vec3::new(0.25, 0.0, -0.968_245_8).normalize()
}

pub(super) fn advance_bench_flight(
    camera: &mut Transform,
    speed_mps: f32,
    frame_ms: Option<f64>,
) -> f32 {
    advance_bench_flight_dir(camera, bench_flight_forward(), speed_mps, frame_ms)
}

fn advance_bench_flight_dir(
    camera: &mut Transform,
    dir: Vec3,
    speed_mps: f32,
    frame_ms: Option<f64>,
) -> f32 {
    let dt = frame_ms.map_or(0.0, |ms| (ms.max(0.0) / 1000.0) as f32);
    let dist = speed_mps * dt;
    camera.translation += dir * dist;
    dist
}

pub(super) fn advance_root_jitter(
    camera: &mut Transform,
    cam_state: &CameraState,
    speed_mps: f32,
    frame_ms: Option<f64>,
    probe: &mut DeliveryProbeTracker,
) -> f32 {
    let dt = frame_ms.map_or(0.0, |ms| ms.max(0.0) / 1000.0);
    let step_f64 = f64::from(speed_mps) * dt;
    let prev_phase = probe.jitter_phase_m;
    let new_phase = prev_phase + step_f64;
    probe.jitter_phase_m = new_phase;

    let span = 0.20_f64;
    let half_span = 0.10_f64;
    debug_assert!((span as f32 - ROOT_JITTER_SPAN_M).abs() < 1e-6);
    debug_assert!((half_span as f32 - ROOT_JITTER_HALF_SPAN_M).abs() < 1e-6);
    let period = 2.0 * span;
    let u = new_phase.rem_euclid(period);
    let offset_z = if u <= span {
        half_span - u
    } else {
        -half_span + (u - span)
    };
    let target_world_z = probe.root_boundary_z_m + offset_z as f32;
    let cur_world = cam_state.world_meters_f32(camera.translation);
    camera.translation.z = cam_state
        .local_from_world([cur_world[0], cur_world[1], target_world_z])
        .z;

    let z_start = probe.root_boundary_z_m + ROOT_JITTER_HALF_SPAN_M;
    probe.jitter_max_excursion_m = probe
        .jitter_max_excursion_m
        .max((target_world_z - z_start).abs());
    let prev_turns = (prev_phase / span).floor() as u64;
    let new_turns = (new_phase / span).floor() as u64;
    if new_turns > prev_turns {
        probe.jitter_max_excursion_m = probe.jitter_max_excursion_m.max(ROOT_JITTER_SPAN_M);
    }

    let prev_crossings = ((prev_phase + half_span) / span).floor() as u64;
    let new_crossings = ((new_phase + half_span) / span).floor() as u64;
    probe.jitter_crossings += new_crossings.saturating_sub(prev_crossings) as usize;
    probe.jitter_last_side = if target_world_z >= probe.root_boundary_z_m {
        1_i8
    } else {
        -1_i8
    };
    step_f64 as f32
}

pub(super) fn build_spatial_probe_points(
    anchor_pos_m: [f32; 3],
    view_config: ViewConfig,
) -> Vec<[f32; 3]> {
    let forward = bench_flight_forward();
    let right = Vec3::new(-forward.z, 0.0, forward.x);
    let eff_r = view_config.effective_radius_meters();
    let mut points = Vec::with_capacity(13);

    let near_d = 32.0_f32.min((eff_r * 0.45).max(0.0));
    let near_offsets = [
        Vec3::ZERO,
        forward * near_d,
        -forward * near_d,
        right * near_d,
        -right * near_d,
    ];
    for off in near_offsets {
        let x = anchor_pos_m[0] + off.x;
        let z = anchor_pos_m[2] + off.z;
        points.push([x, 4.0, z]);
        if view_config.lod_max > 0 || view_config.radius_chunks >= 2 {
            points.push([x, -4.0, z]);
        }
    }

    if view_config.lod_max >= 1 && eff_r >= 220.0 {
        let mid_d = 160.0_f32.min(eff_r * 0.6);
        for dir in [forward, -forward] {
            points.push([
                anchor_pos_m[0] + dir.x * mid_d,
                4.0,
                anchor_pos_m[2] + dir.z * mid_d,
            ]);
        }
    }

    let sky_y = if view_config.lod_max > 0 {
        84.0
    } else {
        let max_y = (view_config.radius_chunks.saturating_sub(1).max(1) as f32) * 16.0;
        anchor_pos_m[1].max(48.0).min(anchor_pos_m[1] + max_y - 8.0)
    };
    points.push([anchor_pos_m[0], sky_y, anchor_pos_m[2]]);
    points
}

pub(super) fn sample_spatial_probes(
    sync: &WorldSyncState,
    world: Option<&VoxelWorld>,
    streamer: Option<&VisualStreamer>,
    anchor_pos_m: [f32; 3],
    view_config: ViewConfig,
) -> SpatialProbeSummary {
    let points = build_spatial_probe_points(anchor_pos_m, view_config);
    let mut summary = SpatialProbeSummary {
        total_points: points.len(),
        anchor_pos_m,
        ..SpatialProbeSummary::default()
    };
    for pt in points {
        match probe_spatial_point(sync, pt, world, streamer) {
            SpatialProbeStatus::TargetPrecisionReady => summary.target_precision_ready += 1,
            SpatialProbeStatus::ValidParentFallback => summary.valid_parent_fallback += 1,
            SpatialProbeStatus::ValidEmptyAir => summary.valid_empty_air += 1,
            SpatialProbeStatus::MissingOrOverlapping => summary.missing_or_overlapping += 1,
        }
    }
    summary
}

fn capture_delivery_leg_snapshot(
    sync: &WorldSyncState,
    world: Option<&VoxelWorld>,
    streamer: Option<&VisualStreamer>,
    anchor_pos_m: [f32; 3],
    view_config: ViewConfig,
) -> DeliveryLegSnapshot {
    let pipeline = PipelineEndSnapshot::capture(sync);
    let unfinished_work_total = pipeline.total_unfinished_work();
    let spatial_demand = spatial_demand_snapshot(sync, world, streamer);
    let spatial_probes = sample_spatial_probes(sync, world, streamer, anchor_pos_m, view_config);
    DeliveryLegSnapshot {
        unfinished_work_total,
        pipeline,
        spatial_demand,
        spatial_probes,
    }
}
