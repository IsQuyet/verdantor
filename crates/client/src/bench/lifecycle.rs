use std::num::NonZeroU8;
use std::sync::atomic::Ordering;
use std::time::Instant;

use bevy::app::AppExit;
use bevy::prelude::*;
use bevy::window::WindowCloseRequested;
#[cfg(test)]
use voxel::ChunkCoord;
#[cfg(test)]
use world::LodCoord;

use crate::diagnostics::{BenchActivity, FrameDiagnostics};
use crate::persist::create_world_storage;
use crate::player::PlayerState;
use renderer::camera::CameraState;
use renderer::world_sync::{RenderSnapshot, WorldSyncState};

use super::config::{
    ACK_ENDPOINT_DESCRIPTION, BenchOutcome, BenchStage, DEST_RENDER_ACK_TIMEOUT_SECS,
    EDIT_EXPECTED_BLOCK_OPS, EDIT_EXPECTED_SCULPT_OPS, EXPLORE_SEGMENT_COUNT,
    EXPLORE_SEGMENT_DISTANCE_M, EXPLORE_TARGET_DISTANCE_M, IN_PROCESS_COLD_LOAD_NOTE,
    MAX_MOVING_LAPS, ROOT_JITTER_TARGET_DISTANCE_M, TURNAROUND_LEG_DISTANCE_M, TerminationStatus,
    stage_requires_world_reset,
};
use super::edit_persist::{BenchPersistDir, finalize_persist_stage};
use super::export::{derive_raw_csv_path, format_human_summary, write_bench_artifacts};
use super::move_stage::{moving_target_distance, sample_spatial_probes};
use super::render_bridge::SurfacePresentModeKey;
use super::report_model::{
    BenchPhase, ColdLoadReport, EditBenchSample, EditGroupMetrics, EditStageReport,
    ExploreStageReport, MovingRouteMetrics, PipelineEndSnapshot, RootJitterStageReport,
    SamplePhase, SteadyStageReport, StraightStageReport, StreamingDeliveryProbeReport,
    TurnaroundStageReport, WarmupStageReport,
};
use super::runner::BenchRunner;
use super::stats::{MovingTracker, PhaseAccum, PhaseFinalizeCtx, render_snapshot_matches};
use super::validity::build_report;
use super::{BenchAuditEnv, BenchWorldEnv};

pub(super) fn step_benchmark(
    mut runner: ResMut<BenchRunner>,
    mut world_env: BenchWorldEnv,
    mut audit_env: BenchAuditEnv,
    close_requests: MessageReader<WindowCloseRequested>,
    mut exit: MessageWriter<AppExit>,
) {
    if runner.finalized {
        return;
    }
    let step_t0 = Instant::now();
    runner.drain_and_backfill_timings(audit_env.diag.as_deref_mut());

    let now_ns = runner.current_monotonic_ns(&audit_env.telemetry);
    if runner.stage_failed_this_frame {
        runner.stage_failed_this_frame = false;
        runner.phase = BenchPhase::Done;
        finalize_and_emit(
            &mut runner,
            &mut world_env,
            &audit_env,
            TerminationStatus::CorrectnessFailed,
            now_ns,
            Some(&mut exit),
        );
        update_bench_diag_activity(&runner, audit_env.diag.as_deref_mut());
        return;
    }
    if runner.phase == BenchPhase::Done {
        return;
    }

    if runner.needs_initial_persist_init {
        runner.needs_initial_persist_init = false;
        runner.stage_world_reset = false;
        runner.stage_cold_load_kind = "uninitialized";
        if let Err(err) = reset_world_for_stage(
            BenchStage::Persist,
            &mut runner,
            &mut world_env,
            &mut audit_env,
            now_ns,
        ) {
            runner.stage_world_reset = false;
            runner.stage_cold_load_kind = "init_failed";
            runner.persist_exec.error = Some(err);
            runner.phase = BenchPhase::Done;
            finalize_and_emit(
                &mut runner,
                &mut world_env,
                &audit_env,
                TerminationStatus::CorrectnessFailed,
                now_ns,
                Some(&mut exit),
            );
            update_bench_diag_activity(&runner, audit_env.diag.as_deref_mut());
            return;
        }
    }

    let has_render_app = audit_env.adapter_details.has_render_app();
    let render = audit_env.telemetry.0.snapshot();
    runner.last_render = Some(render.clone());
    let win_pair = audit_env.windows.single().ok();
    let win_ref = win_pair.map(|(_, w)| w);
    let focused = win_ref.map(|w| w.focused);

    let current_is_measured = runner.current_stage().is_some_and(BenchStage::is_measured);
    let in_measured_frame = current_is_measured
        && (matches!(
            runner.phase,
            BenchPhase::StableMeasure
                | BenchPhase::MovingMeasure
                | BenchPhase::OutboundMeasure
                | BenchPhase::ReturnMeasure
                | BenchPhase::CatchUpMeasure
                | BenchPhase::SettlingDestination
                | BenchPhase::EditBlockOps
                | BenchPhase::EditWaitBlockBatches
                | BenchPhase::EditSculptOps
                | BenchPhase::EditWaitFinish
                | BenchPhase::PersistBlockOps
                | BenchPhase::PersistSculptOp
                | BenchPhase::PersistWaitFinish
        ) || runner.steady_closed_this_frame
            || runner.moving_closed_this_frame
            || runner.outbound_closed_this_frame
            || runner.return_closed_this_frame
            || runner.catch_up_closed_this_frame);
    if in_measured_frame {
        if let Some(f) = focused {
            runner.audit.focus_observed_frames += 1;
            if !f {
                runner.audit.focus_lost_frames += 1;
            }
        }
        runner.record_resolution_check(win_ref, audit_env.render_scale.as_deref());
        let surface_key = win_pair.map(|(entity, w)| SurfacePresentModeKey::from_window(entity, w));
        let resolved_present_mode = audit_env
            .adapter_details
            .resolved_present_mode_for(surface_key);
        runner.record_frame_cap_check(
            win_ref,
            audit_env.framepace.as_deref(),
            resolved_present_mode,
        );
    }

    if runner.phase == BenchPhase::WarmupMeasure || runner.warmup_closed_this_frame {
        runner
            .warmup_accum
            .record_render_stats(&render, has_render_app);
        runner.warmup_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::StableMeasure || runner.steady_closed_this_frame {
        runner
            .steady_accum
            .record_render_stats(&render, has_render_app);
        runner.steady_closed_this_frame = false;
    }
    let record_peaks = |mv: &mut MovingTracker, render: &RenderSnapshot, sync: &WorldSyncState| {
        mv.gpu_geom_max_bytes = mv.gpu_geom_max_bytes.max(render.gpu_geom_bytes);
        mv.cpu_cache_max_bytes = mv.cpu_cache_max_bytes.max(sync.cpu_mesh_cache_bytes());
        mv.superseded_max = mv.superseded_max.max(sync.superseded_count());
        mv.pending_despawn_max = mv.pending_despawn_max.max(sync.pending_despawn_count());
    };
    if runner.phase == BenchPhase::OutboundMeasure || runner.outbound_closed_this_frame {
        runner
            .outbound_accum
            .record_render_stats(&render, has_render_app);
        record_peaks(&mut runner.outbound_mv, &render, &world_env.sync);
        runner.outbound_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::ReturnMeasure || runner.return_closed_this_frame {
        runner
            .return_accum
            .record_render_stats(&render, has_render_app);
        record_peaks(&mut runner.return_mv, &render, &world_env.sync);
        runner.return_closed_this_frame = false;
    }
    if matches!(
        runner.phase,
        BenchPhase::MovingMeasure | BenchPhase::OutboundMeasure | BenchPhase::ReturnMeasure
    ) || runner.moving_closed_this_frame
    {
        runner
            .moving_accum
            .record_render_stats(&render, has_render_app);
        record_peaks(&mut runner.mv, &render, &world_env.sync);
        runner.moving_closed_this_frame = false;
    }
    if runner.phase == BenchPhase::CatchUpMeasure || runner.catch_up_closed_this_frame {
        runner
            .catch_up_accum
            .record_render_stats(&render, has_render_app);
        runner.catch_up_closed_this_frame = false;
    }
    let stage_render_fresh = render_snapshot_matches(
        &render,
        has_render_app,
        runner.stage_min_render_frame_seq,
        world_env.sync.world_epoch(),
    );
    if stage_render_fresh
        && matches!(
            runner.phase,
            BenchPhase::EditBlockOps
                | BenchPhase::EditWaitBlockBatches
                | BenchPhase::EditSculptOps
                | BenchPhase::EditWaitFinish
        )
    {
        runner.edit_exec.main_batches_max = runner
            .edit_exec
            .main_batches_max
            .max(render.main_opaque_batches);
        runner.edit_exec.shadow_batches_max = runner
            .edit_exec
            .shadow_batches_max
            .max(render.shadow_batches);
    }
    if stage_render_fresh
        && matches!(
            runner.phase,
            BenchPhase::PersistBlockOps
                | BenchPhase::PersistSculptOp
                | BenchPhase::PersistWaitFinish
        )
    {
        runner.persist_exec.main_batches_max = runner
            .persist_exec
            .main_batches_max
            .max(render.main_opaque_batches);
        runner.persist_exec.shadow_batches_max = runner
            .persist_exec
            .shadow_batches_max
            .max(render.shadow_batches);
    }

    let total_elapsed_secs = now_ns.saturating_sub(runner.started_ns) as f64 / 1_000_000_000.0;
    if total_elapsed_secs >= runner.config.timeout_secs {
        settle_active_phase_tail(&mut runner, &render, has_render_app, now_ns);
        finalize_and_emit(
            &mut runner,
            &mut world_env,
            &audit_env,
            TerminationStatus::ControlledTimeout,
            now_ns,
            Some(&mut exit),
        );
        return;
    }

    if !close_requests.is_empty() {
        settle_active_phase_tail(&mut runner, &render, has_render_app, now_ns);
        finalize_and_emit(
            &mut runner,
            &mut world_env,
            &audit_env,
            TerminationStatus::EarlyExit,
            now_ns,
            Some(&mut exit),
        );
        return;
    }

    #[cfg(test)]
    let require_ack = audit_env.adapter_details.has_render_app() || runner.test_require_render_ack;
    #[cfg(not(test))]
    let require_ack = audit_env.adapter_details.has_render_app();

    // 采集 edit / persist 阶段在途编辑的渲染回签。
    if let Some(pending) = &runner.edit_exec.pending {
        let acked = !require_ack
            || audit_env
                .telemetry
                .0
                .render_ack_edit_seq
                .load(Ordering::Acquire)
                >= pending.seq;
        if acked {
            let done_ns = if require_ack {
                audit_env
                    .telemetry
                    .0
                    .render_ack_edit_ns
                    .load(Ordering::Acquire)
            } else {
                now_ns
            };
            let render_schedule_ack_ms =
                done_ns.saturating_sub(pending.frame_begin_ns) as f64 / 1_000_000.0;
            let sample = EditBenchSample {
                cpu_edit_ms: pending.cpu_edit_ms,
                gpu_pack_swap_cpu_ms: pending.gpu_pack_swap_cpu_ms,
                render_schedule_ack_ms,
            };
            if pending.is_block {
                runner.edit_exec.block_samples.push(sample);
            } else {
                runner.edit_exec.sculpt_samples.push(sample);
            }
            runner.edit_exec.pending = None;
        } else {
            let wait_secs = now_ns.saturating_sub(pending.submitted_ns) as f64 / 1_000_000_000.0;
            if wait_secs >= DEST_RENDER_ACK_TIMEOUT_SECS {
                runner.render_ack_timeout_detail = Some(format!(
                    "edit stage timed out waiting {:.2}s for RenderSystems::PostCleanup edit ack >= {}",
                    wait_secs, pending.seq
                ));
                finalize_and_emit(
                    &mut runner,
                    &mut world_env,
                    &audit_env,
                    TerminationStatus::ControlledTimeout,
                    now_ns,
                    Some(&mut exit),
                );
                return;
            }
        }
    }
    if let Some(pending) = &runner.persist_exec.pending {
        let acked = !require_ack
            || audit_env
                .telemetry
                .0
                .render_ack_edit_seq
                .load(Ordering::Acquire)
                >= pending.seq;
        if acked {
            let done_ns = if require_ack {
                audit_env
                    .telemetry
                    .0
                    .render_ack_edit_ns
                    .load(Ordering::Acquire)
            } else {
                now_ns
            };
            let render_schedule_ack_ms =
                done_ns.saturating_sub(pending.frame_begin_ns) as f64 / 1_000_000.0;
            let sample = EditBenchSample {
                cpu_edit_ms: pending.cpu_edit_ms,
                gpu_pack_swap_cpu_ms: pending.gpu_pack_swap_cpu_ms,
                render_schedule_ack_ms,
            };
            if pending.is_block {
                runner.persist_exec.block_samples.push(sample);
            } else {
                runner.persist_exec.sculpt_samples.push(sample);
            }
            runner.persist_exec.pending = None;
        } else {
            let wait_secs = now_ns.saturating_sub(pending.submitted_ns) as f64 / 1_000_000_000.0;
            if wait_secs >= DEST_RENDER_ACK_TIMEOUT_SECS {
                runner.render_ack_timeout_detail = Some(format!(
                    "persist stage timed out waiting {:.2}s for RenderSystems::PostCleanup edit ack >= {}",
                    wait_secs, pending.seq
                ));
                finalize_and_emit(
                    &mut runner,
                    &mut world_env,
                    &audit_env,
                    TerminationStatus::ControlledTimeout,
                    now_ns,
                    Some(&mut exit),
                );
                return;
            }
        }
    }

    if runner.stage_ready_to_advance {
        runner.stage_ready_to_advance = false;
        finish_current_stage_and_advance(
            &mut runner,
            &mut world_env,
            &mut audit_env,
            now_ns,
            &mut exit,
        );
        update_bench_diag_activity(&runner, audit_env.diag.as_deref_mut());
        return;
    }

    match runner.phase {
        BenchPhase::ColdLoad => {
            runner.stage_cold_ticks += 1;
            let visible = world_env.sync.visible_mesh_count();
            if runner.stage_cold_ticks >= 1
                && stage_render_fresh
                && runner.is_world_settled(&world_env.sync)
                && visible > 0
                && render.gpu_ready_meshes >= visible
                && render.main_opaque_batches > 0
            {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }

            if runner.settled_ticks >= 3 {
                let stats = world_env.sync.stats();
                #[cfg(test)]
                let loaded_chunks = if runner.test_assume_settled {
                    stats.loaded_chunks.max(visible)
                } else {
                    stats.loaded_chunks
                };
                #[cfg(not(test))]
                let loaded_chunks = stats.loaded_chunks;
                let inflation = if world_env.sync.total_input_vertices > 0 {
                    world_env.sync.total_output_vertices as f64
                        / world_env.sync.total_input_vertices as f64
                } else {
                    1.0
                };
                runner.current_stage_cold_load = Some(ColdLoadReport {
                    wall_ms: now_ns.saturating_sub(runner.stage_cold_start_ns) as f64 / 1_000_000.0,
                    chunks_installed: world_env.sync.chunks_installed_total,
                    chunks_unloaded: world_env.sync.chunks_unloaded_total,
                    loaded_chunks,
                    uniform_chunks: stats.uniform_chunks,
                    mixed_chunks: stats.mixed_chunks,
                    non_empty_meshes: visible,
                    lod_chunks: stats.lod_chunks,
                    lod_meshes: world_env.sync.lod_mesh_counts(),
                    input_vertices: world_env.sync.total_input_vertices,
                    gpu_vertices: world_env.sync.total_output_vertices,
                    vertex_inflation: inflation,
                    triangles: world_env.sync.total_triangles,
                    chunk_mib: stats.total_chunk_bytes as f64 / (1024.0 * 1024.0),
                    bytes_per_voxel: stats.bytes_per_voxel,
                    gpu_geom_mib: render.gpu_geom_bytes as f64 / (1024.0 * 1024.0),
                    cpu_cache_mib: world_env.sync.cpu_mesh_cache_bytes() as f64 / (1024.0 * 1024.0),
                    main_opaque_batches: render.main_opaque_batches,
                    shadow_batches: render.shadow_batches,
                    shadow_views: render.shadow_views,
                    end_pipeline: PipelineEndSnapshot::capture(&world_env.sync),
                });
                runner.phase = match runner.current_stage() {
                    Some(BenchStage::Warmup) => BenchPhase::WarmupAnchor,
                    Some(BenchStage::Steady) => BenchPhase::StableAnchor,
                    Some(
                        BenchStage::Straight
                        | BenchStage::Turnaround
                        | BenchStage::RootJitter
                        | BenchStage::Explore,
                    ) => BenchPhase::MovingAnchor,
                    Some(BenchStage::Edit) => BenchPhase::EditSetup,
                    Some(BenchStage::Persist) => BenchPhase::PersistSetup,
                    None => BenchPhase::Done,
                };
            }
        }
        BenchPhase::CatchUpMeasure => {
            let elapsed_ms = if runner.catch_up_accum.sample_count == 0 {
                0.0
            } else {
                runner
                    .probe
                    .catch_up_start_ns
                    .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000.0)
            };
            if runner.probe.coverage_recovery_ms.is_none()
                && let Some(anchor) = runner.probe.catch_up_anchor_pos_m
            {
                let streamer_ref = world_env
                    .streamer_host
                    .as_deref()
                    .and_then(|h| h.streamer.as_ref());
                let probes = sample_spatial_probes(
                    &world_env.sync,
                    streamer_ref,
                    anchor,
                    *audit_env.view_config,
                );
                if probes.all_target_or_valid_empty() {
                    runner.probe.coverage_recovery_ms = Some(elapsed_ms);
                }
            }
            if runner.is_world_settled(&world_env.sync) {
                if runner.probe.global_settle_ms.is_none() {
                    runner.probe.global_settle_ms = Some(elapsed_ms);
                }
                runner.probe.catch_up_settled_ticks += 1;
            } else {
                runner.probe.catch_up_settled_ticks = 0;
            }
        }
        BenchPhase::SettlingDestination => {
            let ack_seq = audit_env
                .diag
                .as_deref()
                .map_or(0, FrameDiagnostics::max_render_acked_seq);
            let render_acked = !require_ack || ack_seq >= runner.dest_target_render_seq;
            let wait_secs = runner
                .dest_wait_started_ns
                .map_or(0.0, |s| now_ns.saturating_sub(s) as f64 / 1_000_000_000.0);

            if runner.dest_settled_moves >= 1 && render_acked {
                runner.dest_acked_opaque_batches = Some(match runner.dest_acked_opaque_batches {
                    Some(0) => 0,
                    _ => render.main_opaque_batches,
                });
                let need_more_laps = runner.current_stage() == Some(BenchStage::Straight)
                    && runner.moving_accum.sample_count < runner.config.min_moving_samples
                    && runner.mv.laps_completed < MAX_MOVING_LAPS;
                if need_more_laps {
                    runner.reset_camera_for_stage(
                        BenchStage::Straight,
                        &world_env.cam_state,
                        &mut audit_env.camera.0,
                    );
                    runner.settled_ticks = 0;
                    runner.dest_wait_started_ns = None;
                    runner.phase = BenchPhase::MovingLapReset;
                } else {
                    finish_current_stage_and_advance(
                        &mut runner,
                        &mut world_env,
                        &mut audit_env,
                        now_ns,
                        &mut exit,
                    );
                }
            } else if require_ack && wait_secs >= DEST_RENDER_ACK_TIMEOUT_SECS {
                runner.render_ack_timeout_detail = Some(format!(
                    "timed out waiting {:.2}s for RenderSystems::PostCleanup ack >= {} (latest ack={})",
                    wait_secs, runner.dest_target_render_seq, ack_seq
                ));
                finalize_and_emit(
                    &mut runner,
                    &mut world_env,
                    &audit_env,
                    TerminationStatus::ControlledTimeout,
                    now_ns,
                    Some(&mut exit),
                );
            }
        }
        BenchPhase::MovingLapReset => {
            if runner.is_world_settled(&world_env.sync) && world_env.sync.visible_mesh_count() > 0 {
                runner.settled_ticks += 1;
            } else {
                runner.settled_ticks = 0;
            }
            if runner.settled_ticks >= 2 {
                runner.phase = BenchPhase::MovingAnchor;
            }
        }
        BenchPhase::EditWaitFinish => {
            if runner.edit_exec.cooldown_left == 0 && runner.edit_exec.pending.is_none() {
                finish_current_stage_and_advance(
                    &mut runner,
                    &mut world_env,
                    &mut audit_env,
                    now_ns,
                    &mut exit,
                );
            }
        }
        BenchPhase::PersistWaitFinish
            if runner.persist_exec.cooldown_left == 0 && runner.persist_exec.pending.is_none() =>
        {
            finish_current_stage_and_advance(
                &mut runner,
                &mut world_env,
                &mut audit_env,
                now_ns,
                &mut exit,
            );
        }
        _ => {}
    }

    update_bench_diag_activity(&runner, audit_env.diag.as_deref_mut());
    runner.last_step_benchmark_ms = step_t0.elapsed().as_secs_f32() * 1000.0;
}

fn update_bench_diag_activity(runner: &BenchRunner, diag: Option<&mut FrameDiagnostics>) {
    if let Some(diag) = diag {
        let activity = match runner.phase {
            BenchPhase::ColdLoad | BenchPhase::MovingLapReset | BenchPhase::Done => {
                BenchActivity::ColdLoad
            }
            _ => BenchActivity::Active,
        };
        diag.set_bench_activity(activity);
    }
}

fn finish_current_stage_and_advance(
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &mut BenchAuditEnv,
    now_ns: u64,
    exit: &mut MessageWriter<AppExit>,
) {
    let Some(stage) = runner.current_stage() else {
        finalize_and_emit(
            runner,
            world_env,
            audit_env,
            TerminationStatus::Completed,
            now_ns,
            Some(exit),
        );
        return;
    };

    let has_next_stage = runner.stage_index + 1 < runner.config.stages.len();
    finalize_stage_into_report(
        runner,
        world_env,
        audit_env,
        stage,
        now_ns,
        true,
        has_next_stage,
    );
    runner.stages_completed.push(stage);

    // 阶段收口（尤其是 persist 阻塞刷盘与原地重开）可能持续数百毫秒甚至数秒，
    // 必须重新采样单调时钟，避免阻塞耗时泄漏到下一阶段的 cold_load.wall_ms，并诚实执行总超时检查。
    let post_stage_ns = runner.current_monotonic_ns(&audit_env.telemetry);
    let post_elapsed_secs =
        post_stage_ns.saturating_sub(runner.started_ns) as f64 / 1_000_000_000.0;
    if post_elapsed_secs >= runner.config.timeout_secs {
        finalize_and_emit(
            runner,
            world_env,
            audit_env,
            TerminationStatus::ControlledTimeout,
            post_stage_ns,
            Some(exit),
        );
        return;
    }

    if !has_next_stage {
        let close_ns = runner
            .catch_up_accum
            .end_ns
            .or(runner.moving_accum.end_ns)
            .or(runner.steady_accum.end_ns)
            .unwrap_or(post_stage_ns);
        finalize_and_emit(
            runner,
            world_env,
            audit_env,
            TerminationStatus::Completed,
            close_ns,
            Some(exit),
        );
        return;
    }

    let prev_stage = stage;
    runner.stage_index += 1;
    let next_stage = runner.config.stages[runner.stage_index];
    let needs_reset = stage_requires_world_reset(prev_stage, next_stage, runner.world_dirty);
    runner.reset_per_stage_trackers();

    if needs_reset {
        if let Err(err) =
            reset_world_for_stage(next_stage, runner, world_env, audit_env, post_stage_ns)
        {
            runner.stage_world_reset = false;
            runner.stage_cold_load_kind = "init_failed";
            if next_stage == BenchStage::Persist {
                runner.persist_exec.error = Some(err);
            } else {
                runner.edit_exec.error = Some(err);
            }
            runner.phase = BenchPhase::Done;
            finalize_and_emit(
                runner,
                world_env,
                audit_env,
                TerminationStatus::CorrectnessFailed,
                post_stage_ns,
                Some(exit),
            );
        }
    } else {
        runner.stage_min_render_frame_seq = runner.current_frame_seq.saturating_add(1);
        runner.stage_world_reset = false;
        runner.stage_cold_load_kind = "reused_from_warmup";
        runner.phase = match next_stage {
            BenchStage::Steady => BenchPhase::StableAnchor,
            _ => BenchPhase::ColdLoad,
        };
    }
}

/// 跨阶段进程内世界与缓存彻底重置：保留窗口、Vulkan 上下文与着色器管线，清空全部实体、网格资产、GPU LRU、光照体与流式器。
fn reset_world_for_stage(
    next_stage: BenchStage,
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &mut BenchAuditEnv,
    now_ns: u64,
) -> Result<(), String> {
    #[cfg(test)]
    if next_stage == BenchStage::Persist && runner.test_fail_persist_dir {
        return Err("simulated persist temp dir creation failure".to_owned());
    }

    if let Some(host) = world_env.streamer_host.as_deref_mut()
        && let Some(prev_streamer) = host.take_and_reset_channel()
    {
        prev_streamer.shutdown_discard();
    }

    world_env.sync.clear_all(
        &mut world_env.commands,
        &mut world_env.meshes,
        &world_env.terrain_entities,
    );
    if let Some(lv) = world_env.light_volume.as_deref_mut() {
        lv.reset_for_world_change();
    }
    audit_env.telemetry.0.reset_gpu_mesh_counters();

    let start_pos = runner.config.start_pos_for_stage(next_stage);
    *world_env.cam_state = CameraState::from_pose(
        false,
        start_pos,
        runner.config.start_yaw,
        runner.config.start_pitch,
    );
    runner.reset_camera_for_stage(next_stage, &world_env.cam_state, &mut audit_env.camera.0);
    if let Some(player) = world_env.player.as_deref_mut() {
        *player = PlayerState::default();
    }
    if let Some(globals) = world_env.terrain_globals.as_deref_mut() {
        globals.set_world_offset(world_env.cam_state.anchor);
    }

    if let Some(host) = world_env.streamer_host.as_deref_mut() {
        if next_stage == BenchStage::Persist {
            let temp_dir = BenchPersistDir::prepare()?;
            let (storage, meta, bound_content) = create_world_storage(
                temp_dir.path(),
                runner.config.world_seed_requested,
                &runner.content,
            )?;
            world_env.sync.set_active_world(None, meta.seed);
            host.install_new_with_seed(
                audit_env.view_config.lod_max,
                Some(storage),
                None,
                &bound_content,
            );
            runner.persist_exec.temp_dir = Some(temp_dir);
        } else {
            world_env
                .sync
                .set_active_world(None, runner.config.world_seed_requested);
            host.install_new_with_seed(
                audit_env.view_config.lod_max,
                None,
                Some(runner.config.world_seed_requested),
                &runner.content,
            );
        }
    } else {
        world_env
            .sync
            .set_active_world(None, runner.config.world_seed_requested);
        #[cfg(test)]
        if runner.test_assume_settled {
            world_env
                .sync
                .seed_test_installed_bytes(LodCoord::new(0, ChunkCoord::new(0, 0, 0)), 4096);
            audit_env.telemetry.0.update_published_metrics(|m| {
                m.gpu_ready_meshes = 1;
                m.gpu_geom_bytes = 4096;
            });
        }
    }

    runner.world_resets_performed += 1;
    runner.world_dirty = false;
    runner.stage_world_reset = true;
    runner.stage_cold_load_kind = "in_process_engine_reset_cold_load";
    runner.stage_min_render_frame_seq = runner.current_frame_seq.saturating_add(1);
    runner.stage_cold_start_ns = now_ns;
    runner.stage_cold_ticks = 0;
    runner.settled_ticks = 0;
    runner.phase = BenchPhase::ColdLoad;
    Ok(())
}

fn finalize_stage_into_report(
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &BenchAuditEnv,
    stage: BenchStage,
    now_ns: u64,
    completed_normally: bool,
    has_next_stage: bool,
) {
    let finalize_ctx = PhaseFinalizeCtx {
        raw_samples: &runner.raw_samples,
        diag: audit_env.diag.as_deref(),
        gpu_timing_enabled: runner.is_gpu_timing_enabled(),
        timestamp_query_supported: runner
            .last_render
            .as_ref()
            .map(|r| r.timestamp_query_supported),
    };
    let cold_scope_note = runner
        .stage_world_reset
        .then_some(IN_PROCESS_COLD_LOAD_NOTE);

    match stage {
        BenchStage::Warmup => {
            let metrics = runner.warmup_accum.finalize_stage_phase(
                BenchStage::Warmup,
                SamplePhase::Warmup,
                None,
                &finalize_ctx,
            );
            runner.stages_report.warmup = Some(WarmupStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                isolated_from_measured_stages: true,
                cold_load: runner.current_stage_cold_load.clone().unwrap_or_default(),
                metrics,
            });
        }
        BenchStage::Steady => {
            let metrics = runner.steady_accum.finalize_stage_phase(
                BenchStage::Steady,
                SamplePhase::Steady,
                None,
                &finalize_ctx,
            );
            runner.stages_report.steady = Some(SteadyStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                metrics,
            });
        }
        BenchStage::Straight => {
            let target_lap_distance_m = moving_target_distance(audit_env.view_config.lod_max);
            let route_completed =
                runner.mv.laps_completed >= 1 && runner.mv.lap_distance_m >= target_lap_distance_m;
            let speed_mps = runner.config.speed_for_stage(BenchStage::Straight);
            let route = build_route_metrics(
                &runner.mv,
                target_lap_distance_m,
                speed_mps,
                runner.moving_accum.sample_count,
                runner.config.min_moving_samples,
                route_completed,
                runner.last_render.as_ref(),
            );
            let moving = runner.moving_accum.finalize_stage_phase(
                BenchStage::Straight,
                SamplePhase::Moving,
                Some(route),
                &finalize_ctx,
            );
            runner.stages_report.straight = Some(StraightStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                speed_mps,
                start_pos: runner.config.start_pos_for_stage(BenchStage::Straight),
                moving_start_pose: runner.mv.start_pose,
                destination_acked_opaque_batches: runner.dest_acked_opaque_batches,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                moving,
            });
        }
        BenchStage::Turnaround => {
            let out_done = runner.outbound_mv.laps_completed >= 1
                && runner.outbound_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M;
            let ret_done = runner.return_mv.laps_completed >= 1
                && runner.return_mv.lap_distance_m >= TURNAROUND_LEG_DISTANCE_M;
            let speed_mps = runner.config.speed_for_stage(BenchStage::Turnaround);
            let out_route = build_route_metrics(
                &runner.outbound_mv,
                TURNAROUND_LEG_DISTANCE_M,
                speed_mps,
                runner.outbound_accum.sample_count,
                0,
                out_done,
                runner.outbound_accum.end_render.as_ref(),
            );
            let ret_route = build_route_metrics(
                &runner.return_mv,
                TURNAROUND_LEG_DISTANCE_M,
                speed_mps,
                runner.return_accum.sample_count,
                0,
                ret_done,
                runner.return_accum.end_render.as_ref(),
            );
            let combined_route = build_route_metrics(
                &runner.mv,
                TURNAROUND_LEG_DISTANCE_M * 2.0,
                speed_mps,
                runner.moving_accum.sample_count,
                runner.config.min_moving_samples,
                out_done && ret_done,
                runner.last_render.as_ref(),
            );
            let outbound = runner.outbound_accum.finalize_stage_phase(
                BenchStage::Turnaround,
                SamplePhase::Outbound,
                Some(out_route),
                &finalize_ctx,
            );
            let return_leg = runner.return_accum.finalize_stage_phase(
                BenchStage::Turnaround,
                SamplePhase::Return,
                Some(ret_route),
                &finalize_ctx,
            );
            let moving = runner.moving_accum.finalize_matching(
                |s| {
                    s.stage == BenchStage::Turnaround
                        && matches!(s.phase, SamplePhase::Outbound | SamplePhase::Return)
                },
                Some(combined_route),
                &finalize_ctx,
            );
            let catch_up = runner.catch_up_accum.finalize_stage_phase(
                BenchStage::Turnaround,
                SamplePhase::CatchUp,
                None,
                &finalize_ctx,
            );
            let delivery_probe = StreamingDeliveryProbeReport {
                stage_kind: BenchStage::Turnaround,
                coverage_recovery_ms: runner.probe.coverage_recovery_ms,
                coverage_recovered: runner.probe.coverage_recovery_ms.is_some(),
                global_settle_ms: runner.probe.global_settle_ms,
                global_settled: runner.probe.global_settle_ms.is_some(),
                gpu_lru_restores_during_move: runner.probe.gpu_lru_restores_during_move,
                boundary_crossings: None,
                max_excursion_m: None,
                root_boundary_z_m: None,
                outbound_end: runner.probe.outbound_end.clone(),
                return_end: runner.probe.return_end.clone(),
                move_end: None,
                catch_up_end: runner.probe.catch_up_end.clone(),
            };
            runner.stages_report.turnaround = Some(TurnaroundStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                speed_mps,
                start_pos: runner.config.start_pos_for_stage(BenchStage::Turnaround),
                moving_start_pose: runner.mv.start_pose,
                destination_acked_opaque_batches: runner.dest_acked_opaque_batches,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                moving,
                outbound,
                return_leg,
                catch_up,
                delivery_probe,
            });
        }
        BenchStage::RootJitter => {
            let route_completed = runner.mv.laps_completed >= 1
                && runner.mv.lap_distance_m >= ROOT_JITTER_TARGET_DISTANCE_M;
            let speed_mps = runner.config.speed_for_stage(BenchStage::RootJitter);
            let route = build_route_metrics(
                &runner.mv,
                ROOT_JITTER_TARGET_DISTANCE_M,
                speed_mps,
                runner.moving_accum.sample_count,
                runner.config.min_moving_samples,
                route_completed,
                runner.last_render.as_ref(),
            );
            let moving = runner.moving_accum.finalize_stage_phase(
                BenchStage::RootJitter,
                SamplePhase::Moving,
                Some(route),
                &finalize_ctx,
            );
            let catch_up = runner.catch_up_accum.finalize_stage_phase(
                BenchStage::RootJitter,
                SamplePhase::CatchUp,
                None,
                &finalize_ctx,
            );
            let delivery_probe = StreamingDeliveryProbeReport {
                stage_kind: BenchStage::RootJitter,
                coverage_recovery_ms: runner.probe.coverage_recovery_ms,
                coverage_recovered: runner.probe.coverage_recovery_ms.is_some(),
                global_settle_ms: runner.probe.global_settle_ms,
                global_settled: runner.probe.global_settle_ms.is_some(),
                gpu_lru_restores_during_move: runner.probe.gpu_lru_restores_during_move,
                boundary_crossings: Some(runner.probe.jitter_crossings),
                max_excursion_m: Some(runner.probe.jitter_max_excursion_m),
                root_boundary_z_m: Some(runner.probe.root_boundary_z_m),
                outbound_end: None,
                return_end: None,
                move_end: runner.probe.move_end.clone(),
                catch_up_end: runner.probe.catch_up_end.clone(),
            };
            runner.stages_report.root_jitter = Some(RootJitterStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                speed_mps,
                start_pos: runner.config.start_pos_for_stage(BenchStage::RootJitter),
                moving_start_pose: runner.mv.start_pose,
                destination_acked_opaque_batches: runner.dest_acked_opaque_batches,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                moving,
                catch_up,
                delivery_probe,
            });
        }
        BenchStage::Explore => {
            let route_completed = runner.mv.laps_completed >= 1
                && runner.mv.lap_distance_m >= EXPLORE_TARGET_DISTANCE_M;
            let speed_mps = runner.config.speed_for_stage(BenchStage::Explore);
            let route = build_route_metrics(
                &runner.mv,
                EXPLORE_TARGET_DISTANCE_M,
                speed_mps,
                runner.moving_accum.sample_count,
                runner.config.min_moving_samples,
                route_completed,
                runner.last_render.as_ref(),
            );
            let moving = runner.moving_accum.finalize_stage_phase(
                BenchStage::Explore,
                SamplePhase::Moving,
                Some(route),
                &finalize_ctx,
            );
            let catch_up = runner.catch_up_accum.finalize_stage_phase(
                BenchStage::Explore,
                SamplePhase::CatchUp,
                None,
                &finalize_ctx,
            );
            let final_probes_ok = runner
                .probe
                .catch_up_end
                .as_ref()
                .is_some_and(|s| s.spatial_probes.all_target_or_valid_empty());
            let delivery_probe = StreamingDeliveryProbeReport {
                stage_kind: BenchStage::Explore,
                coverage_recovery_ms: final_probes_ok
                    .then_some(runner.probe.coverage_recovery_ms)
                    .flatten(),
                coverage_recovered: runner.probe.coverage_recovery_ms.is_some() && final_probes_ok,
                global_settle_ms: runner.probe.global_settle_ms,
                global_settled: runner.probe.global_settle_ms.is_some(),
                gpu_lru_restores_during_move: runner.probe.gpu_lru_restores_during_move,
                boundary_crossings: None,
                max_excursion_m: None,
                root_boundary_z_m: None,
                outbound_end: None,
                return_end: None,
                move_end: runner.probe.move_end.clone(),
                catch_up_end: runner.probe.catch_up_end.clone(),
            };
            let (segments, decay) = runner.explore_tracker.finalize();
            runner.stages_report.explore = Some(ExploreStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                speed_mps,
                target_distance_m: EXPLORE_TARGET_DISTANCE_M,
                segment_distance_m: EXPLORE_SEGMENT_DISTANCE_M,
                segment_count_target: EXPLORE_SEGMENT_COUNT,
                start_pos: runner.config.start_pos_for_stage(BenchStage::Explore),
                moving_start_pose: runner.mv.start_pose,
                destination_acked_opaque_batches: runner.dest_acked_opaque_batches,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                moving,
                catch_up,
                delivery_probe,
                decay,
                segments,
            });
        }
        BenchStage::Edit => {
            let render = runner.last_render.clone().unwrap_or(RenderSnapshot {
                gpu_ready_meshes: 0,
                gpu_geom_bytes: 0,
                main_opaque_batches: 0,
                main_opaque_bins: 0,
                shadow_batches: 0,
                shadow_views: 0,
                preprocessing_mode: 0,
                multi_draw_indirect_count: false,
                timestamp_query_supported: false,
                metrics_frame_seq: 0,
                metrics_world_epoch: 0,
                adapter: None,
            });
            let wall_ms = if runner.edit_exec.stage_start_ns > 0 {
                now_ns.saturating_sub(runner.edit_exec.stage_start_ns) as f64 / 1_000_000.0
            } else {
                0.0
            };
            let mut err = runner.edit_exec.error.clone();
            if err.is_none() && completed_normally {
                if runner.edit_exec.block_samples.len() != EDIT_EXPECTED_BLOCK_OPS {
                    err = Some(format!(
                        "edit stage block_ops_count={} != expected {}",
                        runner.edit_exec.block_samples.len(),
                        EDIT_EXPECTED_BLOCK_OPS
                    ));
                } else if runner.edit_exec.sculpt_samples.len() != EDIT_EXPECTED_SCULPT_OPS {
                    err = Some(format!(
                        "edit stage sculpt_ops_count={} != expected {}",
                        runner.edit_exec.sculpt_samples.len(),
                        EDIT_EXPECTED_SCULPT_OPS
                    ));
                } else if runner.edit_exec.block_main_batches == 0
                    || runner.edit_exec.main_batches_max == 0
                {
                    err = Some(format!(
                        "edit stage missing opaque batches (block_wall={}, max={})",
                        runner.edit_exec.block_main_batches, runner.edit_exec.main_batches_max
                    ));
                }
            }
            let integrity_passed = completed_normally && err.is_none();
            runner.stages_report.edit = Some(EditStageReport {
                world_reset_before_stage: runner.stage_world_reset,
                cold_load_kind: runner.stage_cold_load_kind,
                cold_load_scope_note: cold_scope_note,
                wall_ms,
                ack_endpoint: ACK_ENDPOINT_DESCRIPTION,
                block_ops_count: runner.edit_exec.block_samples.len(),
                sculpt_ops_count: runner.edit_exec.sculpt_samples.len(),
                block_wall_main_batches: runner.edit_exec.block_main_batches,
                block_wall_shadow_batches: runner.edit_exec.block_shadow_batches,
                main_opaque_batches_max: runner.edit_exec.main_batches_max,
                shadow_batches_max: runner.edit_exec.shadow_batches_max,
                post_edit_main_batches: render.main_opaque_batches,
                post_edit_shadow_batches: render.shadow_batches,
                integrity_passed,
                error: err,
                in_process_cold_load: runner.current_stage_cold_load.clone(),
                block_edits: EditGroupMetrics::from_samples(&runner.edit_exec.block_samples),
                sculpt_edits: EditGroupMetrics::from_samples(&runner.edit_exec.sculpt_samples),
            });
        }
        BenchStage::Persist => {
            let report = finalize_persist_stage(
                runner,
                world_env,
                audit_env,
                completed_normally,
                has_next_stage,
                cold_scope_note,
            );
            runner.stages_report.persist = Some(report);
        }
    }
}

pub(super) fn handle_bench_early_exit(
    mut runner: ResMut<BenchRunner>,
    mut world_env: BenchWorldEnv,
    audit_env: BenchAuditEnv,
    app_exits: MessageReader<AppExit>,
) {
    if runner.finalized || runner.phase == BenchPhase::Done || app_exits.is_empty() {
        return;
    }
    let now_ns = runner.current_monotonic_ns(&audit_env.telemetry);
    let render = audit_env.telemetry.0.snapshot();
    let has_render_app = audit_env.adapter_details.has_render_app();
    settle_active_phase_tail(&mut runner, &render, has_render_app, now_ns);
    finalize_and_emit(
        &mut runner,
        &mut world_env,
        &audit_env,
        TerminationStatus::EarlyExit,
        now_ns,
        None,
    );
}

/// 超时或提前退出时，严格保持已完成帧序号单调不重复、不推进未呈现位移，并将帧内残余时长单独记入 `tail_partial_ms`。
fn settle_active_phase_tail(
    runner: &mut BenchRunner,
    render: &RenderSnapshot,
    has_render_app: bool,
    now_ns: u64,
) {
    let diag_seq = runner.current_diag_seq;
    let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
    let tail_ms = now_ns.saturating_sub(close_ns) as f64 / 1_000_000.0;
    let close_one = |accum: &mut PhaseAccum| {
        accum.record_tail_partial(tail_ms);
        accum.record_render_stats(render, has_render_app);
        accum.close_window_at_last_move(close_ns, diag_seq);
    };
    match runner.phase {
        BenchPhase::WarmupMeasure => close_one(&mut runner.warmup_accum),
        BenchPhase::StableMeasure => close_one(&mut runner.steady_accum),
        BenchPhase::MovingMeasure => close_one(&mut runner.moving_accum),
        BenchPhase::OutboundMeasure => {
            close_one(&mut runner.outbound_accum);
            close_one(&mut runner.moving_accum);
        }
        BenchPhase::ReturnMeasure => {
            close_one(&mut runner.return_accum);
            close_one(&mut runner.moving_accum);
        }
        BenchPhase::CatchUpMeasure => close_one(&mut runner.catch_up_accum),
        _ => {}
    }
}

fn finalize_and_emit(
    runner: &mut BenchRunner,
    world_env: &mut BenchWorldEnv,
    audit_env: &BenchAuditEnv,
    termination: TerminationStatus,
    now_ns: u64,
    exit: Option<&mut MessageWriter<AppExit>>,
) {
    if runner.finalized {
        return;
    }

    // 若因超时、失败或提前退出中断在某阶段内，先收口该未完成阶段以便保留部分产物供排障。
    let has_render_app = audit_env.adapter_details.has_render_app();
    if termination != TerminationStatus::Completed
        && let Some(active_stage) = runner.current_stage()
        && !runner.stages_completed.contains(&active_stage)
    {
        let close_ns = runner.phase_last_sample_ns.unwrap_or(now_ns);
        let last_render = runner.last_render.clone();
        let close_open = |accum: &mut PhaseAccum| {
            if let Some(last) = &last_render {
                accum.record_render_stats(last, has_render_app);
            }
            accum.close_window_at_last_move(close_ns, runner.current_diag_seq);
        };
        match runner.phase {
            BenchPhase::WarmupMeasure => close_open(&mut runner.warmup_accum),
            BenchPhase::StableMeasure => close_open(&mut runner.steady_accum),
            BenchPhase::MovingMeasure => close_open(&mut runner.moving_accum),
            BenchPhase::OutboundMeasure => {
                close_open(&mut runner.outbound_accum);
                close_open(&mut runner.moving_accum);
            }
            BenchPhase::ReturnMeasure => {
                close_open(&mut runner.return_accum);
                close_open(&mut runner.moving_accum);
            }
            BenchPhase::CatchUpMeasure => close_open(&mut runner.catch_up_accum),
            _ => {}
        }
        finalize_stage_into_report(
            runner,
            world_env,
            audit_env,
            active_stage,
            now_ns,
            false,
            false,
        );
    }

    // 确保临时持久化目录在进程退出前不留未关闭句柄，并汇报清理异常。
    if runner.persist_exec.temp_dir.is_some() {
        if let Some(host) = world_env.streamer_host.as_deref_mut()
            && let Some(leftover) = host.take_and_reset_channel()
        {
            leftover.shutdown_discard();
        }
        if let Some(temp_dir) = runner.persist_exec.temp_dir.take()
            && let Err(cleanup_err) = temp_dir.cleanup()
        {
            eprintln!("[Verdantor] {cleanup_err}");
        }
    }

    let mut report = build_report(runner, world_env, audit_env, termination);

    let (report_path, raw_path) = if runner.config.write_artifacts {
        let target_path = runner.config.resolve_output_path();
        let csv_path = derive_raw_csv_path(&target_path);
        report.raw_samples_path = Some(csv_path.display().to_string());
        if let Err(err) =
            write_bench_artifacts(&report, &runner.raw_samples, &target_path, &csv_path)
        {
            eprintln!("[Verdantor] Failed to write benchmark artifacts: {err}");
            report.validity.is_valid = false;
            report.validity.acceptance_eligible = false;
            report
                .validity
                .failure_codes
                .push("artifact_write_failed".to_owned());
            report
                .validity
                .failure_details
                .push(format!("artifact_write_failed: {err}"));
            (None, None)
        } else {
            (Some(target_path), Some(csv_path))
        }
    } else {
        (None, None)
    };

    print!("{}", format_human_summary(&report, report_path.as_deref()));

    let exit_success = report.validity.is_valid && report.validity.correctness_passed;

    if let Ok(mut guard) = runner.outcome_sink.lock() {
        *guard = Some(BenchOutcome {
            report_path,
            raw_samples_path: raw_path,
            is_valid: report.validity.is_valid,
            exit_success,
            termination: report.validity.termination,
            failure_codes: report.validity.failure_codes.clone(),
        });
    }

    runner.finalized = true;
    runner.phase = BenchPhase::Done;
    audit_env.telemetry.0.set_bench_inventory_active(false);
    if let Some(exit) = exit {
        exit.write(if exit_success {
            AppExit::Success
        } else {
            AppExit::Error(NonZeroU8::MIN)
        });
    }
}

fn build_route_metrics(
    mv: &MovingTracker,
    target_lap_distance_m: f32,
    speed_mps: f32,
    sample_count: usize,
    min_moving_samples: usize,
    completed_route: bool,
    last_render: Option<&RenderSnapshot>,
) -> MovingRouteMetrics {
    MovingRouteMetrics {
        target_lap_distance_m,
        laps_completed: mv.laps_completed,
        actual_lap_distance_m: mv.lap_distance_m,
        total_distance_m: mv.total_distance_m,
        last_lap_overshoot_m: mv.last_lap_overshoot_m,
        total_overshoot_m: mv.total_overshoot_m,
        speed_mps,
        completed_route,
        sufficient_samples: sample_count >= min_moving_samples,
        superseded_max: mv.superseded_max,
        pending_despawn_max: mv.pending_despawn_max,
        gpu_geom_end_mib: last_render.map_or(0.0, |r| r.gpu_geom_bytes as f64 / (1024.0 * 1024.0)),
        gpu_geom_peak_mib: mv.gpu_geom_max_bytes as f64 / (1024.0 * 1024.0),
        cpu_mesh_cache_peak_mib: mv.cpu_cache_max_bytes as f64 / (1024.0 * 1024.0),
    }
}
