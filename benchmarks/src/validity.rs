use bevy::prelude::*;

use renderer::config::scaled_3d_size;

use super::config::{
    BENCH_SCHEMA_VERSION, BenchStage, EXPLORE_TARGET_DISTANCE_M, IN_PROCESS_COLD_LOAD_NOTE,
    IN_PROCESS_COLD_LOAD_SCOPE, IN_PROCESS_PERSIST_REOPEN_NOTE, IN_PROCESS_PERSIST_REOPEN_SCOPE,
    QUALITY_STANDARD_SINGLE_STRICT, SEVERE_FRAME_THRESHOLD_MS, TerminationStatus,
};
use super::export::unix_secs_now;
use super::render_bridge::{
    SurfacePresentModeKey, effective_vsync_state, format_framepace_limiter_effective,
    format_msaa_effective, framepace_limiter_is_capped, window_mode_label,
};
use super::report_model::{
    BenchMeta, BenchReport, ColdLoadReport, PhaseMetrics, StagesReport, ValidityReport,
};
use super::runner::BenchRunner;
use super::{BenchAuditEnv, BenchWorldEnv};

pub(super) fn build_report(
    runner: &BenchRunner,
    world_env: &BenchWorldEnv,
    audit_env: &BenchAuditEnv,
    termination: TerminationStatus,
) -> BenchReport {
    let meta = build_meta(runner, world_env, audit_env);
    let validity = evaluate_validity(
        runner,
        &meta,
        &runner.stages_report,
        audit_env.camera.0.translation,
        termination,
    );

    BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        suite: runner.config.suite_label.clone(),
        stages_requested: runner.config.stages.clone(),
        stages_completed: runner.stages_completed.clone(),
        quality_standard: QUALITY_STANDARD_SINGLE_STRICT,
        timestamp_unix_secs: unix_secs_now(),
        raw_samples_path: None,
        meta,
        validity,
        stages: runner.stages_report.clone(),
    }
}

fn build_meta(
    runner: &BenchRunner,
    world_env: &BenchWorldEnv,
    audit_env: &BenchAuditEnv,
) -> BenchMeta {
    let cfg = &runner.config;
    let render = runner.last_render.as_ref();
    let window_pair = audit_env.windows.single().ok();
    let window = window_pair.map(|(_, w)| w);
    let pbr = audit_env.pbr_stats.as_deref().copied();
    let adapter_full = audit_env.adapter_details.0.adapter.get().cloned();
    let (gpu_adapter, gpu_backend) = match (&adapter_full, render.and_then(|r| r.adapter.as_ref()))
    {
        (Some(full), _) => (Some(full.name.clone()), Some(full.backend.clone())),
        (None, Some((name, backend))) => (Some(name.clone()), Some(backend.clone())),
        (None, None) => (None, None),
    };
    let (projection_kind, fov_y_deg) = match audit_env.camera.1 {
        Some(Projection::Perspective(p)) => ("perspective", Some(p.fov.to_degrees())),
        Some(Projection::Orthographic(_)) => ("orthographic", None),
        Some(Projection::Custom(_)) => ("custom", None),
        None => ("missing", None),
    };
    let window_physical = window.map(|w| [w.physical_width(), w.physical_height()]);
    let (scale, applied_aa, internal_3d_resolution) = match audit_env.render_scale.as_deref() {
        Some(p) => (
            p.scale,
            p.last_applied_anti_aliasing().map(|a| a.label().to_owned()),
            window_physical.map(|[w, h]| {
                let (iw, ih) = p.effective_internal_3d_size((w, h));
                [iw, ih]
            }),
        ),
        None => (
            cfg.render_scale,
            None,
            window_physical.map(|[w, h]| {
                let (iw, ih) = scaled_3d_size((w, h), cfg.render_scale);
                [iw, ih]
            }),
        ),
    };
    let active_seed = world_env
        .runtime
        .as_deref()
        .map_or(cfg.world_seed_requested, |r| r.active_seed);
    let active_preset = world_env
        .runtime
        .as_deref()
        .map_or(cfg.world_preset_requested, |r| r.active_preset);
    let max_fps_effective = audit_env
        .framepace
        .as_deref()
        .map(|fp| format_framepace_limiter_effective(&fp.limiter));
    let requested_present_mode = window.map(|w| w.present_mode);
    let surface_key = window_pair.map(|(entity, w)| SurfacePresentModeKey::from_window(entity, w));
    let resolved_present_mode = audit_env
        .adapter_details
        .resolved_present_mode_for(surface_key);
    let vsync_effective = effective_vsync_state(requested_present_mode, resolved_present_mode);
    let fps_cap_active = cfg.max_fps_requested.is_capped()
        || audit_env
            .framepace
            .as_deref()
            .is_some_and(|fp| framepace_limiter_is_capped(&fp.limiter))
        || runner.audit.fps_cap_observed_frames > 0;
    let vsync_cap_active = cfg.vsync_requested
        || vsync_effective == Some(true)
        || runner.audit.vsync_cap_observed_frames > 0;
    let frame_rate_capped = fps_cap_active || vsync_cap_active;

    BenchMeta {
        seed_requested: cfg.world_seed_requested.to_string(),
        seed_effective: active_seed.to_string(),
        seed_hex: format!("0x{active_seed:016x}"),
        world_preset_requested: cfg.world_preset_requested.as_str().to_owned(),
        world_preset_effective: active_preset.as_str().to_owned(),
        generator_version: worldgen::GENERATOR_VERSION,
        pack_dir_requested: cfg.pack_dir_requested.clone(),
        lod_max: audit_env.view_config.lod_max,
        lod_quality: audit_env.view_config.lod_quality.label().to_owned(),
        sse_threshold_effective: audit_env.view_config.effective_sse_threshold(),
        radius_chunks: audit_env.view_config.radius_chunks,
        effective_radius_m: audit_env.view_config.effective_radius_meters(),
        budget_requested: if cfg.max_throughput {
            "max-throughput"
        } else {
            "honest"
        },
        budget_effective: if world_env.sync.burst_load_budget {
            "max-throughput"
        } else {
            "honest"
        },
        burst_load_budget: world_env.sync.burst_load_budget,
        window_mode_requested: cfg.window_mode_requested.clone(),
        window_mode_effective: window.map(|w| window_mode_label(w.mode).to_owned()),
        resolution_requested: cfg.resolution_requested.map(|(w, h)| [w, h]),
        expected_resolution: cfg.expected_resolution.map(|(w, h)| [w, h]),
        window_physical,
        internal_3d_resolution,
        resolution_observed_frames: runner.audit.resolution_observed_frames,
        resolution_mismatch_frames: runner.audit.resolution_mismatch_frames,
        first_resolution_mismatch: runner.audit.first_resolution_mismatch.clone(),
        render_scale_percent: scale.percent(),
        anti_aliasing_requested: cfg.anti_aliasing.label().to_owned(),
        anti_aliasing_effective: applied_aa,
        msaa_effective: audit_env
            .camera
            .4
            .map(|m| format_msaa_effective(*m).to_owned()),
        vsync_requested: cfg.vsync_requested,
        present_mode: requested_present_mode.map(|m| format!("{m:?}")),
        present_mode_effective: resolved_present_mode.as_str().to_owned(),
        vsync_effective,
        vsync_proven: None,
        max_fps_requested: cfg.max_fps_requested.config_value_string(),
        max_fps_effective,
        fps_cap_active,
        vsync_cap_active,
        frame_rate_capped,
        pipelined_rendering: cfg.pipelined_rendering,
        depth_prepass: Some(audit_env.camera.2),
        occlusion_culling: Some(audit_env.camera.3),
        projection_kind,
        fov_y_deg,
        gpu_adapter,
        gpu_backend,
        gpu_driver: adapter_full.map(|a| a.driver),
        gpu_preprocessing: render.map(|r| match r.preprocessing_mode {
            0 => "None",
            1 => "PreprocessingOnly",
            2 => "Culling",
            _ => "Unknown",
        }),
        multi_draw_indirect_count: render.map(|r| r.multi_draw_indirect_count),
        timestamp_query_supported: render.map(|r| r.timestamp_query_supported),
        pbr_stats_present: pbr.is_some(),
        pbr_fallback_1x1: pbr.is_none_or(|p| p.is_fallback_1x1()),
        pbr_loaded_maps: pbr.map_or(0, |p| p.loaded_maps),
        pbr_expected_maps: pbr.map_or(0, |p| p.expected_maps),
        pbr_dims: pbr.map(|p| [p.width, p.height]),
        pbr_vram_mib: pbr.map(|p| p.vram_bytes as f64 / (1024.0 * 1024.0)),
        focus_observed_frames: runner.audit.focus_observed_frames,
        focus_lost_frames: runner.audit.focus_lost_frames,
        focus_maintained: (runner.audit.focus_observed_frames > 0)
            .then_some(runner.audit.focus_lost_frames == 0),
        warmup_included: cfg.stages.contains(&BenchStage::Warmup),
        warmup_target_secs: cfg.warmup_secs,
        warmup_min_frames: cfg.warmup_min_frames,
        steady_target_secs: cfg.steady_secs,
        timeout_secs: cfg.timeout_secs,
        min_moving_samples: cfg.min_moving_samples,
        speed_override_mps: cfg.speed_override_mps,
        start_yaw: cfg.start_yaw,
        start_pitch: cfg.start_pitch,
        world_resets_performed: runner.world_resets_performed,
        single_process_multi_stage: true,
        in_process_cold_load_scope: IN_PROCESS_COLD_LOAD_SCOPE,
        in_process_cold_load_note: IN_PROCESS_COLD_LOAD_NOTE,
        in_process_persist_reopen_scope: IN_PROCESS_PERSIST_REOPEN_SCOPE,
        in_process_persist_reopen_note: IN_PROCESS_PERSIST_REOPEN_NOTE,
        frame_seq_source: runner.diag_seq_source,
        runner: cfg.runner_identity.clone(),
    }
}

fn check_cold_load_ok(cold: &ColdLoadReport) -> bool {
    cold.loaded_chunks > 0 && cold.non_empty_meshes > 0 && cold.main_opaque_batches > 0
}

fn check_phase_batches_ok(p: &PhaseMetrics) -> bool {
    p.main_opaque_batches_max > 0 && p.main_opaque_batches_latest.unwrap_or(0) > 0
}

fn check_phase_clock_ok(p: &PhaseMetrics) -> bool {
    p.end_clock_ns >= p.start_clock_ns
}

/// 统一高质量有效性裁决（无 quick 降级放行；每份产物均按同一严格门槛裁决）。
fn evaluate_validity(
    runner: &BenchRunner,
    meta: &BenchMeta,
    stages: &StagesReport,
    camera_translation: Vec3,
    mut termination: TerminationStatus,
) -> ValidityReport {
    let mut codes = Vec::new();
    let mut details = Vec::new();
    let mut push = |code: &str, detail: String| {
        if !codes.iter().any(|c| c == code) {
            codes.push(code.to_owned());
        }
        details.push(format!("{code}: {detail}"));
    };

    let all_stages_completed = runner.stages_completed == runner.config.stages;
    let has_measured_stage = runner
        .config
        .stages
        .iter()
        .copied()
        .any(BenchStage::is_measured);
    if !has_measured_stage {
        push(
            "no_measured_stages",
            "stage sequence contains no measured stage (warmup-only runs cannot pass acceptance)"
                .to_owned(),
        );
    }

    let mut terrain_loaded = true;
    let mut render_batches_observed = true;
    let mut routes_completed = true;
    let mut counters_consistent = runner
        .raw_samples
        .windows(2)
        .all(|w| w[1].frame_seq > w[0].frame_seq)
        && runner
            .raw_samples
            .iter()
            .all(|s| s.dt_ms.is_finite() && s.dt_ms >= 0.0);
    let mut issues = Vec::new();

    if !camera_translation.is_finite() {
        routes_completed = false;
        issues.push("camera translation became non-finite".to_owned());
    }

    for &stage in &runner.config.stages {
        match stage {
            BenchStage::Warmup => match &stages.warmup {
                Some(w) => {
                    if !check_cold_load_ok(&w.cold_load) {
                        terrain_loaded = false;
                        issues.push("warmup cold load failed to settle visible meshes".to_owned());
                    }
                    if !check_phase_batches_ok(&w.metrics) || w.cold_load.main_opaque_batches == 0 {
                        render_batches_observed = false;
                        issues.push("warmup missing opaque render batches".to_owned());
                    }
                    if !check_phase_clock_ok(&w.metrics) {
                        counters_consistent = false;
                    }
                    if w.metrics.frames == 0 {
                        push("empty_samples", "warmup recorded 0 frames".to_owned());
                    } else if w.metrics.frames < runner.config.warmup_min_frames
                        || (runner.config.min_warmup_secs_floor > 0.0
                            && w.metrics.wall_ms + 1.0
                                < runner.config.min_warmup_secs_floor * 1000.0)
                    {
                        push(
                            "insufficient_samples",
                            format!(
                                "warmup recorded {} frames / {:.1}ms below single_strict floor ({} frames, {:.1}s)",
                                w.metrics.frames,
                                w.metrics.wall_ms,
                                runner.config.warmup_min_frames,
                                runner.config.min_warmup_secs_floor
                            ),
                        );
                    }
                }
                None => {
                    terrain_loaded = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "warmup stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Steady => match &stages.steady {
                Some(s) => {
                    if let Some(c) = &s.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push("steady cold load failed to settle visible meshes".to_owned());
                    }
                    if !check_phase_batches_ok(&s.metrics) {
                        render_batches_observed = false;
                        issues.push(format!(
                            "steady missing opaque batches (max={}, latest={:?})",
                            s.metrics.main_opaque_batches_max, s.metrics.main_opaque_batches_latest
                        ));
                    }
                    if !check_phase_clock_ok(&s.metrics) {
                        counters_consistent = false;
                    }
                    if s.metrics.frames == 0 {
                        push("empty_samples", "steady recorded 0 frames".to_owned());
                    } else if s.metrics.frames < runner.config.min_steady_samples
                        || (runner.config.min_steady_secs_floor > 0.0
                            && s.metrics.wall_ms + 1.0
                                < runner.config.min_steady_secs_floor * 1000.0)
                    {
                        push(
                            "insufficient_samples",
                            format!(
                                "steady recorded {} frames / {:.1}ms below single_strict floor ({} frames, {:.1}s)",
                                s.metrics.frames,
                                s.metrics.wall_ms,
                                runner.config.min_steady_samples,
                                runner.config.min_steady_secs_floor
                            ),
                        );
                    }
                }
                None => {
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "steady stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Straight => match &stages.straight {
                Some(st) => {
                    if let Some(c) = &st.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues
                            .push("straight cold load failed to settle visible meshes".to_owned());
                    }
                    if !check_phase_batches_ok(&st.moving)
                        || st.destination_acked_opaque_batches.is_some_and(|b| b == 0)
                    {
                        render_batches_observed = false;
                        issues.push(format!(
                            "straight missing opaque batches (max={}, latest={:?}, dest_acked={:?})",
                            st.moving.main_opaque_batches_max,
                            st.moving.main_opaque_batches_latest,
                            st.destination_acked_opaque_batches
                        ));
                    }
                    if !check_phase_clock_ok(&st.moving) {
                        counters_consistent = false;
                    }
                    if st.moving.frames == 0 {
                        push("empty_samples", "straight recorded 0 frames".to_owned());
                    }
                    if let Some(r) = &st.moving.route {
                        let finite =
                            r.total_distance_m.is_finite() && r.actual_lap_distance_m.is_finite();
                        if !r.completed_route || !finite {
                            routes_completed = false;
                            issues.push(format!(
                                "straight route incomplete ({:.2}/{:.2} m, laps={})",
                                r.actual_lap_distance_m, r.target_lap_distance_m, r.laps_completed
                            ));
                        }
                        if !r.sufficient_samples {
                            push(
                                "insufficient_samples",
                                format!(
                                    "straight moving samples {} < minimum {} after {} lap(s)",
                                    st.moving.frames, meta.min_moving_samples, r.laps_completed
                                ),
                            );
                        }
                    } else {
                        routes_completed = false;
                        issues.push("straight missing route metrics".to_owned());
                    }
                }
                None => {
                    routes_completed = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "straight stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Turnaround => match &stages.turnaround {
                Some(ta) => {
                    if let Some(c) = &ta.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push(
                            "turnaround cold load failed to settle visible meshes".to_owned(),
                        );
                    }
                    if !check_phase_batches_ok(&ta.moving)
                        || !check_phase_batches_ok(&ta.outbound)
                        || !check_phase_batches_ok(&ta.return_leg)
                        || ta.destination_acked_opaque_batches.is_some_and(|b| b == 0)
                    {
                        render_batches_observed = false;
                        issues.push("turnaround missing opaque render batches".to_owned());
                    }
                    if !check_phase_clock_ok(&ta.moving)
                        || !check_phase_clock_ok(&ta.outbound)
                        || !check_phase_clock_ok(&ta.return_leg)
                        || !check_phase_clock_ok(&ta.catch_up)
                    {
                        counters_consistent = false;
                    }
                    if ta.moving.frames == 0
                        || ta.outbound.frames == 0
                        || ta.return_leg.frames == 0
                        || ta.catch_up.frames == 0
                    {
                        push(
                            "empty_samples",
                            format!(
                                "turnaround missing phase samples (moving={}, outbound={}, return={}, catch_up={})",
                                ta.moving.frames,
                                ta.outbound.frames,
                                ta.return_leg.frames,
                                ta.catch_up.frames
                            ),
                        );
                    }
                    if let Some(r) = &ta.moving.route {
                        let finite =
                            r.total_distance_m.is_finite() && r.actual_lap_distance_m.is_finite();
                        if !r.completed_route || !finite {
                            routes_completed = false;
                            issues.push(format!(
                                "turnaround route incomplete ({:.2}/{:.2} m)",
                                r.actual_lap_distance_m, r.target_lap_distance_m
                            ));
                        }
                        if !r.sufficient_samples {
                            push(
                                "insufficient_samples",
                                format!(
                                    "turnaround moving samples {} < minimum {}",
                                    ta.moving.frames, meta.min_moving_samples
                                ),
                            );
                        }
                    } else {
                        routes_completed = false;
                        issues.push("turnaround missing route metrics".to_owned());
                    }
                    let dp = &ta.delivery_probe;
                    if (dp.global_settled || termination == TerminationStatus::Completed)
                        && !dp.coverage_recovered
                    {
                        let bad = dp
                            .catch_up_end
                            .as_ref()
                            .map_or(0, |s| s.spatial_probes.missing_or_overlapping);
                        let parent = dp
                            .catch_up_end
                            .as_ref()
                            .map_or(0, |s| s.spatial_probes.valid_parent_fallback);
                        push(
                            "unrecovered_coverage",
                            format!(
                                "turnaround catch-up settled without recovering spatial probes (global_settled={}, missing_or_overlapping={bad}, valid_parent_fallback={parent})",
                                dp.global_settled
                            ),
                        );
                        issues.push(format!(
                            "turnaround spatial probe coverage never recovered (missing_or_overlapping={bad}, valid_parent_fallback={parent})"
                        ));
                    }
                }
                None => {
                    routes_completed = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "turnaround stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::RootJitter => match &stages.root_jitter {
                Some(rj) => {
                    if let Some(c) = &rj.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push(
                            "root_jitter cold load failed to settle visible meshes".to_owned(),
                        );
                    }
                    if !check_phase_batches_ok(&rj.moving)
                        || rj.destination_acked_opaque_batches.is_some_and(|b| b == 0)
                    {
                        render_batches_observed = false;
                        issues.push("root_jitter missing opaque render batches".to_owned());
                    }
                    if !check_phase_clock_ok(&rj.moving) || !check_phase_clock_ok(&rj.catch_up) {
                        counters_consistent = false;
                    }
                    if rj.moving.frames == 0 || rj.catch_up.frames == 0 {
                        push(
                            "empty_samples",
                            format!(
                                "root_jitter missing samples (moving={}, catch_up={})",
                                rj.moving.frames, rj.catch_up.frames
                            ),
                        );
                    }
                    if let Some(r) = &rj.moving.route {
                        let finite =
                            r.total_distance_m.is_finite() && r.actual_lap_distance_m.is_finite();
                        if !r.completed_route || !finite {
                            routes_completed = false;
                            issues.push(format!(
                                "root_jitter route incomplete ({:.2}/{:.2} m)",
                                r.actual_lap_distance_m, r.target_lap_distance_m
                            ));
                        }
                        if !r.sufficient_samples {
                            push(
                                "insufficient_samples",
                                format!(
                                    "root_jitter moving samples {} < minimum {}",
                                    rj.moving.frames, meta.min_moving_samples
                                ),
                            );
                        }
                    } else {
                        routes_completed = false;
                        issues.push("root_jitter missing route metrics".to_owned());
                    }
                    let dp = &rj.delivery_probe;
                    if (dp.global_settled || termination == TerminationStatus::Completed)
                        && !dp.coverage_recovered
                    {
                        let bad = dp
                            .catch_up_end
                            .as_ref()
                            .map_or(0, |s| s.spatial_probes.missing_or_overlapping);
                        let parent = dp
                            .catch_up_end
                            .as_ref()
                            .map_or(0, |s| s.spatial_probes.valid_parent_fallback);
                        push(
                            "unrecovered_coverage",
                            format!(
                                "root_jitter catch-up settled without recovering spatial probes (global_settled={}, missing_or_overlapping={bad}, valid_parent_fallback={parent})",
                                dp.global_settled
                            ),
                        );
                        issues.push(format!(
                            "root_jitter spatial probe coverage never recovered (missing_or_overlapping={bad}, valid_parent_fallback={parent})"
                        ));
                    }
                }
                None => {
                    routes_completed = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "root_jitter stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Explore => match &stages.explore {
                Some(ex) => {
                    if let Some(c) = &ex.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push("explore cold load failed to settle visible meshes".to_owned());
                    }
                    if !check_phase_batches_ok(&ex.moving)
                        || ex.destination_acked_opaque_batches.is_some_and(|b| b == 0)
                    {
                        render_batches_observed = false;
                        issues.push("explore missing opaque render batches".to_owned());
                    }
                    if !check_phase_clock_ok(&ex.moving) || !check_phase_clock_ok(&ex.catch_up) {
                        counters_consistent = false;
                    }
                    if ex.moving.frames == 0 || ex.catch_up.frames == 0 {
                        push(
                            "empty_samples",
                            format!(
                                "explore missing samples (moving={}, catch_up={})",
                                ex.moving.frames, ex.catch_up.frames
                            ),
                        );
                    }
                    if let Some(r) = &ex.moving.route {
                        let finite =
                            r.total_distance_m.is_finite() && r.actual_lap_distance_m.is_finite();
                        if !r.completed_route
                            || !finite
                            || r.actual_lap_distance_m < EXPLORE_TARGET_DISTANCE_M
                        {
                            routes_completed = false;
                            issues.push(format!(
                                "explore route incomplete ({:.2}/{:.2} m)",
                                r.actual_lap_distance_m, r.target_lap_distance_m
                            ));
                        }
                        if !r.sufficient_samples {
                            push(
                                "insufficient_samples",
                                format!(
                                    "explore moving samples {} < minimum {}",
                                    ex.moving.frames, meta.min_moving_samples
                                ),
                            );
                        }
                    } else {
                        routes_completed = false;
                        issues.push("explore missing route metrics".to_owned());
                    }
                    let severe_moving = ex.moving.severe_long_frames.len();
                    let severe_catch_up = ex.catch_up.severe_long_frames.len();
                    if severe_moving > 0 || severe_catch_up > 0 {
                        let worst_ms = ex
                            .moving
                            .severe_long_frames
                            .iter()
                            .chain(ex.catch_up.severe_long_frames.iter())
                            .map(|f| f.frame_ms)
                            .fold(0.0_f64, f64::max);
                        push(
                            "severe_frame_drop",
                            format!(
                                "explore observed {} severe frame(s) >= {SEVERE_FRAME_THRESHOLD_MS:.1}ms (moving={severe_moving}, catch_up={severe_catch_up}, max={worst_ms:.2}ms)",
                                severe_moving + severe_catch_up
                            ),
                        );
                    }
                    let dp = &ex.delivery_probe;
                    if termination == TerminationStatus::Completed && !dp.global_settled {
                        push(
                            "unsettled_catch_up",
                            "explore stage completed without catch-up global settle".to_owned(),
                        );
                        issues.push("explore catch-up never reached global settle".to_owned());
                    }
                    let final_probes_ok = dp
                        .catch_up_end
                        .as_ref()
                        .is_some_and(|s| s.spatial_probes.all_target_or_valid_empty());
                    if (dp.global_settled || termination == TerminationStatus::Completed)
                        && (!dp.coverage_recovered || !final_probes_ok)
                    {
                        let missing_snap = dp.catch_up_end.is_none();
                        let total = dp
                            .catch_up_end
                            .as_ref()
                            .map_or(0, |s| s.spatial_probes.total_points);
                        let bad = dp
                            .catch_up_end
                            .as_ref()
                            .map_or(0, |s| s.spatial_probes.missing_or_overlapping);
                        let parent = dp
                            .catch_up_end
                            .as_ref()
                            .map_or(0, |s| s.spatial_probes.valid_parent_fallback);
                        push(
                            "unrecovered_coverage",
                            format!(
                                "explore catch-up final spatial probes not recovered (global_settled={}, coverage_recovered={}, catch_up_end_missing={missing_snap}, total_points={total}, missing_or_overlapping={bad}, valid_parent_fallback={parent})",
                                dp.global_settled, dp.coverage_recovered
                            ),
                        );
                        issues.push(format!(
                            "explore spatial probe coverage not recovered at catch_up_end (catch_up_end_missing={missing_snap}, total_points={total}, missing_or_overlapping={bad}, valid_parent_fallback={parent})"
                        ));
                    }
                }
                None => {
                    routes_completed = false;
                    render_batches_observed = false;
                    push(
                        "empty_samples",
                        "explore stage missing from report".to_owned(),
                    );
                }
            },
            BenchStage::Edit => match &stages.edit {
                Some(ed) => {
                    if let Some(c) = &ed.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push("edit cold load failed to settle visible meshes".to_owned());
                    }
                    if ed.main_opaque_batches_max == 0 || ed.block_wall_main_batches == 0 {
                        render_batches_observed = false;
                        issues.push("edit stage missing opaque render batches".to_owned());
                    }
                    if !ed.integrity_passed {
                        let detail = ed
                            .error
                            .clone()
                            .unwrap_or_else(|| "edit stage integrity check failed".to_owned());
                        push("edit_integrity_failed", detail.clone());
                        issues.push(detail);
                    }
                }
                None => {
                    render_batches_observed = false;
                    push(
                        "edit_integrity_failed",
                        "edit stage missing from report".to_owned(),
                    );
                    issues.push("edit stage missing from report".to_owned());
                }
            },
            BenchStage::Persist => match &stages.persist {
                Some(pe) => {
                    if let Some(c) = &pe.in_process_cold_load
                        && !check_cold_load_ok(c)
                    {
                        terrain_loaded = false;
                        issues.push("persist cold load failed to settle visible meshes".to_owned());
                    }
                    if pe.main_opaque_batches_max == 0 {
                        render_batches_observed = false;
                        issues.push("persist stage missing opaque render batches".to_owned());
                    }
                    if !pe.integrity_passed {
                        let detail = pe
                            .error
                            .clone()
                            .unwrap_or_else(|| "persist stage integrity check failed".to_owned());
                        push("persist_integrity_failed", detail.clone());
                        issues.push(detail);
                    }
                }
                None => {
                    render_batches_observed = false;
                    push(
                        "persist_integrity_failed",
                        "persist stage missing from report".to_owned(),
                    );
                    issues.push("persist stage missing from report".to_owned());
                }
            },
        }
    }

    if !counters_consistent {
        issues.push("cross-stage monotonic clock or sample consistency check failed".to_owned());
    }
    let correctness_passed = issues.is_empty();

    if let Some(detail) = &runner.render_ack_timeout_detail {
        push("render_ack_timeout", detail.clone());
    } else if termination == TerminationStatus::ControlledTimeout {
        push(
            "controlled_timeout",
            format!("exceeded wall-clock timeout {:.1}s", meta.timeout_secs),
        );
    } else if termination == TerminationStatus::EarlyExit {
        push(
            "early_exit",
            "benchmark received window close or early AppExit before completion".to_owned(),
        );
    }

    if !all_stages_completed {
        push(
            "incomplete_stages",
            format!(
                "completed {:?} of requested {:?}",
                runner.stages_completed, runner.config.stages
            ),
        );
    }

    if meta.focus_maintained == Some(false) {
        push(
            "lost_focus",
            format!(
                "window lost focus during {} of {} measured frames",
                meta.focus_lost_frames, meta.focus_observed_frames
            ),
        );
    } else if has_measured_stage && meta.focus_maintained.is_none() {
        push(
            "lost_focus",
            "window focus could not be proven (no PrimaryWindow focus samples)".to_owned(),
        );
    }

    if meta.pbr_fallback_1x1
        || (meta.pbr_expected_maps > 0 && meta.pbr_loaded_maps < meta.pbr_expected_maps)
    {
        push(
            "asset_fallback",
            format!(
                "PBR texture atlas fallback or incomplete load (present={}, fallback_1x1={}, loaded={}/{})",
                meta.pbr_stats_present,
                meta.pbr_fallback_1x1,
                meta.pbr_loaded_maps,
                meta.pbr_expected_maps
            ),
        );
    }

    if meta.resolution_mismatch_frames > 0 {
        push(
            "resolution_mismatch",
            format!(
                "resolution/internal-3D deviated in {}/{} measured frames ({})",
                meta.resolution_mismatch_frames,
                meta.resolution_observed_frames,
                meta.first_resolution_mismatch
                    .as_deref()
                    .unwrap_or("unknown")
            ),
        );
    } else if let Some(expected_res) = meta.expected_resolution {
        match meta.window_physical {
            Some(actual) if actual == expected_res => {}
            Some(actual) => push(
                "resolution_mismatch",
                format!(
                    "expected {}x{}, effective window {}x{}",
                    expected_res[0], expected_res[1], actual[0], actual[1]
                ),
            ),
            None => push(
                "resolution_mismatch",
                format!(
                    "expected {}x{}, window physical resolution unavailable",
                    expected_res[0], expected_res[1]
                ),
            ),
        }
    } else if meta.window_physical == Some([0, 0]) || meta.window_physical.is_none() {
        push(
            "resolution_mismatch",
            "effective physical window resolution missing or zero".to_owned(),
        );
    }

    if meta.frame_rate_capped {
        let mut cap_causes = Vec::new();
        if meta.fps_cap_active {
            cap_causes.push(format!(
                "max_fps_requested={}, max_fps_effective={}",
                meta.max_fps_requested,
                meta.max_fps_effective.as_deref().unwrap_or("absent"),
            ));
        }
        if meta.vsync_cap_active {
            cap_causes.push(format!(
                "vsync_requested={}, present_mode={}, present_mode_effective={}",
                meta.vsync_requested,
                meta.present_mode.as_deref().unwrap_or("absent"),
                meta.present_mode_effective,
            ));
        }
        if let Some(first) = &runner.audit.first_frame_cap_observed {
            cap_causes.push(format!("first_observed=({first})"));
        }
        push(
            "frame_rate_capped",
            format!(
                "frame rate cap active ({}); not eligible for standard performance acceptance",
                cap_causes.join("; ")
            ),
        );
    }
    if !meta.vsync_cap_active
        && (meta.vsync_effective != Some(false) || runner.audit.present_mode_unconfirmed_frames > 0)
    {
        push(
            "present_mode_unconfirmed",
            format!(
                "effective swapchain present_mode could not be confirmed uncapped (requested={}, effective={}, unconfirmed_frames={}); fail-closed under single strict quality gate",
                meta.present_mode.as_deref().unwrap_or("absent"),
                meta.present_mode_effective,
                runner.audit.present_mode_unconfirmed_frames,
            ),
        );
    }

    if !correctness_passed {
        push("correctness_failure", issues.join("; "));
        if termination == TerminationStatus::Completed {
            termination = TerminationStatus::CorrectnessFailed;
        }
    }

    let is_valid = codes.is_empty();
    let acceptance_eligible =
        codes.is_empty() && !meta.burst_load_budget && !meta.frame_rate_capped;

    ValidityReport {
        is_valid,
        acceptance_eligible,
        termination,
        correctness_passed,
        all_stages_completed,
        terrain_loaded,
        render_batches_observed,
        routes_completed,
        counters_consistent,
        failure_codes: codes,
        failure_details: details,
    }
}
