use std::collections::HashSet;
use std::fs;

use voxel::NaturalId;
use world::{LodCoord, WorldEvent};

use super::super::*;
use super::harness::{
    BenchHarnessOpts, DT_60, TempBenchDir, build_headless_bench_app, parse_toml, run_opts,
    seed_mock_probe_coverage, step_dt,
};

#[test]
fn explore_stage_advances_1500m_unidirectionally_with_catch_up_and_strict_toml_csv_alignment() {
    let dir = TempBenchDir::new("explore_stage_full");
    let report_path = dir.join("explore_custom.toml");
    let outcome = Arc::new(Mutex::new(None));
    let opts = BenchHarnessOpts::fast_stages(
        vec![BenchStage::Warmup, BenchStage::Explore],
        4,
        None,
        Some(report_path.clone()),
    );
    let view_cfg = opts.config.view_config;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    let mut explore_catch_up_seeded = false;
    let mut prev_pos: Option<[f64; 3]> = None;
    let forward = bench_flight_forward();
    for _ in 0..3_000 {
        let (stage, phase, catch_anchor) = {
            let r = app.world().resource::<BenchRunner>();
            (r.current_stage(), r.phase, r.probe.catch_up_anchor_pos_m)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if stage == Some(BenchStage::Explore)
            && phase == BenchPhase::CatchUpMeasure
            && !explore_catch_up_seeded
            && let Some(anchor) = catch_anchor
        {
            seed_mock_probe_coverage(&mut app, anchor, view_cfg);
            explore_catch_up_seeded = true;
        }
        step_dt(&mut app, DT_60);
        let (stage_after, phase_after) = {
            let r = app.world().resource::<BenchRunner>();
            (r.current_stage(), r.phase)
        };
        if stage_after == Some(BenchStage::Explore) && phase_after == BenchPhase::MovingMeasure {
            let translation = app
                .world_mut()
                .query_filtered::<&Transform, With<FlyCamera>>()
                .single(app.world())
                .unwrap()
                .translation;
            let pos = app
                .world()
                .resource::<CameraState>()
                .world_meters(translation);
            if let Some(p0) = prev_pos {
                let delta = Vec3::new(
                    (pos[0] - p0[0]) as f32,
                    (pos[1] - p0[1]) as f32,
                    (pos[2] - p0[2]) as f32,
                );
                assert!(
                    delta.dot(forward) >= -1e-4,
                    "explore stage must advance strictly unidirectionally along bench_flight_forward"
                );
            }
            prev_pos = Some(pos);
        }
    }
    assert!(explore_catch_up_seeded, "explore stage must enter catch-up");

    let out = outcome.lock().unwrap().take().unwrap();
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let toml_raw = fs::read_to_string(&report_path).unwrap();
    assert!(
        !toml_raw.contains("\"\"\"") && !toml_raw.contains("'''"),
        "TOML v3 output must not emit triple-quoted multi-line strings"
    );
    let parsed = parse_toml(&report_path);
    assert_eq!(parsed["schema_version"].as_integer(), Some(3));
    assert_eq!(
        parsed["quality_standard"].as_str(),
        Some(QUALITY_STANDARD_SINGLE_STRICT)
    );
    assert_eq!(
        parsed["meta"]["world_resets_performed"].as_integer(),
        Some(1),
        "warmup -> explore must reset world cleanly before explore"
    );

    let ex = &parsed["stages"]["explore"];
    assert_eq!(ex["world_reset_before_stage"].as_bool(), Some(true));
    assert_eq!(
        ex["cold_load_kind"].as_str(),
        Some("in_process_engine_reset_cold_load")
    );
    assert!(ex.get("in_process_cold_load").is_some());
    assert!(
        (ex["target_distance_m"].as_float().unwrap() - f64::from(EXPLORE_TARGET_DISTANCE_M)).abs()
            < 1e-4
    );
    assert!(
        (ex["segment_distance_m"].as_float().unwrap() - f64::from(EXPLORE_SEGMENT_DISTANCE_M))
            .abs()
            < 1e-4
    );
    assert_eq!(
        ex["segment_count_target"].as_integer(),
        Some(EXPLORE_SEGMENT_COUNT as i64)
    );

    let moving_frames = ex["moving"]["frames"].as_integer().unwrap() as usize;
    let catch_up_frames = ex["catch_up"]["frames"].as_integer().unwrap() as usize;
    assert!(moving_frames >= 100);
    assert!(catch_up_frames >= 1);
    assert!(
        ex["moving"]["frame_time_ms"]["p50_ms"]
            .as_float()
            .unwrap()
            .is_finite()
    );
    assert!(
        ex["moving"]["frame_time_ms"]["p99_ms"]
            .as_float()
            .unwrap()
            .is_finite()
    );
    assert!(
        ex["catch_up"]["frame_time_ms"]["p99_ms"]
            .as_float()
            .unwrap()
            .is_finite()
    );
    assert_eq!(
        ex["moving"]["route"]["completed_route"].as_bool(),
        Some(true)
    );
    assert!(
        ex["moving"]["route"]["actual_lap_distance_m"]
            .as_float()
            .unwrap()
            >= f64::from(EXPLORE_TARGET_DISTANCE_M)
    );
    assert_eq!(
        ex["delivery_probe"]["coverage_recovered"].as_bool(),
        Some(true)
    );
    assert_eq!(ex["delivery_probe"]["global_settled"].as_bool(), Some(true));
    assert!(ex["delivery_probe"]["move_end"].is_table());
    assert!(ex["delivery_probe"]["catch_up_end"].is_table());

    // 分段数量、距离区间与总帧数守恒（不含冷载与追赶帧）。
    let segs = ex["segments"].as_array().expect("explore segments array");
    assert_eq!(segs.len(), EXPLORE_SEGMENT_COUNT);
    let mut seg_frame_sum = 0_usize;
    for (i, seg) in segs.iter().enumerate() {
        assert_eq!(seg["index"].as_integer(), Some(i as i64));
        let f = seg["frames"].as_integer().unwrap() as usize;
        assert!(f > 0, "segment {i} must contain moving frames");
        seg_frame_sum += f;
        let start_d = seg["start_distance_m"].as_float().unwrap();
        let end_d = seg["end_distance_m"].as_float().unwrap();
        assert!((start_d - (i as f64 * f64::from(EXPLORE_SEGMENT_DISTANCE_M))).abs() < 1e-4);
        assert!((end_d - ((i + 1) as f64 * f64::from(EXPLORE_SEGMENT_DISTANCE_M))).abs() < 1e-4);
    }
    assert_eq!(
        seg_frame_sum, moving_frames,
        "sum of segment frames must equal explore.moving.frames (excluding cold load & catch-up)"
    );

    let decay = &ex["decay"];
    assert_eq!(
        decay["target_segments"].as_integer(),
        Some(EXPLORE_SEGMENT_COUNT as i64)
    );
    assert_eq!(
        decay["populated_segments"].as_integer(),
        Some(EXPLORE_SEGMENT_COUNT as i64)
    );
    assert!(
        decay["frame_p99_slope_ms_per_km"].as_float().unwrap().abs() < 1e-6,
        "constant 60Hz frame time must yield ~0 ms/km P99 slope"
    );

    // .frames.csv 对齐 bench_ab.ps1 约定的 stage=explore, phase=moving / catch_up 计数。
    let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
    let mut csv_moving = 0_usize;
    let mut csv_catch_up = 0_usize;
    for line in csv_text.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols[0] == "explore" {
            match cols[1] {
                "moving" => csv_moving += 1,
                "catch_up" => csv_catch_up += 1,
                other => panic!("unexpected explore CSV phase: {other}"),
            }
        }
    }
    assert_eq!(csv_moving, moving_frames);
    assert_eq!(csv_catch_up, catch_up_frames);
}

#[test]
fn explore_decay_summary_covers_flat_degrading_memory_growth_plateau_and_edge_cases() {
    const MIB: usize = 1024 * 1024;

    // 1. 平稳零斜率 + 内存平台期：P99 恒定 8.0ms，CPU 恒定 2.5ms，体素/显存恒定 64MiB / 32MiB。
    let mut flat = ExploreSegmentTracker::new(1500.0, 300.0);
    for seg in 0..5 {
        for k in 0..20 {
            let dist = seg as f32 * 300.0 + k as f32 * 10.0;
            flat.record_frame(dist, 8.0, Some(2.5), 64 * MIB, 1200, 32 * MIB, 16 * MIB);
        }
    }
    let (flat_segs, flat_decay) = flat.finalize();
    assert_eq!(flat_segs.len(), 5);
    assert_eq!(flat_decay.populated_segments, 5);
    assert!(flat_decay.frame_p99_slope_ms_per_km.unwrap().abs() < 1e-9);
    assert!(flat_decay.frame_p99_slope_ms_per_segment.unwrap().abs() < 1e-9);
    assert!(flat_decay.frame_p99_first_to_last_delta_ms.unwrap().abs() < 1e-9);
    assert!(flat_decay.main_cpu_p99_slope_ms_per_km.unwrap().abs() < 1e-9);
    assert_eq!(flat_decay.voxel_bytes_first_to_last_delta, Some(0));
    assert_eq!(flat_decay.voxel_bytes_second_half_delta, Some(0));
    assert!((flat_decay.voxel_bytes_last_to_first_ratio.unwrap() - 1.0).abs() < 1e-9);
    assert!((flat_decay.voxel_bytes_peak_to_first_ratio.unwrap() - 1.0).abs() < 1e-9);
    assert!(flat_decay.voxel_mib_slope_per_km.unwrap().abs() < 1e-9);
    assert_eq!(flat_decay.gpu_resident_bytes_second_half_delta, Some(0));
    assert!((flat_decay.gpu_resident_bytes_last_to_first_ratio.unwrap() - 1.0).abs() < 1e-9);
    assert!(flat_decay.gpu_resident_mib_slope_per_km.unwrap().abs() < 1e-9);

    // 2. 线性退化正斜率 + 内存/显存持续增长：
    // 每段 300m（0.3km）帧时 +0.6ms（+2.0 ms/km），CPU +0.3ms（+1.0 ms/km），
    // 体素每段 +6 MiB（+20.0 MiB/km），GPU 显存每段 +3 MiB（+10.0 MiB/km）。
    let mut degrading = ExploreSegmentTracker::new(1500.0, 300.0);
    for seg in 0..5 {
        let dt = 8.0 + seg as f64 * 0.6;
        let cpu = 2.0 + seg as f64 * 0.3;
        let voxel = (50 + seg * 6) * MIB;
        let gpu = (20 + seg * 3) * MIB;
        let cache = (10 + seg * 2) * MIB;
        for k in 0..10 {
            let dist = seg as f32 * 300.0 + k as f32 * 20.0;
            degrading.record_frame(dist, dt, Some(cpu), voxel, 1000 + seg * 100, gpu, cache);
        }
    }
    let (_, deg_decay) = degrading.finalize();
    assert!((deg_decay.frame_p99_slope_ms_per_km.unwrap() - 2.0).abs() < 1e-6);
    assert!((deg_decay.frame_p99_slope_ms_per_segment.unwrap() - 0.6).abs() < 1e-6);
    assert!((deg_decay.frame_p99_first_to_last_delta_ms.unwrap() - 2.4).abs() < 1e-6);
    assert!((deg_decay.main_cpu_p99_slope_ms_per_km.unwrap() - 1.0).abs() < 1e-6);
    assert!((deg_decay.main_cpu_p99_slope_ms_per_segment.unwrap() - 0.3).abs() < 1e-6);
    assert!((deg_decay.voxel_mib_slope_per_km.unwrap() - 20.0).abs() < 1e-6);
    assert_eq!(
        deg_decay.voxel_bytes_first_to_last_delta,
        Some((24 * MIB) as i64)
    );
    assert_eq!(
        deg_decay.voxel_bytes_second_half_delta,
        Some((12 * MIB) as i64)
    );
    assert!((deg_decay.voxel_bytes_last_to_first_ratio.unwrap() - (74.0 / 50.0)).abs() < 1e-6);
    assert!((deg_decay.gpu_resident_mib_slope_per_km.unwrap() - 10.0).abs() < 1e-6);
    assert_eq!(
        deg_decay.gpu_resident_bytes_second_half_delta,
        Some((6 * MIB) as i64)
    );
    assert!(
        (deg_decay.gpu_resident_bytes_peak_to_first_ratio.unwrap() - (32.0 / 20.0)).abs() < 1e-6
    );
    assert_eq!(
        deg_decay.cpu_mesh_cache_bytes_second_half_delta,
        Some((4 * MIB) as i64)
    );

    // 3. 边界：0 段 / 1 段 / 首段零字节 / 非有限值输入必须安全省略且零 NaN/Inf。
    let empty = ExploreSegmentTracker::default();
    let (empty_segs, empty_decay) = empty.finalize();
    assert!(empty_segs.is_empty());
    assert_eq!(empty_decay.target_segments, EXPLORE_SEGMENT_COUNT);
    assert_eq!(empty_decay.populated_segments, 0);
    assert!(empty_decay.frame_p99_slope_ms_per_km.is_none());
    assert!(empty_decay.main_cpu_p99_slope_ms_per_km.is_none());
    assert!(empty_decay.voxel_bytes_first_end.is_none());
    assert!(empty_decay.gpu_resident_bytes_last_to_first_ratio.is_none());

    let mut single = ExploreSegmentTracker::new(1500.0, 300.0);
    single.record_frame(10.0, 9.0, Some(3.0), 0, 0, 0, 0);
    single.record_frame(20.0, f64::NAN, Some(f64::INFINITY), 0, 0, 0, 0);
    let (single_segs, single_decay) = single.finalize();
    assert_eq!(single_segs[0].frames, 1);
    assert_eq!(single_segs[0].main_cpu_samples, 1);
    assert_eq!(single_decay.populated_segments, 1);
    assert!(single_decay.frame_p99_slope_ms_per_km.is_none());
    assert!(single_decay.frame_p99_first_to_last_delta_ms.is_none());
    assert!(single_decay.main_cpu_p99_slope_ms_per_km.is_none());
    assert!(single_decay.voxel_bytes_first_to_last_delta.is_none());
    assert!(single_decay.voxel_bytes_last_to_first_ratio.is_none());
    assert!(single_decay.voxel_bytes_peak_to_first_ratio.is_none());
    assert!(
        single_decay
            .gpu_resident_bytes_peak_to_first_ratio
            .is_none()
    );

    assert!(ols_slope(&[]).is_none());
    assert!(ols_slope(&[(0.15, 8.0)]).is_none());
    assert!(ols_slope(&[(0.15, 8.0), (0.15, 9.0)]).is_none());
    assert!(ols_slope(&[(0.15, f64::NAN), (0.45, 9.0)]).is_none());
    assert!(ols_slope(&[(0.15, 8.0), (f64::INFINITY, 9.0)]).is_none());
}

#[test]
fn explore_strict_gate_rejects_incomplete_route_unrecovered_coverage_and_gpu_tag_collisions() {
    // 1. 确认所有 8 个阶段（含 Explore/Edit/Persist）与各子阶段编码后的 GPU 标签全互异且非零。
    let all_stages = [
        BenchStage::Warmup,
        BenchStage::Steady,
        BenchStage::Straight,
        BenchStage::Turnaround,
        BenchStage::RootJitter,
        BenchStage::Explore,
        BenchStage::Edit,
        BenchStage::Persist,
    ];
    let all_phases = [
        SamplePhase::Warmup,
        SamplePhase::Steady,
        SamplePhase::Moving,
        SamplePhase::Outbound,
        SamplePhase::Return,
        SamplePhase::CatchUp,
    ];
    let mut seen_tags = HashSet::new();
    for &st in &all_stages {
        for &ph in &all_phases {
            let tag = encode_bench_gpu_phase_tag(st, ph, 1);
            assert_ne!(tag, 0);
            assert!(
                seen_tags.insert(tag),
                "GPU phase tag collision for stage={st:?} phase={ph:?}: tag={tag}"
            );
        }
    }

    // 2. 有效距离未达标（受控超时截断在 < 1500m）：必须拒绝通过并保留已跑分段供排障。
    let dir = TempBenchDir::new("explore_incomplete_timeout");
    let report_path = dir.join("explore_timeout.toml");
    let mut opts = BenchHarnessOpts::fast_stages(
        vec![BenchStage::Explore],
        4,
        Some(48.0),
        Some(report_path.clone()),
    );
    opts.config.timeout_secs = 10.0;
    let (_, out) = run_opts(opts, DT_60, 2_000);
    assert!(!out.is_valid && !out.exit_success);
    assert_eq!(out.termination, TerminationStatus::ControlledTimeout);
    assert!(out.failure_codes.iter().any(|c| c == "controlled_timeout"));
    assert!(out.failure_codes.iter().any(|c| c == "incomplete_stages"));
    assert!(out.failure_codes.iter().any(|c| c == "correctness_failure"));
    let parsed = parse_toml(&report_path);
    assert_eq!(
        parsed["validity"]["routes_completed"].as_bool(),
        Some(false)
    );
    assert!(
        parsed["stages"]["explore"]["moving"]["route"]["actual_lap_distance_m"]
            .as_float()
            .unwrap()
            < f64::from(EXPLORE_TARGET_DISTANCE_M)
    );

    // 3. 终点追赶未恢复空间探针覆盖率（不调用 seed_mock_probe_coverage）：
    // 必须触发 unrecovered_coverage 与 correctness_failure 并拒绝验收。
    let uncov_opts = BenchHarnessOpts::fast_stages(vec![BenchStage::Explore], 4, Some(48.0), None);
    let (_, uncov_out) = run_opts(uncov_opts, DT_60, 2_500);
    assert!(!uncov_out.is_valid && !uncov_out.exit_success);
    assert_eq!(uncov_out.termination, TerminationStatus::CorrectnessFailed);
    assert!(
        uncov_out
            .failure_codes
            .iter()
            .any(|c| c == "unrecovered_coverage"),
        "missing unrecovered_coverage in {:?}",
        uncov_out.failure_codes
    );
    assert!(
        uncov_out
            .failure_codes
            .iter()
            .any(|c| c == "correctness_failure")
    );

    // 4. 分辨率漂移同样在 explore 阶段触发严格门禁拒绝。
    let mut drift_opts =
        BenchHarnessOpts::fast_stages(vec![BenchStage::Explore], 4, Some(48.0), None);
    drift_opts.window_res = Some((1280, 720));
    drift_opts.config.expected_resolution = Some((1920, 1080));
    let view_cfg = drift_opts.config.view_config;
    let drift_outcome = Arc::new(Mutex::new(None));
    let mut drift_app = build_headless_bench_app(drift_opts, Arc::clone(&drift_outcome));
    for _ in 0..2_500 {
        let (phase, catch_anchor) = {
            let r = drift_app.world().resource::<BenchRunner>();
            (r.phase, r.probe.catch_up_anchor_pos_m)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::CatchUpMeasure
            && let Some(anchor) = catch_anchor
        {
            seed_mock_probe_coverage(&mut drift_app, anchor, view_cfg);
        }
        step_dt(&mut drift_app, DT_60);
    }
    let drift_out = drift_outcome.lock().unwrap().take().unwrap();
    assert!(!drift_out.is_valid && !drift_out.exit_success);
    assert!(
        drift_out
            .failure_codes
            .iter()
            .any(|c| c == "resolution_mismatch"),
        "missing resolution_mismatch in {:?}",
        drift_out.failure_codes
    );
}

#[test]
fn explore_strict_gate_rejects_severe_frame_drop_in_moving_and_catch_up() {
    for inject_in_catch_up in [false, true] {
        let tag = if inject_in_catch_up {
            "explore_severe_catch_up"
        } else {
            "explore_severe_moving"
        };
        let dir = TempBenchDir::new(tag);
        let report_path = dir.join(&format!("{tag}.toml"));
        let outcome = Arc::new(Mutex::new(None));
        let opts = BenchHarnessOpts::fast_stages(
            vec![BenchStage::Explore],
            4,
            Some(48.0),
            Some(report_path.clone()),
        );
        let view_cfg = opts.config.view_config;

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let mut injected = false;
        let mut seeded_catch_up = false;
        for _ in 0..2_500 {
            let (phase, lap_dist, catch_anchor) = {
                let r = app.world().resource::<BenchRunner>();
                (r.phase, r.mv.lap_distance_m, r.probe.catch_up_anchor_pos_m)
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::CatchUpMeasure
                && !seeded_catch_up
                && let Some(anchor) = catch_anchor
            {
                seed_mock_probe_coverage(&mut app, anchor, view_cfg);
                seeded_catch_up = true;
            }
            let should_inject = if inject_in_catch_up {
                phase == BenchPhase::CatchUpMeasure && !injected
            } else {
                phase == BenchPhase::MovingMeasure && !injected && lap_dist >= 600.0
            };
            if should_inject {
                injected = true;
                // 注入单帧 65ms 严重掉帧（>= 50ms），必须使 explore 门禁失败且不可验收。
                step_dt(&mut app, 65_000_000);
            } else {
                step_dt(&mut app, DT_60);
            }
        }
        assert!(injected && seeded_catch_up, "case={tag}");

        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            !out.is_valid && !out.exit_success,
            "case={tag} must fail strict gate on 65ms severe frame"
        );
        assert!(
            out.failure_codes.iter().any(|c| c == "severe_frame_drop"),
            "case={tag} missing severe_frame_drop in {:?}",
            out.failure_codes
        );

        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(false));
        assert_eq!(
            parsed["validity"]["acceptance_eligible"].as_bool(),
            Some(false)
        );
        let mv_severe = parsed["stages"]["explore"]["moving"]["severe_long_frames"]
            .as_array()
            .map_or(0, Vec::len);
        let cu_severe = parsed["stages"]["explore"]["catch_up"]["severe_long_frames"]
            .as_array()
            .map_or(0, Vec::len);
        if inject_in_catch_up {
            assert_eq!(mv_severe, 0);
            assert_eq!(cu_severe, 1);
        } else {
            assert_eq!(mv_severe, 1);
            assert_eq!(cu_severe, 0);
        }
    }
}

#[test]
fn explore_strict_gate_rejects_transient_recovery_degraded_at_catch_up_end() {
    for degrade_to_parent_fallback in [false, true] {
        let tag = if degrade_to_parent_fallback {
            "explore_transient_parent_fallback"
        } else {
            "explore_transient_missing_probe"
        };
        let dir = TempBenchDir::new(tag);
        let report_path = dir.join(&format!("{tag}.toml"));
        let outcome = Arc::new(Mutex::new(None));
        let opts = BenchHarnessOpts::fast_stages(
            vec![BenchStage::Explore],
            4,
            Some(48.0),
            Some(report_path.clone()),
        );
        let view_cfg = opts.config.view_config;

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let mut paused_for_transient = false;
        let mut seeded_first_recovery = false;
        let mut degraded_after_recovery = false;

        for _ in 0..2_500 {
            let (phase, lap_dist, catch_anchor, cov_ms) = {
                let r = app.world().resource::<BenchRunner>();
                (
                    r.phase,
                    r.mv.lap_distance_m,
                    r.probe.catch_up_anchor_pos_m,
                    r.probe.coverage_recovery_ms,
                )
            };
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::MovingMeasure
                && !paused_for_transient
                && lap_dist >= EXPLORE_TARGET_DISTANCE_M - 2.0
            {
                // 临近终点暂缓 global settle，使 CatchUpMeasure 先锁存一次瞬态全覆盖。
                app.world_mut()
                    .resource_mut::<BenchRunner>()
                    .test_assume_settled = false;
                paused_for_transient = true;
            }
            if phase == BenchPhase::CatchUpMeasure
                && !seeded_first_recovery
                && let Some(anchor) = catch_anchor
            {
                seed_mock_probe_coverage(&mut app, anchor, view_cfg);
                seeded_first_recovery = true;
            } else if phase == BenchPhase::CatchUpMeasure
                && seeded_first_recovery
                && !degraded_after_recovery
                && cov_ms.is_some()
                && let Some(anchor) = catch_anchor
            {
                let first_pt = build_spatial_probe_points(anchor, view_cfg)[0];
                let first_l0 = LodCoord::l0(ChunkCoord::new(
                    (first_pt[0] / renderer::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    (first_pt[1] / renderer::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    (first_pt[2] / renderer::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                ));
                if degrade_to_parent_fallback {
                    let non_empty_geom = Arc::new(mesher::SurfaceGeometry {
                        vertices: vec![mesher::SurfaceVertex {
                            position: [0.0, 0.0, 0.0],
                            normal: [0.0, 1.0, 0.0],
                            materials: [NaturalId(1); 4],
                            weights: [1.0, 0.0, 0.0, 0.0],
                        }],
                        indices: vec![0, 0, 0],
                        enclosed_underground: false,
                    });
                    app.world_mut()
                        .resource_mut::<WorldSyncState>()
                        .test_apply_mesh_event(
                            WorldEvent::MeshReady {
                                coord: first_l0,
                                geometry: non_empty_geom,
                            },
                            true,
                        );
                } else {
                    app.world_mut()
                        .resource_mut::<WorldSyncState>()
                        .test_apply_mesh_event(WorldEvent::MeshUnloaded(first_l0), false);
                }
                app.world_mut()
                    .resource_mut::<BenchRunner>()
                    .test_assume_settled = true;
                degraded_after_recovery = true;
            }
            step_dt(&mut app, DT_60);
        }
        assert!(
            paused_for_transient && seeded_first_recovery && degraded_after_recovery,
            "case={tag} must execute transient recovery followed by degradation before settle"
        );

        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            !out.is_valid && !out.exit_success,
            "case={tag} must fail when catch_up_end spatial probes degrade after earlier recovery"
        );
        assert_eq!(out.termination, TerminationStatus::CorrectnessFailed);
        assert!(
            out.failure_codes
                .iter()
                .any(|c| c == "unrecovered_coverage"),
            "case={tag} missing unrecovered_coverage in {:?}",
            out.failure_codes
        );
        assert!(out.failure_codes.iter().any(|c| c == "correctness_failure"));

        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(false));
        assert_eq!(
            parsed["validity"]["acceptance_eligible"].as_bool(),
            Some(false)
        );
        let dp = &parsed["stages"]["explore"]["delivery_probe"];
        assert_eq!(dp["coverage_recovered"].as_bool(), Some(false));
        assert!(
            dp.get("coverage_recovery_ms").is_none(),
            "case={tag} must not keep stale transient coverage_recovery_ms when catch_up_end degraded"
        );
        let end_probes = &dp["catch_up_end"]["spatial_probes"];
        if degrade_to_parent_fallback {
            assert!(
                end_probes["valid_parent_fallback"].as_integer().unwrap() > 0,
                "case={tag} expected valid_parent_fallback > 0"
            );
            assert_eq!(end_probes["missing_or_overlapping"].as_integer(), Some(0));
        } else {
            assert!(
                end_probes["missing_or_overlapping"].as_integer().unwrap() > 0,
                "case={tag} expected missing_or_overlapping > 0"
            );
        }
    }
}
