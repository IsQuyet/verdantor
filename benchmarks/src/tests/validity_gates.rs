use std::path::PathBuf;

use bevy::window::{PresentMode, WindowResolution};

use renderer::config::{AntiAliasing, MaxFps, RenderScale};

use super::super::*;
use super::harness::{
    BenchHarnessOpts, DT_60, TempBenchDir, build_headless_bench_app, parse_toml,
    relax_test_duration_floors, run_opts, step_dt,
};

#[test]
fn single_strict_gate_repeats_laps_and_rejects_all_failure_modes_without_quick_relaxation() {
    let dir = TempBenchDir::new("strict_failures");

    // 1. 样本不足自动重跑完整圈；耗尽 MAX_MOVING_LAPS 后严格判 insufficient_samples。
    let mut opts = BenchHarnessOpts::default();
    opts.config.speed_override_mps = Some(128.0);
    opts.config.steady_secs = 0.2;
    opts.config.min_moving_samples = 100;
    let (app, out) = run_opts(opts, DT_60, 2_000);
    assert!(out.is_valid, "{:?}", out.failure_codes);
    let st = app
        .world()
        .resource::<BenchRunner>()
        .stages_report
        .straight
        .as_ref()
        .unwrap();
    assert_eq!(st.moving.route.as_ref().unwrap().laps_completed, 2);
    assert!(st.moving.frames >= 100);

    let mut opts2 = BenchHarnessOpts::default();
    opts2.config.speed_override_mps = Some(400.0);
    opts2.config.steady_secs = 0.2;
    opts2.config.min_moving_samples = 100;
    let (app2, out2) = run_opts(opts2, 33_333_333, 2_000);
    assert!(!out2.is_valid && !out2.exit_success);
    assert!(
        out2.failure_codes
            .contains(&"insufficient_samples".to_owned())
    );
    assert_eq!(
        app2.world()
            .resource::<BenchRunner>()
            .stages_report
            .straight
            .as_ref()
            .unwrap()
            .moving
            .route
            .as_ref()
            .unwrap()
            .laps_completed,
        MAX_MOVING_LAPS
    );

    // 2. 早退（WindowCloseRequested）-> early_exit + incomplete_stages。
    let empty_path = dir.join("empty_early.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts_e = BenchHarnessOpts::default().with_report(empty_path.clone());
    opts_e.config.warmup_min_frames = 10;
    let mut app_e = build_headless_bench_app(opts_e, Arc::clone(&outcome));
    for _ in 0..5 {
        step_dt(&mut app_e, DT_60);
    }
    let win = app_e
        .world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(app_e.world())
        .unwrap();
    app_e
        .world_mut()
        .write_message(WindowCloseRequested { window: win });
    step_dt(&mut app_e, DT_60);
    let out1 = outcome.lock().unwrap().take().unwrap();
    assert!(
        !out1.is_valid && !out1.exit_success && out1.termination == TerminationStatus::EarlyExit
    );
    assert!(out1.failure_codes.contains(&"early_exit".to_owned()));
    assert!(out1.failure_codes.contains(&"incomplete_stages".to_owned()));
    assert!(empty_path.is_file());

    // 3. 失焦 / PBR 降级 / 分辨率不匹配 / 受控超时 / 零批次正确性失败 —— 对最小套件 render 同样严格拒绝（无 quick 放宽）。
    let mut focus_opts = BenchHarnessOpts::fast_render(None);
    focus_opts.focused = false;
    let (_, out_focus) = run_opts(focus_opts, DT_60, 600);
    assert!(
        !out_focus.is_valid
            && !out_focus.exit_success
            && out_focus.failure_codes.contains(&"lost_focus".to_owned())
    );

    let mut asset_opts = BenchHarnessOpts::fast_render(None);
    asset_opts.pbr_stats = Some(PbrAtlasStats {
        width: 1,
        height: 1,
        layer_count: 1,
        mip_level_count: 1,
        vram_bytes: 12,
        loaded_maps: 0,
        expected_maps: 60,
        from_pack_dir: true,
        build_ms: 0.1,
    });
    let (_, out_asset) = run_opts(asset_opts, DT_60, 600);
    assert!(
        !out_asset.is_valid
            && !out_asset.exit_success
            && out_asset
                .failure_codes
                .contains(&"asset_fallback".to_owned())
    );

    let mut res_opts = BenchHarnessOpts::fast_render(None);
    res_opts.config.expected_resolution = Some((2560, 1440));
    let (_, out_res) = run_opts(res_opts, DT_60, 600);
    assert!(
        !out_res.is_valid
            && !out_res.exit_success
            && out_res
                .failure_codes
                .contains(&"resolution_mismatch".to_owned())
    );

    let mut to_opts = BenchHarnessOpts::fast_render(None);
    to_opts.config.steady_secs = 5.0;
    to_opts.config.timeout_secs = 0.5;
    let (_, out_to) = run_opts(to_opts, DT_60, 500);
    assert!(
        !out_to.is_valid
            && !out_to.exit_success
            && out_to.termination == TerminationStatus::ControlledTimeout
            && out_to
                .failure_codes
                .contains(&"controlled_timeout".to_owned())
    );

    let mut corr_opts = BenchHarnessOpts::fast_render(None);
    corr_opts.config.timeout_secs = 0.3;
    corr_opts.visible_mesh = false;
    corr_opts.main_batches = 0;
    let (_, out_corr) = run_opts(corr_opts, DT_60, 100);
    assert!(
        !out_corr.is_valid
            && !out_corr.exit_success
            && out_corr
                .failure_codes
                .contains(&"correctness_failure".to_owned())
    );
}

#[test]
fn bench_meta_records_complete_effective_settings_snapshot_in_toml_roundtrip() {
    let dir = TempBenchDir::new("effective_settings_snapshot");
    let report_path = dir.join("snapshot.toml");

    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_suite(BenchSuite::Render, 3, None),
        window_res: Some((1920, 1080)),
        resolved_present_mode: Some(ResolvedPresentMode::Immediate),
        with_camera_plugin: true,
        ..Default::default()
    };
    opts.config.warmup_secs = 0.05;
    opts.config.warmup_min_frames = 2;
    opts.config.steady_secs = 0.1;
    relax_test_duration_floors(&mut opts.config);
    opts.config.expected_resolution = Some((1920, 1080));
    opts.config.view_config = ViewConfig {
        radius_chunks: 6,
        lod_max: 3,
        lod_quality: renderer::LodQuality::High,
        sse_threshold_override: Some(0.006),
    };
    opts.config.render_scale = RenderScale::Scale75;
    opts.config.anti_aliasing = AntiAliasing::Msaa4x;
    opts.config.vsync_requested = false;
    opts.config.max_fps_requested = MaxFps::UNLIMITED;
    opts = opts.with_report(report_path.clone());

    let (_, out) = run_opts(opts, DT_60, 600);
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let parsed = parse_toml(&report_path);
    let meta = &parsed["meta"];
    assert_eq!(meta["radius_chunks"].as_integer(), Some(6));
    assert_eq!(meta["lod_max"].as_integer(), Some(3));
    assert_eq!(meta["lod_quality"].as_str(), Some("High"));
    assert!(
        (meta["sse_threshold_effective"]
            .as_float()
            .expect("sse_threshold_effective 应写入 TOML")
            - 0.006)
            .abs()
            < 1e-6
    );
    assert_eq!(meta["render_scale_percent"].as_integer(), Some(75));
    assert_eq!(meta["anti_aliasing_requested"].as_str(), Some("MSAA 4x"));
    assert_eq!(meta["anti_aliasing_effective"].as_str(), Some("MSAA 4x"));
    assert_eq!(meta["msaa_effective"].as_str(), Some("4x"));
    assert_eq!(meta["present_mode"].as_str(), Some("AutoNoVsync"));
    assert_eq!(meta["present_mode_effective"].as_str(), Some("Immediate"));
    assert_eq!(meta["vsync_effective"].as_bool(), Some(false));
    assert_eq!(meta["max_fps_requested"].as_str(), Some("unlimited"));
    assert_eq!(meta["max_fps_effective"].as_str(), Some("unlimited"));
    assert_eq!(meta["frame_rate_capped"].as_bool(), Some(false));
    assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
    assert_eq!(
        parsed["validity"]["acceptance_eligible"].as_bool(),
        Some(true)
    );
}

#[test]
fn bench_validity_enforces_real_present_mode_resolution_and_single_uncapped_baseline() {
    let dir = TempBenchDir::new("frame_cap_validity");

    // 0. 核对与 bevy_render-0.20.1 一致的 swapchain PresentMode 回退解析表。
    assert_eq!(
        resolve_present_mode_from_supported(
            PresentMode::AutoNoVsync,
            &[
                ResolvedPresentMode::Fifo,
                ResolvedPresentMode::Mailbox,
                ResolvedPresentMode::Immediate,
            ],
        ),
        ResolvedPresentMode::Immediate
    );
    assert_eq!(
        resolve_present_mode_from_supported(
            PresentMode::AutoNoVsync,
            &[ResolvedPresentMode::Fifo, ResolvedPresentMode::Mailbox],
        ),
        ResolvedPresentMode::Mailbox
    );
    assert_eq!(
        resolve_present_mode_from_supported(PresentMode::AutoNoVsync, &[ResolvedPresentMode::Fifo]),
        ResolvedPresentMode::Fifo
    );
    assert_eq!(
        resolve_present_mode_from_supported(PresentMode::AutoNoVsync, &[]),
        ResolvedPresentMode::Unknown
    );

    let mk_render_opts = |resolved: ResolvedPresentMode, path: PathBuf| {
        let mut opts = BenchHarnessOpts::fast_render(Some(path));
        opts.resolved_present_mode = Some(resolved);
        opts
    };

    // 1a. AutoNoVsync -> Immediate / Mailbox 通过单一严格门槛。
    for (tag, resolved) in [
        ("immediate", ResolvedPresentMode::Immediate),
        ("mailbox", ResolvedPresentMode::Mailbox),
    ] {
        let path = dir.join(&format!("autonovsync_{tag}.toml"));
        let (_, out) = run_opts(mk_render_opts(resolved, path.clone()), DT_60, 600);
        assert!(
            out.is_valid && out.exit_success,
            "{tag}: {:?}",
            out.failure_codes
        );
        let parsed = parse_toml(&path);
        assert_eq!(
            parsed["meta"]["present_mode_effective"].as_str(),
            Some(resolved.as_str())
        );
        assert_eq!(parsed["meta"]["frame_rate_capped"].as_bool(), Some(false));
    }

    // 1b. AutoNoVsync 回退至 Fifo -> frame_rate_capped 失败。
    let fifo_path = dir.join("fifo_fallback.toml");
    let (_, fifo_out) = run_opts(
        mk_render_opts(ResolvedPresentMode::Fifo, fifo_path),
        DT_60,
        600,
    );
    assert!(!fifo_out.is_valid && !fifo_out.exit_success);
    assert!(
        fifo_out
            .failure_codes
            .contains(&"frame_rate_capped".to_owned())
    );

    // 1c. AutoNoVsync 无法确认（Unknown）-> fail-closed 判 present_mode_unconfirmed。
    let unknown_path = dir.join("unknown.toml");
    let (_, unknown_out) = run_opts(
        mk_render_opts(ResolvedPresentMode::Unknown, unknown_path),
        DT_60,
        600,
    );
    assert!(!unknown_out.is_valid && !unknown_out.exit_success);
    assert!(
        unknown_out
            .failure_codes
            .contains(&"present_mode_unconfirmed".to_owned())
    );

    // 2. 运行态 max_fps 限帧 -> frame_rate_capped 失败。
    let fps_path = dir.join("fps_cap.toml");
    let mut fps_opts = mk_render_opts(ResolvedPresentMode::Immediate, fps_path);
    fps_opts.config.max_fps_requested = MaxFps::from_option(Some(90));
    let (_, fps_out) = run_opts(fps_opts, DT_60, 600);
    assert!(!fps_out.is_valid && !fps_out.exit_success);
    assert!(
        fps_out
            .failure_codes
            .contains(&"frame_rate_capped".to_owned())
    );

    // 3. surface 重配置期间旧 Immediate 缓存必须失效并捕获 Fifo 回退。
    let reconfig_path = dir.join("reconfig_fifo.toml");
    let outcome_rc = Arc::new(Mutex::new(None));
    let mut rc_opts = mk_render_opts(ResolvedPresentMode::Immediate, reconfig_path);
    rc_opts.config.expected_resolution = Some((1920, 1080));
    rc_opts.config.warmup_min_frames = 5;
    let mut app_rc = build_headless_bench_app(rc_opts, Arc::clone(&outcome_rc));
    let mut reconfigured = false;
    for _ in 0..800 {
        let phase = app_rc.world().resource::<BenchRunner>().phase;
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::WarmupMeasure && !reconfigured {
            let new_key = {
                let mut q = app_rc
                    .world_mut()
                    .query_filtered::<(Entity, &mut Window), With<PrimaryWindow>>();
                let (entity, mut win) = q.single_mut(app_rc.world_mut()).unwrap();
                win.resolution = WindowResolution::new(1920, 1080).with_scale_factor_override(1.0);
                SurfacePresentModeKey::from_window(entity, &win)
            };
            let bridge = app_rc.world().resource::<SharedGpuAdapterDetails>().clone();
            assert_eq!(
                bridge.resolved_present_mode_for(Some(new_key)),
                ResolvedPresentMode::Unknown
            );
            assert_eq!(
                bridge.refresh_present_mode(new_key, true, || ResolvedPresentMode::Fifo),
                ResolvedPresentMode::Fifo
            );
            reconfigured = true;
        }
        step_dt(&mut app_rc, DT_60);
    }
    assert!(reconfigured);
    let rc_out = outcome_rc.lock().unwrap().take().unwrap();
    assert!(!rc_out.is_valid && !rc_out.exit_success);
    assert!(
        rc_out
            .failure_codes
            .contains(&"frame_rate_capped".to_owned())
    );
    assert!(
        !rc_out
            .failure_codes
            .contains(&"resolution_mismatch".to_owned())
    );
}

#[test]
fn mid_run_resolution_drift_moving_zero_batches_and_u64_max_seed_are_handled_honestly() {
    let dir = TempBenchDir::new("res_seed");

    // 1. 中段改分辨率再恢复 -> resolution_mismatch。
    let outcome = Arc::new(Mutex::new(None));
    let mut app = build_headless_bench_app(BenchHarnessOpts::default(), Arc::clone(&outcome));
    let (mut drifted, mut restored) = (false, false);
    for _ in 0..1_200 {
        let phase = app.world().resource::<BenchRunner>().phase;
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::MovingMeasure && !drifted {
            app.world_mut()
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(app.world_mut())
                .unwrap()
                .resolution = WindowResolution::new(800, 600).with_scale_factor_override(1.0);
            drifted = true;
        } else if drifted && !restored {
            app.world_mut()
                .query_filtered::<&mut Window, With<PrimaryWindow>>()
                .single_mut(app.world_mut())
                .unwrap()
                .resolution = WindowResolution::new(1280, 720).with_scale_factor_override(1.0);
            restored = true;
        }
        step_dt(&mut app, DT_60);
    }
    assert!(drifted && restored);
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(
        !out.is_valid
            && !out.exit_success
            && out
                .failure_codes
                .contains(&"resolution_mismatch".to_owned())
    );

    // 2. 移动阶段批次跌为 0 -> correctness_failure。
    let outcome2 = Arc::new(Mutex::new(None));
    let mut app2 = build_headless_bench_app(BenchHarnessOpts::default(), Arc::clone(&outcome2));
    let mut zeroed = false;
    for _ in 0..1_200 {
        let phase = app2.world().resource::<BenchRunner>().phase;
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::MovingMeasure && !zeroed {
            app2.world()
                .resource::<SharedRenderTelemetry>()
                .0
                .update_published_metrics(|m| m.main_opaque_batches = 0);
            zeroed = true;
        }
        step_dt(&mut app2, DT_60);
    }
    let out2 = outcome2.lock().unwrap().take().unwrap();
    assert!(
        !out2.is_valid
            && !out2.exit_success
            && out2
                .failure_codes
                .contains(&"correctness_failure".to_owned())
    );

    // 3. u64::MAX 种子与非默认起始朝向（yaw/pitch）TOML v3 往返解析且 AutoNoVsync 不伪装为 proven。
    let report_path = dir.join("u64_max_seed.toml");
    let mut opts3 = BenchHarnessOpts::default().with_report(report_path.clone());
    opts3.config.world_seed_requested = u64::MAX;
    opts3.config.start_yaw = -2.15;
    opts3.config.start_pitch = -0.37;
    let (_, out3) = run_opts(opts3, DT_60, 1_200);
    assert!(out3.is_valid, "{:?}", out3.failure_codes);
    let parsed = parse_toml(&report_path);
    assert_eq!(parsed["schema_version"].as_integer(), Some(3));
    assert_eq!(
        parsed["meta"]["seed_effective"].as_str(),
        Some("18446744073709551615")
    );
    assert_eq!(
        parsed["meta"]["seed_hex"].as_str(),
        Some("0xffffffffffffffff")
    );
    assert!((parsed["meta"]["start_yaw"].as_float().unwrap() - (-2.15)).abs() < 1e-4);
    assert!((parsed["meta"]["start_pitch"].as_float().unwrap() - (-0.37)).abs() < 1e-4);
    assert!(parsed["meta"].get("vsync_proven").is_none());
}

#[test]
fn single_strict_gate_rejects_shortened_steady_warmup_only_and_marks_max_throughput_non_acceptance()
{
    let dir = TempBenchDir::new("strict_gate_bypasses");

    // 1. 强行缩短 steady_secs=0.001（绕过 CLI）：single_strict 运行时下限必须判 insufficient_samples。
    let mut short_opts = BenchHarnessOpts {
        config: BenchConfig::for_stages("custom".to_owned(), vec![BenchStage::Steady], 4, None),
        ..Default::default()
    };
    short_opts.config.steady_secs = 0.001;
    short_opts.config.expected_resolution = Some((1280, 720));
    short_opts.config.write_artifacts = false;
    let (_, short_out) = run_opts(short_opts, DT_60, 200);
    assert!(!short_out.is_valid && !short_out.exit_success);
    assert!(
        short_out
            .failure_codes
            .contains(&"insufficient_samples".to_owned()),
        "shortened steady must fail with insufficient_samples: {:?}",
        short_out.failure_codes
    );

    // 2. 强行构造仅含 warmup 的配置（绕过 CLI）：运行时必须判 no_measured_stages 拒绝放行。
    let mut wu_opts = BenchHarnessOpts::fast_stages(vec![BenchStage::Warmup], 4, None, None);
    wu_opts.config.warmup_secs = 0.03;
    wu_opts.config.warmup_min_frames = 2;
    let (_, wu_out) = run_opts(wu_opts, DT_60, 200);
    assert!(!wu_out.is_valid && !wu_out.exit_success);
    assert!(
        wu_out
            .failure_codes
            .contains(&"no_measured_stages".to_owned()),
        "warmup-only must fail with no_measured_stages: {:?}",
        wu_out.failure_codes
    );

    // 3. max_throughput=true 时技术指标有效但 acceptance_eligible 必须为 false（供外层 runner 默认拦截）。
    let mt_path = dir.join("max_throughput.toml");
    let mut mt_opts = BenchHarnessOpts::fast_render(Some(mt_path.clone()));
    mt_opts.config.max_throughput = true;
    let (_, mt_out) = run_opts(mt_opts, DT_60, 400);
    assert!(mt_out.is_valid && mt_out.exit_success);
    let parsed = parse_toml(&mt_path);
    assert_eq!(parsed["meta"]["burst_load_budget"].as_bool(), Some(true));
    assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
    assert_eq!(
        parsed["validity"]["acceptance_eligible"].as_bool(),
        Some(false)
    );
}
