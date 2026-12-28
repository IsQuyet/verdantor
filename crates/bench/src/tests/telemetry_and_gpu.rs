use std::fs;
use std::time::Duration;

use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath, DiagnosticsStore};

use renderer::telemetry::MainCpuFrameTimer;

use super::super::*;
use super::harness::{
    BenchHarnessOpts, DT_60, TempBenchDir, build_headless_bench_app, parse_toml, run_until_done,
    step_dt,
};

#[derive(Resource)]
struct ExplicitMainTimerClockNs(u64);

fn ensure_explicit_main_timer(app: &mut App) -> u64 {
    if let Some(clock) = app.world().get_resource::<ExplicitMainTimerClockNs>() {
        return clock.0;
    }
    let mut schedules = app
        .world_mut()
        .remove_resource::<Schedules>()
        .expect("Schedules installed");
    schedules
        .remove_systems_in_set(
            First,
            mark_main_cpu_start,
            app.world_mut(),
            bevy::ecs::schedule::ScheduleCleanupPolicy::RemoveSystemsOnly,
        )
        .expect("detach mark_main_cpu_start");
    schedules
        .remove_systems_in_set(
            Update,
            mark_main_update_end,
            app.world_mut(),
            bevy::ecs::schedule::ScheduleCleanupPolicy::RemoveSystemsOnly,
        )
        .expect("detach mark_main_update_end");
    schedules
        .remove_systems_in_set(
            Last,
            record_main_cpu_end,
            app.world_mut(),
            bevy::ecs::schedule::ScheduleCleanupPolicy::RemoveSystemsOnly,
        )
        .expect("detach record_main_cpu_end");
    app.world_mut().insert_resource(schedules);
    let init_ns = 10_000_000_u64;
    app.insert_resource(ExplicitMainTimerClockNs(init_ns));
    init_ns
}

fn step_dt_explicit(app: &mut App, dt_ns: u64) {
    let prev_ns = ensure_explicit_main_timer(app);
    let now_ns = prev_ns.saturating_add(dt_ns);
    app.world_mut().resource_mut::<ExplicitMainTimerClockNs>().0 = now_ns;
    app.world_mut()
        .resource_mut::<MainCpuFrameTimer>()
        .begin_frame_at_ns(now_ns, 0);
    step_dt(app, dt_ns);
    let mut timer = app.world_mut().resource_mut::<MainCpuFrameTimer>();
    timer.mark_update_end_at_ns(now_ns.saturating_add(400_000));
    timer.end_frame_at_ns(now_ns.saturating_add(600_000), 0);
}

fn run_until_done_explicit(app: &mut App, dt_ns: u64, max_steps: usize) {
    for _ in 0..max_steps {
        if app.world().resource::<BenchRunner>().phase == BenchPhase::Done {
            break;
        }
        step_dt_explicit(app, dt_ns);
    }
}

#[test]
fn diag_spike_seq_aligns_with_frame_diagnostics_and_destination_waits_for_render_ack() {
    let dir = TempBenchDir::new("diag_align");
    let report_path = dir.join("diag_align.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::default().with_report(report_path.clone());
    opts.config.warmup_secs = 0.0;
    opts.config.warmup_min_frames = 65;
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    app.world_mut()
        .resource_mut::<BenchRunner>()
        .test_require_render_ack = true;

    let (mut injected_spike, mut waited_ack) = (false, false);
    for _ in 0..1_200 {
        let (phase, moving_samples) = {
            let r = app.world().resource::<BenchRunner>();
            (r.phase, r.moving_accum.sample_count)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::MovingMeasure && !injected_spike && moving_samples >= 65 {
            step_dt_explicit(&mut app, 65_000_000);
            injected_spike = true;
            continue;
        }
        if phase == BenchPhase::SettlingDestination && !waited_ack {
            waited_ack = true;
            let (len, inst, seq) = {
                let r = app.world().resource::<BenchRunner>();
                (
                    r.raw_samples.len(),
                    r.moving_accum.accum_installed,
                    r.dest_target_render_seq,
                )
            };
            app.world_mut()
                .resource_mut::<WorldSyncState>()
                .chunks_installed_total += 3;
            step_dt_explicit(&mut app, DT_60);
            step_dt_explicit(&mut app, DT_60);
            let r_wait = app.world().resource::<BenchRunner>();
            assert_eq!(r_wait.phase, BenchPhase::SettlingDestination);
            assert_eq!(
                (
                    r_wait.raw_samples.len(),
                    r_wait.moving_accum.accum_installed
                ),
                (len, inst)
            );
            app.world()
                .resource::<SharedRenderTelemetry>()
                .0
                .push_render_cpu_sample(seq, 4_200_000);
        }
        step_dt_explicit(&mut app, DT_60);
    }
    assert!(injected_spike && waited_ack);
    assert!(outcome.lock().unwrap().take().unwrap().is_valid);
    let parsed = parse_toml(&report_path);
    let severe = parsed["stages"]["straight"]["moving"]["severe_long_frames"]
        .as_array()
        .unwrap();
    assert_eq!(severe.len(), 1);
    assert!(severe[0].get("diag_spike_seq").is_some());

    // 渲染回签超等待上限 -> render_ack_timeout。
    let outcome_ack_to = Arc::new(Mutex::new(None));
    let mut opts_ack = BenchHarnessOpts::default();
    opts_ack.config.steady_secs = 0.05;
    opts_ack.config.timeout_secs = 30.0;
    let mut app_ack = build_headless_bench_app(opts_ack, Arc::clone(&outcome_ack_to));
    app_ack
        .world_mut()
        .resource_mut::<BenchRunner>()
        .test_require_render_ack = true;
    for _ in 0..800 {
        let phase = app_ack.world().resource::<BenchRunner>().phase;
        if phase == BenchPhase::Done {
            break;
        }
        step_dt(
            &mut app_ack,
            if phase == BenchPhase::SettlingDestination {
                5_100_000_000
            } else {
                DT_60
            },
        );
    }
    let out_ack = outcome_ack_to.lock().unwrap().take().unwrap();
    assert_eq!(out_ack.termination, TerminationStatus::ControlledTimeout);
    assert!(
        out_ack
            .failure_codes
            .contains(&"render_ack_timeout".to_owned())
    );

    // 终点回签时 main_opaque_batches 跌为 0 -> correctness_failure。
    let zero_path = dir.join("zero_ack.toml");
    let outcome_zero = Arc::new(Mutex::new(None));
    let mut opts_zero = BenchHarnessOpts::default().with_report(zero_path.clone());
    opts_zero.config.steady_secs = 0.05;
    let mut app_zero = build_headless_bench_app(opts_zero, Arc::clone(&outcome_zero));
    app_zero
        .world_mut()
        .resource_mut::<BenchRunner>()
        .test_require_render_ack = true;
    let mut pushed_zero = false;
    for _ in 0..800 {
        let phase = app_zero.world().resource::<BenchRunner>().phase;
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::SettlingDestination && !pushed_zero {
            pushed_zero = true;
            step_dt(&mut app_zero, DT_60);
            let seq = app_zero
                .world()
                .resource::<BenchRunner>()
                .dest_target_render_seq;
            let t = &app_zero.world().resource::<SharedRenderTelemetry>().0;
            t.update_published_metrics(|m| m.main_opaque_batches = 0);
            t.push_render_cpu_sample(seq, 3_500_000);
        }
        step_dt(&mut app_zero, DT_60);
    }
    let out_zero = outcome_zero.lock().unwrap().take().unwrap();
    assert!(!out_zero.is_valid && !out_zero.exit_success);
    assert!(
        out_zero
            .failure_codes
            .contains(&"correctness_failure".to_owned())
    );
    let parsed_zero = parse_toml(&zero_path);
    assert_eq!(
        parsed_zero["validity"]["render_batches_observed"].as_bool(),
        Some(false)
    );
}

#[test]
fn gpu_pass_metrics_isolate_warmup_steady_and_moving_stages() {
    let dir = TempBenchDir::new("gpu_pass_stages");
    let prof_path = dir.join("profiled.toml");
    let outcome_on = Arc::new(Mutex::new(None));
    let mut opts_on = BenchHarnessOpts::default().with_report(prof_path.clone());
    opts_on.config.steady_secs = 0.15;
    let mut app_on = build_headless_bench_app(opts_on, Arc::clone(&outcome_on));
    app_on
        .world_mut()
        .resource_mut::<BenchRunner>()
        .test_gpu_timing_enabled = Some(true);
    app_on.init_resource::<DiagnosticsStore>();
    app_on
        .world()
        .resource::<SharedRenderTelemetry>()
        .0
        .timestamp_query_supported
        .store(true, Ordering::Relaxed);

    let push_batch = |app: &mut App,
                      t: Instant,
                      source_tag: Option<u32>,
                      opaque: &[f64],
                      depth: &[f64],
                      shadow: &[f64],
                      ui: f64| {
        let mut store = app.world_mut().resource_mut::<DiagnosticsStore>();
        let upsert = |store: &mut DiagnosticsStore, path: &'static str, vals: &[f64]| {
            let dp = DiagnosticPath::new(path);
            if store.get(&dp).is_none() {
                store.add(Diagnostic::new(dp.clone()));
            }
            let d = store.get_mut(&dp).unwrap();
            for &v in vals {
                d.add_measurement(DiagnosticMeasurement { time: t, value: v });
            }
        };
        if let Some(tag) = source_tag {
            upsert(
                &mut store,
                renderer::telemetry::BENCH_GPU_PHASE_TAG_PATH,
                &[tag as f64],
            );
        }
        upsert(&mut store, "render/main_opaque_pass_3d/elapsed_gpu", opaque);
        upsert(&mut store, "render/early prepass/elapsed_gpu", depth);
        upsert(
            &mut store,
            "render/per_view_shadow_pass/elapsed_gpu",
            shadow,
        );
        upsert(&mut store, "render/ui/elapsed_gpu", &[ui]);
        upsert(&mut store, "render/auxiliary_views/elapsed_gpu", &[0.12]);
    };

    let warmup_tag = encode_bench_gpu_phase_tag(BenchStage::Warmup, SamplePhase::Warmup, 0);
    let steady_tag = encode_bench_gpu_phase_tag(BenchStage::Steady, SamplePhase::Steady, 0);
    let moving_lap1_tag = encode_bench_gpu_phase_tag(BenchStage::Straight, SamplePhase::Moving, 1);
    let moving_lap2_tag = encode_bench_gpu_phase_tag(BenchStage::Straight, SamplePhase::Moving, 2);

    let t_base = Instant::now();
    let mut warmup_injected = false;
    let mut steady_count = 0_usize;
    let mut moving_count = 0_usize;
    for step_idx in 0..900 {
        let phase = app_on.world().resource::<BenchRunner>().phase;
        if phase == BenchPhase::Done {
            break;
        }
        let t = t_base + Duration::from_millis((step_idx as u64 + 1) * 16);
        match phase {
            BenchPhase::WarmupMeasure if !warmup_injected => {
                assert_eq!(
                    app_on
                        .world()
                        .resource::<BenchRunner>()
                        .active_gpu_phase_tag(),
                    warmup_tag
                );
                warmup_injected = true;
                push_batch(
                    &mut app_on,
                    t,
                    Some(warmup_tag),
                    &[99.0],
                    &[20.0],
                    &[10.0],
                    5.0,
                );
            }
            BenchPhase::StableMeasure if steady_count < 8 => {
                assert_eq!(
                    app_on
                        .world()
                        .resource::<BenchRunner>()
                        .active_gpu_phase_tag(),
                    steady_tag
                );
                steady_count += 1;
                if steady_count <= 4 {
                    push_batch(
                        &mut app_on,
                        t,
                        Some(warmup_tag),
                        &[88.0],
                        &[18.0],
                        &[9.0],
                        4.0,
                    );
                } else if steady_count == 5 {
                    push_batch(&mut app_on, t, None, &[88.0], &[18.0], &[9.0], 4.0);
                } else {
                    let idx = steady_count - 5;
                    push_batch(
                        &mut app_on,
                        t,
                        Some(steady_tag),
                        &[2.0 + idx as f64 * 0.1],
                        &[0.5],
                        &[0.45, 0.15],
                        0.2,
                    );
                }
            }
            BenchPhase::MovingMeasure if moving_count < 8 => {
                moving_count += 1;
                if moving_count <= 4 {
                    push_batch(
                        &mut app_on,
                        t,
                        Some(steady_tag),
                        &[77.0],
                        &[15.0],
                        &[8.0],
                        3.0,
                    );
                } else if moving_count == 5 {
                    push_batch(
                        &mut app_on,
                        t,
                        Some(moving_lap2_tag),
                        &[77.0],
                        &[15.0],
                        &[8.0],
                        3.0,
                    );
                } else {
                    let idx = moving_count - 5;
                    push_batch(
                        &mut app_on,
                        t,
                        Some(moving_lap1_tag),
                        &[3.0 + idx as f64 * 0.2],
                        &[0.8],
                        &[0.50, 0.20],
                        0.25,
                    );
                }
            }
            _ => {}
        }
        step_dt(&mut app_on, DT_60);
    }

    let out_on = outcome_on.lock().unwrap().take().unwrap();
    assert!(out_on.is_valid && out_on.exit_success);
    let parsed_on = parse_toml(&prof_path);
    let wg = &parsed_on["stages"]["warmup"]["metrics"]["gpu_pass_ms"];
    assert!((wg["main_opaque_pass"]["p50_ms"].as_float().unwrap() - 99.0).abs() < 1e-6);

    let sg = &parsed_on["stages"]["steady"]["metrics"]["gpu_pass_ms"];
    assert_eq!(sg["available"].as_bool(), Some(true));
    assert_eq!(sg["discarded_transition_batches"].as_integer(), Some(5));
    assert_eq!(sg["main_opaque_pass"]["samples"].as_integer(), Some(3));
    assert!((sg["main_opaque_pass"]["p50_ms"].as_float().unwrap() - 2.2).abs() < 1e-6);

    let mg = &parsed_on["stages"]["straight"]["moving"]["gpu_pass_ms"];
    assert_eq!(mg["discarded_transition_batches"].as_integer(), Some(5));
    assert_eq!(mg["main_opaque_pass"]["samples"].as_integer(), Some(3));
    assert!((mg["main_opaque_pass"]["p50_ms"].as_float().unwrap() - 3.4).abs() < 1e-6);
}

#[test]
fn gpu_timing_feature_decouples_build_features_and_default_runner_state_from_tracy() {
    let identity = RunnerIdentity::from_process_env();
    let has_gpu_timing = identity.build_features.iter().any(|f| f == "gpu-timing");
    let has_profile_tracy = identity.build_features.iter().any(|f| f == "profile-tracy");
    const {
        assert!(
            !cfg!(feature = "profile-tracy") || cfg!(feature = "gpu-timing"),
            "profile-tracy must transitively enable gpu-timing"
        );
    }
    assert_eq!(has_gpu_timing, cfg!(feature = "gpu-timing"));
    assert_eq!(has_profile_tracy, cfg!(feature = "profile-tracy"));
    if has_profile_tracy {
        assert!(has_gpu_timing);
    }

    let dir = TempBenchDir::new("gpu_timing_default_cfg");
    let report_path = dir.join("default_cfg.toml");
    let mut opts = BenchHarnessOpts::default().with_report(report_path.clone());
    opts.config.steady_secs = 0.1;
    let outcome = Arc::new(Mutex::new(None));
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    assert_eq!(
        app.world()
            .resource::<BenchRunner>()
            .is_gpu_timing_enabled(),
        cfg!(feature = "gpu-timing")
    );
    run_until_done(&mut app, DT_60, 1_000);
    let parsed = parse_toml(&report_path);
    assert_eq!(
        parsed["stages"]["steady"]["metrics"]["gpu_pass_ms"]["available"].as_bool(),
        Some(false)
    );
    let expected_reason = if cfg!(feature = "gpu-timing") {
        "timestamp_query_unsupported"
    } else {
        "gpu_timing_feature_disabled"
    };
    assert_eq!(
        parsed["stages"]["steady"]["metrics"]["gpu_pass_ms"]["missing_reason"].as_str(),
        Some(expected_reason)
    );

    #[cfg(feature = "gpu-timing")]
    {
        use bevy::app::SubApp;

        let mut render_probe_app = App::new();
        render_probe_app.insert_sub_app(RenderApp, SubApp::new());
        render_probe_app.add_plugins(BenchPlugin {
            config: BenchConfig::for_suite(BenchSuite::Render, 0, None),
            content: ContentRegistry::builtin_core_arc(),
            outcome: Arc::new(Mutex::new(None)),
        });
        let render_app = render_probe_app
            .get_sub_app(RenderApp)
            .expect("RenderApp present");
        assert!(
            render_app
                .world()
                .contains_resource::<ExtractedBenchGpuPhaseTag>()
        );
    }
}

#[test]
fn render_batch_telemetry_epoch_and_frame_seq_gating_prevents_cross_stage_leakage() {
    let dir = TempBenchDir::new("render_batch_epoch_gating");
    let report_path = dir.join("epoch_gating.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::default().with_report(report_path.clone());
    opts.config.steady_secs = 0.15;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    // 模拟真实 RenderApp 激活状态（开启严格的 metrics_frame_seq 与 metrics_world_epoch 门禁）。
    app.world()
        .resource::<SharedGpuAdapterDetails>()
        .0
        .has_render_app
        .store(true, Ordering::Release);

    // 模拟流水线渲染线程 1 帧延迟回写：(last_frame_seq, last_world_epoch, last_batches)。
    let mut pipelined_last: Option<(u64, u64, usize)> = None;
    let mut warmup_spike_injected = false;

    for _ in 0..1_200 {
        let (stage, phase, sync_epoch) = {
            let r = app.world().resource::<BenchRunner>();
            let sync = app.world().resource::<WorldSyncState>();
            (r.current_stage(), r.phase, sync.world_epoch())
        };
        if phase == BenchPhase::Done {
            break;
        }

        // 本帧主世界执行前，RenderApp 刚完成“上一帧”的 collect_render_metrics 与 render_cpu 回签。
        if let Some((prev_seq, prev_epoch, prev_batches)) = pipelined_last {
            let t = &app.world().resource::<SharedRenderTelemetry>().0;
            t.update_published_metrics(|m| {
                m.main_opaque_batches = prev_batches;
                m.metrics_world_epoch = prev_epoch;
                m.metrics_frame_seq = prev_seq;
            });
            if prev_seq > 0 {
                t.push_render_cpu_sample(prev_seq, 2_000_000);
            }
        }

        // 在 Warmup 的测量帧注入 99 批次极端尖刺；由于 1 帧流水线延迟，该尖刺会在进入 Steady 的第一帧才出现在 telemetry 中。
        let current_batches =
            if stage == Some(BenchStage::Warmup) && phase == BenchPhase::WarmupMeasure {
                warmup_spike_injected = true;
                99
            } else {
                1
            };

        step_dt(&mut app, DT_60);

        let current_seq = app.world().resource::<BenchRunner>().current_frame_seq;
        pipelined_last = Some((current_seq, sync_epoch, current_batches));
    }

    assert!(warmup_spike_injected);
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let parsed = parse_toml(&report_path);
    assert_eq!(
        parsed["stages"]["warmup"]["metrics"]["main_opaque_batches_max"].as_integer(),
        Some(99),
        "warmup must observe its own 99-batch spike"
    );
    assert_eq!(
        parsed["stages"]["steady"]["metrics"]["main_opaque_batches_max"].as_integer(),
        Some(1),
        "steady must reject pipelined stale warmup 99-batch spike via metrics_frame_seq"
    );
    assert_eq!(
        parsed["stages"]["straight"]["moving"]["main_opaque_batches_max"].as_integer(),
        Some(1),
        "straight must reject stale previous-epoch batches via metrics_world_epoch"
    );
}

#[test]
fn delayed_render_telemetry_leaves_mismatched_steady_csv_batches_empty_instead_of_copying_warmup() {
    let dir = TempBenchDir::new("delayed_render_csv");
    let report_path = dir.join("delayed_csv.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::fast_render(Some(report_path));
    opts.config.warmup_secs = 0.05;
    opts.config.warmup_min_frames = 3;
    opts.config.steady_secs = 0.15;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    app.world()
        .resource::<SharedGpuAdapterDetails>()
        .0
        .has_render_app
        .store(true, Ordering::Release);

    // 构造一个 2 帧深度渲染管线延迟队列：当 Steady 首行（frame_seq = A）落盘时，
    // telemetry 中仍是 Warmup 末帧（frame_seq = A - 1，99/77 批次），随后恢复到严格对齐（frame_seq == A+k）。
    let mut pipelined_last: Option<(u64, u64, usize, usize)> = None;
    let mut delayed_first_steady_row = false;
    let mut held_steady_frame_seq: Option<u64> = None;

    for _ in 0..800 {
        let (stage, phase, sync_epoch) = {
            let r = app.world().resource::<BenchRunner>();
            let sync = app.world().resource::<WorldSyncState>();
            (r.current_stage(), r.phase, sync.world_epoch())
        };
        if phase == BenchPhase::Done {
            break;
        }

        // 在 Steady 首条测量帧（StableMeasure 第一帧）故意滞后 1 帧，不覆盖上一帧 Warmup 的 99/77 批次快照。
        let hold_render_update = stage == Some(BenchStage::Steady)
            && phase == BenchPhase::StableMeasure
            && !delayed_first_steady_row;
        if hold_render_update {
            delayed_first_steady_row = true;
            // 此时 runner.current_frame_seq 正好等于即将写入 Steady 首行的 diag_seq (= A)。
            held_steady_frame_seq = Some(app.world().resource::<BenchRunner>().current_frame_seq);
        } else if let Some((prev_seq, prev_epoch, prev_main, prev_shadow)) = pipelined_last {
            let t = &app.world().resource::<SharedRenderTelemetry>().0;
            t.update_published_metrics(|m| {
                m.main_opaque_batches = prev_main;
                m.shadow_batches = prev_shadow;
                m.metrics_world_epoch = prev_epoch;
                m.metrics_frame_seq = prev_seq;
            });
            if prev_seq > 0 {
                t.push_render_cpu_sample(prev_seq, 2_000_000);
            }
        }

        let (cur_main, cur_shadow) =
            if stage == Some(BenchStage::Warmup) && phase == BenchPhase::WarmupMeasure {
                (99, 77)
            } else {
                (1, 4)
            };

        step_dt(&mut app, DT_60);

        let current_seq = app.world().resource::<BenchRunner>().current_frame_seq;
        pipelined_last = Some((current_seq, sync_epoch, cur_main, cur_shadow));
    }

    assert!(delayed_first_steady_row);
    let held_seq = held_steady_frame_seq.expect("captured delayed steady frame_seq");
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
    let mut saw_empty_delayed_row = false;
    let mut saw_matched_steady_row = false;
    for line in csv_text.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols[0] == "steady" {
            let row_seq: u64 = cols[3].parse().unwrap();
            let main_col = cols[19];
            let shadow_col = cols[20];
            assert_ne!(
                main_col, "99",
                "steady CSV row must NEVER inherit warmup 99-batch spike: {line}"
            );
            assert_ne!(
                shadow_col, "77",
                "steady CSV row must NEVER inherit warmup 77-shadow-batch spike: {line}"
            );
            if row_seq == held_seq {
                assert!(
                    main_col.is_empty() && shadow_col.is_empty(),
                    "delayed steady row seq={row_seq} must leave main/shadow batches empty, got ({main_col:?}, {shadow_col:?})"
                );
                saw_empty_delayed_row = true;
            } else if main_col == "1" && shadow_col == "4" {
                saw_matched_steady_row = true;
            }
        }
    }
    assert!(
        saw_empty_delayed_row,
        "must observe empty batch columns on delayed steady row seq={held_seq}"
    );
    assert!(
        saw_matched_steady_row,
        "must observe matched (1, 4) batch columns once render telemetry catches up"
    );
}

#[test]
fn render_stage_timings_backfill_current_and_prev_frame_into_csv_and_severe_frames() {
    use renderer::world_sync::RenderCpuSample;

    let dir = TempBenchDir::new("render_stage_backfill");
    let report_path = dir.join("stage_backfill.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::fast_render(Some(report_path.clone()));
    opts.config.warmup_secs = 0.03;
    opts.config.warmup_min_frames = 2;
    opts.config.steady_secs = 0.14;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    assert!(
        app.world()
            .resource::<SharedRenderTelemetry>()
            .0
            .detailed_profiling_active()
    );
    assert!(
        app.world()
            .resource::<WorldSyncState>()
            .detailed_profiling()
    );

    let mut steady_ticks = 0_usize;
    let mut injected_stall_seq: Option<u64> = None;

    for _ in 0..800 {
        let (stage, phase, cur_seq, cur_epoch) = {
            let r = app.world().resource::<BenchRunner>();
            let sync = app.world().resource::<WorldSyncState>();
            (
                r.current_stage(),
                r.phase,
                r.current_frame_seq,
                sync.world_epoch(),
            )
        };
        if phase == BenchPhase::Done {
            break;
        }
        let dt = if stage == Some(BenchStage::Steady) && phase == BenchPhase::StableMeasure {
            steady_ticks += 1;
            if steady_ticks == 3 {
                // 在第 3 个 Steady 采样帧之前，为同纪元帧注入 42ms 渲染分段与 12 MiB 实测几何字节，
                // 同时为 stall_seq + 2 注入错误纪元样本以验证跨纪元严格隔离（缺测留空）。
                let stall_seq = cur_seq;
                injected_stall_seq = Some(stall_seq);
                let tel = &app.world().resource::<SharedRenderTelemetry>().0;
                tel.push_render_timing_sample(RenderCpuSample {
                    frame_seq: stall_seq,
                    world_epoch: Some(cur_epoch),
                    render_cpu_ns: 42_000_000,
                    mesh_alloc_ns: 15_000_000,
                    swapchain_acquire_ns: 3_000_000,
                    graph_encode_ns: 4_000_000,
                    graph_submit_ns: 2_000_000,
                    post_graph_tail_ns: 18_000_000,
                    gpu_geom_bytes: Some(12 * 1024 * 1024),
                    slab_count: 4,
                    slabs_bytes: 16 * 1024 * 1024,
                    displaced_keys: 12,
                    extracted_mesh_adds: 7,
                    extracted_mesh_removes: 3,
                    ..RenderCpuSample::default()
                });
                tel.push_render_timing_sample(RenderCpuSample {
                    frame_seq: stall_seq + 2,
                    world_epoch: Some(cur_epoch.wrapping_add(99)),
                    render_cpu_ns: 99_000_000,
                    gpu_geom_bytes: Some(999 * 1024 * 1024),
                    ..RenderCpuSample::default()
                });
                55_000_000
            } else {
                DT_60
            }
        } else {
            DT_60
        };
        step_dt(&mut app, dt);
    }

    let stall_seq = injected_stall_seq.expect("injected steady stall sample");
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
    let mut lines = csv_text.lines();
    let header: Vec<&str> = lines.next().expect("csv header").split(',').collect();
    let col_idx = |name: &str| {
        header
            .iter()
            .position(|&h| h == name)
            .unwrap_or_else(|| panic!("missing csv column {name}"))
    };
    assert!(
        !header.contains(&"wait_prev_render_ms") && !header.contains(&"render_present_ms"),
        "deprecated ambiguous column names must be replaced"
    );
    let idx_seq = col_idx("frame_seq");
    let idx_overlap = col_idx("prev_render_overlap_ms");
    let idx_geom = col_idx("gpu_geom_mib");
    let idx_geom_est = col_idx("gpu_geom_est_mib");
    let idx_rcpu = col_idx("render_cpu_ms");
    let idx_malloc = col_idx("render_mesh_alloc_ms");
    let idx_gsub = col_idx("render_graph_submit_ms");
    let idx_tail = col_idx("render_post_graph_tail_ms");
    let idx_disp = col_idx("render_displaced_keys");
    let idx_prev_rcpu = col_idx("prev_render_cpu_ms");
    let idx_prev_gsub = col_idx("prev_render_graph_submit_ms");
    let idx_prev_tail = col_idx("prev_render_post_graph_tail_ms");
    let idx_gpu_pass = col_idx("gpu_pass_ms");
    let idx_gpu_other = col_idx("gpu_other_ms");

    let mut matched_cur = false;
    let mut matched_next_prev = false;
    let mut verified_wrong_epoch_rejected = false;
    for line in lines {
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), header.len(), "csv row column count mismatch");
        let seq: u64 = cols[idx_seq].parse().unwrap();
        // 无头测试未实测 GPU 耗时，必须保留为空而非输出 0。
        assert!(
            cols[idx_gpu_pass].is_empty() && cols[idx_gpu_other].is_empty(),
            "unmeasured GPU columns must stay empty, got ({:?}, {:?})",
            cols[idx_gpu_pass],
            cols[idx_gpu_other]
        );
        assert!(
            !cols[idx_geom_est].is_empty(),
            "gpu_geom_est_mib must record main-world estimate separately"
        );
        if seq == stall_seq {
            assert_eq!(cols[idx_geom], "12.000");
            assert_eq!(cols[idx_rcpu], "42.0000");
            assert_eq!(cols[idx_malloc], "15.0000");
            assert_eq!(cols[idx_gsub], "2.0000");
            assert_eq!(cols[idx_tail], "18.0000");
            assert_eq!(cols[idx_disp], "12");
            let _ = cols[idx_overlap];
            matched_cur = true;
        }
        if seq == stall_seq + 1 {
            assert_eq!(cols[idx_prev_rcpu], "42.0000");
            assert_eq!(cols[idx_prev_gsub], "2.0000");
            assert_eq!(cols[idx_prev_tail], "18.0000");
            assert!(
                cols[idx_geom].is_empty(),
                "next frame without measured inventory must leave gpu_geom_mib empty (no 1-frame lag), got {:?}",
                cols[idx_geom]
            );
            matched_next_prev = true;
        }
        if seq == stall_seq + 2 {
            assert!(
                cols[idx_rcpu].is_empty() && cols[idx_geom].is_empty(),
                "wrong-epoch render sample must be rejected on seq={}, got ({:?}, {:?})",
                seq,
                cols[idx_rcpu],
                cols[idx_geom]
            );
            verified_wrong_epoch_rejected = true;
        }
    }
    assert!(
        matched_cur,
        "stall frame seq={stall_seq} must backfill render_* and gpu_geom_mib columns"
    );
    assert!(
        matched_next_prev,
        "next frame seq={} must backfill prev_render_* columns without lagging gpu_geom_mib",
        stall_seq + 1
    );
    assert!(
        verified_wrong_epoch_rejected,
        "wrong-epoch sample on seq={} must be rejected",
        stall_seq + 2
    );

    let parsed = parse_toml(&report_path);
    let severe = parsed["stages"]["steady"]["metrics"]["severe_long_frames"]
        .as_array()
        .expect("severe_long_frames array");
    let hit = severe
        .iter()
        .find(|f| f["frame_seq"].as_integer() == Some(stall_seq as i64))
        .expect("severe frame recorded for 55ms stall");
    assert!(
        hit.get("diag_first_interval_ms")
            .and_then(toml::Value::as_float)
            .is_some(),
        "severe_long_frames must expose First->First diag_first_interval_ms alongside Move->Move frame_ms"
    );
    assert!((hit["render_cpu_ms"].as_float().unwrap() - 42.0).abs() < 1e-3);
    assert!((hit["mesh_alloc_ms"].as_float().unwrap() - 15.0).abs() < 1e-3);
    assert!((hit["graph_submit_ms"].as_float().unwrap() - 2.0).abs() < 1e-3);
    assert!((hit["post_graph_tail_ms"].as_float().unwrap() - 18.0).abs() < 1e-3);
    assert_eq!(hit["displaced_keys"].as_integer(), Some(12));
    assert!(hit.get("wait_prev_render_ms").is_none());
    assert!(hit.get("present_ms").is_none());
}

#[test]
fn default_world_sync_leaves_detailed_profiling_disabled_until_bench_enables_it() {
    use bevy::app::SubApp;
    use bevy::render::renderer::RenderGraph;

    let mut app = App::new();
    app.insert_sub_app(RenderApp, SubApp::new());
    app.add_plugins(renderer::world_sync::WorldSyncPlugin {
        burst_load_budget: false,
        lod_max: 0,
        load_initial_world: false,
        storage: None,
        content: ContentRegistry::builtin_core_arc(),
    });

    {
        let render_app = app.get_sub_app(RenderApp).expect("RenderApp present");
        let schedules = render_app.world().resource::<Schedules>();
        assert!(
            schedules.get(RenderGraph).is_none(),
            "WorldSyncPlugin must not register detailed RenderGraph probe systems in default gameplay"
        );
    }

    assert!(
        !app.world()
            .resource::<SharedRenderTelemetry>()
            .0
            .detailed_profiling_active(),
        "default gameplay path must leave detailed render profiling disabled"
    );
    assert!(
        !app.world()
            .resource::<WorldSyncState>()
            .detailed_profiling(),
        "default gameplay path must leave detailed world_sync profiling disabled"
    );

    app.add_plugins(BenchPlugin {
        config: BenchConfig::for_suite(BenchSuite::Render, 0, None),
        content: ContentRegistry::builtin_core_arc(),
        outcome: Arc::new(Mutex::new(None)),
    });
    assert!(
        app.world()
            .resource::<SharedRenderTelemetry>()
            .0
            .detailed_profiling_active()
    );
    assert!(
        app.world()
            .resource::<WorldSyncState>()
            .detailed_profiling()
    );
    {
        let render_app = app.get_sub_app(RenderApp).expect("RenderApp present");
        let schedules = render_app.world().resource::<Schedules>();
        assert!(
            schedules.get(RenderGraph).is_some(),
            "BenchPlugin must register detailed RenderGraph probe systems"
        );
    }
}

#[test]
fn spike_warmup_excludes_cold_load_exit_frame_and_triggers_on_61st_focused_interval() {
    let dir = TempBenchDir::new("spike_warmup_61");
    let report_path = dir.join("spike_warmup_61.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts =
        BenchHarnessOpts::fast_stages(vec![BenchStage::Steady], 4, None, Some(report_path.clone()));
    opts.config.steady_secs = 10.0;
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));

    for _ in 0..16 {
        if app.world().resource::<BenchRunner>().phase != BenchPhase::ColdLoad {
            break;
        }
        step_dt_explicit(&mut app, DT_60);
    }
    assert_eq!(
        app.world().resource::<BenchRunner>().phase,
        BenchPhase::StableAnchor
    );
    assert_eq!(app.world().resource::<BenchRunner>().spike_active_frames, 0);

    // 切入 Anchor 首帧的已完成序号仍属于冷载末帧，绝不计为第 1 个有效聚焦间隔。
    step_dt_explicit(&mut app, 65_000_000);
    {
        let r = app.world().resource::<BenchRunner>();
        let cold_exit_seq = r.current_diag_seq;
        assert_eq!(r.phase, BenchPhase::StableMeasure);
        assert_eq!(r.spike_active_frames, 0);
        assert!(!r.spike_seqs.contains(&cold_exit_seq));
    }

    for _ in 0..59 {
        step_dt_explicit(&mut app, DT_60);
    }
    assert_eq!(
        app.world().resource::<BenchRunner>().spike_active_frames,
        59
    );

    // 第 60 个有效聚焦间隔（65ms）仍在预热窗内，不记录 diag_spike_seq。
    step_dt_explicit(&mut app, 65_000_000);
    let seq_60 = {
        let r = app.world().resource::<BenchRunner>();
        assert_eq!(r.spike_active_frames, 60);
        assert!(!r.spike_seqs.contains(&r.current_diag_seq));
        r.current_diag_seq
    };

    // 第 61 个有效聚焦间隔（65ms）起判定为尖刺并记录 diag_spike_seq。
    step_dt_explicit(&mut app, 65_000_000);
    let seq_61 = {
        let r = app.world().resource::<BenchRunner>();
        assert_eq!(r.spike_active_frames, 61);
        assert!(r.spike_seqs.contains(&r.current_diag_seq));
        r.current_diag_seq
    };

    app.world_mut()
        .resource_mut::<BenchRunner>()
        .config
        .steady_secs = 0.0;
    run_until_done_explicit(&mut app, DT_60, 64);

    let parsed = parse_toml(&report_path);
    let severe = parsed["stages"]["steady"]["metrics"]["severe_long_frames"]
        .as_array()
        .expect("severe_long_frames array");
    let hit_60 = severe
        .iter()
        .find(|f| f["frame_seq"].as_integer() == Some(seq_60 as i64))
        .expect("severe frame entry for 60th interval");
    let hit_61 = severe
        .iter()
        .find(|f| f["frame_seq"].as_integer() == Some(seq_61 as i64))
        .expect("severe frame entry for 61st interval");
    assert!(
        hit_60.get("diag_spike_seq").is_none(),
        "60th focused interval must stay inside warmup window: {hit_60:?}"
    );
    assert_eq!(
        hit_61.get("diag_spike_seq").and_then(|v| v.as_integer()),
        Some(seq_61 as i64)
    );
}

#[test]
fn unfocused_long_frame_and_refocus_boundary_do_not_record_diag_spike_seq() {
    let dir = TempBenchDir::new("spike_unfocused");
    let report_path = dir.join("spike_unfocused.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts =
        BenchHarnessOpts::fast_stages(vec![BenchStage::Steady], 4, None, Some(report_path.clone()));
    opts.config.steady_secs = 10.0;
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));

    for _ in 0..70 {
        step_dt_explicit(&mut app, DT_60);
    }
    assert!(app.world().resource::<BenchRunner>().spike_active_frames > 60);

    // 失焦 65ms 长帧：结束端失焦，重置计数且不记录 diag_spike_seq。
    app.world_mut()
        .query_filtered::<&mut Window, With<PrimaryWindow>>()
        .single_mut(app.world_mut())
        .expect("primary window")
        .focused = false;
    step_dt_explicit(&mut app, 65_000_000);
    let seq_unfocused = {
        let r = app.world().resource::<BenchRunner>();
        assert_eq!(r.spike_active_frames, 0);
        assert!(!r.spike_seqs.contains(&r.current_diag_seq));
        r.current_diag_seq
    };

    // 复焦边界 65ms 长帧：起始端仍属失焦帧，继续保持重置且不记录 diag_spike_seq。
    app.world_mut()
        .query_filtered::<&mut Window, With<PrimaryWindow>>()
        .single_mut(app.world_mut())
        .expect("primary window")
        .focused = true;
    step_dt_explicit(&mut app, 65_000_000);
    let seq_refocus = {
        let r = app.world().resource::<BenchRunner>();
        assert_eq!(r.spike_active_frames, 0);
        assert!(!r.spike_seqs.contains(&r.current_diag_seq));
        r.current_diag_seq
    };

    app.world_mut()
        .resource_mut::<BenchRunner>()
        .config
        .steady_secs = 0.0;
    run_until_done_explicit(&mut app, DT_60, 64);

    let parsed = parse_toml(&report_path);
    let severe = parsed["stages"]["steady"]["metrics"]["severe_long_frames"]
        .as_array()
        .expect("severe_long_frames array");
    let hit_unfocused = severe
        .iter()
        .find(|f| f["frame_seq"].as_integer() == Some(seq_unfocused as i64))
        .expect("severe frame entry for unfocused interval");
    let hit_refocus = severe
        .iter()
        .find(|f| f["frame_seq"].as_integer() == Some(seq_refocus as i64))
        .expect("severe frame entry for refocus boundary interval");
    assert!(
        hit_unfocused.get("diag_spike_seq").is_none(),
        "unfocused long frame must not record diag_spike_seq: {hit_unfocused:?}"
    );
    assert!(
        hit_refocus.get("diag_spike_seq").is_none(),
        "refocus boundary long frame must not record diag_spike_seq: {hit_refocus:?}"
    );
}
