use std::fs;
use std::path::PathBuf;

use voxel::LocalPos;
use world::BLOCK_AIR;

use super::super::*;
use super::harness::{
    BenchHarnessOpts, DT_60, StreamObserved, TempBenchDir, attach_real_streamer_sync,
    build_headless_bench_app, parse_toml, relax_test_duration_floors, run_until_done,
    seed_mock_probe_coverage, step_dt,
};

#[test]
fn warmup_is_statistically_isolated_from_steady_and_steady_reuses_warmup_world() {
    let dir = TempBenchDir::new("warmup_isolation");
    let report_path = dir.join("render_suite.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::fast_render(Some(report_path.clone()));
    opts.config.warmup_secs = 0.25;
    opts.config.warmup_min_frames = 5;
    opts.config.steady_secs = 0.25;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    let mut injected_warmup_hitch = false;
    let mut warmup_chunk_delta = false;
    let mut steady_chunk_delta = false;
    for _ in 0..1_000 {
        let phase = app.world().resource::<BenchRunner>().phase;
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::WarmupMeasure && !injected_warmup_hitch {
            injected_warmup_hitch = true;
            let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
            sync.chunks_installed_total += 7;
            sync.chunks_unloaded_total += 3;
            warmup_chunk_delta = true;
            // 注入 200ms 极端预热卡顿帧，绝不得污染 steady！
            step_dt(&mut app, 200_000_000);
            continue;
        }
        if phase == BenchPhase::StableMeasure && !steady_chunk_delta {
            let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
            sync.chunks_installed_total += 2;
            sync.chunks_unloaded_total += 1;
            steady_chunk_delta = true;
        }
        step_dt(&mut app, DT_60);
    }
    assert!(injected_warmup_hitch && warmup_chunk_delta && steady_chunk_delta);
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let parsed = parse_toml(&report_path);
    assert_eq!(parsed["schema_version"].as_integer(), Some(3));
    assert_eq!(parsed["suite"].as_str(), Some("render"));
    assert_eq!(
        parsed["quality_standard"].as_str(),
        Some(QUALITY_STANDARD_SINGLE_STRICT)
    );
    assert_eq!(parsed["meta"]["warmup_included"].as_bool(), Some(true));
    assert_eq!(
        parsed["meta"]["world_resets_performed"].as_integer(),
        Some(0)
    );

    // warmup 自身记录了 200ms 尖刺与 +7/+3 块变化。
    let w = &parsed["stages"]["warmup"];
    assert_eq!(w["isolated_from_measured_stages"].as_bool(), Some(true));
    assert_eq!(w["world_reset_before_stage"].as_bool(), Some(false));
    assert_eq!(
        w["cold_load_kind"].as_str(),
        Some("process_initial_cold_load")
    );
    assert!(
        w["metrics"]["frame_time_ms"]["max_ms"].as_float().unwrap() >= 199.0,
        "warmup must record its own 200ms hitch"
    );
    assert_eq!(w["metrics"]["chunks_installed"].as_integer(), Some(7));

    // steady 直接复用 warmup 就绪世界且帧时与计数完全免疫 warmup 200ms 尖刺。
    let s = &parsed["stages"]["steady"];
    assert_eq!(s["world_reset_before_stage"].as_bool(), Some(false));
    assert_eq!(s["cold_load_kind"].as_str(), Some("reused_from_warmup"));
    assert!(s.get("in_process_cold_load").is_none());
    assert!(
        s["metrics"]["frame_time_ms"]["max_ms"].as_float().unwrap() < 25.0,
        "steady must be strictly isolated from warmup 200ms hitch"
    );
    assert_eq!(s["metrics"]["chunks_installed"].as_integer(), Some(2));
    assert_eq!(s["metrics"]["chunks_unloaded"].as_integer(), Some(1));
    assert!(parsed["stages"].get("straight").is_none());

    // CSV 第一列准确区分 stage=warmup 与 stage=steady。
    let csv = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
    let mut warmup_rows = 0_usize;
    let mut steady_rows = 0_usize;
    for line in csv.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        let dt: f64 = cols[6].parse().unwrap();
        match cols[0] {
            "warmup" => warmup_rows += 1,
            "steady" => {
                assert!(dt < 25.0, "steady CSV row must not contain warmup hitch");
                steady_rows += 1;
            }
            other => panic!("unexpected stage in render suite CSV: {other}"),
        }
    }
    assert!(warmup_rows >= 5 && steady_rows >= 10);
}

#[test]
fn moving_stages_are_decoupled_from_steady_and_reset_world_with_honest_annotations() {
    let dir = TempBenchDir::new("streaming_suite");
    let report_path = dir.join("streaming.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_suite(BenchSuite::Streaming, 4, None),
        ..Default::default()
    };
    opts.config.warmup_secs = 0.05;
    opts.config.warmup_min_frames = 3;
    relax_test_duration_floors(&mut opts.config);
    opts.config.min_moving_samples = 20;
    opts.config.expected_resolution = Some((1280, 720));
    opts = opts.with_report(report_path.clone());
    let view_cfg = opts.config.view_config;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    for _ in 0..6_000 {
        let (phase, catch_anchor) = {
            let r = app.world().resource::<BenchRunner>();
            (r.phase, r.probe.catch_up_anchor_pos_m)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::CatchUpMeasure
            && let Some(anchor) = catch_anchor
        {
            seed_mock_probe_coverage(&mut app, anchor, view_cfg);
        }
        step_dt(&mut app, DT_60);
    }

    let out = outcome.lock().unwrap().take().unwrap();
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);
    let parsed = parse_toml(&report_path);
    assert_eq!(parsed["suite"].as_str(), Some("streaming"));
    // streaming 套件跳过 steady，零 10s 站立浪费。
    assert!(parsed["stages"].get("steady").is_none());
    assert!(parsed["stages"].get("warmup").is_some());
    assert!(parsed["stages"].get("straight").is_some());
    assert!(parsed["stages"].get("turnaround").is_some());
    assert!(parsed["stages"].get("root_jitter").is_some());
    assert!(parsed["stages"].get("explore").is_some());

    // warmup -> straight -> turnaround -> root_jitter -> explore 共发生 4 次进程内重置。
    assert_eq!(
        parsed["meta"]["world_resets_performed"].as_integer(),
        Some(4)
    );
    assert_eq!(
        parsed["meta"]["single_process_multi_stage"].as_bool(),
        Some(true)
    );
    assert_eq!(
        parsed["meta"]["in_process_cold_load_scope"].as_str(),
        Some(IN_PROCESS_COLD_LOAD_SCOPE)
    );
    assert_eq!(
        parsed["meta"]["in_process_persist_reopen_scope"].as_str(),
        Some(IN_PROCESS_PERSIST_REOPEN_SCOPE)
    );
    for name in ["straight", "turnaround", "root_jitter", "explore"] {
        let st = &parsed["stages"][name];
        assert_eq!(st["world_reset_before_stage"].as_bool(), Some(true));
        assert_eq!(
            st["cold_load_kind"].as_str(),
            Some("in_process_engine_reset_cold_load")
        );
        assert_eq!(
            st["cold_load_scope_note"].as_str(),
            Some(IN_PROCESS_COLD_LOAD_NOTE)
        );
        assert!(st.get("in_process_cold_load").is_some());
    }
}

#[test]
fn inter_stage_reset_wipes_edits_and_caches_and_integrates_real_edit_and_persist_stages() {
    let dir = TempBenchDir::new("real_edit_persist_isolation");
    let report_path = dir.join("edit_steady_persist.toml");
    let outcome = Arc::new(Mutex::new(None));
    let opts = BenchHarnessOpts::real_streamer_stages(
        vec![
            BenchStage::Warmup,
            BenchStage::Edit,
            BenchStage::Steady,
            BenchStage::Persist,
        ],
        report_path.clone(),
    );

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    attach_real_streamer_sync(&mut app, 1);

    let mut edit_world_epoch = None;
    let mut steady_world_epoch = None;
    let mut verified_edit_did_not_leak_to_steady = false;
    let mut edited_brick_voxel: Option<[i64; 3]> = None;
    let mut observed_persist_temp_dir: Option<PathBuf> = None;

    for _ in 0..2_000 {
        let (stage, phase) = {
            let r = app.world().resource::<BenchRunner>();
            (r.current_stage(), r.phase)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if stage == Some(BenchStage::Persist) && observed_persist_temp_dir.is_none() {
            let r = app.world().resource::<BenchRunner>();
            if let Some(dir) = r.persist_exec.temp_dir.as_ref() {
                let path = dir.path().to_path_buf();
                assert!(
                    path.exists(),
                    "persist 阶段运行期间隔离临时存档目录必须真实存在于磁盘"
                );
                observed_persist_temp_dir = Some(path);
            }
        }
        if stage == Some(BenchStage::Edit)
            && phase == BenchPhase::EditWaitFinish
            && edited_brick_voxel.is_none()
        {
            let r = app.world().resource::<BenchRunner>();
            edit_world_epoch = Some(app.world().resource::<WorldSyncState>().world_epoch());
            // 记录 edit 阶段第一块放下的砖块体素坐标。
            edited_brick_voxel = r.edit_exec.block_ops.first().map(|(v, _)| *v);
        }
        if stage == Some(BenchStage::Steady)
            && phase == BenchPhase::StableMeasure
            && !verified_edit_did_not_leak_to_steady
        {
            let sync = app.world().resource::<WorldSyncState>();
            steady_world_epoch = Some(sync.world_epoch());
            assert_eq!(
                sync.gpu_lru_len(),
                0,
                "跨阶段重置后 GPU LRU 必须为空，不得携带上一阶段缓存"
            );
            // 核实 edit 阶段放置的硬砖块在 steady 的全新世界里完全不存在（零状态泄漏）。
            let vox = edited_brick_voxel.expect("edit stage recorded brick voxel");
            let cc = ChunkCoord::from_world_voxel(vox[0], vox[1], vox[2]);
            let lp = LocalPos::from_world_voxel(vox[0], vox[1], vox[2]);
            let host = app.world().non_send::<StreamerHost>();
            let chunk = host
                .streamer
                .as_ref()
                .unwrap()
                .chunk(cc)
                .expect("steady fresh world chunk loaded");
            assert_eq!(
                chunk.get(lp.index()).block,
                BLOCK_AIR,
                "edit 阶段放置的硬砖块绝不得泄漏到后续 steady 阶段"
            );
            verified_edit_did_not_leak_to_steady = true;
        }
        step_dt(&mut app, DT_60);
    }

    assert!(verified_edit_did_not_leak_to_steady);
    assert!(steady_world_epoch.unwrap() > edit_world_epoch.unwrap());
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(
        out.is_valid && out.exit_success,
        "real edit+steady+persist failed: {:?}",
        out.failure_codes
    );

    let parsed = parse_toml(&report_path);
    assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
    assert_eq!(
        parsed["validity"]["acceptance_eligible"].as_bool(),
        Some(true)
    );
    assert_eq!(
        parsed["validity"]["all_stages_completed"].as_bool(),
        Some(true)
    );
    assert_eq!(
        parsed["meta"]["world_resets_performed"].as_integer(),
        Some(3)
    );

    // 核实 edit 阶段结构化报告。
    let ed = &parsed["stages"]["edit"];
    assert_eq!(ed["integrity_passed"].as_bool(), Some(true));
    assert_eq!(ed["world_reset_before_stage"].as_bool(), Some(true));
    assert_eq!(
        ed["block_ops_count"].as_integer(),
        Some(EDIT_EXPECTED_BLOCK_OPS as i64)
    );
    assert_eq!(
        ed["sculpt_ops_count"].as_integer(),
        Some(EDIT_EXPECTED_SCULPT_OPS as i64)
    );
    assert!(
        ed["block_edits"]["cpu_edit_ms"]["p50_ms"]
            .as_float()
            .is_some()
    );
    assert!(
        ed["sculpt_edits"]["cpu_edit_ms"]["p50_ms"]
            .as_float()
            .is_some()
    );

    // 核实 steady 在 edit 之后同样执行了强制重置（不能复用被编辑污染的世界）。
    let st = &parsed["stages"]["steady"];
    assert_eq!(st["world_reset_before_stage"].as_bool(), Some(true));
    assert_eq!(
        st["cold_load_kind"].as_str(),
        Some("in_process_engine_reset_cold_load")
    );

    // 核实 persist 阶段结构化报告与诚实页缓存标注。
    let pe = &parsed["stages"]["persist"];
    assert_eq!(pe["integrity_passed"].as_bool(), Some(true));
    assert_eq!(pe["world_reset_before_stage"].as_bool(), Some(true));
    assert_eq!(
        pe["reopen_io_scope"].as_str(),
        Some(IN_PROCESS_PERSIST_REOPEN_SCOPE)
    );
    assert_eq!(
        pe["reopen_io_note"].as_str(),
        Some(IN_PROCESS_PERSIST_REOPEN_NOTE)
    );
    assert!(pe["flush_close_ms"].as_float().unwrap() >= 0.0);
    assert!(pe["reopen_ms"].as_float().unwrap() >= 0.0);
    assert!(pe["reboot_reload_ms"].as_float().unwrap() >= 0.0);
    assert!(pe["evict_384m_reload_ms"].as_float().unwrap() >= 0.0);
    assert!(pe["saved_chunks"].as_integer().unwrap() > 0);
    assert!(pe["db_bytes"].as_integer().unwrap() > 0);
    assert_eq!(pe["cold_l1_overlay_verified"].as_bool(), Some(true));
    assert!(pe["bricks_verified"].as_integer().unwrap() >= 8);
    assert_eq!(pe["brick_rays_verified"].as_integer(), Some(3));
    assert!(pe["sculpt_voxels_verified"].as_integer().unwrap() > 0);
    assert!(
        app.world()
            .resource::<BenchRunner>()
            .persist_exec
            .temp_dir
            .is_none()
    );
    let persist_dir_path =
        observed_persist_temp_dir.expect("must have observed persist temp dir during run");
    assert!(
        !persist_dir_path.exists(),
        "persist 阶段收口后隔离临时存档目录必须已在磁盘彻底删除: {}",
        persist_dir_path.display()
    );
}

#[test]
fn equivalent_stepping_across_60_225_240_300_fps_and_1s_stall_isolates_phases_and_matches_csv() {
    let dir = TempBenchDir::new("fps_equiv");

    for fps in [60_u64, 225, 240, 300] {
        let dt_ns = 1_000_000_000 / fps;
        let report_path = dir.join(&format!("bench_{fps}fps.toml"));
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default().with_report(report_path.clone());
        opts.config.steady_secs = 2.0;
        opts.config.min_moving_samples = 100;

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let (mut inj_w, mut inj_s, mut inj_m) = (false, false, false);
        for _ in 0..4_000 {
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            if phase == BenchPhase::WarmupMeasure && !inj_w {
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 5;
                sync.chunks_unloaded_total += 2;
                inj_w = true;
            } else if phase == BenchPhase::StableMeasure && !inj_s {
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 3;
                sync.chunks_unloaded_total += 1;
                inj_s = true;
            } else if phase == BenchPhase::MovingMeasure && !inj_m {
                let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
                sync.chunks_installed_total += 17;
                sync.chunks_unloaded_total += 9;
                inj_m = true;
            }
            step_dt(&mut app, dt_ns);
        }

        let out = outcome.lock().unwrap().take().unwrap();
        assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);
        let parsed = parse_toml(&report_path);
        assert_eq!(parsed["validity"]["is_valid"].as_bool(), Some(true));
        assert_eq!(
            parsed["stages"]["steady"]["metrics"]["chunks_installed"].as_integer(),
            Some(3)
        );
        assert_eq!(
            parsed["stages"]["steady"]["metrics"]["chunks_unloaded"].as_integer(),
            Some(1)
        );
        assert_eq!(
            parsed["stages"]["straight"]["moving"]["chunks_installed"].as_integer(),
            Some(17)
        );
        assert_eq!(
            parsed["stages"]["straight"]["moving"]["chunks_unloaded"].as_integer(),
            Some(9)
        );
        assert_eq!(
            parsed["stages"]["straight"]["moving"]["route"]["laps_completed"].as_integer(),
            Some(1)
        );
        let lap_dist = parsed["stages"]["straight"]["moving"]["route"]["actual_lap_distance_m"]
            .as_float()
            .unwrap();
        assert!((128.0..129.0).contains(&lap_dist));

        let mpose = parsed["stages"]["straight"]["moving_start_pose"]
            .as_array()
            .unwrap();
        assert!(
            (mpose[0].as_float().unwrap() - f64::from(CameraState::DEFAULT_SPAWN_POS[0])).abs()
                < 1e-4
        );

        let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
        let (mut steady_csv, mut moving_csv) = (Vec::new(), Vec::new());
        for line in csv_text.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            let dt: f64 = cols[6].parse().unwrap();
            match (cols[0], cols[1]) {
                ("warmup", "warmup") => {}
                ("steady", "steady") => steady_csv.push(dt),
                ("straight", "moving") => moving_csv.push(dt),
                (s, p) => panic!("unexpected csv stage/phase: {s}/{p}"),
            }
        }
        let s_sum = summarize(&steady_csv).unwrap();
        let m_sum = summarize(&moving_csv).unwrap();
        assert!(
            (parsed["stages"]["steady"]["metrics"]["wall_ms"]
                .as_float()
                .unwrap()
                - steady_csv.iter().sum::<f64>())
            .abs()
                < 1e-3
        );
        assert!(
            (parsed["stages"]["straight"]["moving"]["wall_ms"]
                .as_float()
                .unwrap()
                - moving_csv.iter().sum::<f64>())
            .abs()
                < 1e-3
        );
        assert!(
            (parsed["stages"]["steady"]["metrics"]["frame_time_ms"]["p99_ms"]
                .as_float()
                .unwrap()
                - s_sum.p99_ms)
                .abs()
                < 1e-4
        );
        assert!(
            (parsed["stages"]["straight"]["moving"]["frame_time_ms"]["p99_ms"]
                .as_float()
                .unwrap()
                - m_sum.p99_ms)
                .abs()
                < 1e-4
        );
    }

    // 终点前（100m 处）注入 1.0 秒停顿：48 m/s * 1.0s = +48m -> 148m (overshoot ~20m)。
    let stall_report = dir.join("bench_1s_stall.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::default().with_report(stall_report.clone());
    opts.config.steady_secs = 0.5;
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    let mut stalled = false;
    for _ in 0..1_200 {
        let (phase, dist) = {
            let r = app.world().resource::<BenchRunner>();
            (r.phase, r.mv.lap_distance_m)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::MovingMeasure && !stalled && dist >= 100.0 {
            stalled = true;
            step_dt(&mut app, 1_000_000_000);
        } else {
            step_dt(&mut app, DT_60);
        }
    }
    assert!(stalled);
    assert!(outcome.lock().unwrap().take().unwrap().is_valid);
    let parsed = parse_toml(&stall_report);
    assert!(
        parsed["stages"]["straight"]["moving"]["route"]["actual_lap_distance_m"]
            .as_float()
            .unwrap()
            >= 147.9
    );
    assert!(
        parsed["stages"]["straight"]["moving"]["route"]["last_lap_overshoot_m"]
            .as_float()
            .unwrap()
            >= 19.9
    );
    assert_eq!(
        parsed["stages"]["straight"]["moving"]["severe_long_frames"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let last_settling = app
        .world()
        .resource::<StreamObserved>()
        .samples
        .iter()
        .rev()
        .find(|(_, p, _, _)| *p == BenchPhase::SettlingDestination)
        .expect("settling stream sample");
    assert!(last_settling.2 >= 147.9 && last_settling.3 == 0);
}

#[test]
fn cross_boundary_intra_frame_stalls_and_timeout_settle_cleanly_without_leakage() {
    #[derive(Resource, Default)]
    struct BoundaryInjectState {
        inject_warmup_end: bool,
        inject_steady_end: bool,
        inject_dest_stall: bool,
        stream_install_on_dest: bool,
        inject_moving_timeout: bool,
        stream_before_timeout_done: bool,
    }

    fn inject_post_move(mut state: ResMut<BoundaryInjectState>, mut runner: ResMut<BenchRunner>) {
        if !state.inject_warmup_end && runner.warmup_closed_this_frame {
            runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + 1_000_000_000);
            state.inject_warmup_end = true;
        }
        if !state.inject_steady_end && runner.steady_closed_this_frame {
            runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + 1_000_000_000);
            state.inject_steady_end = true;
        }
        if state.inject_dest_stall && runner.phase == BenchPhase::SettlingDestination {
            state.stream_install_on_dest = true;
        }
        if state.inject_moving_timeout
            && runner.phase == BenchPhase::MovingMeasure
            && runner.mv.lap_distance_m >= 80.0
        {
            runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + 2_000_000_000);
            state.inject_moving_timeout = false;
        }
    }

    fn simulate_stream(
        mut state: ResMut<BoundaryInjectState>,
        runner: Res<BenchRunner>,
        mut sync: ResMut<WorldSyncState>,
    ) {
        if state.inject_dest_stall
            && runner.phase == BenchPhase::SettlingDestination
            && !state.stream_install_on_dest
        {
            sync.chunks_installed_total += 2;
            sync.chunks_unloaded_total += 1;
        }
        if state.inject_moving_timeout
            && runner.phase == BenchPhase::MovingMeasure
            && runner.mv.lap_distance_m >= 80.0
            && !state.stream_before_timeout_done
        {
            sync.chunks_installed_total += 4;
            sync.chunks_unloaded_total += 2;
            state.stream_before_timeout_done = true;
        }
    }

    let dir = TempBenchDir::new("boundary_clean");
    let report_path = dir.join("boundary.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::default().with_report(report_path.clone());
    opts.config.steady_secs = 0.1;
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    app.init_resource::<BoundaryInjectState>().add_systems(
        Update,
        (
            simulate_stream.in_set(ClientStep::Stream),
            inject_post_move.in_set(ClientStep::Edit),
        ),
    );

    for _ in 0..1_200 {
        let (phase, dist) = {
            let r = app.world().resource::<BenchRunner>();
            (r.phase, r.mv.lap_distance_m)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::MovingMeasure
            && dist >= 100.0
            && !app
                .world()
                .resource::<BoundaryInjectState>()
                .inject_dest_stall
        {
            app.world_mut()
                .resource_mut::<BoundaryInjectState>()
                .inject_dest_stall = true;
            step_dt(&mut app, 1_000_000_000);
        } else {
            step_dt(&mut app, DT_60);
        }
    }

    let state = app.world().resource::<BoundaryInjectState>();
    assert!(
        state.inject_warmup_end
            && state.inject_steady_end
            && state.inject_dest_stall
            && state.stream_install_on_dest
    );
    assert!(outcome.lock().unwrap().take().unwrap().is_valid);
    let r = app.world().resource::<BenchRunner>();
    assert!(
        r.raw_samples
            .iter()
            .filter(|s| s.stage == BenchStage::Steady)
            .all(|s| s.dt_ms < 50.0)
    );
    let first_moving = r
        .raw_samples
        .iter()
        .find(|s| s.stage == BenchStage::Straight)
        .unwrap();
    assert!(first_moving.dt_ms < 50.0 && first_moving.lap_distance_m < 2.0);
    let last_moving = r
        .raw_samples
        .iter()
        .rfind(|s| s.stage == BenchStage::Straight)
        .unwrap();
    assert!(last_moving.dt_ms >= 1000.0);
    let parsed = parse_toml(&report_path);
    assert!(
        parsed["stages"]["straight"]["moving"]
            .get("tail_partial_ms")
            .is_none()
    );

    // 帧内触发受控超时：残余时长进 tail_partial_ms，绝不生成重复 frame_seq 或被 Stream 后增污染。
    let outcome_to = Arc::new(Mutex::new(None));
    let to_path = dir.join("boundary_timeout.toml");
    let mut opts_to = BenchHarnessOpts::default().with_report(to_path.clone());
    opts_to.config.steady_secs = 0.05;
    opts_to.config.timeout_secs = 2.5;
    let mut app_to = build_headless_bench_app(opts_to, Arc::clone(&outcome_to));
    app_to
        .insert_resource(BoundaryInjectState {
            inject_warmup_end: true,
            inject_steady_end: true,
            inject_moving_timeout: true,
            ..Default::default()
        })
        .add_systems(
            Update,
            (
                simulate_stream.in_set(ClientStep::Stream),
                inject_post_move.in_set(ClientStep::Edit),
            ),
        );
    run_until_done(&mut app_to, DT_60, 500);
    assert_eq!(
        outcome_to.lock().unwrap().take().unwrap().termination,
        TerminationStatus::ControlledTimeout
    );
    let r_to = app_to.world().resource::<BenchRunner>();
    assert!(
        r_to.raw_samples
            .iter()
            .filter(|s| s.stage == BenchStage::Straight)
            .all(|s| s.dt_ms < 50.0)
    );
    assert!(
        r_to.moving_accum
            .tail_partial_ms
            .is_some_and(|t| t >= 1999.0)
    );
    assert!(
        r_to.raw_samples
            .windows(2)
            .all(|w| w[1].frame_seq > w[0].frame_seq)
    );
    let parsed_to = parse_toml(&to_path);
    assert!(
        !parsed_to["stages"]["straight"]["moving"]["route"]["completed_route"]
            .as_bool()
            .unwrap()
    );
    assert!(
        parsed_to["stages"]["straight"]["moving"]["tail_partial_ms"]
            .as_float()
            .unwrap()
            >= 1999.0
    );
    assert_eq!(
        parsed_to["validity"]["all_stages_completed"].as_bool(),
        Some(false)
    );
}

#[test]
fn persist_stage_b_blocking_clock_does_not_leak_into_next_stage_cold_load_and_enforces_timeout() {
    let dir = TempBenchDir::new("persist_clock_and_despawn");

    // 1. persist -> steady 跨阶段衔接：
    //    - 无同帧重复 despawn；
    //    - Stage B 阻塞时间准确计入 persist.wall_ms（>= Stage B 各子段之和），不泄漏到 steady.in_process_cold_load.wall_ms。
    let report_path = dir.join("persist_then_steady.toml");
    let outcome = Arc::new(Mutex::new(None));
    let opts = BenchHarnessOpts::real_streamer_stages(
        vec![BenchStage::Persist, BenchStage::Steady],
        report_path.clone(),
    );
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    attach_real_streamer_sync(&mut app, 1);

    run_until_done(&mut app, DT_60, 2_000);
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(
        out.is_valid && out.exit_success,
        "persist -> steady must succeed cleanly: {:?}",
        out.failure_codes
    );
    let parsed = parse_toml(&report_path);
    let pe = &parsed["stages"]["persist"];
    let stage_b_sum = pe["flush_close_ms"].as_float().unwrap()
        + pe["reopen_ms"].as_float().unwrap()
        + pe["reboot_reload_ms"].as_float().unwrap()
        + pe["evict_384m_reload_ms"].as_float().unwrap();
    let persist_wall = pe["wall_ms"].as_float().unwrap();
    assert!(
        persist_wall + 1.0 >= stage_b_sum,
        "persist.wall_ms ({persist_wall:.2}) must include blocking Stage B ({stage_b_sum:.2})"
    );
    let steady_cold_wall = parsed["stages"]["steady"]["in_process_cold_load"]["wall_ms"]
        .as_float()
        .unwrap();
    // steady 在无头 3 帧 settle 下 cold_load 应为 ~50ms（3 * 16.67ms），绝不应吸收 persist Stage B 的阻塞时长。
    assert!(
        steady_cold_wall < 120.0,
        "steady in_process_cold_load.wall_ms ({steady_cold_wall:.2}) leaked persist Stage B blocking time ({stage_b_sum:.2})"
    );

    // 2. persist Stage B 阻塞后超出 timeout_secs 时，必须立即在切换前触发 controlled_timeout（不继续启动 steady）。
    let to_path = dir.join("persist_post_stage_b_timeout.toml");
    let outcome_to = Arc::new(Mutex::new(None));
    let opts_to = BenchHarnessOpts::real_streamer_stages(
        vec![BenchStage::Persist, BenchStage::Steady],
        to_path.clone(),
    );
    let mut app_to = build_headless_bench_app(opts_to, Arc::clone(&outcome_to));
    attach_real_streamer_sync(&mut app_to, 1);

    let mut tightened_timeout = false;
    for _ in 0..2_000 {
        let (phase, cooldown, pending_none, clock_ns) = {
            let r = app_to.world().resource::<BenchRunner>();
            (
                r.phase,
                r.persist_exec.cooldown_left,
                r.persist_exec.pending.is_none(),
                r.test_clock_ns.unwrap_or(0),
            )
        };
        if phase == BenchPhase::Done {
            break;
        }
        if phase == BenchPhase::PersistWaitFinish
            && cooldown <= 1
            && pending_none
            && !tightened_timeout
        {
            // 把总超时收紧到比当前虚拟时钟高 20ms：进入收口帧时尚未超时，但真实 Stage B 阻塞后必然超时。
            let mut r = app_to.world_mut().resource_mut::<BenchRunner>();
            r.config.timeout_secs = (clock_ns as f64 / 1_000_000_000.0) + 0.020;
            tightened_timeout = true;
        }
        step_dt(&mut app_to, DT_60);
    }
    assert!(tightened_timeout);
    let out_to = outcome_to.lock().unwrap().take().unwrap();
    assert_eq!(out_to.termination, TerminationStatus::ControlledTimeout);
    assert!(
        out_to
            .failure_codes
            .contains(&"controlled_timeout".to_owned())
    );
    let parsed_to = parse_toml(&to_path);
    assert!(parsed_to["stages"].get("steady").is_none());
}

#[test]
fn stage_init_failure_aborts_immediately_without_stale_phase_contamination() {
    let dir = TempBenchDir::new("stage_init_fail");
    let report_path = dir.join("persist_init_fail.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::fast_stages(
        vec![BenchStage::Warmup, BenchStage::Steady, BenchStage::Persist],
        4,
        None,
        Some(report_path.clone()),
    );
    opts.config.warmup_secs = 0.03;
    opts.config.warmup_min_frames = 2;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    app.world_mut()
        .resource_mut::<BenchRunner>()
        .test_fail_persist_dir = true;
    run_until_done(&mut app, DT_60, 400);

    let out = outcome.lock().unwrap().take().unwrap();
    assert!(!out.is_valid && !out.exit_success);
    assert_eq!(out.termination, TerminationStatus::CorrectnessFailed);
    assert!(
        out.failure_codes.contains(&"incomplete_stages".to_owned())
            && out
                .failure_codes
                .contains(&"persist_integrity_failed".to_owned()),
        "unexpected failure codes: {:?}",
        out.failure_codes
    );

    let parsed = parse_toml(&report_path);
    assert_eq!(
        parsed["validity"]["all_stages_completed"].as_bool(),
        Some(false)
    );
    let completed: Vec<&str> = parsed["stages_completed"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert_eq!(
        completed,
        vec!["warmup", "steady"],
        "failed persist stage must NOT be marked completed"
    );
    assert_eq!(
        parsed["stages"]["steady"]["cold_load_kind"].as_str(),
        Some("reused_from_warmup")
    );
    assert_eq!(
        parsed["stages"]["persist"]["world_reset_before_stage"].as_bool(),
        Some(false)
    );
    assert_eq!(
        parsed["stages"]["persist"]["cold_load_kind"].as_str(),
        Some("init_failed"),
        "failed persist init after warmup->steady must NOT retain stale reused_from_warmup label"
    );
    assert_eq!(
        parsed["stages"]["persist"]["integrity_passed"].as_bool(),
        Some(false)
    );
    assert!(
        parsed["stages"]["persist"]["error"]
            .as_str()
            .unwrap()
            .contains("simulated persist temp dir creation failure")
    );

    // 严禁残留旧状态在下一帧写出 stage=persist 的污染 CSV 行！
    let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
    assert!(
        !csv_text.lines().skip(1).any(|l| l.starts_with("persist,")),
        "failed persist stage must emit zero contaminated CSV rows:\n{csv_text}"
    );
}
