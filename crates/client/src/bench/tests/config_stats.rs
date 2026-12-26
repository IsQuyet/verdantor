use std::fs;
use std::path::PathBuf;

use super::super::*;
use super::harness::TempBenchDir;

#[test]
fn suite_and_stage_list_parsing_and_reset_policy_enforce_strict_rules() {
    assert_eq!(
        BenchSuite::parse_cli("render").unwrap().stages(),
        &[BenchStage::Warmup, BenchStage::Steady]
    );
    assert_eq!(
        BenchSuite::parse_cli("streaming").unwrap().stages(),
        &[
            BenchStage::Warmup,
            BenchStage::Straight,
            BenchStage::Turnaround,
            BenchStage::RootJitter,
            BenchStage::Explore,
        ]
    );
    assert_eq!(
        BenchSuite::parse_cli("edit").unwrap().stages(),
        &[BenchStage::Warmup, BenchStage::Edit]
    );
    assert_eq!(
        BenchSuite::parse_cli("persist").unwrap().stages(),
        &[BenchStage::Warmup, BenchStage::Persist]
    );
    assert_eq!(
        BenchSuite::parse_cli("full").unwrap().stages(),
        &[
            BenchStage::Warmup,
            BenchStage::Steady,
            BenchStage::Straight,
            BenchStage::Turnaround,
            BenchStage::RootJitter,
            BenchStage::Explore,
            BenchStage::Edit,
            BenchStage::Persist,
        ]
    );
    assert!(BenchSuite::parse_cli("quick").is_err());
    assert!(BenchSuite::parse_cli("formal").is_err());
    assert!(BenchSuite::parse_cli("unknown").is_err());

    let parsed = parse_bench_stages_cli(
        "warmup, steady, straight, turnaround, root-jitter, explore, edit, persist",
    )
    .unwrap();
    assert_eq!(parsed, BenchSuite::Full.stages());
    assert_eq!(
        parse_bench_stages_cli("turnaround_384m,root_cell_jitter,explore").unwrap(),
        vec![
            BenchStage::Turnaround,
            BenchStage::RootJitter,
            BenchStage::Explore,
        ]
    );
    assert_eq!(
        parse_bench_stages_cli("explore").unwrap(),
        vec![BenchStage::Explore]
    );

    // 拒绝空串、空项、未知阶段、重复阶段、仅 warmup 无测量阶段及非首位的 warmup。
    for bad in [
        "",
        "   ",
        "warmup",
        "warmup,,steady",
        "warmup,steady,",
        "warmup,unknown",
        "warmup,steady,steady",
        "steady,warmup",
        "straight,turnaround,straight",
        "Steady",
        "Explore",
        "WARMUP,steady",
    ] {
        assert!(
            parse_bench_stages_cli(bad).is_err(),
            "must reject stages '{bad}'"
        );
    }

    // 跨阶段隔离策略：仅 clean warmup -> steady 复用世界；其余全部重置。
    assert!(!stage_requires_world_reset(
        BenchStage::Warmup,
        BenchStage::Steady,
        false
    ));
    assert!(stage_requires_world_reset(
        BenchStage::Warmup,
        BenchStage::Steady,
        true
    ));
    for next in [
        BenchStage::Straight,
        BenchStage::Turnaround,
        BenchStage::RootJitter,
        BenchStage::Explore,
        BenchStage::Edit,
        BenchStage::Persist,
    ] {
        assert!(stage_requires_world_reset(BenchStage::Warmup, next, false));
        assert!(stage_requires_world_reset(BenchStage::Steady, next, false));
    }
    assert!(stage_requires_world_reset(
        BenchStage::Edit,
        BenchStage::Steady,
        true
    ));
    assert!(stage_requires_world_reset(
        BenchStage::Straight,
        BenchStage::Turnaround,
        true
    ));

    // 单一高质量默认参数（无 quick 放宽）。
    let render_cfg = BenchConfig::for_suite(BenchSuite::Render, 4, None);
    assert_eq!(render_cfg.warmup_secs, WARMUP_DEFAULT_SECS);
    assert_eq!(render_cfg.warmup_min_frames, WARMUP_DEFAULT_MIN_FRAMES);
    assert_eq!(render_cfg.steady_secs, STEADY_DEFAULT_SECS);
    assert_eq!(render_cfg.min_moving_samples, MIN_MOVING_SAMPLES);
    assert_eq!(render_cfg.speed_for_stage(BenchStage::Straight), 48.0);
    assert_eq!(render_cfg.speed_for_stage(BenchStage::Explore), 48.0);
    assert_eq!(render_cfg.speed_for_stage(BenchStage::RootJitter), 1.0);
    assert_eq!(default_timeout_for_stages(&[BenchStage::Explore]), 150.0);
    assert_eq!(
        default_timeout_for_stages(BenchSuite::Streaming.stages()),
        405.0
    );
    assert_eq!(default_timeout_for_stages(BenchSuite::Full.stages()), 555.0);
    assert!((BenchStage::RootJitter.default_start_pos()[2] - ROOT_JITTER_HALF_SPAN_M).abs() < 1e-6);
}

#[test]
fn summarize_returns_none_on_empty_and_exact_percentiles_on_non_empty() {
    assert!(summarize(&[]).is_none());
    let data: Vec<f64> = (1..=100).map(|i| i as f64).collect();
    let s = summarize(&data).expect("non-empty summary");
    assert_eq!(s.samples, 100);
    assert!((s.p50_ms - 50.0).abs() < 1e-9);
    assert!((s.p95_ms - 95.0).abs() < 1e-9);
    assert!((s.p99_ms - 99.0).abs() < 1e-9);
    assert!((s.max_ms - 100.0).abs() < 1e-9);
}

#[test]
fn advance_bench_flight_uses_unclamped_wall_clock_dt() {
    let mut tf = Transform::default();
    assert_eq!(advance_bench_flight(&mut tf, 48.0, None), 0.0);
    assert!((advance_bench_flight(&mut tf, 48.0, Some(250.0)) - 12.0).abs() < 1e-4);
    assert!((tf.translation.length() - 12.0).abs() < 1e-4);
    assert!((advance_bench_flight(&mut tf, 48.0, Some(8.0)) - 0.384).abs() < 1e-4);
}

#[test]
fn advance_root_jitter_counts_exact_multi_crossings_during_long_frames() {
    let cam_state = CameraState::from_pose(
        false,
        BenchStage::RootJitter.default_start_pos(),
        CameraState::DEFAULT_YAW,
        CameraState::DEFAULT_PITCH,
    );
    let start_tf = || {
        Transform::from_translation(
            cam_state.local_from_world(BenchStage::RootJitter.default_start_pos()),
        )
    };
    let fresh_probe = || DeliveryProbeTracker {
        root_boundary_z_m: 0.0,
        jitter_phase_m: 0.0,
        jitter_last_side: 1,
        jitter_crossings: 0,
        jitter_max_excursion_m: 0.0,
        ..DeliveryProbeTracker::default()
    };

    // 1. 步长为 0 不产生跨界；分步 0.1m -> 1、0.3m -> 2、0.4m -> 2。
    let mut tf = start_tf();
    let mut p = fresh_probe();
    assert_eq!(
        advance_root_jitter(&mut tf, &cam_state, 1.0, None, &mut p),
        0.0
    );
    assert_eq!(
        advance_root_jitter(&mut tf, &cam_state, 1.0, Some(0.0), &mut p),
        0.0
    );
    assert_eq!(p.jitter_crossings, 0);
    advance_root_jitter(&mut tf, &cam_state, 1.0, Some(100.0), &mut p);
    assert_eq!(p.jitter_crossings, 1);
    advance_root_jitter(&mut tf, &cam_state, 1.0, Some(200.0), &mut p);
    assert_eq!(p.jitter_crossings, 2);
    advance_root_jitter(&mut tf, &cam_state, 1.0, Some(100.0), &mut p);
    assert_eq!(p.jitter_crossings, 2);

    // 2. 单帧 400ms 卡顿 @ 1 m/s（往返 0.4m 回到起始同侧）必须精确计为 2 次跨界而非 0。
    let mut tf_stall = start_tf();
    let mut p_stall = fresh_probe();
    let dist = advance_root_jitter(&mut tf_stall, &cam_state, 1.0, Some(400.0), &mut p_stall);
    assert!((dist - 0.4).abs() < 1e-6);
    assert_eq!(p_stall.jitter_crossings, 2);
    assert_eq!(p_stall.jitter_last_side, 1);
    assert!(p_stall.jitter_max_excursion_m >= ROOT_JITTER_SPAN_M - 1e-6);

    // 3. 单帧 1000ms @ 1 m/s（1.0m）精确跨界 5 次。
    let mut tf_long = start_tf();
    let mut p_long = fresh_probe();
    advance_root_jitter(&mut tf_long, &cam_state, 1.0, Some(1000.0), &mut p_long);
    assert_eq!(p_long.jitter_crossings, 5);

    // 4. 精确边界落点（0.10）、折返拐点（0.20）与拐点邻域步进（0.19 -> 0.21 零误计；0.29 -> 0.31 精确 +1）。
    let mut tf_rev = start_tf();
    let mut p_rev = fresh_probe();
    advance_root_jitter(&mut tf_rev, &cam_state, 1.0, Some(100.0), &mut p_rev);
    assert_eq!(p_rev.jitter_crossings, 1);
    advance_root_jitter(&mut tf_rev, &cam_state, 1.0, Some(100.0), &mut p_rev);
    assert_eq!(p_rev.jitter_crossings, 1);
    assert!((cam_state.world_meters_f32(tf_rev.translation)[2] - (-0.10)).abs() < 1e-5);

    let mut tf_adj = start_tf();
    let mut p_adj = fresh_probe();
    advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(190.0), &mut p_adj);
    assert_eq!(p_adj.jitter_crossings, 1);
    advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(20.0), &mut p_adj);
    assert_eq!(p_adj.jitter_crossings, 1);
    assert_eq!(p_adj.jitter_last_side, -1);
    advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(80.0), &mut p_adj);
    assert_eq!(p_adj.jitter_crossings, 1);
    advance_root_jitter(&mut tf_adj, &cam_state, 1.0, Some(20.0), &mut p_adj);
    assert_eq!(p_adj.jitter_crossings, 2);
    assert_eq!(p_adj.jitter_last_side, 1);
}

#[test]
fn default_bench_output_path_uses_local_benchmarks_decoupled_from_saves() {
    let local_rel = PathBuf::from(".local").join("benchmarks");
    let resolved_default_dir = default_bench_output_dir();
    assert!(resolved_default_dir.ends_with(&local_rel));

    let temp = TempBenchDir::new("bench_root_anchor");
    for (name, git_is_dir) in [("normal_repo", true), ("worktree_repo", false)] {
        let root = temp.join(name);
        let nested = root.join("crates").join("client");
        fs::create_dir_all(&nested).unwrap();
        fs::write(root.join("Cargo.toml"), "[workspace]\n").unwrap();
        fs::write(nested.join("Cargo.toml"), "[package]\nname = \"client\"\n").unwrap();
        if git_is_dir {
            fs::create_dir_all(root.join(".git")).unwrap();
        } else {
            fs::write(root.join(".git"), "gitdir: /fake/worktree\n").unwrap();
        }
        let expected_dir = root.join(&local_rel);
        assert_eq!(default_bench_output_dir_from(&nested), expected_dir);

        for suite in [BenchSuite::Render, BenchSuite::Streaming, BenchSuite::Full] {
            let cfg = BenchConfig::for_suite(suite, 4, None);
            let report_path = cfg.resolve_output_path_in(&default_bench_output_dir_from(&nested));
            assert_eq!(report_path.parent(), Some(expected_dir.as_path()));
            let file_name = report_path.file_name().unwrap().to_str().unwrap();
            assert!(file_name.starts_with(&format!("bench-{}-", suite.as_str())));
            assert!(file_name.ends_with(".toml"));
        }
    }
}

#[test]
fn runner_identity_embeds_compile_time_git_metadata_independently_of_cwd() {
    let identity = RunnerIdentity::from_process_env();
    let embedded_commit = env!("VERDANTOR_GIT_COMMIT");
    let embedded_dirty_raw = env!("VERDANTOR_GIT_DIRTY");
    assert!(matches!(embedded_dirty_raw, "true" | "false"));
    let embedded_dirty = embedded_dirty_raw == "true";
    assert_eq!(identity.git_commit, embedded_commit);
    assert_eq!(identity.git_dirty, embedded_dirty);
}

#[test]
fn derive_raw_csv_path_preserves_distinct_non_utf8_stems_in_same_directory() {
    use std::ffi::OsString;
    use std::path::Path;

    use crate::bench::export::derive_raw_csv_path;

    let dir = Path::new("bench_out");
    #[cfg(windows)]
    let (name_a, name_b) = {
        use std::os::windows::ffi::OsStringExt;
        (
            OsString::from_wide(&[
                b'r' as u16,
                0xD800,
                b'1' as u16,
                b'.' as u16,
                b't' as u16,
                b'o' as u16,
                b'm' as u16,
                b'l' as u16,
            ]),
            OsString::from_wide(&[
                b'r' as u16,
                0xD800,
                b'2' as u16,
                b'.' as u16,
                b't' as u16,
                b'o' as u16,
                b'm' as u16,
                b'l' as u16,
            ]),
        )
    };
    #[cfg(unix)]
    let (name_a, name_b) = {
        use std::os::unix::ffi::OsStringExt;
        (
            OsString::from_vec(b"r\xff1.toml".to_vec()),
            OsString::from_vec(b"r\xff2.toml".to_vec()),
        )
    };
    #[cfg(any(windows, unix))]
    {
        let report_a = dir.join(name_a);
        let report_b = dir.join(name_b);
        let csv_a = derive_raw_csv_path(&report_a);
        let csv_b = derive_raw_csv_path(&report_b);
        assert_eq!(csv_a.parent(), Some(dir));
        assert_eq!(csv_b.parent(), Some(dir));
        assert_ne!(csv_a, csv_b);
        assert!(
            csv_a
                .as_os_str()
                .as_encoded_bytes()
                .ends_with(b".frames.csv")
        );
        assert!(
            csv_b
                .as_os_str()
                .as_encoded_bytes()
                .ends_with(b".frames.csv")
        );
        assert_ne!(
            csv_a.file_name(),
            Some(std::ffi::OsStr::new("bench.frames.csv"))
        );
        assert_ne!(
            csv_b.file_name(),
            Some(std::ffi::OsStr::new("bench.frames.csv"))
        );
    }

    assert_eq!(
        derive_raw_csv_path(Path::new("")),
        PathBuf::from("bench.frames.csv")
    );
}
