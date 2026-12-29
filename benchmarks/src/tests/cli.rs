use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bevy::window::MonitorSelection;
use bevy_framepace::Limiter;

use super::super::*;

#[test]
fn bench_cli_parses_suites_stages_flags_and_rejects_invalid_combinations() {
    let bench_default = parse_args_from(["--bench-scene"]).unwrap().unwrap();
    assert_eq!(
        resolve_bench_present_mode(bench_default.vsync),
        PresentMode::AutoNoVsync
    );
    assert_eq!(bench_default.max_fps, None);
    assert!(matches!(
        resolve_bench_framepace_limiter(bench_default.max_fps),
        Limiter::Off
    ));
    let bench_explicit_off = parse_args_from(["--bench-persist", "--vsync", "off"])
        .unwrap()
        .unwrap();
    assert_eq!(
        resolve_bench_present_mode(bench_explicit_off.vsync),
        PresentMode::AutoNoVsync
    );

    let full = parse_args_from([
        "--bench-scene",
        "--bench-suite",
        "full",
        "--bench-out",
        ".local/benchmarks/full.toml",
        "--bench-warmup-secs",
        "4.5",
        "--bench-steady-secs",
        "12.5",
        "--bench-timeout-secs",
        "240",
        "--bench-expected-res",
        "2560x1440",
        "--bench-artifact-id",
        "sha256:abc",
        "--bench-runner-id",
        "local-win",
        "--pack",
        "custom_pack",
        "--texture-size",
        "512",
        "--radius",
        "6",
        "--lod-max",
        "4",
        "--lod-quality",
        "high",
        "--sse-threshold",
        "0.0055",
        "--render-scale",
        "75%",
        "--aa",
        "taa",
        "--resolution",
        "1920x1080",
        "--seed",
        "0x0123456789abcdef",
        "--world-preset",
        "alpine_canyons",
        "--repro-pose",
        "12.5,34.0,-56.25,0.5,-0.25",
        "--speed",
        "32.5",
    ])
    .unwrap()
    .unwrap();
    assert_eq!(full.bench_suite, Some(BenchSuite::Full));
    assert_eq!(
        resolve_bench_plan(&full),
        ("full".to_owned(), BenchSuite::Full.stages().to_vec())
    );
    assert_eq!(
        full.bench_out,
        Some(PathBuf::from(".local/benchmarks/full.toml"))
    );
    assert_eq!(full.bench_warmup_secs, Some(4.5));
    assert_eq!(full.bench_steady_secs, Some(12.5));
    assert_eq!(full.bench_timeout_secs, Some(240.0));
    assert_eq!(full.bench_expected_res, Some((2560, 1440)));
    assert_eq!(full.bench_artifact_id.as_deref(), Some("sha256:abc"));
    assert_eq!(full.bench_runner_id.as_deref(), Some("local-win"));
    assert_eq!(full.pack_dir, Some(PathBuf::from("custom_pack")));
    assert_eq!(full.texture_size, Some(512));
    assert_eq!(full.radius_chunks, 6);
    assert_eq!(full.lod_max, Some(4));
    assert_eq!(full.lod_quality, Some(LodQuality::High));
    assert_eq!(full.sse_threshold, Some(0.0055));
    assert_eq!(
        parse_args_from(["--bench-scene", "--sse-threshold", "0.0005"])
            .unwrap()
            .unwrap()
            .sse_threshold,
        Some(renderer::MIN_SSE_THRESHOLD)
    );
    assert_eq!(
        parse_args_from(["--bench-scene", "--sse-threshold", "0.25"])
            .unwrap()
            .unwrap()
            .sse_threshold,
        Some(renderer::MAX_SSE_THRESHOLD)
    );
    for bad in [
        "0.0", "-0.0", "-0.01", "0.00049", "0.2501", "0.5", "NaN", "inf", "-inf",
    ] {
        assert!(
            parse_args_from(["--bench-scene", "--sse-threshold", bad]).is_err(),
            "must reject --sse-threshold '{bad}'"
        );
    }
    assert_eq!(full.render_scale, Some(RenderScale::Scale75));
    assert_eq!(full.anti_aliasing, Some(AntiAliasing::Taa));
    assert_eq!(full.resolution, Some((1920, 1080)));
    assert_eq!(full.seed, Some(0x0123_4567_89ab_cdef));
    assert_eq!(
        full.world_preset,
        Some(worldgen::TerrainPreset::AlpineCanyons)
    );
    assert!(parse_args_from(["--bench-scene", "--world-preset", "bogus"]).is_err());
    assert_eq!(
        full.repro_pose,
        Some(ReproPose {
            pos: [12.5, 34.0, -56.25],
            yaw: 0.5,
            pitch: -0.25,
        })
    );
    assert_eq!(full.bench_speed_mps, Some(32.5));

    let standalone_suite = parse_args_from(["--bench-suite", "streaming"])
        .unwrap()
        .unwrap();
    assert_eq!(
        resolve_bench_plan(&standalone_suite),
        (
            "streaming".to_owned(),
            vec![
                BenchStage::Warmup,
                BenchStage::Straight,
                BenchStage::Turnaround,
                BenchStage::RootJitter,
                BenchStage::Explore,
            ]
        )
    );
    let standalone_explore = parse_args_from(["--bench-stages", "explore"])
        .unwrap()
        .unwrap();
    assert_eq!(
        resolve_bench_plan(&standalone_explore),
        ("custom".to_owned(), vec![BenchStage::Explore])
    );
    let warmup_explore = parse_args_from(["--bench-stages", "warmup,explore"])
        .unwrap()
        .unwrap();
    assert_eq!(
        resolve_bench_plan(&warmup_explore),
        (
            "custom".to_owned(),
            vec![BenchStage::Warmup, BenchStage::Explore]
        )
    );
    let edit_cli = parse_args_from(["--bench-edit", "--bench-out", "edit.toml"])
        .unwrap()
        .unwrap();
    assert_eq!(
        resolve_bench_plan(&edit_cli),
        (
            "edit".to_owned(),
            vec![BenchStage::Warmup, BenchStage::Edit]
        )
    );
    let persist_cli = parse_args_from(["--bench-persist", "--bench-out", "persist.toml"])
        .unwrap()
        .unwrap();
    assert_eq!(
        resolve_bench_plan(&persist_cli),
        (
            "persist".to_owned(),
            vec![BenchStage::Warmup, BenchStage::Persist]
        )
    );

    // 必须显式指定基准模式，拒绝玩家端专用参数、冲突组合及低于 single_strict 的时长下限。
    assert!(parse_args_from([] as [&str; 0]).is_err());
    assert!(parse_args_from(["--data-dir", "player_data"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--data-dir", "player_data"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--no-hud"]).is_err());
    assert!(parse_args_from(["--bench-out", "a.toml"]).is_err());
    assert!(parse_args_from(["--bench-max-throughput"]).is_err());
    assert!(parse_args_from(["--bench-edit", "--bench-max-throughput"]).is_err());
    assert!(parse_args_from(["--bench-persist", "--bench-max-throughput"]).is_err());
    assert!(
        parse_args_from(["--bench-suite", "render", "--bench-stages", "warmup,steady"]).is_err()
    );
    assert!(parse_args_from(["--bench-edit", "--bench-suite", "render"]).is_err());
    assert!(parse_args_from(["--bench-persist", "--bench-stages", "persist"]).is_err());
    assert!(parse_args_from(["--bench-stages", "warmup"]).is_err());
    assert!(parse_args_from(["--bench-stages", "steady,warmup"]).is_err());
    assert!(parse_args_from(["--bench-stages", "warmup,steady,steady"]).is_err());
    assert!(parse_args_from(["--bench-stages", "Explore"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-profile", "quick"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-route", "straight"]).is_err());
    assert!(parse_args_from(["--bench-suite", "quick"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-git-commit", "deadbeef"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-git-dirty", "false"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-warmup-secs", "0"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-warmup-secs", "2.9"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-steady-secs", "0"]).is_err());
    assert!(parse_args_from(["--bench-stages", "steady", "--bench-steady-secs", "0.001"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-steady-secs", "9.9"]).is_err());
    assert!(parse_args_from(["--bench-scene", "--bench-timeout-secs", "-1"]).is_err());
}

#[test]
fn bench_enforces_uncapped_baseline_and_honest_budget_default() {
    let scene_default = parse_args_from(["--bench-scene"]).unwrap().unwrap();
    assert!(!scene_default.bench_max_throughput);
    assert!(!resolve_bench_burst_budget(&scene_default));

    let max_throughput = parse_args_from(["--bench-scene", "--bench-max-throughput"])
        .unwrap()
        .unwrap();
    assert!(resolve_bench_burst_budget(&max_throughput));

    for bench_flag in ["--bench-scene", "--bench-edit", "--bench-persist"] {
        assert!(parse_args_from([bench_flag, "--vsync", "on"]).is_err());
        assert!(parse_args_from([bench_flag, "--vsync", "on", "--vsync", "off"]).is_err());
        assert!(parse_args_from([bench_flag, "--vsync", "off", "--vsync", "on"]).is_err());
        for capped in ["60", "90", "120", "165"] {
            assert!(parse_args_from([bench_flag, "--max-fps", capped]).is_err());
        }
        assert!(parse_args_from([bench_flag, "--max-fps", "60", "--max-fps", "off"]).is_err());
        assert!(
            parse_args_from([bench_flag, "--max-fps", "90", "--max-fps", "unlimited"]).is_err()
        );
        for uncapped in ["off", "unlimited"] {
            let parsed = parse_args_from([bench_flag, "--max-fps", uncapped])
                .unwrap()
                .unwrap();
            assert_eq!(resolve_bench_max_fps(parsed.max_fps), MaxFps::UNLIMITED);
            assert!(matches!(
                resolve_bench_framepace_limiter(parsed.max_fps),
                Limiter::Off
            ));
        }
    }
    for suite in ["render", "streaming", "edit", "persist", "full"] {
        assert!(parse_args_from(["--bench-suite", suite, "--max-fps", "60"]).is_err());
        assert!(parse_args_from(["--bench-suite", suite, "--vsync", "on"]).is_err());
    }
    assert!(parse_args_from(["--bench-stages", "warmup,steady", "--max-fps", "120"]).is_err());
    assert!(parse_args_from(["--bench-stages", "warmup,steady", "--vsync", "on"]).is_err());

    let (default_mode, _) = resolve_bench_window(None);
    assert_eq!(
        default_mode,
        WindowMode::BorderlessFullscreen(MonitorSelection::Primary)
    );
    let (custom_mode, custom_res) = resolve_bench_window(Some((1920, 1080)));
    assert_eq!(custom_mode, WindowMode::Windowed);
    assert_eq!(
        (custom_res.physical_width(), custom_res.physical_height()),
        (1920, 1080)
    );
    assert_eq!(custom_res.scale_factor_override(), Some(1.0));
}

#[test]
fn exit_code_and_default_output_and_utf8_checks_work() {
    assert_eq!(
        resolve_scene_bench_exit_code(ExitCode::SUCCESS, None),
        ExitCode::FAILURE
    );
    let invalid_out = BenchOutcome {
        report_path: None,
        raw_samples_path: None,
        is_valid: false,
        exit_success: false,
        termination: TerminationStatus::EarlyExit,
        failure_codes: vec!["early_exit".to_owned()],
    };
    assert_eq!(
        resolve_scene_bench_exit_code(ExitCode::SUCCESS, Some(&invalid_out)),
        ExitCode::FAILURE
    );
    let valid_out = BenchOutcome {
        report_path: None,
        raw_samples_path: None,
        is_valid: true,
        exit_success: true,
        termination: TerminationStatus::Completed,
        failure_codes: Vec::new(),
    };
    assert_eq!(
        resolve_scene_bench_exit_code(ExitCode::SUCCESS, Some(&valid_out)),
        ExitCode::SUCCESS
    );

    let opts = parse_args_from(["--bench-scene"]).unwrap().unwrap();
    let (suite_label, stages) = resolve_bench_plan(&opts);
    let cfg = BenchConfig::for_stages(suite_label, stages, 4, Some(48.0));
    let resolved = cfg.resolve_output_path();
    assert_eq!(
        resolved.parent(),
        Some(default_bench_output_dir().as_path())
    );
    assert!(
        resolved
            .parent()
            .is_some_and(|p| p.ends_with(Path::new(".local").join("benchmarks")))
    );

    #[cfg(windows)]
    fn make_non_utf8(tag: u16) -> OsString {
        use std::os::windows::ffi::OsStringExt;
        OsString::from_wide(&[b'x' as u16, 0xD800, tag])
    }
    #[cfg(unix)]
    fn make_non_utf8(tag: u8) -> OsString {
        use std::os::unix::ffi::OsStringExt;
        OsString::from_vec(vec![b'x', 0xFF, tag])
    }

    #[cfg(any(windows, unix))]
    {
        let non_utf8_pack = make_non_utf8(2);
        let parsed = parse_args_from([
            OsString::from("--bench-scene"),
            OsString::from("--pack"),
            non_utf8_pack.clone(),
        ])
        .expect("non-UTF-8 --pack must parse without panic")
        .expect("should not exit on help");
        assert_eq!(parsed.pack_dir, Some(PathBuf::from(non_utf8_pack)));

        assert!(
            parse_args_from([
                OsString::from("--bench-scene"),
                OsString::from("--bench-out"),
                make_non_utf8(3),
            ])
            .is_err(),
            "--bench-out must reject non-UTF-8 path per TOML UTF-8 requirement"
        );
        assert!(
            parse_args_from([
                OsString::from("--bench-scene"),
                OsString::from("--pack"),
                OsString::from("  ")
            ])
            .is_err()
        );
    }
}
