use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use bevy::app::AppExit;
use bevy::diagnostic::DiagnosticsStore;
use bevy::window::{PresentMode, WindowMode, WindowResolution};
use voxel::{ChunkCoord, LocalPos, NaturalId};
use world::{
    BLOCK_AIR, LodCoord, StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent,
    WorldStreamer, toml,
};

use super::*;
use crate::diagnostics::MainCpuFrameTimer;
use crate::material::SharedTerrainMaterial;
use crate::settings::{AntiAliasing, MaxFps, RenderScale};
use crate::world_sync::{RenderTelemetry, SpatialProbeStatus};

const DT_60: u64 = 16_666_667;

/// 仅限无头快速单元测试放宽合成时长/样本下限，生产 `BenchConfig` 始终强制 `single_strict` 下限。
fn relax_test_duration_floors(cfg: &mut BenchConfig) {
    cfg.min_warmup_secs_floor = 0.0;
    cfg.min_steady_secs_floor = 0.0;
    cfg.min_steady_samples = 1;
}

struct TempBenchDir(PathBuf);

impl TempBenchDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "verdantor_bench_test_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempBenchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct BenchHarnessOpts {
    config: BenchConfig,
    focused: bool,
    window_res: Option<(u32, u32)>,
    resolved_present_mode: Option<ResolvedPresentMode>,
    with_camera_plugin: bool,
    pbr_stats: Option<PbrAtlasStats>,
    visible_mesh: bool,
    main_batches: usize,
    with_diag: bool,
}

impl Default for BenchHarnessOpts {
    fn default() -> Self {
        let mut cfg = BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Warmup, BenchStage::Steady, BenchStage::Straight],
            4,
            Some(48.0),
        );
        cfg.warmup_secs = 0.05;
        cfg.warmup_min_frames = 3;
        cfg.steady_secs = 0.2;
        relax_test_duration_floors(&mut cfg);
        cfg.min_moving_samples = 10;
        cfg.edit_interval_frames = 1;
        cfg.expected_resolution = Some((1280, 720));
        cfg.write_artifacts = false;
        Self {
            config: cfg,
            focused: true,
            window_res: Some((1280, 720)),
            resolved_present_mode: None,
            with_camera_plugin: false,
            pbr_stats: Some(PbrAtlasStats {
                width: 1024,
                height: 1024,
                layer_count: 15,
                mip_level_count: 11,
                vram_bytes: 251_658_180,
                loaded_maps: 60,
                expected_maps: 60,
                from_pack_dir: true,
                build_ms: 12.0,
            }),
            visible_mesh: true,
            main_batches: 1,
            with_diag: true,
        }
    }
}

#[derive(Resource, Default)]
struct StreamObserved {
    samples: Vec<(BenchStage, BenchPhase, f32, usize)>,
}

fn observe_stream_step(
    runner: Res<BenchRunner>,
    exits: Res<Messages<AppExit>>,
    mut obs: ResMut<StreamObserved>,
) {
    if let Some(stage) = runner.current_stage() {
        obs.samples
            .push((stage, runner.phase, runner.mv.lap_distance_m, exits.len()));
    }
}

fn build_headless_bench_app(
    opts: BenchHarnessOpts,
    outcome: Arc<Mutex<Option<BenchOutcome>>>,
) -> App {
    let mut app = App::new();
    let telemetry = Arc::new(RenderTelemetry::default());
    telemetry.clock_epoch.get_or_init(Instant::now);
    telemetry.update_published_metrics(|m| {
        m.main_opaque_batches = opts.main_batches;
        m.shadow_batches = 4;
        m.gpu_ready_meshes = usize::from(opts.visible_mesh);
        m.gpu_geom_bytes = if opts.visible_mesh { 4096 } else { 0 };
    });

    let mut sync = WorldSyncState::new(opts.config.max_throughput);
    if opts.visible_mesh {
        sync.seed_test_installed_bytes(LodCoord::new(0, ChunkCoord::new(0, 0, 0)), 4096);
    }
    sync.set_active_world(None, opts.config.world_seed_requested);

    let initial_stage = opts
        .config
        .stages
        .first()
        .copied()
        .unwrap_or(BenchStage::Warmup);
    let initial_pos = opts.config.start_pos_for_stage(initial_stage);

    app.add_plugins(MinimalPlugins)
        .configure_sets(
            Update,
            (
                ClientStep::Menu,
                ClientStep::Look,
                ClientStep::Move,
                ClientStep::Rebase,
                ClientStep::Stream,
                ClientStep::Edit,
                ClientStep::Hud,
            )
                .chain(),
        )
        .init_resource::<ButtonInput<KeyCode>>()
        .insert_resource(sync)
        .insert_resource(SharedRenderTelemetry(telemetry))
        .insert_resource(opts.config.view_config)
        .insert_resource(CameraState::from_pose(
            false,
            initial_pos,
            opts.config.start_yaw,
            opts.config.start_pitch,
        ))
        .insert_resource(PlayerState::default())
        .insert_resource(
            RenderScalePresenter::new(opts.config.render_scale)
                .with_anti_aliasing(opts.config.anti_aliasing),
        )
        .insert_resource(FramepaceSettings {
            limiter: opts.config.max_fps_requested.to_framepace_limiter(),
        })
        .insert_resource(StreamObserved::default());

    if let Some(pbr) = opts.pbr_stats {
        app.insert_resource(pbr);
    }
    if opts.with_diag {
        app.add_plugins(crate::diagnostics::DiagnosticsPlugin);
    }

    if opts.with_camera_plugin {
        app.init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<bevy::input::mouse::AccumulatedMouseMotion>()
            .init_resource::<Assets<Image>>()
            .add_plugins(crate::camera::CameraPlugin);
    } else {
        let local_pos = app
            .world()
            .resource::<CameraState>()
            .local_from_world(initial_pos);
        app.world_mut().spawn((
            FlyCamera,
            DepthPrepass,
            opts.config.anti_aliasing.to_bevy_msaa(),
            Projection::Perspective(PerspectiveProjection {
                fov: std::f32::consts::FRAC_PI_4,
                near: 0.25,
                far: opts.config.view_config.far_clip(),
                ..default()
            }),
            Transform::from_translation(local_pos),
        ));
    }

    let requested_present_mode = if opts.config.vsync_requested {
        PresentMode::AutoVsync
    } else {
        PresentMode::AutoNoVsync
    };
    let spawned_window_key = opts.window_res.map(|(w, h)| {
        let win = Window {
            focused: opts.focused,
            mode: WindowMode::Windowed,
            present_mode: requested_present_mode,
            resolution: WindowResolution::new(w, h).with_scale_factor_override(1.0),
            ..default()
        };
        let entity = app
            .world_mut()
            .spawn((PrimaryWindow, win, bevy::window::CursorOptions::default()))
            .id();
        SurfacePresentModeKey {
            window_entity: entity,
            physical_width: w.max(1),
            physical_height: h.max(1),
            requested_mode: requested_present_mode,
        }
    });

    app.add_plugins(BenchPlugin {
        config: opts.config,
        content: ContentRegistry::builtin_core_arc(),
        outcome,
    })
    .add_systems(Update, observe_stream_step.in_set(ClientStep::Stream));

    if let Some(surface_key) = spawned_window_key {
        let resolved_pm = opts.resolved_present_mode.unwrap_or(
            if requested_present_mode == PresentMode::AutoVsync {
                ResolvedPresentMode::Fifo
            } else {
                ResolvedPresentMode::Immediate
            },
        );
        app.world()
            .resource::<SharedGpuAdapterDetails>()
            .set_resolved_present_mode(surface_key, resolved_pm);
    }

    let mut runner = app.world_mut().resource_mut::<BenchRunner>();
    runner.test_clock_ns = Some(0);
    runner.test_assume_settled = opts.visible_mesh;
    app
}

fn step_dt(app: &mut App, dt_ns: u64) {
    {
        let mut runner = app.world_mut().resource_mut::<BenchRunner>();
        runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + dt_ns);
    }
    app.update();
}

fn run_until_done(app: &mut App, dt_ns: u64, max_steps: usize) {
    for _ in 0..max_steps {
        if app.world().resource::<BenchRunner>().phase == BenchPhase::Done {
            break;
        }
        step_dt(app, dt_ns);
    }
}

fn run_opts(opts: BenchHarnessOpts, dt_ns: u64, max_steps: usize) -> (App, BenchOutcome) {
    let outcome = Arc::new(Mutex::new(None));
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    run_until_done(&mut app, dt_ns, max_steps);
    let out = outcome.lock().unwrap().take().expect("bench outcome");
    (app, out)
}

fn parse_toml(path: &Path) -> toml::Value {
    toml::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn seed_mock_probe_coverage(app: &mut App, anchor_pos_m: [f32; 3], view_config: ViewConfig) {
    let mut sync = app.world_mut().resource_mut::<WorldSyncState>();
    for pt in build_spatial_probe_points(anchor_pos_m, view_config) {
        let coord = ChunkCoord::new(
            (pt[0] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
            (pt[1] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
            (pt[2] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
        );
        sync.seed_test_installed_bytes(LodCoord::l0(coord), 4096);
    }
    let visible = sync.visible_mesh_count();
    app.world()
        .resource::<SharedRenderTelemetry>()
        .0
        .update_published_metrics(|m| m.gpu_ready_meshes = visible);
}

/// 驱动真实 `WorldStreamer` 在无头单测中同步完成视图更新与真实 ECS 网格实体安装（无 GPU 渲染线程时）。
#[expect(
    clippy::too_many_arguments,
    reason = "无头单测同步驱动真实 WorldStreamer 与 Bevy ECS 网格实体安装"
)]
fn drive_real_streamer_sync_test(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    cam_state: Res<CameraState>,
    view_config: Res<ViewConfig>,
    camera: Single<&Transform, With<FlyCamera>>,
    telemetry: Res<SharedRenderTelemetry>,
    mut host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
) {
    let Some(streamer) = host.streamer.as_mut() else {
        return;
    };
    let cam_pos = cam_state.world_meters_f32(camera.translation);
    let focus = cam_state.chunk_coord(camera.translation);
    let needs_update = sync.last_focus != Some(focus) || sync.visible_mesh_count() == 0;
    if needs_update {
        let view = world::LodViewParams {
            camera_pos: cam_pos,
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: view_config.lod_max,
            quality: view_config.lod_quality,
            root_radius: view_config.radius_chunks,
        };
        streamer.update_view(view);
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);
        let mut ready = Vec::new();
        for ev in events {
            match ev {
                WorldEvent::MeshReady { coord, geometry } => ready.push((coord, geometry)),
                WorldEvent::MeshSwap(batch) => {
                    ready.extend(batch.install);
                }
                _ => {}
            }
        }
        let mat = SharedTerrainMaterial(Handle::default());
        if !ready.is_empty() {
            sync.apply_edit_meshes_immediately(
                streamer,
                &ready,
                &mut commands,
                &mut meshes,
                &mat,
                cam_state.anchor,
            );
        }
        sync.last_focus = Some(focus);
    }
    sync.test_sync_from_streamer(streamer);
    telemetry
        .0
        .update_published_metrics(|m| m.gpu_ready_meshes = sync.visible_mesh_count());
}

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
fn warmup_is_statistically_isolated_from_steady_and_steady_reuses_warmup_world() {
    let dir = TempBenchDir::new("warmup_isolation");
    let report_path = dir.0.join("render_suite.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_suite(BenchSuite::Render, 4, None),
        ..Default::default()
    };
    opts.config.warmup_secs = 0.25;
    opts.config.warmup_min_frames = 5;
    opts.config.steady_secs = 0.25;
    relax_test_duration_floors(&mut opts.config);
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());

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
    let report_path = dir.0.join("streaming.toml");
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
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());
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
    let report_path = dir.0.join("edit_steady_persist.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![
                BenchStage::Warmup,
                BenchStage::Edit,
                BenchStage::Steady,
                BenchStage::Persist,
            ],
            1,
            None,
        ),
        visible_mesh: false,
        ..Default::default()
    };
    opts.config.view_config = ViewConfig {
        radius_chunks: 2,
        lod_max: 1,
        lod_quality: world::LodQuality::Low,
    };
    opts.config.warmup_secs = 0.03;
    opts.config.warmup_min_frames = 2;
    opts.config.steady_secs = 0.05;
    relax_test_duration_floors(&mut opts.config);
    opts.config.edit_interval_frames = 1;
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::from_registry(TerrainConfig::default(), &content).unwrap();
    let streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    )
    .with_content(Arc::clone(&content));
    app.insert_non_send(StreamerHost::from_streamer(streamer))
        .add_systems(
            Update,
            drive_real_streamer_sync_test.in_set(ClientStep::Stream),
        );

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
        let report_path = dir.0.join(format!("bench_{fps}fps.toml"));
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts::default();
        opts.config.steady_secs = 2.0;
        opts.config.min_moving_samples = 100;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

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
    let stall_report = dir.0.join("bench_1s_stall.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::default();
    opts.config.steady_secs = 0.5;
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(stall_report.clone());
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
    let report_path = dir.0.join("boundary.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::default();
    opts.config.steady_secs = 0.1;
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());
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
    let to_path = dir.0.join("boundary_timeout.toml");
    let mut opts_to = BenchHarnessOpts::default();
    opts_to.config.steady_secs = 0.05;
    opts_to.config.timeout_secs = 2.5;
    opts_to.config.write_artifacts = true;
    opts_to.config.output_path = Some(to_path.clone());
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
fn diag_spike_seq_aligns_with_frame_diagnostics_and_destination_waits_for_render_ack() {
    let dir = TempBenchDir::new("diag_align");
    let report_path = dir.0.join("diag_align.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts::default();
    opts.config.warmup_secs = 0.0;
    opts.config.warmup_min_frames = 65;
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());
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
            app.world_mut()
                .resource_mut::<MainCpuFrameTimer>()
                .rewind_prev_first(Duration::from_millis(65));
            step_dt(&mut app, 65_000_000);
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
            step_dt(&mut app, DT_60);
            step_dt(&mut app, DT_60);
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
        step_dt(&mut app, DT_60);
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
    let zero_path = dir.0.join("zero_ack.toml");
    let outcome_zero = Arc::new(Mutex::new(None));
    let mut opts_zero = BenchHarnessOpts::default();
    opts_zero.config.steady_secs = 0.05;
    opts_zero.config.write_artifacts = true;
    opts_zero.config.output_path = Some(zero_path.clone());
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
    let empty_path = dir.0.join("empty_early.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts_e = BenchHarnessOpts::default();
    opts_e.config.warmup_min_frames = 10;
    opts_e.config.write_artifacts = true;
    opts_e.config.output_path = Some(empty_path.clone());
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
    let render_cfg = || {
        let mut c = BenchConfig::for_suite(BenchSuite::Render, 4, None);
        c.warmup_secs = 0.03;
        c.warmup_min_frames = 2;
        c.steady_secs = 0.1;
        relax_test_duration_floors(&mut c);
        c.expected_resolution = Some((1280, 720));
        c.write_artifacts = false;
        c
    };

    let (_, out_focus) = run_opts(
        BenchHarnessOpts {
            config: render_cfg(),
            focused: false,
            ..Default::default()
        },
        DT_60,
        600,
    );
    assert!(
        !out_focus.is_valid
            && !out_focus.exit_success
            && out_focus.failure_codes.contains(&"lost_focus".to_owned())
    );

    let (_, out_asset) = run_opts(
        BenchHarnessOpts {
            config: render_cfg(),
            pbr_stats: Some(PbrAtlasStats {
                width: 1,
                height: 1,
                layer_count: 1,
                mip_level_count: 1,
                vram_bytes: 12,
                loaded_maps: 0,
                expected_maps: 60,
                from_pack_dir: true,
                build_ms: 0.1,
            }),
            ..Default::default()
        },
        DT_60,
        600,
    );
    assert!(
        !out_asset.is_valid
            && !out_asset.exit_success
            && out_asset
                .failure_codes
                .contains(&"asset_fallback".to_owned())
    );

    let mut res_cfg = render_cfg();
    res_cfg.expected_resolution = Some((2560, 1440));
    let (_, out_res) = run_opts(
        BenchHarnessOpts {
            config: res_cfg,
            ..Default::default()
        },
        DT_60,
        600,
    );
    assert!(
        !out_res.is_valid
            && !out_res.exit_success
            && out_res
                .failure_codes
                .contains(&"resolution_mismatch".to_owned())
    );

    let mut to_cfg = render_cfg();
    to_cfg.steady_secs = 5.0;
    to_cfg.timeout_secs = 0.5;
    let (_, out_to) = run_opts(
        BenchHarnessOpts {
            config: to_cfg,
            ..Default::default()
        },
        DT_60,
        500,
    );
    assert!(
        !out_to.is_valid
            && !out_to.exit_success
            && out_to.termination == TerminationStatus::ControlledTimeout
            && out_to
                .failure_codes
                .contains(&"controlled_timeout".to_owned())
    );

    let mut corr_cfg = render_cfg();
    corr_cfg.timeout_secs = 0.3;
    let (_, out_corr) = run_opts(
        BenchHarnessOpts {
            config: corr_cfg,
            visible_mesh: false,
            main_batches: 0,
            ..Default::default()
        },
        DT_60,
        100,
    );
    assert!(
        !out_corr.is_valid
            && !out_corr.exit_success
            && out_corr
                .failure_codes
                .contains(&"correctness_failure".to_owned())
    );
}

#[test]
fn gpu_pass_metrics_isolate_warmup_steady_and_moving_stages() {
    use bevy::diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath};

    let dir = TempBenchDir::new("gpu_pass_stages");
    let prof_path = dir.0.join("profiled.toml");
    let outcome_on = Arc::new(Mutex::new(None));
    let mut opts_on = BenchHarnessOpts::default();
    opts_on.config.steady_secs = 0.15;
    opts_on.config.write_artifacts = true;
    opts_on.config.output_path = Some(prof_path.clone());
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
                crate::diagnostics::BENCH_GPU_PHASE_TAG_PATH,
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
fn turnaround_and_root_jitter_stages_report_delivery_probes_and_csv_roundtrip() {
    let dir = TempBenchDir::new("turnaround_jitter_roundtrip");
    let report_path = dir.0.join("ta_rj.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Turnaround, BenchStage::RootJitter],
            4,
            None,
        ),
        ..Default::default()
    };
    opts.config.min_moving_samples = 100;
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());
    let view_cfg = opts.config.view_config;

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    let mut inj_lru = false;
    for _ in 0..3_500 {
        let (stage, phase, catch_anchor) = {
            let r = app.world().resource::<BenchRunner>();
            (r.current_stage(), r.phase, r.probe.catch_up_anchor_pos_m)
        };
        if phase == BenchPhase::Done {
            break;
        }
        if stage == Some(BenchStage::RootJitter) && phase == BenchPhase::MovingMeasure && !inj_lru {
            app.world_mut()
                .resource_mut::<WorldSyncState>()
                .gpu_lru_restores_total += 7;
            inj_lru = true;
        }
        if phase == BenchPhase::CatchUpMeasure
            && let Some(anchor) = catch_anchor
        {
            seed_mock_probe_coverage(&mut app, anchor, view_cfg);
        }
        step_dt(&mut app, DT_60);
    }
    assert!(inj_lru);
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let parsed = parse_toml(&report_path);
    assert_eq!(parsed["meta"]["warmup_included"].as_bool(), Some(false));
    assert!(parsed["stages"].get("warmup").is_none());
    assert!(parsed["stages"].get("steady").is_none());

    let ta = &parsed["stages"]["turnaround"];
    assert!(
        (384.0..385.5).contains(
            &ta["outbound"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap()
        )
    );
    assert!(
        (384.0..385.5).contains(
            &ta["return_leg"]["route"]["actual_lap_distance_m"]
                .as_float()
                .unwrap()
        )
    );
    assert_eq!(ta["delivery_probe"]["global_settled"].as_bool(), Some(true));
    assert_eq!(
        ta["delivery_probe"]["coverage_recovered"].as_bool(),
        Some(true)
    );

    let rj = &parsed["stages"]["root_jitter"];
    assert_eq!(
        rj["delivery_probe"]["boundary_crossings"].as_integer(),
        Some(ROOT_JITTER_CROSSINGS as i64)
    );
    assert_eq!(
        rj["delivery_probe"]["gpu_lru_restores_during_move"].as_integer(),
        Some(7)
    );
    assert_eq!(
        rj["delivery_probe"]["coverage_recovered"].as_bool(),
        Some(true)
    );

    let csv_text = fs::read_to_string(out.raw_samples_path.unwrap()).unwrap();
    assert!(
        csv_text
            .lines()
            .skip(1)
            .any(|l| l.starts_with("turnaround,outbound,"))
    );
    assert!(
        csv_text
            .lines()
            .skip(1)
            .any(|l| l.starts_with("turnaround,return,"))
    );
    assert!(
        csv_text
            .lines()
            .skip(1)
            .any(|l| l.starts_with("root_jitter,moving,"))
    );
    assert!(
        csv_text
            .lines()
            .skip(1)
            .any(|l| l.starts_with("root_jitter,catch_up,"))
    );
}

#[test]
fn spatial_probe_classifies_all_four_states_against_real_streamer() {
    use world::{LodQuality, LodViewParams};

    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    );
    let mut sync = WorldSyncState::new(false);
    let view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 3,
    };
    streamer.update_view(view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    let mut surface_l0 = None;
    for ev in events.drain(..) {
        if let WorldEvent::MeshReady { coord, geometry } = &ev
            && coord.level == 0
            && !geometry.is_empty()
            && surface_l0.is_none()
        {
            surface_l0 = Some((coord.coord, Arc::clone(geometry)));
        }
        sync.test_apply_mesh_event(ev, false);
    }
    sync.test_sync_from_streamer(&streamer);
    let (l0_c, geom_arc) = surface_l0.expect("real streamer yields non-empty L0 surface chunk");
    let surface_pt = [
        (l0_c.x as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
        (l0_c.y as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
        (l0_c.z as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
    ];

    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::TargetPrecisionReady
    );
    assert_eq!(
        sync.probe_spatial_point([8.0, 84.0, 8.0], Some(&streamer)),
        SpatialProbeStatus::ValidEmptyAir
    );
    let l1_parent = LodCoord::l0(l0_c).parent();
    sync.seed_test_installed_bytes(l1_parent, 4096);
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::MissingOrOverlapping
    );
    sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(LodCoord::l0(l0_c)), false);
    sync.test_apply_mesh_event(
        WorldEvent::MeshReady {
            coord: LodCoord::l0(l0_c),
            geometry: geom_arc,
        },
        true,
    );
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::ValidParentFallback
    );
    sync.test_apply_mesh_event(WorldEvent::MeshUnloaded(l1_parent), false);
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::MissingOrOverlapping
    );
    assert_eq!(sync.test_drain_pending_installs(1), 1);
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::TargetPrecisionReady
    );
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
        let root = temp.0.join(name);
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
fn bench_meta_records_complete_effective_settings_snapshot_in_toml_roundtrip() {
    let dir = TempBenchDir::new("effective_settings_snapshot");
    let report_path = dir.0.join("snapshot.toml");

    let mut opts = BenchHarnessOpts {
        window_res: Some((1920, 1080)),
        resolved_present_mode: Some(ResolvedPresentMode::Immediate),
        with_camera_plugin: true,
        ..Default::default()
    };
    opts.config = BenchConfig::for_suite(BenchSuite::Render, 3, None);
    opts.config.warmup_secs = 0.05;
    opts.config.warmup_min_frames = 2;
    opts.config.steady_secs = 0.1;
    relax_test_duration_floors(&mut opts.config);
    opts.config.expected_resolution = Some((1920, 1080));
    opts.config.view_config = ViewConfig {
        radius_chunks: 6,
        lod_max: 3,
        lod_quality: world::LodQuality::High,
    };
    opts.config.render_scale = RenderScale::Scale75;
    opts.config.anti_aliasing = AntiAliasing::Msaa4x;
    opts.config.vsync_requested = false;
    opts.config.max_fps_requested = MaxFps::UNLIMITED;
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());

    let (_, out) = run_opts(opts, DT_60, 600);
    assert!(out.is_valid && out.exit_success, "{:?}", out.failure_codes);

    let parsed = parse_toml(&report_path);
    let meta = &parsed["meta"];
    assert_eq!(meta["radius_chunks"].as_integer(), Some(6));
    assert_eq!(meta["lod_max"].as_integer(), Some(3));
    assert_eq!(meta["lod_quality"].as_str(), Some("High"));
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
        resolve_present_mode_from_supported(PresentMode::AutoNoVsync, &[ResolvedPresentMode::Fifo],),
        ResolvedPresentMode::Fifo
    );
    assert_eq!(
        resolve_present_mode_from_supported(PresentMode::AutoNoVsync, &[]),
        ResolvedPresentMode::Unknown
    );

    let mk_render_opts = |resolved: ResolvedPresentMode, path: PathBuf| {
        let mut opts = BenchHarnessOpts {
            resolved_present_mode: Some(resolved),
            ..Default::default()
        };
        opts.config = BenchConfig::for_suite(BenchSuite::Render, 4, None);
        opts.config.warmup_secs = 0.03;
        opts.config.warmup_min_frames = 2;
        opts.config.steady_secs = 0.1;
        relax_test_duration_floors(&mut opts.config);
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(path);
        opts
    };

    // 1a. AutoNoVsync -> Immediate / Mailbox 通过单一严格门槛。
    for (tag, resolved) in [
        ("immediate", ResolvedPresentMode::Immediate),
        ("mailbox", ResolvedPresentMode::Mailbox),
    ] {
        let path = dir.0.join(format!("autonovsync_{tag}.toml"));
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
    let fifo_path = dir.0.join("fifo_fallback.toml");
    let (_, fifo_out) = run_opts(
        mk_render_opts(ResolvedPresentMode::Fifo, fifo_path.clone()),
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
    let unknown_path = dir.0.join("unknown.toml");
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
    let fps_path = dir.0.join("fps_cap.toml");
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
    let reconfig_path = dir.0.join("reconfig_fifo.toml");
    let outcome_rc = Arc::new(Mutex::new(None));
    let mut rc_opts = mk_render_opts(ResolvedPresentMode::Immediate, reconfig_path.clone());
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
    let report_path = dir.0.join("u64_max_seed.toml");
    let mut opts3 = BenchHarnessOpts::default();
    opts3.config.world_seed_requested = u64::MAX;
    opts3.config.start_yaw = -2.15;
    opts3.config.start_pitch = -0.37;
    opts3.config.write_artifacts = true;
    opts3.config.output_path = Some(report_path.clone());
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
fn controlled_delayed_delivery_exposes_backlog_degraded_probes_and_catch_up_latency() {
    use world::{LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator};

    #[derive(Resource)]
    struct ControlledStreamDriver {
        delayed_mode: bool,
        stage: u8,
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "受控流式测试驱动系统需同步访问相机、视距、流式宿主与同步队列"
    )]
    fn drive_controlled_stream(
        runner: Res<BenchRunner>,
        cam_state: Res<CameraState>,
        view_config: Res<ViewConfig>,
        camera: Single<&Transform, With<FlyCamera>>,
        telemetry: Res<SharedRenderTelemetry>,
        mut driver: ResMut<ControlledStreamDriver>,
        mut host: NonSendMut<StreamerHost>,
        mut sync: ResMut<WorldSyncState>,
    ) {
        let Some(streamer) = host.streamer.as_mut() else {
            return;
        };
        let apply_view = |streamer: &mut WorldStreamer,
                          sync: &mut WorldSyncState,
                          pos: [f32; 3],
                          defer: bool| {
            let view = LodViewParams {
                camera_pos: pos,
                camera_forward: [0.0, 0.0, -1.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 720.0,
                max_lod: view_config.lod_max,
                quality: view_config.lod_quality,
                root_radius: view_config.radius_chunks,
            };
            streamer.update_view(view);
            let mut events = Vec::new();
            streamer.wait_until_idle(&mut events);
            for ev in events {
                sync.test_apply_mesh_event(ev, defer);
            }
            sync.test_sync_from_streamer(streamer);
        };

        let cam_pos = cam_state.world_meters_f32(camera.translation);
        match runner.phase {
            BenchPhase::ColdLoad if driver.stage == 0 => {
                apply_view(streamer, &mut sync, cam_pos, false);
                driver.stage = 1;
            }
            BenchPhase::OutboundMeasure
                if driver.stage == 1 && runner.outbound_mv.lap_distance_m >= 360.0 =>
            {
                apply_view(streamer, &mut sync, cam_pos, driver.delayed_mode);
                driver.stage = 2;
            }
            BenchPhase::ReturnMeasure
                if driver.stage == 2 && runner.return_mv.lap_distance_m >= 270.0 =>
            {
                if driver.delayed_mode {
                    sync.test_drain_pending_installs(usize::MAX);
                }
                apply_view(streamer, &mut sync, cam_pos, false);
                driver.stage = 3;
            }
            BenchPhase::ReturnMeasure
                if driver.stage == 3 && runner.return_mv.lap_distance_m >= 360.0 =>
            {
                apply_view(streamer, &mut sync, cam_pos, driver.delayed_mode);
                driver.stage = 4;
            }
            BenchPhase::CatchUpMeasure if driver.delayed_mode => {
                sync.test_drain_pending_installs(2);
                sync.test_sync_from_streamer(streamer);
            }
            _ => {}
        }
        telemetry
            .0
            .update_published_metrics(|m| m.gpu_ready_meshes = sync.visible_mesh_count());
    }

    let dir = TempBenchDir::new("delayed_vs_normal");
    let run_case = |tag: &str, delayed_mode: bool, move_dt_ns: u64| -> toml::Value {
        let report_path = dir.0.join(format!("{tag}.toml"));
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Turnaround],
                1,
                Some(48.0),
            ),
            ..Default::default()
        };
        opts.config.view_config = ViewConfig {
            radius_chunks: 4,
            lod_max: 1,
            lod_quality: LodQuality::Low,
        };
        relax_test_duration_floors(&mut opts.config);
        opts.config.min_moving_samples = 100;
        opts.config.expected_resolution = Some((1280, 720));
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());

        let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
        let generator = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let streamer = WorldStreamer::new(
            generator,
            StreamerConfig {
                max_lod: 1,
                ..StreamerConfig::default()
            },
        );
        app.insert_non_send(StreamerHost::from_streamer(streamer))
            .insert_resource(ControlledStreamDriver {
                delayed_mode,
                stage: 0,
            })
            .add_systems(Update, drive_controlled_stream.in_set(ClientStep::Stream));
        app.world_mut()
            .resource_mut::<WorldSyncState>()
            .test_apply_mesh_event(
                world::WorldEvent::MeshUnloaded(LodCoord::new(0, ChunkCoord::new(0, 0, 0))),
                false,
            );
        app.world_mut()
            .resource_mut::<BenchRunner>()
            .test_assume_settled = false;

        for _ in 0..4_000 {
            let phase = app.world().resource::<BenchRunner>().phase;
            if phase == BenchPhase::Done {
                break;
            }
            let dt = match phase {
                BenchPhase::OutboundMeasure | BenchPhase::ReturnMeasure => move_dt_ns,
                _ => 12_000_000,
            };
            step_dt(&mut app, dt);
        }
        let out = outcome.lock().unwrap().take().unwrap();
        assert!(
            out.is_valid && out.exit_success,
            "{tag} failed: {:?}",
            out.failure_codes
        );
        parse_toml(&report_path)
    };

    let normal = run_case("normal", false, 12_000_000);
    let delayed = run_case("delayed", true, 6_000_000);

    let normal_p50 = normal["stages"]["turnaround"]["moving"]["frame_time_ms"]["p50_ms"]
        .as_float()
        .unwrap();
    let delayed_p50 = delayed["stages"]["turnaround"]["moving"]["frame_time_ms"]["p50_ms"]
        .as_float()
        .unwrap();
    assert!(
        delayed_p50 < normal_p50,
        "delayed must appear faster in frame time ({delayed_p50} vs {normal_p50})"
    );

    let n_dp = &normal["stages"]["turnaround"]["delivery_probe"];
    let d_dp = &delayed["stages"]["turnaround"]["delivery_probe"];
    assert_eq!(
        n_dp["outbound_end"]["unfinished_work_total"].as_integer(),
        Some(0)
    );
    assert_eq!(
        n_dp["return_end"]["unfinished_work_total"].as_integer(),
        Some(0)
    );
    assert_eq!(
        n_dp["return_end"]["spatial_demand"]["undelivered_target_chunks"].as_integer(),
        Some(0)
    );
    assert_eq!(
        n_dp["return_end"]["spatial_probes"]["missing_or_overlapping"].as_integer(),
        Some(0)
    );
    assert_eq!(
        n_dp["return_end"]["spatial_probes"]["valid_parent_fallback"].as_integer(),
        Some(0)
    );
    assert!(
        n_dp["return_end"]["spatial_probes"]["target_precision_ready"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        n_dp["return_end"]["spatial_probes"]["valid_empty_air"]
            .as_integer()
            .unwrap()
            > 0
    );

    assert!(
        d_dp["outbound_end"]["unfinished_work_total"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["outbound_end"]["pipeline"]["pending_install"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["outbound_end"]["spatial_probes"]["missing_or_overlapping"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["unfinished_work_total"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["pipeline"]["pending_install"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["pipeline"]["superseded"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["spatial_demand"]["undelivered_target_chunks"]
            .as_integer()
            .unwrap()
            > 0
    );
    assert!(
        d_dp["return_end"]["spatial_probes"]["valid_parent_fallback"]
            .as_integer()
            .unwrap()
            > 0
    );

    let n_cov = n_dp["coverage_recovery_ms"].as_float().unwrap();
    let n_settle = n_dp["global_settle_ms"].as_float().unwrap();
    let d_cov = d_dp["coverage_recovery_ms"].as_float().unwrap();
    let d_settle = d_dp["global_settle_ms"].as_float().unwrap();
    assert!(d_cov > n_cov, "d_cov={d_cov} must exceed n_cov={n_cov}");
    assert!(
        d_settle > n_settle,
        "d_settle={d_settle} must exceed n_settle={n_settle}"
    );
    assert!(d_settle >= d_cov, "d_settle={d_settle} < d_cov={d_cov}");

    assert_eq!(
        d_dp["catch_up_end"]["unfinished_work_total"].as_integer(),
        Some(0)
    );
    assert_eq!(
        d_dp["catch_up_end"]["spatial_probes"]["valid_parent_fallback"].as_integer(),
        Some(0)
    );
    assert_eq!(
        d_dp["catch_up_end"]["spatial_probes"]["missing_or_overlapping"].as_integer(),
        Some(0)
    );
    assert_eq!(d_dp["coverage_recovered"].as_bool(), Some(true));
    assert_eq!(d_dp["global_settled"].as_bool(), Some(true));
}

#[test]
fn spatial_probe_rejects_dropped_non_empty_chunk_and_distinguishes_air_from_solid() {
    use world::{LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator};

    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let mut streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    );
    let mut sync = WorldSyncState::new(false);
    let view = LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 3,
    };
    streamer.update_view(view);
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    let mut surface_l0 = None;
    for ev in events.drain(..) {
        if let world::WorldEvent::MeshReady { coord, geometry } = &ev
            && coord.level == 0
            && !geometry.is_empty()
            && surface_l0.is_none()
        {
            surface_l0 = Some(coord.coord);
        }
        sync.test_apply_mesh_event(ev, false);
    }
    sync.test_sync_from_streamer(&streamer);
    let l0_c = surface_l0.expect("real streamer must yield a non-empty L0 surface chunk");
    let surface_pt = [
        (l0_c.x as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
        (l0_c.y as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
        (l0_c.z as f32 + 0.5) * crate::mesh_pack::CHUNK_SIZE_METERS,
    ];

    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::TargetPrecisionReady
    );
    sync.test_apply_mesh_event(world::WorldEvent::MeshUnloaded(LodCoord::l0(l0_c)), false);
    assert!(sync.is_settled());
    assert_eq!(
        sync.probe_spatial_point(surface_pt, Some(&streamer)),
        SpatialProbeStatus::MissingOrOverlapping
    );

    assert_eq!(
        sync.probe_spatial_point([8.0, 84.0, 8.0], Some(&streamer)),
        SpatialProbeStatus::ValidEmptyAir
    );
    assert_eq!(
        sync.probe_spatial_point([8.0, -40.0, 8.0], Some(&streamer)),
        SpatialProbeStatus::TargetPrecisionReady
    );

    let empty_sync = WorldSyncState::new(false);
    assert_eq!(
        empty_sync.probe_spatial_point([8.0, 80.0, 8.0], None),
        SpatialProbeStatus::MissingOrOverlapping
    );
    assert_eq!(
        empty_sync.probe_spatial_point([8.0, 4.0, 8.0], None),
        SpatialProbeStatus::MissingOrOverlapping
    );
}

#[test]
fn spatial_probe_respects_persisted_edit_in_uniform_sky_chunk_outside_desired() {
    use voxel::BlockId;
    use world::{
        LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator, WorldStorage,
    };

    let dir = TempBenchDir::new("persisted_sky_probe");
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let sky_coord = ChunkCoord::new(0, 20, 0);
    assert!(generator.is_chunk_uniform_sky(sky_coord));

    let storage = Arc::new(
        WorldStorage::create_new(
            &dir.0,
            world::WorldMeta::with_seed(TerrainConfig::default().seed),
        )
        .unwrap(),
    );
    let mut editor = generator.generate_chunk(sky_coord).edit();
    let local = LocalPos::new(4, 4, 4).unwrap();
    editor.set_block(local.index(), BlockId(1));
    storage.mark_dirty(sky_coord, Arc::new(editor.finish()));
    storage.flush().unwrap();

    let mut streamer = WorldStreamer::with_storage(
        generator,
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
        Arc::clone(&storage),
    );
    streamer.update_view(LodViewParams {
        camera_pos: [8.0, 15.5, 8.0],
        camera_forward: [0.0, 0.0, -1.0],
        fov_y_rad: std::f32::consts::FRAC_PI_4,
        viewport_height_px: 720.0,
        max_lod: 1,
        quality: LodQuality::Low,
        root_radius: 3,
    });
    let mut events = Vec::new();
    streamer.wait_until_idle(&mut events);
    let sync = WorldSyncState::new(false);

    assert!(streamer.chunk(sky_coord).is_none());
    let edited_pt = [2.25_f32, 322.25_f32, 2.25_f32];
    let (desired, _, _, _, is_point_air) = streamer.probe_point_coverage(edited_pt);
    assert!(desired.is_none());
    assert!(!is_point_air);
    assert_eq!(
        sync.probe_spatial_point(edited_pt, Some(&streamer)),
        SpatialProbeStatus::MissingOrOverlapping
    );

    let clean_sky_pt = [2.25_f32, 338.25_f32, 2.25_f32];
    let (clean_desired, _, _, _, clean_air) = streamer.probe_point_coverage(clean_sky_pt);
    assert!(clean_desired.is_none());
    assert!(clean_air);
    assert_eq!(
        sync.probe_spatial_point(clean_sky_pt, Some(&streamer)),
        SpatialProbeStatus::ValidEmptyAir
    );

    streamer.shutdown().unwrap();
}

#[test]
fn settled_but_never_recovered_catch_up_keeps_recovery_none_and_fails_validity() {
    use world::{LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator};

    #[derive(Resource, Default)]
    struct DropSurfaceDriver {
        stage: u8,
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "测试驱动系统需同步访问相机、视距、流式宿主与同步队列"
    )]
    fn drive_dropped_surface(
        runner: Res<BenchRunner>,
        cam_state: Res<CameraState>,
        view_config: Res<ViewConfig>,
        camera: Single<&Transform, With<FlyCamera>>,
        telemetry: Res<SharedRenderTelemetry>,
        mut driver: ResMut<DropSurfaceDriver>,
        mut host: NonSendMut<StreamerHost>,
        mut sync: ResMut<WorldSyncState>,
    ) {
        let Some(streamer) = host.streamer.as_mut() else {
            return;
        };
        let cam_pos = cam_state.world_meters_f32(camera.translation);
        let update_all = |streamer: &mut WorldStreamer, sync: &mut WorldSyncState| {
            let view = LodViewParams {
                camera_pos: cam_pos,
                camera_forward: [0.0, 0.0, -1.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 720.0,
                max_lod: view_config.lod_max,
                quality: view_config.lod_quality,
                root_radius: view_config.radius_chunks,
            };
            streamer.update_view(view);
            let mut events = Vec::new();
            streamer.wait_until_idle(&mut events);
            for ev in events {
                sync.test_apply_mesh_event(ev, false);
            }
            sync.test_sync_from_streamer(streamer);
        };
        if runner.phase == BenchPhase::ColdLoad && driver.stage == 0 {
            update_all(streamer, &mut sync);
            driver.stage = 1;
        } else if runner.phase == BenchPhase::ReturnMeasure
            && driver.stage == 1
            && runner.return_mv.lap_distance_m >= 360.0
        {
            update_all(streamer, &mut sync);
            for pt in build_spatial_probe_points(cam_pos, *view_config) {
                if pt[1] >= 48.0 {
                    continue;
                }
                let c = ChunkCoord::new(
                    (pt[0] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    (pt[1] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    (pt[2] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                );
                sync.test_apply_mesh_event(world::WorldEvent::MeshUnloaded(LodCoord::l0(c)), false);
            }
            driver.stage = 2;
        }
        telemetry
            .0
            .update_published_metrics(|m| m.gpu_ready_meshes = sync.visible_mesh_count());
    }

    let dir = TempBenchDir::new("settled_unrecovered");
    let report_path = dir.0.join("unrecovered.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Turnaround],
            1,
            Some(48.0),
        ),
        ..Default::default()
    };
    opts.config.view_config = ViewConfig {
        radius_chunks: 4,
        lod_max: 1,
        lod_quality: LodQuality::Low,
    };
    relax_test_duration_floors(&mut opts.config);
    opts.config.min_moving_samples = 100;
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    let generator = TerrainGenerator::new(TerrainConfig {
        caves: false,
        ..TerrainConfig::default()
    });
    let streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    );
    app.insert_non_send(StreamerHost::from_streamer(streamer))
        .init_resource::<DropSurfaceDriver>()
        .add_systems(Update, drive_dropped_surface.in_set(ClientStep::Stream));
    app.world_mut()
        .resource_mut::<WorldSyncState>()
        .test_apply_mesh_event(
            world::WorldEvent::MeshUnloaded(LodCoord::new(0, ChunkCoord::new(0, 0, 0))),
            false,
        );
    app.world_mut()
        .resource_mut::<BenchRunner>()
        .test_assume_settled = false;

    run_until_done(&mut app, DT_60, 3_000);
    let out = outcome.lock().unwrap().take().unwrap();
    assert!(!out.is_valid && !out.exit_success);
    assert_eq!(out.termination, TerminationStatus::CorrectnessFailed);
    assert!(
        out.failure_codes
            .contains(&"unrecovered_coverage".to_owned()),
        "expected unrecovered_coverage in {:?}",
        out.failure_codes
    );

    let parsed = parse_toml(&report_path);
    let dp = &parsed["stages"]["turnaround"]["delivery_probe"];
    assert!(
        dp.get("coverage_recovery_ms").is_none(),
        "coverage_recovery_ms must stay None when probes never recover"
    );
    assert_eq!(dp["coverage_recovered"].as_bool(), Some(false));
    assert_eq!(dp["global_settled"].as_bool(), Some(true));
    assert!(
        dp["catch_up_end"]["spatial_probes"]["missing_or_overlapping"]
            .as_integer()
            .unwrap()
            >= 1
    );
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
    let report_path = dir.0.join("default_cfg.toml");
    let mut opts = BenchHarnessOpts::default();
    opts.config.steady_secs = 0.1;
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());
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
    let mut wu_opts = BenchHarnessOpts {
        config: BenchConfig::for_stages("custom".to_owned(), vec![BenchStage::Warmup], 4, None),
        ..Default::default()
    };
    wu_opts.config.warmup_secs = 0.03;
    wu_opts.config.warmup_min_frames = 2;
    relax_test_duration_floors(&mut wu_opts.config);
    wu_opts.config.expected_resolution = Some((1280, 720));
    wu_opts.config.write_artifacts = false;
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
    let mt_path = dir.0.join("max_throughput.toml");
    let mut mt_opts = BenchHarnessOpts {
        config: BenchConfig::for_suite(BenchSuite::Render, 4, None),
        ..Default::default()
    };
    mt_opts.config.warmup_secs = 0.03;
    mt_opts.config.warmup_min_frames = 2;
    mt_opts.config.steady_secs = 0.1;
    relax_test_duration_floors(&mut mt_opts.config);
    mt_opts.config.max_throughput = true;
    mt_opts.config.expected_resolution = Some((1280, 720));
    mt_opts.config.write_artifacts = true;
    mt_opts.config.output_path = Some(mt_path.clone());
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

#[test]
fn persist_stage_b_blocking_clock_does_not_leak_into_next_stage_cold_load_and_enforces_timeout() {
    let dir = TempBenchDir::new("persist_clock_and_despawn");

    // 1. persist -> steady 跨阶段衔接：
    //    - 无同帧重复 despawn；
    //    - Stage B 阻塞时间准确计入 persist.wall_ms（>= Stage B 各子段之和），不泄漏到 steady.in_process_cold_load.wall_ms。
    let report_path = dir.0.join("persist_then_steady.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Persist, BenchStage::Steady],
            1,
            None,
        ),
        visible_mesh: false,
        ..Default::default()
    };
    opts.config.view_config = ViewConfig {
        radius_chunks: 2,
        lod_max: 1,
        lod_quality: world::LodQuality::Low,
    };
    opts.config.steady_secs = 0.05;
    relax_test_duration_floors(&mut opts.config);
    opts.config.edit_interval_frames = 1;
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());

    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::from_registry(TerrainConfig::default(), &content).unwrap();
    let streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    )
    .with_content(Arc::clone(&content));
    app.insert_non_send(StreamerHost::from_streamer(streamer))
        .add_systems(
            Update,
            drive_real_streamer_sync_test.in_set(ClientStep::Stream),
        );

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
    let to_path = dir.0.join("persist_post_stage_b_timeout.toml");
    let outcome_to = Arc::new(Mutex::new(None));
    let mut opts_to = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Persist, BenchStage::Steady],
            1,
            None,
        ),
        visible_mesh: false,
        ..Default::default()
    };
    opts_to.config.view_config = ViewConfig {
        radius_chunks: 2,
        lod_max: 1,
        lod_quality: world::LodQuality::Low,
    };
    opts_to.config.steady_secs = 0.05;
    relax_test_duration_floors(&mut opts_to.config);
    opts_to.config.edit_interval_frames = 1;
    opts_to.config.expected_resolution = Some((1280, 720));
    opts_to.config.write_artifacts = true;
    opts_to.config.output_path = Some(to_path.clone());

    let mut app_to = build_headless_bench_app(opts_to, Arc::clone(&outcome_to));
    let generator2 = TerrainGenerator::from_registry(TerrainConfig::default(), &content).unwrap();
    let streamer2 = WorldStreamer::new(
        generator2,
        StreamerConfig {
            max_lod: 1,
            ..StreamerConfig::default()
        },
    )
    .with_content(Arc::clone(&content));
    app_to
        .insert_non_send(StreamerHost::from_streamer(streamer2))
        .add_systems(
            Update,
            drive_real_streamer_sync_test.in_set(ClientStep::Stream),
        );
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
    let report_path = dir.0.join("persist_init_fail.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Warmup, BenchStage::Steady, BenchStage::Persist],
            4,
            None,
        ),
        ..Default::default()
    };
    opts.config.warmup_secs = 0.03;
    opts.config.warmup_min_frames = 2;
    opts.config.steady_secs = 0.05;
    relax_test_duration_floors(&mut opts.config);
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());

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

#[test]
fn render_batch_telemetry_epoch_and_frame_seq_gating_prevents_cross_stage_leakage() {
    let dir = TempBenchDir::new("render_batch_epoch_gating");
    let report_path = dir.0.join("epoch_gating.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Warmup, BenchStage::Steady, BenchStage::Straight],
            4,
            Some(48.0),
        ),
        ..Default::default()
    };
    opts.config.warmup_secs = 0.05;
    opts.config.warmup_min_frames = 3;
    opts.config.steady_secs = 0.15;
    opts.config.min_moving_samples = 10;
    relax_test_duration_floors(&mut opts.config);
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());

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
    let report_path = dir.0.join("delayed_csv.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_suite(BenchSuite::Render, 4, None),
        ..Default::default()
    };
    opts.config.warmup_secs = 0.05;
    opts.config.warmup_min_frames = 3;
    opts.config.steady_secs = 0.15;
    relax_test_duration_floors(&mut opts.config);
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());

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
fn explore_stage_advances_1500m_unidirectionally_with_catch_up_and_strict_toml_csv_alignment() {
    let dir = TempBenchDir::new("explore_stage_full");
    let report_path = dir.0.join("explore_custom.toml");
    let outcome = Arc::new(Mutex::new(None));
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Warmup, BenchStage::Explore],
            4,
            None,
        ),
        ..Default::default()
    };
    opts.config.warmup_secs = 0.05;
    opts.config.warmup_min_frames = 3;
    relax_test_duration_floors(&mut opts.config);
    opts.config.min_moving_samples = 100;
    opts.config.expected_resolution = Some((1280, 720));
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());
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
    let report_path = dir.0.join("explore_timeout.toml");
    let mut opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Explore],
            4,
            Some(48.0),
        ),
        ..Default::default()
    };
    relax_test_duration_floors(&mut opts.config);
    opts.config.timeout_secs = 10.0;
    opts.config.write_artifacts = true;
    opts.config.output_path = Some(report_path.clone());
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
    let mut uncov_opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Explore],
            4,
            Some(48.0),
        ),
        ..Default::default()
    };
    relax_test_duration_floors(&mut uncov_opts.config);
    uncov_opts.config.min_moving_samples = 100;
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
    let mut drift_opts = BenchHarnessOpts {
        config: BenchConfig::for_stages(
            "custom".to_owned(),
            vec![BenchStage::Explore],
            4,
            Some(48.0),
        ),
        window_res: Some((1280, 720)),
        ..Default::default()
    };
    relax_test_duration_floors(&mut drift_opts.config);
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
        let report_path = dir.0.join(format!("{tag}.toml"));
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Explore],
                4,
                Some(48.0),
            ),
            ..Default::default()
        };
        relax_test_duration_floors(&mut opts.config);
        opts.config.min_moving_samples = 100;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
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
        let report_path = dir.0.join(format!("{tag}.toml"));
        let outcome = Arc::new(Mutex::new(None));
        let mut opts = BenchHarnessOpts {
            config: BenchConfig::for_stages(
                "custom".to_owned(),
                vec![BenchStage::Explore],
                4,
                Some(48.0),
            ),
            ..Default::default()
        };
        relax_test_duration_floors(&mut opts.config);
        opts.config.min_moving_samples = 100;
        opts.config.write_artifacts = true;
        opts.config.output_path = Some(report_path.clone());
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
                    (first_pt[0] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    (first_pt[1] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
                    (first_pt[2] / crate::mesh_pack::CHUNK_SIZE_METERS).floor() as i64,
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
