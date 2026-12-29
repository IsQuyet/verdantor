use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;

use bevy::app::AppExit;
use bevy::window::{PresentMode, WindowMode, WindowResolution};
use voxel::ChunkCoord;
use world::VoxelWorld;
use worldgen::TerrainConfig;

use super::super::*;
use renderer::arena::SharedTerrainArena;
use renderer::terrain_generator_from_registry;
use renderer::visual_streamer::{VisualStreamer, VisualStreamerConfig};
use renderer::world_sync::{ActiveVoxelWorld, RenderTelemetry, VisualHost};

pub(super) const DT_60: u64 = 16_666_667;

/// 仅限无头快速单元测试放宽合成时长/样本下限，生产 `BenchConfig` 始终强制 `single_strict` 下限。
pub(super) fn relax_test_duration_floors(cfg: &mut BenchConfig) {
    cfg.min_warmup_secs_floor = 0.0;
    cfg.min_steady_secs_floor = 0.0;
    cfg.min_steady_samples = 1;
}

pub(super) struct TempBenchDir(pub(super) PathBuf);

impl TempBenchDir {
    pub(super) fn new(tag: &str) -> Self {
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

    pub(super) fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempBenchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) struct BenchHarnessOpts {
    pub(super) config: BenchConfig,
    pub(super) focused: bool,
    pub(super) window_res: Option<(u32, u32)>,
    pub(super) resolved_present_mode: Option<ResolvedPresentMode>,
    pub(super) with_camera_plugin: bool,
    pub(super) pbr_stats: Option<PbrAtlasStats>,
    pub(super) visible_mesh: bool,
    pub(super) main_batches: usize,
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
        }
    }
}

impl BenchHarnessOpts {
    pub(super) fn with_report(mut self, report_path: PathBuf) -> Self {
        self.config.write_artifacts = true;
        self.config.output_path = Some(report_path);
        self
    }

    pub(super) fn fast_render(report_path: Option<PathBuf>) -> Self {
        let mut cfg = BenchConfig::for_suite(BenchSuite::Render, 4, None);
        cfg.warmup_secs = 0.03;
        cfg.warmup_min_frames = 2;
        cfg.steady_secs = 0.1;
        relax_test_duration_floors(&mut cfg);
        cfg.expected_resolution = Some((1280, 720));
        cfg.write_artifacts = report_path.is_some();
        cfg.output_path = report_path;
        Self {
            config: cfg,
            ..Default::default()
        }
    }

    pub(super) fn fast_stages(
        stages: Vec<BenchStage>,
        lod_max: u8,
        speed: Option<f32>,
        report_path: Option<PathBuf>,
    ) -> Self {
        let mut cfg = BenchConfig::for_stages("custom".to_owned(), stages, lod_max, speed);
        cfg.warmup_secs = 0.05;
        cfg.warmup_min_frames = 3;
        cfg.steady_secs = 0.05;
        relax_test_duration_floors(&mut cfg);
        cfg.min_moving_samples = 100;
        cfg.edit_interval_frames = 1;
        cfg.expected_resolution = Some((1280, 720));
        cfg.write_artifacts = report_path.is_some();
        cfg.output_path = report_path;
        Self {
            config: cfg,
            ..Default::default()
        }
    }
}

#[derive(Resource, Default)]
pub(super) struct StreamObserved {
    pub(super) samples: Vec<(BenchStage, BenchPhase, f32, usize)>,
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

/// 仅在无 GPU 渲染线程的无头单元测试中驱动真实 `VoxelWorld` + `VisualStreamer`（L0 平面）完成首帧交付与 `is_settled` 收敛。
fn drive_real_visual_sync_test(
    arena: Res<SharedTerrainArena>,
    cam_state: Res<CameraState>,
    camera: Single<&Transform, With<FlyCamera>>,
    telemetry: Res<SharedRenderTelemetry>,
    voxel_world: NonSend<ActiveVoxelWorld>,
    mut visual_host: NonSendMut<VisualHost>,
    mut sync: ResMut<WorldSyncState>,
) {
    let (Some(vworld), Some(streamer)) = (voxel_world.0.as_ref(), visual_host.streamer.as_mut())
    else {
        return;
    };
    let focus = cam_state.chunk_coord(camera.translation);
    if sync.last_focus.is_none() || sync.visible_mesh_count() == 0 {
        // 仅在冷载或世界重置后初始化最小充分真实 L0 网格，避免移动阶段每次跨块重复重造 27 块。
        let radii_and_spans: &[(i64, std::ops::RangeInclusive<i64>)] = &[(0, 0..=0), (1, -1..=1)];
        for &(root_radius, ref dy_range) in radii_and_spans {
            let view = renderer::LodViewParams {
                camera_pos: cam_state.world_meters_f32(camera.translation),
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                max_lod: 0,
                quality: LodQuality::Low,
                sse_threshold_override: None,
                root_radius,
            };
            streamer.update_view(vworld, view);
            let mut dirty_l0: Vec<ChunkCoord> = Vec::new();
            for dy in dy_range.clone() {
                for dz in -root_radius..=root_radius {
                    for dx in -root_radius..=root_radius {
                        if let Some(c) = focus.offset(dx, dy, dz) {
                            dirty_l0.push(c);
                        }
                    }
                }
            }
            let report = world::WorldEditReport {
                modified_voxels: 0,
                modified_chunks: Vec::new(),
                dirty_chunks: dirty_l0.clone(),
                affected_lods: Vec::new(),
                world_rev: vworld.world_rev(),
            };
            let lights = streamer.notify_world_edits(vworld, &report);
            sync.last_focus = Some(focus);
            sync.apply_edit_immediately(vworld, streamer, &lights, &dirty_l0, &arena, None);
            let mut rest = Vec::new();
            streamer.wait_until_idle(vworld, &mut rest);
            sync.apply_edit_immediately(vworld, streamer, &[], &[], &arena, None);
            if sync.visible_mesh_count() > 0 {
                break;
            }
        }
    }
    let visible = sync.visible_mesh_count();
    let gpu_bytes = sync.resident_gpu_bytes();
    telemetry.0.update_published_metrics(|m| {
        m.gpu_ready_meshes = visible;
        m.gpu_geom_bytes = gpu_bytes;
    });
}

fn build_test_flat_world(seed: u64) -> (BenchWorldRuntime, ActiveVoxelWorld, VisualHost) {
    let content = ContentRegistry::builtin_core_arc();
    let generator = terrain_generator_from_registry(
        TerrainConfig {
            seed,
            base_height: 16,
            relief: 0.0,
            caves: false,
            sea_level: -64,
            ..TerrainConfig::default()
        },
        &content,
    )
    .expect("构建无头测试地形生成器");
    let vworld = VoxelWorld::new(generator, content.emissive_rules());
    let streamer = VisualStreamer::new(
        generator,
        content,
        VisualStreamerConfig {
            max_in_flight_gen: 16,
            max_in_flight_mesh: 16,
            unload_hysteresis: 0,
            max_lod: 0,
        },
    );
    let mut host = VisualHost::empty();
    host.attach(streamer);
    (
        BenchWorldRuntime::new(seed),
        ActiveVoxelWorld(Some(vworld)),
        host,
    )
}

pub(super) fn build_headless_bench_app(
    opts: BenchHarnessOpts,
    outcome: Arc<Mutex<Option<BenchOutcome>>>,
) -> App {
    let mut app = App::new();
    let telemetry = Arc::new(RenderTelemetry::default());
    telemetry.clock_epoch.get_or_init(Instant::now);
    telemetry.update_published_metrics(|m| {
        m.main_opaque_batches = opts.main_batches;
        m.shadow_batches = 4;
        m.gpu_ready_meshes = 0;
        m.gpu_geom_bytes = 0;
    });

    let sync = WorldSyncState::new(opts.config.max_throughput);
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
                BenchScheduleStep::Move,
                RenderSyncStep::Rebase,
                RenderSyncStep::Stream,
                BenchScheduleStep::Edit,
                BenchScheduleStep::Hud,
            )
                .chain(),
        )
        .init_resource::<ButtonInput<KeyCode>>()
        .insert_resource(sync)
        .insert_resource(SharedTerrainArena::default())
        .insert_resource(SharedRenderTelemetry(telemetry))
        .insert_resource(opts.config.view_config)
        .insert_resource(CameraState::from_pose(
            false,
            initial_pos,
            opts.config.start_yaw,
            opts.config.start_pitch,
        ))
        .insert_resource(
            RenderScalePresenter::new(opts.config.render_scale)
                .with_anti_aliasing(opts.config.anti_aliasing),
        )
        .insert_resource(FramepaceSettings {
            limiter: max_fps_to_framepace_limiter(opts.config.max_fps_requested),
        })
        .insert_resource(StreamObserved::default());

    if let Some(pbr) = opts.pbr_stats {
        app.insert_resource(pbr);
    }

    if opts.with_camera_plugin {
        app.init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<bevy::input::mouse::AccumulatedMouseMotion>()
            .init_resource::<Assets<Image>>()
            .add_plugins(renderer::camera::CameraPlugin);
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

    let seed = opts.config.world_seed_requested;
    let visible_mesh = opts.visible_mesh;
    app.add_plugins(BenchPlugin {
        config: opts.config,
        content: ContentRegistry::builtin_core_arc(),
        outcome,
    })
    .add_systems(Update, observe_stream_step.in_set(RenderSyncStep::Stream));

    if visible_mesh {
        let (runtime, vworld_slot, visual_host) = build_test_flat_world(seed);
        app.insert_resource(runtime)
            .insert_non_send(vworld_slot)
            .insert_non_send(visual_host)
            .add_systems(
                Update,
                drive_real_visual_sync_test.in_set(RenderSyncStep::Stream),
            );
    }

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

    app.world_mut().resource_mut::<BenchRunner>().test_clock_ns = Some(0);
    app
}

pub(super) fn step_dt(app: &mut App, dt_ns: u64) {
    {
        let mut runner = app.world_mut().resource_mut::<BenchRunner>();
        runner.test_clock_ns = Some(runner.test_clock_ns.unwrap_or(0) + dt_ns);
    }
    app.update();
}

pub(super) fn run_until_done(app: &mut App, dt_ns: u64, max_steps: usize) {
    for _ in 0..max_steps {
        if app.world().resource::<BenchRunner>().phase == BenchPhase::Done {
            break;
        }
        step_dt(app, dt_ns);
    }
}

pub(super) fn run_opts(
    opts: BenchHarnessOpts,
    dt_ns: u64,
    max_steps: usize,
) -> (App, BenchOutcome) {
    let outcome = Arc::new(Mutex::new(None));
    let mut app = build_headless_bench_app(opts, Arc::clone(&outcome));
    run_until_done(&mut app, dt_ns, max_steps);
    let out = outcome
        .lock()
        .unwrap()
        .take()
        .expect("bench outcome produced");
    (app, out)
}

pub(super) fn parse_toml(path: &Path) -> toml::Value {
    toml::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}
