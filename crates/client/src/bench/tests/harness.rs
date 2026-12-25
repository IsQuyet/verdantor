use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;

use bevy::app::AppExit;
use bevy::window::{PresentMode, WindowMode, WindowResolution};
use voxel::ChunkCoord;
use world::{
    LodCoord, LodQuality, LodViewParams, StreamerConfig, TerrainConfig, TerrainGenerator,
    WorldEvent, WorldStreamer, toml,
};

use super::super::*;
use crate::material::SharedTerrainMaterial;
use crate::world_sync::RenderTelemetry;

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
    pub(super) with_diag: bool,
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

    pub(super) fn real_streamer_stages(stages: Vec<BenchStage>, report_path: PathBuf) -> Self {
        let mut opts = Self::fast_stages(stages, 1, None, Some(report_path));
        opts.visible_mesh = false;
        opts.config.warmup_secs = 0.03;
        opts.config.warmup_min_frames = 2;
        opts.config.view_config = ViewConfig {
            radius_chunks: 2,
            lod_max: 1,
            lod_quality: LodQuality::Low,
        };
        opts
    }

    pub(super) fn turnaround_real_streamer(report_path: PathBuf) -> Self {
        let mut opts = Self::fast_stages(
            vec![BenchStage::Turnaround],
            1,
            Some(48.0),
            Some(report_path),
        );
        opts.config.view_config = ViewConfig {
            radius_chunks: 4,
            lod_max: 1,
            lod_quality: LodQuality::Low,
        };
        opts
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

pub(super) fn attach_real_streamer_sync(app: &mut App, max_lod: u8) {
    let content = ContentRegistry::builtin_core_arc();
    let generator = TerrainGenerator::from_registry(TerrainConfig::default(), &content).unwrap();
    let streamer = WorldStreamer::new(
        generator,
        StreamerConfig {
            max_lod,
            ..StreamerConfig::default()
        },
    )
    .with_content(content);
    app.insert_non_send(StreamerHost::from_streamer(streamer))
        .add_systems(
            Update,
            drive_real_streamer_sync_test.in_set(ClientStep::Stream),
        );
}

pub(super) fn attach_no_caves_lod1_streamer(app: &mut App) {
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
    app.insert_non_send(StreamerHost::from_streamer(streamer));
    app.world_mut()
        .resource_mut::<WorldSyncState>()
        .test_apply_mesh_event(
            WorldEvent::MeshUnloaded(LodCoord::new(0, ChunkCoord::new(0, 0, 0))),
            false,
        );
    app.world_mut()
        .resource_mut::<BenchRunner>()
        .test_assume_settled = false;
}

pub(super) fn setup_real_streamer_surface_probe() -> (
    WorldStreamer,
    WorldSyncState,
    ChunkCoord,
    Arc<mesher::SurfaceGeometry>,
    [f32; 3],
) {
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
    (streamer, sync, l0_c, geom_arc, surface_pt)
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
    let out = outcome.lock().unwrap().take().expect("bench outcome");
    (app, out)
}

pub(super) fn parse_toml(path: &Path) -> toml::Value {
    toml::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

pub(super) fn seed_mock_probe_coverage(
    app: &mut App,
    anchor_pos_m: [f32; 3],
    view_config: ViewConfig,
) {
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
            sync.apply_edit_immediately(
                streamer,
                &[],
                &[],
                &ready,
                &mut commands,
                &mut meshes,
                &mat,
                None,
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
