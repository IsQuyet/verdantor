use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::{PluginGroup, PluginsState},
    asset::RenderAssetUsages,
    camera::RenderTarget,
    core_pipeline::tonemapping::Tonemapping,
    input::keyboard::Key,
    log::LogPlugin,
    pbr::PbrPlugin,
    prelude::*,
    render::{
        RenderApp, RenderDebugFlags, RenderPlugin,
        mesh::RenderMesh,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_asset::RenderAssets,
        render_resource::{CachedPipelineState, PipelineCache, TextureFormat},
        renderer::RenderDevice,
        settings::RenderCreation,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::{ExitCondition, PrimaryWindow},
    winit::WinitPlugin,
};
use render::{
    ContentGpuLimits, NaturalChunk, NaturalScene, ShadingMode, TerrainPlugin, TerrainResources,
};
use replica::{ClientSession, install_client};
use space::ChunkKey;
use world_state::WorldRun;

use super::{
    headless::APPLICATION_RUN,
    input_events::{press_left, press_right, tap},
    lifecycle_support::{await_mode, await_position, lifecycle_options},
    smooth_edit::{aim_at_seam, await_saved_display, presentation},
    waiting::{WaitGuard, WaitState},
};
use crate::{
    application::finish_shutdown,
    camera::{self, FlyCamera},
    config::{CONTENT_GPU_BYTES, CONTENT_GPU_VERSIONS, ContentInput, Options, ViewDistance},
    retirement::RetirementWorker,
    runtime::{self, ClientRuntime, ClientWork, GROUP, ShutdownReport},
    startup::{Integrated, start},
    world_owner::WorldOwner,
    world_switch::{self, RestartRequest, WorldScene, WorldSwitch},
};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;
const GPU_WAIT: Duration = Duration::from_secs(45);

#[derive(Debug, PartialEq, Eq)]
pub(super) struct FramePixels {
    pub(super) nonblack: usize,
    pub(super) digest: blake3::Hash,
}

#[derive(Resource, Default)]
struct PendingImage(Option<FramePixels>);

pub(super) struct RestartGpu {
    // 断言展开时先打开回收器屏障，再析构 App 和外层所有者。
    release_cpu: mpsc::Sender<()>,
    pub(super) app: App,
    owner: WorldOwner,
    completed: mpsc::Receiver<ShutdownReport>,
    target: Handle<Image>,
}

pub(super) fn offscreen_app(render_creation: RenderCreation) -> App {
    offscreen_app_with_debug(render_creation, RenderDebugFlags::empty())
}

pub(super) fn offscreen_app_with_debug(
    render_creation: RenderCreation,
    debug_flags: RenderDebugFlags,
) -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(RenderPlugin {
                render_creation,
                synchronous_pipeline_compilation: true,
                debug_flags,
            })
            .set(PbrPlugin {
                debug_flags,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>()
            .disable::<LogPlugin>(),
    );
    app.add_plugins(TerrainPlugin);
    let mut wait = WaitGuard::new("离屏渲染器初始化", GPU_WAIT);
    while app.plugins_state() == PluginsState::Adding {
        wait.check(Instant::now(), WaitState::Pending, || app.plugins_state());
        bevy::tasks::tick_global_task_pools_on_main_thread();
        thread::sleep(Duration::from_millis(1));
    }
    app.finish();
    app.cleanup();
    assert!(app.get_sub_app(RenderApp).is_some());
    app
}

impl RestartGpu {
    fn new() -> Self {
        let options = Options {
            content: ContentInput::Packs(vec![
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
            ]),
            view_distance: ViewDistance::new(16.0).unwrap(),
            shading: ShadingMode::Geometry,
            ..Options::parse([]).unwrap().unwrap()
        };
        Self::with_options(&options)
    }

    pub(super) fn with_options(options: &Options) -> Self {
        let (
            factory,
            Integrated {
                connection,
                connector,
                display,
                host,
                ..
            },
        ) = start(options).unwrap();
        let mut app = offscreen_app(RenderCreation::default());
        let device_limits = app.world().resource::<RenderDevice>().limits();
        let limits = ContentGpuLimits::new(
            NonZeroUsize::try_from(CONTENT_GPU_BYTES).unwrap(),
            NonZeroUsize::try_from(CONTENT_GPU_VERSIONS).unwrap(),
            &device_limits,
        )
        .unwrap();
        let settings = WorldScene::new(options).unwrap();
        app.insert_resource(settings.create(&display));
        let (runtime, completed) =
            ClientRuntime::new_connected(display, options, connector, connection.receipt);
        app.insert_resource(runtime)
            .insert_resource(TerrainResources::new(limits))
            .insert_resource(ClearColor(Color::BLACK))
            .insert_resource(GlobalAmbientLight {
                brightness: 600.0,
                ..default()
            })
            .init_resource::<PendingImage>();
        app.world_mut().spawn((
            DirectionalLight {
                illuminance: 15_000.0,
                ..default()
            },
            Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.8, -0.5, 0.0)),
        ));
        install_client(&mut app, connection.session).unwrap();
        camera::install(&mut app);
        runtime::install(&mut app);
        // 16 m 夹具把两次订阅都放在地表所在的原点区块附近；不同观察角度便于比对回读。
        app.add_systems(
            Update,
            aim_replacement_camera
                .after(ClientWork::Navigate)
                .before(ClientWork::Demand),
        );
        let (worker, release_cpu) = RetirementWorker::start_paused().unwrap();
        let owner = WorldOwner::new(host, factory, worker);
        let release_cpu = release_cpu;
        world_switch::install(&mut app, owner.clone(), settings);
        let mut image =
            Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8UnormSrgb, None);
        image.asset_usage = RenderAssetUsages::RENDER_WORLD;
        let target = app.world_mut().resource_mut::<Assets<Image>>().add(image);
        app.update();
        let world = app.world_mut();
        let camera = world
            .query_filtered::<Entity, With<FlyCamera>>()
            .single(world)
            .unwrap();
        world.entity_mut(camera).insert((
            RenderTarget::Image(target.clone().into()),
            Msaa::Off,
            Tonemapping::None,
            Transform::from_xyz(6.0, 8.0, 12.0).looking_at(Vec3::new(0.0, -4.0, 0.0), Vec3::Y),
        ));
        Self {
            release_cpu,
            app,
            owner,
            completed,
            target,
        }
    }

    pub(super) fn capture_when(
        &mut self,
        label: &'static str,
        accepts: impl Fn(&App, &FramePixels) -> bool,
    ) -> FramePixels {
        self.capture_checked(label, |_| {}, accepts)
    }

    pub(super) fn capture_checked(
        &mut self,
        label: &'static str,
        mut check: impl FnMut(&App),
        accepts: impl Fn(&App, &FramePixels) -> bool,
    ) -> FramePixels {
        let mut wait = WaitGuard::new(label, GPU_WAIT);
        loop {
            self.app
                .world_mut()
                .spawn(Screenshot::image(self.target.clone()))
                .observe(store_pixels);
            loop {
                check(&self.app);
                self.app.update();
                check(&self.app);
                self.assert_renderer_healthy();
                let frame = self.app.world_mut().resource_mut::<PendingImage>().0.take();
                if let Some(frame) = frame {
                    if accepts(&self.app, &frame) {
                        return frame;
                    }
                    wait.check(Instant::now(), WaitState::Pending, || {
                        (Some(frame), self.scene_stats())
                    });
                    break;
                }
                wait.check(Instant::now(), WaitState::Pending, || {
                    (None, self.scene_stats())
                });
                thread::sleep(Duration::from_millis(1));
            }
        }
    }

    pub(super) fn resume_retirement(&self) {
        self.release_cpu.send(()).unwrap();
    }

    pub(super) fn shutdown(self) {
        drop(self.app);
        assert!(finish_shutdown(self.owner, &self.completed).is_ok());
    }

    fn assert_renderer_healthy(&self) {
        assert!(
            self.app.should_exit().is_none(),
            "离屏客户端在回读前已请求退出"
        );
        if let Some(notice) = self
            .app
            .world()
            .resource::<WorldSwitch>()
            .notice(false, &player_controls::Bindings::default())
        {
            assert!(
                !matches!(
                    self.app.world().resource::<WorldSwitch>(),
                    WorldSwitch::Failed { .. }
                ),
                "{notice}"
            );
        }
        let cache = self
            .app
            .sub_app(RenderApp)
            .world()
            .resource::<PipelineCache>();
        for pipeline in cache.pipelines() {
            if let CachedPipelineState::Err(error) = &pipeline.state {
                panic!("Bevy GPU 管线编译失败：{error}");
            }
        }
    }

    fn scene_stats(&self) -> Option<render::SceneStats> {
        self.app
            .world()
            .get_resource::<NaturalScene>()
            .map(NaturalScene::stats)
    }
}

fn aim_replacement_camera(
    phase: Res<WorldSwitch>,
    mut pose: Single<&mut Transform, With<FlyCamera>>,
) {
    if matches!(phase.into_inner(), WorldSwitch::Loading { .. }) {
        **pose = Transform::from_xyz(12.0, 8.0, 6.0).looking_at(Vec3::new(0.0, -4.0, 0.0), Vec3::Y);
    }
}

#[expect(clippy::needless_pass_by_value, reason = "Bevy 观察者按值注入 On 参数")]
fn store_pixels(event: On<ScreenshotCaptured>, mut image: ResMut<PendingImage>) {
    assert_eq!((event.image.width(), event.image.height()), (WIDTH, HEIGHT));
    assert_eq!(
        event.image.texture_descriptor.format,
        TextureFormat::Rgba8UnormSrgb
    );
    let pixels = event.image.data.as_deref().unwrap();
    assert_eq!(pixels.len(), usize::try_from(WIDTH * HEIGHT * 4).unwrap());
    image.0 = Some(FramePixels {
        nonblack: pixels
            .chunks_exact(4)
            .filter(|pixel| pixel[..3] != [0; 3])
            .count(),
        digest: blake3::hash(pixels),
    });
}

fn confirmed_run(app: &App) -> Option<WorldRun> {
    Some(
        app.world()
            .get_resource::<ClientSession>()?
            .replica(GROUP)?
            .run_id(),
    )
}

pub(super) fn mesh_is_uploaded(app: &App, id: AssetId<Mesh>) -> bool {
    app.sub_app(RenderApp)
        .world()
        .resource::<RenderAssets<RenderMesh>>()
        .get(id)
        .is_some()
}

// 同一个离屏渲染器先确认旧画面，再隐藏，并等 GPU 真正释放旧网格后才显示新运行。
#[test]
#[ignore = "需要实际 GPU，单独运行同一窗口重开离屏验收"]
fn world_restart_retires_real_gpu_assets_before_new_world_draws() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let mut gpu = RestartGpu::new();
    let old = gpu.capture_when("旧世界画面", |app, pixels| {
        confirmed_run(app).is_some() && pixels.nonblack > 50
    });
    let old_run = confirmed_run(&gpu.app).unwrap();
    let mut meshes = gpu
        .app
        .world_mut()
        .query_filtered::<&Mesh3d, With<NaturalChunk>>();
    let held = meshes
        .iter(gpu.app.world())
        .map(|mesh| &mesh.0)
        .find(|mesh| mesh_is_uploaded(&gpu.app, mesh.id()))
        .unwrap()
        .clone();
    let mesh_id = held.id();
    gpu.app
        .world_mut()
        .write_message(RestartRequest::Confirm)
        .unwrap();
    gpu.app.update();
    assert!(!gpu.app.world().contains_resource::<ClientSession>());
    let blank = gpu.capture_when("确认后隐藏旧世界", |_, pixels| pixels.nonblack == 0);
    assert!(matches!(
        gpu.app.world().resource::<WorldSwitch>(),
        WorldSwitch::Retiring(_)
    ));

    gpu.release_cpu.send(()).unwrap();
    gpu.owner.wait_through_queued_work();
    gpu.capture_when(
        "CPU 已退役且渲染器仍持有旧网格",
        |app, pixels| {
            pixels.nonblack == 0
                && !app.world().resource::<Assets<Mesh>>().contains(mesh_id)
                && mesh_is_uploaded(app, mesh_id)
        },
    );
    assert!(matches!(
        gpu.app.world().resource::<WorldSwitch>(),
        WorldSwitch::Retiring(_)
    ));
    assert!(!gpu.app.world().contains_resource::<NaturalScene>());
    drop(held);

    let replacement = gpu.capture_when("新世界画面", |app, pixels| {
        matches!(app.world().resource::<WorldSwitch>(), WorldSwitch::Active)
            && confirmed_run(app).is_some_and(|run| run != old_run)
            && pixels.nonblack > 50
    });
    assert!(!mesh_is_uploaded(&gpu.app, mesh_id));
    assert_ne!(replacement.digest, old.digest);
    eprintln!(
        "离屏回读：旧 {} 像素，退役 {} 像素，新 {} 像素；旧/NewId {old_run:?}/{:?}",
        old.nonblack,
        blank.nonblack,
        replacement.nonblack,
        confirmed_run(&gpu.app).unwrap()
    );
    drop(gpu.app);
    assert!(finish_shutdown(gpu.owner, &gpu.completed).is_ok());
}

#[cfg(feature = "profiling")]
fn capture_edit_timings() {
    use tracing_subscriber::{Layer as _, layer::SubscriberExt as _};

    let stream = tracing_subscriber::fmt::layer()
        .with_ansi(false)
        .with_test_writer()
        .with_filter(tracing_subscriber::filter::filter_fn(|metadata| {
            metadata.is_event()
                && matches!(
                    metadata.target(),
                    "verdantor::edit_timing" | "verdantor::profiling"
                )
        }));
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(stream)).unwrap();
}

// 固定相机和光照，跨区填充与挖除各自在真实渲染设备上产生不同的稳定读回。
#[test]
#[ignore = "需要真实 GPU；与窗口重开离屏验收分别运行"]
fn smooth_brush_changes_offscreen_pixels_after_fill_and_carve() {
    let _application = APPLICATION_RUN.lock().unwrap();
    #[cfg(feature = "profiling")]
    capture_edit_timings();
    let dir = tempfile::tempdir().unwrap();
    let mut options = lifecycle_options(terrain_display::NaturalView::default());
    options.world = Some(dir.path().to_path_buf());
    options.shading = ShadingMode::Geometry;
    let mut gpu = RestartGpu::with_options(&options);
    // 输入仍经正式焦点路由；渲染相机始终指向纹理，无系统窗口。
    gpu.app
        .world_mut()
        .spawn((Window::default(), PrimaryWindow));
    await_position(&mut gpu.app, [0; 3]);
    let anchor = aim_at_seam(&mut gpu.app);
    let other = anchor.checked_offset([1, 2, 0]).unwrap();
    let keys = [ChunkKey::containing(anchor), ChunkKey::containing(other)];
    assert_ne!(keys[0], keys[1]);
    await_mode(&mut gpu.app, options.mesher);
    let start = presentation(gpu.app.world())
        .unwrap()
        .confirmed()
        .at()
        .unwrap();
    let baseline = gpu.capture_when("编辑前地形", |_, pixels| pixels.nonblack > 50);
    let stable = gpu.capture_when("固定视角重复读回", |_, pixels| pixels.nonblack > 50);
    assert_eq!(stable, baseline);

    tap(&mut gpu.app, KeyCode::Digit2, Key::Character("2".into()));
    press_right(&mut gpu.app);
    let filled_at = await_saved_display(&mut gpu.app, start, keys);
    await_mode(&mut gpu.app, options.mesher);
    let filled = gpu.capture_when("平滑填充后的地形", |_, pixels| {
        pixels.nonblack > 50 && pixels.digest != baseline.digest
    });

    press_left(&mut gpu.app);
    await_saved_display(&mut gpu.app, filled_at, keys);
    await_mode(&mut gpu.app, options.mesher);
    let carved = gpu.capture_when("平滑挖除后的地形", |_, pixels| {
        pixels.nonblack > 50 && pixels.digest != filled.digest
    });
    eprintln!("离屏编辑回读：编辑前 {baseline:?}；填充后 {filled:?}；挖除后 {carved:?}");
    gpu.release_cpu.send(()).unwrap();
    drop(gpu.app);
    assert!(finish_shutdown(gpu.owner, &gpu.completed).is_ok());
}
