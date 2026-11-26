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
    log::LogPlugin,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        mesh::RenderMesh,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_asset::RenderAssets,
        render_resource::{CachedPipelineState, PipelineCache, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use render::{
    ContentGpuLimits, NaturalChunk, NaturalScene, ShadingMode, TerrainPlugin, TerrainResources,
};
use replica::{ClientSession, install_client};
use world_state::WorldRun;

use super::{
    headless::APPLICATION_RUN,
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
    world_switch::{self, RestartConfirmed, WorldScene, WorldSwitch},
};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;
const GPU_WAIT: Duration = Duration::from_secs(45);

#[derive(Debug, PartialEq, Eq)]
struct FramePixels {
    nonblack: usize,
    digest: blake3::Hash,
}

#[derive(Resource, Default)]
struct PendingImage(Option<FramePixels>);

struct RestartGpu {
    // 断言展开时先打开回收器屏障，再析构 App 和外层所有者。
    release_cpu: mpsc::Sender<()>,
    app: App,
    owner: WorldOwner,
    completed: mpsc::Receiver<ShutdownReport>,
    target: Handle<Image>,
}

fn offscreen_app() -> App {
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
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
        let (
            factory,
            Integrated {
                connection,
                connector,
                display,
                host,
                ..
            },
        ) = start(&options).unwrap();
        let mut app = offscreen_app();
        let device_limits = app.world().resource::<RenderDevice>().limits();
        let limits = ContentGpuLimits::new(
            NonZeroUsize::try_from(CONTENT_GPU_BYTES).unwrap(),
            NonZeroUsize::try_from(CONTENT_GPU_VERSIONS).unwrap(),
            &device_limits,
        )
        .unwrap();
        let settings = WorldScene::new(&options).unwrap();
        app.insert_resource(settings.create(&display));
        let (runtime, completed) =
            ClientRuntime::new_connected(display, &options, connector, connection.receipt);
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

    fn capture_when(
        &mut self,
        label: &'static str,
        accepts: impl Fn(&App, &FramePixels) -> bool,
    ) -> FramePixels {
        let mut wait = WaitGuard::new(label, GPU_WAIT);
        loop {
            self.app
                .world_mut()
                .spawn(Screenshot::image(self.target.clone()))
                .observe(store_pixels);
            loop {
                self.app.update();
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

    fn assert_renderer_healthy(&self) {
        assert!(
            self.app.should_exit().is_none(),
            "离屏客户端在回读前已请求退出"
        );
        if let Some(notice) = self.app.world().resource::<WorldSwitch>().notice(false) {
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

fn mesh_is_uploaded(app: &App, id: AssetId<Mesh>) -> bool {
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
    gpu.app.world_mut().write_message(RestartConfirmed).unwrap();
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
