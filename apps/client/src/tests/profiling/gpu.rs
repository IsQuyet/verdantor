use std::{
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::PluginsState,
    asset::{Assets, Handle},
    camera::RenderTarget,
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    image::Image,
    prelude::*,
    render::{
        RenderApp, RenderPlugin,
        diagnostic::RenderDiagnosticsPlugin,
        pipelined_rendering::{PipelinedRenderingPlugin, RenderExtractApp},
        render_resource::{TextureFormat, WgpuFeatures},
        renderer::{RenderAdapterInfo, RenderDevice, RenderQueue},
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use devtools::{
    CpuFrame, CpuMetric, DiagnosticsSet, FlowSnapshot, FrameStamp, PrimaryGameCamera, Telemetry,
    TelemetrySource, install_core, install_graphics,
};
use render::NaturalScene;
use replica::{ClientSession, GroupId};
use terrain_display::NaturalDisplay;

const DEVICE_TIMEOUT: Duration = Duration::from_secs(45);
const FRAME_PAUSE: Duration = Duration::from_millis(1);
const REQUIRED_SAMPLES: usize = 16;
const TARGET_EDGE: u32 = 64;

#[derive(Default, Resource)]
struct OffscreenSource {
    started: Option<Instant>,
    previous_stamp_at: Option<Duration>,
    last_main: Option<Duration>,
}

impl TelemetrySource for OffscreenSource {
    fn cpu_frame(&self, stamp: FrameStamp) -> Option<CpuFrame> {
        let mut frame = CpuFrame::empty(stamp.id, stamp.at);
        frame.interval = self.previous_stamp_at.map(|previous| {
            stamp
                .at
                .checked_sub(previous)
                .expect("诊断帧时钟必须单调递增")
        });
        frame.spans[CpuMetric::MainSchedule.index()] = self.last_main;
        Some(frame)
    }

    fn flow_snapshot(
        &self,
        _session: &ClientSession,
        _scene: Option<&NaturalScene>,
    ) -> Option<FlowSnapshot> {
        None
    }

    fn display(&self) -> Option<&NaturalDisplay> {
        None
    }

    fn replica_group(&self) -> GroupId {
        GroupId(0)
    }
}

#[derive(Default, Resource)]
struct CapturedImage {
    colored_pixels: Option<Result<usize, String>>,
}

struct OffscreenGpuFixture {
    app: App,
    target: Handle<Image>,
}

impl OffscreenGpuFixture {
    fn from_app(mut app: App) -> Self {
        let logging_installed = app.is_plugin_added::<bevy::log::LogPlugin>();
        app.init_resource::<OffscreenSource>()
            .init_resource::<CapturedImage>()
            .add_plugins({
                let mut plugins = DefaultPlugins
                    .set(bevy::app::TaskPoolPlugin {
                        task_pool_options: bevy::app::TaskPoolOptions::with_num_threads(
                            crate::config::ThreadBudget::from_parallelism(
                                thread::available_parallelism().unwrap(),
                            )
                            .bevy,
                        ),
                    })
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
                    .disable::<PipelinedRenderingPlugin>();
                if logging_installed {
                    plugins = plugins.disable::<bevy::log::LogPlugin>();
                }
                plugins
            })
            .insert_resource(ClearColor(Color::BLACK));
        if !app.is_plugin_added::<RenderDiagnosticsPlugin>() {
            app.add_plugins(RenderDiagnosticsPlugin);
        }
        install_core::<OffscreenSource>(&mut app, true);
        install_graphics(&mut app, false, false);
        app.add_systems(First, begin_main_frame.after(DiagnosticsSet::BeginFrame))
            .add_systems(Last, end_main_frame.in_set(DiagnosticsSet::EndFrame));

        let target =
            app.world_mut()
                .resource_mut::<Assets<Image>>()
                .add(Image::new_target_texture(
                    TARGET_EDGE,
                    TARGET_EDGE,
                    TextureFormat::Rgba8UnormSrgb,
                    None,
                ));
        app.world_mut().spawn((
            PrimaryGameCamera,
            Camera3d::default(),
            RenderTarget::Image(target.clone().into()),
            Tonemapping::None,
            DebandDither::Disabled,
            Msaa::Off,
            Transform::from_xyz(3.0, 2.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
        ));
        let mesh = app
            .world_mut()
            .resource_mut::<Assets<Mesh>>()
            .add(Cuboid::new(1.5, 1.5, 1.5));
        let material = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::srgb(0.8, 0.2, 0.1),
                unlit: true,
                ..default()
            });
        app.world_mut()
            .spawn((Mesh3d(mesh), MeshMaterial3d(material), Transform::default()));

        let deadline = Instant::now() + DEVICE_TIMEOUT;
        while app.plugins_state() == PluginsState::Adding {
            bevy::tasks::tick_global_task_pools_on_main_thread();
            assert!(Instant::now() < deadline, "真实离屏设备初始化超时");
            thread::sleep(FRAME_PAUSE);
        }
        assert_eq!(app.plugins_state(), PluginsState::Ready);
        app.finish();
        app.cleanup();
        assert!(!app.is_plugin_added::<PipelinedRenderingPlugin>());
        assert!(app.get_sub_app(RenderApp).is_some());
        assert!(app.get_sub_app(RenderExtractApp).is_none());
        assert_hardware_capabilities(&app);
        Self { app, target }
    }

    fn until(&mut self, label: &str, mut completed: impl FnMut(&App) -> bool) {
        let deadline = Instant::now() + DEVICE_TIMEOUT;
        loop {
            self.app.update();
            bevy::tasks::tick_global_task_pools_on_main_thread();
            thread::sleep(FRAME_PAUSE);
            if completed(&self.app) {
                return;
            }
            let telemetry = self.app.world().resource::<Telemetry>();
            assert!(
                Instant::now() < deadline,
                "{label}超时，status={:?} sampling={:?}",
                telemetry.gpu_status,
                telemetry.gpu_sampling,
            );
        }
    }

    fn capture_image(&mut self, target: Handle<Image>, pixel_matches: fn(&[u8]) -> bool) -> usize {
        self.app
            .world_mut()
            .resource_mut::<CapturedImage>()
            .colored_pixels = None;
        self.app
            .world_mut()
            .spawn(Screenshot::image(target))
            .observe(
                move |event: On<ScreenshotCaptured>, mut captured: ResMut<CapturedImage>| {
                    let image = &event.image;
                    captured.colored_pixels = Some(
                        if image.texture_descriptor.format == TextureFormat::Rgba8UnormSrgb {
                            image
                                .data
                                .as_ref()
                                .ok_or_else(|| "截图未提供 CPU 像素".to_owned())
                                .map(|pixels| {
                                    pixels
                                        .chunks_exact(4)
                                        .filter(|pixel| pixel_matches(pixel))
                                        .count()
                                })
                        } else {
                            Err(format!(
                                "截图格式不是 RGBA8 sRGB：{:?}",
                                image.texture_descriptor.format
                            ))
                        },
                    );
                },
            );
        self.until("真实离屏像素回读", |app| {
            app.world()
                .resource::<CapturedImage>()
                .colored_pixels
                .is_some()
        });
        let captured = self.app.world().resource::<CapturedImage>();
        let colored = captured
            .colored_pixels
            .as_ref()
            .unwrap()
            .as_ref()
            .unwrap_or_else(|error| panic!("真实截图回读失败：{error}"));
        *colored
    }
}

fn begin_main_frame(mut source: ResMut<'_, OffscreenSource>) {
    source.started = Some(Instant::now());
}

fn end_main_frame(telemetry: Res<'_, Telemetry>, mut source: ResMut<'_, OffscreenSource>) {
    source.last_main = source.started.take().map(|started| started.elapsed());
    source.previous_stamp_at = telemetry.into_inner().cpu.back().map(|frame| frame.at);
}

fn assert_hardware_capabilities(app: &App) {
    let adapter = app.world().resource::<RenderAdapterInfo>();
    let device = app.world().resource::<RenderDevice>();
    let queue = app.world().resource::<RenderQueue>();
    assert!(
        matches!(
            format!("{:?}", adapter.device_type).as_str(),
            "DiscreteGpu" | "IntegratedGpu"
        ),
        "该验收要求物理 GPU，实际适配器为 {:?}",
        adapter.device_type
    );
    assert_ne!(format!("{:?}", adapter.backend), "Noop");
    let required = WgpuFeatures::TIMESTAMP_QUERY | WgpuFeatures::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    assert!(
        device.features().contains(required),
        "实际 device 未启用验收所需 timestamp features"
    );
    let period = queue.get_timestamp_period();
    assert!(period.is_finite() && period > 0.0);
}

fn measured_samples(app: &App) -> usize {
    app.world()
        .resource::<Telemetry>()
        .gpu
        .iter()
        .filter(|frame| {
            frame.draw_commands.value().is_some() && frame.render_graph.value().is_some()
        })
        .count()
}

fn assert_measured_sources(app: &App) {
    let telemetry = app.world().resource::<Telemetry>();
    for gpu in &telemetry.gpu {
        let (Some(draw), Some(graph)) = (gpu.draw_commands.value(), gpu.render_graph.value())
        else {
            continue;
        };
        assert!(draw <= graph, "draw 区间不能超过包含它的根图区间");
        let cpu = telemetry
            .cpu
            .iter()
            .find(|cpu| cpu.id == gpu.id)
            .unwrap_or_else(|| panic!("GPU 源帧 {:?} 未找到同身份 CPU 行", gpu.id));
        assert_eq!(cpu.at, gpu.at);
        assert_eq!(cpu.context, gpu.context);
        for metric in [
            CpuMetric::MainSchedule,
            CpuMetric::RenderExtract,
            CpuMetric::RenderSchedule,
            CpuMetric::WindowPreparation,
            CpuMetric::SubmitPhase,
        ] {
            assert!(
                cpu.spans[metric.index()].is_some(),
                "源帧 {:?} 缺少 {metric:?}",
                gpu.id
            );
        }
        assert!(cpu.spans[CpuMetric::Present.index()].is_none());
        assert!(cpu.spans[CpuMetric::RenderSyncDispatch.index()].is_none());
    }
}

fn amber(pixel: &[u8]) -> bool {
    pixel[0] > 180 && pixel[1] > 150 && pixel[2] < 120
}

// 命中格只生成一个轮廓，有无相邻空格时均绘制在原目标，清空命中后像素消失。
#[test]
#[ignore = "需要实际 GPU，离屏运行不创建窗口"]
fn edit_preview_draws_and_clears_real_outline_pixels() {
    use bevy::light::NotShadowCaster;
    use query::{PickedContent, VoxelPick};
    use space::{ChunkKey, Frame, SpaceId, WorldPos};

    use crate::edit_pick::{EditPick, Preview};

    let options =
        super::super::lifecycle_support::lifecycle_options(terrain_display::NaturalView::default());
    let (_, integrated) = crate::startup::start(&options).unwrap();
    let mut fixture = OffscreenGpuFixture::from_app(App::new());
    fixture
        .app
        .insert_resource(integrated.connection.session)
        .init_resource::<EditPick>();
    crate::edit_preview::install(&mut fixture.app);
    let target = WorldPos::new(SpaceId(1), [2, 0, 0]);
    let adjacent = target.checked_offset([0, 1, 0]).unwrap();
    let frame = Frame::from(ChunkKey::containing(target));
    let mut first_pixels = None;
    for place in [Some(adjacent), None] {
        let pick = VoxelPick {
            target,
            content: PickedContent::Block(voxel::BlockId(1)),
            place,
        };
        fixture.app.world_mut().resource_mut::<EditPick>().preview = Some(Preview { frame, pick });
        // 先让预览完成主世界调度、资产提取与管线准备，再请求 GPU 回读。
        for _ in 0..4 {
            fixture.app.update();
        }
        let world = fixture.app.world_mut();
        let mut outlines =
            world.query_filtered::<(&Transform, &Visibility), With<NotShadowCaster>>();
        let (transform, visibility) = outlines.single(world).unwrap();
        assert_eq!(transform.translation, Vec3::new(1.25, 0.25, 0.25));
        assert_eq!(*visibility, Visibility::Visible);
        let pixels = fixture.capture_image(fixture.target.clone(), amber);
        assert!(pixels > 0, "place={place:?}");
        if let Some(first) = first_pixels {
            assert_eq!(pixels, first);
        }
        first_pixels = Some(pixels);
        println!("edit_target_pixels place={place:?} count={pixels}");
    }
    fixture.app.world_mut().resource_mut::<EditPick>().preview = None;
    let remaining = fixture.capture_image(fixture.target.clone(), amber);
    assert_eq!(remaining, 0);
    drop(fixture);
    assert!(matches!(
        integrated.host.shutdown().wait().unwrap().reason,
        host::ServerExitReason::Stopped
    ));
}

// 真实离屏绘制、具名原生 GPU 区间和精确源帧样本来自同一次独立进程运行。
#[test]
#[ignore = "由 cargo profile 独立进程采集真实离屏GPU，不创建窗口"]
fn offscreen_tracy_and_source_frames() {
    let options = crate::config::Options::parse([]).unwrap().unwrap();
    let (app, capture) = crate::profiling::initialize(&options).unwrap();
    let mut fixture = OffscreenGpuFixture::from_app(app);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fixture.until("完整源帧GPU样本", |app| {
            measured_samples(app) >= REQUIRED_SAMPLES
        });
        assert_measured_sources(&fixture.app);
        let rendered = fixture.capture_image(fixture.target.clone(), |pixel| {
            pixel[0] > 16 || pixel[1] > 16 || pixel[2] > 16
        });
        assert!(rendered > 0, "黑色清屏中未观察到实际 Mesh 像素");
        let samples = measured_samples(&fixture.app);
        let adapter = fixture.app.world().resource::<RenderAdapterInfo>();
        tracing::info!(
            target: "verdantor::profiling",
            message = "profiling.gpu.complete",
            typed_gpu_samples = samples,
            adapter = %adapter.name,
            backend = ?adapter.backend,
            render_device = true,
            source_frame_verified = true,
            pixels_verified = true,
        );
    }));
    drop(fixture);
    capture.finish(outcome.is_ok());
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}
