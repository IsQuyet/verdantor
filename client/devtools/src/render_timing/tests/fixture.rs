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
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::TextureFormat,
        renderer::{RenderAdapterInfo, RenderDevice, RenderQueue},
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    window::ExitCondition,
    winit::WinitPlugin,
};

use super::super::{
    bridge::{SLOT_COUNT, drain_main_world},
    install,
};
use crate::{
    clock::{DiagnosticsControl, DiagnosticsSet, FrameClock},
    contract::PrimaryGameCamera,
    model::{CpuFrame, CpuMetric, FrameId, Telemetry},
    observation::{FrameObservations, collect_source_frame},
};

const DEVICE_TIMEOUT: Duration = Duration::from_secs(45);
const FRAME_PAUSE: Duration = Duration::from_millis(1);
pub(super) const REQUIRED_SAMPLES: usize = 16;
const TARGET_EDGE: u32 = 64;

#[derive(Default, Resource)]
struct MainEnvelope {
    started: Option<Instant>,
    previous_at: Option<Duration>,
}

#[derive(Default, Resource)]
pub(super) struct CapturedImage {
    pub colored_pixels: Option<Result<usize, String>>,
}

pub(super) struct Fixture {
    pub app: App,
    pub target: Handle<Image>,
}

impl Fixture {
    pub fn new() -> Self {
        Self::with_pipelined(false)
    }

    pub fn with_pipelined(pipelined: bool) -> Self {
        let mut app = App::new();
        let logging_installed = app.is_plugin_added::<bevy::log::LogPlugin>();
        let threads = thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 4));
        app.init_resource::<FrameClock>()
            .init_resource::<FrameObservations>()
            .init_resource::<Telemetry>()
            .init_resource::<MainEnvelope>()
            .init_resource::<CapturedImage>()
            .insert_resource(DiagnosticsControl {
                workspace_requested: true,
                console: false,
                recording: false,
            })
            .add_plugins({
                let mut plugins = DefaultPlugins
                    .set(bevy::app::TaskPoolPlugin {
                        task_pool_options: bevy::app::TaskPoolOptions::with_num_threads(threads),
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
                    .disable::<WinitPlugin>();
                if logging_installed {
                    plugins = plugins.disable::<bevy::log::LogPlugin>();
                }
                if pipelined {
                    plugins
                } else {
                    plugins.disable::<PipelinedRenderingPlugin>()
                }
            })
            .insert_resource(ClearColor(Color::BLACK))
            .add_systems(First, begin_main_frame.in_set(DiagnosticsSet::BeginFrame))
            .add_systems(Last, collect_source_frame.before(DiagnosticsSet::Publish))
            .add_systems(Last, publish_main_frame.in_set(DiagnosticsSet::Publish));
        install(&mut app);

        let target = spawn_camera(&mut app, 0);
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
        assert_eq!(app.is_plugin_added::<PipelinedRenderingPlugin>(), pipelined);
        assert_eq!(
            app.get_sub_app(RenderApp).is_none(),
            pipelined,
            "cleanup 后 RenderApp 只在真实 pipelined 模式移交渲染线程",
        );
        assert_eq!(
            app.get_sub_app(bevy::render::pipelined_rendering::RenderExtractApp)
                .is_some(),
            pipelined,
            "主 App 的 RenderExtractApp 必须与实际 pipelined 模式一致",
        );
        assert_hardware_capabilities(&app);
        Self { app, target }
    }

    pub fn step(&mut self) {
        // 只驱动真实 App 更新，不手动生成 render_frame、不直接运行根图或伪造 map 完成。
        self.app.update();
        bevy::tasks::tick_global_task_pools_on_main_thread();
        assert!(
            self.app
                .world()
                .resource::<Telemetry>()
                .gpu_sampling
                .pending
                <= SLOT_COUNT
        );
        thread::sleep(FRAME_PAUSE);
    }

    pub fn until(&mut self, label: &str, mut completed: impl FnMut(&App) -> bool) {
        let deadline = Instant::now() + DEVICE_TIMEOUT;
        loop {
            self.step();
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

    pub fn drain(&mut self) {
        self.app
            .world_mut()
            .run_system_cached(drain_main_world)
            .unwrap();
    }

    pub fn source(&self) -> FrameId {
        self.app
            .world()
            .resource::<FrameClock>()
            .current()
            .unwrap()
            .id
    }

    pub fn capture_image(&mut self, target: Handle<Image>) {
        self.app
            .world_mut()
            .resource_mut::<CapturedImage>()
            .colored_pixels = None;
        self.app
            .world_mut()
            .spawn(Screenshot::image(target))
            .observe(
                |event: On<ScreenshotCaptured>, mut captured: ResMut<CapturedImage>| {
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
                                        .filter(|pixel| {
                                            pixel[0] > 16 || pixel[1] > 16 || pixel[2] > 16
                                        })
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
        assert!(*colored > 0, "只有黑色清屏，没有观察到实际 Mesh 绘制像素");
    }
}

pub(super) fn spawn_camera(app: &mut App, order: isize) -> Handle<Image> {
    let target = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            TARGET_EDGE,
            TARGET_EDGE,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let mut camera = app.world_mut().spawn((
        Camera3d::default(),
        Camera { order, ..default() },
        RenderTarget::Image(target.clone().into()),
        Tonemapping::None,
        DebandDither::Disabled,
        Msaa::Off,
        Transform::from_xyz(3.0, 2.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    if order == 0 {
        camera.insert(PrimaryGameCamera);
    }
    target
}

fn begin_main_frame(mut clock: ResMut<FrameClock>, mut envelope: ResMut<MainEnvelope>) {
    assert!(clock.begin_frame().is_some());
    envelope.started = Some(Instant::now());
}

fn publish_main_frame(
    clock: Res<FrameClock>,
    observations: Res<FrameObservations>,
    mut envelope: ResMut<MainEnvelope>,
    mut telemetry: ResMut<Telemetry>,
) {
    let stamp = clock.into_inner().current().unwrap();
    let mut frame = CpuFrame::empty(stamp.id, stamp.at);
    frame.context = observations
        .into_inner()
        .current(stamp)
        .unwrap()
        .source
        .context;
    frame.interval = envelope
        .previous_at
        .replace(stamp.at)
        .map(|at| stamp.at.checked_sub(at).expect("诊断帧时钟必须单调递增"));
    frame.spans[CpuMetric::MainSchedule.index()] = Some(envelope.started.take().unwrap().elapsed());
    telemetry.push_cpu(frame);
}

fn assert_hardware_capabilities(app: &App) {
    let adapter = app.world().resource::<RenderAdapterInfo>();
    let device = app.world().resource::<RenderDevice>();
    let queue = app.world().resource::<RenderQueue>();
    println!(
        "真实离屏计时设备：name={:?} backend={:?} type={:?} features={:?} period_ns={}",
        adapter.name,
        adapter.backend,
        adapter.device_type,
        device.features(),
        queue.get_timestamp_period()
    );
    assert!(
        matches!(
            adapter.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ),
        "该验收要求物理 GPU，不将软件或未确认的虚拟适配器算作硬件证据"
    );
    assert_ne!(adapter.backend, wgpu::Backend::Noop);
    let required =
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    assert!(
        device.features().contains(required),
        "实际 device 未启用验收所需 timestamp features"
    );
    let period = queue.get_timestamp_period();
    assert!(period.is_finite() && period > 0.0);
}

pub(super) fn measured_after(app: &App, after: Option<FrameId>) -> usize {
    app.world()
        .resource::<Telemetry>()
        .gpu
        .iter()
        .filter(|frame| {
            after.is_none_or(|after| frame.id.0 > after.0)
                && frame.draw_commands.value().is_some()
                && frame.render_graph.value().is_some()
        })
        .count()
}

pub(super) fn assert_measured_sources(app: &App) {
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
        assert!(
            cpu.spans[CpuMetric::RenderSyncDispatch.index()].is_none(),
            "禁用 pipelined rendering 的夹具不能伪造同步派发采样"
        );
    }
}
