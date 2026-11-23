use std::{
    thread,
    time::{Duration, Instant},
};

use bevy::{
    app::{AppExit, PluginsState},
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
use crate::developer_tools::{
    clock::{DiagnosticsControl, DiagnosticsSet, FrameClock},
    model::{CpuFrame, CpuMetric, FrameId, Reading, Telemetry, Unavailable},
    observation::{FrameObservations, collect_source_frame},
};

const DEVICE_TIMEOUT: Duration = Duration::from_secs(45);
const FRAME_PAUSE: Duration = Duration::from_millis(1);
const REQUIRED_SAMPLES: usize = 16;
const TARGET_EDGE: u32 = 64;

#[derive(Default, Resource)]
struct MainEnvelope {
    started: Option<Instant>,
    previous_at: Option<Duration>,
}

#[derive(Default, Resource)]
struct CapturedImage {
    colored_pixels: Option<Result<usize, String>>,
}

struct Fixture {
    app: App,
    target: Handle<Image>,
}

impl Fixture {
    fn new() -> Self {
        Self::with_pipelined(false)
    }

    fn with_pipelined(pipelined: bool) -> Self {
        Self::from_app(App::new(), pipelined)
    }

    fn from_app(mut app: App, pipelined: bool) -> Self {
        let logging_installed = app.is_plugin_added::<bevy::log::LogPlugin>();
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
        #[cfg(feature = "profiling")]
        app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);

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

    fn step(&mut self) {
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

    fn until(&mut self, label: &str, mut completed: impl FnMut(&App) -> bool) {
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

    fn drain(&mut self) {
        self.app
            .world_mut()
            .run_system_cached(drain_main_world)
            .unwrap();
    }

    fn source(&self) -> FrameId {
        self.app
            .world()
            .resource::<FrameClock>()
            .current()
            .unwrap()
            .id
    }

    fn capture_image(&mut self, target: Handle<Image>) {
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

fn spawn_camera(app: &mut App, order: isize) -> Handle<Image> {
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
        camera.insert(crate::camera::FlyCamera);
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

fn measured_after(app: &App, after: Option<FrameId>) -> usize {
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
        assert!(
            cpu.spans[CpuMetric::RenderSyncDispatch.index()].is_none(),
            "禁用 pipelined rendering 的夹具不能伪造同步派发采样"
        );
    }
}

// 真实离屏绘制、具名原生GPU区间和精确源帧样本来自同一次独立进程运行。
#[cfg(feature = "profiling")]
#[test]
#[ignore = "由 xtask profile 独立进程采集真实离屏GPU，不创建窗口"]
fn offscreen_tracy_and_source_frames() {
    let options = crate::config::Options::parse([]).unwrap().unwrap();
    let (app, capture) = crate::profiling::initialize(&options).unwrap();
    let mut fixture = Fixture::from_app(app, false);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fixture.until("完整源帧GPU样本", |app| {
            measured_after(app, None) >= REQUIRED_SAMPLES
        });
        assert_measured_sources(&fixture.app);
        fixture.capture_image(fixture.target.clone());
        let samples = measured_after(&fixture.app, None);
        let adapter = fixture.app.world().resource::<RenderAdapterInfo>();
        tracing::info!(target: "verdantor::profiling", message = "profiling.gpu.complete",
            typed_gpu_samples = samples, adapter = %adapter.name, backend = ?adapter.backend,
            render_device = true, source_frame_verified = true, pixels_verified = true);
    }));
    drop(fixture);
    capture.finish(outcome.is_ok());
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

// 真实离屏设备提供本进程 WDDM 显存及可用 allocator 报告，关闭后采样线程停止。
#[cfg(windows)]
#[test]
#[ignore = "真实离屏设备的WDDM与allocator采样，不创建窗口"]
fn offscreen_process_gpu_memory_and_allocator_report() {
    let mut fixture = Fixture::new();
    let mut shutdown = crate::developer_tools::system::install(&mut fixture.app).unwrap();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fixture.until("本进程真实 WDDM 显存采样", |app| {
            matches!(
                app.world().resource::<Telemetry>().gpu_process,
                Reading::Value(_)
                    | Reading::Unavailable(Unavailable::Failed(_) | Unavailable::Unsupported(_))
            )
        });
        let telemetry = fixture.app.world().resource::<Telemetry>();
        let process = telemetry
            .process
            .value()
            .unwrap_or_else(|| panic!("本进程内存未成功采样：{:?}", telemetry.process));
        let gpu = telemetry
            .gpu_process
            .value()
            .unwrap_or_else(|| panic!("本进程 WDDM 未成功采样：{:?}", telemetry.gpu_process));
        assert!(!gpu.value.is_empty());
        assert!(
            gpu.value
                .iter()
                .any(|adapter| adapter.dedicated > 0 || adapter.shared > 0)
        );
        let allocator = fixture
            .app
            .world()
            .resource::<RenderDevice>()
            .wgpu_device()
            .generate_allocator_report();
        let allocator_json = allocator.as_ref().map(|report| {
            let total: u64 = report.allocations.iter().map(|allocation| allocation.size).sum();
            assert_eq!(total, report.total_allocated_bytes);
            assert!(report.total_reserved_bytes >= total);
            serde_json::json!({"allocated": total, "reserved": report.total_reserved_bytes, "allocations": report.allocations.len()})
        });
        println!(
            "DEVTOOLS_GPU_MEMORY {}",
            serde_json::json!({
                "render_device": true, "scope": "per-process WDDM instances and wgpu allocator; non-additive scopes",
                "process": process, "wddm": gpu, "allocator": allocator_json,
                "allocator_unavailable_reason": allocator.is_none().then_some("active backend did not provide an allocator report"),
            })
        );
    }));
    drop(fixture);
    assert_eq!(
        shutdown.shutdown(),
        crate::developer_tools::system::ShutdownStatus::Stopped
    );
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
}

// 真实离屏 GPU 验证双作用域回读、来源帧对应及采样暂停、恢复和关闭。
#[test]
#[ignore = "需要真实 GPU，显式离屏执行，不创建窗口，不覆盖设备重建或 MapFailed"]
fn offscreen_timestamp_round_trip_and_control_lifecycle() {
    let mut fixture = Fixture::new();
    fixture.until("双范围 GPU timestamp 回读", |app| {
        measured_after(app, None) >= REQUIRED_SAMPLES
    });
    assert_measured_sources(&fixture.app);
    fixture.capture_image(fixture.target.clone());
    verify_dual_camera_sampling(&mut fixture);
    let (after_disabled, disabled_ids) = suspend_sampling_and_verify_sources(&mut fixture);
    resume_sampling_and_verify_sources(&mut fixture, after_disabled, &disabled_ids);
    verify_pending_shutdown(&mut fixture);
}

fn verify_dual_camera_sampling(fixture: &mut Fixture) {
    // 两个真实相机各自执行子 Schedule，根图仍然每次 App 更新只采一组 query。
    let second_target = spawn_camera(&mut fixture.app, 1);
    fixture.drain();
    let attempted_before = fixture
        .app
        .world()
        .resource::<Telemetry>()
        .gpu_sampling
        .attempted;
    for _ in 0..8 {
        fixture.step();
    }
    fixture.drain();
    assert_eq!(
        fixture
            .app
            .world()
            .resource::<Telemetry>()
            .gpu_sampling
            .attempted
            - attempted_before,
        8
    );
    fixture.capture_image(second_target);
}

fn suspend_sampling_and_verify_sources(fixture: &mut Fixture) -> (FrameId, Vec<FrameId>) {
    let before_disabled = fixture.source();
    fixture
        .app
        .world_mut()
        .resource_mut::<DiagnosticsControl>()
        .workspace_requested = false;
    let mut disabled_ids = Vec::new();
    for _ in 0..6 {
        fixture.step();
        disabled_ids.push(fixture.source());
    }
    fixture.drain();
    let after_disabled = fixture.source();
    {
        let telemetry = fixture.app.world().resource::<Telemetry>();
        for id in &disabled_ids {
            let frame = telemetry.gpu.iter().find(|frame| frame.id == *id).unwrap();
            assert!(frame.id.0 > before_disabled.0);
            assert!(matches!(
                frame.draw_commands,
                Reading::Unavailable(Unavailable::Disabled)
            ));
            assert!(matches!(
                frame.render_graph,
                Reading::Unavailable(Unavailable::Disabled)
            ));
        }
    }

    (after_disabled, disabled_ids)
}

fn resume_sampling_and_verify_sources(
    fixture: &mut Fixture,
    after_disabled: FrameId,
    disabled_ids: &[FrameId],
) {
    fixture
        .app
        .world_mut()
        .resource_mut::<DiagnosticsControl>()
        .workspace_requested = true;
    fixture.until("重新开启后的新源帧 timestamp", |app| {
        measured_after(app, Some(after_disabled)) >= REQUIRED_SAMPLES
    });
    fixture.drain();
    assert_measured_sources(&fixture.app);
    {
        let telemetry = fixture.app.world().resource::<Telemetry>();
        for id in disabled_ids {
            let frame = telemetry.gpu.iter().find(|frame| frame.id == *id).unwrap();
            assert!(matches!(
                frame.draw_commands,
                Reading::Unavailable(Unavailable::Disabled)
            ));
            assert!(
                matches!(
                    frame.render_graph,
                    Reading::Unavailable(Unavailable::Disabled)
                ),
                "旧回读不能在重新开启后被安装到禁用期间的源帧"
            );
        }
    }
}

fn verify_pending_shutdown(fixture: &mut Fixture) {
    // 实际提交之后、下一次生产 poll 之前关闭，此时 callback 即使已完成也尚未被消费。
    let pending: Vec<_> = fixture
        .app
        .world()
        .resource::<Telemetry>()
        .gpu
        .iter()
        .filter(|frame| {
            matches!(
                frame.render_graph,
                Reading::Unavailable(Unavailable::Pending)
            )
        })
        .map(|frame| (frame.id, frame.render_frame, frame.device_epoch))
        .collect();
    assert!(
        !pending.is_empty(),
        "退出验收前必须存在真实已提交、尚未消费的采样"
    );
    let failed_before = fixture
        .app
        .world()
        .resource::<Telemetry>()
        .gpu_sampling
        .failed;
    let pending_count = u64::try_from(pending.len()).unwrap();
    assert!(
        fixture
            .app
            .world_mut()
            .write_message(AppExit::Success)
            .is_some()
    );
    fixture.step();
    fixture.drain();
    let telemetry = fixture.app.world().resource::<Telemetry>();
    assert_eq!(telemetry.gpu_sampling.pending, 0);
    assert!(telemetry.gpu_sampling.failed >= failed_before.saturating_add(pending_count));
    for (source, render_frame, epoch) in pending {
        let frame = telemetry
            .gpu
            .iter()
            .find(|frame| frame.id == source)
            .unwrap();
        assert_eq!(
            (frame.render_frame, frame.device_epoch),
            (render_frame, epoch)
        );
        assert!(matches!(
            frame.draw_commands,
            Reading::Unavailable(Unavailable::PendingAtShutdown)
        ));
        assert!(matches!(
            frame.render_graph,
            Reading::Unavailable(Unavailable::PendingAtShutdown)
        ));
    }
}

const PIPELINED_CPU_METRICS: [CpuMetric; 3] = [
    CpuMetric::RenderExtract,
    CpuMetric::RenderSyncDispatch,
    CpuMetric::RenderSchedule,
];

fn joined_pipelined_samples(telemetry: &Telemetry) -> usize {
    telemetry
        .gpu
        .iter()
        .filter(|gpu| {
            gpu.draw_commands.value().is_some()
                && gpu.render_graph.value().is_some()
                && telemetry.cpu.iter().any(|cpu| {
                    cpu.id == gpu.id
                        && cpu.at == gpu.at
                        && PIPELINED_CPU_METRICS
                            .iter()
                            .all(|metric| cpu.spans[metric.index()].is_some())
                })
        })
        .count()
}

fn json_duration(value: &serde_json::Value) -> Duration {
    serde_json::from_value(value.clone()).expect("报告时间必须是有效的整数 secs/nanos Duration")
}

fn validate_pipelined_report_frames(document: &serde_json::Value) -> usize {
    let telemetry = &document["telemetry"];
    let cpu_frames = telemetry["cpu"]
        .as_array()
        .expect("报告必须保留 CPU 帧数组");
    let gpu_frames = telemetry["gpu"]
        .as_array()
        .expect("报告必须保留 GPU 帧数组");
    let pending = telemetry["gpu_sampling"]["pending"].as_u64().unwrap();
    assert!(pending <= u64::try_from(SLOT_COUNT).unwrap());
    let captured_at = json_duration(&document["captured_at"]);
    let mut render_frames = std::collections::BTreeSet::new();
    let mut joined = 0;
    for gpu in gpu_frames {
        let (Some(draw), Some(graph)) = (
            gpu["draw_commands"].get("Value"),
            gpu["render_graph"].get("Value"),
        ) else {
            continue;
        };
        assert!(json_duration(draw) <= json_duration(graph));
        let source = gpu["id"].as_u64().expect("GPU 源身份必须是整数 FrameId");
        let render_frame = gpu["render_frame"].as_u64().unwrap();
        let epoch = gpu["device_epoch"].as_u64().unwrap();
        assert!(epoch > 0);
        assert!(
            render_frames.insert((epoch, render_frame)),
            "同一设备渲染帧不能重复安装 GPU 数据"
        );
        let cpu = cpu_frames
            .iter()
            .find(|cpu| cpu["id"].as_u64() == Some(source))
            .unwrap_or_else(|| panic!("报告中的 GPU 源帧 {source} 必须关联同身份 CPU 行"));
        let source_at = json_duration(&gpu["at"]);
        assert_eq!(source_at, json_duration(&cpu["at"]));
        assert_eq!(gpu["context"], cpu["context"]);
        assert!(source_at <= captured_at);
        let spans: Vec<Option<Duration>> = serde_json::from_value(cpu["spans"].clone()).unwrap();
        assert_eq!(spans.len(), CpuMetric::ALL.len());
        assert!(spans[CpuMetric::Present.index()].is_none());
        if PIPELINED_CPU_METRICS
            .iter()
            .all(|metric| spans[metric.index()].is_some())
        {
            joined += 1;
        }
    }
    joined
}

fn verify_pipelined_json_report(telemetry: &Telemetry, captured_at: Duration) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("pipelined-telemetry.json");
    crate::developer_tools::report::write_report(&path, telemetry, captured_at).unwrap();
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    // 同一个生产报告写入器直接序列化同型模型，测试不重建另一份截图或显示层数据。
    assert_eq!(
        document["telemetry"],
        serde_json::to_value(telemetry).unwrap()
    );
    assert_eq!(
        document["captured_at"],
        serde_json::to_value(captured_at).unwrap()
    );
    let joined = validate_pipelined_report_frames(&document);
    assert_eq!(joined, joined_pipelined_samples(telemetry));
    assert!(joined >= REQUIRED_SAMPLES);
    let error = crate::developer_tools::report::write_report(&path, telemetry, captured_at)
        .expect_err("create_new 必须拒绝覆盖同一证据文件");
    assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
}

// 真实无窗口流水渲染将 CPU/GPU 同源帧准确连接到生产 JSON 报告，并保留证据文件。
#[test]
#[ignore = "真实无窗口 pipelined 结构化采集与生产 JSON 报告，不依赖截图，不覆盖设备故障恢复"]
fn offscreen_pipelined_timestamp_report_preserves_source_frames() {
    let mut fixture = Fixture::with_pipelined(true);
    fixture.until("真实 pipelined CPU/GPU 同源采集", |app| {
        joined_pipelined_samples(app.world().resource::<Telemetry>()) >= REQUIRED_SAMPLES
    });
    fixture.drain();
    assert!(
        fixture
            .app
            .world()
            .resource::<CapturedImage>()
            .colored_pixels
            .is_none(),
        "本用例不能通过截图推断调试数据正确"
    );
    let telemetry = fixture.app.world().resource::<Telemetry>().clone();
    let captured_at = fixture.app.world().resource::<FrameClock>().elapsed();
    verify_pipelined_json_report(&telemetry, captured_at);
}
