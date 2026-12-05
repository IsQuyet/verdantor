//! 用真实离屏渲染和临时世界观察默认地形的阶段性资源占用。

use std::{
    ffi::OsString,
    fs::{File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant},
};

use bevy::{
    camera::RenderTarget,
    prelude::*,
    render::{
        RenderApp, RenderDebugFlags,
        render_resource::{CachedPipelineState, PipelineCache, TextureFormat},
        renderer::{RenderAdapterInfo, RenderDevice},
        settings::{MemoryHints, RenderCreation, WgpuSettings},
    },
    time::TimeUpdateStrategy,
    window::PrimaryWindow,
};
use devtools::{Reading, ShutdownStatus, Telemetry};
use render::NaturalScene;
use replica::{ClientSession, GroupId, install_client};
use serde_json::json;
use terrain_display::NaturalView;

use crate::{
    application::{finish_shutdown, lighting, prepare_content_gpu},
    camera::{self, FlyCamera},
    config::Options,
    retirement::RetirementWorker,
    runtime::{self, ClientRuntime},
    startup::{Integrated, start},
    world_owner::WorldOwner,
    world_switch::{self, RestartRequest, WorldScene, WorldSwitch},
};

use super::{
    headless::{APPLICATION_RUN, settled_memory_inventory},
    resource_frame_trace::FrameTrace,
    waiting::{WaitGuard, WaitState},
    world_switch_gpu::offscreen_app_with_debug,
};

const SAMPLE_PERIOD: Duration = Duration::from_millis(250);
const FRAME_PERIOD: Duration = Duration::from_nanos(1_000_000_000 / 60);
const LOAD_LIMIT: Duration = Duration::from_mins(3);
const REST: Duration = Duration::from_secs(5);
const MOVE: Duration = Duration::from_secs(7);

// 同一设备贯穿加载、跨区块移动和重开；两次完整场景均须收敛并正常释放所有者。
#[test]
#[ignore = "真实 WDDM 设备和完整默认视距，单独运行；输出 VERDANTOR_MEMORY_OUT"]
fn default_surface_resource_usage() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let output = std::env::var_os("VERDANTOR_MEMORY_OUT").expect("指定新的 JSONL 输出路径");
    let output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .unwrap();
    let mut samples = Samples::new(output);
    let retention = std::env::var_os("VERDANTOR_SOURCE_RETENTION").is_some();
    let edit = retention || std::env::var_os("VERDANTOR_MEMORY_EDIT").is_some();
    assert!(
        !edit || cfg!(feature = "memory-inventory"),
        "编辑专项夹具需要 memory-inventory"
    );
    let persistent_world = edit.then(|| tempfile::tempdir().unwrap());
    let options = resource_options(persistent_world.as_ref().map(tempfile::TempDir::path));
    let (factory, integrated) = start(&options).unwrap();
    let Integrated {
        connection,
        connector,
        display,
        host,
        ..
    } = integrated;
    let owner = WorldOwner::new(host, factory, RetirementWorker::start().unwrap());
    let settings = WorldScene::new(&options).unwrap();
    let scene = settings.create(&display);
    let (runtime, completion) =
        ClientRuntime::new_connected(display, &options, connector, connection.receipt);

    let (policy, memory_hints) = memory_policy();
    let main_draw_probe = std::env::var_os("VERDANTOR_MAIN_DRAW_PROBE").is_some();
    let mut app = resource_app(memory_hints, main_draw_probe);
    samples.frame_trace = FrameTrace::install(&mut app, main_draw_probe || retention);
    let adapter = app.world().resource::<RenderAdapterInfo>();
    samples.write(&json!({
        "kind": "configuration", "pid": std::process::id(), "meters": options.view_distance.meters(),
        "mesher": format!("{:?}", options.mesher), "shading": format!("{:?}", options.shading),
        "adapter": &adapter.name, "backend": format!("{:?}", adapter.backend),
        "target": [1280, 720], "native_window": false, "pipelined_rendering": false,
        "gpu_policy": policy, "source_retention": retention, "persistent_edit": edit,
        "fixed_movement_steps": edit && !retention, "main_draw_probe": main_draw_probe,
        "frame_trace": samples.frame_trace.is_some(),
    }));
    let target = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            1280,
            720,
            TextureFormat::Bgra8UnormSrgb,
            None,
        ));
    // 只为正式输入投影提供焦点事实；Winit 已禁用，相机始终输出到离屏纹理。
    app.world_mut().spawn((
        Window {
            focused: true,
            ..default()
        },
        PrimaryWindow,
    ));
    app.insert_resource(scene)
        .insert_resource(runtime)
        .insert_resource(ClearColor(Color::srgb(0.48, 0.68, 0.88)))
        .insert_resource(GlobalAmbientLight {
            brightness: 250.0,
            ..default()
        })
        .add_systems(Startup, (lighting, prepare_content_gpu))
        .add_systems(
            PostStartup,
            move |mut commands: Commands<'_, '_>,
                  camera: Single<'_, '_, Entity, With<FlyCamera>>| {
                commands
                    .entity(*camera)
                    .insert(RenderTarget::Image(target.clone().into()));
            },
        );
    install_client(&mut app, connection.session).unwrap();
    camera::install(&mut app);
    runtime::install(&mut app);
    world_switch::install(&mut app, owner.clone(), settings);
    let mut system_worker = devtools::install_system(&mut app).unwrap();

    samples.retention = retention;
    samples.main_draw_probe = main_draw_probe;
    measure_lifecycle(&mut app, &mut samples, edit);
    samples.finish_frame_trace(&app);
    drop(app);
    let status = system_worker.shutdown();
    let result = finish_shutdown(owner, &completion);
    samples.write(
        &json!({"kind": "shutdown", "sampler": format!("{status:?}"), "world_ok": result.is_ok()}),
    );
    assert_eq!(status, ShutdownStatus::Stopped);
    assert!(result.is_ok(), "{result:?}");
}

fn resource_options(world: Option<&Path>) -> Options {
    let pack = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base");
    let mut args = vec![
        OsString::from("--diagnostics"),
        OsString::from("--pack"),
        pack.into_os_string(),
    ];
    if let Some(meters) = std::env::var_os("VERDANTOR_MEMORY_METERS") {
        args.extend([OsString::from("--view-distance"), meters]);
    }
    if let Some(world) = world {
        args.extend([OsString::from("--world"), world.as_os_str().into()]);
    }
    let options = Options::parse(args).unwrap().unwrap();
    assert_eq!(
        options.mesher,
        NaturalView::Surface(mesh::NaturalMethod::SurfaceNets)
    );
    options
}

fn resource_app(memory_hints: MemoryHints, main_draw_probe: bool) -> App {
    let mut debug_flags = RenderDebugFlags::empty();
    debug_flags.set(
        RenderDebugFlags::ALLOW_COPIES_FROM_INDIRECT_PARAMETERS,
        main_draw_probe,
    );
    offscreen_app_with_debug(
        RenderCreation::from(WgpuSettings {
            memory_hints,
            ..default()
        }),
        debug_flags,
    )
}

fn memory_policy() -> (&'static str, MemoryHints) {
    match std::env::var("VERDANTOR_GPU_POLICY").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("performance") => {
            ("performance", MemoryHints::Performance)
        }
        Ok("memory") => ("memory", MemoryHints::MemoryUsage),
        other => panic!("未知 GPU 策略：{other:?}"),
    }
}

fn measure_lifecycle(app: &mut App, samples: &mut Samples, edit: bool) {
    samples.ready(app, "cold_load");
    samples.hold(app, "stable", REST);
    samples.gpu_blocks(app, "stable");
    let saved = edit.then(|| measure_persistent_edit(app, samples));
    let run = app.world().resource::<ClientSession>().run();
    let before = center(app);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyD);
    if edit && !samples.retention {
        samples.move_fixed_steps(app);
    } else {
        samples.hold(app, "moving", MOVE);
    }
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::KeyD);
    let after = center(app);
    assert!(
        before.is_some() && after.is_some() && after != before,
        "移动应跨区块：{before:?} → {after:?}"
    );
    samples.ready(app, "settling_after_move");
    #[cfg(feature = "memory-inventory")]
    if samples.retention {
        samples.record_sources(app, "settled_after_move");
    }
    samples.gpu_blocks(app, "settled_after_move");
    app.world_mut()
        .write_message(RestartRequest::Confirm)
        .unwrap();
    samples.ready(app, "reopen");
    let session = app.world().resource::<ClientSession>();
    assert_ne!(session.run(), run);
    if let Some(saved) = saved {
        let confirmed = session.replica(GroupId(0)).unwrap().confirmed();
        let restored = confirmed.at().unwrap().seq().value();
        assert_eq!(restored, saved, "重开必须恢复实际编辑的耐久提交");
        samples.write(&json!({"kind": "reopen_edit_restored", "sequence": restored}));
    }
    samples.hold(app, "reopened_stable", REST);
    samples.gpu_blocks(app, "reopened_stable");
}

#[cfg(feature = "memory-inventory")]
fn measure_persistent_edit(app: &mut App, samples: &mut Samples) -> u64 {
    let started = Instant::now();
    let saved = super::source_retention::measure_edit(app, |app, stage| {
        if let Some(trace) = &mut samples.frame_trace {
            trace.mark_edit(app, stage);
        }
        samples.record(app, stage);
        if samples.retention {
            samples.record_sources(app, stage);
        }
    });
    let sequence = saved.seq().value();
    samples.write(&json!({
        "kind": "source_edit_saved", "sequence": sequence, "elapsed_us": started.elapsed().as_micros(),
    }));
    sequence
}

#[cfg(not(feature = "memory-inventory"))]
fn measure_persistent_edit(_: &mut App, _: &mut Samples) -> u64 {
    unreachable!("编辑专项夹具需要 memory-inventory")
}

fn center(app: &App) -> Option<[i64; 3]> {
    match &app.world().resource::<Telemetry>().flow {
        Reading::Value(flow) => flow.value.center,
        Reading::Unavailable(_) => None,
    }
}

fn world_phase(world: &World) -> &'static str {
    match world.resource::<WorldSwitch>() {
        WorldSwitch::Active => "active",
        WorldSwitch::Confirming => "confirming",
        WorldSwitch::Flushing(_) => "flushing",
        WorldSwitch::Retiring(_) => "retiring",
        WorldSwitch::Retired(_) => "retired",
        WorldSwitch::Starting => "starting",
        WorldSwitch::Loading { .. } => "loading",
        WorldSwitch::Failed { reason, .. } => panic!("重开失败：{reason}"),
    }
}

struct Samples {
    sink: BufWriter<File>,
    since_sample: Instant,
    update_times: Vec<Duration>,
    retention: bool,
    main_draw_probe: bool,
    frame_trace: Option<FrameTrace>,
}

impl Samples {
    fn new(sink: File) -> Self {
        Self {
            sink: BufWriter::new(sink),
            since_sample: Instant::now(),
            update_times: Vec::new(),
            retention: false,
            main_draw_probe: false,
            frame_trace: None,
        }
    }

    fn finish_frame_trace(&mut self, app: &App) {
        if let Some(trace) = &mut self.frame_trace {
            trace.finish(app);
        }
    }

    fn timing(&mut self, stage: &str) {
        self.update_times.sort_unstable();
        let count = self.update_times.len();
        let percentile =
            |percent: usize| self.update_times[(count * percent).div_ceil(100) - 1].as_micros();
        self.write(&json!({
            "kind": "update_timing", "stage": stage, "frames": count,
            "p50_us": percentile(50), "p95_us": percentile(95),
            "p99_us": percentile(99), "max_us": percentile(100),
        }));
        self.update_times.clear();
    }

    fn gpu_blocks(&mut self, app: &mut App, stage: &str) {
        if self.main_draw_probe {
            let measured = super::main_draw_probe::capture(app);
            self.write(&json!({"kind": "main_draw_probe", "stage": stage, "counts": measured}));
            let views = super::batch_probe::capture(app.sub_app(RenderApp).world());
            self.write(&json!({"kind": "scene_batch_probe", "stage": stage, "views": views}));
        }
        let device = app.world().resource::<RenderDevice>();
        let Some(report) = device.wgpu_device().generate_allocator_report() else {
            self.write(&json!({"kind": "gpu_blocks", "stage": stage, "reason": "allocator report unavailable"}));
            return;
        };
        let blocks = report.blocks.iter().map(|block| {
            let mut allocations = report.allocations[block.allocations.clone()].iter().collect::<Vec<_>>();
            allocations.sort_unstable_by_key(|alloc| alloc.offset);
            let mut end = 0;
            let mut free_spans = Vec::new();
            for alloc in &allocations {
                assert!(alloc.offset >= end && alloc.offset + alloc.size <= block.size);
                if alloc.offset > end {
                    free_spans.push(alloc.offset - end);
                }
                end = alloc.offset + alloc.size;
            }
            let used: u64 = allocations.iter().map(|alloc| alloc.size).sum();
            if block.size > end {
                free_spans.push(block.size - end);
            }
            assert_eq!(used + free_spans.iter().sum::<u64>(), block.size);
            let large = allocations.iter().filter(|alloc| alloc.size >= 4 * 1024 * 1024).map(|alloc| {
                json!({"name": alloc.name, "offset": alloc.offset, "bytes": alloc.size})
            }).collect::<Vec<_>>();
            json!({
                "bytes": block.size, "used": used, "count": allocations.len(), "tail_free": block.size - end,
                "largest_free_span": free_spans.into_iter().max().unwrap_or(0), "large_allocations": large,
            })
        }).collect::<Vec<_>>();
        self.write(&json!({
            "kind": "gpu_blocks", "stage": stage, "allocated": report.total_allocated_bytes,
            "reserved": report.total_reserved_bytes, "blocks": blocks,
        }));
    }

    fn write(&mut self, row: &serde_json::Value) {
        serde_json::to_writer(&mut self.sink, row).unwrap();
        writeln!(self.sink).unwrap();
        self.sink.flush().unwrap();
    }

    #[cfg(feature = "memory-inventory")]
    fn record_sources(&mut self, app: &App, stage: &str) {
        if let Some(row) = super::source_retention::snapshot(app, stage) {
            self.write(&row);
        }
    }

    fn record(&mut self, app: &App, stage: &str) {
        self.since_sample = Instant::now();
        let world = app.world();
        let telemetry = world.resource::<Telemetry>();
        let scene = world
            .get_resource::<NaturalScene>()
            .map(NaturalScene::stats);
        self.write(&json!({
            "kind": "sample", "stage": stage, "at": telemetry.at,
            "world_phase": world_phase(world),
            "scene_asset_bytes": scene.map(|stats| stats.asset_bytes),
            "scene_preparation_bytes": scene.map(|stats| stats.preparation_bytes),
            "scene_packing": scene.map(|stats| stats.packing),
            "scene_ready_waiting": scene.map(|stats| stats.prepared),
            "flow": &telemetry.flow, "process": &telemetry.process, "gpu_process": &telemetry.gpu_process,
            "payload": &telemetry.payload, "gpu_allocator": &telemetry.gpu_allocator,
            "gpu_logical": &telemetry.gpu_logical,
        }));
        #[cfg(feature = "memory-inventory")]
        if self.retention
            && matches!(
                stage,
                "stable" | "moving" | "settling_after_move" | "reopened_stable"
            )
        {
            self.record_sources(app, stage);
        }
    }

    fn step(&mut self, app: &mut App, stage: &str) {
        let started = Instant::now();
        app.update();
        let update = started.elapsed();
        self.update_times.push(update);
        if let Some(trace) = &mut self.frame_trace {
            trace.record(app, stage, world_phase(app.world()), update);
        }
        assert!(
            app.should_exit().is_none(),
            "{stage}：离屏客户端提前请求退出"
        );
        if self.since_sample.elapsed() >= SAMPLE_PERIOD {
            self.record(app, stage);
        }
        thread::sleep(FRAME_PERIOD.saturating_sub(started.elapsed()));
    }

    fn ready(&mut self, app: &mut App, stage: &'static str) {
        let mut wait = WaitGuard::new(stage, LOAD_LIMIT);
        loop {
            self.step(app, stage);
            if world_phase(app.world()) == "active"
                && let Some(inventory) = settled_memory_inventory(app)
            {
                let cache = app.sub_app(RenderApp).world().resource::<PipelineCache>();
                for pipeline in cache.pipelines() {
                    if let CachedPipelineState::Err(error) = &pipeline.state {
                        panic!("离屏渲染管线失败：{error}");
                    }
                }
                let at = app.world().resource::<Telemetry>().at;
                self.write(&json!({
                    "kind": "settled", "stage": stage, "at": at, "center": center(app),
                    "records": inventory.records, "confirmed_chunks": inventory.confirmed_chunks,
                    "nonempty": inventory.nonempty, "vertices": inventory.vertices, "indices": inventory.indices,
                    "cpu_display_accounted_bytes": inventory.cached_bytes,
                    "cpu_scene_asset_plan_bytes": inventory.cpu_asset_plan_bytes,
                }));
                self.timing(stage);
                return;
            }
            wait.check(Instant::now(), WaitState::Pending, || {
                let world = app.world();
                (
                    world_phase(world),
                    world.resource::<Telemetry>().flow.clone(),
                )
            });
        }
    }

    fn move_fixed_steps(&mut self, app: &mut App) {
        let previous = std::mem::replace(
            &mut *app.world_mut().resource_mut::<TimeUpdateStrategy>(),
            TimeUpdateStrategy::ManualDuration(FRAME_PERIOD),
        );
        self.record(app, "moving");
        // 配对时让同一段输入推进相同的模拟距离；app.update 仍按实际墙钟计时。
        let frames = MOVE.as_nanos().div_ceil(FRAME_PERIOD.as_nanos());
        for _ in 0..frames {
            self.step(app, "moving");
        }
        self.record(app, "moving");
        self.timing("moving");
        app.insert_resource(previous);
    }

    fn hold(&mut self, app: &mut App, stage: &str, duration: Duration) {
        self.record(app, stage);
        let started = Instant::now();
        while started.elapsed() < duration {
            self.step(app, stage);
        }
        self.record(app, stage);
        self.timing(stage);
    }
}
