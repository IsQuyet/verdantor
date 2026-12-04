use std::{
    error::Error,
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::mpsc,
};

use bevy::{
    app::{TaskPoolOptions, TaskPoolPlugin},
    light::CascadeShadowConfigBuilder,
    prelude::*,
    render::renderer::RenderDevice,
    window::PresentMode,
};
use render::{ContentGpuLimits, SceneStats, TerrainPlugin, TerrainResources};
use replica::{ClientSession, install_client};

use crate::{
    config::{
        CONTENT_GPU_BYTES, CONTENT_GPU_VERSIONS, DISPLAY_BUILD_BYTES, DISPLAY_MESH_BYTES, MAX_WAIT,
        Options, SCENE_ASSET_BYTES, ThreadBudget, window_title,
    },
    connection::ConnectedClient,
    error::StartupError,
    retirement::RetirementWorker,
    runtime::{ClientRuntime, ShutdownReport},
    startup::{Integrated, start},
    world_owner::WorldOwner,
    world_switch::{self, WorldScene},
};

pub(crate) fn run(options: &Options) -> Result<(), Box<dyn Error>> {
    for (kind, path) in [
        ("网格截图", options.smoke_image.as_deref()),
        ("诊断报告", options.diagnostics_report.as_deref()),
    ] {
        if let Some(path) = path {
            crate::output::check_new_output_location(path)
                .map_err(|error| format!("{kind}输出 {} 不可用：{error}", path.display()))?;
        }
    }
    let (app, profiling) = crate::profiling::initialize(options)?;
    let retirement = RetirementWorker::start().map_err(StartupError::RetirementWorker)?;
    let (worlds, integrated) = start(options)?;
    let Integrated {
        connection,
        connector,
        display,
        host,
        threads,
    } = integrated;
    let ConnectedClient { session, receipt } = connection;
    let (runtime, completed) = ClientRuntime::new_connected(display, options, connector, receipt);
    let owner = WorldOwner::new(host, worlds, retirement);
    let app_owner = owner.clone();
    let outcome = catch_unwind(AssertUnwindSafe(move || {
        build_and_run(app, runtime, session, threads, options, app_owner)
    }));
    let shutdown = finish_shutdown(owner, &completed);
    let result = match outcome {
        Ok(Ok(exit)) => shutdown.and_then(|stats| {
            if exit.is_error() {
                return Err("Bevy 图形运行以错误状态结束，请查看前面的诊断".into());
            }
            if let Some(stats) = stats {
                println!(
                    "运行结束：场景实体 {}，独占 GPU 资产组载荷 {} 字节，两端计算任务已退出",
                    stats.visible_meshes, stats.asset_bytes
                );
            }
            Ok(())
        }),
        Ok(Err(error)) => match shutdown {
            Ok(_) => Err(error),
            Err(shutdown) => Err(format!("{error}\n关闭阶段：{shutdown}").into()),
        },
        Err(payload) => {
            if let Err(error) = shutdown {
                eprintln!("异常后的关闭阶段失败：{error}");
            }
            std::panic::resume_unwind(payload);
        }
    };
    profiling.finish(result.is_ok());
    result
}

fn build_and_run(
    mut app: App,
    runtime: ClientRuntime,
    session: ClientSession,
    threads: ThreadBudget,
    options: &Options,
    owner: WorldOwner,
) -> Result<AppExit, Box<dyn Error>> {
    let shading = options.shading;
    let diagnostics = options.diagnostics;
    let debug_ui = options.debug_ui;
    let diagnostics_report = options.diagnostics_report.as_deref();
    let mode = runtime
        .display()
        .map(terrain_display::NaturalDisplay::mode)
        .ok_or("显示任务域在图形装配前已关闭")?;
    let view_distance = runtime.view_distance();
    let settings = WorldScene::new(options)?;
    app.insert_resource(runtime);
    app.add_plugins(
        DefaultPlugins
            .build()
            .disable::<bevy::log::LogPlugin>()
            .set(TaskPoolPlugin {
                task_pool_options: TaskPoolOptions::with_num_threads(threads.bevy),
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: window_title(mode),
                    resolution: (1280, 720).into(),
                    present_mode: PresentMode::AutoVsync,
                    ..default()
                }),
                // 持久化世界关闭前须经过统一排空与保存故障确认，不能由 Bevy 直接销毁窗口。
                close_when_requested: !owner.is_persistent(),
                ..default()
            }),
    );
    if diagnostics {
        crate::gpu_diagnostics::install(&mut app);
    }
    #[cfg(feature = "profiling")]
    if !app.is_plugin_added::<bevy::render::diagnostic::RenderDiagnosticsPlugin>() {
        app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
    }
    install_client(&mut app, session)?;
    crate::camera::install(&mut app);
    crate::runtime::install(&mut app);
    world_switch::install(&mut app, owner, settings);
    let report_receipt = diagnostics_report
        .map(|path| devtools::install_exit_report(&mut app, path))
        .transpose()?;
    app.insert_resource(devtools::MeshSelection::new(
        crate::config::MESHERS.map(|choice| (choice.name, choice.mode)),
    ));
    let interactive = !app.world().resource::<ClientRuntime>().smoke_active();
    devtools::install_graphics(&mut app, debug_ui, interactive);
    if interactive {
        crate::control_config::ControlConfig::install(&mut app);
        crate::edit_preview::install(&mut app);
        crate::play_shell::install(&mut app);
    }
    app.add_plugins(TerrainPlugin);
    let scene = app
        .world()
        .resource::<ClientRuntime>()
        .display()
        .map(|display| settings.create(display))
        .ok_or("显示任务域在图形装配前已关闭")?;
    app.insert_resource(scene);
    app.insert_resource(ClearColor(Color::srgb(0.48, 0.68, 0.88)));
    app.insert_resource(GlobalAmbientLight {
        brightness: 250.0,
        ..default()
    });
    app.add_systems(Startup, (lighting, prepare_content_gpu));
    info!(
        "视距请求 {}m，整块半径 {}，显示 {} 块，输入含边带 {} 块。订阅等待上限 {}s 是协议存活边界，不是性能目标",
        view_distance.meters(),
        view_distance.radius(),
        view_distance.display_chunks(),
        view_distance.input_chunks(),
        MAX_WAIT.as_secs(),
    );
    info!(
        "显式逻辑载荷上限：CPU 显示总量 {DISPLAY_MESH_BYTES} 字节，单任务构建 {DISPLAY_BUILD_BYTES} 字节，场景独占资产 {SCENE_ASSET_BYTES} 字节，不预先分配，不表示物理内存或显存占用"
    );
    info!(
        "工作线程预算：共享生成与网格 {}，Bevy {}，显示模式 {mode:?}，着色 {shading:?}",
        threads.shared, threads.bevy
    );
    run_app(app, report_receipt)
}

fn run_app(
    mut app: App,
    report_receipt: Option<devtools::ExitReportReceipt>,
) -> Result<AppExit, Box<dyn Error>> {
    #[cfg(feature = "telemetry")]
    let mut system_sampler: Option<devtools::ShutdownHandle> = devtools::install_system(&mut app);
    // App::run 把原 App 移入 runner，返回后的空 App 不再持有其资源。
    // 关闭凭证必须在运行前取出，且在捕获展开后仍在 ECS 之外有界等待。
    let outcome = catch_unwind(AssertUnwindSafe(|| app.run()));
    #[cfg(feature = "telemetry")]
    if let Some(status) = system_sampler
        .as_mut()
        .map(devtools::ShutdownHandle::shutdown)
        && status != devtools::ShutdownStatus::Stopped
    {
        // 辅助查询不能取消 WMI。仍明确报告实际关闭状态，但不改写游戏或报告的结果。
        warn!("操作系统辅助诊断关闭结果：{status:?}，游戏与输出结果独立判定");
    }
    match outcome {
        Ok(exit) => {
            let report_result = report_receipt
                .map(devtools::ExitReportReceipt::finish)
                .transpose()
                .map_err(|error| format!("退出诊断报告失败：{error}"))?;
            if let Some(path) = report_result {
                info!("退出诊断报告已保存：{}", path.display());
            }
            Ok(exit)
        }
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

pub(crate) fn prepare_content_gpu(
    mut commands: Commands<'_, '_>,
    device: Res<'_, RenderDevice>,
    mut runtime: ResMut<'_, ClientRuntime>,
    mut exit: MessageWriter<'_, AppExit>,
) {
    let limits = NonZeroUsize::try_from(CONTENT_GPU_BYTES).and_then(|bytes| {
        NonZeroUsize::try_from(CONTENT_GPU_VERSIONS).map(|versions| (bytes, versions))
    });
    let result = limits
        .map_err(|error| error.to_string())
        .and_then(|(bytes, versions)| {
            ContentGpuLimits::new(bytes, versions, &device.into_inner().limits())
                .map_err(|error| error.to_string())
        });
    match result {
        Ok(limits) => {
            commands.insert_resource(TerrainResources::new(limits));
        }
        Err(error) => {
            runtime.fail(format!("内容 GPU 资源初始化失败：{error}"));
            exit.write(AppExit::error());
        }
    }
}

pub(crate) fn lighting(mut commands: Commands<'_, '_>) {
    commands.spawn((
        DirectionalLight {
            illuminance: 15_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(EulerRot::XYZ, -0.8, -0.5, 0.0)),
        CascadeShadowConfigBuilder {
            first_cascade_far_bound: 12.0,
            maximum_distance: 96.0,
            ..default()
        }
        .build(),
    ));
}

pub(crate) fn finish_shutdown(
    owner: WorldOwner,
    completed: &mpsc::Receiver<ShutdownReport>,
) -> Result<Option<SceneStats>, Box<dyn Error>> {
    owner.stop_active();
    #[cfg(feature = "profiling")]
    let _shutdown = tracing::info_span!(target: "verdantor::profiling", "app.shutdown").entered();
    let mut failures = Vec::new();
    let (stats, display) = match completed.recv() {
        Ok(report) => {
            if let Some(fault) = report.fault {
                failures.push(fault);
            }
            if !report.smoke_complete {
                failures.push("图形冒烟未完成目标帧、GPU 回读及请求的 PNG 输出验证".to_owned());
            }
            (report.stats, report.display_shutdown)
        }
        Err(error) => {
            failures.push(format!("未取得客户端退出报告：{error}"));
            (None, None)
        }
    };
    failures.extend(owner.finish(display));
    if failures.is_empty() {
        Ok(stats)
    } else {
        Err(failures.join("\n").into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 即使 Bevy runner 展开，外层也能收取两个任务域的终态并回收工作线程。
    #[test]
    fn runner_unwind_still_joins_the_world_retirement_worker() {
        let options = Options {
            content: crate::config::ContentInput::Packs(vec![
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../content/verdantor.base"),
            ]),
            view_distance: crate::config::ViewDistance::new(16.0).unwrap(),
            ..Options::parse([]).unwrap().unwrap()
        };
        let worker = RetirementWorker::start().unwrap();
        let (worlds, integrated) = start(&options).unwrap();
        let Integrated {
            connection,
            connector,
            display,
            host,
            ..
        } = integrated;
        let (runtime, completed) =
            ClientRuntime::new_connected(display, &options, connector, connection.receipt);
        let mut app = App::new();
        install_client(&mut app, connection.session).unwrap();
        app.insert_resource(runtime);
        let owner = WorldOwner::new(host, worlds, worker);
        world_switch::install(&mut app, owner.clone(), WorldScene::new(&options).unwrap());
        app.set_runner(|_app| panic!("模拟窗口运行异常"));

        let outcome = catch_unwind(AssertUnwindSafe(|| app.run()));
        assert!(outcome.is_err());
        assert!(finish_shutdown(owner, &completed).is_ok());
    }

    // 已有输出在加载内容和启动世界任务之前被拒绝，原有证据保持完整。
    #[test]
    fn existing_outputs_are_rejected_before_loading_content_or_starting_world_tasks() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("evidence.png");
        std::fs::write(&path, b"existing evidence").unwrap();
        for (flag, kind) in [
            ("--smoke-image", "网格截图"),
            ("--diagnostics-report", "诊断报告"),
        ] {
            let options = Options::parse([
                "--pack".into(),
                directory.path().join("missing-content").into_os_string(),
                "--smoke-frames".into(),
                "1".into(),
                flag.into(),
                path.clone().into_os_string(),
            ])
            .unwrap()
            .unwrap();
            let error = run(&options).unwrap_err().to_string();
            assert!(error.contains(kind), "{error}");
            assert!(error.contains("拒绝覆盖已有输出"), "{error}");
            assert_eq!(std::fs::read(&path).unwrap(), b"existing evidence");
        }
    }
}
