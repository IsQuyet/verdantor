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
    window::PresentMode,
};
use host::{ServerExitReason, ServerHandle};
use render::{NaturalScene, SceneLimits, SceneStats};
use replica::{ClientSession, install_client};

use crate::{
    config::{DISPLAY_CHUNKS, Options, ThreadBudget},
    runtime::{ClientRuntime, ShutdownReport},
    startup::{Integrated, start},
};

pub(crate) fn run(options: &Options) -> Result<(), Box<dyn Error>> {
    let Integrated {
        session,
        display,
        host,
        threads,
    } = start(options)?;
    let (runtime, completed) = ClientRuntime::new(display, options.smoke_frames);
    let outcome = catch_unwind(AssertUnwindSafe(move || {
        build_and_run(runtime, session, threads)
    }));
    host.request_stop();
    let shutdown = finish_shutdown(host, &completed);
    match outcome {
        Ok(Ok(exit)) => {
            let stats = shutdown?;
            if exit.is_error() {
                return Err("Bevy 图形运行以错误状态结束，请查看前面的诊断".into());
            }
            if let Some(stats) = stats {
                println!(
                    "运行结束：场景实体 {}，逻辑网格载荷 {} 字节，两端计算任务已退出",
                    stats.visible_meshes, stats.mesh_bytes
                );
            }
            Ok(())
        }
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
    }
}

fn build_and_run(
    runtime: ClientRuntime,
    session: ClientSession,
    threads: ThreadBudget,
) -> Result<AppExit, Box<dyn Error>> {
    let method = runtime
        .display()
        .map(render::NaturalDisplay::method)
        .ok_or("显示任务域在图形装配前已关闭")?;
    let mut app = App::new();
    app.insert_resource(runtime);
    app.add_plugins(
        DefaultPlugins
            .set(TaskPoolPlugin {
                task_pool_options: TaskPoolOptions::with_num_threads(threads.bevy),
            })
            .set(WindowPlugin {
                primary_window: Some(Window {
                    title: format!("Verdantor — {method:?}"),
                    resolution: (1280, 720).into(),
                    present_mode: PresentMode::AutoVsync,
                    ..default()
                }),
                ..default()
            }),
    );
    install_client(&mut app, session)?;
    crate::camera::install(&mut app)?;
    crate::runtime::install(&mut app);
    let material = app
        .world_mut()
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::srgb(0.55, 0.59, 0.53),
            perceptual_roughness: 0.95,
            ..default()
        });
    let limits = SceneLimits {
        max_meshes: NonZeroUsize::try_from(DISPLAY_CHUNKS)?,
        max_mesh_bytes: NonZeroUsize::try_from(128_usize * 1024 * 1024)?,
    };
    let scene = app
        .world()
        .resource::<ClientRuntime>()
        .display()
        .map(|display| NaturalScene::new(display, material, limits))
        .ok_or("显示任务域在图形装配前已关闭")?;
    app.insert_resource(scene);
    app.insert_resource(ClearColor(Color::srgb(0.48, 0.68, 0.88)));
    app.insert_resource(GlobalAmbientLight {
        brightness: 250.0,
        ..default()
    });
    app.add_systems(Startup, lighting);
    info!(
        "工作线程预算：共享生成与网格 {}，Bevy {}，提取器 {method:?}。WASD/QE 移动，按住右键转向，Esc 退出",
        threads.shared, threads.bevy
    );
    Ok(app.run())
}

fn lighting(mut commands: Commands<'_, '_>) {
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

fn finish_shutdown(
    host: ServerHandle,
    completed: &mpsc::Receiver<ShutdownReport>,
) -> Result<Option<SceneStats>, Box<dyn Error>> {
    let mut failures = Vec::new();
    let mut stats = None;
    match completed.recv() {
        Ok(report) => {
            stats = report.stats;
            if let Some(fault) = report.fault {
                failures.push(fault);
            }
            if !report.smoke_complete {
                failures.push("图形冒烟在目标帧数完成之前结束".to_owned());
            }
            match report.shutdown.wait() {
                Ok(end) => {
                    if let Some(fault) = end.fault {
                        failures.push(format!("显示任务域关闭失败：{fault}"));
                    }
                }
                Err(_) => failures.push("当前线程不能等待显示任务域关闭".to_owned()),
            }
        }
        Err(error) => failures.push(format!("未取得显示关闭凭证：{error}")),
    }
    match host.shutdown().wait() {
        Ok(report) => {
            if let ServerExitReason::Failed(fault) = report.reason {
                failures.push(format!("服务端运行失败：{fault}"));
            }
        }
        Err(_) => failures.push("当前线程不能等待服务端关闭".to_owned()),
    }
    if failures.is_empty() {
        Ok(stats)
    } else {
        Err(failures.join("\n").into())
    }
}
