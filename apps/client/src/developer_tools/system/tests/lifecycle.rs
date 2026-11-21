use std::panic::{AssertUnwindSafe, catch_unwind};

use bevy::{
    ecs::schedule::{Schedules, SingleThreadedExecutor},
    prelude::{App, Update},
};

use super::super::super::model::{Reading, Telemetry, Unavailable};
use super::super::{ShutdownHandle, ShutdownStatus, install};

fn test_app() -> App {
    let mut app = App::new();
    // 此夹具只验证单个 collect 与 I/O 线程。App 的 First 消息维护和 Last 清理
    // 同样会执行调度，全部显式顺序运行，避免任何一项先行懒建进程全局计算池。
    app.init_schedule(Update);
    for (_, schedule) in app.world_mut().resource_mut::<Schedules>().iter_mut() {
        schedule.set_executor(SingleThreadedExecutor::new());
    }
    app
}

// 安装幂等，默认关闭不要求渲染设备，也不会初始化 WMI。
#[test]
fn installation_is_idempotent_and_disabled_collection_requires_no_device() {
    let mut app = test_app();
    let mut shutdown: ShutdownHandle = install(&mut app).unwrap();
    assert!(install(&mut app).is_none());
    app.update();
    let telemetry = app.world().resource::<Telemetry>();
    assert!(matches!(
        telemetry.process,
        Reading::Unavailable(Unavailable::Disabled)
    ));
    assert!(matches!(
        telemetry.gpu_process,
        Reading::Unavailable(Unavailable::NoRenderDevice)
    ));
    assert_eq!(shutdown.shutdown(), ShutdownStatus::Stopped);
}

// 已关闭资源保留安装身份，重复 install 不会创建替代采样线程。
#[test]
fn installation_after_shutdown_does_not_reopen_the_worker() {
    let mut app = test_app();
    let mut shutdown = install(&mut app).unwrap();
    assert_eq!(shutdown.shutdown(), ShutdownStatus::Stopped);
    assert!(install(&mut app).is_none());
    assert_eq!(shutdown.shutdown(), ShutdownStatus::Stopped);
}

// World 析构只发停止请求，真正的有界等待仍能在资源池之外完成。
#[test]
fn shutdown_handle_survives_world_destruction() {
    let mut app = test_app();
    let mut shutdown = install(&mut app).unwrap();
    drop(app);
    assert_eq!(shutdown.shutdown(), ShutdownStatus::Stopped);
}

// Bevy run 消耗原 World 后，显式句柄仍可回收原线程，不能再向空 App 索取资源。
#[test]
fn retained_shutdown_handle_survives_app_run() {
    let mut app = test_app();
    let mut shutdown = install(&mut app).unwrap();
    let _exit = app.run();
    assert!(!app.world().contains_resource::<Telemetry>());
    assert_eq!(shutdown.shutdown(), ShutdownStatus::Stopped);
}

// runner panic 先由调用者捕获，句柄留在 unwind 范围外，仍可显式有界等待。
#[test]
fn retained_shutdown_handle_can_close_after_a_caught_runner_panic() {
    let mut app = test_app();
    let mut shutdown = install(&mut app).unwrap();
    app.set_runner(|_app| panic!("fake runner panic"));
    let result = catch_unwind(AssertUnwindSafe(|| app.run()));
    assert!(result.is_err());
    assert_eq!(shutdown.shutdown(), ShutdownStatus::Stopped);
}

// 真实系统证据单独执行，既不使用 fixture，也不创建窗口或渲染设备。
#[cfg(windows)]
#[test]
#[ignore = "访问本进程真实 Windows WMI，由统一验证显式执行，不属于纯单元测试"]
fn real_windows_process_memory_round_trip_without_a_render_device() {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    use bevy::render::renderer::RenderDevice;

    use super::super::super::clock::{DiagnosticsControl, FrameClock};

    let mut app = test_app();
    let mut shutdown = install(&mut app).unwrap();
    assert!(!app.world().contains_resource::<RenderDevice>());
    app.world_mut()
        .resource_mut::<DiagnosticsControl>()
        .recording = true;
    let started = Instant::now();
    let process = loop {
        app.update();
        match &app.world().resource::<Telemetry>().process {
            Reading::Value(observed) => break Ok(observed.clone()),
            Reading::Unavailable(
                Unavailable::Failed(reason) | Unavailable::Unsupported(reason),
            ) => {
                break Err(reason.clone());
            }
            Reading::Unavailable(_) => {}
        }
        if started.elapsed() >= Duration::from_secs(15) {
            break Err("Timed out waiting for the real process memory sample".to_owned());
        }
        thread::sleep(Duration::from_millis(5));
    };
    let gpu_without_device = matches!(
        app.world().resource::<Telemetry>().gpu_process,
        Reading::Unavailable(Unavailable::NoRenderDevice)
    );
    let uses_session_clock = process
        .as_ref()
        .is_ok_and(|observed| observed.at <= app.world().resource::<FrameClock>().elapsed());
    // 撤销记录请求只暂停采集，World 和外部句柄仍保持原应用身份。
    app.world_mut()
        .resource_mut::<DiagnosticsControl>()
        .recording = false;
    app.update();
    let paused = matches!(
        app.world().resource::<Telemetry>().process,
        Reading::Unavailable(Unavailable::Disabled)
    );
    let paused_gpu_without_device = matches!(
        app.world().resource::<Telemetry>().gpu_process,
        Reading::Unavailable(Unavailable::NoRenderDevice)
    );
    drop(app);
    // 先完成显式关闭，再判定采样证据，失败也不会略过有界等待。
    let closed = shutdown.shutdown();
    assert_eq!(closed, ShutdownStatus::Stopped);
    let observed = process.unwrap_or_else(|reason| {
        panic!(
            "Real WMI memory sampling for PID {} failed: {reason}",
            std::process::id()
        )
    });
    assert!(observed.value.working_set > 0);
    assert!(observed.value.peak_working_set >= observed.value.working_set);
    assert!(uses_session_clock);
    assert!(gpu_without_device);
    assert!(paused);
    assert!(paused_gpu_without_device);
}
