use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    prelude::*,
    window::{PrimaryWindow, WindowCloseRequested},
};
use render::NaturalScene;
use replica::ClientSession;

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    waiting::{WaitGuard, WaitState},
};
use crate::{
    application::finish_shutdown,
    config::{ContentInput, Options, ViewDistance},
    retirement::RetirementWorker,
    runtime::{ClientRuntime, ClientWork, ShutdownReport},
    startup::start,
    world_switch::{self, RestartConfirmed, WorldOwner, WorldSwitch},
};

fn fixture() -> (
    App,
    WorldOwner,
    mpsc::Receiver<ShutdownReport>,
    mpsc::Sender<()>,
) {
    let options = Options {
        content: ContentInput::Packs(vec![
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
        ]),
        view_distance: ViewDistance::new(16.0).unwrap(),
        ..Options::parse([]).unwrap().unwrap()
    };
    let (_, integrated) = start(&options).unwrap();
    let (mut app, host, completed) = headless_integrated(App::new(), &options, integrated);
    let (worker, release) = RetirementWorker::start_paused().unwrap();
    let owner = WorldOwner::new(host, worker);
    // 将停止等待的信箱交还调用者，夹具内外都在回收器之前析构它。
    let release_on_drop = release;
    world_switch::install(&mut app, owner.clone());
    (app, owner, completed, release_on_drop)
}

fn confirm(app: &mut App) {
    app.world_mut().write_message(RestartConfirmed).unwrap();
}

#[derive(Resource, Default)]
struct NavigationFrames(usize);

fn count_navigation(mut frames: ResMut<NavigationFrames>) {
    frames.0 += 1;
}

// 确认帧开始就停止旧世界工作，CPU 与脱离渲染器的场景退役结束后才进入空槽就绪。
#[test]
fn a_confirmed_switch_removes_the_world_before_navigation_and_retires_it() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let (mut app, owner, completed, release) = fixture();
    app.init_resource::<NavigationFrames>();
    app.add_systems(Update, count_navigation.in_set(ClientWork::Navigate));
    app.update();
    assert_eq!(app.world().resource::<NavigationFrames>().0, 1);

    confirm(&mut app);
    app.update();
    assert_eq!(app.world().resource::<NavigationFrames>().0, 1);
    assert!(!app.world().contains_resource::<ClientSession>());
    assert!(!app.world().contains_resource::<NaturalScene>());
    assert!(app.world().resource::<ClientRuntime>().display().is_none());

    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Retiring(_)
    ));
    release.send(()).unwrap();
    let mut wait = WaitGuard::new("旧世界退役", Duration::from_secs(30));
    loop {
        let state = match app.world().resource::<WorldSwitch>() {
            WorldSwitch::Retiring(_) => WaitState::Pending,
            WorldSwitch::Retired => WaitState::Ready,
            _ => WaitState::Failed("未进入退役或退役失败".to_owned()),
        };
        if wait.check(Instant::now(), state, || {
            app.world().resource::<NavigationFrames>().0
        }) {
            break;
        }
        app.update();
        thread::yield_now();
    }
    confirm(&mut app);
    app.update();
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Retired
    ));
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
}

// 主窗口同帧关闭请求优先，旧世界不进入重开退役路径，由正常退出收尾。
#[test]
fn a_primary_window_close_wins_over_a_same_frame_confirmation() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let (mut app, owner, completed, release) = fixture();
    release.send(()).unwrap();
    let window = app
        .world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(app.world())
        .unwrap();
    confirm(&mut app);
    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    app.update();
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Active
    ));
    assert!(app.world().contains_resource::<ClientSession>());
    assert!(app.world().contains_resource::<NaturalScene>());
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
}

// 已确认退役后 runner 无论返回还是展开，外层均收齐已经移交的 CPU 关闭凭证。
#[test]
fn exiting_during_retirement_joins_the_cpu_worker_after_the_world_is_gone() {
    let _application = APPLICATION_RUN.lock().unwrap();
    for unwind in [false, true] {
        let (mut app, owner, completed, release) = fixture();
        confirm(&mut app);
        let (retiring, stage) = mpsc::channel();
        app.set_runner(move |mut app| {
            app.update();
            assert!(!app.world().contains_resource::<ClientSession>());
            assert!(matches!(
                app.world().resource::<WorldSwitch>(),
                WorldSwitch::Retiring(_)
            ));
            retiring.send(()).unwrap();
            assert!(!unwind, "模拟退役期间窗口展开");
            AppExit::Success
        });
        let outcome = catch_unwind(AssertUnwindSafe(|| app.run()));
        release.send(()).unwrap();
        assert!(stage.try_recv().is_ok(), "runner 须实际进入在途退役");
        assert_eq!(outcome.is_err(), unwind);
        assert!(finish_shutdown(owner, &completed).is_ok());
    }
}
