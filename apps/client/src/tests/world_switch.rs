use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    prelude::*,
    window::{ClosingWindow, PrimaryWindow, WindowCloseRequested},
};
use render::NaturalScene;
use replica::ClientSession;
use terrain_display::NaturalView;
use world_state::{RunEpoch, WorldRun};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    waiting::{WaitGuard, WaitState},
};
use crate::{
    application::finish_shutdown,
    config::{ContentInput, Options, ViewDistance},
    error::StartupError,
    retirement::RetirementWorker,
    runtime::{ClientRuntime, ClientWork, GROUP, ShutdownReport},
    startup::{Integrated, WorldFactory, start, start_with_step_terrain},
    world_owner::WorldOwner,
    world_switch::{self, RestartRequest, WorldScene, WorldSwitch},
};

fn fixture(
    start_world: fn(&Options) -> Result<(WorldFactory, Integrated), StartupError>,
) -> (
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
    let (factory, mut integrated) = start_world(&options).unwrap();
    integrated.display.set_mode(NaturalView::RawCubes).unwrap();
    let (mut app, host, completed) = headless_integrated(App::new(), &options, integrated);
    let (worker, release) = RetirementWorker::start_paused().unwrap();
    let owner = WorldOwner::new(host, factory, worker);
    // 将停止等待的信箱交还调用者，夹具内外都在回收器之前析构它。
    let release_on_drop = release;
    world_switch::install(&mut app, owner.clone(), WorldScene::new(&options).unwrap());
    (app, owner, completed, release_on_drop)
}

fn confirm(app: &mut App) {
    app.world_mut()
        .write_message(RestartRequest::Confirm)
        .unwrap();
}

fn tap(app: &mut App, key: KeyCode) {
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(key);
    app.update();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(key);
}

fn title(app: &mut App) -> String {
    app.world_mut()
        .query_filtered::<&Window, With<PrimaryWindow>>()
        .single(app.world())
        .unwrap()
        .title
        .clone()
}

#[derive(Resource, Default)]
struct NavigationFrames(usize);

fn count_navigation(mut frames: ResMut<NavigationFrames>) {
    frames.0 += 1;
}

#[track_caller]
fn await_switch(app: &mut App, label: &'static str, ready: impl Fn(&World) -> bool) {
    let mut wait = WaitGuard::new(label, Duration::from_secs(30));
    loop {
        let world = app.world();
        let phase = world.resource::<WorldSwitch>();
        let runtime = world.resource::<ClientRuntime>();
        let replica = world
            .get_resource::<ClientSession>()
            .and_then(|session| session.replica(GROUP));
        let scene = world.get_resource::<NaturalScene>();
        let state = if let WorldSwitch::Failed { reason, .. } = phase {
            WaitState::Failed(reason.clone())
        } else if let Some(exit) = app.should_exit() {
            WaitState::Failed(format!("应用已退出：{exit:?}"))
        } else if ready(world) {
            WaitState::Ready
        } else {
            WaitState::Pending
        };
        if wait.check(Instant::now(), state, || {
            (
                phase
                    .notice(false, &player_controls::Bindings::default())
                    .map(std::borrow::Cow::into_owned),
                replica.map(|r| (r.run_id(), r.confirmed().len())),
                runtime
                    .display()
                    .map(terrain_display::NaturalDisplay::stats),
                scene.map(NaturalScene::stats),
            )
        }) {
            return;
        }
        app.update();
        thread::yield_now();
    }
}

fn confirmed_run(world: &World) -> Option<WorldRun> {
    let replica = world.get_resource::<ClientSession>()?.replica(GROUP)?;
    replica.confirmed().at().map(world_state::CommitPoint::run)
}

fn has_visible_scene(world: &World) -> bool {
    world
        .get_resource::<NaturalScene>()
        .is_some_and(|scene| scene.stats().visible_meshes != 0)
}

fn await_retired(app: &mut App) {
    let mut wait = WaitGuard::new("旧世界退役", Duration::from_secs(30));
    loop {
        let state = match app.world().resource::<WorldSwitch>() {
            WorldSwitch::Retiring(_) => WaitState::Pending,
            WorldSwitch::Retired(_) => WaitState::Ready,
            _ => WaitState::Failed("未进入退役或退役失败".to_owned()),
        };
        if wait.check(Instant::now(), state, || {
            app.world().contains_resource::<ClientSession>()
        }) {
            return;
        }
        app.update();
        thread::yield_now();
    }
}

// 确认帧停止旧世界工作；退役排空后同一 App 接入新身份，并以原模式完成确认与显示。
#[test]
fn confirmed_restart_pauses_navigation_and_replaces_the_world_in_the_same_app() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let (mut app, owner, completed, release) = fixture(start_with_step_terrain);
    app.init_resource::<NavigationFrames>();
    app.add_systems(Update, count_navigation.in_set(ClientWork::Navigate));
    // 首帧由正式客户端建立订阅；取消路径不等待任何确认或显示。
    app.update();
    let session = app.world().resource::<ClientSession>();
    let old_session = session.id();
    let old_run = session.replica(GROUP).unwrap().run_id();

    tap(&mut app, KeyCode::F8);
    assert!(title(&mut app).contains("Enter 确认 / Esc 取消"));
    tap(&mut app, KeyCode::Escape);
    assert!(app.should_exit().is_none());
    assert!(title(&mut app).contains("重开临时世界"));
    let session = app.world().resource::<ClientSession>();
    assert_eq!(session.id(), old_session);
    assert_eq!(session.replica(GROUP).unwrap().run_id(), old_run);

    await_switch(&mut app, "旧世界首个可见场景", has_visible_scene);
    assert_eq!(confirmed_run(app.world()), Some(old_run));
    assert!(app.world().resource::<NavigationFrames>().0 > 0);

    tap(&mut app, KeyCode::F8);
    let before_confirm = app.world().resource::<NavigationFrames>().0;
    tap(&mut app, KeyCode::Enter);
    assert_eq!(app.world().resource::<NavigationFrames>().0, before_confirm);
    assert!(title(&mut app).contains("正在关闭旧世界"));
    assert!(!app.world().contains_resource::<ClientSession>());
    assert!(!app.world().contains_resource::<NaturalScene>());
    assert!(app.world().resource::<ClientRuntime>().display().is_none());

    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Retiring(_)
    ));
    // 在 CPU 完成凭证尚未送达时，新的确认也不得推进世界装配。
    confirm(&mut app);
    app.update();
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Retiring(_)
    ));
    assert!(!app.world().contains_resource::<ClientSession>());

    release.send(()).unwrap();
    await_retired(&mut app);
    app.update();
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Starting
    ));
    assert!(!app.world().contains_resource::<ClientSession>());
    await_switch(
        &mut app,
        "新世界采用首个场景结果后解除加载",
        |world| matches!(world.resource::<WorldSwitch>(), WorldSwitch::Active),
    );
    assert!(app.world().resource::<ClientRuntime>().has_scene_result());
    let new_run = confirmed_run(app.world()).unwrap();
    assert_ne!(new_run.world, old_run.world);
    assert_eq!(new_run.epoch, RunEpoch::FIRST);
    assert_eq!(
        app.world()
            .resource::<ClientRuntime>()
            .display()
            .unwrap()
            .mode(),
        NaturalView::RawCubes
    );
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
}

fn attach_replacement(app: &mut App, owner: &WorldOwner, release: &mpsc::Sender<()>) {
    confirm(app);
    app.update();
    release.send(()).unwrap();
    await_retired(app);
    app.update();
    owner.wait_through_queued_work();
    app.update();
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Loading { .. }
    ));
}

// 同一进程连续重开时，每一轮都要等待自己的首个场景结果，且使用新的世界身份。
#[test]
fn successive_restarts_each_wait_for_their_own_scene_result() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let (mut app, owner, completed, release) = fixture(start);
    await_switch(&mut app, "初始世界出现画面", has_visible_scene);
    let mut previous = confirmed_run(app.world()).unwrap();
    for round in 0..2 {
        confirm(&mut app);
        app.update();
        assert!(matches!(
            app.world().resource::<WorldSwitch>(),
            WorldSwitch::Retiring(_)
        ));
        assert!(!app.world().resource::<ClientRuntime>().has_scene_result());
        // 测试回收器只在第一轮关闭前暂停一次，第二轮沿用正常关闭路径。
        if round == 0 {
            release.send(()).unwrap();
        }
        await_switch(&mut app, "新世界获得自己的场景结果", |world| {
            matches!(world.resource::<WorldSwitch>(), WorldSwitch::Active)
        });
        assert!(app.world().resource::<ClientRuntime>().has_scene_result());
        let current = confirmed_run(app.world()).unwrap();
        assert_ne!(current.world, previous.world);
        previous = current;
    }
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
}

fn aim_at_empty_sky(phase: Res<WorldSwitch>, mut frame: ResMut<crate::camera::CameraFrame>) {
    if matches!(phase.into_inner(), WorldSwitch::Loading { .. }) {
        frame.0 = space::Frame::from(space::ChunkKey::containing(space::WorldPos::new(
            space::SpaceId(1),
            [0, 16000, 0],
        )));
    }
}

// 首个确认结果是空气时恢复操作，无需等到有可见网格或整片视距追平。
#[test]
fn an_empty_confirmed_scene_result_finishes_loading() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let (mut app, owner, completed, release) = fixture(start);
    app.add_systems(
        Update,
        aim_at_empty_sky
            .after(ClientWork::Navigate)
            .before(ClientWork::Demand),
    );
    attach_replacement(&mut app, &owner, &release);
    assert!(title(&mut app).contains("正在加载新世界"));
    await_switch(&mut app, "天空首个空结果解除加载", |world| {
        matches!(world.resource::<WorldSwitch>(), WorldSwitch::Active)
    });
    assert!(app.world().resource::<ClientRuntime>().has_scene_result());
    assert_eq!(
        app.world()
            .resource::<NaturalScene>()
            .stats()
            .visible_meshes,
        0
    );
    assert!(title(&mut app).contains("重开临时世界"));
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
}

// 已安装的新世界加载失败时收回其会话和任务域，标题保留原因，窗口可主动退出。
#[test]
fn loading_fault_keeps_exit_available_and_reports_its_cause() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let (mut app, owner, completed, release) = fixture(start);
    attach_replacement(&mut app, &owner, &release);
    app.add_systems(
        Update,
        (|mut runtime: ResMut<ClientRuntime>| {
            runtime.fail("测试加载故障".to_owned());
        })
        .after(ClientWork::InWorld)
        .before(ClientWork::Exit)
        .run_if(bevy::ecs::schedule::common_conditions::run_once),
    );
    app.update();
    assert!(app.should_exit().is_none());
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Loading { .. }
    ));
    app.update();
    assert!(app.should_exit().is_none());
    assert!(!app.world().contains_resource::<ClientSession>());
    assert!(!app.world().contains_resource::<NaturalScene>());
    assert!(title(&mut app).contains("重开失败 — Esc 退出 — 测试加载故障"));
    tap(&mut app, KeyCode::Escape);
    assert_eq!(app.should_exit(), Some(AppExit::Success));
    drop(app);
    assert!(
        finish_shutdown(owner, &completed)
            .unwrap_err()
            .to_string()
            .contains("测试加载故障")
    );
}

// 主窗口同帧关闭请求优先，旧世界不进入重开退役路径，由正常退出收尾。
#[test]
fn a_primary_window_close_wins_over_a_same_frame_confirmation() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let (mut app, owner, completed, release) = fixture(start);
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

fn enable_window_close(app: &mut App) -> Entity {
    app.add_plugins(WindowPlugin {
        primary_window: None,
        ..default()
    });
    app.world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(app.world())
        .unwrap()
}

// 主窗口标记关闭的帧暂停退役，即使 CPU 终态已可收取；关闭之后由外层收尾。
#[test]
fn closing_during_retirement_leaves_ready_cpu_result_for_shutdown() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let (mut app, owner, completed, release) = fixture(start);
    let window = enable_window_close(&mut app);
    confirm(&mut app);
    app.update();
    release.send(()).unwrap();
    owner.wait_through_queued_work();
    app.world_mut()
        .write_message(WindowCloseRequested { window })
        .unwrap();
    app.update();
    assert!(app.world().get::<ClosingWindow>(window).is_some());
    assert!(app.should_exit().is_none());
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Retiring(_)
    ));
    app.update();
    assert_eq!(app.should_exit(), Some(AppExit::Success));
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
}

// 空窗收到主窗口关闭时不启动或安装新运行；已完成的装配结果交外层收回。
#[test]
fn closing_the_primary_window_prevents_launch_and_attachment() {
    let _application = APPLICATION_RUN.lock().unwrap();
    for start_before_close in [false, true] {
        let (mut app, owner, completed, release) = fixture(start);
        let window = enable_window_close(&mut app);
        confirm(&mut app);
        app.update();
        release.send(()).unwrap();
        await_retired(&mut app);
        if start_before_close {
            app.update();
            assert!(matches!(
                app.world().resource::<WorldSwitch>(),
                WorldSwitch::Starting
            ));
            owner.wait_through_queued_work();
        }
        app.world_mut()
            .write_message(WindowCloseRequested { window })
            .unwrap();
        app.update();
        let phase = app.world().resource::<WorldSwitch>();
        if start_before_close {
            assert!(matches!(phase, WorldSwitch::Starting));
        } else {
            assert!(matches!(phase, WorldSwitch::Retired(_)));
        }
        assert!(!app.world().contains_resource::<ClientSession>());
        assert!(!app.world().contains_resource::<NaturalScene>());
        app.update();
        assert_eq!(app.should_exit(), Some(AppExit::Success));
        assert!(!app.world().contains_resource::<ClientSession>());
        drop(app);
        assert!(finish_shutdown(owner, &completed).is_ok());
    }
}

// 已确认退役后 runner 无论返回还是展开，外层均收齐已经移交的 CPU 关闭凭证。
#[test]
fn exiting_during_retirement_joins_the_cpu_worker_after_the_world_is_gone() {
    let _application = APPLICATION_RUN.lock().unwrap();
    for unwind in [false, true] {
        let (mut app, owner, completed, release) = fixture(start);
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
