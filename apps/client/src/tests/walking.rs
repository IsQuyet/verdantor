use std::{
    thread,
    time::{Duration, Instant},
};

use bevy::prelude::*;
use host::ServerExitReason;
use net::MotionSnapshot;
use render::NaturalView;
use replica::ClientSession;
use space::CELL_EDGE_METERS;

use crate::{
    application::finish_shutdown,
    camera::{CameraFrame, FlyCamera},
    config::Options,
    retirement::RetirementWorker,
    runtime::ClientRuntime,
    startup::{start, start_with_step_terrain},
    walk,
    world_owner::WorldOwner,
    world_switch::{self, RestartConfirmed, WorldScene, WorldSwitch},
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    lifecycle_support::{LIFECYCLE_WAIT, lifecycle_options, wait_state},
    waiting::{WaitGuard, WaitState},
};

fn options() -> Options {
    Options {
        walk: true,
        ..lifecycle_options(NaturalView::RawCubes)
    }
}

fn x(snapshot: MotionSnapshot) -> f64 {
    let anchor = i32::try_from(snapshot.pose.frame().anchor().coords[0]).unwrap();
    f64::from(anchor) + snapshot.pose.center()[0]
}

fn serial(snapshot: MotionSnapshot) -> u64 {
    snapshot.through_input.unwrap().get()
}

fn update(app: &mut App, previous: &mut Instant) {
    let now = Instant::now();
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(now.duration_since(*previous));
    *previous = now;
    app.update();
}

#[track_caller]
fn await_pose(
    app: &mut App,
    label: &'static str,
    ready: impl Fn(MotionSnapshot) -> bool,
) -> MotionSnapshot {
    let mut wait = WaitGuard::new(label, LIFECYCLE_WAIT);
    let mut previous = Instant::now();
    loop {
        update(app, &mut previous);
        let session = app.world().get_resource::<ClientSession>();
        let authority = session.and_then(ClientSession::motion_authority);
        if let Some(snapshot) = authority.filter(|&snapshot| ready(snapshot)) {
            return snapshot;
        }
        let state = match app.world().get_resource::<WorldSwitch>() {
            Some(WorldSwitch::Failed { reason, .. }) => WaitState::Failed(reason.clone()),
            _ if session.is_some() => wait_state(app, false),
            _ => WaitState::Pending,
        };
        wait.check(Instant::now(), state, || {
            (
                session.map(ClientSession::status),
                authority,
                session.and_then(ClientSession::motion_prediction),
            )
        });
        thread::sleep(Duration::from_millis(2));
    }
}

fn assert_camera(app: &mut App) {
    let world = app.world_mut();
    let predicted = world
        .resource::<ClientSession>()
        .motion_prediction()
        .unwrap();
    let frame = world.resource::<CameraFrame>().0;
    let camera = world
        .query_filtered::<&Transform, With<FlyCamera>>()
        .single(world)
        .unwrap();
    assert_eq!(frame, predicted.frame());
    assert!((camera.translation - walk::eye(predicted)).length() < f32::EPSILON);
}

// 从实际键盘调度走向自然阶面，墙阻止持续移动；重连和重开均用新角色出生。
#[test]
fn walking_stops_at_terrain_and_restarts_from_spawn_after_session_changes() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let options = options();
    let (factory, integrated) = start_with_step_terrain(&options).unwrap();
    let (mut app, host, completed) = headless_integrated(App::new(), &options, integrated);
    let owner = WorldOwner::new(host, factory, RetirementWorker::start().unwrap());
    world_switch::install(&mut app, owner.clone(), WorldScene::new(&options).unwrap());
    let grounded = await_pose(&mut app, "角色从可信出生落地", |state| {
        state.pose.ground_normal().is_some()
    });
    assert_camera(&mut app);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyD);
    let reached = await_pose(&mut app, "WASD 使角色靠近阶面", |state| {
        x(state) > x(grounded) + 3.0
    });
    let blocked = await_pose(
        &mut app,
        "持续输入撞到高出可跨高度的阶面",
        |state| serial(state) >= serial(reached) + 24,
    );
    assert!(x(blocked) > x(reached));
    assert!(x(blocked) < 0.0, "胶囊进入高阶：{blocked:?}");
    let later = await_pose(
        &mut app,
        "按键保持期间角色仍由地形阻挡",
        |state| serial(state) >= serial(blocked) + 12,
    );
    assert!(
        ((x(later) - x(blocked)) * CELL_EDGE_METERS).abs() < 0.02,
        "碰墙后仍持续位移：{blocked:?} → {later:?}"
    );
    assert_camera(&mut app);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::KeyD);

    let old_session = app.world().resource::<ClientSession>().id();
    app.world_mut().resource_mut::<ClientSession>().disconnect();
    let reconnected = await_pose(&mut app, "重连后新角色落地", |state| {
        state.pose.ground_normal().is_some()
    });
    let session = app.world().resource::<ClientSession>();
    assert_ne!(session.id(), old_session);
    assert!((x(reconnected) - x(grounded)).abs() < 1e-6);
    let previous_run = session.run();
    app.world_mut().write_message(RestartConfirmed).unwrap();
    let reopened = await_pose(&mut app, "重开后新世界角色落地", |state| {
        state.terrain_at.run() != previous_run && state.pose.ground_normal().is_some()
    });
    assert!((x(reopened) - x(grounded)).abs() < 1e-6);
    assert_camera(&mut app);
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
}

// 原生地形的真实启动种子也具备可落脚的出生区和完整客户端预测姿势。
#[test]
fn generated_world_has_a_walkable_spawn() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let options = options();
    let (_, integrated) = start(&options).unwrap();
    let (mut app, host, completed) = headless_integrated(App::new(), &options, integrated);
    assert!(
        app.world()
            .resource::<ClientRuntime>()
            .walking_spawn()
            .is_some()
    );
    await_pose(&mut app, "生成世界出生落地", |state| {
        state.pose.ground_normal().is_some()
    });
    assert_camera(&mut app);
    drop(app);
    assert!(
        completed
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .fault
            .is_none()
    );
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
