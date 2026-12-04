use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    input::{InputPlugin, keyboard::Key},
    prelude::*,
};
use host::ServerExitReason;
use interaction::Action;
use net::{EditAim, MotionPose, PickIntent};
use query::PickedContent;
use replica::ClientSession;
use space::CELL_EDGE_METERS;
use terrain_display::NaturalView;

use crate::{
    application::finish_shutdown,
    camera::{CameraFrame, FlyCamera},
    config::Options,
    edit_interaction::EditInteractionState,
    edit_pick::{self, EditPick},
    retirement::RetirementWorker,
    runtime::{ClientRuntime, ClientWork, GROUP},
    startup::{start, start_with_step_terrain},
    walk,
    world_owner::WorldOwner,
    world_switch::{self, RestartRequest, WorldScene, WorldSwitch},
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    input_events::{press_left, tap},
    lifecycle_support::{LIFECYCLE_WAIT, lifecycle_options, wait_state},
    smooth_edit::{advance_until, camera, presentation},
    waiting::{WaitGuard, WaitState},
};

fn options() -> Options {
    Options {
        walk: true,
        ..lifecycle_options(NaturalView::RawCubes)
    }
}

fn x(snapshot: MotionPose) -> f64 {
    let anchor = i32::try_from(snapshot.pose.frame().anchor().coords[0]).unwrap();
    f64::from(anchor) + snapshot.pose.center()[0]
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
pub(super) fn await_pose(
    app: &mut App,
    label: &'static str,
    ready: impl Fn(MotionPose) -> bool,
) -> MotionPose {
    let mut wait = WaitGuard::new(label, LIFECYCLE_WAIT);
    let mut previous = Instant::now();
    loop {
        update(app, &mut previous);
        let session = app.world().get_resource::<ClientSession>();
        let authority = session
            .and_then(ClientSession::motion_stream_progress)
            .map(|progress| progress.sampled());
        if let Some(snapshot) = authority.filter(|&snapshot| {
            session.is_some_and(|session| {
                session.status() == replica::ConnectionStatus::Online
                    && session.motion_prediction().is_some()
            }) && ready(snapshot)
        }) {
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
                session
                    .and_then(ClientSession::motion_stream_progress)
                    .map(|progress| progress.through_tick()),
                app.world()
                    .resource::<ClientRuntime>()
                    .latest_walk_input_target(),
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

// 场景上传长帧不挡住已采到的空格；权威起跳，空中再按后仍落回原地。
#[test]
fn walking_space_tap_jumps_through_the_host_and_lands() {
    jump_with_stage_pause(ClientWork::Upload);
}

// 把同一次空格挡在发送之前，目标步结束后交付也不补跳。
#[cfg(feature = "profiling")]
#[test]
#[ignore = "独立进程对照跳跃提交早晚，记录同一目标步的时序"]
fn jumping_after_the_target_tick_is_not_replayed() {
    jump_with_stage_pause(ClientWork::Demand);
}

fn jump_with_stage_pause(stage: ClientWork) {
    #[cfg(feature = "profiling")]
    if std::env::var_os("VERDANTOR_JUMP_TRACE").is_some() {
        tracing_subscriber::fmt()
            .with_timer(tracing_subscriber::fmt::time::uptime())
            .with_ansi(false)
            .try_init()
            .unwrap();
    }
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let options = options();
    let (_, integrated) = start_with_step_terrain(&options).unwrap();
    let mut base = App::new();
    base.add_plugins(InputPlugin);
    let (mut app, host, completed) = headless_integrated(base, &options, integrated);
    let grounded = await_pose(&mut app, "角色在地面准备跳跃", |state| {
        state.pose.ground_normal().is_some()
    });
    let start = await_pose(&mut app, "起跳前完成贴地", |state| {
        state.tick.get() >= grounded.tick.get() + 4 && state.pose.ground_normal().is_some()
    });
    let host = Arc::new(host);
    let clock = Arc::clone(&host);
    // 在指定阶段等到实际目标步完成，分别对照发送前和发送后的卡顿。
    app.add_systems(
        Update,
        (move |runtime: Res<'_, ClientRuntime>, mut paused: Local<'_, bool>| {
            if *paused {
                return;
            }
            let Some(target) = runtime.into_inner().latest_walk_input_target() else {
                return;
            };
            *paused = true;
            let target = target.get();
            let before = clock.completed_ticks();
            assert!(
                before < target,
                "暂停前目标步须仍可采用：{before} → {target}"
            );
            let mut wait = WaitGuard::new("长帧跨过宿主目标步", LIFECYCLE_WAIT);
            loop {
                let through = clock.completed_ticks();
                let readiness = if through >= target {
                    WaitState::Ready
                } else {
                    WaitState::Pending
                };
                if wait.check(Instant::now(), readiness, || {
                    (stage, target, before, through)
                }) {
                    break;
                }
                thread::sleep(Duration::from_millis(2));
            }
        })
        .in_set(stage),
    );
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(walk::STEP);
    tap(&mut app, KeyCode::Space, Key::Space);
    let target = app
        .world()
        .resource::<ClientRuntime>()
        .latest_walk_input_target()
        .unwrap();
    assert!(
        host.completed_ticks() >= target.get(),
        "场景长帧须跨过目标步 {target}"
    );
    if stage == ClientWork::Upload {
        assert_jump_and_land(&mut app, start);
    } else {
        let after = await_pose(&mut app, "宿主处理迟到空格后的姿势", |state| {
            state.tick.get() >= target.get() + 4
        });
        assert_eq!(after.pose, start.pose, "迟到的输入不得改变站姿");
    }
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none());
    assert!(
        report
            .display_shutdown
            .unwrap()
            .wait()
            .unwrap()
            .fault
            .is_none()
    );
    assert!(matches!(
        Arc::into_inner(host)
            .unwrap()
            .shutdown()
            .wait()
            .unwrap()
            .reason,
        ServerExitReason::Stopped
    ));
}

fn assert_jump_and_land(app: &mut App, start: MotionPose) {
    let airborne = await_pose(app, "宿主采用空格起跳", |state| {
        state.tick > start.tick && state.pose.vertical_speed() > 0.0
    });
    assert_eq!(airborne.pose.frame(), start.pose.frame());
    assert!(airborne.pose.center()[1] > start.pose.center()[1]);
    assert!(airborne.pose.ground_normal().is_none());
    assert_camera(app);

    tap(app, KeyCode::Space, Key::Space);
    let landed = await_pose(app, "空中再次按键后仍落回地面", |state| {
        state.tick > airborne.tick && state.pose.ground_normal().is_some()
    });
    assert!(landed.tick.get() - airborne.tick.get() < 60);
    assert!(landed.pose.vertical_speed().abs() < f64::EPSILON);
    // 首次探测到支撑可能先于下一步的贴地，比较两端已稳定的站姿。
    let settled = await_pose(app, "落地后完成贴地", |state| {
        state.tick.get() >= landed.tick.get() + 4 && state.pose.ground_normal().is_some()
    });
    assert_eq!(settled.pose.frame(), start.pose.frame());
    assert!(
        (settled.pose.center()[1] - start.pose.center()[1]).abs() < 1e-6,
        "起跳 {:?}，首次落地 {:?}，贴地 {:?}",
        start.pose,
        landed.pose,
        settled.pose
    );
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
        |state| state.tick.get() >= reached.tick.get() + 24,
    );
    assert!(x(blocked) > x(reached));
    assert!(x(blocked) < 0.0, "胶囊进入高阶：{blocked:?}");
    let later = await_pose(
        &mut app,
        "按键保持期间角色仍由地形阻挡",
        |state| state.tick.get() >= blocked.tick.get() + 12,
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
    let previous_id = session.id();
    let local_window = u64::try_from(walk::INPUT_WINDOW.get()).unwrap();
    let window = local_window.min(session.motion_stream_window().unwrap().get());
    let target = session
        .motion_stream_progress()
        .unwrap()
        .through_tick()
        .checked_add(window)
        .unwrap();
    // 留下尚未发送的运动槽，在下一帧重开世界，验证它没有从旧连接迁入新角色。
    app.world_mut()
        .resource_mut::<ClientSession>()
        .queue_motion_at(target, character::WalkIntent::new([1.0, 0.0]).unwrap())
        .unwrap();
    app.world_mut()
        .write_message(RestartRequest::Confirm)
        .unwrap();
    let reopened = await_pose(&mut app, "重开后新世界角色落地", |state| {
        state.terrain_at.run() != previous_run && state.pose.ground_normal().is_some()
    });
    let settled = await_pose(
        &mut app,
        "新连接在空输入下继续固定步",
        |state| {
            state.terrain_at.run() == reopened.terrain_at.run()
                && state.tick.get() >= reopened.tick.get() + window * 2
        },
    );
    assert_ne!(app.world().resource::<ClientSession>().id(), previous_id);
    assert!((x(reopened) - x(grounded)).abs() < 1e-6);
    assert!(
        (x(settled) - x(reopened)).abs() < 1e-6,
        "旧连接的待发步进入新世界：{reopened:?} → {settled:?}"
    );
    assert_camera(&mut app);
    drop(app);
    assert!(finish_shutdown(owner, &completed).is_ok());
}

// 行走会话只能从权威角色眼位编辑；同一高亮目标经真实输入确认后移除命中的自然列。
#[test]
fn walking_edits_from_the_authoritative_character_eye() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let options = options();
    let (_, integrated) = start_with_step_terrain(&options).unwrap();
    let mut base = App::new();
    base.add_plugins(InputPlugin);
    let (mut app, host, completed) = headless_integrated(base, &options, integrated);
    await_pose(&mut app, "角色落地准备选取", |state| {
        state.pose.ground_normal().is_some()
    });
    let pose = camera(&mut app).looking_to(Vec3::NEG_Y, Vec3::Z);
    *app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap() = pose;
    let preview = advance_until(&mut app, "行走视线命中脚下自然面", |world| {
        world.resource::<EditPick>().preview
    });
    let pick = preview.pick;
    assert!(matches!(pick.content, PickedContent::Natural(_)));
    let (eye, direction) = edit_pick::sight(&pose);
    app.world_mut()
        .resource_mut::<ClientSession>()
        .submit_picked_edit_with_prediction(
            GROUP,
            PickIntent {
                aim: EditAim::LocalCamera {
                    frame: preview.frame,
                    eye,
                    direction,
                },
                expected: pick,
                action: Action::RemoveCell,
            },
        )
        .unwrap();
    advance_until(&mut app, "行走会话拒绝相机眼位", |world| {
        let state = world.resource::<EditInteractionState>();
        state
            .title_suffix(false, &player_controls::Bindings::default())?
            .contains("拒绝：内容非法")
            .then_some(())
    });
    assert!(
        app.world()
            .resource::<EditInteractionState>()
            .last_applied()
            .is_none()
    );
    advance_until(&mut app, "拒绝后原高亮恢复", |world| {
        (world.resource::<EditPick>().preview?.pick == pick).then_some(())
    });
    press_left(&mut app);
    advance_until(&mut app, "权威自然列移除并采用", |world| {
        let at = world.resource::<EditInteractionState>().last_applied()?;
        let view = presentation(world)?;
        let voxel::Lookup::Known(snapshot) = view
            .confirmed()
            .snapshot(space::ChunkKey::containing(pick.target))
        else {
            return None;
        };
        (snapshot.changed_at() == at
            && !snapshot
                .data()
                .data()
                .get(voxel::ChunkIndex::containing(pick.target))
                .natural
                .is_inside())
        .then_some(())
    });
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
