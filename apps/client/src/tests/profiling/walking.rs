use std::{
    ffi::OsString,
    path::Path,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    input::{InputPlugin, keyboard::Key},
    prelude::*,
};
use net::MotionSnapshot;
use replica::{ClientSession, ConnectionStatus};
use space::{CELL_EDGE_METERS, ChunkKey, WorldPos};
use world_state::CommitPoint;

use crate::{
    application::finish_shutdown,
    camera::FlyCamera,
    config::{Options, ViewDistance},
    edit_interaction::EditInteractionState,
    edit_pick::EditPick,
    profiling::CaptureSession,
    retirement::RetirementWorker,
    runtime::{ClientRuntime, GROUP},
    startup::start,
    world_owner::WorldOwner,
    world_switch::{self, WorldScene, WorldSwitch},
};

use super::super::{
    headless::{APPLICATION_RUN, headless_integrated, settled_memory_inventory},
    smooth_edit::{presentation, press_left, tap},
};

const LOAD_WAIT: Duration = Duration::from_mins(3);
const STEP_WAIT: Duration = Duration::from_secs(20);
// 从默认出生点沿 -Z 前进，目标仍在出生区块内，让两档使用相同的已热碰撞索引。
const ROUTE_METERS: f64 = 2.5;
const WARM_STEPS: u64 = 12;

// 两档各运行一次默认地形完整加载，在相同起点、朝向和预热条件下比较；第二档接着采集存档闭环。
#[test]
#[ignore = "由 cargo profile 独立进程采集 128m 同路线行走与存档闭环"]
fn walking_128m_pipeline() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let mut options = Options::parse([OsString::from("--walk")]).unwrap().unwrap();
    assert_eq!(options.view_distance, ViewDistance::new(128.0).unwrap());
    let (app, capture) = crate::profiling::initialize(&options).unwrap();
    let dirs = tempfile::tempdir().unwrap();
    let result = paired(app, &mut options, dirs.path(), &capture);
    capture.finish(result.is_ok());
    assert!(result.is_ok(), "{result:?}");
}

fn paired(
    app: App,
    options: &mut Options,
    directory: &Path,
    capture: &CaptureSession,
) -> Result<(), String> {
    let first = trial(app, options, &directory.join("hz60"), 60, false)?;
    let mut second_app = App::new();
    capture.install_identity(&mut second_app);
    let second = trial(second_app, options, &directory.join("hz30"), 30, true)?;
    verify_pair(&first, &second)
}

fn trial(
    mut app: App,
    options: &mut Options,
    directory: &Path,
    frame_hz: u32,
    edits: bool,
) -> Result<Route, String> {
    let _trial =
        tracing::info_span!(target: "verdantor::profiling", "app.motion.trial", frame_hz).entered();
    options.world = Some(directory.to_path_buf());
    app.add_plugins(InputPlugin);
    let (factory, integrated) = start(options).map_err(|error| error.to_string())?;
    let (mut app, host, complete) = headless_integrated(app, options, integrated);
    let owner = WorldOwner::new(
        host,
        factory,
        RetirementWorker::start().map_err(|error| error.to_string())?,
    );
    let scene = WorldScene::new(options).map_err(|error| error.to_string())?;
    world_switch::install(&mut app, owner.clone(), scene);
    let result = measure(&mut app, frame_hz, edits);
    drop(app);
    let shutdown = finish_shutdown(owner, &complete).map_err(|error| error.to_string());
    match (result, shutdown) {
        (Ok(route), Ok(_)) => Ok(route),
        (result, shutdown) => Err(format!("行走与存档测量：{result:?}；关闭：{shutdown:?}")),
    }
}

#[derive(Clone, Copy, Debug)]
struct Route {
    start: MotionSnapshot,
    end: MotionSnapshot,
    distance: f64,
}

fn verify_pair(first: &Route, second: &Route) -> Result<(), String> {
    // 两档必须从同一姿势出发，终点沿同一方向最多相差一个普通固定步。
    if first.start.pose != second.start.pose || (first.distance - second.distance).abs() > 0.09 {
        return Err(format!("配对路线不一致：{first:?} / {second:?}"));
    }
    Ok(())
}

fn measure(app: &mut App, frame_hz: u32, edits: bool) -> Result<Route, String> {
    let mut clock = FrameClock::new();
    let start = load(app, &mut clock, 60, None)?;
    let warm = warm(app, &mut clock, start)?;
    let route = traverse(app, &mut clock, warm, frame_hz)?;
    rest(app, &mut clock, route.end, frame_hz)?;
    if edits {
        edit_and_reopen(app, &mut clock, frame_hz)?;
    }
    Ok(route)
}

fn authority(world: &World) -> Option<MotionSnapshot> {
    world.get_resource::<ClientSession>()?.motion_authority()
}

fn sequence(state: MotionSnapshot) -> u64 {
    state.through_input.map_or(0, std::num::NonZeroU64::get)
}

fn displacement(from: MotionSnapshot, to: MotionSnapshot) -> [f64; 3] {
    let a = from.pose.frame().anchor().coords;
    let b = to.pose.frame().anchor().coords;
    std::array::from_fn(|axis| {
        let delta = i32::try_from(b[axis] - a[axis]).unwrap();
        (f64::from(delta) + to.pose.center()[axis] - from.pose.center()[axis]) * CELL_EDGE_METERS
    })
}

fn load(
    app: &mut App,
    clock: &mut FrameClock,
    frame_hz: u32,
    saved: Option<CommitPoint>,
) -> Result<MotionSnapshot, String> {
    let start = Instant::now();
    // 等待地形时只允许首次静止出生，固定后续预热实际采用的步数。
    clock.paused = true;
    let result = clock.until(
        app,
        frame_hz,
        LOAD_WAIT,
        "128m 场景与权威地形",
        |app| {
            let world = app.world();
            let state = authority(world)?;
            state.pose.ground_normal()?;
            if let Some(saved) = saved
                && (state.terrain_at.run() == saved.run() || state.terrain_at.seq() != saved.seq())
            {
                return None;
            }
            if !matches!(world.resource::<WorldSwitch>(), WorldSwitch::Active) {
                return None;
            }
            let inventory = settled_memory_inventory(app)?;
            tracing::info!(target: "verdantor::profiling", elapsed_ms = millis(start.elapsed()),
            input_chunks = inventory.confirmed_chunks, display_records = inventory.records,
            reopened = saved.is_some(), render_device = false, "profiling.walk.ready");
            Some(state)
        },
    );
    clock.paused = false;
    result
}

fn warm(
    app: &mut App,
    clock: &mut FrameClock,
    initial: MotionSnapshot,
) -> Result<MotionSnapshot, String> {
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "warm").entered();
    let world = app.world_mut();
    world
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(world)
        .map_err(|error| error.to_string())?
        .rotation = Quat::from_rotation_x(-0.95);
    clock.until(
        app,
        60,
        STEP_WAIT,
        "同起点预热运动、显示和选取",
        |app| {
            let world = app.world();
            let state = authority(world)?;
            (sequence(state) >= sequence(initial) + WARM_STEPS
                && state.pose.ground_normal().is_some()
                && world.resource::<EditPick>().preview.is_some())
            .then_some(state)
        },
    )
}

fn traverse(
    app: &mut App,
    clock: &mut FrameClock,
    from: MotionSnapshot,
    frame_hz: u32,
) -> Result<Route, String> {
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "paired_route", frame_hz).entered();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyW);
    let start = Instant::now();
    let start_frame = clock.frames;
    let result = clock.until(
        app,
        frame_hz,
        STEP_WAIT,
        "权威角色通过同一距离终点",
        |app| {
            let to = authority(app.world())?;
            let [_, _, z] = displacement(from, to);
            (-z >= ROUTE_METERS).then_some(Route {
                start: from,
                end: to,
                distance: -z,
            })
        },
    );
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::KeyW);
    let route = result?;
    let frames = clock.frames - start_frame;
    let applied = sequence(route.end) - sequence(route.start);
    let ticks = route.end.tick.get() - route.start.tick.get();
    let [x, y, z] = displacement(route.start, route.end);
    tracing::info!(target: "verdantor::profiling", frame_hz, frames, elapsed_ms = millis(start.elapsed()),
        applied, ticks, distance_m = route.distance, dx = x, dy = y, dz = z, "profiling.walk.paired");
    Ok(route)
}

fn rest(
    app: &mut App,
    clock: &mut FrameClock,
    stopped: MotionSnapshot,
    frame_hz: u32,
) -> Result<(), String> {
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "stop", frame_hz).entered();
    let wait = |app: &App, steps| {
        let state = authority(app.world())?;
        (sequence(state) >= sequence(stopped) + steps).then_some(state)
    };
    let first = clock.until(
        app,
        frame_hz,
        STEP_WAIT,
        "释放按键后排空输入",
        |app| wait(app, 6),
    )?;
    let end = clock.until(app, frame_hz, STEP_WAIT, "后续静止步采用", |app| {
        wait(app, 12)
    })?;
    let [_, _, motion] = displacement(stopped, end);
    tracing::info!(target: "verdantor::profiling", remaining_distance_m = -motion, "profiling.walk.stop");
    // 容许两个有界队列内的未确认步；斜坡上静止胶囊有毫米级切向漂移。
    if motion.abs() > 0.17 || displacement(first, end)[2].abs() > 0.01 {
        return Err(format!(
            "停止按键后仍发生位移：{motion}m / {first:?} / {end:?}"
        ));
    }
    Ok(())
}

fn edit_and_reopen(app: &mut App, clock: &mut FrameClock, frame_hz: u32) -> Result<(), String> {
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "saved_gameplay", frame_hz).entered();
    let (target, before) =
        clock.until(app, frame_hz, STEP_WAIT, "真实自然面选取", |app| {
            let world = app.world();
            let pick = world.resource::<EditPick>().preview?.pick;
            matches!(pick.content, query::PickedContent::Natural(_))
                .then_some((pick.target, presentation(world)?.confirmed().at()?))
        })?;
    let started = Instant::now();
    press_left(app);
    let saved = clock.until(
        app,
        frame_hz,
        STEP_WAIT,
        "编辑采用、耐久与显示",
        |app| saved_edit(app.world(), before, target),
    )?;
    tracing::info!(target: "verdantor::profiling", elapsed_ms = millis(started.elapsed()), commit = saved.seq().value(), "profiling.walk.edit_saved");
    let started = Instant::now();
    tap(app, KeyCode::F8, Key::F8);
    if !matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Confirming
    ) {
        return Err("F8 未进入重开确认".to_owned());
    }
    tap(app, KeyCode::Enter, Key::Enter);
    let reopened = load(app, clock, frame_hz, Some(saved))?;
    if !removed(app.world(), target) || reopened.terrain_at.run().world != saved.run().world {
        return Err("F8 后世界身份或已保存样本不符".to_owned());
    }
    tracing::info!(target: "verdantor::profiling", elapsed_ms = millis(started.elapsed()), commit = reopened.terrain_at.seq().value(), "profiling.walk.reopened");
    Ok(())
}

fn removed(world: &World, target: WorldPos) -> bool {
    let key = ChunkKey::containing(target);
    let session = world.resource::<ClientSession>();
    session.replica(GROUP).is_some_and(|replica| {
        matches!(replica.confirmed().snapshot(key), voxel::Lookup::Known(snap)
            if !snap.data().data().get(voxel::ChunkIndex::containing(target)).natural.is_inside())
    })
}

fn saved_edit(world: &World, before: CommitPoint, target: WorldPos) -> Option<CommitPoint> {
    let at = world.resource::<EditInteractionState>().last_applied()?;
    let view = presentation(world)?;
    let session = world.resource::<ClientSession>();
    let key = ChunkKey::containing(target);
    let render = world.resource::<ClientRuntime>().display()?;
    (at.compare(before).is_ok_and(std::cmp::Ordering::is_gt)
        && session.is_commit_saved(at) && !view.predicts(key) && removed(world, target)
        && matches!(render.displayed(key), voxel::Lookup::Known(record) if record.sources().matches(|source| view.confirmed().snapshot(source))))
        .then_some(at)
}

struct FrameClock {
    previous: Instant,
    frames: u64,
    paused: bool,
}

impl FrameClock {
    fn new() -> Self {
        Self {
            previous: Instant::now(),
            frames: 0,
            paused: false,
        }
    }

    fn until<T>(
        &mut self,
        app: &mut App,
        frame_hz: u32,
        limit: Duration,
        label: &str,
        mut ready: impl FnMut(&App) -> Option<T>,
    ) -> Result<T, String> {
        let started = Instant::now();
        loop {
            self.advance(app, frame_hz)?;
            if let Some(result) = ready(app) {
                return Ok(result);
            }
            if started.elapsed() >= limit {
                return Err(format!(
                    "等待 {label} 超过 {limit:?}；最后权威姿势：{:?}",
                    authority(app.world())
                ));
            }
        }
    }

    fn advance(&mut self, app: &mut App, frame_hz: u32) -> Result<(), String> {
        let period = Duration::from_secs(1) / frame_hz;
        let remaining = period.saturating_sub(self.previous.elapsed());
        if !remaining.is_zero() {
            thread::sleep(remaining);
        }
        let now = Instant::now();
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(if self.paused {
                Duration::ZERO
            } else {
                now.duration_since(self.previous)
            });
        self.previous = now;
        self.frames += 1;
        {
            let _frame =
                tracing::info_span!(target: "verdantor::profiling", "app.cpu.frame").entered();
            app.update();
        }
        let world = app.world();
        if let WorldSwitch::Failed { reason, .. } = world.resource::<WorldSwitch>() {
            return Err(reason.clone());
        }
        let status = world
            .get_resource::<ClientSession>()
            .map(ClientSession::status);
        if world.resource::<ClientRuntime>().has_fault()
            || status.is_some_and(|status| status != ConnectionStatus::Online)
            || app.should_exit().is_some()
        {
            return Err(format!(
                "应用采集中断：连接={status:?}，退出={:?}",
                app.should_exit()
            ));
        }
        Ok(())
    }
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}
