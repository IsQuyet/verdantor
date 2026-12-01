use std::{
    ffi::OsString,
    path::Path,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    input::{
        ButtonState, InputPlugin,
        keyboard::{Key, KeyboardInput},
    },
    prelude::*,
    window::PrimaryWindow,
};
use net::MotionPose;
use replica::{ClientSession, ConnectionStatus};
use space::{CELL_EDGE_METERS, ChunkKey, WorldPos};
use world_state::CommitPoint;

use crate::{
    application::finish_shutdown,
    camera::FlyCamera,
    config::{Options, ViewDistance},
    edit_interaction::EditInteractionState,
    edit_pick::EditPick,
    input::GameInputPolicy,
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
// 从默认出生点沿 -Z 定时行走，路线保留在出生区块内，三档复用同样的预热条件。
const HOLD: Duration = Duration::from_millis(760);
const WARM_STEPS: u64 = 12;

// 三档用同一生成规格、朝向和按键时长；30 FPS 档接着采集存档闭环。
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
    let mut uncapped_app = App::new();
    capture.install_identity(&mut uncapped_app);
    let uncapped = trial(uncapped_app, options, &directory.join("uncapped"), 0, false)?;
    verify_pair(&first, &second)?;
    verify_pair(&first, &uncapped)?;
    if [first, second, uncapped].iter().all(|route| route.taps_ok) {
        Ok(())
    } else {
        Err("至少一次同帧短按的权威位移偏离一个固定步，详见短按标记".to_owned())
    }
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
    start: MotionPose,
    end: MotionPose,
    taps_ok: bool,
}

fn verify_pair(first: &Route, second: &Route) -> Result<(), String> {
    // 自然坡地静止时允许毫米级漂移；两次输入采样落在不同帧，允许两个固定步的位移差。
    let difference =
        displacement(first.start, first.end)[2] - displacement(second.start, second.end)[2];
    if displacement(first.start, second.start)
        .into_iter()
        .any(|axis| axis.abs() > 0.01)
        || difference.abs() > 0.16
    {
        return Err(format!("配对路线不一致：{first:?} / {second:?}"));
    }
    Ok(())
}

fn measure(app: &mut App, frame_hz: u32, edits: bool) -> Result<Route, String> {
    let mut clock = FrameClock::new();
    let start = load(app, &mut clock, 60, None)?;
    let warm = warm(app, &mut clock, start)?;
    let (release, frames, held) = traverse(app, &mut clock, warm, frame_hz)?;
    let end = rest(app, &mut clock, release, frame_hz)?;
    let [x, y, z] = displacement(warm, end);
    tracing::info!(target: "verdantor::profiling", frame_hz, frames, elapsed_ms = millis(held),
        first_tick = warm.tick.get(), release_tick = release.tick.get(), last_tick = end.tick.get(),
        distance_m = -z, dx = x, dy = y, dz = z, "profiling.walk.paired");
    if edits {
        edit_and_reopen(app, &mut clock, frame_hz)?;
    }
    let taps_ok = sample_taps(app, &mut clock, frame_hz)?;
    Ok(Route {
        start: warm,
        end,
        taps_ok,
    })
}

fn sample_taps(app: &mut App, clock: &mut FrameClock, frame_hz: u32) -> Result<bool, String> {
    let world = app.world_mut();
    let window = world
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(world)
        .map_err(|error| error.to_string())?;
    let directions = [(KeyCode::KeyW, "w", -1.0), (KeyCode::KeyS, "s", 1.0)];
    let mut all_moved_once = true;
    // 正反交替，使一组短按始终使用同一处预热地形；任何一次失败仍保留余下样本。
    for (sample, (key_code, key, sign)) in directions.into_iter().cycle().take(8).enumerate() {
        let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "tap", frame_hz, sample).entered();
        let from = authority(app.world()).ok_or_else(|| "短按前无权威姿势".to_owned())?;
        tracing::info!(target: "verdantor::profiling", sample, tick = from.tick.get(), "profiling.walk.tap_input");
        for state in [ButtonState::Pressed, ButtonState::Released] {
            app.world_mut().write_message(KeyboardInput {
                key_code,
                logical_key: Key::Character(key.into()),
                state,
                text: None,
                repeat: false,
                window,
            });
        }
        let to = clock.until(
            app,
            frame_hz,
            STEP_WAIT,
            "短按后的权威与空槽结束",
            |app| {
                let state = authority(app.world())?;
                (state.tick.get() >= from.tick.get() + 10).then_some(state)
            },
        )?;
        let distance = sign * displacement(from, to)[2];
        let moved_once = (0.06..=0.10).contains(&distance);
        tracing::info!(target: "verdantor::profiling", sample, tick = to.tick.get(), distance_m = distance, moved_once, "profiling.walk.tap_result");
        all_moved_once &= moved_once;
    }
    Ok(all_moved_once)
}

fn authority(world: &World) -> Option<MotionPose> {
    let session = world.get_resource::<ClientSession>()?;
    session.motion_prediction()?;
    Some(session.motion_stream_progress()?.sampled())
}

fn displacement(from: MotionPose, to: MotionPose) -> [f64; 3] {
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
) -> Result<MotionPose, String> {
    let start = Instant::now();
    let mut playable = false;
    let pose = clock.until(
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
            // 首个可操作帧具备输入许可、落地权威姿势和客户端预测，完整视距另计。
            if !playable && saved.is_some() && world.resource::<GameInputPolicy>().movement {
                playable = true;
                tracing::info!(target: "verdantor::profiling", tick = state.tick.get(),
                    run = ?state.terrain_at.run(), render_device = false, "profiling.walk.reopen_playable");
            }
            let inventory = settled_memory_inventory(app)?;
            tracing::info!(target: "verdantor::profiling", elapsed_ms = millis(start.elapsed()),
            input_chunks = inventory.confirmed_chunks, display_records = inventory.records,
            reopened = saved.is_some(), render_device = false, "profiling.walk.ready");
            Some(state)
        },
    )?;
    if saved.is_some() && !playable {
        return Err("F8 后完整视距已恢复，但没有观察到可行走状态".to_owned());
    }
    Ok(pose)
}

fn warm(app: &mut App, clock: &mut FrameClock, initial: MotionPose) -> Result<MotionPose, String> {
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
            (state.tick.get() >= initial.tick.get() + WARM_STEPS
                && state.pose.ground_normal().is_some()
                && world.resource::<EditPick>().preview.is_some())
            .then_some(state)
        },
    )
}

fn traverse(
    app: &mut App,
    clock: &mut FrameClock,
    from: MotionPose,
    frame_hz: u32,
) -> Result<(MotionPose, u64, Duration), String> {
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "paired_route", frame_hz).entered();
    let start = Instant::now();
    let start_frame = clock.frames;
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyW);
    let deadline = start + HOLD;
    let mut first_response = None;
    while clock.next_frame(frame_hz) < deadline && Instant::now() < deadline {
        clock.advance(app, frame_hz)?;
        if first_response.is_none()
            && let Some(sampled) = authority(app.world())
            && displacement(from, sampled)[2] < -0.02
        {
            first_response = Some(start.elapsed());
            tracing::info!(target: "verdantor::profiling", response_ms = millis(start.elapsed()),
                tick = sampled.tick.get(), "profiling.walk.response");
        }
    }
    // 在同一个实际按键时长松键，下一帧看到已松开；无需把按键延长到下一次呈现。
    if let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
        thread::sleep(remaining);
    }
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::KeyW);
    if first_response.is_none() {
        return Err("定时输入期间未观察到权威位移".to_owned());
    }
    let release = authority(app.world()).ok_or_else(|| "松键时权威姿势不可用".to_owned())?;
    Ok((release, clock.frames - start_frame, start.elapsed()))
}

fn rest(
    app: &mut App,
    clock: &mut FrameClock,
    stopped: MotionPose,
    frame_hz: u32,
) -> Result<MotionPose, String> {
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "stop", frame_hz).entered();
    let wait = |app: &App, steps| {
        let state = authority(app.world())?;
        (state.tick.get() >= stopped.tick.get() + steps).then_some(state)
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
    // 松键时已经交付的槽按原计划结束；后续静止只容许坡地的毫米级切向漂移。
    let window_metres = f64::from(u32::try_from(crate::walk::INPUT_WINDOW.get()).unwrap()) * 0.08;
    if motion.abs() > window_metres + 0.01 || displacement(first, end)[2].abs() > 0.01 {
        return Err(format!(
            "停止按键后仍发生位移：{motion}m / {first:?} / {end:?}"
        ));
    }
    Ok(end)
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
    {
        let _frame = tracing::info_span!(target: "verdantor::profiling", "app.cpu.frame").entered();
        tap(app, KeyCode::F8, Key::F8);
    }
    if !matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Confirming
    ) {
        return Err("F8 未进入重开确认".to_owned());
    }
    {
        let _frame = tracing::info_span!(target: "verdantor::profiling", "app.cpu.frame").entered();
        tracing::info!(target: "verdantor::profiling", "profiling.walk.reopen_confirmed");
        tap(app, KeyCode::Enter, Key::Enter);
    }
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
}

impl FrameClock {
    fn new() -> Self {
        Self {
            previous: Instant::now(),
            frames: 0,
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

    fn next_frame(&self, frame_hz: u32) -> Instant {
        Duration::from_secs(1)
            .checked_div(frame_hz)
            .map_or_else(Instant::now, |period| self.previous + period)
    }

    fn advance(&mut self, app: &mut App, frame_hz: u32) -> Result<(), String> {
        if let Some(remaining) = self
            .next_frame(frame_hz)
            .checked_duration_since(Instant::now())
        {
            thread::sleep(remaining);
        }
        let now = Instant::now();
        app.world_mut()
            .resource_mut::<Time>()
            .advance_by(now.duration_since(self.previous));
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
