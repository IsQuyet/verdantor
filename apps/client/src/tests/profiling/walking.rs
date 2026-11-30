use std::{
    ffi::OsString,
    thread,
    time::{Duration, Instant},
};

use bevy::prelude::*;
use net::MotionSnapshot;
use replica::{ClientSession, ConnectionStatus};
use space::CELL_EDGE_METERS;

use crate::{
    application::finish_shutdown,
    config::{Options, ViewDistance},
    retirement::RetirementWorker,
    runtime::ClientRuntime,
    startup::start,
    world_owner::WorldOwner,
};

use super::super::headless::{APPLICATION_RUN, headless_integrated, settled_memory_inventory};

const LOAD_WAIT: Duration = Duration::from_mins(3);
const WALK_TIME: Duration = Duration::from_secs(4);

// 用正式调度和真实宿主采集满视距加载、固定节奏走路与跨 Chunk，结论仅覆盖无头 CPU 路径。
#[test]
#[ignore = "由 cargo profile 独立进程采集128m行走场景"]
fn walking_128m_pipeline() {
    let _application = APPLICATION_RUN.lock().unwrap();
    let options = Options::parse([OsString::from("--walk")]).unwrap().unwrap();
    assert_eq!(options.view_distance, ViewDistance::new(128.0).unwrap());
    let (app, capture) = crate::profiling::initialize(&options).unwrap();
    let (factory, integrated) = start(&options).unwrap();
    let (mut app, host, complete) = headless_integrated(app, &options, integrated);
    let owner = WorldOwner::new(host, factory, RetirementWorker::start().unwrap());
    let result = measure(&mut app);
    drop(app);
    let shutdown = finish_shutdown(owner, &complete).map_err(|error| error.to_string());
    capture.finish(result.is_ok() && shutdown.is_ok());
    assert!(result.is_ok(), "{result:?}; 关闭：{shutdown:?}");
    assert!(shutdown.is_ok(), "{shutdown:?}");
}

fn measure(app: &mut App) -> Result<(), String> {
    let mut previous = Instant::now();
    let start = load(app, &mut previous)?;
    let outward = walk_leg(app, &mut previous, start, KeyCode::KeyW, 60)?;
    if start.pose.frame().anchor().coords[2] == outward.pose.frame().anchor().coords[2] {
        return Err("60Hz 行走未跨过预定的 Z 向 Chunk 边界".into());
    }
    walk_leg(app, &mut previous, outward, KeyCode::KeyS, 30)?;
    Ok(())
}

fn load(app: &mut App, previous: &mut Instant) -> Result<MotionSnapshot, String> {
    let start = *previous;
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "cold_load").entered();
    loop {
        sample_frame(app, previous, 60)?;
        let ready = app.world().resource::<ClientSession>().motion_authority();
        if let Some(authority) = ready.filter(|state| state.pose.ground_normal().is_some())
            && let Some(inventory) = settled_memory_inventory(app)
        {
            tracing::info!(target: "verdantor::profiling", elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0,
                input_chunks = inventory.confirmed_chunks, display_records = inventory.records,
                render_device = false, "profiling.walk.ready");
            return Ok(authority);
        }
        if start.elapsed() >= LOAD_WAIT {
            return Err(format!(
                "行走场景未在 {LOAD_WAIT:?} 内落地且完成显示，最后权威姿势：{ready:?}"
            ));
        }
    }
}

fn walk_leg(
    app: &mut App,
    previous: &mut Instant,
    from: MotionSnapshot,
    key: KeyCode,
    frame_hz: u32,
) -> Result<MotionSnapshot, String> {
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "traverse", frame_hz).entered();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(key);
    let start = Instant::now();
    let mut frames = 0_u32;
    while start.elapsed() < WALK_TIME {
        sample_frame(app, previous, frame_hz)?;
        frames += 1;
    }
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(key);
    let to = app
        .world()
        .resource::<ClientSession>()
        .motion_authority()
        .ok_or_else(|| "行走场景失去权威角色姿势".to_owned())?;
    let anchor_delta =
        i32::try_from(to.pose.frame().anchor().coords[2] - from.pose.frame().anchor().coords[2])
            .map_err(|error| format!("测量期间越出允许的局部距离：{error}"))?;
    let distance_m = (f64::from(anchor_delta) + to.pose.center()[2] - from.pose.center()[2]).abs()
        * CELL_EDGE_METERS;
    let applied = to
        .through_input
        .zip(from.through_input)
        .map_or(0, |(to, from)| to.get() - from.get());
    tracing::info!(target: "verdantor::profiling", frame_hz, frames, elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0,
        applied, distance_m, from_anchor = ?from.pose.frame().anchor(), to_anchor = ?to.pose.frame().anchor(),
        "profiling.walk.result");
    if distance_m < 0.25 || applied == 0 {
        return Err(format!(
            "{frame_hz}Hz 场景未产生可测行走：{distance_m:.3}m，权威确认 {applied} 步"
        ));
    }
    Ok(to)
}

fn sample_frame(app: &mut App, previous: &mut Instant, frame_hz: u32) -> Result<(), String> {
    let period = Duration::from_secs(1) / frame_hz;
    let remaining = period.saturating_sub(previous.elapsed());
    if !remaining.is_zero() {
        thread::sleep(remaining);
    }
    let now = Instant::now();
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(now.duration_since(*previous));
    *previous = now;
    {
        let _frame = tracing::info_span!(target: "verdantor::profiling", "app.cpu.frame").entered();
        app.update();
    }
    let world = app.world();
    let status = world.resource::<ClientSession>().status();
    if world.resource::<ClientRuntime>().has_fault()
        || status != ConnectionStatus::Online
        || app.should_exit().is_some()
    {
        return Err(format!(
            "行走场景中断：连接={status:?}，退出={:?}",
            app.should_exit()
        ));
    }
    Ok(())
}
