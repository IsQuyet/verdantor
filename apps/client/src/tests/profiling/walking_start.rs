//! 成对测量的起点准备。冷载沿用正式出生；计时路线开始前重新采用同一权威落脚点。

use bevy::prelude::{App, Quat, Transform, With};
use character::Pose;
use net::MotionPose;
use replica::ClientSession;

use crate::{camera::FlyCamera, edit_pick::EditPick, runtime::ClientRuntime};

use super::walking::{FrameClock, STEP_WAIT, authority, displacement};

const WARM_STEPS: u64 = 12;
pub(super) const START_TOLERANCE_METRES: f64 = 0.01;

#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedStart {
    pub(super) landed: Pose,
    pub(super) warm: MotionPose,
}

pub(super) fn prepare(
    app: &mut App,
    clock: &mut FrameClock,
    cold: MotionPose,
) -> Result<PreparedStart, String> {
    let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "route_start").entered();
    let preferred = app
        .world()
        .resource::<ClientRuntime>()
        .walking_spawn()
        .ok_or_else(|| "缺少初始行走的生成参考点".to_owned())?;
    // 真实出生可早于全视距就绪，重用同一搜索参考点以隔离等候期间的静止步。
    request(app, preferred)?;
    clock.until(app, 60, STEP_WAIT, "权威角色退出行走", |app| {
        app.world()
            .resource::<ClientRuntime>()
            .walking_spawn()
            .is_none()
            .then_some(())
    })?;
    request(app, preferred)?;
    let (landed, first) =
        clock.until(app, 60, STEP_WAIT, "采用生成参考点附近的权威落脚", landing)??;
    let warm = warm(app, clock, first)?;
    tracing::info!(target: "verdantor::profiling", cold_tick = cold.tick.get(), first_tick = first.tick.get(),
        warm_tick = warm.tick.get(), cold = ?cold.pose, landed = ?landed, warm = ?warm.pose,
        displacement_from_cold_m = ?displacement(cold, warm), "profiling.walk.start");
    Ok(PreparedStart { landed, warm })
}

fn request(app: &mut App, preferred: Pose) -> Result<(), String> {
    app.world_mut()
        .resource_scope(|world, mut runtime: bevy::prelude::Mut<ClientRuntime>| {
            runtime.request_movement_switch(
                &mut world.resource_mut::<ClientSession>(),
                preferred.frame(),
                interaction::character_eye(preferred.center()),
            )
        })
        .map_err(|error| format!("路线起点运动交接失败：{error}"))
}

fn landing(app: &App) -> Option<Result<(Pose, MotionPose), String>> {
    let world = app.world();
    let runtime = world.resource::<ClientRuntime>();
    if let Some(rejection) = runtime.movement_rejection() {
        return Some(Err(format!("路线起点落脚被宿主拒绝：{rejection:?}")));
    }
    let landed = runtime.walking_spawn()?;
    landed.ground_normal()?;
    Some(Ok((landed, authority(world)?)))
}

fn warm(app: &mut App, clock: &mut FrameClock, initial: MotionPose) -> Result<MotionPose, String> {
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
            (state.tick >= initial.tick.saturating_add(WARM_STEPS)
                && state.pose.ground_normal().is_some()
                && world.resource::<EditPick>().preview.is_some())
            .then_some(state)
        },
    )
}
