//! 用输入生产者分配的目标槽界定每次短按的权威位移。

use std::num::NonZeroU64;

use bevy::{
    input::{
        ButtonState,
        keyboard::{Key, KeyboardInput},
    },
    prelude::*,
    window::PrimaryWindow,
};

use crate::runtime::ClientRuntime;

use super::walking::{FrameClock, STEP_WAIT, authority, displacement};

pub(super) fn sample_taps(
    app: &mut App,
    clock: &mut FrameClock,
    frame_hz: u32,
) -> Result<bool, String> {
    let world = app.world_mut();
    let window = world
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(world)
        .map_err(|error| error.to_string())?;
    let directions = [(KeyCode::KeyW, "w", -1.0), (KeyCode::KeyS, "s", 1.0)];
    let mut all_moved_once = true;
    // 正反交替，使一组短按始终使用同一处预热地形；位移不符也保留后续样本。
    for (sample, (key_code, key, sign)) in directions.into_iter().cycle().take(8).enumerate() {
        let _phase = tracing::info_span!(target: "verdantor::profiling", "app.motion.sample_phase", phase = "tap", frame_hz, sample).entered();
        let from = authority(app.world()).ok_or_else(|| "短按前无权威姿势".to_owned())?;
        let previous_target = latest_target(app);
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
        let (target, to) = clock.until(
            app,
            frame_hz,
            STEP_WAIT,
            "短按排入新目标且权威姿势达到取样门槛",
            |app| {
                let target = latest_target(app).filter(|&target| Some(target) > previous_target)?;
                let state = authority(app.world())?;
                tap_end_reached(from.tick, target, state.tick).then_some((target, state))
            },
        )?;
        let distance = sign * displacement(from, to)[2];
        let moved_once = (0.06..=0.10).contains(&distance);
        tracing::info!(target: "verdantor::profiling", sample, target = target.get(), tick = to.tick.get(), distance_m = distance, moved_once, "profiling.walk.tap_result");
        all_moved_once &= moved_once;
    }
    Ok(all_moved_once)
}

fn latest_target(app: &App) -> Option<NonZeroU64> {
    app.world()
        .resource::<ClientRuntime>()
        .latest_walk_input_target()
}

fn tap_end_reached(from: NonZeroU64, target: NonZeroU64, sampled: NonZeroU64) -> bool {
    // 保留原有最短观测时长；复开时旧姿势可能落后更多，须等到本次目标也经过求解。
    sampled >= from.saturating_add(10).max(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 复开后若权威样本落后，超过旧的取样门槛仍不能提前结束本次短按观测。
    #[test]
    fn stale_authority_sample_does_not_end_a_tap_before_its_target() {
        let tick = |tick| NonZeroU64::new(tick).unwrap();
        assert!(!tap_end_reached(tick(2081), tick(2094), tick(2092)));
        assert!(!tap_end_reached(tick(2081), tick(2094), tick(2093)));
        assert!(tap_end_reached(tick(2081), tick(2094), tick(2094)));
        assert!(!tap_end_reached(tick(2094), tick(2096), tick(2096)));
        assert!(tap_end_reached(tick(2094), tick(2096), tick(2104)));
    }
}
