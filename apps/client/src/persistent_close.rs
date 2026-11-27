//! 持久化世界关闭与重开前的非破坏性刷盘排空、窗口关闭拦截与保存故障确认。

use bevy::{
    prelude::*,
    window::{PrimaryWindow, WindowCloseRequested},
};
use render::NaturalDisplay;

use crate::{
    edit_interaction::EditInteractionState,
    input::GameInputPolicy,
    runtime::ClientRuntime,
    world_owner::WorldOwner,
    world_switch::{FlushIntent, WorldSwitch, retire_world},
};

/// 在持久化世界下统一承接 `WindowCloseRequested`、`Esc` 与在途排空推进。
/// 返回 `true` 表示本帧由持久化关闭/排空流程处理完毕，调用方无需继续推进普通切换逻辑。
pub(crate) fn step_persistent_close(world: &mut World) -> bool {
    let persistent = world
        .get_non_send::<WorldOwner>()
        .is_some_and(WorldOwner::is_persistent);
    if !persistent {
        return false;
    }
    if !world.resource::<Messages<AppExit>>().is_empty() {
        return true;
    }
    let close_requested = drain_primary_close_requested(world);
    let policy = *world.resource::<GameInputPolicy>();
    let esc_pressed = policy.window_focused()
        && world
            .resource::<ButtonInput<KeyCode>>()
            .just_pressed(KeyCode::Escape);
    if esc_pressed
        && !close_requested
        && matches!(world.resource::<WorldSwitch>(), WorldSwitch::Confirming)
    {
        world
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear_just_pressed(KeyCode::Escape);
        *world.resource_mut::<WorldSwitch>() = WorldSwitch::Active;
        return true;
    }
    if close_requested || esc_pressed {
        world
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear_just_pressed(KeyCode::Escape);
        handle_persistent_exit(world);
        if let WorldSwitch::Flushing(intent) = *world.resource::<WorldSwitch>() {
            advance_flushing(world, intent);
        }
        return true;
    }
    if let WorldSwitch::Flushing(intent) = *world.resource::<WorldSwitch>() {
        advance_flushing(world, intent);
        return true;
    }
    false
}

fn drain_primary_close_requested(world: &mut World) -> bool {
    let requests: Vec<_> = world
        .resource_mut::<Messages<WindowCloseRequested>>()
        .drain()
        .collect();
    requests
        .into_iter()
        .any(|event| world.get::<PrimaryWindow>(event.window).is_some())
}

fn handle_persistent_exit(world: &mut World) {
    match world.resource::<WorldSwitch>() {
        WorldSwitch::Retiring(_)
        | WorldSwitch::Retired(_)
        | WorldSwitch::Starting
        | WorldSwitch::Loading { .. }
        | WorldSwitch::Failed { .. } => {
            world.write_message(AppExit::Success);
        }
        WorldSwitch::Flushing(FlushIntent::Restart) => {
            *world.resource_mut::<WorldSwitch>() = WorldSwitch::Flushing(FlushIntent::Exit);
        }
        WorldSwitch::Flushing(FlushIntent::Exit) => {}
        WorldSwitch::Active | WorldSwitch::Confirming => {
            let fault = world
                .get_non_send::<WorldOwner>()
                .and_then(WorldOwner::storage_status)
                .and_then(|status| status.fault);
            if let Some(fault) = fault {
                let allow_exit =
                    if let Some(mut edit) = world.get_resource_mut::<EditInteractionState>() {
                        edit.record_save_fault(fault.to_string(), false);
                        edit.confirm_exit_on_save_fault()
                    } else {
                        false
                    };
                if allow_exit {
                    world.write_message(AppExit::Success);
                } else {
                    *world.resource_mut::<WorldSwitch>() = WorldSwitch::Active;
                }
            } else if world.non_send::<WorldOwner>().begin_drain() {
                *world.resource_mut::<WorldSwitch>() = WorldSwitch::Flushing(FlushIntent::Exit);
            } else {
                world.write_message(AppExit::Success);
            }
        }
    }
}

fn advance_flushing(world: &mut World, intent: FlushIntent) {
    match world.non_send::<WorldOwner>().drain_status() {
        host::DrainStatus::Drained => match intent {
            FlushIntent::Exit => {
                world.write_message(AppExit::Success);
            }
            FlushIntent::Restart => {
                let mode = world
                    .resource::<ClientRuntime>()
                    .display()
                    .map(NaturalDisplay::mode);
                let next = mode.map_or(WorldSwitch::Active, |mode| retire_world(world, Ok(mode)));
                *world.resource_mut::<WorldSwitch>() = next;
            }
        },
        host::DrainStatus::Fault => {
            let owner = world.non_send::<WorldOwner>();
            owner.cancel_drain();
            let fault = owner
                .storage_status()
                .and_then(|status| status.fault)
                .map_or_else(|| "保存故障".to_owned(), |fault| fault.to_string());
            if let Some(mut edit) = world.get_resource_mut::<EditInteractionState>() {
                edit.record_save_fault(fault, intent == FlushIntent::Exit);
                if intent == FlushIntent::Restart {
                    edit.set_status("关闭刷盘遇到保存故障，已中止重开，请按 F9 重试".to_owned());
                }
            }
            *world.resource_mut::<WorldSwitch>() = WorldSwitch::Active;
        }
        host::DrainStatus::Draining | host::DrainStatus::Idle => {}
    }
}
