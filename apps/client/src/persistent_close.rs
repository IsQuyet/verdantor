//! 持久化世界关闭与重开前的非破坏性刷盘排空、窗口关闭拦截与保存故障确认。

use bevy::{
    prelude::*,
    window::{PrimaryWindow, WindowCloseRequested},
};
use terrain_display::NaturalDisplay;

use crate::{
    controls::Action,
    edit_interaction::EditInteractionState,
    input::GameInputPolicy,
    runtime::ClientRuntime,
    world_owner::WorldOwner,
    world_switch::{FlushIntent, WorldSwitch, retire_world},
};

fn exit_code(world: &World) -> AppExit {
    if world
        .get_resource::<ClientRuntime>()
        .is_some_and(ClientRuntime::has_fault)
    {
        AppExit::error()
    } else {
        AppExit::Success
    }
}

/// 在持久化世界下统一承接 `WindowCloseRequested`、`Esc`、客户端运行故障退出与在途排空推进。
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
        && Action::Menu.key_pressed(world.resource::<ButtonInput<KeyCode>>());
    let runtime_fault = world
        .get_resource::<ClientRuntime>()
        .is_some_and(ClientRuntime::has_fault);
    if esc_pressed
        && !close_requested
        && !runtime_fault
        && matches!(world.resource::<WorldSwitch>(), WorldSwitch::Confirming)
    {
        Action::Menu.clear_key_press(&mut world.resource_mut::<ButtonInput<KeyCode>>());
        *world.resource_mut::<WorldSwitch>() = WorldSwitch::Active;
        return true;
    }
    if close_requested || esc_pressed {
        Action::Menu.clear_key_press(&mut world.resource_mut::<ButtonInput<KeyCode>>());
        handle_persistent_exit(world, runtime_fault);
        if let WorldSwitch::Flushing(intent) = *world.resource::<WorldSwitch>() {
            advance_flushing(world, intent);
        }
        return true;
    }
    if runtime_fault {
        if let WorldSwitch::Flushing(intent) = *world.resource::<WorldSwitch>() {
            let upgraded = if intent == FlushIntent::ExitError {
                intent
            } else {
                *world.resource_mut::<WorldSwitch>() =
                    WorldSwitch::Flushing(FlushIntent::ExitError);
                FlushIntent::ExitError
            };
            advance_flushing(world, upgraded);
            return true;
        }
        if matches!(
            world.resource::<WorldSwitch>(),
            WorldSwitch::Active | WorldSwitch::Confirming
        ) {
            handle_runtime_fault_exit(world);
            if let WorldSwitch::Flushing(intent) = *world.resource::<WorldSwitch>() {
                advance_flushing(world, intent);
            }
            return true;
        }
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

fn handle_runtime_fault_exit(world: &mut World) {
    let fault = world
        .get_non_send::<WorldOwner>()
        .and_then(WorldOwner::storage_status)
        .and_then(|status| status.fault);
    if let Some(fault) = fault {
        // 客户端自身出现运行故障且仍有未落盘保存故障时，保留世界与原批待玩家 F9 重试或显式放弃。
        if let Some(mut edit) = world.get_resource_mut::<EditInteractionState>() {
            edit.record_save_fault(fault.to_string(), true);
        }
        *world.resource_mut::<WorldSwitch>() = WorldSwitch::Active;
    } else if world.non_send::<WorldOwner>().begin_drain() {
        *world.resource_mut::<WorldSwitch>() = WorldSwitch::Flushing(FlushIntent::ExitError);
    } else {
        world.write_message(AppExit::error());
    }
}

fn handle_persistent_exit(world: &mut World, runtime_fault: bool) {
    let exit_intent = if runtime_fault {
        FlushIntent::ExitError
    } else {
        FlushIntent::Exit
    };
    match world.resource::<WorldSwitch>() {
        WorldSwitch::Retiring(_)
        | WorldSwitch::Retired(_)
        | WorldSwitch::Starting
        | WorldSwitch::Loading { .. }
        | WorldSwitch::Failed { .. } => {
            world.write_message(exit_code(world));
        }
        WorldSwitch::Flushing(FlushIntent::Restart) => {
            *world.resource_mut::<WorldSwitch>() = WorldSwitch::Flushing(exit_intent);
        }
        WorldSwitch::Flushing(FlushIntent::Exit | FlushIntent::ExitError) => {
            if runtime_fault {
                *world.resource_mut::<WorldSwitch>() =
                    WorldSwitch::Flushing(FlushIntent::ExitError);
            }
        }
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
                    world.write_message(exit_code(world));
                } else {
                    *world.resource_mut::<WorldSwitch>() = WorldSwitch::Active;
                }
            } else if world.non_send::<WorldOwner>().begin_drain() {
                *world.resource_mut::<WorldSwitch>() = WorldSwitch::Flushing(exit_intent);
            } else {
                world.write_message(exit_code(world));
            }
        }
    }
}

fn advance_flushing(world: &mut World, intent: FlushIntent) {
    match world.non_send::<WorldOwner>().drain_status() {
        host::DrainStatus::Drained => match intent {
            FlushIntent::Exit => {
                world.write_message(exit_code(world));
            }
            FlushIntent::ExitError => {
                world.write_message(AppExit::error());
            }
            FlushIntent::Restart => {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", "app.world_switch.drain_ready");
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
                edit.record_save_fault(
                    fault,
                    matches!(intent, FlushIntent::Exit | FlushIntent::ExitError),
                );
                if intent == FlushIntent::Restart {
                    edit.set_status(format!(
                        "关闭刷盘遇到保存故障，已中止重开，请按 {} 重试",
                        Action::RetrySave.hint()
                    ));
                }
            }
            *world.resource_mut::<WorldSwitch>() = WorldSwitch::Active;
        }
        host::DrainStatus::Draining | host::DrainStatus::Idle => {}
    }
}
