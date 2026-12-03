use bevy::{
    ecs::system::SystemParam,
    input::InputSystems,
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow, WindowCloseRequested},
};
use devtools::{CollectDeveloperInput, PrimaryGameCamera, ProjectGameInput, UiInputRouting};
use replica::ClientSession;

use crate::{
    camera::CameraFrame,
    controls::Action,
    edit_interaction::EditInteractionState,
    edit_pick,
    edit_tool::ToolIntent,
    runtime::ClientRuntime,
    world_owner::WorldOwner,
    world_switch::{RestartRequest, WorldSwitch},
};

use super::{
    contract::{
        CaptureStatus, MenuIntent, MovementMode, MovementSwitchStatus, Overlay, Panel, SaveStatus,
        WorldKind,
    },
    view,
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Screen {
    #[default]
    Game,
    Menu,
    Help,
}

/// 已安装试玩界面时，游戏移动、视角和编辑还需得到本帧接管许可。
#[derive(Default, Resource)]
pub(crate) struct PlayInput {
    screen: Screen,
    grabbed: bool,
    developer_open: bool,
    pub(crate) accepting: bool,
}

pub(crate) fn install(app: &mut App) {
    install_routing(app);
    view::install(app);
}

pub(crate) fn install_routing(app: &mut App) {
    app.init_resource::<Overlay>()
        .init_resource::<PlayInput>()
        .add_message::<MenuIntent>()
        .add_systems(
            PreUpdate,
            escape.after(CollectDeveloperInput).after(InputSystems),
        )
        .add_systems(
            PreUpdate,
            route
                .after(InputSystems)
                .after(escape)
                .after(CollectDeveloperInput)
                .after(view::button_intents)
                .before(ProjectGameInput),
        )
        .add_systems(PostUpdate, project_overlay);
}

// 重开确认和游戏菜单优先消费 Esc；工作区独立持有自己的焦点退出规则。
fn escape(
    window: Query<&Window, With<PrimaryWindow>>,
    phase: Res<WorldSwitch>,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut input: ResMut<PlayInput>,
    mut intents: MessageWriter<MenuIntent>,
) {
    if !window.single().is_ok_and(|window| window.focused) || !Action::Menu.key_pressed(&keys) {
        return;
    }
    let phase = phase.into_inner();
    if matches!(phase, WorldSwitch::Confirming) {
        intents.write(MenuIntent::CancelRestart);
    } else if !matches!(phase, WorldSwitch::Active) {
        Action::Menu.clear_key_press(&mut keys);
        return;
    } else if input.screen != Screen::Game {
        input.screen = if input.screen == Screen::Help {
            Screen::Menu
        } else {
            Screen::Game
        };
    } else if input.developer_open {
        if !input.grabbed {
            return;
        }
    } else {
        input.screen = Screen::Menu;
    }
    input.grabbed = false;
    Action::Menu.clear_key_press(&mut keys);
}

#[derive(SystemParam)]
struct Routing<'w, 's> {
    windows: Query<'w, 's, (Entity, &'static Window), With<PrimaryWindow>>,
    cursor: Query<'w, 's, &'static mut CursorOptions, With<PrimaryWindow>>,
    cameras: Query<'w, 's, (&'static Camera, &'static Transform), With<PrimaryGameCamera>>,
    camera_frame: Option<Res<'w, CameraFrame>>,
    runtime: ResMut<'w, ClientRuntime>,
    session: Option<ResMut<'w, ClientSession>>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    buttons: Res<'w, ButtonInput<MouseButton>>,
    developer: Res<'w, UiInputRouting>,
    phase: Res<'w, WorldSwitch>,
    edit: ResMut<'w, EditInteractionState>,
    owner: NonSend<'w, WorldOwner>,
    input: ResMut<'w, PlayInput>,
    intents: MessageReader<'w, 's, MenuIntent>,
    restart: MessageWriter<'w, RestartRequest>,
    close: MessageWriter<'w, WindowCloseRequested>,
}

fn route(mut p: Routing<'_, '_>) {
    p.input.accepting = false;
    let Ok((window, settings)) = p.windows.single() else {
        p.input.grabbed = false;
        p.intents.clear();
        return;
    };
    let developer = p.developer.0;
    let changed_workspace = p.input.developer_open != developer.is_some();
    p.input.developer_open = developer.is_some();
    let can_play = settings.focused
        && matches!(*p.phase, WorldSwitch::Active)
        && !p
            .session
            .as_deref()
            .is_some_and(ClientSession::movement_switch_pending)
        && developer.is_none_or(|ui| ui.game_view_visible && !ui.keyboard_captured);
    let clicked_in_game = can_play
        && ToolIntent::ALL
            .into_iter()
            .any(|intent| Action::Tool(intent).mouse_pressed(&p.buttons))
        && developer.is_none_or(|_| {
            in_game_viewport(settings, p.cameras.single().ok().map(|(camera, _)| camera))
        });

    let keyboard = key_intent(&p, settings.focused);
    // 一帧只执行一个可见操作；键盘意图优先，丢弃同帧其他按钮事件。
    let button = p.intents.read().last().copied();
    let intent = settings.focused.then_some(keyboard.or(button)).flatten();
    let may_grab = can_play && !changed_workspace;
    if !may_grab || p.input.screen != Screen::Game {
        p.input.grabbed = false;
    }
    if let Some(intent) = intent {
        apply(
            menu_intent_context(&p.phase, p.input.screen, intent),
            window,
            &mut p,
            may_grab,
        );
    } else if p.input.screen == Screen::Game && may_grab {
        if p.input.grabbed {
            p.input.accepting = true;
        } else if clicked_in_game {
            // 用于接管的点击仅改变捕获状态，本帧不交给移动、攻击或使用。
            p.input.grabbed = true;
        }
    }
    let grab_mode = if p.input.grabbed {
        CursorGrabMode::Locked
    } else {
        CursorGrabMode::None
    };
    if let Ok(mut cursor) = p.cursor.single_mut()
        && (cursor.grab_mode != grab_mode || cursor.visible == p.input.grabbed)
    {
        cursor.grab_mode = grab_mode;
        cursor.visible = !p.input.grabbed;
    }
}

fn key_intent(p: &Routing<'_, '_>, focused: bool) -> Option<MenuIntent> {
    if !focused {
        return None;
    }
    let keys = &p.keys;
    if matches!(*p.phase, WorldSwitch::Confirming) && Action::Confirm.key_pressed(keys) {
        return Some(MenuIntent::ConfirmRestart);
    }
    if p.edit.has_save_fault() && Action::RetrySave.key_pressed(keys) {
        return Some(MenuIntent::RetrySave);
    }
    if p.input.screen == Screen::Game
        && p.developer.0.is_none_or(|ui| !ui.keyboard_captured)
        && Action::Restart.key_pressed(keys)
    {
        return Some(MenuIntent::Restart);
    }
    None
}

fn menu_intent_context(
    phase: &WorldSwitch,
    screen: Screen,
    intent: MenuIntent,
) -> Option<MenuIntent> {
    let permitted = match intent {
        MenuIntent::ConfirmRestart | MenuIntent::CancelRestart => {
            matches!(phase, WorldSwitch::Confirming)
        }
        MenuIntent::Exit | MenuIntent::RetrySave => true,
        MenuIntent::Help | MenuIntent::Resume | MenuIntent::SwitchMovement => {
            matches!(phase, WorldSwitch::Active) && screen == Screen::Menu
        }
        MenuIntent::Back => matches!(phase, WorldSwitch::Active) && screen == Screen::Help,
        MenuIntent::Restart => matches!(phase, WorldSwitch::Active) && screen != Screen::Help,
    };
    permitted.then_some(intent)
}

fn apply(intent: Option<MenuIntent>, window: Entity, p: &mut Routing<'_, '_>, may_grab: bool) {
    let Some(intent) = intent else { return };
    p.input.grabbed = false;
    match intent {
        MenuIntent::Resume => {
            p.input.screen = Screen::Game;
            p.input.grabbed = may_grab;
        }
        MenuIntent::Help => p.input.screen = Screen::Help,
        MenuIntent::Back => p.input.screen = Screen::Menu,
        MenuIntent::SwitchMovement => {
            if let (Some(session), Some(frame), Ok((_, camera))) = (
                p.session.as_deref_mut(),
                p.camera_frame.as_deref(),
                p.cameras.single(),
            ) && p.runtime.can_switch_movement(session)
            {
                let (eye, _) = edit_pick::sight(camera);
                if let Err(error) = p.runtime.request_movement_switch(session, frame.0, eye) {
                    warn!("未发起运动方式切换：{error}");
                }
            }
        }
        MenuIntent::Restart => {
            p.restart.write(RestartRequest::Open);
        }
        MenuIntent::ConfirmRestart => {
            p.input.screen = Screen::Game;
            p.restart.write(RestartRequest::Confirm);
        }
        MenuIntent::CancelRestart => {
            p.restart.write(RestartRequest::Cancel);
        }
        MenuIntent::Exit => {
            // 按钮和系统窗口关闭进入同一条保存与退出流程。
            p.close.write(WindowCloseRequested { window });
        }
        MenuIntent::RetrySave => p.edit.retry_save(&p.owner),
    }
}

fn in_game_viewport(window: &Window, camera: Option<&Camera>) -> bool {
    let Some(cursor) = window.physical_cursor_position() else {
        return false;
    };
    let Some(camera) = camera else {
        return false;
    };
    let Some(viewport) = camera.viewport.as_ref() else {
        return true;
    };
    let min = viewport.physical_position.as_vec2();
    let max = min + viewport.physical_size.as_vec2();
    cursor.cmpge(min).all() && cursor.cmplt(max).all()
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy 系统参数按值注入并由调度器管理借用"
)]
fn project_overlay(
    mut overlay: ResMut<Overlay>,
    input: Res<PlayInput>,
    phase: Res<WorldSwitch>,
    runtime: Res<ClientRuntime>,
    session: Option<Res<ClientSession>>,
    state: Res<EditInteractionState>,
    owner: NonSend<WorldOwner>,
) {
    let panel = match *phase {
        WorldSwitch::Active => match input.screen {
            Screen::Game => Panel::Closed,
            Screen::Menu => Panel::Menu,
            Screen::Help => Panel::Help,
        },
        WorldSwitch::Confirming => Panel::ConfirmRestart,
        _ => Panel::Status,
    };
    let persistent = owner.is_persistent();
    let notice = phase
        .notice(persistent)
        .map(std::borrow::Cow::into_owned)
        .or_else(|| state.title_suffix(persistent));
    overlay.set_if_neq(Overlay {
        panel,
        capture: if input.grabbed {
            CaptureStatus::Grabbed
        } else {
            CaptureStatus::Awaiting
        },
        movement: if runtime.walking_spawn().is_some() {
            MovementMode::Walking
        } else {
            MovementMode::FreeFlight
        },
        movement_switch: match session.as_deref() {
            Some(session) if session.movement_switch_pending() => MovementSwitchStatus::Waiting,
            Some(session) if runtime.can_switch_movement(session) => {
                MovementSwitchStatus::Ready(runtime.movement_rejection())
            }
            _ => MovementSwitchStatus::Unavailable,
        },
        world: if persistent {
            WorldKind::Persistent
        } else {
            WorldKind::Temporary
        },
        tool: state.tool(),
        notice,
        save: if state.abandon_armed() {
            SaveStatus::AbandonArmed
        } else if state.has_save_fault() {
            SaveStatus::Fault
        } else {
            SaveStatus::Healthy
        },
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    // 每类面板动作只在所属界面与世界阶段生效。
    #[test]
    fn menu_actions_require_their_own_screen_and_phase() {
        let active = WorldSwitch::Active;
        let confirming = WorldSwitch::Confirming;
        assert_eq!(
            menu_intent_context(&active, Screen::Menu, MenuIntent::Resume),
            Some(MenuIntent::Resume)
        );
        assert_eq!(
            menu_intent_context(&active, Screen::Menu, MenuIntent::Help),
            Some(MenuIntent::Help)
        );
        assert_eq!(
            menu_intent_context(&active, Screen::Help, MenuIntent::Back),
            Some(MenuIntent::Back)
        );
        assert_eq!(
            menu_intent_context(&active, Screen::Game, MenuIntent::Resume),
            None
        );
        assert_eq!(
            menu_intent_context(&active, Screen::Menu, MenuIntent::Back),
            None
        );
        assert_eq!(
            menu_intent_context(&active, Screen::Help, MenuIntent::Restart),
            None
        );
        assert_eq!(
            menu_intent_context(&confirming, Screen::Menu, MenuIntent::ConfirmRestart),
            Some(MenuIntent::ConfirmRestart)
        );
        assert_eq!(
            menu_intent_context(&active, Screen::Menu, MenuIntent::ConfirmRestart),
            None
        );
    }
}
