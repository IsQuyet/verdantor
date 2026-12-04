use bevy::{
    ecs::system::SystemParam,
    input::InputSystems,
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow, WindowCloseRequested},
};
use devtools::{CollectDeveloperInput, PrimaryGameCamera, ProjectGameInput, UiInputRouting};
use player_controls::Action;
use replica::ClientSession;

use crate::{
    camera::CameraFrame,
    control_config::ControlConfig,
    controls::Controls,
    edit_interaction::EditInteractionState,
    edit_pick,
    runtime::ClientRuntime,
    world_owner::WorldOwner,
    world_switch::{RestartRequest, WorldSwitch},
};

use super::{
    contract::{
        CaptureStatus, MenuIntent, MovementMode, MovementSwitchStatus, Overlay, Panel, SaveStatus,
        WorldKind,
    },
    control_settings::ControlSettings,
    view,
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Screen {
    #[default]
    Game,
    Menu,
    Help,
    Settings,
}

/// 已安装试玩界面时，游戏移动、视角和编辑还需得到本帧接管许可。
#[derive(Default, Resource)]
pub(crate) struct PlayInput {
    screen: Screen,
    grabbed: bool,
    developer_open: bool,
    pub(crate) accepting: bool,
    keyboard: PlayerKeyboard,
    pub(super) settings: ControlSettings,
}

#[derive(Default)]
enum PlayerKeyboard {
    #[default]
    Normal,
    Settings,
}

impl PlayInput {
    pub(crate) fn settings_owns_keys(&self) -> bool {
        matches!(self.keyboard, PlayerKeyboard::Settings)
    }
}

pub(crate) fn install(app: &mut App) {
    install_routing(app);
    view::install(app);
}

pub(crate) fn install_routing(app: &mut App) {
    app.init_resource::<Overlay>()
        .init_resource::<PlayInput>()
        .init_resource::<ControlConfig>()
        .add_message::<MenuIntent>()
        .add_systems(
            PreUpdate,
            menu_key.after(CollectDeveloperInput).after(InputSystems),
        )
        .add_systems(
            PreUpdate,
            route
                .after(InputSystems)
                .after(menu_key)
                .after(CollectDeveloperInput)
                .after(view::button_intents)
                .before(ProjectGameInput),
        )
        .add_systems(PostUpdate, project_overlay);
}

// 玩家菜单键在工作区焦点处理之后、全局退出之前消费。
fn menu_key(
    window: Query<&Window, With<PrimaryWindow>>,
    phase: Res<WorldSwitch>,
    controls: Res<Controls>,
    developer: Res<UiInputRouting>,
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mut input: ResMut<PlayInput>,
    mut intents: MessageWriter<MenuIntent>,
) {
    let bindings = &controls.into_inner().0;
    if input.screen == Screen::Settings
        || input.settings.busy()
        || !window.single().is_ok_and(|window| window.focused)
        || !bindings.just_pressed(Action::Menu, Some(&keys), None)
    {
        return;
    }
    bindings.clear_key_press(Action::Menu, &mut keys);
    if let Some(workspace) = developer.into_inner().0 {
        // 工作区仍用自身的 Esc/F3 规则。改绑的字母键在工作区里不退出客户端。
        if !workspace.keyboard_captured {
            input.grabbed = false;
        }
        return;
    }
    match (phase.into_inner(), input.screen) {
        (WorldSwitch::Confirming, _) => {
            intents.write(MenuIntent::CancelRestart);
        }
        (WorldSwitch::Active, Screen::Game | Screen::Help) => input.screen = Screen::Menu,
        (WorldSwitch::Active, Screen::Menu) => input.screen = Screen::Game,
        _ => return,
    }
    input.grabbed = false;
}

#[derive(SystemParam)]
struct Routing<'w, 's> {
    windows: Query<'w, 's, (Entity, &'static Window), With<PrimaryWindow>>,
    cursor: Query<'w, 's, &'static mut CursorOptions, With<PrimaryWindow>>,
    cameras: Query<'w, 's, (&'static Camera, &'static Transform), With<PrimaryGameCamera>>,
    camera_frame: Option<Res<'w, CameraFrame>>,
    runtime: ResMut<'w, ClientRuntime>,
    session: Option<ResMut<'w, ClientSession>>,
    controls: ResMut<'w, Controls>,
    config: ResMut<'w, ControlConfig>,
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
    p.input.keyboard = PlayerKeyboard::Normal;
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
        && p.buttons
            .any_just_pressed([MouseButton::Left, MouseButton::Right])
        && developer.is_none_or(|_| {
            in_game_viewport(settings, p.cameras.single().ok().map(|(camera, _)| camera))
        });

    let settings_panel =
        p.input.screen == Screen::Settings && matches!(*p.phase, WorldSwitch::Active);
    let settings_active = settings_panel && settings.focused && developer.is_none();
    let draining = p.input.settings.step(
        settings_active,
        &p.keys,
        &p.buttons,
        &mut p.controls,
        &mut p.config,
    );
    let keyboard = if draining {
        None
    } else if settings_panel {
        (settings_active && p.controls.0.just_pressed(Action::Menu, Some(&p.keys), None))
            .then_some(MenuIntent::Back)
    } else {
        key_intent(&p, settings.focused)
    };
    // 一帧只执行一个可见操作；键盘意图优先，丢弃同帧其他按钮事件。
    let button = p.intents.read().last().copied();
    let allow_intent = settings.focused && !draining && (!settings_panel || settings_active);
    let intent = allow_intent.then_some(keyboard.or(button)).flatten();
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
    } else if p.input.screen == Screen::Game && may_grab && !draining {
        if p.input.grabbed {
            p.input.accepting = true;
        } else if clicked_in_game {
            // 用于接管的点击仅改变捕获状态，本帧不交给移动、攻击或使用。
            p.input.grabbed = true;
        }
    }
    if settings_panel
        || draining
        || p.input.screen == Screen::Settings && matches!(*p.phase, WorldSwitch::Active)
    {
        p.input.keyboard = PlayerKeyboard::Settings;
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
    if !focused || p.developer.0.is_some_and(|ui| ui.keyboard_captured) {
        return None;
    }
    let keys = Some(&*p.keys);
    let pressed = |action| p.controls.0.just_pressed(action, keys, None);
    if matches!(*p.phase, WorldSwitch::Confirming) && pressed(Action::Confirm) {
        return Some(MenuIntent::ConfirmRestart);
    }
    if p.edit.has_save_fault() && pressed(Action::RetrySave) {
        return Some(MenuIntent::RetrySave);
    }
    if p.input.screen == Screen::Game && pressed(Action::Restart) {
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
        MenuIntent::Help
        | MenuIntent::Settings
        | MenuIntent::Resume
        | MenuIntent::SwitchMovement => {
            matches!(phase, WorldSwitch::Active) && screen == Screen::Menu
        }
        MenuIntent::Back => {
            matches!(phase, WorldSwitch::Active)
                && matches!(screen, Screen::Help | Screen::Settings)
        }
        MenuIntent::Control(_) => {
            matches!(phase, WorldSwitch::Active) && screen == Screen::Settings
        }
        MenuIntent::Restart => {
            matches!(phase, WorldSwitch::Active) && matches!(screen, Screen::Game | Screen::Menu)
        }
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
        MenuIntent::Settings => p.input.screen = Screen::Settings,
        MenuIntent::Control(intent) => {
            p.input
                .settings
                .apply(intent, &mut p.controls, &mut p.config);
        }
        MenuIntent::Back => {
            if p.input.screen == Screen::Settings {
                p.input.settings.leave();
            }
            p.input.screen = Screen::Menu;
        }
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
    (controls, input): (Res<Controls>, Res<PlayInput>),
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
            Screen::Settings => Panel::Settings,
        },
        WorldSwitch::Confirming => Panel::ConfirmRestart,
        _ => Panel::Status,
    };
    let persistent = owner.is_persistent();
    let notice = phase
        .notice(persistent, &controls.0)
        .map(std::borrow::Cow::into_owned)
        .or_else(|| state.title_suffix(persistent, &controls.0));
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
