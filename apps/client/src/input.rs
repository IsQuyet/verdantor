use bevy::{input::InputSystems, prelude::*, window::PrimaryWindow};
use devtools::{ProjectGameInput, UiInputCapture, UiInputRouting};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum PrimaryInputFocus {
    #[default]
    Unavailable,
    Unfocused,
    Focused,
}

/// 游戏输入的最终路由结果。窗口焦点与可选 UI 捕获由同一个系统投影。
#[derive(Debug, Clone, Copy, Default, Resource)]
pub(crate) struct GameInputPolicy {
    focus: PrimaryInputFocus,
    pub movement: bool,
    pub look: bool,
    pub shortcuts: bool,
}

impl GameInputPolicy {
    /// 全局退出等操作不依赖游戏区悬停或 UI 组件是否成功创建。
    pub(crate) fn window_focused(self) -> bool {
        self.focus == PrimaryInputFocus::Focused
    }
}

pub(crate) fn install(app: &mut App) {
    app.init_resource::<GameInputPolicy>()
        .init_resource::<UiInputRouting>()
        .add_systems(
            PreUpdate,
            project_game_input
                .in_set(ProjectGameInput)
                .after(InputSystems),
        );
}

fn project_game_input(
    windows: Query<&Window, With<PrimaryWindow>>,
    routing: Res<UiInputRouting>,
    mut policy: ResMut<GameInputPolicy>,
) {
    let focus = windows
        .single()
        .map_or(PrimaryInputFocus::Unavailable, |window| {
            if window.focused {
                PrimaryInputFocus::Focused
            } else {
                PrimaryInputFocus::Unfocused
            }
        });
    *policy = project(focus, routing.into_inner().0);
}

fn project(focus: PrimaryInputFocus, capture: Option<UiInputCapture>) -> GameInputPolicy {
    if focus != PrimaryInputFocus::Focused {
        return GameInputPolicy { focus, ..default() };
    }
    let Some(capture) = capture else {
        return GameInputPolicy {
            focus,
            movement: true,
            look: true,
            shortcuts: true,
        };
    };
    GameInputPolicy {
        focus,
        movement: capture.game_view_visible && !capture.keyboard_captured,
        look: capture.game_view_visible && capture.look_allowed,
        shortcuts: !capture.keyboard_captured,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn projection_app() -> App {
        use bevy::ecs::schedule::{Schedules, SingleThreadedExecutor};
        let mut app = App::new();
        install(&mut app);
        for (_, schedule) in app.world_mut().resource_mut::<Schedules>().iter_mut() {
            schedule.set_executor(SingleThreadedExecutor::new());
        }
        app
    }

    // 无 UI 时焦点投影仍生效，失焦、重新聚焦和窗口消失按实际状态更新输入权限。
    #[test]
    fn focus_projection_runs_without_ui_and_recovers_after_refocus() {
        let mut app = projection_app();
        let window = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .id();
        app.update();
        assert!(app.world().resource::<GameInputPolicy>().movement);
        app.world_mut().get_mut::<Window>(window).unwrap().focused = false;
        app.update();
        let policy = app.world().resource::<GameInputPolicy>();
        assert!(!policy.window_focused());
        assert!(!policy.movement && !policy.look && !policy.shortcuts);
        app.world_mut().get_mut::<Window>(window).unwrap().focused = true;
        app.update();
        assert!(app.world().resource::<GameInputPolicy>().movement);
        app.world_mut().despawn(window);
        app.update();
        assert!(!app.world().resource::<GameInputPolicy>().window_focused());
    }

    // UI 捕获键盘时保留窗口焦点事实，导航关闭，释放捕获后恢复导航。
    #[test]
    fn ui_capture_blocks_navigation_but_does_not_hide_window_focus_from_global_exit() {
        let mut app = projection_app();
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        app.world_mut().resource_mut::<UiInputRouting>().0 = Some(UiInputCapture {
            game_view_visible: true,
            keyboard_captured: true,
            look_allowed: false,
        });
        app.update();
        let policy = app.world().resource::<GameInputPolicy>();
        assert!(policy.window_focused());
        assert!(!policy.movement && !policy.look && !policy.shortcuts);
        app.world_mut().resource_mut::<UiInputRouting>().0 = None;
        app.update();
        assert!(app.world().resource::<GameInputPolicy>().movement);
    }

    // 窗口失焦或不可用时，所有 UI 捕获状态下的游戏输入均关闭。
    #[test]
    fn unfocused_or_missing_window_blocks_input_with_or_without_ui() {
        for focus in [PrimaryInputFocus::Unavailable, PrimaryInputFocus::Unfocused] {
            for capture in [
                None,
                Some(UiInputCapture {
                    game_view_visible: true,
                    keyboard_captured: false,
                    look_allowed: true,
                }),
            ] {
                let policy = project(focus, capture);
                assert!(!policy.window_focused());
                assert!(!policy.movement && !policy.look && !policy.shortcuts);
            }
        }
    }

    // 普通游戏与键盘捕获共享窗口焦点事实，捕获状态进一步收紧输入权限。
    #[test]
    fn normal_game_and_keyboard_capture_share_the_same_focus_gate() {
        let policy = project(PrimaryInputFocus::Focused, None);
        assert!(policy.window_focused());
        assert!(policy.movement && policy.look && policy.shortcuts);
        let policy = project(
            PrimaryInputFocus::Focused,
            Some(UiInputCapture {
                game_view_visible: true,
                keyboard_captured: true,
                look_allowed: false,
            }),
        );
        assert!(policy.window_focused());
        assert!(!policy.movement && !policy.look && !policy.shortcuts);
    }

    // 工具悬停只关闭视角输入，移动与快捷键仍由游戏接收。
    #[test]
    fn merely_hovering_a_tool_does_not_take_keyboard_ownership() {
        let policy = project(
            PrimaryInputFocus::Focused,
            Some(UiInputCapture {
                game_view_visible: true,
                keyboard_captured: false,
                look_allowed: false,
            }),
        );
        assert!(policy.movement && policy.shortcuts);
        assert!(!policy.look);
    }

    // 游戏视图不可见时关闭移动与视角输入，未捕获的快捷键仍可用。
    #[test]
    fn an_invisible_game_view_cannot_receive_navigation() {
        let policy = project(
            PrimaryInputFocus::Focused,
            Some(UiInputCapture {
                game_view_visible: false,
                keyboard_captured: false,
                look_allowed: true,
            }),
        );
        assert!(!policy.movement && !policy.look);
        assert!(policy.shortcuts);
    }

    // 真实 devtools 工作区在 PreUpdate 写入的捕获状态与开关切换须在同一帧投影到 GameInputPolicy。
    #[cfg(feature = "devtools")]
    #[test]
    fn real_devtools_workspace_handoff_updates_game_input_policy_in_the_same_frame() {
        use bevy::{
            asset::AssetPlugin,
            ecs::schedule::{Schedules, SingleThreadedExecutor},
            image::ImagePlugin,
            input::{
                ButtonState, InputPlugin,
                keyboard::{Key, KeyboardInput},
            },
            window::{ExitCondition, WindowResolution},
        };

        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            InputPlugin,
            AssetPlugin::default(),
            ImagePlugin::default(),
            WindowPlugin {
                primary_window: Some(Window {
                    resolution: WindowResolution::new(1280, 720),
                    focused: true,
                    ..default()
                }),
                exit_condition: ExitCondition::DontExit,
                ..default()
            },
        ));
        app.init_asset::<bevy::shader::Shader>();
        install(&mut app);
        devtools::install_graphics(&mut app, true, true);
        for (_, schedule) in app.world_mut().resource_mut::<Schedules>().iter_mut() {
            schedule.set_executor(SingleThreadedExecutor::new());
        }
        let window = app
            .world_mut()
            .query_filtered::<Entity, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap();
        app.world_mut()
            .spawn((devtools::PrimaryGameCamera, Camera::default()));
        app.finish();
        app.cleanup();

        // 首帧工作区打开且指针不在游戏区：真实 UI 写入捕获并当帧拦住 look。
        app.update();
        let routing = app.world().resource::<UiInputRouting>().0;
        let policy = *app.world().resource::<GameInputPolicy>();
        assert!(
            routing.is_some_and(|capture| capture.game_view_visible && !capture.look_allowed),
            "打开工作区后真实 UI 应写入捕获声明：{routing:?}"
        );
        assert!(policy.window_focused());
        assert!(policy.movement && policy.shortcuts);
        assert!(!policy.look, "工作区打开当帧应阻止游戏视角转向");

        // Escape 关闭工作区：经正式 InputSystems 与 UI 在 PreUpdate 清除捕获并消费按键边沿，同帧恢复 look。
        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::Escape,
            logical_key: Key::Escape,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window,
        });
        app.update();
        assert!(app.world().resource::<UiInputRouting>().0.is_none());
        let policy = *app.world().resource::<GameInputPolicy>();
        assert!(policy.window_focused());
        assert!(policy.movement && policy.look && policy.shortcuts);
        assert!(
            !app.world()
                .resource::<ButtonInput<KeyCode>>()
                .just_pressed(KeyCode::Escape)
        );

        // F3 重新打开工作区：当帧再次写入捕获并立即拦住 look。
        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::Escape,
            logical_key: Key::Escape,
            state: ButtonState::Released,
            text: None,
            repeat: false,
            window,
        });
        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::F3,
            logical_key: Key::F3,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window,
        });
        app.update();
        assert!(app.world().resource::<UiInputRouting>().0.is_some());
        let policy = *app.world().resource::<GameInputPolicy>();
        assert!(policy.window_focused());
        assert!(policy.movement && policy.shortcuts);
        assert!(!policy.look, "F3 重新打开工作区当帧应重新阻止游戏视角转向");
    }
}
