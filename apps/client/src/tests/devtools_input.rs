use bevy::{
    asset::AssetPlugin,
    ecs::schedule::{Schedules, SingleThreadedExecutor},
    image::ImagePlugin,
    input::{
        ButtonState, InputPlugin,
        keyboard::{Key, KeyboardInput},
    },
    prelude::*,
    window::{ExitCondition, PrimaryWindow, WindowResolution},
};
use devtools::UiInputRouting;

use crate::input::{self, GameInputPolicy};

// 真实 devtools 工作区在 PreUpdate 写入的捕获状态与开关切换须在同一帧投影到 GameInputPolicy。
#[test]
fn real_devtools_workspace_handoff_updates_game_input_policy_in_the_same_frame() {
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
    input::install(&mut app);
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
