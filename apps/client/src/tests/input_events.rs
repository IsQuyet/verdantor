//! 驱动客户端真实输入调度的键盘和鼠标消息夹具。

use bevy::{
    input::{
        ButtonState,
        keyboard::{Key, KeyboardInput},
        mouse::MouseButtonInput,
    },
    prelude::*,
    window::PrimaryWindow,
};

fn window(app: &mut App) -> Entity {
    app.world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(app.world())
        .unwrap()
}

pub(super) fn tap(app: &mut App, key_code: KeyCode, logical_key: Key) {
    let window = window(app);
    app.world_mut().write_message(KeyboardInput {
        key_code,
        logical_key: logical_key.clone(),
        state: ButtonState::Pressed,
        text: None,
        repeat: false,
        window,
    });
    app.update();
    app.world_mut().write_message(KeyboardInput {
        key_code,
        logical_key,
        state: ButtonState::Released,
        text: None,
        repeat: false,
        window,
    });
}

fn press_mouse(app: &mut App, button: MouseButton) {
    let window = window(app);
    app.world_mut().write_message(MouseButtonInput {
        button,
        state: ButtonState::Pressed,
        window,
    });
    app.update();
    app.world_mut().write_message(MouseButtonInput {
        button,
        state: ButtonState::Released,
        window,
    });
}

pub(super) fn press_left(app: &mut App) {
    press_mouse(app, MouseButton::Left);
}

pub(super) fn press_right(app: &mut App) {
    press_mouse(app, MouseButton::Right);
}
