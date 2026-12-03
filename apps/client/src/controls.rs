use bevy::prelude::{ButtonInput, KeyCode, MouseButton};

use crate::edit_tool::ToolIntent;

/// 客户端操作意图；按键与说明从同一组绑定派生。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
    Forward,
    Backward,
    StrafeLeft,
    StrafeRight,
    Jump,
    Ascend,
    Descend,
    Boost,
    Tool(ToolIntent),
    SelectCell,
    SelectSmooth,
    Menu,
    Restart,
    Confirm,
    RetrySave,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Trigger {
    Key(KeyCode),
    Mouse(MouseButton),
}

impl Action {
    const fn triggers(self) -> &'static [Trigger] {
        use KeyCode::{
            ControlLeft, ControlRight, Digit1, Digit2, Enter, Escape, F8, F9, KeyA, KeyD, KeyS,
            KeyW, NumpadEnter, ShiftLeft, ShiftRight, Space,
        };
        use Trigger::{Key, Mouse};

        match self {
            Self::Forward => &[Key(KeyW)],
            Self::Backward => &[Key(KeyS)],
            Self::StrafeLeft => &[Key(KeyA)],
            Self::StrafeRight => &[Key(KeyD)],
            Self::Jump | Self::Ascend => &[Key(Space)],
            Self::Descend => &[Key(ControlLeft), Key(ControlRight)],
            Self::Boost => &[Key(ShiftLeft), Key(ShiftRight)],
            Self::Tool(ToolIntent::Attack) => &[Mouse(MouseButton::Left)],
            Self::Tool(ToolIntent::Use) => &[Mouse(MouseButton::Right)],
            Self::SelectCell => &[Key(Digit1)],
            Self::SelectSmooth => &[Key(Digit2)],
            Self::Menu => &[Key(Escape)],
            Self::Restart => &[Key(F8)],
            Self::Confirm => &[Key(Enter), Key(NumpadEnter)],
            Self::RetrySave => &[Key(F9)],
        }
    }

    pub(crate) fn any_key(self, mut accepts: impl FnMut(KeyCode) -> bool) -> bool {
        self.triggers().iter().any(|binding| match *binding {
            Trigger::Key(key) => accepts(key),
            Trigger::Mouse(_) => false,
        })
    }

    #[cfg(test)]
    pub(crate) fn primary_key(self) -> Option<KeyCode> {
        self.triggers().iter().find_map(|binding| match *binding {
            Trigger::Key(key) => Some(key),
            Trigger::Mouse(_) => None,
        })
    }

    pub(crate) fn held(self, keys: &ButtonInput<KeyCode>) -> bool {
        self.any_key(|key| keys.pressed(key))
    }

    pub(crate) fn key_pressed(self, keys: &ButtonInput<KeyCode>) -> bool {
        self.any_key(|key| keys.just_pressed(key))
    }

    pub(crate) fn mouse_pressed(self, buttons: &ButtonInput<MouseButton>) -> bool {
        self.triggers().iter().any(|binding| match *binding {
            Trigger::Mouse(button) => buttons.just_pressed(button),
            Trigger::Key(_) => false,
        })
    }

    pub(crate) fn clear_key_press(self, keys: &mut ButtonInput<KeyCode>) {
        for binding in self.triggers() {
            if let Trigger::Key(key) = *binding {
                keys.clear_just_pressed(key);
            }
        }
    }

    pub(crate) fn hint(self) -> &'static str {
        match self.triggers()[0] {
            Trigger::Key(key) => match key {
                KeyCode::KeyW => "W",
                KeyCode::KeyA => "A",
                KeyCode::KeyS => "S",
                KeyCode::KeyD => "D",
                KeyCode::Space => "Space",
                KeyCode::ControlLeft | KeyCode::ControlRight => "Ctrl",
                KeyCode::ShiftLeft | KeyCode::ShiftRight => "Shift",
                KeyCode::Digit1 => "1",
                KeyCode::Digit2 => "2",
                KeyCode::Escape => "Esc",
                KeyCode::Enter | KeyCode::NumpadEnter => "Enter",
                KeyCode::F8 => "F8",
                KeyCode::F9 => "F9",
                _ => "按键",
            },
            Trigger::Mouse(button) => match button {
                MouseButton::Left => "鼠标左键",
                MouseButton::Right => "鼠标右键",
                MouseButton::Middle => "鼠标中键",
                _ => "鼠标键",
            },
        }
    }
}
