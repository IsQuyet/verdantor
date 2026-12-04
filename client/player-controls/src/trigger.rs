use bevy_input::{keyboard::KeyCode, mouse::MouseButton};
use serde::{Deserialize, Serialize};

/// 独立触发一个动作的物理键或鼠标按钮。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Trigger {
    /// 与键盘布局和当前输入文字无关的物理键。
    Key(KeyCode),
    /// 鼠标的单个按钮。
    Mouse(MouseButton),
}

impl Trigger {
    /// 为当前实际输入生成可见名称，区分左右修饰键及小键盘。
    #[must_use]
    pub fn label(self, cjk: bool) -> String {
        match self {
            Self::Key(key) => key_label(key),
            Self::Mouse(button) => mouse_label(button, cjk),
        }
    }
}

fn key_label(key: KeyCode) -> String {
    let special = match key {
        KeyCode::Escape => "Esc",
        KeyCode::ControlLeft => "Left Ctrl",
        KeyCode::ControlRight => "Right Ctrl",
        KeyCode::ShiftLeft => "Left Shift",
        KeyCode::ShiftRight => "Right Shift",
        KeyCode::AltLeft => "Left Alt",
        KeyCode::AltRight => "Right Alt",
        KeyCode::NumpadEnter => "Num Enter",
        _ => {
            let name = format!("{key:?}");
            return match name
                .strip_prefix("Key")
                .or_else(|| name.strip_prefix("Digit"))
            {
                Some(short) if short.len() == 1 => short.to_owned(),
                _ => name,
            };
        }
    };
    special.to_owned()
}

fn mouse_label(button: MouseButton, cjk: bool) -> String {
    let (chinese, english) = match button {
        MouseButton::Left => ("鼠标左键", "Left mouse"),
        MouseButton::Right => ("鼠标右键", "Right mouse"),
        MouseButton::Middle => ("鼠标中键", "Middle mouse"),
        MouseButton::Back => ("鼠标后退键", "Mouse back"),
        MouseButton::Forward => ("鼠标前进键", "Mouse forward"),
        MouseButton::Other(index) => {
            return if cjk {
                format!("鼠标键 {index}")
            } else {
                format!("Mouse {index}")
            };
        }
    };
    if cjk { chinese } else { english }.to_owned()
}
