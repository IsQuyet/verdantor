use bevy_input::{keyboard::KeyCode, mouse::MouseButton};
use serde::{Deserialize, Serialize};

use KeyCode::{
    ControlLeft, ControlRight, Digit1, Digit2, Enter, Escape, F8, F9, KeyA, KeyD, KeyS, KeyW,
    NumpadEnter, ShiftLeft, ShiftRight, Space,
};

use crate::Trigger;
use crate::Trigger::{Key, Mouse};

const WALK: u8 = 1;
const FLY: u8 = 2;
const PLAY: u8 = WALK | FLY;
const CONFIRMING: u8 = 4;
const MENU: u8 = 8;
const GLOBAL: u8 = PLAY | CONFIRMING | MENU;

macro_rules! actions {
    ($( $(#[$doc:meta])* $name:ident => ($zh:literal, $en:literal, $contexts:ident, $mouse:literal, [$($default:expr),+]), )+) => {
        /// 玩家可绑定的动作，其身份在用户配置中保持明确。
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[repr(usize)]
        #[serde(rename_all = "snake_case")]
        pub enum Action { $( $(#[$doc])* $name, )+ }

        impl Action {
            /// 按菜单显示顺序遍历全部动作。
            pub const ALL: &'static [Self] = &[$(Self::$name),+];

            const fn definition(self) -> Definition {
                match self {
                    $(Self::$name => Definition {
                        chinese: $zh, english: $en, contexts: $contexts,
                        mouse: $mouse, defaults: &[$($default),+],
                    },)+
                }
            }
        }
    };
}

actions! {
    /// 向相机或角色前方移动。
    Forward => ("前进", "Forward", PLAY, false, [Key(KeyW)]),
    /// 向后移动。
    Backward => ("后退", "Backward", PLAY, false, [Key(KeyS)]),
    /// 向左平移。
    StrafeLeft => ("左移", "Strafe left", PLAY, false, [Key(KeyA)]),
    /// 向右平移。
    StrafeRight => ("右移", "Strafe right", PLAY, false, [Key(KeyD)]),
    /// 行走时按下触发一次跳跃意图。
    Jump => ("跳跃", "Jump", WALK, false, [Key(Space)]),
    /// 自由飞行时升高相机。
    Ascend => ("上升", "Ascend", FLY, false, [Key(Space)]),
    /// 自由飞行时降低相机。
    Descend => ("下降", "Descend", FLY, false, [Key(ControlLeft), Key(ControlRight)]),
    /// 提高自由飞行速度。
    Boost => ("加速", "Boost", FLY, false, [Key(ShiftLeft), Key(ShiftRight)]),
    /// 对当前命中目标执行工具的攻击意图。
    Attack => ("攻击", "Attack", PLAY, true, [Mouse(MouseButton::Left)]),
    /// 对当前命中目标执行工具的使用意图。
    Use => ("使用", "Use", PLAY, true, [Mouse(MouseButton::Right)]),
    /// 选择单格工具。
    SelectCell => ("选择单格工具", "Select cell tool", PLAY, false, [Key(Digit1)]),
    /// 选择平滑刷。
    SelectSmooth => ("选择平滑工具", "Select smooth tool", PLAY, false, [Key(Digit2)]),
    /// 打开或返回游戏菜单，并用于现有取消与退出流程。
    Menu => ("菜单 / 返回", "Menu / Back", GLOBAL, false, [Key(Escape)]),
    /// 打开重开世界的确认界面。
    Restart => ("重开", "Restart", PLAY, false, [Key(F8)]),
    /// 确认当前重开提示。
    Confirm => ("确认", "Confirm", CONFIRMING, false, [Key(Enter), Key(NumpadEnter)]),
    /// 重新提交仍待持久化的原批编辑。
    RetrySave => ("重试保存", "Retry save", GLOBAL, false, [Key(F9)]),
}

struct Definition {
    chinese: &'static str,
    english: &'static str,
    contexts: u8,
    mouse: bool,
    defaults: &'static [Trigger],
}

impl Action {
    /// 在有中文字形或英文回退的界面中使用同一动作名称。
    #[must_use]
    pub const fn label(self, cjk: bool) -> &'static str {
        let definition = self.definition();
        if cjk {
            definition.chinese
        } else {
            definition.english
        }
    }

    /// 动作是否在相应运动方式的游戏场景中可用。
    #[must_use]
    pub const fn available_in_game(self, walking: bool) -> bool {
        self.definition().contexts & if walking { WALK } else { FLY } != 0
    }

    pub(crate) const fn defaults(self) -> &'static [Trigger] {
        self.definition().defaults
    }

    pub(crate) const fn coexists_with(self, other: Self) -> bool {
        self.definition().contexts & other.definition().contexts != 0
    }

    pub(crate) fn accepts(self, trigger: Trigger) -> bool {
        match trigger {
            Trigger::Key(KeyCode::F3 | KeyCode::Unidentified(_)) => false,
            Trigger::Key(KeyCode::Escape) => self == Self::Menu,
            Trigger::Key(_) => true,
            Trigger::Mouse(_) => self.definition().mouse,
        }
    }
}
