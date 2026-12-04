//! 世界切换阶段向玩家显示的重开、退出与故障提示。

use std::borrow::Cow;

use player_controls::{Action, Bindings};

pub(crate) fn confirmation(persistent: bool, bindings: &Bindings) -> Cow<'static, str> {
    let description = if persistent {
        "重新打开当前世界存档"
    } else {
        "重开将丢弃当前临时世界"
    };
    Cow::Owned(format!(
        "{description} — {} 确认 / {} 取消",
        bindings.hint(Action::Confirm, true),
        bindings.hint(Action::Menu, true)
    ))
}

pub(crate) fn exit(status: &str, bindings: &Bindings) -> Cow<'static, str> {
    Cow::Owned(format!(
        "{status} — {} 退出",
        bindings.hint(Action::Menu, true)
    ))
}

pub(crate) fn failure(reason: &str, bindings: &Bindings) -> Cow<'static, str> {
    Cow::Owned(format!(
        "重开失败 — {} 退出 — {reason}",
        bindings.hint(Action::Menu, true)
    ))
}
