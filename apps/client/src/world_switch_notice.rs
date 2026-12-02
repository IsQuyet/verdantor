//! 世界切换阶段向玩家显示的重开、退出与故障提示。

use std::borrow::Cow;

use crate::controls::Action;

pub(crate) fn confirmation(persistent: bool) -> Cow<'static, str> {
    let description = if persistent {
        "重新打开当前世界存档"
    } else {
        "重开将丢弃当前临时世界"
    };
    Cow::Owned(format!(
        "{description} — {} 确认 / {} 取消",
        Action::Confirm.hint(),
        Action::Menu.hint()
    ))
}

pub(crate) fn exit(status: &str) -> Cow<'static, str> {
    Cow::Owned(format!("{status} — {} 退出", Action::Menu.hint()))
}

pub(crate) fn failure(reason: &str) -> Cow<'_, str> {
    Cow::Owned(format!(
        "重开失败 — {} 退出 — {reason}",
        Action::Menu.hint()
    ))
}
