//! 玩家菜单的运动切换入口与菜单、HUD 共用的确认反馈。

use bevy::prelude::MessageWriter;
use bevy_egui::egui;
use net::MotionRejection;

use super::{
    contract::{MenuIntent, MovementMode, MovementSwitchStatus, Overlay},
    view::label,
};

pub(super) fn switch_button(
    ui: &mut egui::Ui,
    overlay: &Overlay,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    let text = match overlay.movement {
        MovementMode::Walking => label(cjk, "切换为自由飞行", "Switch to free flight"),
        MovementMode::FreeFlight => label(cjk, "切换为行走", "Switch to walking"),
    };
    let enabled = matches!(overlay.movement_switch, MovementSwitchStatus::Ready(_));
    if ui
        .add_enabled(
            enabled,
            egui::Button::new(text).min_size(egui::vec2(ui.available_width(), 38.0)),
        )
        .clicked()
    {
        intents.write(MenuIntent::SwitchMovement);
    }
}

pub(super) fn notice(status: MovementSwitchStatus, cjk: bool) -> Option<&'static str> {
    match status {
        MovementSwitchStatus::Waiting => Some(label(
            cjk,
            "等待宿主确认运动方式",
            "Waiting for the host to confirm",
        )),
        MovementSwitchStatus::Ready(Some(reason)) => Some(landing_notice(reason, cjk)),
        MovementSwitchStatus::Ready(None) | MovementSwitchStatus::Unavailable => None,
    }
}

fn landing_notice(reason: MotionRejection, cjk: bool) -> &'static str {
    match reason {
        MotionRejection::Disabled => label(
            cjk,
            "当前世界未启用行走",
            "Walking is unavailable in this world",
        ),
        MotionRejection::OutsideInterest | MotionRejection::Blocked | MotionRejection::Capacity => {
            label(
                cjk,
                "当前位置的地形暂时无法安全落脚，仍在飞行",
                "The terrain here is unavailable for landing; still flying",
            )
        }
        MotionRejection::NoSafeSpawn => label(
            cjk,
            "附近没有安全落脚点，仍在飞行",
            "No safe landing spot nearby; still flying",
        ),
    }
}
