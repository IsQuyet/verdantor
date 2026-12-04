use bevy::prelude::{Message, Resource};
use net::MotionRejection;

use crate::edit_tool::EditTool;

use super::control_settings::ControlIntent;

/// 面板只发送操作意图；世界流程拥有运动切换、保存、重开与退出状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Message)]
pub(crate) enum MenuIntent {
    Resume,
    Help,
    Settings,
    Control(ControlIntent),
    Back,
    SwitchMovement,
    Restart,
    ConfirmRestart,
    CancelRestart,
    Exit,
    RetrySave,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Panel {
    #[default]
    Closed,
    Menu,
    Help,
    Settings,
    ConfirmRestart,
    Status,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CaptureStatus {
    #[default]
    Awaiting,
    Grabbed,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MovementMode {
    Walking,
    #[default]
    FreeFlight,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MovementSwitchStatus {
    #[default]
    Unavailable,
    Ready(Option<MotionRejection>),
    Waiting,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorldKind {
    Persistent,
    #[default]
    Temporary,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SaveStatus {
    #[default]
    Healthy,
    Fault,
    AbandonArmed,
}

impl SaveStatus {
    pub(crate) const fn retry_available(self) -> bool {
        !matches!(self, Self::Healthy)
    }
}

/// 单个帧的玩家可读状态，面板不写回这些事实。
#[derive(Debug, Default, PartialEq, Eq, Resource)]
pub(crate) struct Overlay {
    pub(crate) panel: Panel,
    pub(crate) capture: CaptureStatus,
    pub(crate) movement: MovementMode,
    pub(crate) movement_switch: MovementSwitchStatus,
    pub(crate) world: WorldKind,
    pub(crate) tool: EditTool,
    pub(crate) notice: Option<String>,
    pub(crate) save: SaveStatus,
}
