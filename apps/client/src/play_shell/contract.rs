use bevy::prelude::{Message, Resource};

use crate::edit_tool::EditTool;

/// 面板只发送操作意图；宿主流程拥有保存、重开和退出状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Message)]
pub(crate) enum MenuIntent {
    Resume,
    Help,
    Back,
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
    pub(crate) world: WorldKind,
    pub(crate) tool: EditTool,
    pub(crate) notice: Option<String>,
    pub(crate) save: SaveStatus,
}
