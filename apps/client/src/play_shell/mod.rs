//! 普通游戏的输入接管、菜单意图与 HUD 投影。

mod contract;
mod control_settings;
mod movement_view;
mod routing;
mod settings_view;
mod view;

#[cfg(test)]
pub(crate) use contract::{MenuIntent, MovementSwitchStatus, Overlay, Panel};
#[cfg(test)]
pub(crate) use control_settings::{ControlIntent, Slot, Target};
#[cfg(test)]
pub(crate) use routing::install_routing;
pub(crate) use routing::{PlayInput, install};
