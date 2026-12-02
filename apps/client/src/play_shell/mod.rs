//! 普通游戏的输入接管、菜单意图与 HUD 投影。

mod contract;
mod routing;
mod view;

pub(crate) use routing::{PlayInput, install};
