//! 将玩家视线选中的地形目标与工具动作解析成离散编辑。

mod action;
mod sight;

pub use action::Action;
pub use sight::{character_center, character_eye};
