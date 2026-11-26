//! 基于 `egui_dock` 的开发调试工作区 UI，仅在启用 `ui` 特性且以交互模式安装时运行。

mod host;
mod panels;
mod widgets;
mod workspace;

pub(crate) use host::install;
