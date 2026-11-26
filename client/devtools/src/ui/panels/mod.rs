//! 开发工作区各遥测面板实现。

mod memory;
mod performance;
mod streaming;

pub(super) use memory::{cpu_memory_panel, gpu_memory_panel};
pub(super) use performance::performance_panel;
pub(super) use streaming::streaming_panel;
