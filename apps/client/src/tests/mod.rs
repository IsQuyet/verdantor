//! 客户端跨模块生命周期合同测试入口，仅装配主题模块。

mod headless;
mod lifecycle;
#[cfg(feature = "profiling")]
mod profiling;
mod support;
pub(crate) mod terrain;
mod waiting;
mod world_switch;
mod world_switch_gpu;
