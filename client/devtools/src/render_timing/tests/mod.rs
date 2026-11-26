//! 真实渲染组件生命周期验收。设备用例显式 ignored，由主代理在离屏环境单独执行。

mod fixture;
#[cfg(windows)]
mod memory;
mod pipelined_report;
mod timestamps;
