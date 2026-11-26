//! 标准渲染调度的逐帧诊断。GPU 数值是有明确边界的队列区间，不是 GPU busy。

mod bridge;
mod cpu;
mod decode;
mod gpu;
mod plugin;
#[cfg(test)]
mod tests;

pub(super) use plugin::install;
