//! 将 OS 内存采样安装到 Bevy 并投影到诊断模型。

mod sampler;

#[cfg(test)]
mod tests;

pub use sampler::install;
pub use system_memory::{ShutdownHandle, ShutdownStatus};
