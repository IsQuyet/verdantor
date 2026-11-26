//! 本进程操作系统内存的低频采样，不参与游戏状态与业务预算。

mod sampler;
#[cfg(not(windows))]
mod unsupported;
#[cfg(windows)]
mod windows;
mod worker;

#[cfg(test)]
mod tests;

pub use sampler::install;
pub use worker::{ShutdownHandle, ShutdownStatus};
