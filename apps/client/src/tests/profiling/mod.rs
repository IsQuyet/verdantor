//! 独立进程执行的真实流水剖析场景；全局 subscriber 仅由该进程入口安装。

mod cpu;
#[cfg(all(feature = "profiling", feature = "telemetry"))]
mod gpu;
mod walking;
mod walking_etw;
mod walking_start;
mod walking_taps;
