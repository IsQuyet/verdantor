//! 本进程的操作系统内存采样与可独立测试的线程生命周期。

mod memory;
#[cfg(all(feature = "sampling", not(windows)))]
mod unsupported;
#[cfg(all(feature = "sampling", windows))]
mod windows;
#[cfg(feature = "sampling")]
mod worker;

pub use memory::{GpuAdapterMemory, ProcessMemory};
#[cfg(feature = "sampling")]
pub use worker::{
    Measurement, MemorySampler, SampleError, SampleMode, ShutdownHandle, ShutdownStatus, Snapshot,
};
