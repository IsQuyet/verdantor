//! 共用执行器的容量、资源隔离、故障传播与关闭合同。

mod executor;
mod failures;
#[cfg(feature = "profiling")]
mod profiling;
mod support;
