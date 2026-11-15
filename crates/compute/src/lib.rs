//! 有界 CPU 执行机制，不解释世界、区域、订阅或发布版本。
//!
//! 调用方注入共用 Rayon 线程池，在领域入口校验来源并消费回报。
//! 本层只拥有接纳凭证、私有工作缓冲和任务域生命周期。

#[cfg(not(panic = "unwind"))]
compile_error!("计算任务故障回报要求 panic = \"unwind\"");

mod buffer;
mod executor;
mod fault;
mod task;

pub use executor::{ComputeExecutor, ComputeShutdown};
pub use fault::panic_message;
pub use task::{ComputeTask, SubmitError, TaskEvent, TaskInput};
