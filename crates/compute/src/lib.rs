//! 有界 CPU 执行机制，不解释世界、区域、订阅或发布版本。
//!
//! 调用方注入共用 Rayon 线程池，在领域入口校验来源并消费回报。
//! 本层只拥有接纳凭证、私有工作缓冲和任务域生命周期。
//!
//! `profiling` 捕获提交方当前的 tracing dispatcher 与来源 span，在线程内重新进入来源，
//! 通过私有诊断 span ID 关联排队、执行与消费。排队和回报等待使用单调时钟的毫秒差；
//! 回报时刻紧邻无需等待容量的发送操作。回调正常返回只表示执行机制完成，领域返回值由调用方解释。
//! 默认构建裁掉这些观测；本 crate 始终由调用方安装 subscriber。

#[cfg(not(panic = "unwind"))]
compile_error!("计算任务故障回报要求 panic = \"unwind\"");

mod buffer;
mod executor;
mod fault;
#[cfg(feature = "profiling")]
mod profiling;
mod task;

pub use executor::{ComputeExecutor, ComputeShutdown};
pub use fault::panic_message;
pub use task::{ComputeTask, SubmitRejected, TaskEvent, TaskInput};
