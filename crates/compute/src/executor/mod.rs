//! 有界任务域状态、提交接收、工作线程执行与有序关闭。

mod domain;
mod shutdown;
mod state;
mod worker;

pub use domain::ComputeExecutor;
pub use shutdown::ComputeShutdown;
pub(crate) use state::State;
