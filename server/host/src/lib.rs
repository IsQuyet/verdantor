//! 服务端装配与计算资源接入，领域计算不持有线程池或传输资源。

#[cfg(not(panic = "unwind"))]
compile_error!("生成任务故障回报要求 panic = \"unwind\"");

mod config;
mod error;
mod generation;
mod lifecycle;
mod runtime;
mod session;

pub use config::{ServerConfig, SessionLimits, TickBudget};
pub use error::{DisconnectReason, ServerFault, StartError};
pub use lifecycle::{ServerExit, ServerExitReason, ServerHandle, ServerShutdown, spawn_server};
pub use session::{ConnectionReport, ServerConnection};

pub use generation::{
    GenerationEvent, GenerationExecutor, GenerationFault, GenerationShutdown, SubmitError,
};
