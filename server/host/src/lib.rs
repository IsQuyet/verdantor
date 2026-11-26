//! 服务端装配与计算资源接入，领域计算不持有线程池或传输资源。

mod config;
mod error;
mod generation;
mod lifecycle;
mod limits;
mod runtime;

pub use config::{ServerConfig, TickBudget};
pub use error::{ServerFault, StartError};
pub use generation::{
    GenerationEvent, GenerationExecutor, GenerationFault, GenerationShutdown, SubmitRejected,
};
pub use lifecycle::{ServerExit, ServerExitReason, ServerHandle, ServerShutdown, spawn_server};
pub use limits::{HostAuditLimits, HostCacheLimits};
// 过渡期重导出，待下游直接导入 `replication::*` 后移除。
pub use replication::{
    AcceptRejected, ConnectionEnd, ConnectionReceipt, DisconnectReason,
    InterestLimits as HostInterestLimits, ServerAcceptor, SessionLimits,
};
