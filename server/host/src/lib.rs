//! 服务端装配与计算资源接入，领域计算不持有线程池或传输资源。

mod allocation;
mod audit;
mod cache;
mod config;
mod error;
mod generation;
mod lifecycle;
mod limits;
mod reconciliation;
mod runtime;
mod session;

#[cfg(test)]
mod tests;

pub use config::{ServerConfig, SessionLimits, TickBudget};
pub use error::{DisconnectReason, ServerFault, StartError};
pub use lifecycle::{ServerExit, ServerExitReason, ServerHandle, ServerShutdown, spawn_server};
pub use limits::{HostAuditLimits, HostCacheLimits, HostInterestLimits};
pub use session::{ConnectionReport, ServerConnection};

pub use generation::{
    GenerationEvent, GenerationExecutor, GenerationFault, GenerationShutdown, SubmitError,
};
