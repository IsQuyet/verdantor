//! 服务端装配与计算资源接入，领域计算不持有线程池或传输资源。

mod admission;
mod allocation;
mod audit;
mod cache;
mod config;
mod error;
mod generation;
mod identity;
mod lifecycle;
mod limits;
mod reconciliation;
mod runtime;
mod session;

#[cfg(test)]
mod tests;

pub use admission::{ConnectionEnd, ConnectionReceipt, ServerAcceptor};
pub use config::{ServerConfig, SessionLimits, TickBudget};
pub use error::{AcceptRejected, DisconnectReason, ServerFault, StartError};
pub use lifecycle::{ServerExit, ServerExitReason, ServerHandle, ServerShutdown, spawn_server};
pub use limits::{HostAuditLimits, HostCacheLimits, HostInterestLimits};

pub use generation::{
    GenerationEvent, GenerationExecutor, GenerationFault, GenerationShutdown, SubmitRejected,
};
