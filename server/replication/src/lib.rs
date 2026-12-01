//! Verdantor 的服务端逐连接同步、对账、缓存报价与持有账审计。

mod admission;
mod allocation;
mod audit;
mod cache;
mod error;
mod identity;
mod limits;
mod reconciliation;
mod session;
mod sessions;

#[cfg(test)]
mod tests;

pub use admission::{
    AdmissionControl, AdmissionGuard, ConnectionEnd, ConnectionReceipt, ServerAcceptor,
};
pub use error::{AcceptRejected, AdmissionError, ConfigError, DisconnectReason};
pub use limits::{AuditLimits, CacheLimits, InterestLimits, SessionLimits};
pub use session::{EditDispatch, EditTicket, MotionWork, PickDispatch, map_edit_publish_error};
pub use sessions::ServerSessions;
