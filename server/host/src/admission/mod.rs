//! 已建立端点的有界接纳、逐连接终态与责任槽位所有权。

mod gate;
mod receipt;

#[cfg(test)]
mod tests;

pub(crate) use gate::AdmissionGuard;
pub use gate::ServerAcceptor;
pub(crate) use receipt::{AcceptedConnection, ConnectionResponsibility};
pub use receipt::{ConnectionEnd, ConnectionReceipt};
