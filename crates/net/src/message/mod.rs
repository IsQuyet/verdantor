//! 两端共享的控制消息、订阅需求与批次清单定义。

mod batch;
mod control;
mod interest;

pub use batch::{BatchChange, BatchManifest, ChunkResult};
pub use control::{ClientControl, ServerControl};
pub use interest::{
    InterestApproval, InterestCapacity, InterestOutcome, InterestRejection, InterestRequest,
    InterestResponse,
};
