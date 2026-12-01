//! 两端共享的区域交接消息与非阻塞传输，不持有权威世界或客户端副本。
//!
//! 控制消息可靠有序，区域结果允许跨流乱序。传输接纳不代表副本已经采用。

mod audit;
mod cache;
mod error;
mod holding;
mod identity;
mod inventory;
mod limits;
mod local;
mod message;
mod transport;

pub use audit::{AuditEnd, AuditOutcome, AuditStop};
pub use cache::CacheEntry;
pub use error::{
    HoldingError, InterestApprovalError, InterestResponseError, ManifestError, MotionBatchError,
    ReceiveError,
};
pub use holding::{
    HOLDING_DIGEST_VERSION, HoldingBoundary, HoldingDigest, HoldingDigestBuilder, HoldingEntry,
};
pub use identity::{AuditId, BatchId, InterestVersion, SessionId, SubscriptionId};
pub use inventory::{HoldingInventory, HoldingInventoryBuilder};
pub use limits::{LocalLimits, QueueLimits, ReceiveLimits};
pub use local::{LocalClient, LocalServer, local_connection};
pub use message::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, EditAim, EditOutcome, EditRejectReason,
    InterestApproval, InterestCapacity, InterestOutcome, InterestRejection, InterestRequest,
    InterestResponse, MotionBatch, MotionInput, MotionPose, MotionProgress, MotionRejection,
    MotionResponse, MotionSnapshot, MotionStream, PickIntent, ServerControl,
};
pub use transport::{ClientTransport, PayloadSharing, SendRejected, ServerTransport};
