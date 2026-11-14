//! 两端共享的区域交接消息与非阻塞传输，不持有权威世界或客户端副本。
//!
//! 控制消息可靠有序，区域结果允许跨流乱序。传输接纳不代表副本已经采用。

mod identity;
mod local;
mod message;
mod transport;

pub use identity::{BatchId, SessionId, SubscriptionId};
pub use local::{LocalClient, LocalLimits, LocalServer, QueueLimits, local_connection};
pub use message::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, ManifestError, ServerControl,
};
pub use transport::{ClientTransport, PayloadSharing, ReceiveError, SendError, ServerTransport};
