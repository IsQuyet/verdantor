//! 客户端确认副本的基础区域装配，不依赖服务端运行时或生成器。
//!
//! 每个 Replica 管理一个完整订阅组，ClientSession 负责连接与各组最新需求。
//! 跨区域事务由清单定义共同采用的结果，未完成的组不能删除缺失项或提前安装单个区域。

mod assembly;
mod audit;
mod cache;
mod changes;
mod connection;
mod directory;
mod driver;
mod error;
mod facts;
mod identity;
mod limits;
mod presentation;
mod view;

pub use assembly::{AdoptOutcome, ExitPolicy, ReceiveOutcome, Replica, ReplicaStats, SyncState};
pub use cache::CachedChunks;
pub use changes::{ViewChangeScope, ViewChanges};
pub use connection::{ClientSession, ConnectionStatus, MotionQueueError, MotionReplay};
pub use driver::{ClientSet, install_client};
pub use error::{CacheError, ClientError, ClientFault, ReplicaError};
pub use identity::GroupId;
pub use limits::{ClientAuditLimits, ClientCacheLimits, ClientLimits, ReplicaLimits};
pub use presentation::{
    PredictedChange, PredictedSubmission, PredictionMiss, PresentationChanges, PresentationView,
};
pub use view::{ConfirmedView, PreparedBatch};
