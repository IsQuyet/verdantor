//! 客户端确认副本的基础区域装配，不依赖服务端运行时或生成器。
//!
//! 一个实例管理一个完整订阅组。跨区域事务由清单定义共同采用的结果，
//! 未完成的组不能通过删除缺失项或提前安装单个区域来前进。

mod assembly;
mod error;
mod view;

pub use assembly::{AdoptOutcome, ReceiveOutcome, Replica, ReplicaLimits, ReplicaStats, SyncState};
pub use error::ReplicaError;
pub use view::{ConfirmedView, PreparedBatch};
