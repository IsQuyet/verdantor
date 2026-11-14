//! 客户端确认副本的基础区域装配，不依赖服务端运行时或生成器。
//!
//! 每个 Replica 管理一个完整订阅组，ClientSession 负责连接与各组最新需求。
//! 跨区域事务由清单定义共同采用的结果，未完成的组不能删除缺失项或提前安装单个区域。

mod assembly;
mod connection;
mod driver;
mod error;
mod view;

pub use assembly::{AdoptOutcome, ReceiveOutcome, Replica, ReplicaLimits, ReplicaStats, SyncState};
pub use connection::{
    ClientError, ClientFault, ClientLimits, ClientSession, ConnectionStatus, GroupId,
};
pub use driver::{ClientSet, install_client};
pub use error::ReplicaError;
pub use view::{ConfirmedView, PreparedBatch};
