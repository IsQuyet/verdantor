use std::fmt;

use space::ChunkKey;

use crate::GroupId;

/// 当前订阅不能继续可靠装配，旧确认状态仍然有效。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplicaError {
    /// 同一会话内订阅序号必须严格前进。
    SubscriptionReuse,
    /// 清单来源、顺序或快照边界不合法。
    InvalidManifest,
    /// 增量缺少精确匹配的前置观察切点。
    BaseMismatch,
    /// 区域的运行、内容解释或最近变化不适用于本批。
    SourceMismatch,
    /// 结果未在本批必要集合中声明。
    UnexpectedChunk {
        /// 未声明的区域。
        key: ChunkKey,
    },
    /// 同一身份对应不同元数据或逻辑载荷，不能作为重复处理。
    ConflictingResult {
        /// 冲突的区域。
        key: ChunkKey,
    },
    /// 更新载荷、历史或冻结目标身份校验失败，不是缺少本地基底。
    InvalidUpdate {
        /// 无效更新的区域。
        key: ChunkKey,
        /// 领域校验的具体原因。
        error: world_state::UpdateError,
    },
    /// 装配条目、字节或确认副本容量不足，须重新同步而不是部分采用。
    Capacity,
    /// 安装事实尚无有界待发容量，候选未采用且装配保持有效。
    FactCapacity,
    /// 等待完整结果或候选准备超过预算。
    TimedOut,
}

impl fmt::Display for ReplicaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SubscriptionReuse => formatter.write_str("订阅序号没有前进"),
            Self::InvalidManifest => formatter.write_str("订阅事务清单不适用"),
            Self::BaseMismatch => formatter.write_str("事务基底与当前装配链不符"),
            Self::SourceMismatch => formatter.write_str("区域结果的运行、内容或切点不符"),
            Self::UnexpectedChunk { key } => write!(formatter, "区域 {key:?} 不在必要集合中"),
            Self::ConflictingResult { key } => write!(formatter, "区域 {key:?} 的同身份结果冲突"),
            Self::InvalidUpdate { key, error } => {
                write!(formatter, "区域 {key:?} 更新无效：{error}")
            }
            Self::Capacity => formatter.write_str("确认副本或装配区容量不足"),
            Self::FactCapacity => formatter.write_str("安装事实暂时没有待发容量"),
            Self::TimedOut => formatter.write_str("订阅组装配超时"),
        }
    }
}

impl std::error::Error for ReplicaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidUpdate { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// 本地需求尚未接纳，现有连接与其他组不受影响。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientError {
    /// 已安装连接，不能覆盖状态或重复登记系统。
    AlreadyInstalled,
    /// 连接已经结束，须建立新的会话。
    ConnectionClosed,
    /// 滞回范围没有包含同空间加载范围。
    InvalidRetention,
    /// 新组会超过预算，已有组的最新需求仍可合并更新。
    GroupLimit,
    /// 当前组尚未建立或正在退役，不能报告其旧视图的持有事实。
    InactiveGroup,
    /// 待发实际事实预算不足，尚未改变持有状态。
    FactCapacity,
    /// 当前订阅正在冻结持有账，实际丢弃尚未发生。
    AuditFrozen,
    /// 审计中的旧订阅正在退役，新需求尚未接纳，调用方须稍后重试。
    AuditRetiring,
    /// 审计限额无法表示所需的有界元数据空间。
    AuditCapacity,
    /// 本会话的订阅序号耗尽。
    CounterExhausted,
    /// 局部订阅生命周期操作失败。
    Replica(ReplicaError),
}

impl fmt::Display for ClientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyInstalled => formatter.write_str("客户端 App 已安装连接"),
            Self::ConnectionClosed => formatter.write_str("客户端连接已经结束"),
            Self::InvalidRetention => formatter.write_str("滞回范围必须包含同空间加载范围"),
            Self::GroupLimit => formatter.write_str("客户端订阅组数超出预算"),
            Self::InactiveGroup => formatter.write_str("当前组没有可报告事实的有效确认生命周期"),
            Self::FactCapacity => formatter.write_str("客户端事实队列容量不足"),
            Self::AuditFrozen => formatter.write_str("当前订阅正在冻结持有账"),
            Self::AuditRetiring => formatter.write_str("旧审计订阅正在退役，请稍后重试需求"),
            Self::AuditCapacity => formatter.write_str("审计元数据预算无法容纳本轮状态"),
            Self::CounterExhausted => formatter.write_str("客户端订阅序号耗尽"),
            Self::Replica(error) => write!(formatter, "客户端订阅操作失败：{error}"),
        }
    }
}

impl std::error::Error for ClientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Replica(error) => Some(error),
            _ => None,
        }
    }
}

/// 连接不能继续可靠同步的明确原因，最后完整确认状态仍可读取。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientFault {
    /// 审计身份、状态、分页或有序屏障违反协议。
    AuditProtocol,
    /// 审计结束握手未能在固定期限内完成。
    AuditTimedOut,
    /// 单条控制消息超过传输上限。
    MessageTooLarge,
    /// 本会话订阅号耗尽，不能复用旧身份。
    CounterExhausted,
    /// 结果不满足来源或逻辑一致性合同。
    Replica {
        /// 失败的完整组。
        group: GroupId,
        /// 领域诊断。
        error: ReplicaError,
    },
    /// 同一组无法在预算内恢复，结束慢连接而不是无限重试。
    ResyncLimit {
        /// 连续失败的组。
        group: GroupId,
    },
}
