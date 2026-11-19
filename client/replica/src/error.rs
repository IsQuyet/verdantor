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
    /// 装配条目、字节或确认副本容量不足，须重新同步而不是部分采用。
    Capacity,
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
            Self::Capacity => formatter.write_str("确认副本或装配区容量不足"),
            Self::TimedOut => formatter.write_str("订阅组装配超时"),
        }
    }
}

impl std::error::Error for ReplicaError {}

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
