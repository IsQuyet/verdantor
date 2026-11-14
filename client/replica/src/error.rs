use std::fmt;

use space::ChunkKey;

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
