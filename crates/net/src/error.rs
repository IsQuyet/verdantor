use std::fmt;

use world_state::StateError;

/// 清单不满足完整性模型，不能进入传输或装配。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestError {
    /// 同一结果不能在必要集合中出现两次。
    DuplicateChunk,
    /// 同一区域不能同时退出维护和提供更新结果。
    ConflictingMembership,
    /// 内容增量必须严格前进，范围交接不能后退。
    InvalidProgress,
    /// 基底与目标不属于同一世界运行。
    State(StateError),
}

impl fmt::Display for ManifestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateChunk => formatter.write_str("事务清单包含重复区域"),
            Self::InvalidProgress => formatter.write_str("事务目标不满足切点前进合同"),
            Self::ConflictingMembership => formatter.write_str("事务清单同时更新与退出同一区域"),
            Self::State(error) => write!(formatter, "事务清单来源错误：{error}"),
        }
    }
}

impl std::error::Error for ManifestError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::State(error) => Some(error),
            _ => None,
        }
    }
}

/// 非阻塞接收状态，不把空队列与断开混为一谈。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiveError {
    /// 当前没有可交付消息。
    Empty,
    /// 发送端退出且队列已经排空。
    Disconnected,
}

impl fmt::Display for ReceiveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Empty => "传输当前没有消息",
            Self::Disconnected => "传输已经断开",
        })
    }
}

impl std::error::Error for ReceiveError {}
