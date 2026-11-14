use std::fmt;

use content::ContentRuleError;
use space::{ChunkKey, SpaceError};
use voxel::ChunkIndex;
use world_state::StateError;

/// 驻留请求、生成结果或容量接纳失败，不把失败转换为空区域。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidencyError {
    /// 卸载滞回范围没有完整覆盖加载范围，或两者不在同一空间。
    InvalidRetention,
    /// 所有兴趣的请求工作总数超过配置预算，重复请求也计入工作量。
    InterestBudget {
        /// 配置的最大工作项数。
        limit: usize,
    },
    /// 受检空间运算失败。
    Space(SpaceError),
    /// 世界运行或耐久来源不匹配。
    State(StateError),
    /// 本次实例的任务编号已耗尽，拒绝回绕或部分派发。
    TicketExhausted,
    /// 生成结果使用了不匹配的输入或内容解释上下文。
    SourceMismatch {
        /// 结果对应的 Chunk。
        key: ChunkKey,
    },
    /// 生成器产物不满足关联内容规则。
    Generation {
        /// 失败的 Chunk。
        key: ChunkKey,
        /// 不合法的局部格。
        index: ChunkIndex,
        /// 内容诊断。
        error: ContentRuleError,
    },
    /// 已达到驻留 Chunk 数量上限。
    ResidentLimit {
        /// 本次未被安装的 Chunk。
        key: ChunkKey,
    },
    /// 驻留载荷字节预算不足。
    PayloadLimit {
        /// 本次未被安装的 Chunk。
        key: ChunkKey,
        /// 该快照按可达内存计费的字节数。
        required: usize,
        /// 当前剩余的预算字节数。
        remaining: usize,
    },
}

impl fmt::Display for ResidencyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRetention => formatter.write_str("滞回范围必须完整包含同空间的加载范围"),
            Self::InterestBudget { limit } => {
                write!(formatter, "兴趣请求工作量超过 {limit} 项预算")
            }
            Self::Space(error) => write!(formatter, "驻留空间计算失败：{error}"),
            Self::State(error) => write!(formatter, "驻留来源不匹配：{error}"),
            Self::TicketExhausted => formatter.write_str("生成任务编号已耗尽"),
            Self::SourceMismatch { key } => write!(formatter, "Chunk {key:?} 的生成来源不匹配"),
            Self::Generation { key, index, error } => {
                write!(formatter, "Chunk {key:?} 的格 {index:?} 生成失败：{error}")
            }
            Self::ResidentLimit { key } => write!(formatter, "驻留数量预算不足，未安装 {key:?}"),
            Self::PayloadLimit {
                key,
                required,
                remaining,
            } => write!(
                formatter,
                "未安装 {key:?}：需要 {required} B，剩余 {remaining} B"
            ),
        }
    }
}
impl std::error::Error for ResidencyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Space(error) => Some(error),
            Self::State(error) => Some(error),
            Self::Generation { error, .. } => Some(error),
            _ => None,
        }
    }
}
impl From<StateError> for ResidencyError {
    fn from(error: StateError) -> Self {
        Self::State(error)
    }
}

impl From<SpaceError> for ResidencyError {
    fn from(error: SpaceError) -> Self {
        Self::Space(error)
    }
}
