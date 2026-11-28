use std::{convert::Infallible, fmt};

use content::ContentRuleError;
use edit::{EditError, RevalidateError};
use space::{ChunkKey, SpaceError, SpaceId};
use voxel::ChunkIndex;
use world_state::StateError;

/// 驻留请求、生成结果或容量接纳失败，不把失败转换为空区域。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidencyError {
    /// 卸载滞回范围没有完整覆盖加载范围，或两者不在同一空间。
    InvalidRetention,
    /// 请求的空间不在本次运行已登记的空间清单内。
    UnknownSpace(SpaceId),
    /// 所有兴趣的请求工作总数超过配置预算，重复请求也计入工作量。
    InterestBudget {
        /// 配置的最大工作项数。
        limit: usize,
    },
    /// 加载并集、滞回保护驻留与当前加载器无法恢复驻留的去重并集超过驻留数预算。
    ///
    /// 兴趣替换和发布均在修改任何事实前拒绝；可恢复基线的实际退休继续按预算推进。
    ResidencyBudget {
        /// 配置的最大驻留 Chunk 数。
        limit: usize,
    },
    /// 受检空间运算失败。
    Space(SpaceError),
    /// 世界运行或耐久来源不匹配。
    State(StateError),
    /// 存储确认的前缀越过当前完整发布切点。
    FutureWatermark,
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
    /// 外部只读存储恢复该 Chunk 失败，不以生成基线悄悄掩盖。
    Load {
        /// 失败的 Chunk。
        key: ChunkKey,
        /// 具体恢复失败诊断。
        message: String,
    },
    /// 发布批次重复声明同一个写目标。
    DuplicateUpdate {
        /// 重复的区域。
        key: ChunkKey,
    },
    /// 发布目标当前未驻留，不能将未知区域当作生成基线。
    NotResident {
        /// 缺失的区域。
        key: ChunkKey,
    },
    /// 发布目标已经不再是计算最终载荷时读取的状态。
    PublicationConflict {
        /// 前置状态失配的区域。
        key: ChunkKey,
    },
    /// 权威交互几何准备失败。
    Geometry {
        /// 几何归属区块。
        key: ChunkKey,
        /// 提取或计费诊断。
        error: mesh::MeshError,
    },
    /// 单次几何更新超过归属区块数或载荷预算。
    GeometryBudget,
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

impl ResidencyError {
    /// 是否因驻留或交互几何容量不足而拒绝编辑。
    #[must_use]
    pub const fn is_edit_capacity(&self) -> bool {
        matches!(
            self,
            Self::ResidencyBudget { .. }
                | Self::GeometryBudget
                | Self::Geometry {
                    error: mesh::MeshError::OutputBytes { .. },
                    ..
                }
                | Self::ResidentLimit { .. }
                | Self::PayloadLimit { .. }
        )
    }
}

impl fmt::Display for ResidencyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRetention => formatter.write_str("滞回范围必须完整包含同空间的加载范围"),
            Self::UnknownSpace(space) => write!(formatter, "空间 {space:?} 未在本次运行中登记"),
            Self::InterestBudget { limit } => {
                write!(formatter, "兴趣请求工作量超过 {limit} 项预算")
            }
            Self::ResidencyBudget { limit } => {
                write!(
                    formatter,
                    "必须保留或加载的 Chunk 并集超过 {limit} 项驻留预算"
                )
            }
            Self::Space(error) => write!(formatter, "驻留空间计算失败：{error}"),
            Self::State(error) => write!(formatter, "驻留来源不匹配：{error}"),
            Self::FutureWatermark => formatter.write_str("存储确认前缀越过完整发布切点"),
            Self::TicketExhausted => formatter.write_str("生成任务编号已耗尽"),
            Self::SourceMismatch { key } => write!(formatter, "Chunk {key:?} 的生成来源不匹配"),
            Self::Generation { key, index, error } => {
                write!(formatter, "Chunk {key:?} 的格 {index:?} 生成失败：{error}")
            }
            Self::Load { key, message } => {
                write!(formatter, "Chunk {key:?} 恢复加载失败：{message}")
            }
            Self::DuplicateUpdate { key } => write!(formatter, "发布批次重复包含 {key:?}"),
            Self::NotResident { key } => write!(formatter, "发布目标 {key:?} 未驻留"),
            Self::PublicationConflict { key } => {
                write!(formatter, "发布目标 {key:?} 的前置状态已变化")
            }
            Self::Geometry { key, error } => {
                write!(formatter, "Chunk {key:?} 的交互几何准备失败：{error}")
            }
            Self::GeometryBudget => formatter.write_str("交互几何批次超出归属区块或载荷预算"),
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
            Self::Geometry { error, .. } => Some(error),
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

/// 编辑候选计算、并发复核、驻留预算或下游容量预留失败。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditPublishError<R = Infallible> {
    /// 同步编辑命令校验或放置规则失败。
    Evaluation(EditError),
    /// 候选读集或写集在发布屏障复核时失配。
    Revalidate(RevalidateError),
    /// 驻留容量、载荷字节或发布前置条件失败。
    Residency(ResidencyError),
    /// 下游存储或交付通道拒绝预留本次提交容量。
    Reservation(R),
}

impl<R: fmt::Display> fmt::Display for EditPublishError<R> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Evaluation(error) => write!(formatter, "编辑计算失败：{error}"),
            Self::Revalidate(error) => write!(formatter, "编辑候选复核失败：{error}"),
            Self::Residency(error) => write!(formatter, "权威世界发布失败：{error}"),
            Self::Reservation(error) => write!(formatter, "下游容量预留被拒绝：{error}"),
        }
    }
}

impl<R: std::error::Error + 'static> std::error::Error for EditPublishError<R> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Evaluation(error) => Some(error),
            Self::Revalidate(error) => Some(error),
            Self::Residency(error) => Some(error),
            Self::Reservation(error) => Some(error),
        }
    }
}

impl<R> From<EditError> for EditPublishError<R> {
    fn from(error: EditError) -> Self {
        Self::Evaluation(error)
    }
}

impl<R> From<RevalidateError> for EditPublishError<R> {
    fn from(error: RevalidateError) -> Self {
        Self::Revalidate(error)
    }
}

impl<R> From<ResidencyError> for EditPublishError<R> {
    fn from(error: ResidencyError) -> Self {
        Self::Residency(error)
    }
}
