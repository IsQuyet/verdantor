use std::fmt;

use content::{ContentId, ContentRuleError};
use space::{ChunkKey, SpaceError, WorldPos};
use voxel::{BrickPosition, ChunkIndex, ColumnKind};

/// 候选计算阶段因目标缺失、内容非法或放置规则冲突导致的拒绝原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditError {
    /// 操作号计数耗尽。
    CounterExhausted,
    /// 编辑范围或前置坐标违反空间约束。
    Space(SpaceError),
    /// 笔刷几何参数无效。
    InvalidShape,
    /// 笔刷扫描范围超出单命令体积预算。
    VolumeLimit,
    /// 读取目标或前置条件所在区域未驻留，不能将未知区域视作空气。
    NotResident(ChunkKey),
    /// 区域载荷绑定的内容身份与本次编辑上下文不一致。
    ContentMismatch {
        /// 本次编辑使用的内容身份。
        expected: ContentId,
        /// 区域快照实际绑定的内容身份。
        actual: ContentId,
    },
    /// 命令携带了当前内容快照中不存在的编号或空目标编号。
    InvalidContent(ContentRuleError),
    /// 放置命令的目标内容为空编号，放置只能增加非空内容。
    EmptyPlacement(ColumnKind),
    /// 放置目标的对应列已有内容，放置不会隐式覆盖同列原有体素。
    TargetOccupied {
        /// 冲突的世界坐标。
        pos: WorldPos,
        /// 已被占用的列。
        column: ColumnKind,
    },
    /// 放置后的三列组合违反内容共存规则。
    CoexistenceConflict {
        /// 冲突的世界坐标。
        pos: WorldPos,
        /// 具体的共存规则诊断。
        reason: ContentRuleError,
    },
    /// 命令声明的前置条件与当前世界状态不符。
    PreconditionFailed {
        /// 失配的世界坐标。
        pos: WorldPos,
    },
}

/// 编辑拒绝的领域类别，可用于只传递稳定的拒绝语义而省去内部诊断。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditErrorKind {
    /// 依赖区域不可查询。
    NotResident(ChunkKey),
    /// 使用了不一致的编译内容身份。
    ContentMismatch,
    /// 命令或目标内容无效。
    InvalidCommand,
    /// 放置目标的对应列已占用。
    TargetOccupied,
    /// 更新后的内容违反共存约束。
    CoexistenceConflict,
    /// 显式前置条件不满足。
    PreconditionFailed,
}

impl EditError {
    /// 返回拒绝的领域类别，保留对方定位必须的区域身份。
    #[must_use]
    pub const fn kind(&self) -> EditErrorKind {
        match *self {
            Self::NotResident(key) => EditErrorKind::NotResident(key),
            Self::ContentMismatch { .. } => EditErrorKind::ContentMismatch,
            Self::CounterExhausted
            | Self::Space(_)
            | Self::InvalidShape
            | Self::VolumeLimit
            | Self::InvalidContent(_)
            | Self::EmptyPlacement(_) => EditErrorKind::InvalidCommand,
            Self::TargetOccupied { .. } => EditErrorKind::TargetOccupied,
            Self::CoexistenceConflict { .. } => EditErrorKind::CoexistenceConflict,
            Self::PreconditionFailed { .. } => EditErrorKind::PreconditionFailed,
        }
    }
}

impl fmt::Display for EditError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CounterExhausted => formatter.write_str("编辑操作号计数耗尽"),
            Self::Space(error) => write!(formatter, "编辑空间不合法：{error}"),
            Self::InvalidShape => formatter.write_str("笔刷几何参数不合法"),
            Self::VolumeLimit => formatter.write_str("笔刷扫描范围超过体积预算"),
            Self::NotResident(key) => write!(formatter, "区域 {key:?} 未驻留"),
            Self::ContentMismatch { expected, actual } => {
                write!(
                    formatter,
                    "内容身份不匹配：期望 {expected:?}，实际 {actual:?}"
                )
            }
            Self::InvalidContent(reason) => write!(formatter, "编辑内容非法：{reason}"),
            Self::EmptyPlacement(column) => write!(formatter, "{column:?} 列不能放置空编号"),
            Self::TargetOccupied { pos, column } => {
                write!(formatter, "坐标 {pos:?} 的 {column:?} 列已被占用")
            }
            Self::CoexistenceConflict { pos, reason } => {
                write!(formatter, "坐标 {pos:?} 共存冲突：{reason}")
            }
            Self::PreconditionFailed { pos } => {
                write!(formatter, "坐标 {pos:?} 的前置条件失配")
            }
        }
    }
}

impl std::error::Error for EditError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidContent(reason) | Self::CoexistenceConflict { reason, .. } => Some(reason),
            Self::Space(reason) => Some(reason),
            _ => None,
        }
    }
}

/// 候选复核与写集合并阶段检测到的并发失配或校验失败。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevalidateError {
    /// 当前世界的内容解释身份已改变，旧候选失效。
    ContentChanged {
        /// 候选计算时的内容身份。
        expected: ContentId,
        /// 复核时世界的内容身份。
        actual: ContentId,
    },
    /// 候选依赖的区域在复核时已不再驻留。
    NotResident(ChunkKey),
    /// 读集或写集中的某个 Brick 在候选计算后已发生变化。
    BrickConflict {
        /// 冲突区域。
        key: ChunkKey,
        /// 冲突列。
        column: ColumnKind,
        /// 冲突的 Brick 槽位。
        brick: BrickPosition,
    },
    /// 将写集合并回当前区域后未通过内容校验。
    InvalidMergedChunk {
        /// 校验失败的区域。
        key: ChunkKey,
        /// 首个非法体素索引。
        index: ChunkIndex,
        /// 内容规则诊断。
        reason: ContentRuleError,
    },
}

impl fmt::Display for RevalidateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContentChanged { expected, actual } => {
                write!(
                    formatter,
                    "复核时内容身份已变化：期望 {expected:?}，实际 {actual:?}"
                )
            }
            Self::NotResident(key) => write!(formatter, "复核时区域 {key:?} 未驻留"),
            Self::BrickConflict { key, column, brick } => {
                write!(
                    formatter,
                    "区域 {key:?} 的 {column:?} 列槽位 {brick:?} 发生并发修改"
                )
            }
            Self::InvalidMergedChunk { key, index, reason } => {
                write!(
                    formatter,
                    "区域 {key:?} 合并后在 {index:?} 处校验失败：{reason}"
                )
            }
        }
    }
}

impl std::error::Error for RevalidateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidMergedChunk { reason, .. } => Some(reason),
            _ => None,
        }
    }
}
