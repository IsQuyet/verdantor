use std::fmt;

use content::ContentRuleError;
use voxel::{ChunkIndex, ColumnKind, PatchApplyError};

/// 世界来源、版本关系或区域元数据不符合合同。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateError {
    /// 两个标记属于不同世界或启动世代，不能比较提交顺序。
    RunMismatch,
    /// 提交或启动世代计数已耗尽，不允许回绕。
    CounterExhausted,
    /// 列内容的来源提交晚于该区域最近持久变化。
    ColumnFromFuture,
    /// 已确认的耐久前缀不能在同一次运行中后退。
    WatermarkRegression,
    /// 派生输入不是由同一份不可变内容表解释。
    ContentMismatch,
    /// 同次读取混入了同一区域的不同生成来源或不一致的 Brick 冻结来源。
    SourceConflict,
    /// Brick 的最后变化记录不能被相同或更早的提交覆盖。
    BrickChangeRegression,
    /// Brick 的变化提交晚于所属区域最近变化。
    BrickFromFuture,
}

impl fmt::Display for StateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::RunMismatch => "标记属于不同的世界运行",
            Self::CounterExhausted => "世界版本计数已耗尽",
            Self::ColumnFromFuture => "列内容来源晚于区域最近持久变化",
            Self::WatermarkRegression => "耐久水位不能在同一次运行中后退",
            Self::ContentMismatch => "派生输入的内容解释上下文不一致",
            Self::SourceConflict => "同次计算读取了冲突的区域 Brick 来源",
            Self::BrickChangeRegression => "Brick 变化提交必须严格前进",
            Self::BrickFromFuture => "Brick 变化晚于区域最近变化",
        })
    }
}

impl std::error::Error for StateError {}

/// 区域更新的来源、观察关系、历史或逻辑载荷不符合合同。
///
/// 缺少精确基底是可修复的解析结果，由 [`crate::UpdateResolution::MissingBase`]
/// 表达，不与非法更新混为一类。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateError {
    /// 区域元数据或运行关系不符合共享状态规则。
    State(StateError),
    /// 声明观察切点早于该快照的最近变化，不能证明已经观察到该快照。
    ObservationBeforeChange,
    /// 只有完整更新可以重新按另一个基底提取补丁。
    ExpectedFull,
    /// 补丁选择范围与目标在声明观察切点之后的 Brick 历史不一致。
    MasksMismatch,
    /// 基底或缓存与目标不满足相应更新路径要求的定位、来源或内容解释关系。
    SourceMismatch,
    /// 目标区域的最近变化后退，或同一变化位置出现不同事实。
    ChangeConflict,
    /// 目标追改了基底已经观察到的某个 Brick 历史。
    HistoryConflict {
        /// 历史发生冲突的列。
        column: ColumnKind,
        /// 历史发生冲突的空间 Brick。
        position: voxel::BrickPosition,
    },
    /// 相同列来源标记对应了不同的逻辑载荷。
    ColumnConflict {
        /// 发生载荷冲突的列。
        column: ColumnKind,
    },
    /// 重建采样不符合目标内容解释上下文。
    InvalidContent {
        /// 第一个非法采样的位置。
        index: ChunkIndex,
        /// 内容规则诊断。
        source: ContentRuleError,
    },
    /// 重建逻辑载荷与声明的内容身份不一致。
    ContentMismatch,
    /// 目标元数据与重建版本不符合声明的版本身份。
    RevisionMismatch,
    /// 受检重建的费用无法表示或超过本阶段许可。
    Rebuild(PatchApplyError),
}

impl From<StateError> for UpdateError {
    fn from(error: StateError) -> Self {
        Self::State(error)
    }
}

impl From<PatchApplyError> for UpdateError {
    fn from(error: PatchApplyError) -> Self {
        Self::Rebuild(error)
    }
}

impl fmt::Display for UpdateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(error) => error.fmt(formatter),
            Self::ObservationBeforeChange => formatter.write_str("观察切点早于区域最近变化"),
            Self::ExpectedFull => formatter.write_str("只有完整更新可以提取新的基底补丁"),
            Self::MasksMismatch => formatter.write_str("补丁掩码与目标 Brick 历史不一致"),
            Self::SourceMismatch => {
                formatter.write_str("区域输入与目标的来源或内容解释上下文不一致")
            }
            Self::ChangeConflict => formatter.write_str("目标最近变化后退或对应了冲突事实"),
            Self::HistoryConflict { column, position } => {
                write!(formatter, "目标追改已观察历史：{column:?} {position:?}")
            }
            Self::ColumnConflict { column } => {
                write!(formatter, "相同列来源对应不同载荷：{column:?}")
            }
            Self::InvalidContent { index, source } => {
                write!(formatter, "区域更新包含非法采样 {index:?}：{source}")
            }
            Self::ContentMismatch => formatter.write_str("重建载荷与目标内容身份不一致"),
            Self::RevisionMismatch => formatter.write_str("重建事实与目标版本身份不一致"),
            Self::Rebuild(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for UpdateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::State(error) => Some(error),
            Self::InvalidContent { source, .. } => Some(source),
            Self::Rebuild(error) => Some(error),
            _ => None,
        }
    }
}
