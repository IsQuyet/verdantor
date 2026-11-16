use std::fmt;

use crate::AppearanceError;
use mesh::MeshError;
use space::ChunkKey;
use world_state::WorldRun;

/// 显示需求或计算不能继续可靠推进，不把失败显示当作空世界。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisplayError {
    /// 新目标数超出目录预算，保留原有需求。
    TargetLimit {
        /// 配置的目标上限。
        limit: usize,
    },
    /// 一次目标集合给同一 Chunk 指定了两个输入组，不能自行选择其中之一。
    DuplicateTarget {
        /// 重复目标。
        key: ChunkKey,
    },
    /// 已有观察切点不属于本次世界运行。
    WrongRun {
        /// 所有者绑定的运行。
        expected: WorldRun,
        /// 目标视图绑定的运行。
        actual: WorldRun,
    },
    /// 取快照票号耗尽，不能回绕后覆盖旧显示。
    TicketExhausted,
    /// 已绑定输入的曲面构建失败。
    Build {
        /// 失败目标。
        key: ChunkKey,
        /// 提取诊断。
        error: MeshError,
    },
    /// 冻结显示输入的材料分布构建失败。
    Appearance {
        /// 失败目标。
        key: ChunkKey,
        /// 材料诊断。
        error: AppearanceError,
    },
    /// 后台计算或任务域清理故障。
    Compute {
        /// 具体任务目标，任务域清理时为 None。
        key: Option<ChunkKey>,
        /// 计算诊断。
        message: String,
    },
    /// 完成结果与提交时的区域、运行或构建方式不一致。
    ResultSource {
        /// 原目标。
        key: ChunkKey,
    },
}
impl fmt::Display for DisplayError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TargetLimit { limit } => write!(formatter, "显示目标超过 {limit} 项预算"),
            Self::DuplicateTarget { key } => write!(formatter, "显示目标重复：{key:?}"),
            Self::WrongRun { expected, actual } => write!(
                formatter,
                "显示目标运行不符，期望 {expected:?}，实际 {actual:?}"
            ),
            Self::TicketExhausted => formatter.write_str("显示取快照票号耗尽"),
            Self::Build { key, error } => write!(formatter, "显示区域 {key:?} 构建失败：{error}"),
            Self::Appearance { key, error } => {
                write!(formatter, "显示区域 {key:?} 材料构建失败：{error}")
            }
            Self::Compute { key, message } => write!(formatter, "显示计算 {key:?} 失败：{message}"),
            Self::ResultSource { key } => write!(formatter, "显示结果不属于原目标：{key:?}"),
        }
    }
}
impl std::error::Error for DisplayError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Build { error, .. } => Some(error),
            Self::Appearance { error, .. } => Some(error),
            _ => None,
        }
    }
}
