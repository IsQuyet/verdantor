use std::fmt;

use space::{ChunkKey, SpaceError};

use crate::terrain::TerrainError;

/// 场景无法继续可靠提交资源，不用占位网格或默认外观替代失败。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneError {
    /// 票号只属于原显示所有者。
    WrongDisplay,
    /// 冻结显示结果的完整材质资产准备失败。
    Terrain {
        /// 输出归属。
        key: ChunkKey,
        /// 原诊断。
        error: TerrainError,
    },
    /// 后台打包无法可靠完成或交回已接纳的工作。
    Packing {
        /// 可定位到具体区块时保留其身份。
        key: Option<ChunkKey>,
        /// 工作域诊断。
        message: String,
    },
    /// 场景释放区块来源的后台回收未能完成。
    SourceRetirement {
        /// 后台回收诊断。
        message: String,
    },
    /// 场景放置不能由当前参考系表达。
    Space(SpaceError),
    /// 退役过程中渲染设备或卸载观测不可用。
    GpuReleaseUnavailable,
    /// 待确认卸载的资产已超出跟踪额度。
    GpuReleaseCapacity,
    /// 当前资源所有者正在等待另一次场景退役。
    GpuReleaseBusy,
}

impl fmt::Display for SceneError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongDisplay => formatter.write_str("场景不属于这个显示实例，不能混用票号"),
            Self::Terrain { key, error } => {
                write!(formatter, "区域 {key:?} 的自然材质资源准备失败：{error}")
            }
            Self::Packing { key, message } => {
                write!(formatter, "自然场景后台打包失败 {key:?}：{message}")
            }
            Self::SourceRetirement { message } => write!(formatter, "场景来源回收失败：{message}"),
            Self::Space(error) => write!(formatter, "场景参考系放置失败：{error}"),
            Self::GpuReleaseUnavailable => formatter.write_str("渲染设备或场景卸载观测不可用"),
            Self::GpuReleaseCapacity => formatter.write_str("GPU 待卸载资产超出跟踪额度"),
            Self::GpuReleaseBusy => formatter.write_str("已有场景正在等待 GPU 退役"),
        }
    }
}

impl std::error::Error for SceneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Terrain { error, .. } => Some(error),
            Self::Space(error) => Some(error),
            Self::WrongDisplay
            | Self::Packing { .. }
            | Self::SourceRetirement { .. }
            | Self::GpuReleaseUnavailable
            | Self::GpuReleaseCapacity
            | Self::GpuReleaseBusy => None,
        }
    }
}

impl From<SpaceError> for SceneError {
    fn from(error: SpaceError) -> Self {
        Self::Space(error)
    }
}
