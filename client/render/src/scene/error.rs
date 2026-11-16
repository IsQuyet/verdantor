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
    /// 场景放置不能由当前参考系表达。
    Space(SpaceError),
}

impl fmt::Display for SceneError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongDisplay => formatter.write_str("场景不属于这个显示实例，不能混用票号"),
            Self::Terrain { key, error } => {
                write!(formatter, "区域 {key:?} 的自然材质资源准备失败：{error}")
            }
            Self::Space(error) => write!(formatter, "场景参考系放置失败：{error}"),
        }
    }
}

impl std::error::Error for SceneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Terrain { error, .. } => Some(error),
            Self::Space(error) => Some(error),
            Self::WrongDisplay => None,
        }
    }
}

impl From<SpaceError> for SceneError {
    fn from(error: SpaceError) -> Self {
        Self::Space(error)
    }
}
