use std::fmt;

use mesh::MeshError;
use space::{ChunkKey, SpaceError};

/// 场景无法继续可靠提交资源，不用空网格或伪造变换代替失败。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SceneError {
    /// 票号仅在原显示所有者内有效，不能把另一个实例的票号混入同一场景。
    WrongDisplay,
    /// 自然形状适配失败。
    Build {
        /// 输出归属。
        key: ChunkKey,
        /// 原诊断。
        error: MeshError,
    },
    /// 场景放置不能由当前参考系表达。
    Space(SpaceError),
    /// 网格资源被其他所有者移除并复用了身份，不能覆盖无关资源。
    AssetConflict {
        /// 受影响区域。
        key: ChunkKey,
    },
    /// 顶点与索引计费溢出。
    SizeOverflow,
}
impl fmt::Display for SceneError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongDisplay => formatter.write_str("场景不属于这个显示实例，不能混用票号"),
            Self::Build { key, error } => {
                write!(formatter, "区域 {key:?} 的标准网格适配失败：{error}")
            }
            Self::Space(error) => write!(formatter, "场景参考系放置失败：{error}"),
            Self::AssetConflict { key } => {
                write!(formatter, "区域 {key:?} 的网格资源身份已被外部复用")
            }
            Self::SizeOverflow => formatter.write_str("标准网格载荷计费溢出"),
        }
    }
}
impl std::error::Error for SceneError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Build { error, .. } => Some(error),
            Self::Space(error) => Some(error),
            _ => None,
        }
    }
}
impl From<SpaceError> for SceneError {
    fn from(error: SpaceError) -> Self {
        Self::Space(error)
    }
}
