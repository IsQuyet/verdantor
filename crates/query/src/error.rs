use space::{ChunkKey, SpaceError};

/// 地形查询准备或执行失败；失败不产生可通行结论。
#[derive(Debug, thiserror::Error)]
pub enum QueryError {
    /// 范围、位移或形状参数无法构成有限的查询。
    #[error("无效的地形查询参数")]
    InvalidInput,
    /// 单次查询的保守覆盖范围超出预算。
    #[error("地形查询超出覆盖预算")]
    CoverageBudget,
    /// 地形形状不满足由生成器保证的包围范围。
    #[error("地形曲面超出保证的拥有范围：{key:?}")]
    SurfaceOutsideEnvelope {
        /// 拥有这份形状的 Chunk。
        key: ChunkKey,
    },
    /// 自然三角形无法构建为受支持的碰撞网格。
    #[error("地形碰撞网格构建失败：{key:?}: {error}")]
    InvalidSurface {
        /// 拥有这份形状的 Chunk。
        key: ChunkKey,
        /// 碰撞库提供的原始诊断。
        error: String,
    },
    /// 查找返回了另一个 Chunk 的形状。
    #[error("地形查询取得不匹配的 Chunk：预期 {expected:?}，实际 {actual:?}")]
    WrongChunk {
        /// 被请求的 Chunk。
        expected: ChunkKey,
        /// 实际返回的形状归属。
        actual: ChunkKey,
    },
    /// 几何库没有给出可用于运动判定的可靠结果。
    #[error("地形求交未得到可靠结果：{key:?}")]
    UnreliableCast {
        /// 参与求交的 Chunk。
        key: ChunkKey,
    },
    /// 查询坐标超出可表示的世界或参考系范围。
    #[error(transparent)]
    Space(#[from] SpaceError),
}
