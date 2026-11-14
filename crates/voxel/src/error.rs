use std::fmt;

/// 体素结构或采样参数不符合约定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoxelError {
    /// 局部索引或坐标超出所属 Brick、Chunk 的范围。
    IndexOutOfRange,
    /// 自然材料是否为空与密度内外关系不一致。
    InconsistentNaturalSample,
    /// 插值参数不是闭区间 [0, 1] 内的有限值。
    InvalidInterpolation,
}

impl fmt::Display for VoxelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::IndexOutOfRange => "局部索引超出范围",
            Self::InconsistentNaturalSample => "自然材料与密度内外关系不一致",
            Self::InvalidInterpolation => "插值参数不在有限的 [0, 1] 区间内",
        })
    }
}

impl std::error::Error for VoxelError {}
