use std::fmt;

/// 空间寻址或坐标换算失败的原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceError {
    /// 运算结果超出世界坐标的 `i64` 范围。
    CoordinateOverflow,
    /// 两个位置属于不同空间，不能直接计算相对坐标。
    SpaceMismatch,
    /// 区域层级不在 L0 到 L63 之间。
    InvalidLevel(u8),
    /// 区域超出可寻址世界。
    RegionOutsideWorld,
    /// L63 区域没有可寻址的父区域。
    NoParent,
    /// L0 区域不能再细分。
    NoChildren,
    /// 子区域索引不在 0 到 7 之间。
    InvalidChildIndex(u8),
    /// 不能将非 L5 区域转换为 Chunk 身份。
    NotChunk(u8),
    /// 查询盒至少一轴的最小端点大于最大端点。
    InvertedBounds,
    /// 参考系锚点没有与 Chunk 原点对齐。
    UnalignedFrame,
    /// 局部格坐标或 Chunk 编号超出 `i32` 范围。
    LocalOutOfRange,
    /// Chunk 持久键含有非规范保留位或世界外的区域身份。
    InvalidChunkKey,
}

impl fmt::Display for SpaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoordinateOverflow => f.write_str("坐标运算超出 i64 范围"),
            Self::SpaceMismatch => f.write_str("位置属于不同空间"),
            Self::InvalidLevel(level) => write!(f, "区域层级 L{level} 不在 L0 到 L63 之间"),
            Self::RegionOutsideWorld => f.write_str("区域超出可寻址世界"),
            Self::NoParent => f.write_str("L63 区域没有可寻址的父区域"),
            Self::NoChildren => f.write_str("L0 区域不能再细分"),
            Self::InvalidChildIndex(index) => write!(f, "子区域索引 {index} 不在 0 到 7 之间"),
            Self::NotChunk(level) => write!(f, "L{level} 区域不是 L5 Chunk"),
            Self::InvertedBounds => f.write_str("查询盒的最小端点大于最大端点"),
            Self::UnalignedFrame => f.write_str("参考系锚点没有与 Chunk 原点对齐"),
            Self::LocalOutOfRange => f.write_str("局部坐标超出 i32 范围"),
            Self::InvalidChunkKey => f.write_str("Chunk 持久键不是可寻址的规范身份"),
        }
    }
}

impl std::error::Error for SpaceError {}
