use std::fmt;

use space::WorldPos;

/// 插值装配缺少合法世界位置的输入。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingSample {
    /// 尚未驻留的实际依赖位置。
    pub source: WorldPos,
}

impl fmt::Display for MissingSample {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "自然采样尚未驻留：{:?}", self.source)
    }
}

impl std::error::Error for MissingSample {}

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

/// 补丁应用的费用无法表示，或本阶段许可不足。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchApplyError {
    /// 容量、载荷或峰值费用的受检算术溢出。
    ArithmeticOverflow,
    /// 在分配轻目录或克隆重载荷前发现许可不足。
    CapacityExceeded {
        /// 完成本阶段所需的许可字节数。
        required_bytes: usize,
        /// 调用方提供的许可字节数。
        max_bytes: usize,
    },
}

impl fmt::Display for PatchApplyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ArithmeticOverflow => formatter.write_str("补丁应用费用算术溢出"),
            Self::CapacityExceeded {
                required_bytes,
                max_bytes,
            } => write!(
                formatter,
                "补丁应用许可不足：需要 {required_bytes} 字节，许可 {max_bytes} 字节"
            ),
        }
    }
}

impl std::error::Error for PatchApplyError {}
