use std::fmt;

/// 空间寻址或坐标换算失败的原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceError {
    /// 运算结果超出世界坐标的 `i64` 范围。
    CoordinateOverflow,
    /// 两个位置属于不同空间，不能直接计算相对坐标。
    SpaceMismatch,
}

impl fmt::Display for SpaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CoordinateOverflow => f.write_str("坐标运算超出 i64 范围"),
            Self::SpaceMismatch => f.write_str("位置属于不同空间"),
        }
    }
}

impl std::error::Error for SpaceError {}
