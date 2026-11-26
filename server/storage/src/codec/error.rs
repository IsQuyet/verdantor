use std::io;

use thiserror::Error;
use voxel::{ColumnKind, VoxelError};

#[derive(Debug, Error)]
pub(crate) enum CodecError {
    #[error("记录不完整")]
    Truncated,
    #[error("记录有多余字段")]
    Trailing,
    #[error("不支持的差异编码版本 {found}")]
    Version { found: u8 },
    #[error("无效或非最短 varint")]
    Varint,
    #[error("无效调色板档位、长度或索引")]
    Palette,
    #[error("无效密度载荷")]
    Density,
    #[error("编号映射缺失：{column:?} {number}")]
    Number { column: ColumnKind, number: u32 },
    #[cfg(test)]
    #[error("黄金样例仅覆盖空附加层与占位")]
    Extension,
    #[error("载荷与规范编码不等价")]
    Noncanonical,
    #[error("差异记录摘要校验失败")]
    Hash,
    #[error("压缩记录 I/O：{0}")]
    Compression(#[from] io::Error),
    #[error("{0}")]
    Voxel(#[from] VoxelError),
}

pub(super) type Result<T> = std::result::Result<T, CodecError>;
