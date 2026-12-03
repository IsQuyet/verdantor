use std::io;

use thiserror::Error;
use voxel::{ColumnKind, VoxelError};

/// 存档编解码、压缩与输入校验错误。
#[derive(Debug, Error)]
pub enum CodecError {
    /// 输入字节不足以组成当前字段。
    #[error("记录不完整")]
    Truncated,
    /// 解码后仍有未消费的字节。
    #[error("记录有多余字段")]
    Trailing,
    /// 差异载荷使用了不支持的版本。
    #[error("不支持的差异编码版本 {found}")]
    Version {
        /// 载荷声明的版本。
        found: u8,
    },
    /// Varint 超出范围或未采用最短形式。
    #[error("无效或非最短 varint")]
    Varint,
    /// 调色板档位、长度、索引或规范顺序无效。
    #[error("无效调色板档位、长度或索引")]
    Palette,
    /// 密度载荷长度、索引或值无效。
    #[error("无效密度载荷")]
    Density,
    /// 运行时编号与持久化编号之间缺少映射。
    #[error("编号映射缺失：{column:?} {number}")]
    Number {
        /// 编号所属逻辑列。
        column: ColumnKind,
        /// 无法映射的编号。
        number: u32,
    },
    /// 测试整块编码时用于拒绝非零附加层。
    #[cfg(test)]
    #[error("黄金样例仅覆盖空附加层与占位")]
    Extension,
    /// 输入可解码，但与唯一规范表示不等价。
    #[error("载荷与规范编码不等价")]
    Noncanonical,
    /// 压缩记录的摘要校验失败。
    #[error("差异记录摘要校验失败")]
    Hash,
    /// 压缩或解压缩操作失败。
    #[error("压缩记录 I/O：{0}")]
    Compression(#[from] io::Error),
    /// 体素数据违反其领域约束。
    #[error("{0}")]
    Voxel(#[from] VoxelError),
}

/// 编解码操作返回的结果类型。
pub type Result<T> = std::result::Result<T, CodecError>;
