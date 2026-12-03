use std::fmt;

use mesh::MeshError;

/// 显示材料求值失败，不以任意默认材料替换缺失或不一致的输入。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppearanceError {
    /// 冻结输入的自然场读取失败。
    Sample(MeshError),
    /// 实际读取位置超出已绑定的材料核边带。
    OutsideStencil {
        /// 相对 Chunk 的格心采样索引。
        index: [i32; 3],
    },
    /// 已构建顶点的单元坐标不符合当前几何合同。
    InvalidFraction {
        /// 原几何顶点编号。
        vertex: u32,
    },
    /// 曲面顶点附近没有非空材料支持，违背跨面单元的构造不变量。
    NoSupport {
        /// 原几何顶点编号。
        vertex: u32,
    },
    /// 单个显示结果的材料记录不能由 u32 范围表达。
    IndexLimit,
    /// 显示载荷的字节计费溢出。
    SizeOverflow,
}

impl fmt::Display for AppearanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sample(error) => write!(formatter, "显示材料取样失败：{error}"),
            Self::OutsideStencil { index } => {
                write!(formatter, "显示材料位置 {index:?} 超出冻结边带")
            }
            Self::InvalidFraction { vertex } => {
                write!(formatter, "显示顶点 {vertex} 的单元分数坐标无效")
            }
            Self::NoSupport { vertex } => {
                write!(formatter, "曲面顶点 {vertex} 没有非空自然材料支持")
            }
            Self::IndexLimit => formatter.write_str("显示材料记录超过 u32 索引范围"),
            Self::SizeOverflow => formatter.write_str("显示材料载荷字节计费溢出"),
        }
    }
}

impl std::error::Error for AppearanceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sample(error) => Some(error),
            _ => None,
        }
    }
}
