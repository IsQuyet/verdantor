use std::fmt;

use space::{ChunkKey, SpaceError};
use voxel::{BlockId, MissingSample};
use world_state::StateError;

/// 几何输入不完整或来源不一致，不能发布用空气补齐的网格。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshError {
    /// 所需合法区域尚未驻留。
    MissingChunk {
        /// 缺失的区域。
        key: ChunkKey,
    },
    /// 查询返回了其他区域，不能按请求位置解释其载荷。
    WrongChunk {
        /// 请求的区域。
        expected: ChunkKey,
        /// 实际返回的区域。
        actual: ChunkKey,
    },
    /// 相邻输入的运行、内容解释或列来源不符。
    Source {
        /// 不适用的区域。
        key: ChunkKey,
        /// 来源诊断。
        error: StateError,
    },
    /// 虚拟几何采样所需的合法输入缺失。
    MissingSample(MissingSample),
    /// 请求超出已准备的算法边带，不把索引夹进范围。
    OutsideStencil {
        /// 相对 Chunk 的采样索引。
        index: [i32; 3],
    },
    /// 跨面边对应的单元没有交点，提取状态不一致。
    IncompleteCell {
        /// 单元最小采样索引，相对 Chunk 原点。
        index: [i32; 3],
    },
    /// MC33 拓扑判定与当前单元的密度不一致，不发布半份几何。
    InvalidTopology {
        /// 单元最小采样索引，相对 Chunk 原点。
        index: [i32; 3],
        /// 可重现输入，角序为 dx + 2dy + 4dz。
        densities: [u8; 8],
    },
    /// 非零方块不能由绑定内容解释为已支持实体，不猜测其占据或表面。
    UnsupportedBlock {
        /// 无法解释的方块状态编号。
        block: BlockId,
    },
    /// 方块几何非有限、越界或在输出坐标下退化，不发布无效面片。
    InvalidBlockGeometry {
        /// 无法生成有效几何的方块状态。
        block: BlockId,
    },
    /// 完整输出及来源载荷超过调用方预算，不截断交付。
    OutputBytes {
        /// 已确认必须容纳的字节量。
        required: usize,
        /// 调用方允许的最大字节量。
        limit: usize,
    },
    /// 可复用工作缓冲所需容量超过预算，不把工作集错误伪装为最终输出超限。
    ScratchBytes {
        /// 已确认必须容纳的工作缓冲字节量。
        required: usize,
        /// 调用方允许的最大工作缓冲字节量。
        limit: usize,
    },
    /// 输出顶点数量超过索引格式可表示范围。
    VertexLimit,
    /// 一个交互三角面缺少生成它的格心采样边。
    MissingFaceSource,
    /// 受检空间运算失败。
    Space(SpaceError),
}

impl fmt::Display for MeshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingChunk { key } => write!(formatter, "几何输入区域尚未驻留：{key:?}"),
            Self::WrongChunk { expected, actual } => {
                write!(formatter, "几何输入请求 {expected:?}，实际返回 {actual:?}")
            }
            Self::Source { key, error } => write!(formatter, "几何输入 {key:?} 来源不符：{error}"),
            Self::MissingSample(error) => write!(formatter, "几何邻域缺失：{error}"),
            Self::OutsideStencil { index } => {
                write!(formatter, "几何采样 {index:?} 超出已准备边带")
            }
            Self::IncompleteCell { index } => {
                write!(formatter, "跨面边缺少对应单元交点：{index:?}")
            }
            Self::InvalidTopology { index, densities } => write!(
                formatter,
                "MC33 单元 {index:?} 的拓扑判定与密度不一致：{densities:?}"
            ),
            Self::UnsupportedBlock { block } => {
                write!(formatter, "方块 {block:?} 不能由绑定内容解释为已支持实体")
            }
            Self::InvalidBlockGeometry { block } => {
                write!(formatter, "方块 {block:?} 的几何非有限、越界或退化")
            }
            Self::OutputBytes { required, limit } => {
                write!(
                    formatter,
                    "几何输出至少需要 {required} 字节，超过预算 {limit}"
                )
            }
            Self::ScratchBytes { required, limit } => {
                write!(
                    formatter,
                    "几何工作缓冲至少需要 {required} 字节，超过预算 {limit}"
                )
            }
            Self::VertexLimit => formatter.write_str("几何顶点数量超出索引范围"),
            Self::MissingFaceSource => formatter.write_str("交互曲面缺少生成采样边"),
            Self::Space(error) => write!(formatter, "几何输入空间运算失败：{error}"),
        }
    }
}

impl std::error::Error for MeshError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Source { error, .. } => Some(error),
            Self::MissingSample(error) => Some(error),
            Self::Space(error) => Some(error),
            _ => None,
        }
    }
}
