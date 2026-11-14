//! 三列体素的可信采样、压缩 Brick 与不可变 Chunk。
//!
//! 本 crate 保证体素数据的结构不变量，不解释内容编号，也不依赖 ECS 或文件 I/O。
//! 内容编号的存在性与共存规则由数据绑定的内容上下文检查。

mod chunk;
mod column;
mod density;
mod error;
mod index;
mod mask;
mod natural;
mod neighborhood;
mod palette;
mod sample;

pub use chunk::{ChunkData, ChunkEditor, ChunkSummary, ColumnKind, ColumnSummary, MemoryUsage};
pub use column::BrickView;
pub use density::DensityEncoding;
pub use error::VoxelError;
pub use index::{
    BRICK_EDGE, BRICK_VOLUME, BRICKS_PER_CHUNK, BrickIndex, BrickPosition, ChunkIndex,
};
pub use mask::ColumnMask;
pub use natural::NaturalBrick;
pub use neighborhood::{ExtendedSample, InterpolationCell, Lookup, MissingSample, sample_extended};
pub use palette::{IdEncoding, PaletteBrick};
pub use sample::{BlockId, ColumnId, LiquidId, NaturalId, NaturalSample, SampleRules, VoxelSample};
