//! 32³ Chunk / 8³ Brick 三列压缩体素存储内核。

mod chunk;
mod codec;
mod column;
mod coords;
mod density;
mod mask;
mod natural;
mod palette;
mod sample;

pub use chunk::{ChunkData, ChunkEditor, ChunkSummary, ColumnKind, ColumnSummary, MemoryUsage};
pub use column::BrickView;
pub use coords::{
    BRICK_EDGE, BRICK_SHIFT, BRICK_VOLUME, BRICKS_PER_AXIS, BRICKS_PER_CHUNK, BrickIndex,
    BrickVoxel, CHUNK_EDGE, CHUNK_EDGE_USIZE, CHUNK_SHIFT, CHUNK_VOLUME, ChunkCoord, ChunkIndex,
    LocalPos,
};
pub use density::DensityEncoding;
pub use mask::ColumnMask;
pub use natural::NaturalBrick;
pub use palette::{IdEncoding, PaletteBrick};
pub use sample::{BlockId, LiquidId, NaturalId, NaturalSample, VoxelSample};
