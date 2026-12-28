//! 32³ Chunk / 8³ Brick 三列压缩体素存储内核与 VDB 宽分支稀疏空间目录。

mod chunk;
mod codec;
mod column;
mod coords;
mod density;
mod lod;
mod mask;
mod natural;
mod palette;
mod sample;
mod vdb;

pub use chunk::{
    ChunkData, ChunkEditor, ChunkSummary, ColumnKind, ColumnSummary, MemoryUsage,
    PageMemoryBreakdown,
};
pub use column::BrickView;
pub use coords::{
    BRICK_EDGE, BRICK_SHIFT, BRICK_VOLUME, BRICKS_PER_AXIS, BRICKS_PER_CHUNK, BrickIndex,
    BrickVoxel, CHUNK_EDGE, CHUNK_EDGE_USIZE, CHUNK_SHIFT, CHUNK_SIZE_METERS, CHUNK_VOLUME,
    ChunkCoord, ChunkIndex, LocalPos, VOXEL_SIZE_METERS,
};
pub use density::DensityEncoding;
pub use lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL, RegionClass};
pub use mask::ColumnMask;
pub use natural::NaturalBrick;
pub use palette::{IdEncoding, PaletteBrick};
pub use sample::{BlockId, LiquidId, NaturalId, NaturalSample, VoxelSample};
pub use vdb::{
    EditUndo, EmissiveRules, MemoryBreakdown, PathAccessor, RegionState, RegionSummary,
    SummaryFlags, UndoConflict, UndoEntry, VDB_INTERNAL_EDGE, VDB_INTERNAL_SHIFT,
    VDB_INTERNAL_SLOTS, VdbVolume, WorldVoxel, hashmap_heap_bytes,
};
