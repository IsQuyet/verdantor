//! 世界空间的坐标、区域与持久键编码。
//!
//! 本 crate 不依赖 Bevy、wgpu 和文件 I/O。

mod bounds;
mod chunk;
mod chunk_range;
mod error;
mod frame;
pub mod key_encoding;
mod position;
mod region;

pub use bounds::{RegionCover, VoxelBox};
pub use chunk::{CHUNK_EDGE, CHUNK_EDGE_I32, CHUNK_EDGE_U8, CHUNK_EDGE_USIZE, ChunkKey};
pub use chunk_range::ChunkRange;
pub use error::SpaceError;
pub use frame::{Frame, LocalChunk, LocalVoxel, floor_to_i32};
pub use position::{CELL_EDGE_METERS, Coord, SpaceId, WorldPos};
pub use region::{BRICK_LEVEL, CHUNK_LEVEL, MAX_REGION_LEVEL, RegionId, SECTOR_LEVEL, VOXEL_LEVEL};
