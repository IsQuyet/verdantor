//! 世界空间的坐标、区域与持久键编码。
//!
//! 本 crate 不依赖 Bevy、wgpu 和文件 I/O。

mod bounds;
mod chunk;
mod error;
mod frame;
pub mod key_encoding;
mod position;
mod region;

pub use bounds::{RegionCover, VoxelBox};
pub use chunk::{CHUNK_EDGE, ChunkKey};
pub use error::SpaceError;
pub use frame::{Frame, LocalChunk, LocalVoxel};
pub use position::{CELL_EDGE_METERS, Coord, SpaceId, WorldPos};
pub use region::{BRICK_LEVEL, CHUNK_LEVEL, MAX_REGION_LEVEL, RegionId, SECTOR_LEVEL, VOXEL_LEVEL};
