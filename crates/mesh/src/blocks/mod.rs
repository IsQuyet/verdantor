//! 冻结方块邻域与 Cube、Template 实体边界的 CPU 矩形网格。

mod extract;
mod geometry;
mod neighborhood;
mod scratch;

pub use extract::block_mesh;
pub use geometry::{BlockMesh, BlockMeshMemoryBreakdown, BlockQuad};
pub use neighborhood::BlockNeighborhood;
pub use scratch::BlockScratch;
