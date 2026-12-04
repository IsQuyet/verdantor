//! 纯 CPU 几何构建，输入绑定不可变区域事实，不读取 ECS、当前相机或全局内容表。

mod block_air;
mod blocks;
mod contact;
mod cube;
mod error;
mod geometry;
mod interaction;
mod marching_cubes;
mod natural_field;
mod neighborhood;
mod raw_cubes;
mod surface_nets;

pub use blocks::{
    BlockMesh, BlockMeshMemoryBreakdown, BlockNeighborhood, BlockQuad, BlockScratch, block_mesh,
};
pub use contact::{ContactScratch, contact_surface};
pub use cube::{CubeFace, CubeMesh, CubeNeighborhood, CubeQuad, CubeScratch, greedy_cubes};
pub use error::MeshError;
pub use geometry::{
    LocalBounds, NaturalFaceSource, NaturalMesh, NaturalMeshMemoryBreakdown, NaturalMethod,
    NaturalVertex, SurfaceGeometry, SurfaceMesh, SurfaceSample, SurfaceVertex,
};
pub use interaction::{InteractionGeometry, InteractionScratch};
pub use marching_cubes::{MarchingScratch, marching_cubes};
pub use neighborhood::{ChunkNeighborhood, NATURAL_HALO};
pub use raw_cubes::{
    RawGeometry, RawNaturalMesh, RawNaturalMeshMemoryBreakdown, RawNeighborhood, RawScratch,
    RawVertex, raw_natural_cubes,
};
pub use surface_nets::{SurfaceScratch, surface_nets};
