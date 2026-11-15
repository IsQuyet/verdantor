//! 纯 CPU 几何构建，输入绑定不可变区域事实，不读取 ECS、当前相机或全局内容表。

mod error;
mod geometry;
mod marching_cubes;
mod natural_field;
mod neighborhood;
mod surface_nets;

pub use error::MeshError;
pub use geometry::{LocalBounds, NaturalMesh, NaturalMethod, NaturalVertex, SurfaceGeometry};
pub use marching_cubes::{MarchingScratch, marching_cubes};
pub use neighborhood::{ChunkNeighborhood, NATURAL_HALO};
pub use surface_nets::{SurfaceScratch, surface_nets};
