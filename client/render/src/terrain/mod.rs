//! 自然地表的标准 PBR 材质、受检 GPU 投影与按内容快照隔离的共享资源。

mod abi;
mod content;
mod distributions;
mod error;
mod layout;
mod limits;
mod material;
mod mesh;
mod opaque_pbr;
mod packing;
mod resources;
mod texture;

#[cfg(test)]
mod tests;

pub use content::{ContentGpuAssets, ContentGpuPlan};
pub use error::TerrainError;
pub use layout::TerrainLayout;
pub use limits::ContentGpuLimits;
pub use material::{ShadingMode, TerrainExtension, TerrainMaterial, TerrainPlugin};
pub(crate) use mesh::packing_reservation;
pub use mesh::{PackedTerrainMesh, PreparedTerrainMesh, pack_terrain_mesh, prepare_terrain_mesh};
pub use resources::TerrainResources;

pub use abi::TerrainInfluence;
pub(crate) use abi::{GpuNatural, GpuSurface, GpuTexture, TerrainUniform};
