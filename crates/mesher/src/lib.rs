//! Verdantor 统一体素构网核（SurfaceNets + BlockMesh + ContactSurface）。

mod block_mesh;
mod contact_surface;
mod light;
mod neighborhood;
mod surface_nets;

pub use block_mesh::{
    BLOCK_MATERIAL_FLAG, decode_block_material, encode_block_material, is_block_material,
};
pub use light::{
    DEFAULT_VERTEX_LIGHT, LIGHT_CELL_EDGE, LIGHT_CELL_EDGE2, LIGHT_CELL_VOLUME, LIGHT_HALO_EDGE,
    LIGHT_HALO_EDGE2, LIGHT_HALO_OPAQUE_WORDS, LIGHT_HALO_VOLUME, LightSampleGrid, PACKED_FULL_SKY,
    pack_light_u16, unpack_light_u16,
};
pub use neighborhood::{
    BLOCK_EDGE, BLOCK_EDGE2, BLOCK_HALO, BLOCK_VOLUME, ChunkNeighborhood, FIELD_EDGE, FIELD_EDGE2,
    FIELD_VOLUME, HALO,
};
pub use surface_nets::{
    SurfaceGeometry, SurfaceScratch, SurfaceVertex, extract_surface, extract_surface_into,
    extract_surface_with_light_into, extract_surface_with_skirt_into,
};
