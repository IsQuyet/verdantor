//! Verdantor 统一体素构网核（Marching Cubes + Transvoxel + BlockMesh + ContactSurface）。

mod block_mesh;
mod contact_surface;
mod light;
mod mc_tables;
mod neighborhood;
mod simplify;
mod surface;
mod transvoxel;

pub use block_mesh::{
    BLOCK_MATERIAL_FLAG, decode_block_material, encode_block_material, is_block_material,
};
pub use light::{
    LIGHT_CELL_EDGE, LIGHT_CELL_EDGE2, LIGHT_CELL_VOLUME, PACKED_FULL_SKY, pack_light_u16,
    unpack_light_u16,
};
pub use neighborhood::{
    BLOCK_EDGE, BLOCK_EDGE2, BLOCK_HALO, BLOCK_VOLUME, ChunkNeighborhood, FIELD_EDGE, FIELD_EDGE2,
    FIELD_VOLUME, HALO,
};
pub use simplify::{
    MIN_COARSE_ERROR_SCALE, SimplifyScratch, SimplifyStats, estimate_coarse_error_scale,
    simplify_coarse_surface, simplify_coarse_surface_with_scratch,
};
pub use surface::{
    SurfaceGeometry, SurfaceScratch, SurfaceVertex, extract_surface, extract_surface_into,
};
pub use transvoxel::{
    TRANSITION_SLAB_LEN, TRANSITION_SLAB_UV_EDGE, TRANSITION_SLAB_W_LAYERS, TransitionFace,
    TransitionFaceMask, TransitionSpec, extract_mc_transvoxel_into, transition_slab_index,
};
