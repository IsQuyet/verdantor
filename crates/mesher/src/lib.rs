//! Verdantor 唯一自然曲面构网核（SurfaceNets）。

mod neighborhood;
mod surface_nets;

pub use neighborhood::ChunkNeighborhood;
pub use surface_nets::{
    SurfaceGeometry, SurfaceScratch, SurfaceVertex, extract_surface, extract_surface_into,
};
