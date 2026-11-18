//! 自然列原始格盒参考，只读取本块及六个面邻块，不解释自然场延拓。

mod conventions;
mod extract;
mod geometry;
mod neighborhood;
mod scratch;

pub use extract::raw_natural_cubes;
pub use geometry::{RawGeometry, RawNaturalMesh, RawNaturalMeshMemoryBreakdown, RawVertex};
pub use neighborhood::RawNeighborhood;
pub use scratch::RawScratch;
