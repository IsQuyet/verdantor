//! 自然曲面的输出模型、构建与精确面积判定。

mod build;
mod output;
mod triangle;

pub(crate) use build::MeshBuilder;
pub use output::{
    LocalBounds, NaturalMesh, NaturalMeshMemoryBreakdown, NaturalMethod, NaturalVertex,
    SurfaceGeometry,
};
pub(crate) use triangle::has_triangle_area;
