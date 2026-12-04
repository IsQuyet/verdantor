//! 自然曲面的输出模型、构建与精确面积判定。

mod build;
mod face_source;
mod output;
mod triangle;

pub(crate) use build::MeshBuilder;
pub use face_source::NaturalFaceSource;
pub use output::{
    LocalBounds, NaturalMesh, NaturalMeshMemoryBreakdown, NaturalMethod, NaturalVertex,
    SurfaceGeometry, SurfaceMesh, SurfaceSample, SurfaceVertex,
};
pub(crate) use triangle::has_triangle_area;
