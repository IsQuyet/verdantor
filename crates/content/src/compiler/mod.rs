//! 有效源解析、可信状态编译和完整产物重建的职责边界。

mod artifact;
mod build;
mod chunk;
mod content;
mod error;
mod model;
mod resolve;
mod shape;
mod validate;

pub use artifact::compiled_schema;
pub use build::{
    compile, compile_with_limits, compile_with_resources, compile_with_resources_and_limits,
};
pub use chunk::{ContentChunk, VerifiedChunkPayload};
pub use content::CompiledContent;
pub use error::CompileError;
pub use model::{
    COMPILED_FORMAT_VERSION, CompiledBlock, CompiledCube, CompiledShape, CompiledSurface,
    CompiledTemplate, CompiledTexture, CompiledTextureArray, CompiledTextureLayer, ContentId,
    NaturalAppearance, ShapeId, SurfaceId, TextureArrayId, TextureId,
};
