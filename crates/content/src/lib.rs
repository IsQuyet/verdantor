//! 内容源的纯数据编译、确定性纹理资源与不可变解释上下文。
//!
//! 文件读取和 PNG 解码由 I/O 适配器提供，本 crate 不持有文件、ECS 或图形资源。
//!
//! ```
//! use content::{PackSource, compile};
//! let source = PackSource::parse(
//!     r#"{"format_version":4,"id":"base","dependencies":[]}"#,
//!     r#"[{"operation":"define","id":"base:rock","definition":{"kind":"natural"}}]"#,
//! )?;
//! let content = compile(&[source])?;
//! assert!(content.natural_id("base:rock").is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod appearance;
mod compiler;
mod identity;
mod limits;
mod resource;
mod shape;
mod source;
mod state;

pub use appearance::{NaturalAppearanceSource, SurfaceParameters, TexturePeriod, TransitionMode};
pub use compiler::{
    COMPILED_FORMAT_VERSION, CompileError, CompiledBlock, CompiledContent, CompiledCube,
    CompiledShape, CompiledSurface, CompiledTemplate, CompiledTexture, CompiledTextureArray,
    CompiledTextureLayer, ContentChunk, ContentId, NaturalAppearance, ShapeId, SurfaceId,
    TextureArrayId, TextureId, VerifiedChunkPayload, compile, compile_with_limits,
    compile_with_resources, compile_with_resources_and_limits, compiled_schema,
};
pub use identity::{NameError, PackId, StableName};
pub use limits::ContentLimits;
pub use resource::{ResourcePath, ResourcePathError, TextureError, TexturePixels};
pub use shape::{Coexistence, QuarterTurn, ShapeBox, ShapePatch};
pub use source::{
    DefinitionBody, DefinitionChange, Manifest, PackSource, ParseError, SOURCE_FORMAT_VERSION,
    TextureSource, definitions_schema, manifest_schema,
};
pub use state::{BlockState, ContentRuleError, LiquidForm, LiquidState};
