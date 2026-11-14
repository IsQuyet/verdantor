//! 内容包的纯数据解析、确定性编译与不可变编号解释上下文。
//!
//! 文件读取由工具或应用完成。本 crate 不持有文件、ECS 或图形资源。
//!
//! ```
//! use content::{PackSource, compile};
//! let source = PackSource::parse(
//!     r#"{"format_version":1,"id":"base","dependencies":[]}"#,
//!     r#"[{"operation":"define","id":"base:rock","definition":{"kind":"natural"}}]"#,
//! )?;
//! let content = compile(&[source])?;
//! assert!(content.natural_id("base:rock").is_some());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod compiler;
mod identity;
mod source;
mod state;

pub use compiler::{CompileError, CompiledContent, ContentChunk, ContentId, compile};
pub use identity::{NameError, PackId, StableName};
pub use source::{
    DefinitionBody, DefinitionChange, Manifest, PackSource, ParseError, SOURCE_FORMAT_VERSION,
    definitions_schema, manifest_schema,
};
pub use state::{ContentRuleError, LiquidForm, LiquidState};
