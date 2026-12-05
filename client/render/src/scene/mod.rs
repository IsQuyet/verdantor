//! 自然场景的状态、配置与错误定义。

mod advance;
mod assets;
mod candidates;
mod config;
mod error;
mod limits;
mod packing;
mod prune;
pub(crate) mod release;
mod retirement;
mod source_retirement;
mod state;

pub use advance::SceneAdvance;
pub use assets::SceneAssets;
pub use config::{SceneBudget, SceneLimits, SceneProgress, SceneStats};
pub use error::SceneError;
pub use retirement::SceneRetirement;
pub use state::{NaturalChunk, NaturalScene};
