//! 自然场景的状态、配置与错误定义。

mod config;
mod error;
mod state;

pub use config::{SceneBudget, SceneLimits, SceneProgress, SceneStats};
pub use error::SceneError;
pub use state::{NaturalChunk, NaturalScene, SceneAssets};
