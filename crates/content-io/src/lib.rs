//! 内容文件与 PNG 的有界读取适配。语义、资源身份和规范编译由 content 负责。

mod error;
mod limits;
mod load;

pub use error::{LoadError, LoadLimit};
pub use limits::LoadLimits;
pub use load::{load_artifact, load_packs};
