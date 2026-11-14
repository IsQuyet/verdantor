//! 世界空间的坐标、区域与持久键编码。
//!
//! 本 crate 不依赖 Bevy、wgpu 和文件 I/O。

mod error;
pub mod key_encoding;
mod position;

pub use error::SpaceError;
pub use position::{Coord, SpaceId, WorldPos};
