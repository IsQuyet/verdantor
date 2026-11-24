//! 冻结区域目标、完整/补丁更新构造与两阶段受检解析。

mod chunk_update;
mod resolve;
mod target;

pub use chunk_update::{ChunkUpdate, ChunkUpdateKind, ChunkUpdatePlan};
pub use resolve::{ChunkResolvePlan, PreparedChunkResolve, UpdateResolution};
pub use target::{ChunkBase, ChunkTarget};
