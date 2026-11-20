//! 两端共享的世界来源与区域事实，不包含 ECS、传输实现或文件 I/O。
//!
//! 运行身份、提交位置、列内容版本和耐久水位按各自语义表达。
//! 本 crate 保存定义，服务端运行层持有唯一可变权威状态。

mod brick;
mod error;
mod fingerprint;
mod identity;
mod snapshot;
mod source;
mod update;
mod version;

pub use brick::BrickChanges;
pub use error::{StateError, UpdateError};
pub use identity::{ChunkContentId, ChunkRevisionId, GenerationId, RunEpoch, WorldId, WorldRun};
pub use snapshot::ChunkSnapshot;
pub use source::{ContextStatus, SourceManifest, SourceReadSession};
pub use update::{
    ChunkBase, ChunkResolvePlan, ChunkTarget, ChunkUpdate, ChunkUpdateKind, ChunkUpdatePlan,
    PreparedChunkResolve, UpdateResolution,
};
pub use version::{ColumnVersion, CommitPoint, CommitSeq, SavedWatermark};
