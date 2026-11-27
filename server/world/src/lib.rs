//! 服务端权威运行状态，基础 Chunk 驻留不参与粗层生成方案选择。
//!
//! 驻留目录由模拟线程作为 Bevy Resource 持有，生成任务只取得不可变输入。
//! 生成驻留与条件式内容发布分别接入，发布同时维护载荷、列来源与 Brick 历史。

mod edit;
mod error;
mod geometry;
#[cfg(feature = "profiling")]
mod identity;
mod interest;
mod publication;
mod residency;
mod task;

pub use edit::{FrozenWorldEdit, WorldEditCandidate, WorldEditPreparation};
pub use error::{EditPublishError, ResidencyError};
pub use interest::{InterestId, InterestOrder};
pub use publication::{ChunkReplacement, PublishedCommit};
pub use residency::{InstallOutcome, Residency, ResidencyLimits, ResidencyStats, SampleRef};
pub use task::{GenerationCompletion, GenerationJob, LoadOutcome};
