//! 服务端权威运行状态，基础 Chunk 驻留不参与粗层生成方案选择。
//!
//! 驻留目录由模拟线程作为 Bevy Resource 持有，生成任务只取得不可变输入。
//! 当前接入生成基线，发布版本、持久编辑与副本协议由各自边界接入。

mod error;
mod interest;
mod residency;
mod task;

pub use error::ResidencyError;
pub use interest::InterestId;
pub use residency::{InstallOutcome, Residency, ResidencyLimits, ResidencyStats, SampleRef};
pub use task::{GenerationCompletion, GenerationJob};
