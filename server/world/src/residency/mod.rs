//! 基础 Chunk 驻留目录、兴趣接纳、任务生命周期与内容发布入口。

mod directory;
mod interests;
mod jobs;
mod slots;
mod types;

#[cfg(test)]
mod tests;

pub use directory::Residency;
pub use types::{InstallOutcome, ResidencyLimits, ResidencyStats, SampleRef};
