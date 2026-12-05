//! 显式输入组的显示目标、依赖索引与有界异步派生。

mod group;
mod receive;
mod record;
mod schedule;
mod source;
mod state;
mod targets;
mod types;

#[cfg(test)]
mod tests;

pub use record::{DisplayPayload, DisplayRecord, DisplayTicket};
pub use state::NaturalDisplay;
pub use types::{DisplayEnd, DisplayIssue, DisplayProgress, DisplayShutdown, DisplayStats};
