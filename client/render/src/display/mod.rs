//! 显式输入组的显示目标、依赖索引与有界异步派生。

mod group;
mod record;
mod state;

#[cfg(test)]
mod tests;

pub use record::{DisplayRecord, DisplayTicket};
pub use state::{
    DisplayEnd, DisplayIssue, DisplayProgress, DisplayShutdown, DisplayStats, NaturalDisplay,
};
