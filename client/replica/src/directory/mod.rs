//! 确认目录、维护集合与持有凭据的状态存储与容量投影。

mod confirmed;

#[cfg(test)]
mod tests;

pub(crate) use confirmed::{ConfirmedDirectory, HoldingEntries};
