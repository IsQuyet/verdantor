//! 订阅持有事实、冻结批次与构造前资源接纳。

mod holdings;
mod materialize;
mod pending;
mod prepare;
mod quote;
mod selection;
mod state;

#[cfg(test)]
mod tests;

pub(crate) use holdings::{
    HoldingEntries, HoldingReplacement, HoldingRetirement, holding_audit_bytes,
};
pub(crate) use prepare::PreparationOutcome;
pub(crate) use selection::{PreparationCapacity, PreparationReadiness, PreparationStamp};
pub(crate) use state::Reconciliation;
