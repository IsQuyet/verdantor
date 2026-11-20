//! 订阅持有事实、冻结批次与构造前资源接纳。

mod prepare;
mod selection;
mod state;

pub(crate) use prepare::PreparationOutcome;
pub(crate) use selection::{PreparationCapacity, PreparationReadiness, PreparationStamp};

pub(crate) use state::{
    HoldingEntries, HoldingReplacement, HoldingRetirement, Reconciliation, holding_audit_bytes,
};
