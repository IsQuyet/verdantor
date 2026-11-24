//! 单个订阅组的批次暂存、补丁重建、容量校验与原子采用。

mod adopt;
mod chunk;
mod pending;
mod receive;
mod replica;
mod types;
mod validation;

#[cfg(test)]
mod tests;

pub use replica::Replica;
pub use types::{AdoptOutcome, ExitPolicy, ReceiveOutcome, ReplicaStats, SyncState};
