//! Git common-dir 内的发布事务状态、互斥锁与安全替换。

mod model;
mod store;

pub(super) use model::State;
pub(super) use store::{LockedRecord, backlog_state};
