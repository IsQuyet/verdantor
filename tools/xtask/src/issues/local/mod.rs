//! Git common-dir 内的私有暂记、互斥发布状态与安全替换。

mod model;
mod store;

pub(super) use model::{LocalNote, PrivateContext, State};
pub(super) use store::{LockedRecord, create};
