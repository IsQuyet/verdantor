//! 服务端发布与传输边界的跨模块测试。

mod audit_deadlines;
mod audit_inventory;
mod audit_lifecycle;
mod audit_support;
mod cache;
mod cache_lifecycle;
mod edit_fairness;
mod edit_flow;
mod holding;
mod incremental_scale;
mod incremental_support;
mod incremental_work;
mod movement;
mod movement_retention;
pub(crate) mod publication;
mod receipts;
mod receipts_repair;
mod round_trip;
pub(crate) mod support;
