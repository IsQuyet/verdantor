//! 副本事务装配、暂存计费、重建预算与损坏修复的单元测试。

mod accounting;
mod budget;
mod fixtures;
mod repair_and_view;

pub(super) use fixtures::{CANDIDATE_BUILDS, limits};
