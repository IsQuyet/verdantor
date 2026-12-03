//! 显示黑盒目标共用的历史与订阅输入构造，不封装测试动作和关键断言。

mod column_changes;
mod interest_approval;
mod scene_tick;

pub(crate) use column_changes::column_changes;
pub(crate) use interest_approval::approval;
pub(crate) use scene_tick::{advance_scene, wait_packing_reports};
