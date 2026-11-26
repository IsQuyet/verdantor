//! 本地 Tracy 工具核验、受限采集与离线证据工作流。

mod build;
mod cli;
mod collect;
mod evidence;
mod limits;
mod native;
mod process;
mod workflow;

pub(super) use workflow::run;
