//! Backlog.md 工作树装配与 Verdantor 发布适配。

mod cli;
mod client;
mod sections;
mod setup;
mod workflow;

pub(super) use workflow::run;
