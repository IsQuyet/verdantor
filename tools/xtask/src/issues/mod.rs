//! 从仓库表单读取合同，采集 Git 现场并显式提交 Issue。

mod cli;
mod form;
mod git;
mod github;
mod identity;
mod input;
mod limits;
mod version;
mod workflow;

pub(super) use workflow::run;
