//! 基于公开表单记录事项，在 Git 私有目录保留恢复线索与未完成发布现场。

mod cli;
mod drafts;
mod export;
mod form;
mod git;
mod github;
mod identity;
mod input;
mod limits;
mod local;
mod publish;
mod version;
mod workflow;

pub(super) use workflow::run;
