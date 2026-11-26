//! 保存交接、容量票和唯一后台写入任务。

mod handoff;
mod package;
mod worker;

pub(crate) use handoff::Shared;
pub use handoff::{SaveHandle, SaveStatus, SaveTicket};
pub use package::{CommitPackage, SaveProbe, SaveProbePoint};
pub(crate) use worker::{Writer, spawn};
