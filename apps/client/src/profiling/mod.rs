//! 进程级剖析装配；领域代码只声明 tracing 事实，采集与工具接口由入口组织。

mod bootstrap;
mod contract;
#[cfg(feature = "profiling")]
mod progress;
mod session;
#[cfg(feature = "profiling")]
mod settings;

pub(crate) use bootstrap::initialize;
pub(crate) use contract::print_contract;
#[cfg(feature = "profiling")]
pub(crate) use progress::install as install_progress;
pub(crate) use session::CaptureSession;
