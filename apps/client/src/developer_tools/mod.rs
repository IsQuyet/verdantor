//! 数值采集、报告与可关闭的开发工作区。界面只消费诊断事实。

mod clock;
mod collect;
mod model;
mod observation;
mod plugin;
#[cfg(feature = "telemetry")]
mod render_timing;
mod report;
#[cfg(feature = "devtools")]
mod state;
#[cfg(feature = "telemetry")]
mod system;
#[cfg(all(test, feature = "devtools"))]
mod tests;
#[cfg(feature = "devtools")]
mod ui;

pub(crate) use clock::{DiagnosticsSet, FrameStamp};
pub(crate) use model::{
    CpuFrame, CpuMetric, FRAME_HISTORY, FlowSnapshot, RecoveryStage, WorkTotals,
};
#[cfg(test)]
pub(crate) use model::{FrameId, Telemetry, WorkWindow};
pub(crate) use plugin::{install_core, install_graphics};
pub(crate) use report::{ExitReportReceipt, install_exit_report};
#[cfg(feature = "telemetry")]
pub(crate) use system::{ShutdownHandle, ShutdownStatus, install as install_system};
