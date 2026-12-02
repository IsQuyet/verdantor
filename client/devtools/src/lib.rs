//! 数值采集、报告与可关闭的开发工作区。界面只消费诊断事实。

mod clock;
mod collect;
mod contract;
mod model;
mod observation;
mod plugin;
#[cfg(feature = "telemetry")]
mod render_timing;
mod report;
#[cfg(feature = "ui")]
mod state;
#[cfg(feature = "telemetry")]
mod system;
#[cfg(all(test, feature = "ui"))]
mod tests;
#[cfg(feature = "ui")]
mod ui;

pub use clock::{DiagnosticsSet, FrameStamp};
pub use contract::{
    CollectDeveloperInput, MeshSelection, PrimaryGameCamera, ProjectGameInput, TelemetrySource,
    UiInputCapture, UiInputRouting,
};
pub use model::{
    ContextFact, CpuFrame, CpuMetric, FRAME_HISTORY, FlowSnapshot, FrameContext, FrameId,
    GameCameraContext, GpuAdapterMemory, GpuAllocationGroup, GpuAllocatorMemory, GpuFrame, GpuPass,
    GpuSampling, GpuScope, MemoryBasis, MemoryLine, Observed, PayloadMemory, ProcessMemory,
    Reading, RecoveryStage, Telemetry, UiState, Unavailable, ViewportContext, WindowContext,
    WorkTotals, WorkWindow,
};
pub use plugin::{install_core, install_graphics};
pub use report::{ExitReportReceipt, install_exit_report};
#[cfg(feature = "telemetry")]
pub use system::{ShutdownHandle, ShutdownStatus, install as install_system};
