//! 客户端诊断观测模型：固定容量历史、缺样显式建模与跨域只读快照。

mod reading;
mod snapshot;
mod telemetry;
mod timing;

pub use reading::{
    ContextFact, FRAME_HISTORY, FrameContext, FrameId, GameCameraContext, Observed, Reading,
    UiState, Unavailable, ViewportContext, WindowContext,
};
pub use snapshot::{
    FlowSnapshot, GpuAllocationGroup, GpuAllocatorMemory, MemoryBasis, MemoryLine, PayloadMemory,
    RecoveryStage, WorkTotals, WorkWindow,
};
pub use telemetry::Telemetry;
pub use timing::{CpuFrame, CpuMetric, GpuFrame, GpuPass, GpuSampling, GpuScope};
