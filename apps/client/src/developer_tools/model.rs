use std::{collections::VecDeque, time::Duration};

use bevy::prelude::Resource;
use serde::Serialize;

pub(crate) const FRAME_HISTORY: usize = 600;

/// 由诊断帧时钟在 First 创建，CPU 与提取复制同一编号，不使用回读时的帧号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) struct FrameId(pub u64);

#[derive(Debug, Clone, Serialize)]
pub(crate) enum Unavailable {
    NotSampled,
    Disabled,
    NoRenderDevice,
    NotInstrumented,
    #[cfg(feature = "telemetry")]
    NotRendered,
    #[cfg(feature = "telemetry")]
    Pending,
    #[cfg(feature = "telemetry")]
    PoolBusy,
    #[cfg(any(feature = "telemetry", test))]
    MapFailed,
    #[cfg(feature = "telemetry")]
    InvalidTimestampOrder,
    #[cfg(feature = "telemetry")]
    DeviceRecreated,
    #[cfg(any(feature = "telemetry", test))]
    PendingAtShutdown,
    #[cfg(feature = "telemetry")]
    Unsupported(String),
    Failed(String),
}

impl Unavailable {
    #[cfg(feature = "devtools")]
    pub(crate) fn description(&self) -> &str {
        match self {
            Self::NotSampled => "Waiting for a sample",
            Self::Disabled => "Collection disabled",
            Self::NoRenderDevice => "No render device",
            Self::NotInstrumented => "Not instrumented",
            Self::NotRendered => "No render graph for this frame",
            Self::Pending => "GPU result pending",
            Self::PoolBusy => "Skipped: all GPU query slots are busy",
            Self::MapFailed => "GPU result mapping failed",
            Self::InvalidTimestampOrder => "Invalid GPU timestamp order",
            Self::DeviceRecreated => "Render device was recreated",
            Self::PendingAtShutdown => "GPU result still pending at shutdown",
            Self::Unsupported(reason) | Self::Failed(reason) => reason,
        }
    }
}

/// 缺样和真实零值分开建模。操作系统和设备数据也不能用默认零掩盖失败。
#[derive(Debug, Clone, Serialize)]
pub(crate) enum Reading<T> {
    Value(T),
    Unavailable(Unavailable),
}

impl<T> Default for Reading<T> {
    fn default() -> Self {
        Self::Unavailable(Unavailable::NotSampled)
    }
}

impl<T> Reading<T> {
    #[cfg(any(feature = "devtools", test))]
    pub(crate) fn value(&self) -> Option<&T> {
        match self {
            Self::Value(value) => Some(value),
            Self::Unavailable(_) => None,
        }
    }
}

/// 时间相对本次诊断会话的单调起点，不受系统时钟校正影响。
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Observed<T> {
    pub at: Duration,
    pub value: T,
}

/// 单一观测对象的基数状态。尚未观测、对象缺失与对象不唯一都不是默认事实。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) enum ContextFact<T> {
    NotObserved,
    Missing,
    Multiple,
    Value(T),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct WindowContext {
    pub physical_size: [u32; 2],
    pub scale_factor: f32,
    pub focused: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct ViewportContext {
    pub physical_position: [u32; 2],
    pub physical_size: [u32; 2],
    pub depth: [f32; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct GameCameraContext {
    pub is_active: bool,
    /// None 保留 Camera 的全目标 viewport 语义，不猜测为零面积或沿用 UI 布局。
    pub viewport: Option<ViewportContext>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) enum UiState {
    NotInstalled,
    Closed,
    Open,
    Unavailable,
}

/// 在源帧主调度末尾固定，只复制数值，不把窗口、相机或 UI 对象带入渲染线程。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct FrameContext {
    pub window: ContextFact<WindowContext>,
    pub game_camera: ContextFact<GameCameraContext>,
    pub ui: UiState,
}

impl FrameContext {
    pub(crate) const fn unobserved() -> Self {
        Self {
            window: ContextFact::NotObserved,
            game_camera: ContextFact::NotObserved,
            ui: UiState::Unavailable,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) enum CpuMetric {
    MainSchedule,
    Receive,
    Adopt,
    MeshAdvance,
    ScenePrepare,
    /// UI 系统自身的墙钟段，不包括 egui 插件其余系统和 GPU 合成。
    DeveloperUi,
    /// 仅在一秒库存采样实际执行时存在，不代表全部诊断自耗。
    InventoryCollection,
    RenderExtract,
    RenderSyncDispatch,
    RenderSchedule,
    WindowPreparation,
    SubmitPhase,
    Present,
}

impl CpuMetric {
    pub(crate) const ALL: [Self; 13] = [
        Self::MainSchedule,
        Self::Receive,
        Self::Adopt,
        Self::MeshAdvance,
        Self::ScenePrepare,
        Self::DeveloperUi,
        Self::InventoryCollection,
        Self::RenderExtract,
        Self::RenderSyncDispatch,
        Self::RenderSchedule,
        Self::WindowPreparation,
        Self::SubmitPhase,
        Self::Present,
    ];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::MainSchedule => "Main schedule (wall)",
            Self::Receive => "Receive (wall)",
            Self::Adopt => "Adopt confirmed data (wall)",
            Self::MeshAdvance => "Mesh results / requests (wall)",
            Self::ScenePrepare => "Scene prepare / install (wall)",
            Self::DeveloperUi => "Developer UI work (wall, partial observation cost)",
            Self::InventoryCollection => "Inventory collection (wall, 1 s cadence)",
            Self::RenderExtract => "Render extraction (wall)",
            Self::RenderSyncDispatch => "Render sync / dispatch (wall)",
            Self::RenderSchedule => "Render default schedule (wall)",
            Self::WindowPreparation => "Window preparation (system envelope)",
            Self::SubmitPhase => "Render graph submit phase (envelope)",
            Self::Present => "Present scheduling (not instrumented)",
        }
    }

    /// 当前构建是否包含此指标的生产记录点，与本帧是否已取得样本分开。
    pub(crate) const fn instrumented(self) -> bool {
        matches!(
            (
                self,
                cfg!(feature = "devtools"),
                cfg!(feature = "telemetry")
            ),
            (
                Self::MainSchedule
                    | Self::Receive
                    | Self::Adopt
                    | Self::MeshAdvance
                    | Self::ScenePrepare
                    | Self::InventoryCollection,
                _,
                _
            ) | (Self::DeveloperUi, true, _)
                | (
                    Self::RenderExtract
                        | Self::RenderSyncDispatch
                        | Self::RenderSchedule
                        | Self::WindowPreparation
                        | Self::SubmitPhase,
                    _,
                    true
                )
        )
    }

    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

/// 分项可嵌套或并行，不能把它们相加冒充整帧 CPU 执行时间。
#[derive(Debug, Clone, Serialize)]
pub(crate) struct CpuFrame {
    pub id: FrameId,
    pub at: Duration,
    pub context: FrameContext,
    pub interval: Option<Duration>,
    pub spans: [Option<Duration>; CpuMetric::ALL.len()],
}

impl CpuFrame {
    pub(crate) const fn empty(id: FrameId, at: Duration) -> Self {
        Self {
            id,
            at,
            context: FrameContext::unobserved(),
            interval: None,
            spans: [None; CpuMetric::ALL.len()],
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) enum GpuScope {
    /// 根渲染图的队列时间区间，不含图外上传与呈现，也不等于纯 GPU busy。
    #[cfg(any(feature = "telemetry", test))]
    RenderGraphQueueElapsed,
}

#[cfg(feature = "devtools")]
impl GpuScope {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::RenderGraphQueueElapsed => "GPU render graph queue elapsed",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GpuFrame {
    pub id: FrameId,
    pub render_frame: u64,
    pub device_epoch: u64,
    pub at: Duration,
    pub context: FrameContext,
    pub scope: GpuScope,
    /// 同次标准 Pending 提交中的绘制命令区间，不含独立清屏、图外上传和呈现。
    pub draw_commands: Reading<Duration>,
    /// 完整根图跨提交队列区间，可能包含提交间空隙，不是 GPU busy。
    pub render_graph: Reading<Duration>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct GpuSampling {
    pub attempted: u64,
    pub measured: u64,
    pub pending: usize,
    pub skipped_busy: u64,
    pub failed: u64,
    pub dropped: u64,
    pub orphaned: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GpuPass {
    pub name: String,
    /// 原诊断接口不能关联主帧时保留 None，不猜测对应帧。
    pub frame: Option<FrameId>,
    pub elapsed: Duration,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ProcessMemory {
    pub working_set: u64,
    pub private_commit: u64,
    pub peak_working_set: u64,
    pub virtual_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GpuAdapterMemory {
    pub instance: String,
    pub dedicated: u64,
    pub shared: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) enum MemoryBasis {
    ReachablePayload,
    CpuSceneAsset,
    GpuLogicalPayload,
}

#[cfg(feature = "devtools")]
impl MemoryBasis {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::ReachablePayload => "Reachable payload / budget accounting",
            Self::CpuSceneAsset => "CPU asset payload (not VRAM)",
            Self::GpuLogicalPayload => "Logical GPU resource payload",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct MemoryLine {
    pub name: String,
    pub bytes: Reading<u64>,
    pub basis: MemoryBasis,
}

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct PayloadMemory {
    pub lines: Vec<MemoryLine>,
    pub display_accounted_total: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GpuAllocationGroup {
    pub name: String,
    pub bytes: u64,
    pub allocations: usize,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct GpuAllocatorMemory {
    pub allocated: u64,
    pub reserved: u64,
    pub groups: Vec<GpuAllocationGroup>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct WorkTotals {
    pub adopted: u64,
    pub mesh_submitted: u64,
    pub mesh_installed: u64,
    pub mesh_stale: u64,
    pub scene_prepared: u64,
    pub scene_installed: u64,
    pub scene_removed: u64,
    pub scene_submitted_bytes: u64,
}

/// 连接恢复的只读采样阶段，结束状态同时保留在应用的具体故障诊断中。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) enum RecoveryStage {
    Online,
    WaitingForSlot,
    WaitingForConfirmation,
    Ended,
}

#[cfg(feature = "devtools")]
impl RecoveryStage {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Online => "Online",
            Self::WaitingForSlot => "Waiting for admission",
            Self::WaitingForConfirmation => "Waiting for confirmed display",
            Self::Ended => "Ended",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct FlowSnapshot {
    pub current_session: String,
    pub recovery_stage: RecoveryStage,
    pub applied_projection_session: Option<String>,
    pub requested_subscription: Option<u64>,
    pub adopted_subscription: Option<u64>,
    pub center: Option<[i64; 3]>,
    pub requested_meters: f64,
    pub mesher: String,
    pub display_targets: usize,
    pub confirmed_chunks: usize,
    pub staged_chunks: usize,
    pub cpu_meshes: usize,
    pub scene_nonempty_groups: usize,
    pub in_flight: usize,
    pub waiting: usize,
    pub blocked: usize,
    pub retired_groups: usize,
    pub pending_scene: bool,
    pub scene_blocked: usize,
    pub totals: WorkTotals,
}

/// 两次低频观测之间的工作增量，速率由该窗口唯一推导，不按 UI 帧数估算。
#[derive(Debug, Clone, Serialize)]
pub(crate) struct WorkWindow {
    pub duration: Duration,
    pub completed: WorkTotals,
}

impl WorkWindow {
    pub(crate) fn between(
        previous_at: Duration,
        old: &WorkTotals,
        current_at: Duration,
        new: &WorkTotals,
    ) -> Option<Self> {
        let duration = current_at.checked_sub(previous_at)?;
        if duration.is_zero() {
            return None;
        }
        Some(Self {
            duration,
            completed: WorkTotals {
                adopted: new.adopted.checked_sub(old.adopted)?,
                mesh_submitted: new.mesh_submitted.checked_sub(old.mesh_submitted)?,
                mesh_installed: new.mesh_installed.checked_sub(old.mesh_installed)?,
                mesh_stale: new.mesh_stale.checked_sub(old.mesh_stale)?,
                scene_prepared: new.scene_prepared.checked_sub(old.scene_prepared)?,
                scene_installed: new.scene_installed.checked_sub(old.scene_installed)?,
                scene_removed: new.scene_removed.checked_sub(old.scene_removed)?,
                scene_submitted_bytes: new
                    .scene_submitted_bytes
                    .checked_sub(old.scene_submitted_bytes)?,
            },
        })
    }
}

/// 仅保存数值和有限历史，不保留世界快照、Mesh、纹理或设备句柄。
#[derive(Clone, Resource, Serialize)]
pub(crate) struct Telemetry {
    pub at: Duration,
    pub cpu: VecDeque<CpuFrame>,
    pub gpu: VecDeque<GpuFrame>,
    pub gpu_passes: Reading<Vec<GpuPass>>,
    pub process: Reading<Observed<ProcessMemory>>,
    pub gpu_process: Reading<Observed<Vec<GpuAdapterMemory>>>,
    pub payload: Reading<Observed<PayloadMemory>>,
    pub gpu_allocator: Reading<Observed<GpuAllocatorMemory>>,
    pub gpu_logical: Vec<MemoryLine>,
    pub flow: Reading<Observed<FlowSnapshot>>,
    pub flow_window: Reading<Observed<WorkWindow>>,
    pub gpu_status: Reading<()>,
    pub gpu_sampling: GpuSampling,
    pub export_status: Reading<String>,
}

impl Default for Telemetry {
    fn default() -> Self {
        Self {
            at: Duration::ZERO,
            cpu: VecDeque::with_capacity(FRAME_HISTORY),
            gpu: VecDeque::with_capacity(FRAME_HISTORY),
            gpu_passes: Reading::Unavailable(Unavailable::NotInstrumented),
            process: Reading::default(),
            gpu_process: Reading::default(),
            payload: Reading::default(),
            gpu_allocator: Reading::default(),
            gpu_logical: Vec::new(),
            flow: Reading::default(),
            flow_window: Reading::default(),
            gpu_status: Reading::default(),
            gpu_sampling: GpuSampling::default(),
            export_status: Reading::default(),
        }
    }
}

impl Telemetry {
    pub(crate) fn push_cpu(&mut self, frame: CpuFrame) {
        if self.cpu.back().is_some_and(|old| old.id == frame.id) {
            self.cpu.pop_back();
        }
        if self.cpu.len() == FRAME_HISTORY {
            self.cpu.pop_front();
        }
        self.cpu.push_back(frame);
    }

    #[cfg(any(feature = "telemetry", test))]
    pub(crate) fn push_gpu(&mut self, frame: GpuFrame) {
        if let Some(index) = self.gpu.iter().position(|old| old.id == frame.id) {
            self.gpu[index] = frame;
            return;
        }
        if self.gpu.len() == FRAME_HISTORY {
            self.gpu.pop_front();
        }
        self.gpu.push_back(frame);
    }

    #[cfg(feature = "devtools")]
    pub(crate) fn clear_history(&mut self) {
        self.cpu.clear();
        self.gpu.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 固定历史上限，诊断会话时长不能决定保有内存量。
    #[test]
    fn frame_history_retains_only_the_bounded_tail() {
        let mut telemetry = Telemetry::default();
        for id in 0..1_000 {
            telemetry.push_cpu(CpuFrame::empty(FrameId(id), Duration::ZERO));
        }
        assert_eq!(telemetry.cpu.len(), FRAME_HISTORY);
        assert_eq!(telemetry.cpu.front().unwrap().id, FrameId(400));
        assert_eq!(telemetry.cpu.back().unwrap().id, FrameId(999));
    }

    // 异步回读更新源帧，不能绑定到最近主帧或重复插入同一帧。
    #[test]
    fn asynchronous_gpu_samples_keep_their_source_frame() {
        let mut telemetry = Telemetry::default();
        telemetry.push_cpu(CpuFrame::empty(FrameId(12), Duration::ZERO));
        for id in [8, 9, 8] {
            telemetry.push_gpu(GpuFrame {
                id: FrameId(id),
                render_frame: id,
                device_epoch: 1,
                at: Duration::ZERO,
                context: FrameContext::unobserved(),
                scope: GpuScope::RenderGraphQueueElapsed,
                draw_commands: Reading::Value(Duration::from_millis(1)),
                render_graph: Reading::Value(Duration::from_millis(2)),
            });
        }
        assert_eq!(telemetry.gpu.len(), 2);
        assert_eq!(telemetry.gpu[0].id, FrameId(8));
        assert_eq!(telemetry.cpu.back().unwrap().id, FrameId(12));
    }

    // 工作窗口保留准确增量和时长，并拒绝累计值或时间回退及零时长。
    #[test]
    fn work_window_preserves_exact_deltas_and_rejects_regression() {
        let old = WorkTotals {
            mesh_installed: 10,
            scene_submitted_bytes: 100,
            ..WorkTotals::default()
        };
        let new = WorkTotals {
            mesh_installed: 17,
            scene_submitted_bytes: 600,
            ..WorkTotals::default()
        };
        let at = Duration::from_secs(2);
        let window = WorkWindow::between(at, &old, at + Duration::from_millis(500), &new).unwrap();
        assert_eq!(window.duration, Duration::from_millis(500));
        assert_eq!(window.completed.mesh_installed, 7);
        assert_eq!(window.completed.scene_submitted_bytes, 500);
        assert!(WorkWindow::between(at, &old, at, &new).is_none());
        assert!(WorkWindow::between(at, &new, at + Duration::from_secs(1), &old).is_none());
        assert!(WorkWindow::between(at, &old, Duration::ZERO, &new).is_none());
    }

    // 真零值保留为测量值，禁用、缺样和采样错误不会伪装成零。
    #[test]
    fn unavailable_readings_are_distinct_from_real_zero() {
        assert_eq!(Reading::Value(0_u64).value(), Some(&0));
        let missing: Reading<u64> = Reading::Unavailable(Unavailable::Disabled);
        assert!(missing.value().is_none());
    }
}
