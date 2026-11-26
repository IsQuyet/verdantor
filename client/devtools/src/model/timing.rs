use std::time::Duration;

use serde::Serialize;

use super::reading::{FrameContext, FrameId, Reading};

/// 客户端主世界与渲染线程可观测的 CPU 墙钟分段。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CpuMetric {
    /// 主世界单帧 `First` 到 `Last` 的完整墙钟区间。
    MainSchedule,
    /// 网络与服务端同步消息接收阶段耗时。
    Receive,
    /// 确认世界数据采纳到客户端副本的耗时。
    Adopt,
    /// 显示网格任务推进与提交耗时。
    MeshAdvance,
    /// 场景资源准备与安装耗时。
    ScenePrepare,
    /// UI 系统自身的墙钟段，不包括 egui 插件其余系统和 GPU 合成。
    DeveloperUi,
    /// 仅在一秒库存采样实际执行时存在，不代表全部诊断自耗。
    InventoryCollection,
    /// 渲染世界从主世界提取数据的墙钟耗时。
    RenderExtract,
    /// 流水渲染同步派发封装的墙钟耗时。
    RenderSyncDispatch,
    /// 渲染世界默认调度的墙钟耗时。
    RenderSchedule,
    /// 渲染准备窗口阶段的系统封套耗时。
    WindowPreparation,
    /// 渲染图提交阶段的系统封套耗时。
    SubmitPhase,
    /// 呈现调度阶段（当前构建未插桩）。
    Present,
}

impl CpuMetric {
    /// 所有 CPU 指标按索引顺序排列的静态切片。
    pub const ALL: [Self; 13] = [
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

    /// 返回用于报告与界面展示的英文语义标签。
    #[must_use]
    pub const fn label(self) -> &'static str {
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
    #[must_use]
    pub const fn instrumented(self) -> bool {
        matches!(
            (self, cfg!(feature = "ui"), cfg!(feature = "telemetry")),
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

    /// 返回当前指标在 `CpuFrame::spans` 中的固定数组下标。
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// 分项可嵌套或并行，不能把它们相加冒充整帧 CPU 执行时间。
#[derive(Debug, Clone, Serialize)]
pub struct CpuFrame {
    /// 源帧身份编号。
    pub id: FrameId,
    /// 源帧开始时刻相对诊断会话起点的单调时间。
    pub at: Duration,
    /// 源帧主调度末尾固定的窗口、相机与 UI 上下文。
    pub context: FrameContext,
    /// 与上一源帧开始时刻的帧间隔。
    pub interval: Option<Duration>,
    /// 各 `CpuMetric` 对应的墙钟耗时观测值。
    pub spans: [Option<Duration>; CpuMetric::ALL.len()],
}

impl CpuFrame {
    /// 构造指定源帧身份与时间、其余分项均为空的 `CpuFrame`。
    #[must_use]
    pub const fn empty(id: FrameId, at: Duration) -> Self {
        Self {
            id,
            at,
            context: FrameContext::unobserved(),
            interval: None,
            spans: [None; CpuMetric::ALL.len()],
        }
    }
}

/// GPU 时间戳测量所覆盖的渲染图边界语义。
#[derive(Debug, Clone, Copy, Serialize)]
pub enum GpuScope {
    /// 根渲染图的队列时间区间，不含图外上传与呈现，也不等于纯 GPU busy。
    RenderGraphQueueElapsed,
}

#[cfg(feature = "ui")]
impl GpuScope {
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::RenderGraphQueueElapsed => "GPU render graph queue elapsed",
        }
    }
}

/// 绑定到源帧身份的异步 GPU 时间戳观测记录。
#[derive(Debug, Clone, Serialize)]
pub struct GpuFrame {
    /// 触发本轮渲染的源帧身份编号。
    pub id: FrameId,
    /// 渲染子应用单调递增的渲染帧序号。
    pub render_frame: u64,
    /// 渲染设备生命周期代际序号。
    pub device_epoch: u64,
    /// 源帧开始时刻相对诊断会话起点的单调时间。
    pub at: Duration,
    /// 从源帧复制的窗口、相机与 UI 上下文。
    pub context: FrameContext,
    /// 本记录所采用的 GPU 测量作用域。
    pub scope: GpuScope,
    /// 同次标准 Pending 提交中的绘制命令区间，不含独立清屏、图外上传和呈现。
    pub draw_commands: Reading<Duration>,
    /// 完整根图跨提交队列区间，可能包含提交间空隙，不是 GPU busy。
    pub render_graph: Reading<Duration>,
}

/// 会话级 GPU 时间戳采样覆盖率与状态计数。
#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuSampling {
    /// 已尝试发起 GPU 时间戳采样的帧次数。
    pub attempted: u64,
    /// 两个作用域均成功回读并解码的样本数。
    pub measured: u64,
    /// 当前仍在等待回读完成的查询槽位数。
    pub pending: usize,
    /// 因查询池槽位全忙而跳过的采样次数。
    pub skipped_busy: u64,
    /// 回读或解码失败的样本数。
    pub failed: u64,
    /// 因环形历史队列满而被挤出的 GPU 记录数。
    pub dropped: u64,
    /// 回读到达时源 CPU 帧已滚出历史窗口的孤立样本数。
    pub orphaned: u64,
}

/// 具名 GPU 渲染通道的耗时读数。
#[derive(Debug, Clone, Serialize)]
pub struct GpuPass {
    /// 通道名称。
    pub name: String,
    /// 原诊断接口不能关联主帧时保留 None，不猜测对应帧。
    pub frame: Option<FrameId>,
    /// 该通道测得的 GPU 耗时。
    pub elapsed: Duration,
}
