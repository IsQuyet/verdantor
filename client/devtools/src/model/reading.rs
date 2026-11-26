use std::time::Duration;

use serde::Serialize;

/// 诊断环形历史缓冲保留的最大源帧数量。
pub const FRAME_HISTORY: usize = 600;

/// 由诊断帧时钟在 First 创建，CPU 与提取复制同一编号，不使用回读时的帧号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FrameId(
    /// 单调递增的源帧序号。
    pub u64,
);

/// 读数或观测不可用时的显式原因，不以零值掩盖缺失或故障。
#[derive(Debug, Clone, Serialize)]
pub enum Unavailable {
    /// 尚未采集到有效样本。
    NotSampled,
    /// 诊断采集开关处于关闭状态。
    Disabled,
    /// 当前无可用的渲染设备或渲染子应用。
    NoRenderDevice,
    /// 对应指标在当前构建中未插桩。
    NotInstrumented,
    /// 该帧未执行根渲染图，未产生 GPU 计时区间。
    #[cfg(feature = "telemetry")]
    NotRendered,
    /// GPU 时间戳已提交但异步回读尚未完成。
    #[cfg(feature = "telemetry")]
    Pending,
    /// 所有 GPU 查询槽位均被未完成的回读占用，本帧跳过采样。
    #[cfg(feature = "telemetry")]
    PoolBusy,
    /// GPU 读回缓冲映射失败。
    #[cfg(any(feature = "telemetry", test))]
    MapFailed,
    /// GPU 返回的时间戳顺序非法（结束早于开始）。
    #[cfg(feature = "telemetry")]
    InvalidTimestampOrder,
    /// 渲染设备已重建，旧设备代际上的在途查询已作废。
    #[cfg(feature = "telemetry")]
    DeviceRecreated,
    /// 应用关闭时仍在途等待回读的 GPU 采样。
    #[cfg(any(feature = "telemetry", test))]
    PendingAtShutdown,
    /// 当前平台或后端不支持该观测能力及具体原因。
    #[cfg(feature = "telemetry")]
    Unsupported(String),
    /// 采集或编码过程中发生明确失败及原因描述。
    Failed(String),
}

impl Unavailable {
    #[cfg(feature = "ui")]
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
pub enum Reading<T> {
    /// 已取得的有效观测值（允许真实零值）。
    Value(T),
    /// 未能取得有效观测值及其原因。
    Unavailable(Unavailable),
}

impl<T> Default for Reading<T> {
    fn default() -> Self {
        Self::Unavailable(Unavailable::NotSampled)
    }
}

impl<T> Reading<T> {
    /// 若读数有效则返回内部值引用，否则返回 `None`。
    pub fn value(&self) -> Option<&T> {
        match self {
            Self::Value(value) => Some(value),
            Self::Unavailable(_) => None,
        }
    }
}

/// 时间相对本次诊断会话的单调起点，不受系统时钟校正影响。
#[derive(Debug, Clone, Serialize)]
pub struct Observed<T> {
    /// 采集完成时刻相对诊断会话起点的单调时间。
    pub at: Duration,
    /// 采集到的观测载荷。
    pub value: T,
}

/// 单一观测对象的基数状态。尚未观测、对象缺失与对象不唯一都不是默认事实。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub enum ContextFact<T> {
    /// 尚未完成本帧上下文观测。
    NotObserved,
    /// 查询目标实体在主世界中不存在。
    Missing,
    /// 查询目标实体在主世界中出现多个实例，无法唯一确定。
    Multiple,
    /// 存在唯一目标并已取得快照值。
    Value(T),
}

/// 主窗口在源帧主调度末尾的只读属性快照。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WindowContext {
    /// 窗口物理像素宽高 `[width, height]`。
    pub physical_size: [u32; 2],
    /// 窗口当前缩放系数。
    pub scale_factor: f32,
    /// 窗口当前是否拥有系统输入焦点。
    pub focused: bool,
}

/// 游戏相机在源帧主调度末尾的物理视口快照。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ViewportContext {
    /// 视口左上角物理像素坐标 `[x, y]`。
    pub physical_position: [u32; 2],
    /// 视口物理像素宽高 `[width, height]`。
    pub physical_size: [u32; 2],
    /// 视口深度范围 `[min, max]`。
    pub depth: [f32; 2],
}

/// 主游戏相机在源帧主调度末尾的激活与视口状态。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct GameCameraContext {
    /// 主游戏相机是否处于激活渲染状态。
    pub is_active: bool,
    /// None 保留 Camera 的全目标 viewport 语义，不猜测为零面积或沿用 UI 布局。
    pub viewport: Option<ViewportContext>,
}

/// 开发工作区 UI 在源帧的观测状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum UiState {
    /// 当前运行未安装开发工作区 UI。
    NotInstalled,
    /// 开发工作区 UI 已安装且当前处于关闭状态。
    Closed,
    /// 开发工作区 UI 已安装且当前处于打开状态。
    Open,
    /// 已安装 UI 但本帧未能完成有效更新。
    Unavailable,
}

/// 在源帧主调度末尾固定，只复制数值，不把窗口、相机或 UI 对象带入渲染线程。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FrameContext {
    /// 主窗口观测事实。
    pub window: ContextFact<WindowContext>,
    /// 主游戏相机观测事实。
    pub game_camera: ContextFact<GameCameraContext>,
    /// 开发工作区 UI 开闭与可用状态。
    pub ui: UiState,
}

impl FrameContext {
    /// 构造尚未观测上下文的占位记录。
    #[must_use]
    pub const fn unobserved() -> Self {
        Self {
            window: ContextFact::NotObserved,
            game_camera: ContextFact::NotObserved,
            ui: UiState::Unavailable,
        }
    }
}
