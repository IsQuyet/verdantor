use bevy::prelude::*;

use crate::{
    clock::FrameStamp,
    model::{CpuFrame, FlowSnapshot},
};

/// 标记客户端主游戏相机，供诊断采样观测视口与激活状态，并在工作区打开时裁剪输出区域。
#[derive(Component, Debug, Default, Clone, Copy)]
pub struct PrimaryGameCamera;

/// UI 只声明当前捕获情况，不拥有窗口焦点规则或游戏输入的最终结果。
#[derive(Debug, Clone, Copy)]
pub struct UiInputCapture {
    /// 当前是否可见渲染出游戏画面区域。
    pub game_view_visible: bool,
    /// UI 是否正在捕获键盘焦点或弹出菜单。
    pub keyboard_captured: bool,
    /// 当前是否允许游戏相机视角旋转手势。
    pub look_allowed: bool,
}

/// 没有 UI 或工作区关闭时为 `None`，所有构建仍经过同一套焦点检查。
#[derive(Debug, Clone, Copy, Default, Resource)]
pub struct UiInputRouting(
    /// 当前生效的 UI 输入捕获声明；工作区关闭或未安装 UI 时为 `None`。
    pub Option<UiInputCapture>,
);

/// 宿主将窗口焦点与 `UiInputRouting` 投影为游戏输入策略的系统集合。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub struct ProjectGameInput;

/// 客户端运行期向诊断采集提供的只读事实来源。
pub trait TelemetrySource: Resource {
    /// 生成当前源帧的主世界 CPU 耗时快照；未开启运行诊断时返回 `None`。
    fn cpu_frame(&self, stamp: FrameStamp) -> Option<CpuFrame>;
    /// 生成当前会话与场景的流式同步快照。
    fn flow_snapshot(
        &self,
        session: &replica::ClientSession,
        scene: Option<&render::NaturalScene>,
    ) -> Option<FlowSnapshot>;
    /// 返回当前活跃世界对应的显示域只读引用；世界退役期间为 `None`。
    fn display(&self) -> Option<&render::NaturalDisplay>;
    /// 返回确认副本主视图分组。
    fn replica_group(&self) -> replica::GroupId;
}
