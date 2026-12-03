use bevy::prelude::*;
use terrain_display::NaturalView;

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

/// 开发工作区投影本帧 UI 捕获声明的系统集合。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub struct CollectDeveloperInput;

/// 宿主将窗口焦点与 `UiInputRouting` 投影为游戏输入策略的系统集合。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, SystemSet)]
pub struct ProjectGameInput;

/// 工作区的网格算法选择能力。宿主提供名称和正在使用的模式，回收 UI 请求。
#[derive(Resource)]
pub struct MeshSelection {
    pub(crate) choices: Vec<(&'static str, NaturalView)>,
    pub(crate) current: Option<NaturalView>,
    requested: Option<NaturalView>,
}

impl MeshSelection {
    /// 用宿主支持的固定选项装配选择器。
    pub fn new(choices: impl IntoIterator<Item = (&'static str, NaturalView)>) -> Self {
        Self {
            choices: choices.into_iter().collect(),
            current: None,
            requested: None,
        }
    }

    /// 更新当前真正采用的算法；没有活跃显示时允许传入 `None`。
    pub const fn publish(&mut self, current: Option<NaturalView>) {
        self.current = current;
    }

    /// 提交一个本选择器支持的算法请求，由显示所有者在下次推进时处理。
    pub fn request(&mut self, mode: NaturalView) {
        if self.choices.iter().any(|(_, choice)| *choice == mode) {
            self.requested = Some(mode);
        }
    }

    /// 收取最新请求；未收到请求时返回 `None`。
    pub const fn take_request(&mut self) -> Option<NaturalView> {
        self.requested.take()
    }
}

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
    fn display(&self) -> Option<&terrain_display::NaturalDisplay>;
    /// 返回确认副本主视图分组。
    fn replica_group(&self) -> replica::GroupId;
}
