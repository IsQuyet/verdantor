use bevy::{camera::Viewport, prelude::Resource};
use bevy_egui::egui;
use egui_dock::{DockState, NodeIndex};

use super::model::{CpuMetric, Telemetry};

/// UI 向正式报告输出路径发出的请求，不定义另一套诊断文件格式。
#[derive(Default, Resource)]
pub(crate) struct UiActions {
    export_report: bool,
}

impl UiActions {
    /// 取走待处理的导出请求。同一帧内的重复点击合并为一次请求。
    pub(crate) fn take_export_report_request(&mut self) -> bool {
        std::mem::take(&mut self.export_report)
    }

    pub(super) fn request_export_report(&mut self) {
        self.export_report = true;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ToolTab {
    Game,
    Performance,
    CpuMemory,
    GpuMemory,
    Streaming,
}

impl ToolTab {
    pub(crate) const ALL: [Self; 5] = [
        Self::Game,
        Self::Performance,
        Self::CpuMemory,
        Self::GpuMemory,
        Self::Streaming,
    ];

    pub(crate) const fn title(self) -> &'static str {
        match self {
            Self::Game => "Game",
            Self::Performance => "Performance",
            Self::CpuMemory => "CPU Memory",
            Self::GpuMemory => "GPU Memory",
            Self::Streaming => "Streaming",
        }
    }
}

pub(crate) struct SavedGameCamera {
    pub(crate) viewport: Option<Viewport>,
    pub(crate) is_active: bool,
}

/// 右键转向手势的起点，不因悬停跨越面板而转移所有权。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum PointerOrigin {
    #[default]
    None,
    Game,
    Tools,
}

/// 仅持有工作区布局、交互状态与同型的冻结显示副本，不采集或拥有世界事实。
#[derive(Resource)]
pub(crate) struct WorkspaceState {
    pub(crate) open: bool,
    pub(crate) dock: DockState<ToolTab>,
    pub(crate) frozen: Option<Box<Telemetry>>,
    pub(crate) cpu_metric: CpuMetric,
    pub(crate) sample_table: bool,
    pub(crate) game_rect: Option<egui::Rect>,
    pub(crate) game_press: Option<egui::PointerButton>,
    pub(crate) pointer_origin: PointerOrigin,
    pub(crate) saved_camera: Option<SavedGameCamera>,
}

impl WorkspaceState {
    pub(crate) fn new(initially_open: bool) -> Self {
        Self {
            open: initially_open,
            dock: default_layout(),
            frozen: None,
            cpu_metric: CpuMetric::MainSchedule,
            sample_table: false,
            game_rect: None,
            game_press: None,
            pointer_origin: PointerOrigin::None,
            saved_camera: None,
        }
    }

    pub(crate) fn reset_layout(&mut self) {
        self.dock = default_layout();
    }

    pub(crate) fn open_tab(&mut self, tab: ToolTab) {
        if let Some(path) = self.dock.find_tab(&tab) {
            if let Err(error) = self.dock.set_active_tab(path) {
                bevy::log::warn!("开发工作区无法激活已有标签：{error:?}");
            }
        } else {
            self.dock.push_to_focused_leaf(tab);
        }
    }

    pub(crate) fn toggle_freeze(&mut self, telemetry: &Telemetry) {
        self.frozen = if self.frozen.is_some() {
            None
        } else {
            Some(Box::new(telemetry.clone()))
        };
    }

    pub(crate) fn clear_history(&mut self, telemetry: &mut Telemetry) {
        telemetry.clear_history();
        if let Some(frozen) = &mut self.frozen {
            frozen.clear_history();
        }
    }
}

fn default_layout() -> DockState<ToolTab> {
    let mut dock = DockState::new(vec![ToolTab::Game]);
    dock.main_surface_mut().split_right(
        NodeIndex::root(),
        0.62,
        vec![
            ToolTab::Performance,
            ToolTab::CpuMemory,
            ToolTab::GpuMemory,
            ToolTab::Streaming,
        ],
    );
    dock
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use system_memory::ProcessMemory;

    use super::*;
    use crate::model::{CpuFrame, FrameId, Observed, Reading};

    // 未请求工作区时初始状态保持关闭。
    #[test]
    fn workspace_starts_closed_when_not_requested() {
        assert!(!WorkspaceState::new(false).open);
    }

    // 默认布局恰好包含每一种工具页签。
    #[test]
    fn default_layout_contains_one_of_each_tool_tab() {
        let workspace = WorkspaceState::new(false);
        assert_eq!(workspace.dock.iter_all_tabs().count(), ToolTab::ALL.len());
        for tab in ToolTab::ALL {
            assert!(workspace.dock.find_tab(&tab).is_some());
        }
    }

    // 重复打开已有页签保持页签总数不变。
    #[test]
    fn opening_existing_tab_does_not_duplicate_it() {
        let mut workspace = WorkspaceState::new(false);
        workspace.open_tab(ToolTab::Performance);
        workspace.open_tab(ToolTab::Performance);
        assert_eq!(workspace.dock.iter_all_tabs().count(), ToolTab::ALL.len());
    }

    // 已关闭的工具页签可以通过菜单重新打开。
    #[test]
    fn closed_tab_can_be_reopened_from_menu() {
        let mut workspace = WorkspaceState::new(false);
        let path = workspace.dock.find_tab(&ToolTab::Streaming).unwrap();
        workspace.dock.remove_tab(path);
        workspace.open_tab(ToolTab::Streaming);
        assert!(workspace.dock.find_tab(&ToolTab::Streaming).is_some());
    }

    // 重置布局恢复完整工具页签集合。
    #[test]
    fn resetting_layout_restores_all_tabs() {
        let mut workspace = WorkspaceState::new(false);
        let path = workspace.dock.find_tab(&ToolTab::CpuMemory).unwrap();
        workspace.dock.remove_tab(path);
        workspace.reset_layout();
        assert_eq!(workspace.dock.iter_all_tabs().count(), ToolTab::ALL.len());
    }

    // 实时遥测推进时，冻结视图保留冻结时的帧快照。
    #[test]
    fn freeze_keeps_the_display_snapshot_while_live_telemetry_advances() {
        let mut telemetry = Telemetry::default();
        telemetry.push_cpu(CpuFrame::empty(FrameId(10), Duration::ZERO));
        let mut workspace = WorkspaceState::new(true);
        workspace.toggle_freeze(&telemetry);
        telemetry.push_cpu(CpuFrame::empty(FrameId(11), Duration::from_millis(16)));
        assert_eq!(
            workspace.frozen.as_ref().unwrap().cpu.back().unwrap().id,
            FrameId(10)
        );
        assert_eq!(telemetry.cpu.back().unwrap().id, FrameId(11));
    }

    // 清空历史同时移除实时与冻结帧记录，并保留当前内存读数。
    #[test]
    fn clear_removes_live_and_frozen_history_without_clearing_current_memory() {
        let mut telemetry = Telemetry::default();
        telemetry.push_cpu(CpuFrame::empty(FrameId(10), Duration::ZERO));
        telemetry.process = Reading::Value(Observed {
            at: Duration::ZERO,
            value: ProcessMemory {
                working_set: 123,
                private_commit: 456,
                peak_working_set: 789,
                virtual_bytes: 1_000,
            },
        });
        let mut workspace = WorkspaceState::new(true);
        workspace.toggle_freeze(&telemetry);
        workspace.clear_history(&mut telemetry);
        assert!(telemetry.cpu.is_empty());
        assert!(workspace.frozen.as_ref().unwrap().cpu.is_empty());
        assert_eq!(telemetry.process.value().unwrap().value.working_set, 123);
    }

    // 重复导出请求合并为一次可消费的动作。
    #[test]
    fn export_requests_are_taken_once_and_coalesce() {
        let mut actions = UiActions::default();
        actions.request_export_report();
        actions.request_export_report();
        assert!(actions.take_export_report_request());
        assert!(!actions.take_export_report_request());
    }
}
