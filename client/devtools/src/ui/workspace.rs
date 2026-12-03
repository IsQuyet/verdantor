use bevy_egui::egui;
use egui_dock::{DockArea, TabViewer};
use terrain_display::NaturalView;

use super::super::{
    contract::MeshSelection,
    model::{CpuMetric, Reading, Telemetry, Unavailable},
    state::{ToolTab, UiActions, WorkspaceState},
};
use super::panels::{cpu_memory_panel, gpu_memory_panel, performance_panel, streaming_panel};

#[derive(Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "标记本帧互相独立且可同时发生的 UI 动作，布局重跑后统一执行一次"
)]
pub(super) struct FrameActions {
    pub freeze: bool,
    pub clear_history: bool,
    pub reset_layout: bool,
    pub open_tab: Option<ToolTab>,
    pub close: bool,
    pub export_report: bool,
    pub mesh: Option<NaturalView>,
}

pub(super) fn apply_frame_actions(
    state: &mut WorkspaceState,
    telemetry: &mut Telemetry,
    actions: &mut UiActions,
    frame: &FrameActions,
) {
    if frame.freeze {
        state.toggle_freeze(telemetry);
    }
    if frame.clear_history {
        state.clear_history(telemetry);
    }
    if frame.reset_layout {
        state.reset_layout();
    }
    if let Some(tab) = frame.open_tab {
        state.open_tab(tab);
    }
    if frame.export_report {
        actions.request_export_report();
    }
    if frame.close {
        state.open = false;
    }
}

pub(super) fn draw_workspace(
    root: &mut egui::Ui,
    state: &mut WorkspaceState,
    telemetry: &Telemetry,
    mesh: Option<&MeshSelection>,
    actions: &mut FrameActions,
) {
    egui::Panel::top("developer_menu").show(root, |ui| {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("Workspace", |ui| {
                if ui.button("Reset layout").clicked() {
                    actions.reset_layout = true;
                    ui.close();
                }
                if ui.button("Close debugging    F3 / Esc").clicked() {
                    actions.close = true;
                    ui.close();
                }
            });
            ui.menu_button("Panels", |ui| {
                for tab in ToolTab::ALL {
                    let present = state.dock.find_tab(&tab).is_some();
                    if ui.selectable_label(present, tab.title()).clicked() {
                        actions.open_tab = Some(tab);
                        ui.close();
                    }
                }
            });
            if let Some(mesh) = mesh {
                ui.menu_button("Mesher", |ui| {
                    ui.add_enabled_ui(mesh.current.is_some(), |ui| {
                        for &(label, mode) in &mesh.choices {
                            if ui.selectable_label(mesh.current == Some(mode), label).clicked() {
                                actions.mesh = Some(mode);
                                ui.close();
                            }
                        }
                    });
                });
            }
            ui.menu_button("Telemetry", |ui| {
                let mut frozen = state.frozen.is_some();
                if ui
                    .checkbox(&mut frozen, "Freeze display")
                    .on_hover_text("Only freezes the displayed telemetry snapshot. The world keeps running.")
                    .changed()
                {
                    actions.freeze = true;
                    ui.close();
                }
                if ui
                    .button("Clear history")
                    .on_hover_text("Clears numeric CPU/GPU sample history only. Current values and the world are unchanged.")
                    .clicked()
                {
                    actions.clear_history = true;
                    ui.close();
                }
                if ui
                    .button("Export live report")
                    .on_hover_text("Requests the shared report writer. Export uses live telemetry even while the display is frozen.")
                    .clicked()
                {
                    actions.export_report = true;
                    ui.close();
                }
                ui.separator();
                match &telemetry.export_status {
                    Reading::Value(path) => {
                        ui.label("Last report saved");
                        ui.monospace(path);
                    }
                    Reading::Unavailable(Unavailable::NotSampled) => {
                        ui.weak("No report exported yet");
                    }
                    Reading::Unavailable(reason) => {
                        ui.label("Last export not written");
                        ui.label(reason.description());
                    }
                }
            });
            ui.separator();
            ui.weak(if state.frozen.is_some() { "FROZEN DISPLAY" } else { "LIVE" });
            export_status_summary(ui, &telemetry.export_status);
        });
    });
    let telemetry = state.frozen.as_deref().unwrap_or(telemetry);
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE)
        .show(root, |ui| {
            let mut viewer = ToolViewer {
                telemetry,
                cpu_metric: &mut state.cpu_metric,
                sample_table: &mut state.sample_table,
                game_rect: &mut state.game_rect,
                game_press: &mut state.game_press,
            };
            DockArea::new(&mut state.dock)
                .show_leaf_close_all_buttons(false)
                .show_add_buttons(false)
                .tab_context_menus(false)
                .show_inside(ui, &mut viewer);
        });
}

fn export_status_summary(ui: &mut egui::Ui, status: &Reading<String>) {
    match status {
        Reading::Value(path) => {
            ui.separator();
            ui.label("Last report saved").on_hover_text(path);
        }
        Reading::Unavailable(Unavailable::NotSampled) => {}
        Reading::Unavailable(reason) => {
            ui.separator();
            ui.label("Last export not written")
                .on_hover_text(reason.description());
        }
    }
}

struct ToolViewer<'a> {
    telemetry: &'a Telemetry,
    cpu_metric: &'a mut CpuMetric,
    sample_table: &'a mut bool,
    game_rect: &'a mut Option<egui::Rect>,
    game_press: &'a mut Option<egui::PointerButton>,
}

impl TabViewer for ToolViewer<'_> {
    type Tab = ToolTab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::new(("developer_tab", *tab))
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn is_closeable(&self, tab: &Self::Tab) -> bool {
        *tab != ToolTab::Game
    }

    fn allowed_in_windows(&self, _tab: &mut Self::Tab) -> bool {
        false
    }

    fn clear_background(&self, tab: &Self::Tab) -> bool {
        *tab != ToolTab::Game
    }

    fn scroll_bars(&self, _tab: &Self::Tab) -> [bool; 2] {
        [false, false]
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        if *tab == ToolTab::Game {
            let rect = ui.available_rect_before_wrap();
            // 由 egui 的非焦点拖动响应捕获手势，不把“当前悬停”当作持续所有权。
            let response = ui.allocate_rect(rect, egui::Sense::DRAG);
            *self.game_press = response
                .drag_started_by(egui::PointerButton::Secondary)
                .then_some(egui::PointerButton::Secondary);
            if response.drag_started() && !egui::Popup::is_any_open(ui.ctx()) {
                // Game 不申请 egui 键盘焦点。点击时归还工具控件的焦点，避免恢复游戏后仍被捕获。
                ui.memory_mut(|memory| {
                    if let Some(id) = memory.focused() {
                        memory.surrender_focus(id);
                    }
                });
            }
            *self.game_rect = Some(rect.intersect(ui.clip_rect()));
            return;
        }
        egui::ScrollArea::vertical()
            .id_salt(("developer_panel_scroll", *tab))
            .auto_shrink([false, false])
            .show(ui, |ui| match tab {
                ToolTab::Performance => {
                    performance_panel(ui, self.telemetry, self.cpu_metric, self.sample_table);
                }
                ToolTab::CpuMemory => cpu_memory_panel(ui, self.telemetry),
                ToolTab::GpuMemory => gpu_memory_panel(ui, self.telemetry),
                ToolTab::Streaming => streaming_panel(ui, self.telemetry),
                ToolTab::Game => {}
            });
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bevy::prelude::default;

    use super::*;
    use crate::{
        clock::DiagnosticsControl,
        model::{CpuFrame, FrameId},
        ui::host::{project_collection_control, ui_input_capture},
    };

    fn test_raw_input(pointer: egui::Pos2) -> egui::RawInput {
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 720.0),
            )),
            events: vec![egui::Event::PointerMoved(pointer)],
            ..default()
        }
    }

    fn render_test_workspace(
        ctx: &egui::Context,
        state: &mut WorkspaceState,
        telemetry: &Telemetry,
        pointer: egui::Pos2,
        actions: &mut FrameActions,
    ) -> egui::FullOutput {
        ctx.run_ui(test_raw_input(pointer), |root| {
            state.game_rect = None;
            state.game_press = None;
            draw_workspace(root, state, telemetry, None, actions);
        })
    }

    // 停靠布局保留足够大的透明游戏区域，并按区域路由输入。
    #[test]
    fn dock_layout_exposes_a_transparent_game_region() {
        let ctx = egui::Context::default();
        let mut state = WorkspaceState::new(true);
        let telemetry = Telemetry::default();
        let mut actions = FrameActions::default();
        for _ in 0..2 {
            render_test_workspace(&ctx, &mut state, &telemetry, egui::Pos2::ZERO, &mut actions)
                .drop_without_applying_deltas();
        }
        let rect = state.game_rect.unwrap();
        assert!(rect.width() > 100.0 && rect.height() > 100.0);
        assert!(rect.min.y > 0.0);
        let output =
            render_test_workspace(&ctx, &mut state, &telemetry, rect.center(), &mut actions);
        let capture = ui_input_capture(&state, true, &ctx);
        assert!(capture.game_view_visible && !capture.look_allowed && !capture.keyboard_captured);
        assert!(!output.shapes.iter().any(|shape| {
            shape.clip_rect.contains(rect.center())
                && matches!(&shape.shape, egui::Shape::Rect(rectangle)
                    if rectangle.rect.contains(rect.center()) && rectangle.fill.a() > 0)
        }));
        output.drop_without_applying_deltas();
    }

    // 同帧多次 egui 布局仅应用一次冻结和导出动作。
    #[test]
    fn multiple_egui_passes_apply_freeze_and_export_only_once() {
        let ctx = egui::Context::default();
        ctx.memory_mut(|memory| {
            memory.options.max_passes = std::num::NonZeroUsize::new(2).unwrap();
        });
        let mut state = WorkspaceState::new(true);
        let mut telemetry = Telemetry::default();
        let mut frame_actions = FrameActions::default();
        let mut passes = 0;
        let output = ctx.run_ui(test_raw_input(egui::Pos2::ZERO), |root| {
            draw_workspace(root, &mut state, &telemetry, None, &mut frame_actions);
            frame_actions.freeze = true;
            frame_actions.export_report = true;
            passes += 1;
            root.ctx()
                .request_discard("Exercise repeated layout passes");
        });
        output.drop_without_applying_deltas();
        assert_eq!(passes, 2);
        let mut actions = UiActions::default();
        apply_frame_actions(&mut state, &mut telemetry, &mut actions, &frame_actions);
        assert!(state.frozen.is_some());
        assert!(actions.take_export_report_request());
        assert!(!actions.take_export_report_request());
    }

    // 菜单关闭工作区时停用对应采集并保留 CPU 历史。
    #[test]
    fn menu_close_projects_collection_without_clearing_cpu_history() {
        let mut control = DiagnosticsControl {
            workspace_requested: true,
            console: false,
            recording: false,
        };
        let mut state = WorkspaceState::new(true);
        let mut telemetry = Telemetry::default();
        telemetry.push_cpu(CpuFrame::empty(FrameId(3), Duration::ZERO));
        apply_frame_actions(
            &mut state,
            &mut telemetry,
            &mut UiActions::default(),
            &FrameActions {
                close: true,
                ..default()
            },
        );
        project_collection_control(&mut control, state.open);
        assert!(!control.enabled());
        assert_eq!(telemetry.cpu.back().unwrap().id, FrameId(3));
    }
}
