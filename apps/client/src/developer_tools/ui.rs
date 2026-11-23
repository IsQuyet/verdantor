use std::time::Duration;

use bevy::{
    camera::{CameraOutputMode, Viewport, visibility::RenderLayers},
    ecs::system::SystemParam,
    prelude::*,
    render::render_resource::BlendState,
    window::PrimaryWindow,
};
use bevy_egui::{
    EguiContext, EguiContextSettings, EguiFullOutput, EguiGlobalSettings, EguiInput, EguiPlugin,
    EguiPreUpdateSet, EguiStartupSet, PrimaryEguiContext, egui,
};
use egui_dock::{DockArea, TabViewer};
use egui_plot::{Line, Plot, Points};

use super::{
    clock::{DiagnosticsControl, FrameClock},
    model::{
        CpuMetric, FRAME_HISTORY, GpuSampling, GpuScope, MemoryBasis, MemoryLine, Reading,
        Telemetry, Unavailable,
    },
    observation::UiObservation,
    state::{PointerOrigin, SavedGameCamera, ToolTab, UiActions, WorkspaceState},
};
use crate::{
    camera::FlyCamera,
    input::{ProjectGameInput, UiInputCapture, UiInputRouting},
};

const CHART_SURFACE: egui::Color32 = egui::Color32::from_rgb(26, 26, 25);
const CHART_LINE: egui::Color32 = egui::Color32::from_rgb(57, 135, 229);

#[derive(Component)]
struct DeveloperUiCamera;

/// 安装独立的调试 UI 相机、可停靠工作区及输入捕获事实。默认入口应传入 `false`。
///
/// UI 在 `PreUpdate` 完成，以便本帧的焦点、拖动和 `Escape` 消费先于游戏 `Update`。
/// 相机仅负责 UI 合成，Game 标签直接划定现有 `FlyCamera` 的 viewport。
pub(crate) fn install(app: &mut App, initially_open: bool) {
    app.init_resource::<DiagnosticsControl>()
        .init_resource::<Telemetry>()
        .init_resource::<UiInputRouting>()
        .init_resource::<UiObservation>()
        .init_resource::<UiActions>()
        .insert_resource(WorkspaceState::new(initially_open))
        .insert_resource(EguiGlobalSettings {
            auto_create_primary_context: false,
            ..default()
        })
        .add_plugins(EguiPlugin::default())
        .add_systems(
            PreStartup,
            setup_ui_camera.before(EguiStartupSet::InitContexts),
        )
        .add_systems(
            PreUpdate,
            update_workspace
                .after(EguiPreUpdateSet::BeginPass)
                .before(ProjectGameInput),
        );
    project_collection_control(
        &mut app.world_mut().resource_mut::<DiagnosticsControl>(),
        initially_open,
    );
}

fn setup_ui_camera(mut commands: Commands<'_, '_>, state: Res<'_, WorkspaceState>) {
    let state = state.into_inner();
    let mut context = EguiContext::default();
    context.get_mut().set_visuals(egui::Visuals::dark());
    commands.spawn((
        DeveloperUiCamera,
        Camera2d,
        Camera {
            order: 100,
            is_active: state.open,
            // UI 纹理独立清透明，再合成到已有游戏输出，不依赖两相机共享 MSAA/HDR 主纹理。
            clear_color: ClearColorConfig::Custom(Color::NONE),
            output_mode: CameraOutputMode::Write {
                blend_state: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                clear_color: ClearColorConfig::None,
            },
            ..default()
        },
        Msaa::Off,
        RenderLayers::none(),
        PrimaryEguiContext,
        context,
        EguiContextSettings {
            run_manually: true,
            ..default()
        },
    ));
}

#[derive(SystemParam)]
struct WorkspaceParams<'w, 's> {
    keys: ResMut<'w, ButtonInput<KeyCode>>,
    buttons: Res<'w, ButtonInput<MouseButton>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    contexts: Query<
        'w,
        's,
        (
            &'static mut EguiContext,
            &'static mut EguiInput,
            &'static mut EguiFullOutput,
        ),
        With<DeveloperUiCamera>,
    >,
    ui_cameras: Query<'w, 's, &'static mut Camera, With<DeveloperUiCamera>>,
    game_cameras: Query<'w, 's, &'static mut Camera, (With<FlyCamera>, Without<DeveloperUiCamera>)>,
    state: ResMut<'w, WorkspaceState>,
    telemetry: ResMut<'w, Telemetry>,
    routing: ResMut<'w, UiInputRouting>,
    failure: Local<'s, Option<&'static str>>,
    actions: ResMut<'w, UiActions>,
    control: ResMut<'w, DiagnosticsControl>,
}

fn update_workspace(
    mut params: WorkspaceParams<'_, '_>,
    clock: Option<Res<'_, FrameClock>>,
    mut observation: ResMut<'_, UiObservation>,
) {
    let stamp = clock.map(Res::into_inner).and_then(FrameClock::current);
    let mut work = observation.begin(stamp);
    if let Some(open) = update_workspace_inner(&mut params) {
        work.set_open(open);
    }
}

fn update_workspace_inner(params: &mut WorkspaceParams<'_, '_>) -> Option<bool> {
    params.routing.0 = None;
    for mut camera in &mut params.ui_cameras {
        camera.is_active = false;
    }
    let Ok(window) = params.windows.single() else {
        workspace_unavailable(
            &mut params.state,
            &mut params.failure,
            "缺少唯一主窗口",
            params.game_cameras.single_mut().ok(),
        );
        return None;
    };
    let was_open = params.state.open;
    if window.focused {
        update_visibility(&mut params.state.open, &mut params.keys);
    }
    project_collection_control(&mut params.control, params.state.open);
    let Ok(mut ui_camera) = params.ui_cameras.single_mut() else {
        workspace_unavailable(
            &mut params.state,
            &mut params.failure,
            "缺少唯一 UI 相机",
            params.game_cameras.single_mut().ok(),
        );
        return None;
    };
    let Ok((mut context, mut input, mut output)) = params.contexts.single_mut() else {
        workspace_unavailable(
            &mut params.state,
            &mut params.failure,
            "缺少唯一 UI 上下文",
            params.game_cameras.single_mut().ok(),
        );
        return None;
    };
    let ctx = context.get_mut();
    let ui_owned_escape = ui_captures_keyboard(ctx);
    let Some(raw_input) = prepare_ui_input(ctx, &mut input, window) else {
        workspace_unavailable(
            &mut params.state,
            &mut params.failure,
            "UI 缩放不是有效正数",
            params.game_cameras.single_mut().ok(),
        );
        return None;
    };
    *params.failure = None;
    **output = Some(render_workspace_frame(
        ctx,
        raw_input,
        &mut params.state,
        &mut params.telemetry,
        &mut params.actions,
    ));
    if window.focused {
        route_escape(
            &mut params.state.open,
            was_open,
            ui_owned_escape,
            &mut params.keys,
        );
    }
    project_collection_control(&mut params.control, params.state.open);
    ui_camera.is_active = params.state.open;
    if !params.state.open {
        egui::Popup::close_all(ctx);
        ctx.memory_mut(|memory| {
            if let Some(id) = memory.focused() {
                memory.surrender_focus(id);
            }
        });
        restore_game_output(&mut params.state, params.game_cameras.single_mut().ok());
        return Some(false);
    }
    let game_visible = project_game_viewport(
        &mut params.state,
        params.game_cameras.single_mut().ok(),
        window,
        ctx,
    );
    let game_owns_press = game_visible
        && params.state.game_press == Some(egui::PointerButton::Secondary)
        && !ui_owned_escape
        && !ui_captures_keyboard(ctx);
    if window.focused {
        update_pointer_origin(&mut params.state, &params.buttons, game_owns_press);
    } else {
        params.state.pointer_origin = PointerOrigin::None;
    }
    params.routing.0 = Some(ui_input_capture(&params.state, game_visible, ctx));
    Some(true)
}

fn prepare_ui_input(
    ctx: &egui::Context,
    input: &mut EguiInput,
    window: &Window,
) -> Option<egui::RawInput> {
    let mut input = input.take();
    let zoom = ctx.zoom_factor();
    if !zoom.is_finite() || zoom <= 0.0 {
        return None;
    }
    // 使用本帧窗口尺寸，不依赖上一帧相机缓存。
    input.screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(window.width() / zoom, window.height() / zoom),
    ));
    Some(input)
}

fn render_workspace_frame(
    ctx: &egui::Context,
    input: egui::RawInput,
    state: &mut WorkspaceState,
    telemetry: &mut Telemetry,
    actions: &mut UiActions,
) -> egui::FullOutput {
    let mut frame_actions = FrameActions::default();
    let output = ctx.run_ui(input, |root| {
        // 布局可重跑，动作只在最终 pass 之后应用一次。
        state.game_rect = None;
        state.game_press = None;
        if state.open {
            draw_workspace(root, state, telemetry, &mut frame_actions);
        }
    });
    apply_frame_actions(state, telemetry, actions, &frame_actions);
    output
}

fn project_game_viewport(
    state: &mut WorkspaceState,
    camera: Option<Mut<'_, Camera>>,
    window: &Window,
    ctx: &egui::Context,
) -> bool {
    let Some(mut camera) = camera else {
        return false;
    };
    let viewport = state.game_rect.and_then(|rect| {
        physical_viewport(
            rect,
            ctx.pixels_per_point(),
            UVec2::new(window.physical_width(), window.physical_height()),
        )
    });
    if state.saved_camera.is_none() {
        state.saved_camera = Some(SavedGameCamera {
            viewport: camera.viewport.clone(),
            is_active: camera.is_active,
        });
    }
    camera.is_active = viewport.is_some()
        && state
            .saved_camera
            .as_ref()
            .is_some_and(|saved| saved.is_active);
    camera.viewport = viewport;
    camera.is_active
}

fn restore_game_output(state: &mut WorkspaceState, camera: Option<Mut<'_, Camera>>) {
    state.pointer_origin = PointerOrigin::None;
    state.game_rect = None;
    state.game_press = None;
    if let Some(mut camera) = camera {
        restore_game_camera(state, &mut camera);
    }
}

fn workspace_unavailable(
    state: &mut WorkspaceState,
    previous: &mut Option<&'static str>,
    reason: &'static str,
    camera: Option<Mut<'_, Camera>>,
) {
    if *previous != Some(reason) {
        warn!("开发工作区不可用：{reason}，恢复游戏输出与窗口焦点路由");
        *previous = Some(reason);
    }
    restore_game_output(state, camera);
}

fn ui_captures_keyboard(ctx: &egui::Context) -> bool {
    ctx.egui_wants_keyboard_input() || egui::Popup::is_any_open(ctx)
}

fn ui_input_capture(
    state: &WorkspaceState,
    game_visible: bool,
    ctx: &egui::Context,
) -> UiInputCapture {
    let keyboard_captured = ui_captures_keyboard(ctx);
    UiInputCapture {
        game_view_visible: game_visible,
        keyboard_captured,
        look_allowed: state.pointer_origin == PointerOrigin::Game && !keyboard_captured,
    }
}

fn project_collection_control(control: &mut DiagnosticsControl, workspace_open: bool) {
    // 采集层只读取诊断控制，不依赖布局状态。命令行诊断不受 UI 关闭影响。
    control.workspace_requested = workspace_open;
}

fn update_visibility(open: &mut bool, keys: &mut ButtonInput<KeyCode>) {
    if keys.just_pressed(KeyCode::F3) {
        *open = !*open;
        keys.clear_just_pressed(KeyCode::F3);
    }
}

fn route_escape(open: &mut bool, was_open: bool, ui_owned: bool, keys: &mut ButtonInput<KeyCode>) {
    if keys.just_pressed(KeyCode::Escape) && (was_open || *open) {
        // 当前 pass 先让弹层或键盘焦点处理，工作区仅处理未被该层拥有的 Escape。
        if !ui_owned {
            *open = false;
        }
        keys.clear_just_pressed(KeyCode::Escape);
    }
}

fn update_pointer_origin(
    state: &mut WorkspaceState,
    buttons: &ButtonInput<MouseButton>,
    game_owns_press: bool,
) {
    if !buttons.pressed(MouseButton::Right) {
        state.pointer_origin = PointerOrigin::None;
    } else if buttons.just_pressed(MouseButton::Right) {
        state.pointer_origin = if game_owns_press {
            PointerOrigin::Game
        } else {
            PointerOrigin::Tools
        };
    }
}

fn restore_game_camera(state: &mut WorkspaceState, camera: &mut Camera) {
    if let Some(saved) = state.saved_camera.take() {
        camera.viewport = saved.viewport;
        camera.is_active = saved.is_active;
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "viewport 坐标先验证有限性并限制在物理窗口范围内，再转换为整数像素"
)]
fn physical_viewport(rect: egui::Rect, pixels_per_point: f32, target: UVec2) -> Option<Viewport> {
    if !pixels_per_point.is_finite()
        || pixels_per_point <= 0.0
        || [rect.min.x, rect.min.y, rect.max.x, rect.max.y]
            .iter()
            .any(|value| !value.is_finite())
    {
        return None;
    }
    let min = UVec2::new(
        (rect.min.x * pixels_per_point)
            .ceil()
            .clamp(0.0, target.x as f32) as u32,
        (rect.min.y * pixels_per_point)
            .ceil()
            .clamp(0.0, target.y as f32) as u32,
    );
    let max = UVec2::new(
        (rect.max.x * pixels_per_point)
            .floor()
            .clamp(0.0, target.x as f32) as u32,
        (rect.max.y * pixels_per_point)
            .floor()
            .clamp(0.0, target.y as f32) as u32,
    );
    if max.x <= min.x || max.y <= min.y {
        return None;
    }
    Some(Viewport {
        physical_position: min,
        physical_size: max - min,
        ..default()
    })
}

#[derive(Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "标记本帧互相独立且可同时发生的 UI 动作，布局重跑后统一执行一次"
)]
struct FrameActions {
    freeze: bool,
    clear_history: bool,
    reset_layout: bool,
    open_tab: Option<ToolTab>,
    close: bool,
    export_report: bool,
}

fn apply_frame_actions(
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

fn draw_workspace(
    root: &mut egui::Ui,
    state: &mut WorkspaceState,
    telemetry: &Telemetry,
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

fn recent_fps(telemetry: &Telemetry) -> Option<f64> {
    let (count, elapsed) = telemetry
        .cpu
        .iter()
        .rev()
        .take(60)
        .filter_map(|frame| frame.interval)
        .fold((0_u32, Duration::ZERO), |(count, elapsed), interval| {
            (count + 1, elapsed + interval)
        });
    if elapsed.is_zero() {
        return None;
    }
    Some(f64::from(count) / elapsed.as_secs_f64())
}

fn latest_measured_gpu(telemetry: &Telemetry) -> Option<&super::model::GpuFrame> {
    telemetry
        .gpu
        .iter()
        .filter(|frame| {
            frame.draw_commands.value().is_some() || frame.render_graph.value().is_some()
        })
        .max_by_key(|frame| frame.at)
}

fn performance_panel(
    ui: &mut egui::Ui,
    telemetry: &Telemetry,
    cpu_metric: &mut CpuMetric,
    sample_table: &mut bool,
) {
    ui.heading("Frame pacing");
    ui.weak(format!(
        "At most {FRAME_HISTORY} source samples. Missing samples are not zeros."
    ));
    if let Some(frame) = telemetry.cpu.back() {
        value_grid(ui, "frame_pacing_values").show(ui, |ui| {
            value_row(ui, "Main frame ID", frame.id.0.to_string());
            value_row(ui, "Source time", format_time(frame.at));
            optional_duration_row(ui, "Frame interval", frame.interval);
            value_row(
                ui,
                "FPS (mean of up to 60 intervals)",
                recent_fps(telemetry).map_or_else(|| "N/A".to_owned(), |fps| format!("{fps:.1}")),
            );
        });
    } else {
        missing(ui, "No main-frame samples yet");
    }
    duration_plot(
        ui,
        "frame_interval_plot",
        "Frame interval",
        telemetry
            .cpu
            .iter()
            .skip(telemetry.cpu.len().saturating_sub(FRAME_HISTORY))
            .map(|frame| (frame.at, frame.interval)),
    );
    ui.separator();
    ui.heading("CPU wall spans");
    ui.weak("Spans can nest or run in parallel. Do not add them together as frame CPU time.");
    ui.weak(
        "System envelopes include their scheduled work, not isolated graphics API call timings.",
    );
    egui::ComboBox::from_id_salt("cpu_wall_span_selector")
        .selected_text(cpu_metric.label())
        .show_ui(ui, |ui| {
            for metric in CpuMetric::ALL {
                ui.selectable_value(cpu_metric, metric, metric.label());
            }
        });
    // 优先显示已经收到异步渲染 CPU 回报的完整源帧，不把 M 帧的渲染时间拼到 N 帧。
    let cpu_frame = telemetry
        .cpu
        .iter()
        .rev()
        .find(|frame| frame.spans[CpuMetric::RenderSchedule.index()].is_some())
        .or_else(|| telemetry.cpu.back());
    if let Some(frame) = cpu_frame {
        ui.label(format!("CPU span source frame {}", frame.id.0));
        sample_time(ui, frame.at, telemetry.at);
    }
    value_grid(ui, "cpu_span_values").show(ui, |ui| {
        for metric in CpuMetric::ALL {
            optional_duration_row(
                ui,
                metric.label(),
                cpu_frame.and_then(|frame| frame.spans[metric.index()]),
            );
        }
    });
    duration_plot(
        ui,
        "cpu_wall_span_plot",
        cpu_metric.label(),
        telemetry
            .cpu
            .iter()
            .skip(telemetry.cpu.len().saturating_sub(FRAME_HISTORY))
            .map(|frame| (frame.at, frame.spans[cpu_metric.index()])),
    );
    ui.separator();
    gpu_performance_panel(ui, telemetry);
    ui.separator();
    ui.checkbox(sample_table, "Show source sample tables");
    if *sample_table {
        sample_tables(ui, telemetry, *cpu_metric);
    }
}

fn gpu_performance_panel(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("GPU timestamps");
    match &telemetry.gpu_status {
        Reading::Value(()) => {
            ui.label("Timestamp collection available");
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
    ui.weak("Asynchronous GPU measurements keep their source frame ID, not the readback frame. Pass times are not summed.");
    ui.weak("Draw commands cover the standard Pending submission only, excluding independent clears, graph-external uploads and presentation.");
    ui.weak("Root graph queue elapsed spans submissions and may include gaps between them. It is not GPU busy and excludes graph-external uploads and presentation.");
    gpu_sampling_coverage(ui, &telemetry.gpu_sampling);
    if let Some(latest) = telemetry.gpu.iter().max_by_key(|frame| frame.at) {
        ui.label(format!(
            "Latest attempt: source {}, render {}, device {}",
            latest.id.0, latest.render_frame, latest.device_epoch
        ));
        if let Reading::Unavailable(reason) = &latest.render_graph {
            ui.weak(reason.description());
        }
    }
    if let Some(frame) = latest_measured_gpu(telemetry) {
        ui.label("Latest measured source frame (asynchronous)");
        sample_time(ui, frame.at, telemetry.at);
        value_grid(ui, "gpu_timestamp_values").show(ui, |ui| {
            value_row(ui, "Root graph scope", frame.scope.label());
            value_row(ui, "GPU source frame ID", frame.id.0.to_string());
            value_row(ui, "Render frame ID", frame.render_frame.to_string());
            value_row(ui, "Render device epoch", frame.device_epoch.to_string());
            value_row(ui, "GPU source time", format_time(frame.at));
            duration_reading_row(
                ui,
                "GPU draw commands (Pending submission)",
                &frame.draw_commands,
            );
            duration_reading_row(ui, frame.scope.label(), &frame.render_graph);
        });
    } else {
        missing(ui, "No GPU source-frame samples yet");
    }
    // 回读到达顺序不一定等于源帧顺序，图表只按模型记录的源时间排序。
    let mut gpu_frames: Vec<_> = telemetry
        .gpu
        .iter()
        .skip(telemetry.gpu.len().saturating_sub(FRAME_HISTORY))
        .collect();
    gpu_frames.sort_by_key(|frame| frame.at);
    duration_plot(
        ui,
        "gpu_draw_commands_plot",
        "GPU draw commands (Pending submission)",
        gpu_frames
            .iter()
            .map(|frame| (frame.at, frame.draw_commands.value().copied())),
    );
    duration_plot(
        ui,
        "gpu_render_graph_plot",
        GpuScope::RenderGraphQueueElapsed.label(),
        gpu_frames
            .iter()
            .map(|frame| (frame.at, frame.render_graph.value().copied())),
    );
    match &telemetry.gpu_passes {
        Reading::Value(passes) if !passes.is_empty() => {
            ui.collapsing("Latest GPU passes", |ui| {
                egui::Grid::new("gpu_pass_values")
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("Pass");
                        ui.strong("Source frame");
                        ui.strong("GPU duration");
                        ui.end_row();
                        for pass in passes {
                            ui.label(&pass.name);
                            ui.label(
                                pass.frame.map_or_else(
                                    || "Unassociated".to_owned(),
                                    |id| id.0.to_string(),
                                ),
                            );
                            ui.monospace(format_duration(pass.elapsed));
                            ui.end_row();
                        }
                    });
            });
        }
        Reading::Value(_) => {}
        Reading::Unavailable(reason) => {
            ui.weak(format!("Named GPU passes: {}", reason.description()));
        }
    }
}

fn gpu_sampling_coverage(ui: &mut egui::Ui, sampling: &GpuSampling) {
    value_grid(ui, "gpu_sampling_coverage").show(ui, |ui| {
        value_row(
            ui,
            "Attempted samples (session)",
            sampling.attempted.to_string(),
        );
        value_row(
            ui,
            "Measured samples (session)",
            sampling.measured.to_string(),
        );
        value_row(ui, "Pending readbacks", sampling.pending.to_string());
        value_row(
            ui,
            "Skipped / query pool busy (session)",
            sampling.skipped_busy.to_string(),
        );
        value_row(ui, "Failed samples (session)", sampling.failed.to_string());
        value_row(
            ui,
            "Dropped samples (session)",
            sampling.dropped.to_string(),
        );
        value_row(
            ui,
            "Orphaned samples (session)",
            sampling.orphaned.to_string(),
        );
    });
}

fn duration_plot(
    ui: &mut egui::Ui,
    id: &'static str,
    title: &str,
    samples: impl IntoIterator<Item = (Duration, Option<Duration>)>,
) {
    ui.label(title);
    let segments = duration_segments(samples);
    if segments.is_empty() {
        missing(ui, "No measured values in retained history");
        return;
    }
    ui.scope(|ui| {
        ui.visuals_mut().extreme_bg_color = CHART_SURFACE;
        Plot::new(id)
            .height(140.0)
            .include_y(0.0)
            .x_axis_label("Source session time (s)")
            .y_axis_label("ms")
            .allow_scroll(false)
            .show(ui, |plot_ui| {
                for (index, points) in segments.into_iter().enumerate() {
                    if points.len() == 1 {
                        plot_ui.points(
                            Points::new(title, points)
                                .id(egui::Id::new((id, index)))
                                .radius(4.0)
                                .color(CHART_LINE),
                        );
                    } else {
                        plot_ui.line(
                            Line::new(title, points)
                                .id(egui::Id::new((id, index)))
                                .width(2.0)
                                .color(CHART_LINE),
                        );
                    }
                }
            });
    });
}

fn duration_segments(
    samples: impl IntoIterator<Item = (Duration, Option<Duration>)>,
) -> Vec<Vec<[f64; 2]>> {
    let mut segments = Vec::new();
    let mut current = Vec::new();
    for (at, duration) in samples.into_iter().take(FRAME_HISTORY) {
        if let Some(duration) = duration {
            current.push([at.as_secs_f64(), duration.as_secs_f64() * 1_000.0]);
        } else if !current.is_empty() {
            segments.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

fn sample_tables(ui: &mut egui::Ui, telemetry: &Telemetry, metric: CpuMetric) {
    ui.label("CPU source samples (newest first)");
    egui::ScrollArea::both()
        .id_salt("cpu_source_table_scroll")
        .max_height(220.0)
        .show(ui, |ui| {
            egui::Grid::new("cpu_source_table")
                .striped(true)
                .show(ui, |ui| {
                    for heading in [
                        "Source frame",
                        "Session time",
                        "Frame interval",
                        metric.label(),
                    ] {
                        ui.strong(heading);
                    }
                    ui.end_row();
                    for frame in telemetry.cpu.iter().rev().take(FRAME_HISTORY) {
                        ui.monospace(frame.id.0.to_string());
                        ui.monospace(format_time(frame.at));
                        optional_duration_cell(ui, frame.interval);
                        optional_duration_cell(ui, frame.spans[metric.index()]);
                        ui.end_row();
                    }
                });
        });
    ui.label("GPU source samples (reverse retained order)");
    egui::ScrollArea::both()
        .id_salt("gpu_source_table_scroll")
        .max_height(220.0)
        .show(ui, |ui| {
            egui::Grid::new("gpu_source_table")
                .striped(true)
                .show(ui, |ui| {
                    for heading in [
                        "Source frame",
                        "Render frame",
                        "Device epoch",
                        "Root graph scope",
                        "Source time",
                        "Draw commands (Pending)",
                        "Root graph queue elapsed",
                    ] {
                        ui.strong(heading);
                    }
                    ui.end_row();
                    for frame in telemetry.gpu.iter().rev().take(FRAME_HISTORY) {
                        ui.monospace(frame.id.0.to_string());
                        ui.monospace(frame.render_frame.to_string());
                        ui.monospace(frame.device_epoch.to_string());
                        ui.label(frame.scope.label());
                        ui.monospace(format_time(frame.at));
                        duration_reading_cell(ui, &frame.draw_commands);
                        duration_reading_cell(ui, &frame.render_graph);
                        ui.end_row();
                    }
                });
        });
}

fn cpu_memory_panel(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("Process memory");
    ui.weak(
        "OS process counters. RSS and private commit are different views, not additive categories.",
    );
    match &telemetry.process {
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            let memory = &sample.value;
            value_grid(ui, "process_memory_values").show(ui, |ui| {
                value_row(ui, "Working set / RSS", format_bytes(memory.working_set));
                value_row(ui, "Private commit", format_bytes(memory.private_commit));
                value_row(
                    ui,
                    "Peak working set",
                    format_bytes(memory.peak_working_set),
                );
                value_row(
                    ui,
                    "Virtual address space",
                    format_bytes(memory.virtual_bytes),
                );
            });
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
    ui.separator();
    ui.heading("Tracked CPU payloads");
    ui.weak("Reachable payload and CPU asset payload use distinct accounting bases. They do not reconcile to RSS or private commit and must not be summed across bases.");
    ui.weak("Unattributed: integrated server residency, transport queues, worker scratch, ECS and CPU allocator overhead. No measured value is inferred from their configured limits.");
    match &telemetry.payload {
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            value_grid(ui, "display_budget_accounting").show(ui, |ui| {
                value_row(
                    ui,
                    "Display budget accounting total",
                    format_bytes(sample.value.display_accounted_total),
                );
            });
            ui.weak("The display accounting total is a budget counter, not a process-memory total or a claim of disjoint allocations.");
            memory_lines(
                ui,
                "cpu_payload_lines",
                sample.value.lines.iter().filter(|line| {
                    matches!(
                        line.basis,
                        MemoryBasis::ReachablePayload | MemoryBasis::CpuSceneAsset
                    )
                }),
            );
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
}

fn gpu_memory_panel(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("GPU allocator");
    ui.weak("Allocator allocations and reserved blocks are not logical resource payload or WDDM process usage. Allocated and reserved must not be added.");
    match &telemetry.gpu_allocator {
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            value_grid(ui, "gpu_allocator_values").show(ui, |ui| {
                value_row(ui, "Allocated", format_bytes(sample.value.allocated));
                value_row(ui, "Reserved", format_bytes(sample.value.reserved));
            });
            ui.collapsing("Allocator groups", |ui| {
                egui::Grid::new("gpu_allocator_groups")
                    .striped(true)
                    .show(ui, |ui| {
                        for heading in ["Group", "Allocated bytes", "Allocations"] {
                            ui.strong(heading);
                        }
                        ui.end_row();
                        for group in &sample.value.groups {
                            ui.label(&group.name);
                            ui.monospace(format_bytes(group.bytes));
                            ui.monospace(group.allocations.to_string());
                            ui.end_row();
                        }
                    });
            });
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
    ui.separator();
    ui.heading("Logical GPU payload");
    ui.weak("Resource payload estimates only. This is not allocator commitment, physical VRAM residency, or an additional quantity to add to those counters.");
    memory_lines(ui, "gpu_logical_lines", telemetry.gpu_logical.iter());
    if let Reading::Value(sample) = &telemetry.payload {
        memory_lines(
            ui,
            "gpu_payload_lines",
            sample
                .value
                .lines
                .iter()
                .filter(|line| matches!(line.basis, MemoryBasis::GpuLogicalPayload)),
        );
    }
    ui.separator();
    ui.heading("WDDM process usage");
    ui.weak("OS per-process counters, grouped by adapter instance. Dedicated and shared usage are shown separately and are not added to allocator or logical counters.");
    match &telemetry.gpu_process {
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            if sample.value.is_empty() {
                missing(ui, "No adapter instance reported by the process sampler");
            }
            for adapter in &sample.value {
                ui.group(|ui| {
                    ui.label(&adapter.instance);
                    value_grid(ui, ("gpu_process_adapter", &adapter.instance)).show(ui, |ui| {
                        value_row(ui, "Dedicated usage", format_bytes(adapter.dedicated));
                        value_row(ui, "Shared usage", format_bytes(adapter.shared));
                    });
                });
            }
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
}

fn memory_lines<'a>(
    ui: &mut egui::Ui,
    id: &'static str,
    lines: impl IntoIterator<Item = &'a MemoryLine>,
) {
    let mut lines = lines.into_iter().peekable();
    if lines.peek().is_none() {
        missing(ui, "No tracked values reported for this accounting basis");
        return;
    }
    egui::ScrollArea::horizontal()
        .id_salt((id, "scroll"))
        .show(ui, |ui| {
            egui::Grid::new(id).striped(true).show(ui, |ui| {
                for heading in ["Counter", "Bytes", "Accounting basis"] {
                    ui.strong(heading);
                }
                ui.end_row();
                for line in lines {
                    ui.label(&line.name);
                    match &line.bytes {
                        Reading::Value(bytes) => {
                            ui.monospace(format_bytes(*bytes));
                        }
                        Reading::Unavailable(reason) => {
                            unavailable(ui, reason);
                        }
                    }
                    ui.label(line.basis.label());
                    ui.end_row();
                }
            });
        });
}

fn streaming_panel(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("Streaming / world display");
    ui.weak("Read-only sampled counters. Freeze and Clear history do not pause, clear or edit the world.");
    match &telemetry.flow {
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
        Reading::Value(sample) => {
            sample_time(ui, sample.at, telemetry.at);
            let flow = &sample.value;
            value_grid(ui, "streaming_values").show(ui, |ui| {
                value_row(ui, "Current session", &flow.current_session);
                value_row(ui, "Recovery stage", flow.recovery_stage.label());
                value_row(
                    ui,
                    "Projected session",
                    flow.applied_projection_session.as_deref().unwrap_or("N/A"),
                );
                value_row(
                    ui,
                    "Requested subscription",
                    optional_id(flow.requested_subscription),
                );
                value_row(
                    ui,
                    "Adopted subscription",
                    optional_id(flow.adopted_subscription),
                );
                value_row(
                    ui,
                    "World center (chunk)",
                    flow.center
                        .map_or_else(|| "N/A".to_owned(), |[x, y, z]| format!("{x}, {y}, {z}")),
                );
                value_row(
                    ui,
                    "Requested distance",
                    format!("{:.1} m", flow.requested_meters),
                );
                value_row(ui, "Mesher", &flow.mesher);
                value_row(ui, "Display targets", flow.display_targets.to_string());
                value_row(ui, "Confirmed chunks", flow.confirmed_chunks.to_string());
                value_row(ui, "Staged chunks", flow.staged_chunks.to_string());
                value_row(ui, "CPU meshes", flow.cpu_meshes.to_string());
                value_row(
                    ui,
                    "Nonempty scene groups",
                    flow.scene_nonempty_groups.to_string(),
                );
                value_row(ui, "In flight", flow.in_flight.to_string());
                value_row(ui, "Waiting", flow.waiting.to_string());
                value_row(ui, "CPU display blocked", flow.blocked.to_string());
                value_row(
                    ui,
                    "Scene installation blocked",
                    flow.scene_blocked.to_string(),
                );
                value_row(ui, "Retired groups", flow.retired_groups.to_string());
                value_row(
                    ui,
                    "Pending scene",
                    if flow.pending_scene { "Yes" } else { "No" },
                );
            });
            ui.separator();
            streaming_completion_rates(ui, telemetry);
            ui.separator();
            ui.heading("Session work totals");
            ui.weak("Cumulative work counters, not per-frame rates. Clearing chart history does not reset them.");
            value_grid(ui, "streaming_totals").show(ui, |ui| {
                let totals = &flow.totals;
                value_row(ui, "Adopted", totals.adopted.to_string());
                value_row(ui, "Mesh submitted", totals.mesh_submitted.to_string());
                value_row(ui, "Mesh installed", totals.mesh_installed.to_string());
                value_row(ui, "Mesh stale", totals.mesh_stale.to_string());
                value_row(ui, "Scene prepared", totals.scene_prepared.to_string());
                value_row(ui, "Scene installed", totals.scene_installed.to_string());
                value_row(ui, "Scene removed", totals.scene_removed.to_string());
                value_row(
                    ui,
                    "Scene submitted payload",
                    format_bytes(totals.scene_submitted_bytes),
                );
            });
        }
    }
}

fn streaming_completion_rates(ui: &mut egui::Ui, telemetry: &Telemetry) {
    ui.heading("Observed completion rates");
    match &telemetry.flow_window {
        Reading::Unavailable(reason) => unavailable(ui, reason),
        Reading::Value(window) => {
            let seconds = window.value.duration.as_secs_f64();
            ui.weak(format!(
                "Measured over {seconds:.3} s, not inferred from render FPS"
            ));
            let totals = &window.value.completed;
            value_grid(ui, "streaming_rates").show(ui, |ui| {
                for (label, count) in [
                    ("Adopted / s", totals.adopted),
                    ("Mesh submitted / s", totals.mesh_submitted),
                    ("Mesh installed / s", totals.mesh_installed),
                    ("Mesh stale / s", totals.mesh_stale),
                    ("Scene prepared / s", totals.scene_prepared),
                    ("Scene installed / s", totals.scene_installed),
                    ("Scene removed / s", totals.scene_removed),
                    ("Scene payload bytes / s", totals.scene_submitted_bytes),
                ] {
                    value_row(ui, label, format_rate(count, seconds));
                }
            });
        }
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "速率仅用于近似显示，报告保留整数计数和精确观测窗口"
)]
fn format_rate(count: u64, seconds: f64) -> String {
    format!("{:.2}", count as f64 / seconds)
}

fn value_grid(ui: &egui::Ui, id: impl egui::AsIdSalt) -> egui::Grid {
    // 两列在面板可用宽度内换行，不让长标签把数值推到裁剪区域之外。
    let column_width = (ui.available_width() - ui.spacing().item_spacing.x).max(0.0) * 0.5;
    egui::Grid::new(id)
        .num_columns(2)
        .min_col_width(0.0)
        .max_col_width(column_width)
}

fn value_row(ui: &mut egui::Ui, label: &str, value: impl Into<egui::WidgetText>) {
    ui.label(label);
    ui.label(value);
    ui.end_row();
}

fn optional_duration_row(ui: &mut egui::Ui, label: &str, value: Option<Duration>) {
    ui.label(label);
    optional_duration_cell(ui, value);
    ui.end_row();
}

fn duration_reading_row(ui: &mut egui::Ui, label: &str, reading: &Reading<Duration>) {
    ui.label(label);
    duration_reading_cell(ui, reading);
    ui.end_row();
}

fn duration_reading_cell(ui: &mut egui::Ui, reading: &Reading<Duration>) {
    match reading {
        Reading::Value(value) => {
            ui.monospace(format_duration(*value));
        }
        Reading::Unavailable(reason) => {
            unavailable(ui, reason);
        }
    }
}

fn optional_duration_cell(ui: &mut egui::Ui, duration: Option<Duration>) {
    if let Some(duration) = duration {
        ui.monospace(format_duration(duration));
    } else {
        ui.weak("N/A")
            .on_hover_text("No measurement for this source frame");
    }
}

fn unavailable(ui: &mut egui::Ui, reason: &Unavailable) {
    ui.weak(format!("N/A - {}", reason.description()));
}

fn missing(ui: &mut egui::Ui, reason: &str) {
    ui.weak(format!("N/A - {reason}"));
}

fn sample_time(ui: &mut egui::Ui, at: Duration, now: Duration) {
    ui.weak(format!(
        "Sampled at {}, age {} of this telemetry session",
        format_time(at),
        format_time(now.saturating_sub(at))
    ));
}

fn format_duration(duration: Duration) -> String {
    format!("{:.3} ms", duration.as_secs_f64() * 1_000.0)
}

fn format_time(at: Duration) -> String {
    format!("{:.3} s", at.as_secs_f64())
}

fn optional_id(id: Option<u64>) -> String {
    id.map_or_else(|| "N/A".to_owned(), |id| id.to_string())
}

#[expect(
    clippy::cast_precision_loss,
    reason = "人类可读的字节显示允许舍入，原始整数保留在 Telemetry 中"
)]
fn format_bytes(bytes: u64) -> String {
    const KIB: u64 = 1_024;
    const MIB: u64 = KIB * KIB;
    const GIB: u64 = MIB * KIB;
    if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.2} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.2} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 工作区和控制台关闭时，显式录制仍保持采集开启。
    #[test]
    fn recording_stays_enabled_without_an_open_workspace_or_console() {
        let mut control = DiagnosticsControl {
            recording: true,
            ..DiagnosticsControl::default()
        };
        project_collection_control(&mut control, false);
        assert!(control.enabled());
        assert!(!control.console);
    }

    // FPS 从真实帧间隔计算，缺样或零间隔返回不可用。
    #[test]
    fn fps_uses_observed_intervals_and_missing_or_zero_is_not_infinity() {
        use super::super::model::{CpuFrame, FrameId};
        let mut telemetry = Telemetry::default();
        assert!(recent_fps(&telemetry).is_none());
        for id in 0..3 {
            let mut frame = CpuFrame::empty(FrameId(id), Duration::ZERO);
            frame.interval = Some(Duration::from_millis(20));
            telemetry.push_cpu(frame);
        }
        assert!((recent_fps(&telemetry).unwrap() - 50.0).abs() < f64::EPSILON);
        telemetry.clear_history();
        let mut frame = CpuFrame::empty(FrameId(4), Duration::ZERO);
        frame.interval = Some(Duration::ZERO);
        telemetry.push_cpu(frame);
        assert!(recent_fps(&telemetry).is_none());
    }

    // 最新 GPU 尝试待回读时，仍可取得此前最近完成的测量。
    #[test]
    fn pending_latest_attempt_does_not_hide_a_completed_gpu_measurement() {
        use super::super::model::{FrameContext, FrameId, GpuFrame};
        let mut telemetry = Telemetry::default();
        for (id, reading) in [
            (4, Reading::Value(Duration::from_millis(2))),
            (5, Reading::Unavailable(Unavailable::Pending)),
        ] {
            telemetry.push_gpu(GpuFrame {
                id: FrameId(id),
                at: Duration::from_secs(id),
                render_frame: id,
                device_epoch: 1,
                context: FrameContext::unobserved(),
                scope: GpuScope::RenderGraphQueueElapsed,
                draw_commands: reading.clone(),
                render_graph: reading,
            });
        }
        assert_eq!(latest_measured_gpu(&telemetry).unwrap().id, FrameId(4));
        assert_eq!(telemetry.gpu.back().unwrap().id, FrameId(5));
    }

    // UI 相机使用透明清屏和预乘透明混合，叠加到已有游戏输出。
    #[test]
    fn ui_camera_composites_transparently_instead_of_overwriting_game_output() {
        use bevy::ecs::system::RunSystemOnce;

        let mut world = World::new();
        world.insert_resource(WorkspaceState::new(false));
        world.run_system_once(setup_ui_camera).unwrap();
        let mut cameras = world.query_filtered::<&Camera, With<DeveloperUiCamera>>();
        let camera = cameras.single(&world).unwrap();
        assert!(!camera.is_active);
        assert!(
            matches!(camera.clear_color, ClearColorConfig::Custom(color) if color == Color::NONE)
        );
        let CameraOutputMode::Write {
            blend_state,
            clear_color,
        } = camera.output_mode
        else {
            panic!("UI 相机必须合成到正式窗口输出");
        };
        assert_eq!(blend_state, Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING));
        assert!(matches!(clear_color, ClearColorConfig::None));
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

    // 键盘焦点和弹出菜单都捕获键盘并阻止游戏视角手势。
    #[test]
    fn keyboard_focus_and_popups_block_a_captured_game_gesture() {
        let ctx = egui::Context::default();
        let mut state = WorkspaceState::new(true);
        state.pointer_origin = PointerOrigin::Game;
        let field_id = egui::Id::new("test_text_input");
        ctx.memory_mut(|memory| memory.request_focus(field_id));
        let capture = ui_input_capture(&state, true, &ctx);
        assert!(capture.keyboard_captured && !capture.look_allowed);
        ctx.memory_mut(|memory| memory.surrender_focus(field_id));
        egui::Popup::open_id(&ctx, egui::Id::new("test_menu"));
        let capture = ui_input_capture(&state, true, &ctx);
        assert!(capture.keyboard_captured && !capture.look_allowed);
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
            draw_workspace(root, &mut state, &telemetry, &mut frame_actions);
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
            draw_workspace(root, state, telemetry, actions);
        })
    }

    // 录制与控制台都关闭时，关闭工作区会停用昂贵采样。
    #[test]
    fn closed_workspace_disables_expensive_sampling_without_console() {
        let mut control = DiagnosticsControl {
            workspace_requested: true,
            console: false,
            recording: false,
        };
        project_collection_control(&mut control, false);
        assert!(!control.enabled());
    }

    // 打开工作区会启用所需采样。
    #[test]
    fn open_workspace_enables_expensive_sampling() {
        let mut control = DiagnosticsControl::default();
        project_collection_control(&mut control, true);
        assert!(control.enabled());
    }

    // 关闭工作区后，控制台请求的采样仍保持开启。
    #[test]
    fn console_sampling_stays_enabled_when_workspace_closes() {
        let mut control = DiagnosticsControl {
            workspace_requested: false,
            console: true,
            recording: false,
        };
        project_collection_control(&mut control, false);
        assert!(control.enabled());
        assert!(control.console);
    }

    // F3 打开和 Escape 关闭工作区时，采集开关跟随工作区状态。
    #[test]
    fn f3_and_escape_project_the_workspace_switch_to_collection() {
        let mut control = DiagnosticsControl::default();
        let mut keys = ButtonInput::default();
        let mut open = false;
        keys.press(KeyCode::F3);
        update_visibility(&mut open, &mut keys);
        project_collection_control(&mut control, open);
        assert!(control.enabled());
        keys.clear();
        keys.press(KeyCode::Escape);
        route_escape(&mut open, true, false, &mut keys);
        project_collection_control(&mut control, open);
        assert!(!control.enabled());
    }

    // 菜单关闭工作区时停用对应采集并保留 CPU 历史。
    #[test]
    fn menu_close_projects_collection_without_clearing_cpu_history() {
        use crate::developer_tools::model::{CpuFrame, FrameId};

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

    // F3 的每个按下边沿切换一次工作区，并消费该边沿。
    #[test]
    fn f3_opens_and_closes_the_workspace() {
        let mut keys = ButtonInput::default();
        let mut open = false;
        keys.press(KeyCode::F3);
        update_visibility(&mut open, &mut keys);
        assert!(open);
        assert!(!keys.just_pressed(KeyCode::F3));
        keys.release(KeyCode::F3);
        keys.press(KeyCode::F3);
        update_visibility(&mut open, &mut keys);
        assert!(!open);
    }

    // Escape 关闭工作区时只消费按下边沿，保留按住状态。
    #[test]
    fn escape_closes_workspace_and_consumes_only_the_press_edge() {
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::Escape);
        let mut open = true;
        route_escape(&mut open, true, false, &mut keys);
        assert!(!open);
        assert!(!keys.just_pressed(KeyCode::Escape));
        assert!(keys.pressed(KeyCode::Escape));
    }

    // 普通游戏状态保留 Escape 的按下边沿供游戏处理。
    #[test]
    fn escape_in_normal_game_is_not_consumed() {
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::Escape);
        route_escape(&mut false, false, false, &mut keys);
        assert!(keys.just_pressed(KeyCode::Escape));
    }

    // F3 与 Escape 同时按下关闭工作区时，Escape 边沿由工作区消费。
    #[test]
    fn simultaneous_f3_and_escape_cannot_leak_a_close_to_game_exit() {
        let mut keys = ButtonInput::default();
        keys.press(KeyCode::F3);
        keys.press(KeyCode::Escape);
        let mut open = true;
        update_visibility(&mut open, &mut keys);
        route_escape(&mut open, true, false, &mut keys);
        assert!(!open);
        assert!(!keys.just_pressed(KeyCode::Escape));
    }

    // 视口按缩放因子转换为物理像素，并向游戏区域内部取整。
    #[test]
    fn viewport_uses_physical_pixels_and_stays_inside_the_game_rect() {
        let rect = egui::Rect::from_min_max(egui::pos2(10.2, 20.2), egui::pos2(110.8, 220.8));
        let viewport = physical_viewport(rect, 1.5, UVec2::new(800, 600)).unwrap();
        assert_eq!(viewport.physical_position, UVec2::new(16, 31));
        assert_eq!(viewport.physical_size, UVec2::new(150, 300));
    }

    // 窗口缩小时，物理视口裁剪到当前窗口范围。
    #[test]
    fn viewport_is_clamped_when_window_shrinks() {
        let rect = egui::Rect::from_min_max(egui::pos2(-10.0, 20.0), egui::pos2(500.0, 500.0));
        let viewport = physical_viewport(rect, 1.0, UVec2::new(200, 100)).unwrap();
        assert_eq!(viewport.physical_position, UVec2::new(0, 20));
        assert_eq!(viewport.physical_size, UVec2::new(200, 80));
    }

    // 零尺寸、非有限坐标或非法缩放的视口返回空结果。
    #[test]
    fn zero_sized_or_nonfinite_viewports_are_not_sent_to_the_renderer() {
        let rect = egui::Rect::from_min_max(egui::pos2(20.0, 20.0), egui::pos2(20.0, 30.0));
        assert!(physical_viewport(rect, 1.0, UVec2::new(800, 600)).is_none());
        assert!(physical_viewport(egui::Rect::EVERYTHING, 1.0, UVec2::new(800, 600)).is_none());
        assert!(physical_viewport(egui::Rect::ZERO, f32::NAN, UVec2::new(800, 600)).is_none());
    }

    // 工作区关闭后恢复原游戏相机启用状态和默认视口，并清除保存状态。
    #[test]
    fn closing_workspace_restores_original_game_camera_state() {
        let mut state = WorkspaceState::new(false);
        state.saved_camera = Some(SavedGameCamera {
            viewport: None,
            is_active: true,
        });
        let mut camera = Camera {
            viewport: Some(Viewport::default()),
            is_active: false,
            ..default()
        };
        restore_game_camera(&mut state, &mut camera);
        assert!(camera.is_active);
        assert!(camera.viewport.is_none());
        assert!(state.saved_camera.is_none());
    }

    // 工作区关闭后恢复原自定义视口的位置、尺寸、深度和相机停用状态。
    #[test]
    fn closing_workspace_restores_a_preexisting_custom_viewport() {
        let original = Viewport {
            physical_position: UVec2::new(12, 34),
            physical_size: UVec2::new(320, 180),
            depth: 0.2..0.8,
        };
        let mut state = WorkspaceState::new(false);
        state.saved_camera = Some(SavedGameCamera {
            viewport: Some(original),
            is_active: false,
        });
        let mut camera = Camera::default();
        restore_game_camera(&mut state, &mut camera);
        let viewport = camera.viewport.unwrap();
        assert_eq!(viewport.physical_position, UVec2::new(12, 34));
        assert_eq!(viewport.physical_size, UVec2::new(320, 180));
        assert_eq!(viewport.depth, 0.2..0.8);
        assert!(!camera.is_active);
    }

    // 工具悬停保持游戏键盘权限，并关闭游戏视角输入。
    #[test]
    fn hovering_tools_does_not_capture_game_keyboard() {
        let state = WorkspaceState::new(true);
        let capture = ui_input_capture(&state, true, &egui::Context::default());
        assert!(!capture.keyboard_captured);
        assert!(!capture.look_allowed);
    }

    // 游戏区启动的右键视角手势跨越工具区继续生效，释放右键后结束。
    #[test]
    fn game_look_gesture_continues_across_tools_until_right_release() {
        let mut state = WorkspaceState::new(true);
        let mut buttons = ButtonInput::default();
        buttons.press(MouseButton::Right);
        update_pointer_origin(&mut state, &buttons, true);
        buttons.clear();
        state.game_press = None;
        update_pointer_origin(&mut state, &buttons, true);
        assert_eq!(state.pointer_origin, PointerOrigin::Game);
        assert!(ui_input_capture(&state, true, &egui::Context::default()).look_allowed);
        buttons.release(MouseButton::Right);
        update_pointer_origin(&mut state, &buttons, true);
        assert!(!ui_input_capture(&state, true, &egui::Context::default()).look_allowed);
    }

    // 左键游戏点击保持空视角来源，工具区启动的右键手势归属工具。
    #[test]
    fn left_game_press_cannot_authorize_a_right_gesture_started_in_tools() {
        let mut state = WorkspaceState::new(true);
        let mut buttons = ButtonInput::default();
        buttons.press(MouseButton::Left);
        update_pointer_origin(&mut state, &buttons, true);
        assert_eq!(state.pointer_origin, PointerOrigin::None);
        buttons.clear();
        state.game_press = None;
        buttons.press(MouseButton::Right);
        update_pointer_origin(&mut state, &buttons, false);
        assert_eq!(state.pointer_origin, PointerOrigin::Tools);
    }

    // UI 拥有 Escape 时消费按下边沿并保留工作区，释放 UI 拥有权后 Escape 才关闭工作区。
    #[test]
    fn ui_owned_escape_keeps_workspace_open_and_cannot_reach_game_exit() {
        let mut keys = ButtonInput::default();
        let mut open = true;
        keys.press(KeyCode::Escape);
        route_escape(&mut open, true, true, &mut keys);
        assert!(open);
        assert!(!keys.just_pressed(KeyCode::Escape));
        keys.release(KeyCode::Escape);
        keys.press(KeyCode::Escape);
        route_escape(&mut open, true, false, &mut keys);
        assert!(!open);
        assert!(!keys.just_pressed(KeyCode::Escape));
    }

    // 工具区启动的右键手势移入游戏区后仍归属工具。
    #[test]
    fn pointer_gesture_started_in_tools_stays_blocked_over_game() {
        let mut state = WorkspaceState::new(true);
        let mut buttons = ButtonInput::default();
        buttons.press(MouseButton::Right);
        update_pointer_origin(&mut state, &buttons, false);
        buttons.clear();
        update_pointer_origin(&mut state, &buttons, true);
        assert_eq!(state.pointer_origin, PointerOrigin::Tools);
    }

    // 释放右键后，工具指针手势来源清空。
    #[test]
    fn releasing_pointer_ends_the_tools_gesture() {
        let mut state = WorkspaceState::new(true);
        state.pointer_origin = PointerOrigin::Tools;
        let mut buttons = ButtonInput::default();
        buttons.press(MouseButton::Right);
        buttons.release(MouseButton::Right);
        update_pointer_origin(&mut state, &buttons, true);
        assert_eq!(state.pointer_origin, PointerOrigin::None);
    }

    // 缺样将曲线切分为独立线段，真实零值仍保留为数据点。
    #[test]
    fn missing_samples_split_lines_instead_of_becoming_zeros_or_interpolation() {
        let samples = [
            (Duration::ZERO, Some(Duration::ZERO)),
            (Duration::from_secs(1), None),
            (Duration::from_secs(2), Some(Duration::from_millis(3))),
        ];
        assert_eq!(
            duration_segments(samples),
            vec![vec![[0.0, 0.0]], vec![[2.0, 3.0]]]
        );
    }

    // 曲线数据点总数受帧历史容量限制。
    #[test]
    fn chart_point_count_is_bounded() {
        let samples = (0..1_000).map(|second| (Duration::from_secs(second), Some(Duration::ZERO)));
        assert_eq!(
            duration_segments(samples)
                .iter()
                .map(Vec::len)
                .sum::<usize>(),
            FRAME_HISTORY
        );
    }

    // GPU 绘制与根图测量保持各自可用性，真实零值与待回读独立呈现。
    #[test]
    fn gpu_draw_and_root_graph_keep_independent_availability() {
        use crate::developer_tools::model::{FrameContext, FrameId, GpuFrame};

        let frame = GpuFrame {
            id: FrameId(7),
            render_frame: 5,
            device_epoch: 2,
            at: Duration::from_secs(1),
            context: FrameContext::unobserved(),
            scope: GpuScope::RenderGraphQueueElapsed,
            draw_commands: Reading::Value(Duration::ZERO),
            render_graph: Reading::Unavailable(Unavailable::Pending),
        };
        let draw = duration_segments([(frame.at, frame.draw_commands.value().copied())]);
        let root_graph = duration_segments([(frame.at, frame.render_graph.value().copied())]);
        assert_eq!(draw, vec![vec![[1.0, 0.0]]]);
        assert!(root_graph.is_empty());
    }

    // 窄性能面板保留全部 CPU 数值单元格，文字边界保持在面板内。
    #[test]
    fn narrow_performance_panel_keeps_numeric_cells_inside_the_panel() {
        let ctx = egui::Context::default();
        let telemetry = Telemetry::default();
        let mut metric = CpuMetric::MainSchedule;
        let mut sample_table = false;
        for width in [220.0, 280.0, 480.0] {
            for _ in 0..3 {
                ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(width, 1800.0),
                        )),
                        ..default()
                    },
                    |root| {
                        egui::CentralPanel::default().show(root, |ui| {
                            performance_panel(ui, &telemetry, &mut metric, &mut sample_table);
                        });
                    },
                )
                .drop_without_applying_deltas();
            }
            let output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, 1800.0),
                    )),
                    ..default()
                },
                |root| {
                    egui::CentralPanel::default().show(root, |ui| {
                        performance_panel(ui, &telemetry, &mut metric, &mut sample_table);
                    });
                },
            );
            let mut cells = 0;
            for clipped in &output.shapes {
                if let egui::Shape::Text(text) = &clipped.shape
                    && text.galley.text() == "N/A"
                {
                    cells += 1;
                    assert!(
                        clipped.shape.visual_bounding_rect().max.x <= width + 1.0,
                        "宽度 {width} 下数值单元格超出面板：{:?}",
                        clipped.shape.visual_bounding_rect()
                    );
                }
            }
            assert_eq!(
                cells,
                CpuMetric::ALL.len(),
                "宽度 {width} 下必须保留所有 CPU 数值单元格"
            );
            output.drop_without_applying_deltas();
        }
    }

    // 真实零内存值格式化为零字节。
    #[test]
    fn true_zero_memory_is_displayed_as_zero_not_unavailable() {
        assert_eq!(format_bytes(0), "0 B");
    }
}
