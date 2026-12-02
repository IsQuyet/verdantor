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

use super::super::{
    clock::{DiagnosticsControl, FrameClock},
    contract::{
        CollectDeveloperInput, MeshSelection, PrimaryGameCamera, ProjectGameInput, UiInputCapture,
        UiInputRouting,
    },
    model::Telemetry,
    observation::UiObservation,
    state::{PointerOrigin, SavedGameCamera, UiActions, WorkspaceState},
};
use super::workspace::{FrameActions, apply_frame_actions, draw_workspace};

#[derive(Component)]
struct DeveloperUiCamera;

/// 安装独立的调试 UI 相机、可停靠工作区及输入捕获事实。默认入口应传入 `false`。
///
/// UI 在 `PreUpdate` 完成，以便本帧的焦点、拖动和 `Escape` 消费先于游戏 `Update`。
/// 相机仅负责 UI 合成，Game 标签直接划定现有 `PrimaryGameCamera` 的 viewport。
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
                .in_set(CollectDeveloperInput)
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
    game_cameras:
        Query<'w, 's, &'static mut Camera, (With<PrimaryGameCamera>, Without<DeveloperUiCamera>)>,
    state: ResMut<'w, WorkspaceState>,
    telemetry: ResMut<'w, Telemetry>,
    routing: ResMut<'w, UiInputRouting>,
    failure: Local<'s, Option<&'static str>>,
    actions: ResMut<'w, UiActions>,
    mesh: Option<ResMut<'w, MeshSelection>>,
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
        params.mesh.as_deref_mut(),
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
    mesh: Option<&mut MeshSelection>,
) -> egui::FullOutput {
    let mut frame_actions = FrameActions::default();
    let output = ctx.run_ui(input, |root| {
        // 布局可重跑，动作只在最终 pass 之后应用一次。
        state.game_rect = None;
        state.game_press = None;
        if state.open {
            draw_workspace(root, state, telemetry, mesh.as_deref(), &mut frame_actions);
        }
    });
    apply_frame_actions(state, telemetry, actions, &frame_actions);
    if let (Some(mesh), Some(mode)) = (mesh, frame_actions.mesh) {
        mesh.request(mode);
    }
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

pub(super) fn ui_input_capture(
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

pub(super) fn project_collection_control(control: &mut DiagnosticsControl, workspace_open: bool) {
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
}
