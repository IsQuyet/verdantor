use std::{fs, sync::Arc};

use bevy::{
    camera::{CameraOutputMode, visibility::RenderLayers},
    prelude::*,
    render::render_resource::BlendState,
    window::PrimaryWindow,
};
use bevy_egui::{
    EguiContext, EguiContextSettings, EguiFullOutput, EguiGlobalSettings, EguiInput, EguiPlugin,
    EguiPreUpdateSet, EguiStartupSet, egui,
};

use player_controls::{Action, Bindings};

use crate::{control_config::ControlConfig, controls::Controls};
use devtools::{CollectDeveloperInput, PrimaryGameCamera, UiInputRouting};

use super::{
    contract::{CaptureStatus, MenuIntent, MovementMode, Overlay, Panel, SaveStatus, WorldKind},
    movement_view,
    routing::PlayInput,
    settings_view,
};

#[derive(Component)]
pub(super) struct PlayerUiCamera;

#[derive(Component)]
pub(super) struct PlayerUiFont(bool);

pub(super) fn install(app: &mut App) {
    if !app.is_plugin_added::<EguiPlugin>() {
        app.insert_resource(EguiGlobalSettings {
            auto_create_primary_context: false,
            ..default()
        })
        .add_plugins(EguiPlugin::default());
    }
    app.add_systems(
        PreStartup,
        setup_ui_camera.before(EguiStartupSet::InitContexts),
    )
    .add_systems(
        PreUpdate,
        button_intents
            .after(EguiPreUpdateSet::BeginPass)
            .after(CollectDeveloperInput),
    );
}

fn setup_ui_camera(mut commands: Commands) {
    let mut context = EguiContext::default();
    context.get_mut().set_visuals(egui::Visuals::dark());
    let has_cjk_font = install_cjk_font(context.get_mut());
    commands.spawn((
        PlayerUiCamera,
        PlayerUiFont(has_cjk_font),
        Camera2d,
        Camera {
            order: 90,
            clear_color: ClearColorConfig::Custom(Color::NONE),
            output_mode: CameraOutputMode::Write {
                blend_state: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                clear_color: ClearColorConfig::None,
            },
            ..default()
        },
        Msaa::Off,
        RenderLayers::none(),
        context,
        EguiInput::default(),
        EguiFullOutput::default(),
        EguiContextSettings {
            run_manually: true,
            ..default()
        },
    ));
}

/// 绘制玩家 UI 并在 `PreUpdate` 写入按钮意图，供同阶段的路由系统随后处理。
#[expect(
    clippy::needless_pass_by_value,
    reason = "Bevy 系统参数按值注入并由调度器管理借用"
)]
pub(super) fn button_intents(
    mut contexts: Query<
        (
            &mut EguiContext,
            &mut EguiInput,
            &mut EguiFullOutput,
            &PlayerUiFont,
        ),
        With<PlayerUiCamera>,
    >,
    windows: Query<&Window, With<PrimaryWindow>>,
    game_camera: Query<&Camera, With<PrimaryGameCamera>>,
    overlay: Option<Res<Overlay>>,
    controls: (Res<Controls>, Res<PlayInput>, Res<ControlConfig>),
    developer: Option<Res<UiInputRouting>>,
    mut intents: MessageWriter<MenuIntent>,
) {
    let Ok((mut context, mut input, mut output, font)) = contexts.single_mut() else {
        return;
    };
    let (controls, play, config) = controls;
    let ctx = context.get_mut();
    let mut raw_input = input.take();
    let zoom = ctx.zoom_factor();
    let zoom = if zoom.is_finite() && zoom > 0.0 {
        zoom
    } else {
        1.0
    };
    let window_size = windows.single().map_or(Vec2::ZERO, |window| {
        Vec2::new(window.width() / zoom, window.height() / zoom)
    });
    raw_input.screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(window_size.x, window_size.y),
    ));
    if play.settings.busy() {
        // 捕获读取 Bevy 的物理键沿；同一个键不再驱动 egui 的焦点和按钮。
        raw_input.events.retain(|event| {
            !matches!(
                event,
                egui::Event::Key { .. } | egui::Event::Text(_) | egui::Event::Paste(_)
            )
        });
    }
    let output_frame = ctx.run_ui(raw_input, |root| {
        let Some(overlay) = overlay.as_deref() else {
            return;
        };
        if developer
            .as_ref()
            .is_some_and(|routing| routing.0.is_some())
        {
            return;
        }
        if overlay.panel == Panel::Closed {
            let ctx = root.ctx();
            if let Ok(camera) = game_camera.single()
                && camera.is_active
            {
                draw_crosshair(ctx, game_viewport(ctx, camera));
            }
            draw_hud(ctx, overlay, &controls.0, font.0);
        } else {
            draw_panel(
                root.ctx(),
                overlay,
                &controls.0,
                &play,
                &config,
                font.0,
                &mut intents,
            );
        }
    });
    **output = Some(output_frame);
}

fn game_viewport(ctx: &egui::Context, camera: &Camera) -> egui::Rect {
    camera.viewport.as_ref().map_or_else(
        || ctx.viewport_rect(),
        |viewport| {
            let pixels_per_point = ctx.pixels_per_point();
            let min = viewport.physical_position.as_vec2() / pixels_per_point;
            let size = viewport.physical_size.as_vec2() / pixels_per_point;
            egui::Rect::from_min_size(egui::pos2(min.x, min.y), egui::vec2(size.x, size.y))
        },
    )
}

fn draw_crosshair(ctx: &egui::Context, viewport: egui::Rect) {
    let painter = ctx
        .layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            egui::Id::new("player_crosshair"),
        ))
        .with_clip_rect(viewport);
    let center = viewport.center();
    let stroke = egui::Stroke::new(2.0, egui::Color32::LIGHT_GREEN);
    // 瞄点对应相机正前方；直接在视口中心绘制，不参与文字布局。
    for arm in [egui::vec2(8.0, 0.0), egui::vec2(0.0, 8.0)] {
        painter.line_segment([center - arm, center + arm], stroke);
    }
}

fn draw_hud(ctx: &egui::Context, overlay: &Overlay, bindings: &Bindings, cjk: bool) {
    egui::Area::new(egui::Id::new("player_hud"))
        .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -20.0))
        .interactable(false)
        .show(ctx, |ui| {
            draw_status_text(ui, overlay, bindings, cjk);
        });
}

fn draw_panel(
    ctx: &egui::Context,
    overlay: &Overlay,
    bindings: &Bindings,
    play: &PlayInput,
    config: &ControlConfig,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    let title = panel_title(overlay.panel, cjk);
    egui::Window::new(title)
        .id(egui::Id::new("player_shell_panel"))
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .collapsible(false)
        .resizable(false)
        .title_bar(false)
        .default_width(360.0)
        .show(ctx, |ui| {
            ui.heading(title);
            ui.add_space(8.0);
            match overlay.panel {
                Panel::Menu => draw_menu(ui, overlay, bindings, cjk, intents),
                Panel::Help => draw_help(ui, overlay.movement, bindings, cjk, intents),
                Panel::Settings => settings_view::draw(
                    ui,
                    bindings,
                    &play.settings,
                    config.load_issue(),
                    cjk,
                    intents,
                ),
                Panel::ConfirmRestart => {
                    draw_restart_confirmation(ui, overlay, bindings, cjk, intents);
                }
                Panel::Status => draw_status(ui, overlay, cjk, intents),
                Panel::Closed => {}
            }
        });
}

fn draw_menu(
    ui: &mut egui::Ui,
    overlay: &Overlay,
    bindings: &Bindings,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    draw_status_text(ui, overlay, bindings, cjk);
    if menu_button(ui, label(cjk, "继续游戏", "Resume")) {
        intents.write(MenuIntent::Resume);
    }
    movement_view::switch_button(ui, overlay, cjk, intents);
    if menu_button(ui, label(cjk, "操作设置", "Control settings")) {
        intents.write(MenuIntent::Settings);
    }
    if menu_button(ui, label(cjk, "操作说明", "Controls")) {
        intents.write(MenuIntent::Help);
    }
    if menu_button(ui, label(cjk, "重开世界", "Restart world")) {
        intents.write(MenuIntent::Restart);
    }
    if menu_button(ui, exit_label(overlay, cjk)) {
        intents.write(MenuIntent::Exit);
    }
    draw_retry_save(ui, overlay, cjk, intents);
}

fn draw_help(
    ui: &mut egui::Ui,
    movement: MovementMode,
    bindings: &Bindings,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    egui::ScrollArea::vertical()
        .max_height(420.0)
        .show(ui, |ui| {
            for &action in Action::ALL {
                if action.available_in_game(movement == MovementMode::Walking) {
                    ui.horizontal(|ui| {
                        ui.label(bindings.hint(action, cjk));
                        ui.label(action.label(cjk));
                    });
                }
            }
        });
    if menu_button(ui, label(cjk, "返回", "Back")) {
        intents.write(MenuIntent::Back);
    }
}

fn draw_restart_confirmation(
    ui: &mut egui::Ui,
    overlay: &Overlay,
    bindings: &Bindings,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    if let Some(notice) = notice_text(overlay.notice.as_deref(), cjk) {
        if cjk {
            ui.label(notice);
        } else {
            ui.label(format!(
                "{} to confirm / {} to cancel",
                bindings.hint(Action::Confirm, cjk),
                bindings.hint(Action::Menu, cjk)
            ));
        }
    }
    if menu_button(ui, label(cjk, "确认重开", "Confirm restart")) {
        intents.write(MenuIntent::ConfirmRestart);
    }
    if menu_button(ui, label(cjk, "取消", "Cancel")) {
        intents.write(MenuIntent::CancelRestart);
    }
}

fn draw_status(
    ui: &mut egui::Ui,
    overlay: &Overlay,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    if let Some(notice) = notice_text(overlay.notice.as_deref(), cjk) {
        ui.label(notice);
    }
    ui.label(label(
        cjk,
        "安全退出后再试，当前修改仍保留在内存中。",
        "Exit safely and retry; current edits remain in memory.",
    ));
    if menu_button(ui, label(cjk, "安全退出", "Exit safely")) {
        intents.write(MenuIntent::Exit);
    }
    draw_retry_save(ui, overlay, cjk, intents);
}

fn menu_button(ui: &mut egui::Ui, text: &str) -> bool {
    ui.add_sized([ui.available_width(), 38.0], egui::Button::new(text))
        .clicked()
}

fn draw_retry_save(
    ui: &mut egui::Ui,
    overlay: &Overlay,
    cjk: bool,
    intents: &mut MessageWriter<MenuIntent>,
) {
    if overlay.save.retry_available() && menu_button(ui, label(cjk, "重试保存", "Retry save")) {
        intents.write(MenuIntent::RetrySave);
    }
}

fn install_cjk_font(ctx: &egui::Context) -> bool {
    const FONT_NAME: &str = "verdantor_noto_sans_sc";

    let Ok(bytes) = fs::read("C:/Windows/Fonts/NotoSansSC-VF.ttf") else {
        return false;
    };
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        FONT_NAME.to_owned(),
        Arc::new(egui::FontData::from_owned(bytes)),
    );
    fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .insert(0, FONT_NAME.to_owned());
    fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_default()
        .insert(0, FONT_NAME.to_owned());
    ctx.set_fonts(fonts);
    true
}

fn panel_title(panel: Panel, cjk: bool) -> &'static str {
    match panel {
        Panel::Menu => label(cjk, "游戏菜单", "Game menu"),
        Panel::Help => label(cjk, "操作说明", "Controls"),
        Panel::Settings => label(cjk, "操作设置", "Control settings"),
        Panel::ConfirmRestart => label(cjk, "重开世界", "Restart world"),
        Panel::Status => label(cjk, "当前状态", "Status"),
        Panel::Closed => "",
    }
}

fn draw_status_text(ui: &mut egui::Ui, overlay: &Overlay, bindings: &Bindings, cjk: bool) {
    if let Some(notice) = movement_view::notice(overlay.movement_switch, cjk) {
        ui.label(notice);
    }
    if overlay.save.retry_available() {
        ui.label(save_failure_message(cjk));
        ui.label(bindings.hint(Action::RetrySave, cjk));
        return;
    }
    if overlay.capture == CaptureStatus::Awaiting {
        ui.label(label(
            cjk,
            "点击窗口以开始操作",
            "Click the window to begin",
        ));
        return;
    }
    ui.horizontal(|ui| {
        ui.label(if overlay.movement == MovementMode::Walking {
            label(cjk, "行走模式", "Walking mode")
        } else {
            label(cjk, "自由飞行", "Free flight")
        });
        ui.separator();
        ui.label(if overlay.world == WorldKind::Persistent {
            label(cjk, "持久世界", "Persistent world")
        } else {
            label(cjk, "临时世界", "Temporary world")
        });
    });
    ui.horizontal(|ui| {
        ui.label(label(cjk, "工具", "Tool"));
        ui.label(tool_label(overlay, cjk));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(bindings.hint(Action::Attack, cjk));
        ui.label(label(cjk, "攻击", "Attack"));
        ui.label("/");
        ui.label(bindings.hint(Action::Use, cjk));
        ui.label(label(cjk, "使用", "Use"));
    });
    if let Some(notice) = notice_text(overlay.notice.as_deref(), cjk) {
        ui.label(notice);
    }
}

fn tool_label(overlay: &Overlay, cjk: bool) -> &'static str {
    if cjk {
        return overlay.tool.label();
    }
    match overlay.tool {
        crate::edit_tool::EditTool::Cell => "Cell",
        crate::edit_tool::EditTool::Smooth => "Smooth brush",
    }
}

fn notice_text(notice: Option<&str>, cjk: bool) -> Option<&str> {
    match (notice, cjk) {
        (Some(notice), true) => Some(notice),
        (Some(_), false) => Some("Status notice"),
        (None, _) => None,
    }
}

const fn save_failure_message(cjk: bool) -> &'static str {
    label(
        cjk,
        "保存失败。可重试保存，或安全退出后检查存档。",
        "Save failed. Retry saving or exit safely and inspect the world save.",
    )
}

fn exit_label(overlay: &Overlay, cjk: bool) -> &'static str {
    if overlay.save == SaveStatus::AbandonArmed {
        label(
            cjk,
            "放弃未保存修改并退出",
            "Abandon unsaved changes and exit",
        )
    } else {
        label(cjk, "退出游戏", "Exit game")
    }
}

pub(super) const fn label(cjk: bool, chinese: &'static str, english: &'static str) -> &'static str {
    if cjk { chinese } else { english }
}

#[cfg(test)]
mod tests {
    use super::super::contract::MovementSwitchStatus;
    use super::*;

    #[derive(Resource, Default)]
    struct SeenIntents(Vec<MenuIntent>);

    fn collect_intents(mut messages: MessageReader<MenuIntent>, mut seen: ResMut<SeenIntents>) {
        seen.0.extend(messages.read().copied());
    }

    fn discard_texture_deltas(mut outputs: Query<&mut EguiFullOutput, With<PlayerUiCamera>>) {
        for mut output in &mut outputs {
            if let Some(output) = output.0.as_mut() {
                output.textures_delta.clear();
            }
        }
    }

    fn clear_output(app: &mut App, camera: Entity) {
        if let Some(output) = app
            .world_mut()
            .get_mut::<EguiFullOutput>(camera)
            .unwrap()
            .0
            .as_mut()
        {
            output.textures_delta.clear();
        }
    }

    fn text_rect(shape: &egui::epaint::Shape, expected: &str) -> Option<egui::Rect> {
        match shape {
            egui::epaint::Shape::Text(text) if text.galley.text() == expected => {
                Some(shape.visual_bounding_rect())
            }
            egui::epaint::Shape::Vec(shapes) => {
                shapes.iter().find_map(|shape| text_rect(shape, expected))
            }
            _ => None,
        }
    }

    fn menu_app(overlay: Overlay) -> (App, Entity) {
        let mut app = App::new();
        app.init_resource::<Controls>()
            .init_resource::<PlayInput>()
            .init_resource::<ControlConfig>()
            .add_message::<MenuIntent>()
            .insert_resource(overlay)
            .init_resource::<SeenIntents>()
            .add_systems(
                PreUpdate,
                (button_intents, discard_texture_deltas, collect_intents).chain(),
            );
        app.world_mut().spawn((
            PlayerUiCamera,
            PlayerUiFont(false),
            EguiContext::default(),
            EguiInput::default(),
            EguiFullOutput::default(),
        ));
        app.world_mut().spawn((Window::default(), PrimaryWindow));
        for _ in 0..2 {
            app.update();
        }

        let camera = app
            .world_mut()
            .query_filtered::<Entity, With<PlayerUiCamera>>()
            .single(app.world())
            .unwrap();
        (app, camera)
    }

    fn click_menu_button(app: &mut App, camera: Entity, label: &str) {
        let (position, shapes) = {
            let output = app
                .world()
                .get::<EguiFullOutput>(camera)
                .and_then(|output| output.as_ref())
                .unwrap();
            (
                output
                    .shapes
                    .iter()
                    .find_map(|shape| text_rect(&shape.shape, label))
                    .map(|rect| rect.center()),
                format!("{:#?}", output.shapes),
            )
        };
        clear_output(app, camera);
        let position = position.unwrap_or_else(|| panic!("按钮 {label} 文字未离屏布局：{shapes}"));
        for pressed in [true, false] {
            app.world_mut()
                .get_mut::<EguiInput>(camera)
                .unwrap()
                .events
                .extend([
                    egui::Event::PointerMoved(position),
                    egui::Event::PointerButton {
                        pos: position,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ]);
            app.update();
        }
        clear_output(app, camera);
    }

    // 离屏菜单按钮点击会生成对应意图，覆盖实际 egui 布局与事件处理。
    #[test]
    fn menu_button_emits_its_intent_after_a_pointer_click() {
        let (mut app, camera) = menu_app(Overlay {
            panel: Panel::Menu,
            ..default()
        });
        click_menu_button(&mut app, camera, "Controls");
        assert_eq!(app.world().resource::<SeenIntents>().0, [MenuIntent::Help]);
    }

    // 设置入口、指定槽位和恢复默认都通过实际离屏按钮发送明确意图。
    #[test]
    fn settings_buttons_send_the_selected_binding_operation() {
        use super::super::control_settings::{ControlIntent, Slot, Target};

        let (mut app, camera) = menu_app(Overlay {
            panel: Panel::Menu,
            ..default()
        });
        click_menu_button(&mut app, camera, "Control settings");
        assert_eq!(
            app.world().resource::<SeenIntents>().0,
            [MenuIntent::Settings]
        );

        let (mut app, camera) = menu_app(Overlay {
            panel: Panel::Settings,
            ..default()
        });
        let forward = app
            .world()
            .resource::<Controls>()
            .0
            .hint(Action::Forward, false);
        click_menu_button(&mut app, camera, &forward);
        click_menu_button(&mut app, camera, "Restore defaults");
        assert_eq!(
            app.world().resource::<SeenIntents>().0,
            [
                MenuIntent::Control(ControlIntent::Capture(Slot {
                    action: Action::Forward,
                    target: Target::Replace(0)
                })),
                MenuIntent::Control(ControlIntent::Reset),
            ]
        );
    }

    // 同一模式按钮在等待宿主时仍显示，但点击不发送第二条切换请求。
    #[test]
    fn movement_button_only_sends_an_intent_when_ready() {
        for (status, expected) in [
            (
                MovementSwitchStatus::Ready(None),
                Some(MenuIntent::SwitchMovement),
            ),
            (MovementSwitchStatus::Waiting, None),
        ] {
            let (mut app, camera) = menu_app(Overlay {
                panel: Panel::Menu,
                movement: MovementMode::Walking,
                movement_switch: status,
                ..default()
            });
            click_menu_button(&mut app, camera, "Switch to free flight");
            let seen = &app.world().resource::<SeenIntents>().0;
            assert!(seen.iter().copied().eq(expected));
        }
    }

    // 回读实际绘制的两条线；HUD 内容、窗口大小和视口变化只影响各自布局。
    #[test]
    fn crosshair_is_drawn_at_the_active_game_viewport_center() {
        use bevy::{camera::Viewport, window::WindowResolution};
        use devtools::UiInputCapture;

        let mut app = App::new();
        app.init_resource::<Controls>()
            .init_resource::<PlayInput>()
            .init_resource::<ControlConfig>()
            .add_message::<MenuIntent>()
            .init_resource::<Overlay>()
            .init_resource::<UiInputRouting>()
            .add_systems(PreUpdate, (button_intents, discard_texture_deltas).chain());
        let window = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .id();
        let game_camera = app
            .world_mut()
            .spawn((Camera::default(), PrimaryGameCamera))
            .id();
        let ui_camera = app
            .world_mut()
            .spawn((
                PlayerUiCamera,
                PlayerUiFont(false),
                EguiContext::default(),
                EguiInput::default(),
                EguiFullOutput::default(),
            ))
            .id();

        for (size, viewport, overlay, center) in [
            (
                (1000, 800),
                None,
                Overlay::default(),
                egui::pos2(500.0, 400.0),
            ),
            (
                (1200, 600),
                None,
                Overlay {
                    capture: CaptureStatus::Grabbed,
                    notice: Some("Status from the running world".to_owned()),
                    ..default()
                },
                egui::pos2(600.0, 300.0),
            ),
            (
                (1200, 600),
                Some(Viewport {
                    physical_position: UVec2::new(40, 60),
                    physical_size: UVec2::new(600, 360),
                    ..default()
                }),
                Overlay {
                    save: SaveStatus::Fault,
                    ..default()
                },
                egui::pos2(340.0, 240.0),
            ),
        ] {
            let world = app.world_mut();
            world.get_mut::<Window>(window).unwrap().resolution =
                WindowResolution::new(size.0, size.1);
            world.get_mut::<Camera>(game_camera).unwrap().viewport = viewport;
            world.insert_resource(overlay);
            app.update();
            let lines = crosshair_lines(app.world(), ui_camera);
            assert_eq!(lines.len(), 2);
            for [start, end] in lines {
                assert_eq!(start.lerp(end, 0.5), center);
            }
        }

        app.world_mut().resource_mut::<Overlay>().panel = Panel::Menu;
        app.update();
        assert!(crosshair_lines(app.world(), ui_camera).is_empty());

        app.world_mut().resource_mut::<Overlay>().panel = Panel::Closed;
        app.world_mut().resource_mut::<UiInputRouting>().0 = Some(UiInputCapture {
            game_view_visible: true,
            keyboard_captured: false,
            look_allowed: false,
        });
        app.update();
        assert!(crosshair_lines(app.world(), ui_camera).is_empty());
    }

    fn crosshair_lines(world: &World, camera: Entity) -> Vec<[egui::Pos2; 2]> {
        world
            .get::<EguiFullOutput>(camera)
            .and_then(|output| output.as_ref())
            .unwrap()
            .shapes
            .iter()
            .filter_map(|shape| match shape.shape {
                egui::Shape::LineSegment { points, stroke }
                    if stroke.color == egui::Color32::LIGHT_GREEN =>
                {
                    Some(points)
                }
                _ => None,
            })
            .collect()
    }

    // 离屏操作说明读取已生效键位，并按当前运行方式显示动作。
    #[test]
    fn help_uses_current_bindings_and_movement_mode() {
        let (mut app, camera) = menu_app(Overlay {
            panel: Panel::Help,
            movement: MovementMode::Walking,
            ..default()
        });
        let mut controls = app.world_mut().resource_mut::<Controls>();
        controls.0 = controls
            .0
            .replacing(
                Action::Attack,
                &[player_controls::Trigger::Key(KeyCode::KeyX)],
            )
            .unwrap();
        app.update();
        let output = app
            .world()
            .get::<EguiFullOutput>(camera)
            .unwrap()
            .as_ref()
            .unwrap();
        for expected in ["Jump", "Attack", "X"] {
            assert!(
                output
                    .shapes
                    .iter()
                    .any(|shape| text_rect(&shape.shape, expected).is_some()),
                "未绘制 {expected}"
            );
        }
        for removed in ["Ascend", "Left mouse"] {
            assert!(
                !output
                    .shapes
                    .iter()
                    .any(|shape| text_rect(&shape.shape, removed).is_some()),
                "绘制了 {removed}"
            );
        }
    }

    // 保存失败状态同时提示重试路径，避免错误状态只留下退出操作。
    #[test]
    fn save_failure_status_offers_retry() {
        let overlay = Overlay {
            save: SaveStatus::Fault,
            ..default()
        };
        assert!(overlay.save.retry_available());
        assert!(save_failure_message(false).contains("Save failed"));
        assert!(save_failure_message(false).contains("Retry saving"));
    }

    // 有 CJK 字体时 HUD 保留宿主给出的重要状态通知。
    #[test]
    fn cjk_status_keeps_notice_text() {
        let overlay = Overlay {
            capture: CaptureStatus::Grabbed,
            notice: Some("世界仍在保存".to_owned()),
            ..default()
        };
        assert_eq!(
            notice_text(overlay.notice.as_deref(), true),
            Some("世界仍在保存")
        );
    }

    // 放弃退出状态的标签明确说明会丢弃未保存修改。
    #[test]
    fn armed_exit_label_warns_about_unsaved_changes() {
        let overlay = Overlay {
            save: SaveStatus::AbandonArmed,
            ..default()
        };
        assert_eq!(
            exit_label(&overlay, false),
            "Abandon unsaved changes and exit"
        );
    }
}
