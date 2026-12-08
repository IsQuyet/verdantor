use bevy::app::AppExit;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy::ui::RelativeCursorPosition;
use bevy::window::{CursorOptions, PresentMode, PrimaryWindow, WindowFocused};

use crate::camera::{
    CameraState, ClientStep, DEFAULT_LOOK_SENSITIVITY, ViewConfig, apply_cursor_lock,
};

const OVERLAY_BG: Color = Color::srgba(0.03, 0.05, 0.09, 0.64);
const CARD_BG: Color = Color::srgba(0.08, 0.11, 0.16, 0.94);
const CARD_BORDER: Color = Color::srgba(0.32, 0.45, 0.62, 0.78);
const ROW_BG: Color = Color::srgba(0.11, 0.15, 0.21, 0.85);

const BTN_BG: Color = Color::srgba(0.16, 0.21, 0.29, 0.95);
const BTN_HOVER_BG: Color = Color::srgba(0.23, 0.30, 0.40, 0.98);
const BTN_PRESS_BG: Color = Color::srgba(0.12, 0.16, 0.23, 0.98);
const BTN_BORDER: Color = Color::srgba(0.36, 0.46, 0.60, 0.70);
const BTN_HOVER_BORDER: Color = Color::srgba(0.58, 0.74, 0.92, 0.95);

const ACCENT_BG: Color = Color::srgba(0.15, 0.38, 0.48, 0.96);
const ACCENT_HOVER_BG: Color = Color::srgba(0.20, 0.48, 0.60, 0.98);
const ACCENT_BORDER: Color = Color::srgba(0.42, 0.82, 0.92, 0.92);

const QUIT_BG: Color = Color::srgba(0.34, 0.15, 0.17, 0.95);
const QUIT_HOVER_BG: Color = Color::srgba(0.46, 0.20, 0.22, 0.98);
const QUIT_BORDER: Color = Color::srgba(0.76, 0.38, 0.40, 0.78);

const TEXT_PRIMARY: Color = Color::srgb(0.95, 0.97, 1.0);
const TEXT_MUTED: Color = Color::srgb(0.72, 0.79, 0.88);
const TEXT_WARN: Color = Color::srgb(0.96, 0.76, 0.38);

const VIEW_DISTANCE_LODS: [u8; 3] = [1, 2, 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameMode {
    Playing,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PausePage {
    Main,
    Settings,
}

#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct PauseMenuState {
    pub mode: GameMode,
    pub page: PausePage,
    pub window_unfocused: bool,
    pub prev_window_focused: bool,
    pub sensitivity_scale: f32,
}

impl Default for PauseMenuState {
    fn default() -> Self {
        Self {
            mode: GameMode::Paused,
            page: PausePage::Main,
            window_unfocused: false,
            prev_window_focused: true,
            sensitivity_scale: 1.0,
        }
    }
}

impl PauseMenuState {
    pub const MIN_SENSITIVITY_SCALE: f32 = 0.25;
    pub const MAX_SENSITIVITY_SCALE: f32 = 3.0;
    pub const SENSITIVITY_STEP: f32 = 0.25;

    #[inline]
    pub const fn is_playing(&self) -> bool {
        matches!(self.mode, GameMode::Playing)
    }
}

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MenuAction {
    Resume,
    OpenSettings,
    SaveAndQuit,
    ToggleVsync,
    SensitivityDown,
    SensitivityUp,
    ViewDistance(u8),
    Back,
}

#[derive(Component)]
struct PauseMenuOverlay;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum MenuPageNode {
    Main,
    Settings,
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum MenuTextSlot {
    Title,
    Subtitle,
    Vsync,
    Sensitivity,
    ViewDist,
    ViewOption(u8),
}

#[derive(Component)]
struct MenuButton(MenuAction);

pub struct MenuPlugin;

impl Plugin for MenuPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PauseMenuState>()
            .add_systems(Startup, spawn_pause_menu)
            .add_systems(Update, drive_pause_menu.in_set(ClientStep::Menu));
    }
}

fn spawn_pause_menu(
    mut commands: Commands,
    view_config: Res<ViewConfig>,
    menu: Res<PauseMenuState>,
    primary: Query<&Window, With<PrimaryWindow>>,
) {
    let vsync_on = primary
        .single()
        .is_ok_and(|w| w.present_mode == PresentMode::AutoVsync);
    let initially_unfocused = primary.single().is_ok_and(|w| !w.focused);
    let (title, subtitle, subtitle_color) = if initially_unfocused {
        (
            "PAUSED - WINDOW UNFOCUSED",
            "Window lost focus - click window then Resume",
            TEXT_WARN,
        )
    } else {
        (
            "PAUSED",
            "Click Resume or press Esc to continue",
            TEXT_MUTED,
        )
    };

    commands
        .spawn((
            PauseMenuOverlay,
            GlobalZIndex(20),
            Visibility::Inherited,
            Node {
                position_type: PositionType::Absolute,
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(OVERLAY_BG),
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: Val::Px(460.0),
                    padding: UiRect::all(Val::Px(24.0)),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Stretch,
                    row_gap: Val::Px(14.0),
                    border: UiRect::all(Val::Px(1.5)),
                    border_radius: BorderRadius::all(Val::Px(10.0)),
                    ..default()
                },
                BackgroundColor(CARD_BG),
                BorderColor::all(CARD_BORDER),
            ))
            .with_children(|card| {
                card.spawn((Node {
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(4.0),
                    margin: UiRect::bottom(Val::Px(4.0)),
                    ..default()
                },))
                    .with_children(|header| {
                        header.spawn((
                            MenuTextSlot::Title,
                            Text::new(title),
                            TextFont::from_font_size(FontSize::Px(24.0)),
                            TextColor(TEXT_PRIMARY),
                        ));
                        header.spawn((
                            MenuTextSlot::Subtitle,
                            Text::new(subtitle),
                            TextFont::from_font_size(FontSize::Px(13.0)),
                            TextColor(subtitle_color),
                        ));
                    });

                // Main page
                card.spawn((
                    MenuPageNode::Main,
                    Visibility::Inherited,
                    Node {
                        display: Display::Flex,
                        flex_direction: FlexDirection::Column,
                        align_items: AlignItems::Stretch,
                        row_gap: Val::Px(10.0),
                        ..default()
                    },
                ))
                .with_children(|main_page| {
                    spawn_action_button(
                        main_page,
                        "Resume",
                        MenuAction::Resume,
                        ACCENT_BG,
                        ACCENT_BORDER,
                        (),
                    );
                    spawn_action_button(
                        main_page,
                        "Settings",
                        MenuAction::OpenSettings,
                        BTN_BG,
                        BTN_BORDER,
                        (),
                    );
                    spawn_action_button(
                        main_page,
                        "Save & Quit",
                        MenuAction::SaveAndQuit,
                        QUIT_BG,
                        QUIT_BORDER,
                        (),
                    );
                });

                // Settings page
                card.spawn((
                    MenuPageNode::Settings,
                    Visibility::Hidden,
                    Node {
                        display: Display::None,
                        flex_direction: FlexDirection::Column,
                        align_items: AlignItems::Stretch,
                        row_gap: Val::Px(10.0),
                        ..default()
                    },
                ))
                .with_children(|settings| {
                    // VSync row
                    spawn_setting_row(settings, "VSync", |row| {
                        spawn_compact_button(
                            row,
                            if vsync_on { "ON" } else { "OFF" },
                            MenuAction::ToggleVsync,
                            Val::Px(88.0),
                            MenuTextSlot::Vsync,
                        );
                    });

                    // Mouse Sensitivity row
                    spawn_setting_row(settings, "Mouse Sensitivity", |row| {
                        row.spawn(Node {
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(8.0),
                            ..default()
                        })
                        .with_children(|ctrl| {
                            spawn_compact_button(
                                ctrl,
                                "-",
                                MenuAction::SensitivityDown,
                                Val::Px(36.0),
                                (),
                            );
                            ctrl.spawn((
                                MenuTextSlot::Sensitivity,
                                Text::new(format!("{:.2}x", menu.sensitivity_scale)),
                                TextFont::from_font_size(FontSize::Px(15.0)),
                                TextColor(TEXT_PRIMARY),
                            ));
                            spawn_compact_button(
                                ctrl,
                                "+",
                                MenuAction::SensitivityUp,
                                Val::Px(36.0),
                                (),
                            );
                        });
                    });

                    // View Distance block
                    settings
                        .spawn((
                            Node {
                                flex_direction: FlexDirection::Column,
                                align_items: AlignItems::Stretch,
                                row_gap: Val::Px(8.0),
                                padding: UiRect::axes(Val::Px(12.0), Val::Px(10.0)),
                                border_radius: BorderRadius::all(Val::Px(6.0)),
                                ..default()
                            },
                            BackgroundColor(ROW_BG),
                        ))
                        .with_children(|vd| {
                            vd.spawn(Node {
                                flex_direction: FlexDirection::Row,
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                ..default()
                            })
                            .with_children(|top| {
                                top.spawn((
                                    Text::new("View Distance"),
                                    TextFont::from_font_size(FontSize::Px(15.0)),
                                    TextColor(TEXT_PRIMARY),
                                ));
                                top.spawn((
                                    MenuTextSlot::ViewDist,
                                    Text::new(format_view_distance(
                                        *view_config,
                                        view_config.lod_max,
                                    )),
                                    TextFont::from_font_size(FontSize::Px(14.0)),
                                    TextColor(TEXT_MUTED),
                                ));
                            });

                            vd.spawn(Node {
                                flex_direction: FlexDirection::Row,
                                justify_content: JustifyContent::SpaceBetween,
                                column_gap: Val::Px(8.0),
                                ..default()
                            })
                            .with_children(|opts| {
                                for lod in VIEW_DISTANCE_LODS {
                                    let label = format_view_distance(*view_config, lod);
                                    spawn_compact_button(
                                        opts,
                                        &label,
                                        MenuAction::ViewDistance(lod),
                                        Val::Percent(32.0),
                                        MenuTextSlot::ViewOption(lod),
                                    );
                                }
                            });
                        });

                    spawn_action_button(settings, "Back", MenuAction::Back, BTN_BG, BTN_BORDER, ());
                });
            });
        });
}

fn spawn_action_button(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    action: MenuAction,
    bg: Color,
    border: Color,
    label_marker: impl Bundle,
) {
    parent
        .spawn((
            MenuButton(action),
            RelativeCursorPosition::default(),
            Node {
                height: Val::Px(42.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(bg),
            BorderColor::all(border),
        ))
        .with_children(|btn| {
            btn.spawn((
                Text::new(label),
                TextFont::from_font_size(FontSize::Px(16.0)),
                TextColor(TEXT_PRIMARY),
                label_marker,
            ));
        });
}

fn spawn_compact_button(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    action: MenuAction,
    width: Val,
    label_marker: impl Bundle,
) {
    parent
        .spawn((
            MenuButton(action),
            RelativeCursorPosition::default(),
            Node {
                width,
                height: Val::Px(34.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(5.0)),
                ..default()
            },
            BackgroundColor(BTN_BG),
            BorderColor::all(BTN_BORDER),
        ))
        .with_children(|btn| {
            btn.spawn((
                Text::new(label),
                TextFont::from_font_size(FontSize::Px(14.0)),
                TextColor(TEXT_PRIMARY),
                label_marker,
            ));
        });
}

fn spawn_setting_row(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    build_right: impl FnOnce(&mut ChildSpawnerCommands),
) {
    parent
        .spawn((
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                padding: UiRect::axes(Val::Px(12.0), Val::Px(10.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(ROW_BG),
        ))
        .with_children(|row| {
            row.spawn((
                Text::new(label),
                TextFont::from_font_size(FontSize::Px(15.0)),
                TextColor(TEXT_PRIMARY),
            ));
            build_right(row);
        });
}

type MenuPageQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static MenuPageNode,
        &'static mut Node,
        &'static mut Visibility,
    ),
    Without<PauseMenuOverlay>,
>;
type MenuButtonQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static MenuButton,
        &'static mut RelativeCursorPosition,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
>;

#[derive(SystemParam)]
struct MenuNodes<'w, 's> {
    overlay: Query<'w, 's, &'static mut Visibility, With<PauseMenuOverlay>>,
    pages: MenuPageQuery<'w, 's>,
    buttons: MenuButtonQuery<'w, 's>,
}

#[inline]
const fn page_matches(page: PausePage, action: MenuAction) -> bool {
    match page {
        PausePage::Main => matches!(
            action,
            MenuAction::Resume | MenuAction::OpenSettings | MenuAction::SaveAndQuit
        ),
        PausePage::Settings => matches!(
            action,
            MenuAction::ToggleVsync
                | MenuAction::SensitivityDown
                | MenuAction::SensitivityUp
                | MenuAction::ViewDistance(_)
                | MenuAction::Back
        ),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "菜单状态机在单帧内同步窗口焦点、光标锁定、设置参数与 UI 视图"
)]
fn drive_pause_menu(
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut focus_events: MessageReader<WindowFocused>,
    mut menu: ResMut<PauseMenuState>,
    mut cam_state: ResMut<CameraState>,
    mut view_config: ResMut<ViewConfig>,
    mut primary: Query<(&mut Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut nodes: MenuNodes,
    mut texts: Query<(&MenuTextSlot, &mut Text, &mut TextColor)>,
    mut exit: MessageWriter<AppExit>,
) {
    cam_state.just_locked_this_frame = false;
    if !cam_state.interactive {
        focus_events.clear();
        return;
    }

    let mut saw_lost_focus = false;
    let mut saw_gain_focus = false;
    for ev in focus_events.read() {
        if ev.focused {
            saw_gain_focus = true;
        } else {
            saw_lost_focus = true;
        }
    }

    let window_focused_flag = primary.single().is_ok_and(|(w, _)| w.focused);
    let lost_focus_now = saw_lost_focus || !window_focused_flag;
    let regained_focus_now = !lost_focus_now && (saw_gain_focus || !menu.prev_window_focused);
    menu.prev_window_focused = window_focused_flag && !saw_lost_focus;

    let prev_mode = menu.mode;
    let prev_page = menu.page;

    if lost_focus_now {
        if menu.mode == GameMode::Playing {
            menu.mode = GameMode::Paused;
            menu.page = PausePage::Main;
        }
        menu.window_unfocused = true;
    } else if regained_focus_now {
        menu.window_unfocused = false;
    }

    let can_interact = !lost_focus_now && !menu.window_unfocused;
    if can_interact {
        if keys.just_pressed(KeyCode::Escape) {
            match (menu.mode, menu.page) {
                (GameMode::Playing, _) => {
                    menu.mode = GameMode::Paused;
                    menu.page = PausePage::Main;
                }
                (GameMode::Paused, PausePage::Settings) => {
                    menu.page = PausePage::Main;
                }
                (GameMode::Paused, PausePage::Main) => {
                    if let Ok((mut window, _)) = primary.single_mut() {
                        enter_playing(&mut menu, &mut cam_state, &mut window);
                    }
                }
            }
        } else if menu.mode == GameMode::Paused && !regained_focus_now {
            let left_just_pressed = mouse_buttons.just_pressed(MouseButton::Left);
            if left_just_pressed {
                let mut triggered = None;
                for (btn, rel_cursor, _, _) in &nodes.buttons {
                    if page_matches(menu.page, btn.0) && rel_cursor.cursor_over {
                        triggered = Some(btn.0);
                        break;
                    }
                }
                if let Some(action) = triggered {
                    apply_menu_action(
                        action,
                        &mut menu,
                        &mut cam_state,
                        &mut view_config,
                        &mut primary,
                        &mut exit,
                    );
                }
            }
        }
    }

    if menu.mode != prev_mode || menu.page != prev_page {
        for (_, mut rel_cursor, _, _) in &mut nodes.buttons {
            rel_cursor.cursor_over = false;
        }
    }

    // 统一维护 Playing / Paused 下的光标锁定与隐藏不变量。
    let should_lock = menu.mode == GameMode::Playing && can_interact;
    cam_state.cursor_locked = should_lock;
    if let Ok((window, mut cursor_options)) = primary.single_mut() {
        apply_cursor_lock(&mut cursor_options, should_lock);
        sync_menu_ui(
            &menu,
            &view_config,
            window.present_mode == PresentMode::AutoVsync,
            mouse_buttons.pressed(MouseButton::Left),
            &mut nodes,
            &mut texts,
        );
    }
}

fn enter_playing(menu: &mut PauseMenuState, cam_state: &mut CameraState, window: &mut Window) {
    menu.mode = GameMode::Playing;
    menu.page = PausePage::Main;
    cam_state.cursor_locked = true;
    cam_state.just_locked_this_frame = true;
    if window.width() > 0.0 && window.height() > 0.0 {
        window.set_cursor_position(Some(Vec2::new(window.width() * 0.5, window.height() * 0.5)));
    }
}

fn apply_menu_action(
    action: MenuAction,
    menu: &mut PauseMenuState,
    cam_state: &mut CameraState,
    view_config: &mut ViewConfig,
    primary: &mut Query<(&mut Window, &mut CursorOptions), With<PrimaryWindow>>,
    exit: &mut MessageWriter<AppExit>,
) {
    match (menu.page, action) {
        (PausePage::Main, MenuAction::Resume) => {
            if let Ok((mut window, _)) = primary.single_mut() {
                enter_playing(menu, cam_state, &mut window);
            }
        }
        (PausePage::Main, MenuAction::OpenSettings) => {
            menu.page = PausePage::Settings;
        }
        (PausePage::Main, MenuAction::SaveAndQuit) => {
            exit.write(AppExit::Success);
        }
        (PausePage::Settings, MenuAction::ToggleVsync) => {
            if let Ok((mut window, _)) = primary.single_mut() {
                window.present_mode = if window.present_mode == PresentMode::AutoVsync {
                    PresentMode::AutoNoVsync
                } else {
                    PresentMode::AutoVsync
                };
            }
        }
        (PausePage::Settings, MenuAction::SensitivityDown) => {
            step_sensitivity(menu, cam_state, -1.0);
        }
        (PausePage::Settings, MenuAction::SensitivityUp) => {
            step_sensitivity(menu, cam_state, 1.0);
        }
        (PausePage::Settings, MenuAction::ViewDistance(lod)) => {
            view_config.lod_max = lod.min(world::MAX_LOD_LEVEL);
        }
        (PausePage::Settings, MenuAction::Back) => {
            menu.page = PausePage::Main;
        }
        _ => {}
    }
}

fn step_sensitivity(menu: &mut PauseMenuState, cam_state: &mut CameraState, dir: f32) {
    let next = (menu.sensitivity_scale + dir * PauseMenuState::SENSITIVITY_STEP).clamp(
        PauseMenuState::MIN_SENSITIVITY_SCALE,
        PauseMenuState::MAX_SENSITIVITY_SCALE,
    );
    menu.sensitivity_scale = next;
    cam_state.look_sensitivity = DEFAULT_LOOK_SENSITIVITY * next;
}

fn sync_menu_ui(
    menu: &PauseMenuState,
    view_config: &ViewConfig,
    vsync_on: bool,
    left_held: bool,
    nodes: &mut MenuNodes,
    texts: &mut Query<(&MenuTextSlot, &mut Text, &mut TextColor)>,
) {
    let paused = menu.mode == GameMode::Paused;
    if let Ok(mut vis) = nodes.overlay.single_mut() {
        let next = if paused {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *vis != next {
            *vis = next;
        }
    }

    for (kind, mut node, mut vis) in &mut nodes.pages {
        let active = paused
            && match kind {
                MenuPageNode::Main => menu.page == PausePage::Main,
                MenuPageNode::Settings => menu.page == PausePage::Settings,
            };
        let next_display = if active { Display::Flex } else { Display::None };
        let next_vis = if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if node.display != next_display {
            node.display = next_display;
        }
        if *vis != next_vis {
            *vis = next_vis;
        }
    }

    if !paused {
        return;
    }

    let (title, subtitle, subtitle_color) = if menu.window_unfocused {
        (
            "PAUSED - WINDOW UNFOCUSED",
            "Window lost focus - click window then Resume",
            TEXT_WARN,
        )
    } else if menu.page == PausePage::Settings {
        (
            "SETTINGS",
            "Changes apply immediately (Esc to go back)",
            TEXT_MUTED,
        )
    } else {
        (
            "PAUSED",
            "Click Resume or press Esc to continue",
            TEXT_MUTED,
        )
    };

    for (slot, mut text, mut color) in texts.iter_mut() {
        match *slot {
            MenuTextSlot::Title if text.0 != title => {
                text.0.clear();
                text.0.push_str(title);
            }
            MenuTextSlot::Subtitle => {
                if text.0 != subtitle {
                    text.0.clear();
                    text.0.push_str(subtitle);
                }
                if color.0 != subtitle_color {
                    color.0 = subtitle_color;
                }
            }
            MenuTextSlot::Vsync if menu.page == PausePage::Settings => {
                let vsync_label = if vsync_on { "ON" } else { "OFF" };
                if text.0 != vsync_label {
                    text.0.clear();
                    text.0.push_str(vsync_label);
                }
            }
            MenuTextSlot::Sensitivity if menu.page == PausePage::Settings => {
                let sens_label = format!("{:.2}x", menu.sensitivity_scale);
                if text.0 != sens_label {
                    text.0.clear();
                    text.0.push_str(&sens_label);
                }
            }
            MenuTextSlot::ViewDist if menu.page == PausePage::Settings => {
                let vd_label = format_view_distance(*view_config, view_config.lod_max);
                if text.0 != vd_label {
                    text.0.clear();
                    text.0.push_str(&vd_label);
                }
            }
            MenuTextSlot::ViewOption(lod) if menu.page == PausePage::Settings => {
                let expected = format_view_distance(*view_config, lod);
                if text.0 != expected {
                    text.0 = expected;
                }
            }
            _ => {}
        }
    }

    for (btn, rel_cursor, mut bg, mut border) in &mut nodes.buttons {
        let hovered = page_matches(menu.page, btn.0) && rel_cursor.cursor_over;
        let pressed = hovered && left_held;
        let is_accent = match btn.0 {
            MenuAction::Resume => true,
            MenuAction::ToggleVsync => vsync_on,
            MenuAction::ViewDistance(lod) => view_config.lod_max == lod,
            _ => false,
        };
        let is_quit = btn.0 == MenuAction::SaveAndQuit;

        let (next_bg, next_border) = if is_quit {
            if pressed {
                (BTN_PRESS_BG, QUIT_BORDER)
            } else if hovered {
                (QUIT_HOVER_BG, QUIT_BORDER)
            } else {
                (QUIT_BG, QUIT_BORDER)
            }
        } else if is_accent {
            if pressed {
                (BTN_PRESS_BG, ACCENT_BORDER)
            } else if hovered {
                (ACCENT_HOVER_BG, ACCENT_BORDER)
            } else {
                (ACCENT_BG, ACCENT_BORDER)
            }
        } else if pressed {
            (BTN_PRESS_BG, BTN_HOVER_BORDER)
        } else if hovered {
            (BTN_HOVER_BG, BTN_HOVER_BORDER)
        } else {
            (BTN_BG, BTN_BORDER)
        };

        if bg.0 != next_bg {
            bg.0 = next_bg;
        }
        let next_border_all = BorderColor::all(next_border);
        if *border != next_border_all {
            *border = next_border_all;
        }
    }
}

fn format_view_distance(view_config: ViewConfig, lod: u8) -> String {
    format!("{:.0}m (L{lod})", view_config.radius_for_lod(lod))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use bevy::gizmos::config::{DefaultGizmoConfigGroup, GizmoConfig, GizmoConfigStore};
    use bevy::gizmos::gizmos::GizmoStorage;
    use bevy::input::mouse::{AccumulatedMouseMotion, MouseScrollUnit, MouseWheel};
    use bevy::input::touch::TouchPhase;
    use bevy::window::{CursorGrabMode, WindowResolution};
    use world::{ContentRegistry, TerrainConfig, TerrainGenerator, WorldStorage, WorldStreamer};

    use super::*;
    use crate::camera::{CameraPlugin, FlyCamera};
    use crate::editing::{CrosshairRoot, EditState, EditTool, EditingPlugin};
    use crate::material::{SharedTerrainMaterial, TerrainMaterial};
    use crate::persist::{PersistExitPlugin, TempWorldDir, open_world_storage};
    use crate::player::{MoveMode, PlayerPlugin, PlayerState};
    use crate::world_sync::{StreamerHost, WorldSyncState};

    fn setup_interactive_test_app(
        vsync: PresentMode,
        storage: Option<Arc<WorldStorage>>,
    ) -> (App, Entity) {
        let mut app = App::new();
        let mut gizmo_store = GizmoConfigStore::default();
        gizmo_store.insert(GizmoConfig::default(), DefaultGizmoConfigGroup);
        app.init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<Time>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<TerrainMaterial>>()
            .insert_resource(gizmo_store)
            .init_resource::<GizmoStorage<DefaultGizmoConfigGroup, ()>>()
            .insert_resource(SharedTerrainMaterial(Handle::default()))
            .add_message::<WindowFocused>()
            .add_message::<MouseWheel>()
            .add_message::<AppExit>()
            .insert_resource(ViewConfig {
                radius_chunks: 2,
                lod_max: 3,
            })
            .insert_resource(CameraState::new(true))
            .insert_resource(PlayerState::default());

        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = match storage.clone() {
            Some(s) => WorldStreamer::with_storage(generator, default(), s),
            None => WorldStreamer::new(generator, default()),
        };
        streamer.update_focus(voxel::ChunkCoord::new(0, 0, 0), 2);
        let mut dummy_events = Vec::new();
        streamer.wait_until_idle(&mut dummy_events);

        app.insert_non_send(StreamerHost::from_streamer(streamer));
        app.insert_resource(WorldSyncState::new(false));

        let window_entity = app
            .world_mut()
            .spawn((
                PrimaryWindow,
                Window {
                    focused: true,
                    present_mode: vsync,
                    resolution: WindowResolution::new(1280, 720),
                    ..default()
                },
                CursorOptions::default(),
            ))
            .id();

        app.add_plugins((CameraPlugin, PlayerPlugin, EditingPlugin, MenuPlugin));
        if storage.is_some() {
            app.add_plugins(PersistExitPlugin);
        }

        // 触发一次 Startup。
        app.update();
        (app, window_entity)
    }

    fn click_menu_button(app: &mut App, target: MenuAction) {
        let world = app.world_mut();
        let mut q = world.query::<(&MenuButton, &mut RelativeCursorPosition)>();
        for (btn, mut rel) in q.iter_mut(world) {
            rel.cursor_over = btn.0 == target;
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();
    }

    fn press_key_once(app: &mut App, key: KeyCode) {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(key);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(key);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .clear();
    }

    fn title_text(app: &mut App) -> String {
        let world = app.world_mut();
        let mut q = world.query::<(&MenuTextSlot, &Text)>();
        q.iter(world)
            .find(|(slot, _)| **slot == MenuTextSlot::Title)
            .map(|(_, text)| text.0.clone())
            .unwrap()
    }

    #[test]
    fn interactive_cold_start_enters_paused_main_with_unlocked_cursor() {
        let (mut app, window_entity) = setup_interactive_test_app(PresentMode::AutoVsync, None);

        let menu = app.world().resource::<PauseMenuState>();
        assert_eq!(menu.mode, GameMode::Paused);
        assert_eq!(menu.page, PausePage::Main);
        assert!(!menu.window_unfocused);

        let cam_state = app.world().resource::<CameraState>();
        assert!(!cam_state.cursor_locked);
        assert!(cam_state.interactive);

        let cursor = app
            .world()
            .entity(window_entity)
            .get::<CursorOptions>()
            .unwrap();
        assert_eq!(cursor.grab_mode, CursorGrabMode::None);
        assert!(cursor.visible);
        assert_eq!(title_text(&mut app), "PAUSED");
    }

    #[test]
    fn paused_gates_blank_clicks_movement_look_and_editing() {
        let (mut app, window_entity) = setup_interactive_test_app(PresentMode::AutoVsync, None);

        let initial_cam = *app
            .world_mut()
            .query_filtered::<&Transform, With<FlyCamera>>()
            .single(app.world())
            .unwrap();
        let initial_yaw = app.world().resource::<CameraState>().yaw;
        let initial_pitch = app.world().resource::<CameraState>().pitch;

        // 暂停态点击窗口空白处（无按钮悬停）、按移动/切换键、拨动滚轮与鼠标移动。
        {
            let world = app.world_mut();
            world
                .resource_mut::<Time>()
                .advance_by(Duration::from_millis(16));
            world.resource_mut::<AccumulatedMouseMotion>().delta = Vec2::new(45.0, -30.0);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
            let mut keys = world.resource_mut::<ButtonInput<KeyCode>>();
            keys.press(KeyCode::KeyW);
            keys.press(KeyCode::Space);
            keys.press(KeyCode::KeyF);
            keys.press(KeyCode::Tab);
            keys.press(KeyCode::Digit2);
            keys.press(KeyCode::KeyE);
        }
        app.world_mut().write_message(MouseWheel {
            unit: MouseScrollUnit::Line,
            x: 0.0,
            y: 1.0,
            window: window_entity,
            phase: TouchPhase::Moved,
        });
        app.update();

        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Paused
        );
        let cam_state = app.world().resource::<CameraState>();
        assert!(!cam_state.cursor_locked);
        assert!((cam_state.yaw - initial_yaw).abs() < 1e-6);
        assert!((cam_state.pitch - initial_pitch).abs() < 1e-6);

        let cam_after = *app
            .world_mut()
            .query_filtered::<&Transform, With<FlyCamera>>()
            .single(app.world())
            .unwrap();
        assert_eq!(cam_after.translation, initial_cam.translation);
        assert_eq!(cam_after.rotation, initial_cam.rotation);

        assert_eq!(app.world().resource::<PlayerState>().mode, MoveMode::Fly);
        let edit_state = app.world().resource::<EditState>();
        assert_eq!(edit_state.tool, EditTool::Block);
        assert_eq!(edit_state.block_index, 0);
        assert!(edit_state.last_edit_ms.is_none());
        let crosshair_vis = *app
            .world_mut()
            .query_filtered::<&Visibility, With<CrosshairRoot>>()
            .single(app.world())
            .unwrap();
        assert_eq!(crosshair_vis, Visibility::Hidden);
    }

    #[test]
    fn unfocus_forces_paused_and_refocus_never_auto_locks_cursor() {
        let (mut app, window_entity) = setup_interactive_test_app(PresentMode::AutoVsync, None);

        // 点击 Resume 进入 Playing。
        click_menu_button(&mut app, MenuAction::Resume);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(app.world().resource::<CameraState>().cursor_locked);

        // 失去焦点 -> 立即强制暂停并解锁光标，显示失焦标题。
        app.world_mut()
            .entity_mut(window_entity)
            .get_mut::<Window>()
            .unwrap()
            .focused = false;
        app.world_mut().write_message(WindowFocused {
            window: window_entity,
            focused: false,
        });
        app.update();

        let menu = app.world().resource::<PauseMenuState>();
        assert_eq!(menu.mode, GameMode::Paused);
        assert_eq!(menu.page, PausePage::Main);
        assert!(menu.window_unfocused);
        assert!(!app.world().resource::<CameraState>().cursor_locked);
        let cursor = app
            .world()
            .entity(window_entity)
            .get::<CursorOptions>()
            .unwrap();
        assert_eq!(cursor.grab_mode, CursorGrabMode::None);
        assert!(cursor.visible);
        assert_eq!(title_text(&mut app), "PAUSED - WINDOW UNFOCUSED");

        // 点击后台窗口将其点到顶层重新聚焦（同时模拟落在 Resume 上的点击）：
        // 必须保持 Paused、绝不自动锁鼠、绝不穿透编辑。
        {
            let world = app.world_mut();
            let mut q = world.query::<(&MenuButton, &mut RelativeCursorPosition)>();
            for (btn, mut rel) in q.iter_mut(world) {
                rel.cursor_over = btn.0 == MenuAction::Resume;
            }
            world
                .entity_mut(window_entity)
                .get_mut::<Window>()
                .unwrap()
                .focused = true;
            world.write_message(WindowFocused {
                window: window_entity,
                focused: true,
            });
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        app.update();

        let menu = app.world().resource::<PauseMenuState>();
        assert_eq!(menu.mode, GameMode::Paused);
        assert!(!menu.window_unfocused);
        assert!(!app.world().resource::<CameraState>().cursor_locked);
        assert_eq!(title_text(&mut app), "PAUSED");
        assert!(app.world().resource::<EditState>().last_edit_ms.is_none());
    }

    #[test]
    fn resume_and_esc_transitions_skip_first_frame_look_and_click_and_center_cursor() {
        let (mut app, window_entity) = setup_interactive_test_app(PresentMode::AutoVsync, None);

        // 先将相机朝向近景地面，保证一旦发生点击穿透会立刻命中方块/地形。
        {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = cam_q.single_mut(world).unwrap();
            tf.translation = Vec3::new(8.25, 16.0, 8.25);
            tf.look_at(Vec3::new(8.25, 10.0, 8.25), Vec3::Y);
            world
                .entity_mut(window_entity)
                .get_mut::<Window>()
                .unwrap()
                .set_cursor_position(Some(Vec2::new(120.0, 90.0)));
        }

        // Main -> Settings；在 Settings 按 Esc 只退回 Main，不直接进 Playing。
        click_menu_button(&mut app, MenuAction::OpenSettings);
        assert_eq!(
            app.world().resource::<PauseMenuState>().page,
            PausePage::Settings
        );
        press_key_once(&mut app, KeyCode::Escape);
        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Paused);
            assert_eq!(menu.page, PausePage::Main);
            assert!(!app.world().resource::<CameraState>().cursor_locked);
        }

        // 在 Main 点击 Resume，同一帧附带大幅鼠标 delta 与 LMB 按下：
        // 必须进入 Playing、光标归位窗口中心、且跳过当帧 delta 并阻断编辑穿透。
        let yaw_before = app.world().resource::<CameraState>().yaw;
        let pitch_before = app.world().resource::<CameraState>().pitch;
        {
            let world = app.world_mut();
            let mut q = world.query::<(&MenuButton, &mut RelativeCursorPosition)>();
            for (btn, mut rel) in q.iter_mut(world) {
                rel.cursor_over = btn.0 == MenuAction::Resume;
            }
            world.resource_mut::<AccumulatedMouseMotion>().delta = Vec2::new(300.0, -200.0);
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        app.update();

        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Playing);
            let cam_state = app.world().resource::<CameraState>();
            assert!(cam_state.cursor_locked);
            assert!(cam_state.just_locked_this_frame);
            assert!((cam_state.yaw - yaw_before).abs() < 1e-6);
            assert!((cam_state.pitch - pitch_before).abs() < 1e-6);
            assert!(app.world().resource::<EditState>().last_edit_ms.is_none());
            let win = app.world().entity(window_entity).get::<Window>().unwrap();
            assert_eq!(win.cursor_position(), Some(Vec2::new(640.0, 360.0)));
        }

        // 下一帧正常移动视角（清空左键后移动鼠标）。
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .release(MouseButton::Left);
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .clear();
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::new(40.0, 0.0);
        app.update();
        let cam_state = app.world().resource::<CameraState>();
        assert!(!cam_state.just_locked_this_frame);
        assert!((cam_state.yaw - (yaw_before - 40.0 * DEFAULT_LOOK_SENSITIVITY)).abs() < 1e-6);

        // Playing 按 Esc -> 回到 Paused (Main) 并解锁光标；再按 Esc -> 回到 Playing。
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::ZERO;
        press_key_once(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Paused
        );
        assert!(!app.world().resource::<CameraState>().cursor_locked);

        press_key_once(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(app.world().resource::<CameraState>().cursor_locked);
    }

    #[test]
    fn settings_update_vsync_sensitivity_and_view_distance_immediately() {
        let (mut app, window_entity) = setup_interactive_test_app(PresentMode::AutoNoVsync, None);
        click_menu_button(&mut app, MenuAction::OpenSettings);

        // 1. VSync 初始同步启动状态 (OFF)，点击切换为 ON 再切回 OFF。
        assert_eq!(
            app.world()
                .entity(window_entity)
                .get::<Window>()
                .unwrap()
                .present_mode,
            PresentMode::AutoNoVsync
        );
        click_menu_button(&mut app, MenuAction::ToggleVsync);
        assert_eq!(
            app.world()
                .entity(window_entity)
                .get::<Window>()
                .unwrap()
                .present_mode,
            PresentMode::AutoVsync
        );
        click_menu_button(&mut app, MenuAction::ToggleVsync);
        assert_eq!(
            app.world()
                .entity(window_entity)
                .get::<Window>()
                .unwrap()
                .present_mode,
            PresentMode::AutoNoVsync
        );

        // 2. 灵敏度步进并同步至 CameraState。
        click_menu_button(&mut app, MenuAction::SensitivityUp);
        assert!((app.world().resource::<PauseMenuState>().sensitivity_scale - 1.25).abs() < 1e-6);
        assert!(
            (app.world().resource::<CameraState>().look_sensitivity
                - DEFAULT_LOOK_SENSITIVITY * 1.25)
                .abs()
                < 1e-7
        );
        click_menu_button(&mut app, MenuAction::SensitivityDown);
        click_menu_button(&mut app, MenuAction::SensitivityDown);
        assert!((app.world().resource::<PauseMenuState>().sensitivity_scale - 0.75).abs() < 1e-6);

        // 3. 视距切换实时更新 ViewConfig 并同步相机远裁面/雾距。
        click_menu_button(&mut app, MenuAction::ViewDistance(1));
        assert_eq!(app.world().resource::<ViewConfig>().lod_max, 1);
        let far_l1 = match app
            .world_mut()
            .query_filtered::<&Projection, With<FlyCamera>>()
            .single(app.world())
            .unwrap()
        {
            Projection::Perspective(p) => p.far,
            _ => panic!("expected perspective projection"),
        };
        assert_eq!(
            far_l1,
            ViewConfig {
                radius_chunks: 2,
                lod_max: 1
            }
            .far_clip()
        );

        click_menu_button(&mut app, MenuAction::ViewDistance(2));
        assert_eq!(app.world().resource::<ViewConfig>().lod_max, 2);
    }

    #[test]
    fn save_and_quit_flushes_dirty_chunks_and_player_pose_and_exits() {
        let temp_dir = TempWorldDir::prepare(None).expect("temp dir");
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();
        {
            let (storage, _, _) = open_world_storage(temp_dir.path(), base_reg).expect("open");
            let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, Some(storage));

            // 模拟修改位姿、行走模式与一块脏方块。
            {
                let world = app.world_mut();
                world.resource_mut::<CameraState>().yaw = 0.77;
                world.resource_mut::<CameraState>().pitch = -0.33;
                world.resource_mut::<PlayerState>().mode = MoveMode::Walk;
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                cam_q.single_mut(world).unwrap().translation = Vec3::new(11.5, 21.0, -5.25);
                let mut host = world.non_send_mut::<StreamerHost>();
                let out = host.streamer.edit_block([2, 20, 2], brick);
                assert_eq!(out.modified_voxels, 1);
            }

            click_menu_button(&mut app, MenuAction::SaveAndQuit);
            assert_eq!(app.should_exit(), Some(AppExit::Success));
        }

        let (reopened, meta, _) = open_world_storage(temp_dir.path(), base_reg).expect("reopen");
        assert_eq!(meta.player_pos, [11.5, 21.0, -5.25]);
        assert_eq!(meta.player_yaw_pitch, [0.77, -0.33]);
        assert!(meta.walk_mode);
        let stats = reopened.stats();
        assert_eq!(stats.saved_chunks, 1);
        assert_eq!(stats.pending_dirty, 0);
        reopened.flush_and_shutdown().expect("shutdown");
    }
}
