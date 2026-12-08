use std::time::{Duration, Instant};

use bevy::app::{AppExit, OnAppExitSystems};
use bevy::camera::ClearColorConfig;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::render::view::Msaa;
use bevy::text::FontSize;
use bevy::ui::RelativeCursorPosition;
use bevy::window::{CursorOptions, PresentMode, PrimaryWindow, WindowFocused};
use bevy::winit::{UpdateMode, WinitSettings};

use crate::camera::{
    CameraState, ClientStep, DEFAULT_LOOK_SENSITIVITY, FlyCamera, ViewConfig, apply_cursor_lock,
};
use crate::world_sync::StreamerHost;

pub(crate) const OVERLAY_BG: Color = Color::srgba(0.03, 0.05, 0.09, 0.64);
pub(crate) const BACKDROP_BG: Color = Color::srgb(0.06, 0.09, 0.14);
pub(crate) const CARD_BG: Color = Color::srgba(0.08, 0.11, 0.16, 0.94);
pub(crate) const CARD_BORDER: Color = Color::srgba(0.32, 0.45, 0.62, 0.78);
pub(crate) const ROW_BG: Color = Color::srgba(0.11, 0.15, 0.21, 0.85);

pub(crate) const BTN_BG: Color = Color::srgba(0.16, 0.21, 0.29, 0.95);
pub(crate) const BTN_HOVER_BG: Color = Color::srgba(0.23, 0.30, 0.40, 0.98);
pub(crate) const BTN_PRESS_BG: Color = Color::srgba(0.12, 0.16, 0.23, 0.98);
pub(crate) const BTN_BORDER: Color = Color::srgba(0.36, 0.46, 0.60, 0.70);
pub(crate) const BTN_HOVER_BORDER: Color = Color::srgba(0.58, 0.74, 0.92, 0.95);

pub(crate) const ACCENT_BG: Color = Color::srgba(0.15, 0.38, 0.48, 0.96);
pub(crate) const ACCENT_HOVER_BG: Color = Color::srgba(0.20, 0.48, 0.60, 0.98);
pub(crate) const ACCENT_BORDER: Color = Color::srgba(0.42, 0.82, 0.92, 0.92);

pub(crate) const QUIT_BG: Color = Color::srgba(0.34, 0.15, 0.17, 0.95);
pub(crate) const QUIT_HOVER_BG: Color = Color::srgba(0.46, 0.20, 0.22, 0.98);
pub(crate) const QUIT_BORDER: Color = Color::srgba(0.76, 0.38, 0.40, 0.78);

pub(crate) const TEXT_PRIMARY: Color = Color::srgb(0.95, 0.97, 1.0);
pub(crate) const TEXT_MUTED: Color = Color::srgb(0.72, 0.79, 0.88);
pub(crate) const TEXT_WARN: Color = Color::srgb(0.96, 0.76, 0.38);

const VIEW_DISTANCE_LODS: [u8; 3] = [1, 2, 3];
const LIVE_PAUSE_FRAME_INTERVAL: Duration = Duration::from_millis(33);
const ECO_PAUSE_FRAME_INTERVAL: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameMode {
    Title,
    Playing,
    Paused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PausePage {
    Main,
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsReturn {
    #[default]
    Paused,
    Title,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MenuBgMode {
    #[default]
    Live30Fps,
    EcoOff,
}

#[derive(Component)]
pub struct PauseBackdropCamera;

#[derive(Resource, Default)]
pub(crate) struct TitleAvailable;

#[derive(Message, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UnloadToTitle;

#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct PauseMenuState {
    pub mode: GameMode,
    pub page: PausePage,
    pub settings_return: SettingsReturn,
    pub bg_mode: MenuBgMode,
    pub window_unfocused: bool,
    pub prev_window_focused: bool,
    pub sensitivity_scale: f32,
    pub(crate) prev_mode: GameMode,
    pub(crate) prev_page: PausePage,
}

impl Default for PauseMenuState {
    fn default() -> Self {
        Self::for_mode(GameMode::Paused)
    }
}

impl PauseMenuState {
    pub const MIN_SENSITIVITY_SCALE: f32 = 0.25;
    pub const MAX_SENSITIVITY_SCALE: f32 = 3.0;
    pub const SENSITIVITY_STEP: f32 = 0.25;

    #[must_use]
    pub const fn for_mode(mode: GameMode) -> Self {
        let settings_return = match mode {
            GameMode::Title => SettingsReturn::Title,
            GameMode::Playing | GameMode::Paused => SettingsReturn::Paused,
        };
        Self {
            mode,
            page: PausePage::Main,
            settings_return,
            bg_mode: MenuBgMode::Live30Fps,
            window_unfocused: false,
            prev_window_focused: true,
            sensitivity_scale: 1.0,
            prev_mode: mode,
            prev_page: PausePage::Main,
        }
    }

    #[inline]
    pub const fn is_playing(&self) -> bool {
        matches!(self.mode, GameMode::Playing)
    }
}

#[derive(Resource, Default, Debug, Clone, Copy)]
struct PauseFramePacer {
    last_frame_end: Option<Instant>,
}

impl PauseFramePacer {
    fn next_sleep(&mut self, should_cap: bool, now: Instant) -> Option<Duration> {
        if !should_cap {
            self.last_frame_end = None;
            return None;
        }
        if let Some(prev_end) = self.last_frame_end {
            let elapsed = now.saturating_duration_since(prev_end);
            if elapsed < LIVE_PAUSE_FRAME_INTERVAL {
                return Some(LIVE_PAUSE_FRAME_INTERVAL - elapsed);
            }
        }
        self.last_frame_end = Some(now);
        None
    }

    fn mark_frame_end(&mut self, now: Instant) {
        self.last_frame_end = Some(now);
    }
}

#[inline]
pub(crate) const fn interactive_focused_update_mode(
    mode: GameMode,
    bg_mode: MenuBgMode,
) -> UpdateMode {
    match (mode, bg_mode) {
        (GameMode::Playing, _) => UpdateMode::Continuous,
        (GameMode::Title, _) | (GameMode::Paused, MenuBgMode::EcoOff) => UpdateMode::Reactive {
            wait: ECO_PAUSE_FRAME_INTERVAL,
            react_to_device_events: false,
            react_to_user_events: true,
            react_to_window_events: true,
        },
        (GameMode::Paused, MenuBgMode::Live30Fps) => {
            interactive_unfocused_update_mode(MenuBgMode::Live30Fps)
        }
    }
}

#[inline]
pub(crate) const fn interactive_unfocused_update_mode(bg_mode: MenuBgMode) -> UpdateMode {
    let wait = match bg_mode {
        MenuBgMode::Live30Fps => LIVE_PAUSE_FRAME_INTERVAL,
        MenuBgMode::EcoOff => ECO_PAUSE_FRAME_INTERVAL,
    };
    UpdateMode::Reactive {
        wait,
        react_to_device_events: false,
        react_to_user_events: true,
        react_to_window_events: false,
    }
}

#[inline]
pub(crate) const fn interactive_unfocused_for(mode: GameMode, bg_mode: MenuBgMode) -> UpdateMode {
    match mode {
        GameMode::Title => interactive_unfocused_update_mode(MenuBgMode::EcoOff),
        GameMode::Playing | GameMode::Paused => interactive_unfocused_update_mode(bg_mode),
    }
}

#[inline]
pub(crate) const fn interactive_winit_settings(
    mode: GameMode,
    bg_mode: MenuBgMode,
) -> WinitSettings {
    WinitSettings {
        focused_mode: interactive_focused_update_mode(mode, bg_mode),
        unfocused_mode: interactive_unfocused_for(mode, bg_mode),
    }
}

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MenuAction {
    Resume,
    OpenSettings,
    SaveAndTitle,
    SaveAndQuit,
    ToggleVsync,
    ToggleMenuBg,
    SensitivityDown,
    SensitivityUp,
    ViewDistance(u8),
    Back,
}

#[derive(Component)]
struct PauseMenuOverlay;

#[derive(Component)]
struct SaveAndTitleButton;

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
    MenuBg,
    Sensitivity,
    ViewDist,
    ViewOption(u8),
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum MenuStep {
    HandleMenu,
    HandleTitle,
    Sync,
}

#[derive(Component)]
pub(crate) struct MenuButton(pub(crate) MenuAction);

pub struct MenuPlugin;

impl Plugin for MenuPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PauseMenuState>()
            .init_resource::<PauseFramePacer>()
            .init_resource::<WinitSettings>()
            .add_message::<UnloadToTitle>()
            .configure_sets(
                Update,
                (MenuStep::HandleMenu, MenuStep::HandleTitle, MenuStep::Sync)
                    .chain()
                    .in_set(ClientStep::Menu),
            )
            .add_systems(Startup, spawn_pause_menu)
            .add_systems(PostStartup, sync_initial_runtime_mode)
            .add_systems(
                Update,
                (
                    drive_pause_menu.in_set(MenuStep::HandleMenu),
                    sync_menu_runtime.in_set(MenuStep::Sync),
                ),
            )
            .add_systems(Last, pace_live_pause_frames.after(OnAppExitSystems));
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

    commands.spawn((
        PauseBackdropCamera,
        Camera2d,
        Msaa::Off,
        Camera {
            order: 1,
            is_active: false,
            clear_color: ClearColorConfig::Custom(BACKDROP_BG),
            ..default()
        },
    ));

    commands
        .spawn((
            PauseMenuOverlay,
            GlobalZIndex(20),
            if menu.mode == GameMode::Paused {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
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
                        "Save & Title",
                        MenuAction::SaveAndTitle,
                        BTN_BG,
                        BTN_BORDER,
                        (),
                    )
                    .insert(SaveAndTitleButton);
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

                    // Menu 3D Background row
                    spawn_setting_row(settings, "Menu 3D Bg", |row| {
                        spawn_compact_button(
                            row,
                            menu_bg_label(menu.bg_mode),
                            MenuAction::ToggleMenuBg,
                            Val::Px(120.0),
                            MenuTextSlot::MenuBg,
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

fn spawn_action_button<'a>(
    parent: &'a mut ChildSpawnerCommands,
    label: &str,
    action: MenuAction,
    bg: Color,
    border: Color,
    label_marker: impl Bundle,
) -> EntityCommands<'a> {
    let mut cmds = parent.spawn((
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
    ));
    cmds.with_children(|btn| {
        btn.spawn((
            Text::new(label),
            TextFont::from_font_size(FontSize::Px(16.0)),
            TextColor(TEXT_PRIMARY),
            label_marker,
        ));
    });
    cmds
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

type SaveTitleBtnQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (
        With<SaveAndTitleButton>,
        Without<PauseMenuOverlay>,
        Without<MenuPageNode>,
    ),
>;

#[derive(SystemParam)]
struct MenuNodes<'w, 's> {
    overlay: Query<'w, 's, &'static mut Visibility, With<PauseMenuOverlay>>,
    pages: MenuPageQuery<'w, 's>,
    buttons: MenuButtonQuery<'w, 's>,
    save_title_btn: SaveTitleBtnQuery<'w, 's>,
}

type FlyCameraQuery<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static mut Camera, Has<IsDefaultUiCamera>),
    (With<FlyCamera>, Without<PauseBackdropCamera>),
>;
type BackdropCameraQuery<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static mut Camera, Has<IsDefaultUiCamera>),
    (With<PauseBackdropCamera>, Without<FlyCamera>),
>;

#[derive(SystemParam)]
struct RuntimeModeTargets<'w, 's> {
    winit_settings: ResMut<'w, WinitSettings>,
    fly_cam: FlyCameraQuery<'w, 's>,
    backdrop_cam: BackdropCameraQuery<'w, 's>,
}

#[inline]
const fn page_matches(page: PausePage, action: MenuAction) -> bool {
    match page {
        PausePage::Main => matches!(
            action,
            MenuAction::Resume
                | MenuAction::OpenSettings
                | MenuAction::SaveAndTitle
                | MenuAction::SaveAndQuit
        ),
        PausePage::Settings => matches!(
            action,
            MenuAction::ToggleVsync
                | MenuAction::ToggleMenuBg
                | MenuAction::SensitivityDown
                | MenuAction::SensitivityUp
                | MenuAction::ViewDistance(_)
                | MenuAction::Back
        ),
    }
}

fn sync_initial_runtime_mode(
    mut commands: Commands,
    cam_state: Res<CameraState>,
    menu: Res<PauseMenuState>,
    mut targets: RuntimeModeTargets,
) {
    if !cam_state.interactive {
        return;
    }
    sync_camera_and_winit_mode(&mut commands, &menu, &mut targets);
}

#[expect(
    clippy::too_many_arguments,
    reason = "菜单输入处理在单帧内同步窗口焦点、快捷键与设置按钮动作"
)]
fn drive_pause_menu(
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut focus_events: MessageReader<WindowFocused>,
    mut menu: ResMut<PauseMenuState>,
    mut cam_state: ResMut<CameraState>,
    mut view_config: ResMut<ViewConfig>,
    mut primary: Query<(&mut Window, &mut CursorOptions), With<PrimaryWindow>>,
    nodes: Query<(&MenuButton, &RelativeCursorPosition)>,
    title_available: Option<Res<TitleAvailable>>,
    streamer_host: NonSend<StreamerHost>,
    mut unload_to_title: MessageWriter<UnloadToTitle>,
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

    menu.prev_mode = menu.mode;
    menu.prev_page = menu.page;

    if lost_focus_now {
        if menu.mode == GameMode::Playing {
            menu.mode = GameMode::Paused;
            menu.page = PausePage::Main;
            menu.settings_return = SettingsReturn::Paused;
        }
        menu.window_unfocused = true;
    } else if regained_focus_now {
        menu.window_unfocused = false;
    }

    let can_interact = !lost_focus_now && !menu.window_unfocused;
    let menu_ui_active = menu.mode == GameMode::Paused
        || (menu.mode == GameMode::Title && menu.page == PausePage::Settings);
    let can_return_title = title_available.is_some() && streamer_host.streamer.is_some();

    if can_interact {
        if keys.just_pressed(KeyCode::Escape) {
            match (menu.mode, menu.page) {
                (GameMode::Playing, _) => {
                    menu.mode = GameMode::Paused;
                    menu.page = PausePage::Main;
                    menu.settings_return = SettingsReturn::Paused;
                }
                (GameMode::Paused | GameMode::Title, PausePage::Settings) => {
                    menu.page = PausePage::Main;
                    menu.mode = match menu.settings_return {
                        SettingsReturn::Title => GameMode::Title,
                        SettingsReturn::Paused => GameMode::Paused,
                    };
                }
                (GameMode::Paused, PausePage::Main) => {
                    if let Ok((mut window, _)) = primary.single_mut() {
                        enter_playing(&mut menu, &mut cam_state, &mut window);
                    }
                }
                (GameMode::Title, PausePage::Main) => {}
            }
        } else if menu_ui_active && !regained_focus_now {
            let left_just_pressed = mouse_buttons.just_pressed(MouseButton::Left);
            if left_just_pressed {
                let mut triggered = None;
                for (btn, rel_cursor) in &nodes {
                    if page_matches(menu.page, btn.0) && rel_cursor.cursor_over {
                        if btn.0 == MenuAction::SaveAndTitle && !can_return_title {
                            continue;
                        }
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
                        &mut unload_to_title,
                        &mut exit,
                    );
                }
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "菜单同步系统在 Title 与 Menu 均完成后统一收敛相机、帧率策略、光标锁与 UI 显隐"
)]
fn sync_menu_runtime(
    mut commands: Commands,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    menu: Res<PauseMenuState>,
    mut cam_state: ResMut<CameraState>,
    view_config: Res<ViewConfig>,
    mut primary: Query<(&mut Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut targets: RuntimeModeTargets,
    mut nodes: MenuNodes,
    mut texts: Query<(&MenuTextSlot, &mut Text, &mut TextColor)>,
    title_available: Option<Res<TitleAvailable>>,
    streamer_host: NonSend<StreamerHost>,
) {
    if !cam_state.interactive {
        return;
    }
    if menu.mode != menu.prev_mode || menu.page != menu.prev_page {
        for (_, mut rel_cursor, _, _) in &mut nodes.buttons {
            rel_cursor.cursor_over = false;
        }
    }

    sync_camera_and_winit_mode(&mut commands, &menu, &mut targets);

    let should_lock = menu.mode == GameMode::Playing && !menu.window_unfocused;
    cam_state.cursor_locked = should_lock;
    let can_return_title = title_available.is_some() && streamer_host.streamer.is_some();
    if let Ok((window, mut cursor_options)) = primary.single_mut() {
        apply_cursor_lock(&mut cursor_options, should_lock);
        sync_menu_ui(
            &menu,
            &view_config,
            window.present_mode == PresentMode::AutoVsync,
            mouse_buttons.pressed(MouseButton::Left),
            can_return_title,
            &mut nodes,
            &mut texts,
        );
    }
}

fn sync_camera_and_winit_mode(
    commands: &mut Commands,
    menu: &PauseMenuState,
    targets: &mut RuntimeModeTargets,
) {
    let target_focused = interactive_focused_update_mode(menu.mode, menu.bg_mode);
    let target_unfocused = interactive_unfocused_for(menu.mode, menu.bg_mode);
    if targets.winit_settings.focused_mode != target_focused {
        targets.winit_settings.focused_mode = target_focused;
    }
    if targets.winit_settings.unfocused_mode != target_unfocused {
        targets.winit_settings.unfocused_mode = target_unfocused;
    }

    let eco_backdrop = menu.mode == GameMode::Title
        || (menu.mode == GameMode::Paused && menu.bg_mode == MenuBgMode::EcoOff);
    if let Ok((entity, mut cam, is_default_ui)) = targets.fly_cam.single_mut() {
        let want_active = !eco_backdrop;
        if cam.is_active != want_active {
            cam.is_active = want_active;
        }
        if is_default_ui != want_active {
            if want_active {
                commands.entity(entity).insert(IsDefaultUiCamera);
            } else {
                commands.entity(entity).remove::<IsDefaultUiCamera>();
            }
        }
    }
    if let Ok((entity, mut cam, is_default_ui)) = targets.backdrop_cam.single_mut() {
        let want_active = eco_backdrop;
        if cam.is_active != want_active {
            cam.is_active = want_active;
        }
        if is_default_ui != want_active {
            if want_active {
                commands.entity(entity).insert(IsDefaultUiCamera);
            } else {
                commands.entity(entity).remove::<IsDefaultUiCamera>();
            }
        }
    }
}

fn pace_live_pause_frames(
    cam_state: Res<CameraState>,
    menu: Res<PauseMenuState>,
    primary: Query<&Window, With<PrimaryWindow>>,
    mut exits: MessageReader<AppExit>,
    mut pacer: ResMut<PauseFramePacer>,
) {
    let exiting = !exits.is_empty();
    exits.clear();
    let focused = primary.single().is_ok_and(|w| w.focused);
    let should_cap = !exiting
        && cam_state.interactive
        && menu.mode == GameMode::Paused
        && menu.bg_mode == MenuBgMode::Live30Fps
        && focused;
    if let Some(delay) = pacer.next_sleep(should_cap, Instant::now()) {
        std::thread::sleep(delay);
        pacer.mark_frame_end(Instant::now());
    }
}

pub(crate) fn enter_playing(
    menu: &mut PauseMenuState,
    cam_state: &mut CameraState,
    window: &mut Window,
) {
    menu.mode = GameMode::Playing;
    menu.page = PausePage::Main;
    menu.settings_return = SettingsReturn::Paused;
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
    unload_to_title: &mut MessageWriter<UnloadToTitle>,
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
            menu.settings_return = SettingsReturn::Paused;
        }
        (PausePage::Main, MenuAction::SaveAndTitle) => {
            unload_to_title.write(UnloadToTitle);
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
        (PausePage::Settings, MenuAction::ToggleMenuBg) => {
            menu.bg_mode = match menu.bg_mode {
                MenuBgMode::Live30Fps => MenuBgMode::EcoOff,
                MenuBgMode::EcoOff => MenuBgMode::Live30Fps,
            };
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
            menu.mode = match menu.settings_return {
                SettingsReturn::Title => GameMode::Title,
                SettingsReturn::Paused => GameMode::Paused,
            };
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
    can_return_title: bool,
    nodes: &mut MenuNodes,
    texts: &mut Query<(&MenuTextSlot, &mut Text, &mut TextColor)>,
) {
    let show_overlay = menu.mode == GameMode::Paused
        || (menu.mode == GameMode::Title && menu.page == PausePage::Settings);
    if let Ok(mut vis) = nodes.overlay.single_mut() {
        let next = if show_overlay {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *vis != next {
            *vis = next;
        }
    }

    if let Ok((mut node, mut vis)) = nodes.save_title_btn.single_mut() {
        let next_display = if can_return_title {
            Display::Flex
        } else {
            Display::None
        };
        let next_vis = if can_return_title {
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

    for (kind, mut node, mut vis) in &mut nodes.pages {
        let active = show_overlay
            && match kind {
                MenuPageNode::Main => menu.mode == GameMode::Paused && menu.page == PausePage::Main,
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

    if !show_overlay {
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
            MenuTextSlot::MenuBg if menu.page == PausePage::Settings => {
                let bg_label = menu_bg_label(menu.bg_mode);
                if text.0 != bg_label {
                    text.0.clear();
                    text.0.push_str(bg_label);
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
            MenuAction::ToggleMenuBg => menu.bg_mode == MenuBgMode::EcoOff,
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

#[inline]
const fn menu_bg_label(bg_mode: MenuBgMode) -> &'static str {
    match bg_mode {
        MenuBgMode::Live30Fps => "Live 30 FPS",
        MenuBgMode::EcoOff => "Eco (Off)",
    }
}

fn format_view_distance(view_config: ViewConfig, lod: u8) -> String {
    format!("{:.0}m (L{lod})", view_config.radius_for_lod(lod))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use bevy::app::{HierarchyPropagatePlugin, PropagateSet};
    use bevy::gizmos::config::{DefaultGizmoConfigGroup, GizmoConfig, GizmoConfigStore};
    use bevy::gizmos::gizmos::GizmoStorage;
    use bevy::input::mouse::{AccumulatedMouseMotion, MouseScrollUnit, MouseWheel};
    use bevy::input::touch::TouchPhase;
    use bevy::ui::update::propagate_ui_target_cameras;
    use bevy::ui::{ComputedUiRenderTargetInfo, ComputedUiTargetCamera, UiScale, UiSystems};
    use bevy::window::{CursorGrabMode, WindowResolution};
    use world::{ContentRegistry, TerrainConfig, TerrainGenerator, WorldStorage, WorldStreamer};

    use super::*;
    use crate::camera::{CameraPlugin, FlyCamera};
    use crate::editing::{CrosshairRoot, EditState, EditingPlugin};
    use crate::hud::HudPlugin;
    use crate::material::{SharedTerrainMaterial, TerrainMaterial};
    use crate::persist::{PersistExitPlugin, TempWorldDir, open_world_storage};
    use crate::player::{MoveMode, PlayerPlugin, PlayerState};
    use crate::world_sync::{RenderTelemetry, SharedRenderTelemetry, StreamerHost, WorldSyncState};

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
        assert_eq!(edit_state.selected_index, 0);
        assert_eq!(edit_state.mining.progress, 0.0);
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
                let out = host
                    .streamer
                    .as_mut()
                    .unwrap()
                    .edit_block([2, 20, 2], brick);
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

    fn menu_bg_text(app: &mut App) -> String {
        let world = app.world_mut();
        let mut q = world.query::<(&MenuTextSlot, &Text)>();
        q.iter(world)
            .find(|(slot, _)| **slot == MenuTextSlot::MenuBg)
            .map(|(_, text)| text.0.clone())
            .unwrap()
    }

    fn attach_ui_target_propagation(app: &mut App) {
        app.init_resource::<UiScale>()
            .configure_sets(
                PostUpdate,
                (UiSystems::Prepare, UiSystems::Propagate).chain(),
            )
            .configure_sets(
                PostUpdate,
                PropagateSet::<ComputedUiTargetCamera>::default().in_set(UiSystems::Propagate),
            )
            .configure_sets(
                PostUpdate,
                PropagateSet::<ComputedUiRenderTargetInfo>::default().in_set(UiSystems::Propagate),
            )
            .add_plugins((
                HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(PostUpdate),
                HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(PostUpdate),
            ))
            .add_systems(
                PostUpdate,
                propagate_ui_target_cameras.in_set(UiSystems::Prepare),
            );
    }

    fn assert_single_active_ui_camera(app: &mut App, expect_backdrop_active: bool) -> Entity {
        let world = app.world_mut();
        let mut fly_q = world.query_filtered::<(Entity, &Camera, Has<IsDefaultUiCamera>), (
            With<FlyCamera>,
            Without<PauseBackdropCamera>,
        )>();
        let (fly_entity, fly_active, fly_default) = {
            let (e, cam, d) = fly_q.single(world).unwrap();
            (e, cam.is_active, d)
        };

        let mut backdrop_q = world.query_filtered::<(Entity, &Camera, Has<IsDefaultUiCamera>), (
            With<PauseBackdropCamera>,
            Without<FlyCamera>,
        )>();
        let (backdrop_entity, backdrop_active, backdrop_default) = {
            let (e, cam, d) = backdrop_q.single(world).unwrap();
            (e, cam.is_active, d)
        };

        assert_eq!(fly_active, !expect_backdrop_active);
        assert_eq!(fly_default, !expect_backdrop_active);
        assert_eq!(backdrop_active, expect_backdrop_active);
        assert_eq!(backdrop_default, expect_backdrop_active);

        let default_count = world
            .query_filtered::<Entity, (With<Camera>, With<IsDefaultUiCamera>)>()
            .iter(world)
            .count();
        assert_eq!(default_count, 1, "始终只能有唯一一个 IsDefaultUiCamera");

        let expected_cam = if expect_backdrop_active {
            backdrop_entity
        } else {
            fly_entity
        };

        let overlay_cam = world
            .query_filtered::<&ComputedUiTargetCamera, With<PauseMenuOverlay>>()
            .single(world)
            .unwrap()
            .get();
        assert_eq!(overlay_cam, Some(expected_cam));

        let button_text_cam = world
            .query_filtered::<&ComputedUiTargetCamera, With<MenuTextSlot>>()
            .iter(world)
            .next()
            .unwrap()
            .get();
        assert_eq!(button_text_cam, Some(expected_cam));

        let crosshair_cam = world
            .query_filtered::<&ComputedUiTargetCamera, With<CrosshairRoot>>()
            .single(world)
            .unwrap()
            .get();
        assert_eq!(crosshair_cam, Some(expected_cam));

        let mut node_q = world.query_filtered::<&ComputedUiTargetCamera, With<Node>>();
        let mut node_count = 0_usize;
        for target_cam in node_q.iter(world) {
            assert_eq!(target_cam.get(), Some(expected_cam));
            node_count += 1;
        }
        assert!(
            node_count > 10,
            "所有 UI 节点（菜单、准星、HUD）均应完成相机路由"
        );

        expected_cam
    }

    #[test]
    fn menu_camera_winit_and_ui_target_switch_across_playing_live_and_eco_off() {
        let (mut app, window_entity) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.insert_resource(SharedRenderTelemetry(Arc::new(RenderTelemetry::default())));
        app.add_plugins(HudPlugin { enabled: true });
        attach_ui_target_propagation(&mut app);
        // 触发 HudPlugin Startup 与 PostUpdate UI 目标相机传播。
        app.update();

        // 1. 冷启动默认：Paused + Live30Fps -> FlyCamera 激活且为唯一 UI 默认相机，focused/unfocused 统一 33ms (w=F)。
        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Paused);
            assert_eq!(menu.bg_mode, MenuBgMode::Live30Fps);
            let winit = app.world().resource::<WinitSettings>();
            assert_eq!(
                winit.focused_mode,
                UpdateMode::Reactive {
                    wait: Duration::from_millis(33),
                    react_to_device_events: false,
                    react_to_user_events: true,
                    react_to_window_events: false,
                }
            );
            assert_eq!(winit.unfocused_mode, winit.focused_mode);
        }
        assert_single_active_ui_camera(&mut app, false);
        assert_eq!(menu_bg_text(&mut app), "Live 30 FPS");

        // 2. Settings 中切换到 Eco (Off)：FlyCamera 停用，PauseBackdropCamera 激活并接管 UI，100ms 周期仅失焦关闭 w。
        click_menu_button(&mut app, MenuAction::OpenSettings);
        click_menu_button(&mut app, MenuAction::ToggleMenuBg);
        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Paused);
            assert_eq!(menu.page, PausePage::Settings);
            assert_eq!(menu.bg_mode, MenuBgMode::EcoOff);
            let winit = app.world().resource::<WinitSettings>();
            assert_eq!(
                winit.focused_mode,
                UpdateMode::Reactive {
                    wait: Duration::from_millis(100),
                    react_to_device_events: false,
                    react_to_user_events: true,
                    react_to_window_events: true,
                }
            );
            assert_eq!(
                winit.unfocused_mode,
                UpdateMode::Reactive {
                    wait: Duration::from_millis(100),
                    react_to_device_events: false,
                    react_to_user_events: true,
                    react_to_window_events: false,
                }
            );
        }
        assert_single_active_ui_camera(&mut app, true);
        assert_eq!(menu_bg_text(&mut app), "Eco (Off)");

        // 3. Back -> Resume 进入 Playing：当帧立即恢复 FlyCamera + Continuous，失焦复用 EcoOff 的 100ms (w=F)。
        click_menu_button(&mut app, MenuAction::Back);
        click_menu_button(&mut app, MenuAction::Resume);
        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Playing);
            assert_eq!(menu.bg_mode, MenuBgMode::EcoOff);
            let winit = app.world().resource::<WinitSettings>();
            assert_eq!(winit.focused_mode, UpdateMode::Continuous);
            assert_eq!(
                winit.unfocused_mode,
                interactive_unfocused_update_mode(MenuBgMode::EcoOff)
            );
            assert!(
                app.world()
                    .resource::<PauseFramePacer>()
                    .last_frame_end
                    .is_none()
            );
        }
        assert_single_active_ui_camera(&mut app, false);

        // 4. Playing 按 Esc 暂停：保留 EcoOff 偏好，立即切到 PauseBackdropCamera + 100ms 响应式。
        press_key_once(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Paused
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            interactive_focused_update_mode(GameMode::Paused, MenuBgMode::EcoOff)
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().unfocused_mode,
            interactive_unfocused_update_mode(MenuBgMode::EcoOff)
        );
        assert_single_active_ui_camera(&mut app, true);

        // 5. Settings 中切回 Live 30 FPS：立即恢复 FlyCamera + 33ms 限帧，且失焦同步收口至 33ms (w=F)。
        click_menu_button(&mut app, MenuAction::OpenSettings);
        click_menu_button(&mut app, MenuAction::ToggleMenuBg);
        assert_eq!(
            app.world().resource::<PauseMenuState>().bg_mode,
            MenuBgMode::Live30Fps
        );
        assert_eq!(menu_bg_text(&mut app), "Live 30 FPS");
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            interactive_focused_update_mode(GameMode::Paused, MenuBgMode::Live30Fps)
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().unfocused_mode,
            interactive_unfocused_update_mode(MenuBgMode::Live30Fps)
        );
        assert_single_active_ui_camera(&mut app, false);

        // 6. 失焦时清空帧率兜底计时器并保持当前背景模式对应的 unfocused 33ms，重聚焦恢复暂停菜单。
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
        assert!(
            app.world()
                .resource::<PauseFramePacer>()
                .last_frame_end
                .is_none()
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().unfocused_mode,
            interactive_unfocused_update_mode(MenuBgMode::Live30Fps)
        );

        // 7. 验证 Playing + Live30Fps 的失焦模式直接复用 33ms (w=F)。
        let playing_live = interactive_winit_settings(GameMode::Playing, MenuBgMode::Live30Fps);
        assert_eq!(playing_live.focused_mode, UpdateMode::Continuous);
        assert_eq!(
            playing_live.unfocused_mode,
            interactive_unfocused_update_mode(MenuBgMode::Live30Fps)
        );
    }

    #[test]
    fn pause_frame_pacer_caps_modal_redraws_and_resets_immediately_on_resume() {
        let mut pacer = PauseFramePacer::default();
        let t0 = Instant::now();

        // 首帧进入 Paused(Live30Fps)：0ms 休眠。
        assert_eq!(pacer.next_sleep(true, t0), None);
        assert_eq!(pacer.last_frame_end, Some(t0));

        // 正常 WaitUntil(33ms) 已等满：0ms 休眠。
        let t1 = t0 + Duration::from_millis(33);
        assert_eq!(pacer.next_sleep(true, t1), None);
        assert_eq!(pacer.last_frame_end, Some(t1));

        // Win32 模态拖拽 WM_PAINT 提前 2ms 重绘：精确补齐剩余 31ms。
        let t_drag = t1 + Duration::from_millis(2);
        assert_eq!(
            pacer.next_sleep(true, t_drag),
            Some(Duration::from_millis(31))
        );
        let t2 = t1 + Duration::from_millis(33);
        pacer.mark_frame_end(t2);
        assert_eq!(pacer.last_frame_end, Some(t2));

        // 切回 Playing / EcoOff / 失焦：当帧立即清空计时器且 0ms 休眠。
        assert_eq!(pacer.next_sleep(false, t2 + Duration::from_millis(1)), None);
        assert_eq!(pacer.last_frame_end, None);

        // 再次暂停首帧不触发休眠。
        let t3 = t2 + Duration::from_millis(5);
        assert_eq!(pacer.next_sleep(true, t3), None);
        assert_eq!(pacer.last_frame_end, Some(t3));
    }
}
