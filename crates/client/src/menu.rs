use std::time::Duration;

use bevy::app::AppExit;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy::ui::RelativeCursorPosition;
use bevy::window::{
    CursorOptions, Monitor, OnMonitor, PresentMode, PrimaryMonitor, PrimaryWindow, WindowFocused,
};
use bevy::winit::{UpdateMode, WinitSettings};
use world::serde::{Deserialize, Serialize};
use world::{LodQuality, PlayMode};

use crate::camera::{
    CameraState, ClientStep, DEFAULT_LOOK_SENSITIVITY, FlyCamera, RenderScalePresenter, ViewConfig,
    apply_cursor_lock,
};
use crate::day_night::TimeOfDay;
use crate::inventory_ui::{PlayerInventory, set_play_mode};
use crate::player::PlayerState;
use crate::settings::{
    AntiAliasing, DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, DisplayMode, GraphicsSettingIntent,
    MaxFps, RenderScale, SettingsState, TimeMode, apply_display_mode_toggle,
    current_monitor_physical_size, display_mode_from_window, format_render_scale_label,
};
use crate::world_sync::StreamerHost;

pub(crate) const OVERLAY_BG: Color = Color::srgba(0.03, 0.05, 0.09, 0.64);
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
const TEXT_ERROR: Color = Color::srgb(0.96, 0.48, 0.38);

const VIEW_DISTANCE_LODS: [u8; 4] = [1, 2, 3, 4];
const LIVE_PAUSE_FRAME_INTERVAL: Duration = Duration::from_millis(33);
const ECO_PAUSE_FRAME_INTERVAL: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameMode {
    Title,
    Playing,
    Paused,
}

/// 统一的非游玩 UI 页面路由（任意时刻全客户端至多激活其中 1 个）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiPage {
    TitleMain,
    TitleNewWorld,
    PauseMain,
    Settings,
    Inventory,
    ItemContext,
    RadialWheel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(crate = "world::serde", rename_all = "snake_case")]
pub enum MenuBgMode {
    #[default]
    Live30Fps,
    EcoOff,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ButtonTone {
    Normal,
    Accent,
    Danger,
}

#[derive(Resource, Default)]
pub(crate) struct TitleAvailable;

#[derive(Resource, Default, Debug, Clone)]
pub(crate) struct PauseSaveError(pub(crate) Option<String>);

#[derive(Message, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnloadToTitle {
    SaveAndReturn,
    DiscardAndReturn,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct UiNavGate {
    pub(crate) input_consumed_this_frame: bool,
    pub(crate) regained_focus_this_frame: bool,
    pub(crate) await_left_release: bool,
    pub(crate) route_epoch: u64,
}

impl UiNavGate {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            input_consumed_this_frame: false,
            regained_focus_this_frame: false,
            await_left_release: false,
            route_epoch: 0,
        }
    }

    #[inline]
    pub(crate) fn begin_frame(
        &mut self,
        mouse_buttons: &ButtonInput<MouseButton>,
        regained_focus_now: bool,
    ) {
        self.input_consumed_this_frame = false;
        self.regained_focus_this_frame = regained_focus_now;
        if !mouse_buttons.pressed(MouseButton::Left)
            || mouse_buttons.just_pressed(MouseButton::Left)
        {
            self.await_left_release = false;
        }
    }

    #[inline]
    pub(crate) fn can_process_click(&self, mouse_buttons: &ButtonInput<MouseButton>) -> bool {
        !self.input_consumed_this_frame
            && !self.regained_focus_this_frame
            && !self.await_left_release
            && mouse_buttons.just_pressed(MouseButton::Left)
    }

    #[inline]
    pub(crate) fn consume_click(&mut self) {
        self.input_consumed_this_frame = true;
    }

    #[inline]
    pub(crate) fn mark_transition(&mut self, left_held: bool) {
        self.input_consumed_this_frame = true;
        self.await_left_release = left_held;
        self.route_epoch = self.route_epoch.wrapping_add(1);
    }
}

#[derive(Resource, Debug, Clone, Copy, PartialEq)]
pub struct PauseMenuState {
    pub mode: GameMode,
    pub page: UiPage,
    pub settings_return: UiPage,
    pub bg_mode: MenuBgMode,
    pub window_unfocused: bool,
    pub prev_window_focused: bool,
    pub sensitivity_scale: f32,
    pub(crate) nav: UiNavGate,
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
        let (page, settings_return) = match mode {
            GameMode::Title => (UiPage::TitleMain, UiPage::TitleMain),
            GameMode::Playing | GameMode::Paused => (UiPage::PauseMain, UiPage::PauseMain),
        };
        Self {
            mode,
            page,
            settings_return,
            bg_mode: MenuBgMode::Live30Fps,
            window_unfocused: false,
            prev_window_focused: true,
            sensitivity_scale: 1.0,
            nav: UiNavGate::new(),
        }
    }

    #[inline]
    pub const fn is_playing(&self) -> bool {
        matches!(self.mode, GameMode::Playing)
    }

    #[inline]
    pub const fn active_page(&self) -> Option<UiPage> {
        match self.mode {
            GameMode::Playing => None,
            GameMode::Title | GameMode::Paused => Some(self.page),
        }
    }

    pub(crate) fn goto_page(&mut self, next: UiPage, left_held: bool) {
        if next == UiPage::Settings && self.page != UiPage::Settings {
            self.settings_return = match self.mode {
                GameMode::Title => UiPage::TitleMain,
                GameMode::Paused | GameMode::Playing => UiPage::PauseMain,
            };
        }
        self.mode = match next {
            UiPage::TitleMain | UiPage::TitleNewWorld => GameMode::Title,
            UiPage::PauseMain | UiPage::Inventory | UiPage::ItemContext | UiPage::RadialWheel => {
                GameMode::Paused
            }
            UiPage::Settings => match self.settings_return {
                UiPage::TitleMain | UiPage::TitleNewWorld => GameMode::Title,
                UiPage::PauseMain
                | UiPage::Settings
                | UiPage::Inventory
                | UiPage::ItemContext
                | UiPage::RadialWheel => GameMode::Paused,
            },
        };
        self.page = next;
        self.nav.mark_transition(left_held);
    }

    pub(crate) fn enter_playing(
        &mut self,
        cam_state: &mut CameraState,
        window: Option<&mut Window>,
        left_held: bool,
    ) {
        self.mode = GameMode::Playing;
        self.page = UiPage::PauseMain;
        self.settings_return = UiPage::PauseMain;
        self.nav.mark_transition(left_held);
        cam_state.cursor_locked = true;
        cam_state.just_locked_this_frame = true;
        if let Some(window) = window
            && window.width() > 0.0
            && window.height() > 0.0
        {
            window
                .set_cursor_position(Some(Vec2::new(window.width() * 0.5, window.height() * 0.5)));
        }
    }

    /// 统一返回导航：`Esc` 与各非游玩页面 `Back` 按钮共同调用的唯一回退入口。
    pub(crate) fn navigate_back(
        &mut self,
        cam_state: &mut CameraState,
        window: Option<&mut Window>,
        left_held: bool,
    ) -> bool {
        match self.active_page() {
            None => {
                self.goto_page(UiPage::PauseMain, left_held);
                true
            }
            Some(
                UiPage::PauseMain | UiPage::Inventory | UiPage::ItemContext | UiPage::RadialWheel,
            ) => {
                if window.is_some() {
                    self.enter_playing(cam_state, window, left_held);
                    true
                } else {
                    false
                }
            }
            Some(UiPage::Settings) => {
                self.goto_page(self.settings_return, left_held);
                true
            }
            Some(UiPage::TitleNewWorld) => {
                self.goto_page(UiPage::TitleMain, left_held);
                true
            }
            Some(UiPage::TitleMain) => false,
        }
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
        (GameMode::Paused, MenuBgMode::Live30Fps) => UpdateMode::Reactive {
            wait: LIVE_PAUSE_FRAME_INTERVAL,
            react_to_device_events: false,
            react_to_user_events: true,
            react_to_window_events: true,
        },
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
    RetrySave,
    DiscardAndTitle,
    SaveAndQuit,
    TogglePlayMode,
    ToggleDisplayMode,
    CycleRenderScale,
    CycleAntiAliasing,
    ToggleVsync,
    CycleMaxFps,
    ToggleMenuBg,
    SensitivityDown,
    SensitivityUp,
    ViewDistance(u8),
    CycleLodQuality,
    CycleTimeMode,
    Back,
}

#[derive(Component)]
struct PauseMenuOverlay;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum PauseMainSlot {
    SaveAndTitle,
    RetrySave,
    DiscardAndTitle,
    ErrorBanner,
}

#[derive(Component)]
struct PlayModeSettingRow;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum MenuPageNode {
    Main,
    Settings,
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum MenuTextSlot {
    Title,
    Subtitle,
    SaveError,
    PlayMode,
    DisplayMode,
    RenderScale,
    AntiAliasing,
    Vsync,
    MaxFps,
    MenuBg,
    Sensitivity,
    ViewDist,
    ViewOption(u8),
    LodQuality,
    TimeMode,
}

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum MenuStep {
    HandleMenu,
    HandleTitle,
    HandleDock,
    HandleInventory,
    Sync,
}

#[derive(Component)]
pub(crate) struct MenuButton(pub(crate) MenuAction);

pub struct MenuPlugin;

impl Plugin for MenuPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PauseMenuState>()
            .init_resource::<PauseSaveError>()
            .init_resource::<TimeOfDay>()
            .init_resource::<WinitSettings>()
            .add_message::<UnloadToTitle>()
            .configure_sets(
                Update,
                (
                    MenuStep::HandleMenu,
                    MenuStep::HandleTitle,
                    MenuStep::HandleDock,
                    MenuStep::HandleInventory,
                    MenuStep::Sync,
                )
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
            );
    }
}

fn spawn_pause_menu(
    mut commands: Commands,
    view_config: Res<ViewConfig>,
    menu: Res<PauseMenuState>,
    settings: Option<Res<SettingsState>>,
    render_scale: Option<Res<RenderScalePresenter>>,
    time_of_day: Option<Res<TimeOfDay>>,
    primary: Query<&Window, With<PrimaryWindow>>,
) {
    let init_time = time_of_day.as_deref().map_or(TimeMode::Auto, |t| t.mode);
    let cur_max_fps = settings
        .as_deref()
        .map_or(MaxFps::UNLIMITED, |s| s.settings.max_fps);
    let cur_scale = render_scale
        .as_deref()
        .map_or(RenderScale::Scale100, |p| p.scale);
    let cur_aa = render_scale
        .as_deref()
        .map_or(AntiAliasing::default(), |p| p.anti_aliasing);
    let (vsync_on, initially_unfocused, init_display, init_scale_label) = match primary.single() {
        Ok(w) => {
            let mode = display_mode_from_window(w);
            (
                w.present_mode == PresentMode::AutoVsync,
                !w.focused,
                mode,
                format_render_scale_label(cur_scale, (w.physical_width(), w.physical_height())),
            )
        }
        Err(_) => (
            false,
            false,
            DisplayMode::Borderless,
            format_render_scale_label(cur_scale, (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT)),
        ),
    };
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

    let active_page = menu.active_page();
    let show_overlay = matches!(active_page, Some(UiPage::PauseMain | UiPage::Settings));
    let show_main = active_page == Some(UiPage::PauseMain);
    let show_settings = active_page == Some(UiPage::Settings);

    commands
        .spawn((
            PauseMenuOverlay,
            GlobalZIndex(20),
            if show_overlay {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            Node {
                display: if show_overlay {
                    Display::Flex
                } else {
                    Display::None
                },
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
                    padding: UiRect::axes(Val::Px(24.0), Val::Px(18.0)),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Stretch,
                    row_gap: Val::Px(10.0),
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
                    if show_main {
                        Visibility::Inherited
                    } else {
                        Visibility::Hidden
                    },
                    Node {
                        display: if show_main {
                            Display::Flex
                        } else {
                            Display::None
                        },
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
                    main_page
                        .spawn((
                            PauseMainSlot::ErrorBanner,
                            Visibility::Hidden,
                            Node {
                                display: Display::None,
                                padding: UiRect::axes(Val::Px(10.0), Val::Px(8.0)),
                                border: UiRect::all(Val::Px(1.0)),
                                border_radius: BorderRadius::all(Val::Px(6.0)),
                                ..default()
                            },
                            BackgroundColor(Color::srgba(0.28, 0.11, 0.11, 0.88)),
                            BorderColor::all(QUIT_BORDER),
                        ))
                        .with_child((
                            MenuTextSlot::SaveError,
                            Text::new(""),
                            TextFont::from_font_size(FontSize::Px(13.0)),
                            TextColor(TEXT_ERROR),
                        ));
                    spawn_action_button(
                        main_page,
                        "Save & Title",
                        MenuAction::SaveAndTitle,
                        BTN_BG,
                        BTN_BORDER,
                        (),
                    )
                    .insert(PauseMainSlot::SaveAndTitle);
                    spawn_hidden_action_button(
                        main_page,
                        "Retry Save",
                        MenuAction::RetrySave,
                        ACCENT_BG,
                        ACCENT_BORDER,
                        PauseMainSlot::RetrySave,
                    );
                    spawn_hidden_action_button(
                        main_page,
                        "Discard & Title",
                        MenuAction::DiscardAndTitle,
                        QUIT_BG,
                        QUIT_BORDER,
                        PauseMainSlot::DiscardAndTitle,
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
                    if show_settings {
                        Visibility::Inherited
                    } else {
                        Visibility::Hidden
                    },
                    Node {
                        display: if show_settings {
                            Display::Flex
                        } else {
                            Display::None
                        },
                        flex_direction: FlexDirection::Column,
                        align_items: AlignItems::Stretch,
                        row_gap: Val::Px(6.0),
                        ..default()
                    },
                ))
                .with_children(|settings| {
                    // Play Mode row (shown when a world is active)
                    settings
                        .spawn((
                            PlayModeSettingRow,
                            Node {
                                flex_direction: FlexDirection::Row,
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                                border_radius: BorderRadius::all(Val::Px(6.0)),
                                ..default()
                            },
                            BackgroundColor(ROW_BG),
                        ))
                        .with_children(|row| {
                            row.spawn((
                                Text::new("Game Mode"),
                                TextFont::from_font_size(FontSize::Px(15.0)),
                                TextColor(TEXT_PRIMARY),
                            ));
                            spawn_compact_button(
                                row,
                                "Survival",
                                MenuAction::TogglePlayMode,
                                Val::Px(110.0),
                                MenuTextSlot::PlayMode,
                            );
                        });

                    // Display mode row
                    spawn_setting_row(settings, "Display", |row| {
                        spawn_compact_button(
                            row,
                            init_display.label(),
                            MenuAction::ToggleDisplayMode,
                            Val::Px(120.0),
                            MenuTextSlot::DisplayMode,
                        );
                    });

                    // Render Scale row
                    spawn_setting_row(settings, "Render Scale", |row| {
                        spawn_compact_button(
                            row,
                            &init_scale_label,
                            MenuAction::CycleRenderScale,
                            Val::Px(176.0),
                            MenuTextSlot::RenderScale,
                        );
                    });

                    // Anti-Aliasing row
                    spawn_setting_row(settings, "Anti-Aliasing", |row| {
                        spawn_compact_button(
                            row,
                            cur_aa.label(),
                            MenuAction::CycleAntiAliasing,
                            Val::Px(120.0),
                            MenuTextSlot::AntiAliasing,
                        );
                    });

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

                    // Max FPS row (independent of VSync)
                    spawn_setting_row(settings, "Max FPS", |row| {
                        let init_max_fps_label = cur_max_fps.label();
                        spawn_compact_button(
                            row,
                            &init_max_fps_label,
                            MenuAction::CycleMaxFps,
                            Val::Px(120.0),
                            MenuTextSlot::MaxFps,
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
                                row_gap: Val::Px(6.0),
                                padding: UiRect::axes(Val::Px(12.0), Val::Px(7.0)),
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
                                column_gap: Val::Px(6.0),
                                ..default()
                            })
                            .with_children(|opts| {
                                for lod in VIEW_DISTANCE_LODS {
                                    let label = format_view_distance(*view_config, lod);
                                    spawn_compact_button(
                                        opts,
                                        &label,
                                        MenuAction::ViewDistance(lod),
                                        Val::Percent(24.0),
                                        MenuTextSlot::ViewOption(lod),
                                    );
                                }
                            });
                        });

                    // LOD Quality row
                    spawn_setting_row(settings, "LOD Quality", |row| {
                        spawn_compact_button(
                            row,
                            view_config.lod_quality.label(),
                            MenuAction::CycleLodQuality,
                            Val::Px(110.0),
                            MenuTextSlot::LodQuality,
                        );
                    });

                    // Time (Auto / Dawn / Day / Sunset / Night) row
                    spawn_setting_row(settings, "Time", |row| {
                        spawn_compact_button(
                            row,
                            init_time.label(),
                            MenuAction::CycleTimeMode,
                            Val::Px(110.0),
                            MenuTextSlot::TimeMode,
                        );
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
            height: Val::Px(38.0),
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

fn spawn_hidden_action_button(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    action: MenuAction,
    bg: Color,
    border: Color,
    slot: PauseMainSlot,
) {
    parent
        .spawn((
            MenuButton(action),
            slot,
            Visibility::Hidden,
            RelativeCursorPosition::default(),
            Node {
                display: Display::None,
                height: Val::Px(38.0),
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
                height: Val::Px(32.0),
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
                TextFont::from_font_size(FontSize::Px(13.0)),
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
                padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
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
    (
        Without<PauseMenuOverlay>,
        Without<PauseMainSlot>,
        Without<PlayModeSettingRow>,
    ),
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

type PauseMainSlotQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static PauseMainSlot,
        &'static mut Node,
        &'static mut Visibility,
    ),
    (
        Without<PauseMenuOverlay>,
        Without<MenuPageNode>,
        Without<PlayModeSettingRow>,
    ),
>;

type PlayModeRowQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (
        With<PlayModeSettingRow>,
        Without<PauseMenuOverlay>,
        Without<MenuPageNode>,
        Without<PauseMainSlot>,
    ),
>;

type MenuOverlayQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (
        With<PauseMenuOverlay>,
        Without<MenuPageNode>,
        Without<PauseMainSlot>,
        Without<PlayModeSettingRow>,
    ),
>;

#[derive(SystemParam)]
struct MenuNodes<'w, 's> {
    overlay: MenuOverlayQuery<'w, 's>,
    pages: MenuPageQuery<'w, 's>,
    buttons: MenuButtonQuery<'w, 's>,
    main_slots: PauseMainSlotQuery<'w, 's>,
    play_mode_row: PlayModeRowQuery<'w, 's>,
}

#[inline]
const fn menu_action_visible(
    page: UiPage,
    can_return_title: bool,
    has_active_world: bool,
    has_save_error: bool,
    action: MenuAction,
) -> bool {
    match page {
        UiPage::PauseMain => match action {
            MenuAction::SaveAndTitle => can_return_title && !has_save_error,
            MenuAction::RetrySave | MenuAction::DiscardAndTitle => {
                can_return_title && has_save_error
            }
            MenuAction::Resume | MenuAction::OpenSettings | MenuAction::SaveAndQuit => true,
            MenuAction::TogglePlayMode
            | MenuAction::ToggleDisplayMode
            | MenuAction::CycleRenderScale
            | MenuAction::CycleAntiAliasing
            | MenuAction::ToggleVsync
            | MenuAction::CycleMaxFps
            | MenuAction::ToggleMenuBg
            | MenuAction::SensitivityDown
            | MenuAction::SensitivityUp
            | MenuAction::ViewDistance(_)
            | MenuAction::CycleLodQuality
            | MenuAction::CycleTimeMode
            | MenuAction::Back => false,
        },
        UiPage::Settings => match action {
            MenuAction::TogglePlayMode => has_active_world,
            MenuAction::ToggleDisplayMode
            | MenuAction::CycleRenderScale
            | MenuAction::CycleAntiAliasing
            | MenuAction::ToggleVsync
            | MenuAction::CycleMaxFps
            | MenuAction::ToggleMenuBg
            | MenuAction::SensitivityDown
            | MenuAction::SensitivityUp
            | MenuAction::ViewDistance(_)
            | MenuAction::CycleLodQuality
            | MenuAction::CycleTimeMode
            | MenuAction::Back => true,
            MenuAction::Resume
            | MenuAction::OpenSettings
            | MenuAction::SaveAndTitle
            | MenuAction::RetrySave
            | MenuAction::DiscardAndTitle
            | MenuAction::SaveAndQuit => false,
        },
        UiPage::TitleMain
        | UiPage::TitleNewWorld
        | UiPage::Inventory
        | UiPage::ItemContext
        | UiPage::RadialWheel => false,
    }
}

fn sync_initial_runtime_mode(
    cam_state: Res<CameraState>,
    menu: Res<PauseMenuState>,
    mut winit_settings: ResMut<WinitSettings>,
) {
    if !cam_state.interactive {
        return;
    }
    sync_winit_update_mode(&menu, &mut winit_settings);
}

#[derive(SystemParam)]
struct MenuActionTargets<'w, 's> {
    inventory: Option<ResMut<'w, PlayerInventory>>,
    player: Option<ResMut<'w, PlayerState>>,
    fly_cam: Query<'w, 's, &'static Transform, With<FlyCamera>>,
    primary: Query<
        'w,
        's,
        (
            &'static mut Window,
            &'static mut CursorOptions,
            Option<&'static OnMonitor>,
        ),
        With<PrimaryWindow>,
    >,
    monitors: Query<'w, 's, (Entity, &'static Monitor, Has<PrimaryMonitor>)>,
    settings: Option<ResMut<'w, SettingsState>>,
    time_of_day: Option<ResMut<'w, TimeOfDay>>,
    fallback_windowed_size: Local<'s, Option<(u32, u32)>>,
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
    mut save_error: ResMut<PauseSaveError>,
    mut cam_state: ResMut<CameraState>,
    mut view_config: ResMut<ViewConfig>,
    mut targets: MenuActionTargets,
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

    let window_focused_flag = targets.primary.single().is_ok_and(|(w, _, _)| w.focused);
    let lost_focus_now = saw_lost_focus || !window_focused_flag;
    let regained_focus_now = !lost_focus_now && (saw_gain_focus || !menu.prev_window_focused);
    menu.prev_window_focused = window_focused_flag && !saw_lost_focus;

    let left_held = mouse_buttons.pressed(MouseButton::Left);
    menu.nav.begin_frame(&mouse_buttons, regained_focus_now);

    if lost_focus_now {
        if menu.is_playing() {
            menu.goto_page(UiPage::PauseMain, left_held);
        }
        menu.window_unfocused = true;
    } else if regained_focus_now {
        menu.window_unfocused = false;
    }

    let can_interact = !lost_focus_now && !menu.window_unfocused;
    let has_active_world = streamer_host.streamer.is_some();
    let can_return_title = title_available.is_some() && has_active_world;
    let has_save_error = save_error.0.is_some();

    if can_interact {
        if keys.just_pressed(KeyCode::Escape) {
            let mut win = targets.primary.single_mut().ok();
            let win_ref = win.as_mut().map(|(w, _, _)| &mut **w);
            let _ = menu.navigate_back(&mut cam_state, win_ref, left_held);
        } else if keys.just_pressed(KeyCode::KeyE) {
            if menu.is_playing() && has_active_world {
                menu.goto_page(UiPage::Inventory, left_held);
            } else if menu.active_page() == Some(UiPage::Inventory) {
                let mut win = targets.primary.single_mut().ok();
                let win_ref = win.as_mut().map(|(w, _, _)| &mut **w);
                let _ = menu.navigate_back(&mut cam_state, win_ref, left_held);
            }
        } else if keys.just_pressed(KeyCode::KeyC) {
            if menu.is_playing() && has_active_world {
                menu.goto_page(UiPage::ItemContext, left_held);
            } else if menu.active_page() == Some(UiPage::ItemContext) {
                let mut win = targets.primary.single_mut().ok();
                let win_ref = win.as_mut().map(|(w, _, _)| &mut **w);
                let _ = menu.navigate_back(&mut cam_state, win_ref, left_held);
            }
        } else if keys.just_pressed(KeyCode::Tab) {
            if menu.is_playing() && has_active_world {
                if let Ok((mut win, _, _)) = targets.primary.single_mut()
                    && win.width() > 0.0
                    && win.height() > 0.0
                {
                    let center = Vec2::new(win.width() * 0.5, win.height() * 0.5);
                    win.set_cursor_position(Some(center));
                }
                menu.goto_page(UiPage::RadialWheel, left_held);
            }
        } else if let Some(active_page) = menu.active_page()
            && matches!(active_page, UiPage::PauseMain | UiPage::Settings)
            && menu.nav.can_process_click(&mouse_buttons)
        {
            let triggered = nodes
                .iter()
                .find(|(btn, rel_cursor)| {
                    menu_action_visible(
                        active_page,
                        can_return_title,
                        has_active_world,
                        has_save_error,
                        btn.0,
                    ) && rel_cursor.cursor_over
                })
                .map(|(btn, _)| btn.0);
            if let Some(action) = triggered {
                menu.nav.consume_click();
                apply_menu_action(
                    action,
                    &mut menu,
                    &mut cam_state,
                    &mut view_config,
                    &mut targets,
                    &mut unload_to_title,
                    &mut exit,
                    left_held,
                );
            }
        }
    }

    if menu.is_playing() && save_error.0.is_some() {
        save_error.0 = None;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "菜单同步系统在 Title、Inventory 与 Menu 均完成后统一收敛帧率策略、光标锁与 UI 显隐"
)]
fn sync_menu_runtime(
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    menu: Res<PauseMenuState>,
    save_error: Option<Res<PauseSaveError>>,
    mut last_route_key: Local<Option<(Option<UiPage>, u64)>>,
    mut cam_state: ResMut<CameraState>,
    view_config: Res<ViewConfig>,
    settings: Option<Res<SettingsState>>,
    render_scale: Option<Res<RenderScalePresenter>>,
    time_of_day: Option<Res<TimeOfDay>>,
    inventory: Option<Res<PlayerInventory>>,
    mut primary: Query<(&mut Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut winit_settings: ResMut<WinitSettings>,
    mut nodes: MenuNodes,
    mut texts: Query<(&MenuTextSlot, &mut Text, &mut TextColor)>,
    title_available: Option<Res<TitleAvailable>>,
    streamer_host: NonSend<StreamerHost>,
) {
    if !cam_state.interactive {
        return;
    }

    let route_key = (menu.active_page(), menu.nav.route_epoch);
    let route_changed = *last_route_key != Some(route_key);
    *last_route_key = Some(route_key);

    sync_winit_update_mode(&menu, &mut winit_settings);

    let should_lock = menu.mode == GameMode::Playing && !menu.window_unfocused;
    cam_state.cursor_locked = should_lock;
    let has_active_world = streamer_host.streamer.is_some();
    let can_return_title = title_available.is_some() && has_active_world;
    let save_err_str = save_error.as_deref().and_then(|e| e.0.as_deref());
    let visual_left_held = mouse_buttons.pressed(MouseButton::Left) && !menu.nav.await_left_release;
    let play_mode = inventory
        .as_deref()
        .map_or(PlayMode::Survival, |inv| inv.profile.play_mode);
    let cur_scale = render_scale
        .as_deref()
        .map_or(RenderScale::Scale100, |p| p.scale);
    let cur_aa = render_scale
        .as_deref()
        .map_or(AntiAliasing::default(), |p| p.anti_aliasing);
    let cur_max_fps = settings
        .as_deref()
        .map_or(MaxFps::UNLIMITED, |s| s.settings.max_fps);
    let time_mode = time_of_day.as_deref().map_or(TimeMode::Auto, |t| t.mode);
    if let Ok((window, mut cursor_options)) = primary.single_mut() {
        apply_cursor_lock(&mut cursor_options, should_lock);
        let display_mode = display_mode_from_window(&window);
        let scale_label = format_render_scale_label(
            cur_scale,
            (window.physical_width(), window.physical_height()),
        );
        sync_menu_ui(
            &menu,
            &view_config,
            play_mode,
            display_mode,
            cur_scale,
            &scale_label,
            cur_aa,
            window.present_mode == PresentMode::AutoVsync,
            cur_max_fps,
            time_mode,
            visual_left_held,
            can_return_title,
            has_active_world,
            save_err_str,
            route_changed,
            &mut nodes,
            &mut texts,
        );
    }
}

fn sync_winit_update_mode(menu: &PauseMenuState, winit_settings: &mut WinitSettings) {
    let target_focused = interactive_focused_update_mode(menu.mode, menu.bg_mode);
    let target_unfocused = interactive_unfocused_for(menu.mode, menu.bg_mode);
    if winit_settings.focused_mode != target_focused {
        winit_settings.focused_mode = target_focused;
    }
    if winit_settings.unfocused_mode != target_unfocused {
        winit_settings.unfocused_mode = target_unfocused;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "菜单动作统一分发至状态路由、窗口参数、游玩模式与世界生命周期消息"
)]
fn apply_menu_action(
    action: MenuAction,
    menu: &mut PauseMenuState,
    cam_state: &mut CameraState,
    view_config: &mut ViewConfig,
    targets: &mut MenuActionTargets,
    unload_to_title: &mut MessageWriter<UnloadToTitle>,
    exit: &mut MessageWriter<AppExit>,
    left_held: bool,
) {
    let fallback = targets.fallback_windowed_size.get_or_insert_with(|| {
        targets.primary.single().map_or(
            (DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT),
            |(w, _, _)| (w.physical_width(), w.physical_height()),
        )
    });
    let mut persist_non_display_setting = false;
    match (menu.active_page(), action) {
        (Some(UiPage::PauseMain), MenuAction::Resume) => {
            if let Ok((mut window, _, _)) = targets.primary.single_mut() {
                menu.enter_playing(cam_state, Some(&mut window), left_held);
            }
        }
        (Some(UiPage::PauseMain), MenuAction::OpenSettings) => {
            menu.goto_page(UiPage::Settings, left_held);
        }
        (Some(UiPage::PauseMain), MenuAction::SaveAndTitle | MenuAction::RetrySave) => {
            unload_to_title.write(UnloadToTitle::SaveAndReturn);
        }
        (Some(UiPage::PauseMain), MenuAction::DiscardAndTitle) => {
            unload_to_title.write(UnloadToTitle::DiscardAndReturn);
        }
        (Some(UiPage::PauseMain), MenuAction::SaveAndQuit) => {
            exit.write(AppExit::Success);
        }
        (Some(UiPage::Settings), MenuAction::TogglePlayMode) => {
            if let Some(inv) = targets.inventory.as_deref_mut() {
                let next = match inv.profile.play_mode {
                    PlayMode::Survival => PlayMode::Creative,
                    PlayMode::Creative => PlayMode::Survival,
                };
                set_play_mode(
                    inv,
                    next,
                    targets.player.as_deref_mut(),
                    cam_state,
                    targets.fly_cam.single().ok(),
                );
            }
        }
        (Some(UiPage::Settings), MenuAction::ToggleDisplayMode) => {
            if let Ok((mut window, _, on_monitor)) = targets.primary.single_mut() {
                let monitor_size = current_monitor_physical_size(on_monitor, &targets.monitors);
                apply_display_mode_toggle(
                    &mut window,
                    monitor_size,
                    targets.settings.as_deref_mut(),
                    fallback,
                );
            }
        }
        (Some(UiPage::Settings), MenuAction::CycleRenderScale) => {
            if let Some(state) = targets.settings.as_deref_mut() {
                state.submit_graphics_intent(GraphicsSettingIntent::CycleRenderScale);
            }
        }
        (Some(UiPage::Settings), MenuAction::CycleAntiAliasing) => {
            if let Some(state) = targets.settings.as_deref_mut() {
                state.submit_graphics_intent(GraphicsSettingIntent::CycleAntiAliasing);
            }
        }
        (Some(UiPage::Settings), MenuAction::CycleMaxFps) => {
            if let Some(state) = targets.settings.as_deref_mut() {
                state.submit_graphics_intent(GraphicsSettingIntent::CycleMaxFps);
            }
        }
        (Some(UiPage::Settings), MenuAction::ToggleVsync) => {
            if let Ok((mut window, _, _)) = targets.primary.single_mut() {
                window.present_mode = if window.present_mode == PresentMode::AutoVsync {
                    PresentMode::AutoNoVsync
                } else {
                    PresentMode::AutoVsync
                };
                if let Some(state) = targets.settings.as_deref_mut() {
                    state.clear_vsync_cli_override();
                }
                persist_non_display_setting = true;
            }
        }
        (Some(UiPage::Settings), MenuAction::ToggleMenuBg) => {
            menu.bg_mode = match menu.bg_mode {
                MenuBgMode::Live30Fps => MenuBgMode::EcoOff,
                MenuBgMode::EcoOff => MenuBgMode::Live30Fps,
            };
            persist_non_display_setting = true;
        }
        (Some(UiPage::Settings), MenuAction::SensitivityDown) => {
            step_sensitivity(menu, cam_state, -1.0);
            persist_non_display_setting = true;
        }
        (Some(UiPage::Settings), MenuAction::SensitivityUp) => {
            step_sensitivity(menu, cam_state, 1.0);
            persist_non_display_setting = true;
        }
        (Some(UiPage::Settings), MenuAction::ViewDistance(lod)) => {
            view_config.lod_max = lod.min(world::MAX_LOD_LEVEL);
            if let Some(state) = targets.settings.as_deref_mut() {
                state.clear_lod_max_cli_override();
            }
            persist_non_display_setting = true;
        }
        (Some(UiPage::Settings), MenuAction::CycleLodQuality) => {
            view_config.lod_quality = view_config.lod_quality.next();
            if let Some(state) = targets.settings.as_deref_mut() {
                state.clear_lod_quality_cli_override();
            }
            persist_non_display_setting = true;
        }
        (Some(UiPage::Settings), MenuAction::CycleTimeMode) => {
            if let Some(tod) = targets.time_of_day.as_deref_mut() {
                let next = tod.mode.next();
                tod.set_mode(next);
                persist_non_display_setting = true;
            } else if let Some(state) = targets.settings.as_deref_mut() {
                state.settings.time_mode = state.settings.time_mode.next();
                persist_non_display_setting = true;
            }
        }
        (Some(UiPage::Settings), MenuAction::Back) => {
            let _ = menu.navigate_back(cam_state, None, left_held);
        }
        _ => {}
    }

    if persist_non_display_setting && let Some(state) = targets.settings.as_deref_mut() {
        let win_ref = targets.primary.single().ok().map(|(w, _, _)| w);
        let time_mode = targets.time_of_day.as_deref().map(|t| t.mode);
        state.record_ui_change_and_save(win_ref, menu, view_config, time_mode);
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

#[expect(
    clippy::too_many_arguments,
    reason = "同步菜单遮罩显隐、分页布局、文本槽位与按钮交互视觉"
)]
fn sync_menu_ui(
    menu: &PauseMenuState,
    view_config: &ViewConfig,
    play_mode: PlayMode,
    display_mode: DisplayMode,
    render_scale: RenderScale,
    render_scale_label: &str,
    anti_aliasing: AntiAliasing,
    vsync_on: bool,
    max_fps: MaxFps,
    time_mode: TimeMode,
    left_held: bool,
    can_return_title: bool,
    has_active_world: bool,
    save_error: Option<&str>,
    route_changed: bool,
    nodes: &mut MenuNodes,
    texts: &mut Query<(&MenuTextSlot, &mut Text, &mut TextColor)>,
) {
    let active_page = menu.active_page();
    let show_overlay = matches!(active_page, Some(UiPage::PauseMain | UiPage::Settings));
    let is_pause_main = active_page == Some(UiPage::PauseMain);
    let has_save_error = save_error.is_some();
    if let Ok((mut node, mut vis)) = nodes.overlay.single_mut() {
        set_flex_vis(&mut node, &mut vis, show_overlay);
    }

    for (slot, mut node, mut vis) in &mut nodes.main_slots {
        let active = match *slot {
            PauseMainSlot::SaveAndTitle => is_pause_main && can_return_title && !has_save_error,
            PauseMainSlot::RetrySave | PauseMainSlot::DiscardAndTitle => {
                is_pause_main && can_return_title && has_save_error
            }
            PauseMainSlot::ErrorBanner => is_pause_main && has_save_error,
        };
        set_flex_vis(&mut node, &mut vis, active);
    }
    if let Ok((mut node, mut vis)) = nodes.play_mode_row.single_mut() {
        set_flex_vis(
            &mut node,
            &mut vis,
            active_page == Some(UiPage::Settings) && has_active_world,
        );
    }

    for (kind, mut node, mut vis) in &mut nodes.pages {
        let active = match kind {
            MenuPageNode::Main => is_pause_main,
            MenuPageNode::Settings => active_page == Some(UiPage::Settings),
        };
        set_flex_vis(&mut node, &mut vis, active);
    }

    let is_borderless = display_mode == DisplayMode::Borderless;
    for (btn, mut rel_cursor, mut bg, mut border) in &mut nodes.buttons {
        let visible = active_page.is_some_and(|p| {
            menu_action_visible(p, can_return_title, has_active_world, has_save_error, btn.0)
        });
        if route_changed || !visible {
            *rel_cursor = RelativeCursorPosition::default();
        }
        if !show_overlay {
            continue;
        }
        let hovered = visible && rel_cursor.cursor_over;
        let pressed = hovered && left_held;
        let tone = match btn.0 {
            MenuAction::SaveAndQuit | MenuAction::DiscardAndTitle => ButtonTone::Danger,
            MenuAction::Resume | MenuAction::RetrySave => ButtonTone::Accent,
            MenuAction::TogglePlayMode if play_mode == PlayMode::Creative => ButtonTone::Accent,
            MenuAction::ToggleDisplayMode if is_borderless => ButtonTone::Accent,
            MenuAction::CycleRenderScale if render_scale != RenderScale::Scale100 => {
                ButtonTone::Accent
            }
            MenuAction::CycleAntiAliasing if anti_aliasing != AntiAliasing::Off => {
                ButtonTone::Accent
            }
            MenuAction::ToggleVsync if vsync_on => ButtonTone::Accent,
            MenuAction::CycleMaxFps if max_fps != MaxFps::UNLIMITED => ButtonTone::Accent,
            MenuAction::ToggleMenuBg if menu.bg_mode == MenuBgMode::EcoOff => ButtonTone::Accent,
            MenuAction::ViewDistance(lod) if view_config.lod_max == lod => ButtonTone::Accent,
            MenuAction::CycleLodQuality if view_config.lod_quality == LodQuality::High => {
                ButtonTone::Accent
            }
            MenuAction::CycleTimeMode if time_mode != TimeMode::Auto => ButtonTone::Accent,
            _ => ButtonTone::Normal,
        };
        apply_button_style(tone, hovered, pressed, &mut bg, &mut border);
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
    } else if active_page == Some(UiPage::Settings) {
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
            MenuTextSlot::Title => set_text(&mut text, title),
            MenuTextSlot::Subtitle => {
                set_text(&mut text, subtitle);
                if color.0 != subtitle_color {
                    color.0 = subtitle_color;
                }
            }
            MenuTextSlot::SaveError if is_pause_main => {
                if let Some(err) = save_error {
                    let clean = sanitize_ascii_ui(err);
                    if clean.is_empty() {
                        set_text(&mut text, "Save failed: unknown error");
                    } else {
                        set_text(&mut text, &format!("Save failed: {clean}"));
                    }
                } else {
                    set_text(&mut text, "");
                }
            }
            MenuTextSlot::PlayMode if active_page == Some(UiPage::Settings) => {
                set_text(
                    &mut text,
                    match play_mode {
                        PlayMode::Survival => "Survival",
                        PlayMode::Creative => "Creative",
                    },
                );
            }
            MenuTextSlot::DisplayMode if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, display_mode.label());
            }
            MenuTextSlot::RenderScale if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, render_scale_label);
                if color.0 != TEXT_PRIMARY {
                    color.0 = TEXT_PRIMARY;
                }
            }
            MenuTextSlot::AntiAliasing if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, anti_aliasing.label());
            }
            MenuTextSlot::Vsync if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, if vsync_on { "ON" } else { "OFF" });
            }
            MenuTextSlot::MaxFps if active_page == Some(UiPage::Settings) => {
                let label = max_fps.label();
                set_text(&mut text, &label);
            }
            MenuTextSlot::MenuBg if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, menu_bg_label(menu.bg_mode));
            }
            MenuTextSlot::Sensitivity if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, &format!("{:.2}x", menu.sensitivity_scale));
            }
            MenuTextSlot::ViewDist if active_page == Some(UiPage::Settings) => {
                set_text(
                    &mut text,
                    &format_view_distance(*view_config, view_config.lod_max),
                );
            }
            MenuTextSlot::ViewOption(lod) if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, &format_view_distance(*view_config, lod));
            }
            MenuTextSlot::LodQuality if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, view_config.lod_quality.label());
            }
            MenuTextSlot::TimeMode if active_page == Some(UiPage::Settings) => {
                set_text(&mut text, time_mode.label());
            }
            _ => {}
        }
    }
}

#[inline]
pub(crate) fn apply_button_style(
    tone: ButtonTone,
    hovered: bool,
    pressed: bool,
    bg: &mut BackgroundColor,
    border: &mut BorderColor,
) {
    let (next_bg, next_border) = match tone {
        ButtonTone::Danger => {
            if pressed {
                (BTN_PRESS_BG, QUIT_BORDER)
            } else if hovered {
                (QUIT_HOVER_BG, QUIT_BORDER)
            } else {
                (QUIT_BG, QUIT_BORDER)
            }
        }
        ButtonTone::Accent => {
            if pressed {
                (BTN_PRESS_BG, ACCENT_BORDER)
            } else if hovered {
                (ACCENT_HOVER_BG, ACCENT_BORDER)
            } else {
                (ACCENT_BG, ACCENT_BORDER)
            }
        }
        ButtonTone::Normal => {
            if pressed {
                (BTN_PRESS_BG, BTN_HOVER_BORDER)
            } else if hovered {
                (BTN_HOVER_BG, BTN_HOVER_BORDER)
            } else {
                (BTN_BG, BTN_BORDER)
            }
        }
    };
    if bg.0 != next_bg {
        bg.0 = next_bg;
    }
    let next_border_all = BorderColor::all(next_border);
    if *border != next_border_all {
        *border = next_border_all;
    }
}

#[inline]
pub(crate) fn set_flex_vis(node: &mut Node, vis: &mut Visibility, active: bool) {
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

#[inline]
pub(crate) fn set_text(text: &mut Text, value: &str) {
    if text.0 != value {
        text.0.clear();
        text.0.push_str(value);
    }
}

#[inline]
pub(crate) fn sanitize_ascii_ui(raw: &str) -> String {
    let sanitized: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii() && !ch.is_ascii_control() {
                ch
            } else {
                '?'
            }
        })
        .collect();
    sanitized.trim().to_owned()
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
    use std::time::Duration;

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
    use crate::camera::{CameraPlugin, FlyCamera, PauseBackdropCamera};
    use crate::editing::{CrosshairRoot, EditState, EditingPlugin};
    use crate::hud::HudPlugin;
    use crate::material::{SharedTerrainMaterial, TerrainMaterial};
    use crate::persist::{
        PersistExitPlugin, TempWorldDir, create_world_storage, open_world_storage,
    };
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
            .init_resource::<Assets<Image>>()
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
                ..default()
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
        assert_eq!(menu.page, UiPage::PauseMain);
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
        assert_eq!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .dock
                .active_slot(),
            0
        );
        let edit_state = app.world().resource::<EditState>();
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
        assert_eq!(menu.page, UiPage::PauseMain);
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
            UiPage::Settings
        );
        press_key_once(&mut app, KeyCode::Escape);
        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Paused);
            assert_eq!(menu.page, UiPage::PauseMain);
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
                lod_max: 1,
                ..default()
            }
            .far_clip()
        );

        click_menu_button(&mut app, MenuAction::ViewDistance(2));
        assert_eq!(app.world().resource::<ViewConfig>().lod_max, 2);
        click_menu_button(&mut app, MenuAction::ViewDistance(4));
        assert_eq!(app.world().resource::<ViewConfig>().lod_max, 4);

        assert_eq!(
            app.world().resource::<ViewConfig>().lod_quality,
            LodQuality::Medium
        );
        click_menu_button(&mut app, MenuAction::CycleLodQuality);
        assert_eq!(
            app.world().resource::<ViewConfig>().lod_quality,
            LodQuality::High
        );
        click_menu_button(&mut app, MenuAction::CycleLodQuality);
        assert_eq!(
            app.world().resource::<ViewConfig>().lod_quality,
            LodQuality::Low
        );
    }

    #[test]
    fn save_and_quit_flushes_dirty_chunks_and_player_pose_and_exits() {
        let temp_dir = TempWorldDir::prepare().expect("temp dir");
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();
        {
            let (storage, _, _) =
                create_world_storage(temp_dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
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
        app.init_resource::<Time<Real>>()
            .init_resource::<UiScale>()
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

    fn advance_within_pause_3d_window(app: &mut App) {
        // 通过 Bevy 虚拟时钟 Time<Real> 精确推进 10ms（< 29ms），彻底脱离 OS 墙钟抖动。
        assert!(
            app.world()
                .resource::<RenderScalePresenter>()
                .last_pause_3d_render
                .is_some()
        );
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(10));
        app.update();
    }

    fn assert_single_active_ui_camera(
        app: &mut App,
        expect_fly_active: bool,
        expect_backdrop_active: bool,
    ) -> Entity {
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

        assert_eq!(fly_active, expect_fly_active);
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
        // 触发 HudPlugin Startup 与 PostUpdate UI 目标相机传播（第 2 帧仍在 29ms 窗口内，3D 相机静默）。
        advance_within_pause_3d_window(&mut app);

        // 1. 冷启动默认：Paused + Live30Fps -> PauseBackdropCamera 为唯一默认 UI 相机，focused 33ms (w=T)，unfocused 33ms (w=F)。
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
                    react_to_window_events: true,
                }
            );
            assert_eq!(
                winit.unfocused_mode,
                UpdateMode::Reactive {
                    wait: Duration::from_millis(33),
                    react_to_device_events: false,
                    react_to_user_events: true,
                    react_to_window_events: false,
                }
            );
        }
        assert_single_active_ui_camera(&mut app, false, true);
        assert_eq!(menu_bg_text(&mut app), "Live 30 FPS");

        // 2. Settings 中切换到 Eco (Off)：FlyCamera 停用，PauseBackdropCamera 激活并接管 UI，100ms 周期仅失焦关闭 w。
        click_menu_button(&mut app, MenuAction::OpenSettings);
        click_menu_button(&mut app, MenuAction::ToggleMenuBg);
        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Paused);
            assert_eq!(menu.page, UiPage::Settings);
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
        assert_single_active_ui_camera(&mut app, false, true);
        assert_eq!(menu_bg_text(&mut app), "Eco (Off)");

        // 3. Back -> Resume 进入 Playing：当帧立即恢复 FlyCamera 直连 + Continuous，失焦复用 EcoOff 的 100ms (w=F)。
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
                    .resource::<RenderScalePresenter>()
                    .offscreen
                    .is_none()
            );
        }
        assert_single_active_ui_camera(&mut app, true, false);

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
        assert_single_active_ui_camera(&mut app, false, true);

        // 5. Settings 中切回 Live 30 FPS：首帧立即激活 FlyCamera 刷新离屏背景，PauseBackdropCamera 保持唯一默认 UI 相机。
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
        assert_single_active_ui_camera(&mut app, true, true);

        // 29ms 窗口内的下一帧：FlyCamera 静默，UI 相机继续全速呈现；点击 ViewDistance 立即唤醒 1 帧刷新。
        advance_within_pause_3d_window(&mut app);
        assert_single_active_ui_camera(&mut app, false, true);
        click_menu_button(&mut app, MenuAction::ViewDistance(1));
        assert_single_active_ui_camera(&mut app, true, true);
        advance_within_pause_3d_window(&mut app);
        assert_single_active_ui_camera(&mut app, false, true);

        // 6. 失焦时保持当前背景模式对应的 unfocused 33ms (w=F)。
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
    fn scaled_render_pipeline_ui_camera_uniqueness_across_all_modes() {
        use bevy::camera::RenderTarget;
        use bevy::window::WindowRef;

        use crate::camera::RenderScaleViewportNode;

        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.insert_resource(SharedRenderTelemetry(Arc::new(RenderTelemetry::default())));
        app.insert_resource(RenderScalePresenter::new(RenderScale::Scale75));
        app.add_plugins(HudPlugin { enabled: true });
        attach_ui_target_propagation(&mut app);
        app.update();

        let assert_scaled_state = |app: &mut App,
                                   expect_fly_active: bool,
                                   expect_viewport_visible: bool,
                                   expected_3d: (u32, u32)| {
            let world = app.world_mut();
            let mut fly_q = world.query_filtered::<(Entity, &Camera, &RenderTarget, Has<IsDefaultUiCamera>), (
                    With<FlyCamera>,
                    Without<PauseBackdropCamera>,
                )>();
            let (fly_active, fly_is_img, fly_default) = {
                let (_, cam, target, d) = fly_q.single(world).unwrap();
                (cam.is_active, target.as_image().cloned(), d)
            };

            let mut backdrop_q = world.query_filtered::<(Entity, &Camera, Has<IsDefaultUiCamera>), (
                    With<PauseBackdropCamera>,
                    Without<FlyCamera>,
                )>();
            let (backdrop_entity, backdrop_active, backdrop_default) = {
                let (e, cam, d) = backdrop_q.single(world).unwrap();
                (e, cam.is_active, d)
            };

            assert_eq!(fly_active, expect_fly_active);
            assert!(!fly_default);
            assert!(backdrop_active);
            assert!(backdrop_default);
            assert_eq!(
                world
                    .query_filtered::<Entity, (With<Camera>, With<IsDefaultUiCamera>)>()
                    .iter(world)
                    .count(),
                1
            );

            let (vp_img, vp_display, vp_vis) = {
                let mut vp_q = world.query_filtered::<(&ImageNode, &Node, &Visibility), With<RenderScaleViewportNode>>();
                let (img, node, vis) = vp_q.single(world).unwrap();
                (img.image.clone(), node.display, *vis)
            };

            if expect_viewport_visible {
                let handle = fly_is_img.expect("live offscreen 3D must target offscreen image");
                assert_eq!(vp_img, handle);
                assert_eq!(vp_display, Display::Flex);
                assert_eq!(vp_vis, Visibility::Visible);
                let img = world.resource::<Assets<Image>>().get(&handle).unwrap();
                assert_eq!((img.width(), img.height()), expected_3d);
            } else {
                assert_eq!(vp_display, Display::None);
                assert_eq!(vp_vis, Visibility::Hidden);
            }

            let overlay_cam = world
                .query_filtered::<&ComputedUiTargetCamera, With<PauseMenuOverlay>>()
                .single(world)
                .unwrap()
                .get();
            assert_eq!(overlay_cam, Some(backdrop_entity));
        };

        // 1. Paused(Live30Fps) @ 75% (1280x720 -> 960x540)：首帧激活 3D，随后 29ms 窗口内 3D 休眠而离屏视口保持可见
        assert_scaled_state(&mut app, true, true, (960, 540));
        advance_within_pause_3d_window(&mut app);
        assert_scaled_state(&mut app, false, true, (960, 540));

        // 2. Playing @ 75%
        click_menu_button(&mut app, MenuAction::Resume);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert_scaled_state(&mut app, true, true, (960, 540));

        // 3. Paused(EcoOff) @ 75% -> 隐藏离屏 ImageNode，仅保留 PauseBackdropCamera
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Escape);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        click_menu_button(&mut app, MenuAction::OpenSettings);
        click_menu_button(&mut app, MenuAction::ToggleMenuBg);
        assert_scaled_state(&mut app, false, false, (960, 540));

        // 4. Title @ 75% -> 同样隐藏离屏 ImageNode，保持唯一 PauseBackdropCamera
        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Title;
        app.update();
        assert_scaled_state(&mut app, false, false, (960, 540));

        // 5. 切回 100% Playing -> 恢复 RenderTarget::Window(Primary) 并释放离屏纹理
        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Playing;
        app.world_mut().resource_mut::<RenderScalePresenter>().scale = RenderScale::Scale100;
        app.update();
        assert_single_active_ui_camera(&mut app, true, false);
        let world = app.world_mut();
        let target = world
            .query_filtered::<&RenderTarget, With<FlyCamera>>()
            .single(world)
            .unwrap();
        assert!(matches!(target, RenderTarget::Window(WindowRef::Primary)));
        assert!(world.resource::<RenderScalePresenter>().offscreen.is_none());
    }

    #[test]
    fn settings_ui_display_and_render_scale_auto_save_and_uses_pure_ascii() {
        use bevy::window::{MonitorSelection, WindowMode};

        use crate::settings::{SETTINGS_FILE_NAME, SettingsPlugin, UserSettings};

        let saves_dir = TempWorldDir::prepare().expect("temp saves dir");
        let (mut app, window_entity) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.add_plugins(SettingsPlugin {
            initial: UserSettings {
                display_mode: DisplayMode::Borderless,
                window_width: 1600,
                window_height: 900,
                render_scale: RenderScale::Scale100,
                ..UserSettings::default()
            },
            persisted: None,
            cli_overrides: crate::settings::CliOverrideFlags::default(),
            data_paths: crate::data_paths::LocalDataPaths::from_root(
                saves_dir.path().to_path_buf(),
            ),
        });

        let mon_entity = app
            .world_mut()
            .spawn((
                PrimaryMonitor,
                Monitor {
                    name: Some("QHD".to_owned()),
                    physical_width: 2560,
                    physical_height: 1440,
                    physical_position: IVec2::ZERO,
                    refresh_rate_millihertz: Some(144_000),
                    scale_factor: 1.5,
                    video_modes: Vec::new(),
                },
            ))
            .id();
        {
            let mut win_ent = app.world_mut().entity_mut(window_entity);
            win_ent.insert(OnMonitor(mon_entity));
            let mut win = win_ent.get_mut::<Window>().unwrap();
            win.mode = WindowMode::BorderlessFullscreen(MonitorSelection::Primary);
            win.resolution.set_physical_resolution(2560, 1440);
        }
        app.update();

        // 打开 Settings 前尚未改动设置，不得落盘 settings.toml。
        assert!(!saves_dir.path().join(SETTINGS_FILE_NAME).exists());
        click_menu_button(&mut app, MenuAction::OpenSettings);

        // 校验全部菜单文本均为纯 ASCII。
        {
            let world = app.world_mut();
            let mut q = world.query::<&Text>();
            for text in q.iter(world) {
                assert!(
                    text.0.is_ascii(),
                    "菜单 UI 文本必须为纯 ASCII: {:?}",
                    text.0
                );
            }
        }

        let slot_text = |app: &mut App, target: MenuTextSlot| -> (String, Color) {
            let world = app.world_mut();
            let mut q = world.query::<(&MenuTextSlot, &Text, &TextColor)>();
            q.iter(world)
                .find(|(slot, _, _)| **slot == target)
                .map(|(_, text, color)| (text.0.clone(), color.0))
                .unwrap()
        };

        assert_eq!(
            slot_text(&mut app, MenuTextSlot::DisplayMode).0,
            "Borderless"
        );
        assert_eq!(
            slot_text(&mut app, MenuTextSlot::RenderScale),
            ("100% (2560x1440)".to_owned(), TEXT_PRIMARY)
        );
        assert_eq!(
            slot_text(&mut app, MenuTextSlot::AntiAliasing).0,
            "SMAA High"
        );

        // 点击 Anti-Aliasing（SMAA High -> TAA + RCAS (0.6) -> MSAA 2x -> MSAA 4x -> Off -> SMAA High -> ... -> MSAA 2x），同步 FlyCamera AA 并落盘 settings.toml。
        click_menu_button(&mut app, MenuAction::CycleAntiAliasing);
        assert_eq!(
            slot_text(&mut app, MenuTextSlot::AntiAliasing).0,
            "TAA + RCAS (0.6)"
        );
        assert_eq!(
            app.world().resource::<RenderScalePresenter>().anti_aliasing,
            AntiAliasing::Taa
        );
        assert_eq!(
            UserSettings::load_or_default(saves_dir.path()).anti_aliasing,
            AntiAliasing::Taa
        );
        assert_eq!(
            *app.world_mut()
                .query_filtered::<&bevy::render::view::Msaa, With<FlyCamera>>()
                .single(app.world())
                .unwrap(),
            bevy::render::view::Msaa::Off
        );
        click_menu_button(&mut app, MenuAction::CycleAntiAliasing);
        assert_eq!(slot_text(&mut app, MenuTextSlot::AntiAliasing).0, "MSAA 2x");
        assert_eq!(
            *app.world_mut()
                .query_filtered::<&bevy::render::view::Msaa, With<FlyCamera>>()
                .single(app.world())
                .unwrap(),
            bevy::render::view::Msaa::Sample2
        );
        assert_eq!(
            *app.world_mut()
                .query_filtered::<&bevy::render::view::Msaa, With<PauseBackdropCamera>>()
                .single(app.world())
                .unwrap(),
            bevy::render::view::Msaa::Off
        );

        // Borderless 下点击 Render Scale（100% -> 85% -> 75% -> 50%），实时更新并落盘 settings.toml。
        click_menu_button(&mut app, MenuAction::CycleRenderScale);
        assert_eq!(
            slot_text(&mut app, MenuTextSlot::RenderScale).0,
            "85% (2176x1224)"
        );
        click_menu_button(&mut app, MenuAction::CycleRenderScale);
        assert_eq!(
            slot_text(&mut app, MenuTextSlot::RenderScale).0,
            "75% (1920x1080)"
        );
        assert_eq!(
            app.world().resource::<RenderScalePresenter>().scale,
            RenderScale::Scale75
        );
        assert_eq!(
            UserSettings::load_or_default(saves_dir.path()).render_scale,
            RenderScale::Scale75
        );

        // 切换 Display -> Windowed：恢复安全/记忆窗口尺寸 1600x900，Render Scale 显示新基准下 75% (1200x676) 且仍可点击。
        click_menu_button(&mut app, MenuAction::ToggleDisplayMode);
        assert_eq!(
            app.world()
                .entity(window_entity)
                .get::<Window>()
                .unwrap()
                .mode,
            WindowMode::Windowed
        );
        assert_eq!(
            app.world()
                .entity(window_entity)
                .get::<Window>()
                .unwrap()
                .physical_size(),
            UVec2::new(1600, 900)
        );
        assert_eq!(slot_text(&mut app, MenuTextSlot::DisplayMode).0, "Windowed");
        assert_eq!(
            slot_text(&mut app, MenuTextSlot::RenderScale),
            ("75% (1200x676)".to_owned(), TEXT_PRIMARY)
        );

        click_menu_button(&mut app, MenuAction::CycleRenderScale);
        assert_eq!(
            slot_text(&mut app, MenuTextSlot::RenderScale).0,
            "50% (800x450)"
        );
        click_menu_button(&mut app, MenuAction::CycleRenderScale);
        assert_eq!(
            slot_text(&mut app, MenuTextSlot::RenderScale).0,
            "100% (1600x900)"
        );

        assert_eq!(slot_text(&mut app, MenuTextSlot::TimeMode).0, "Auto");
        click_menu_button(&mut app, MenuAction::CycleAntiAliasing);
        click_menu_button(&mut app, MenuAction::ToggleVsync);
        click_menu_button(&mut app, MenuAction::ToggleMenuBg);
        click_menu_button(&mut app, MenuAction::SensitivityUp);
        click_menu_button(&mut app, MenuAction::ViewDistance(2));
        click_menu_button(&mut app, MenuAction::CycleLodQuality);

        // 验证 Time 五挡完整纯 ASCII 循环：Auto -> Dawn -> Day -> Sunset -> Night -> Auto -> ... -> Night。
        click_menu_button(&mut app, MenuAction::CycleTimeMode);
        assert_eq!(slot_text(&mut app, MenuTextSlot::TimeMode).0, "Dawn");
        click_menu_button(&mut app, MenuAction::CycleTimeMode);
        assert_eq!(slot_text(&mut app, MenuTextSlot::TimeMode).0, "Day");
        click_menu_button(&mut app, MenuAction::CycleTimeMode);
        assert_eq!(slot_text(&mut app, MenuTextSlot::TimeMode).0, "Sunset");
        click_menu_button(&mut app, MenuAction::CycleTimeMode);
        assert_eq!(slot_text(&mut app, MenuTextSlot::TimeMode).0, "Night");
        click_menu_button(&mut app, MenuAction::CycleTimeMode);
        assert_eq!(slot_text(&mut app, MenuTextSlot::TimeMode).0, "Auto");
        for _ in 0..4 {
            click_menu_button(&mut app, MenuAction::CycleTimeMode);
        }
        assert_eq!(slot_text(&mut app, MenuTextSlot::TimeMode).0, "Night");

        let final_saved = UserSettings::load_or_default(saves_dir.path());
        assert_eq!(final_saved.display_mode, DisplayMode::Windowed);
        assert_eq!(final_saved.render_scale, RenderScale::Scale100);
        assert_eq!(final_saved.anti_aliasing, AntiAliasing::Msaa4x);
        assert_eq!(
            (final_saved.window_width, final_saved.window_height),
            (1600, 900)
        );
        assert!(!final_saved.vsync);
        assert_eq!(final_saved.menu_bg_mode, MenuBgMode::EcoOff);
        assert!((final_saved.sensitivity_scale - 1.25).abs() < 1e-6);
        assert_eq!(final_saved.lod_max, 2);
        assert_eq!(final_saved.lod_quality, LodQuality::High);
        assert_eq!(final_saved.time_mode, TimeMode::Night);
    }

    #[test]
    fn save_error_ui_shows_recovery_actions_and_clears_on_resume() {
        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.init_resource::<TitleAvailable>();
        app.update();

        let slot_display = |app: &mut App, target: PauseMainSlot| -> Display {
            let world = app.world_mut();
            let mut q = world.query::<(&PauseMainSlot, &Node)>();
            q.iter(world)
                .find(|(slot, _)| **slot == target)
                .unwrap()
                .1
                .display
        };

        assert_eq!(
            slot_display(&mut app, PauseMainSlot::SaveAndTitle),
            Display::Flex
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::RetrySave),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::DiscardAndTitle),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::ErrorBanner),
            Display::None
        );

        app.world_mut().resource_mut::<PauseSaveError>().0 = Some("disk full".to_owned());
        app.update();

        assert_eq!(
            slot_display(&mut app, PauseMainSlot::SaveAndTitle),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::RetrySave),
            Display::Flex
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::DiscardAndTitle),
            Display::Flex
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::ErrorBanner),
            Display::Flex
        );

        let err_text = {
            let world = app.world_mut();
            let mut q = world.query::<(&MenuTextSlot, &Text)>();
            q.iter(world)
                .find(|(slot, _)| **slot == MenuTextSlot::SaveError)
                .map(|(_, t)| t.0.clone())
                .unwrap()
        };
        assert_eq!(err_text, "Save failed: disk full");
        assert!(err_text.is_ascii());

        click_menu_button(&mut app, MenuAction::Resume);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(app.world().resource::<PauseSaveError>().0.is_none());

        press_key_once(&mut app, KeyCode::Escape);
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::SaveAndTitle),
            Display::Flex
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::RetrySave),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::DiscardAndTitle),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::ErrorBanner),
            Display::None
        );
    }

    #[test]
    fn save_error_banner_sanitizes_non_ascii_and_control_characters() {
        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.init_resource::<TitleAvailable>();
        app.update();

        app.world_mut().resource_mut::<PauseSaveError>().0 =
            Some("保存失败: 拒绝访问\n".to_owned());
        app.update();

        let err_text = {
            let world = app.world_mut();
            let mut q = world.query::<(&MenuTextSlot, &Text)>();
            q.iter(world)
                .find(|(slot, _)| **slot == MenuTextSlot::SaveError)
                .map(|(_, t)| t.0.clone())
                .unwrap()
        };
        assert!(
            err_text.is_ascii(),
            "rendered SaveError text must be pure ASCII: {err_text:?}"
        );
        assert!(
            !err_text.chars().any(|c| c.is_ascii_control()),
            "rendered SaveError text must not contain control chars: {err_text:?}"
        );
        assert!(
            err_text.starts_with("Save failed:"),
            "rendered SaveError text must include 'Save failed:': {err_text:?}"
        );
    }

    #[test]
    fn cli_override_isolation_survives_other_ui_changes_and_persists_only_explicit_ui_edits() {
        use crate::settings::{CliOverrideFlags, SettingsPlugin, UserSettings};

        let saves_dir = TempWorldDir::prepare().expect("temp saves dir");
        let disk = UserSettings {
            display_mode: DisplayMode::Borderless,
            render_scale: RenderScale::Scale85,
            anti_aliasing: AntiAliasing::Msaa4x,
            vsync: true,
            ..UserSettings::default()
        };
        disk.save_to_dir(saves_dir.path())
            .expect("seed settings.toml");

        let effective = UserSettings {
            render_scale: RenderScale::Scale75,
            anti_aliasing: AntiAliasing::Off,
            ..disk.clone()
        };
        let cli_overrides = CliOverrideFlags {
            render_scale: true,
            anti_aliasing: true,
            ..CliOverrideFlags::default()
        };

        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.add_plugins(SettingsPlugin {
            initial: effective,
            persisted: Some(disk),
            cli_overrides,
            data_paths: crate::data_paths::LocalDataPaths::from_root(
                saves_dir.path().to_path_buf(),
            ),
        });
        app.update();

        // 1. 仅打开 Settings 不改选项：运行态使用 CLI 覆盖值（75% / Off），磁盘配置保持原值（85% / MSAA 4x）。
        click_menu_button(&mut app, MenuAction::OpenSettings);
        assert_eq!(
            app.world().resource::<RenderScalePresenter>().scale,
            RenderScale::Scale75
        );
        assert_eq!(
            app.world().resource::<RenderScalePresenter>().anti_aliasing,
            AntiAliasing::Off
        );
        let disk_after_open = UserSettings::load_or_default(saves_dir.path());
        assert_eq!(disk_after_open.render_scale, RenderScale::Scale85);
        assert_eq!(disk_after_open.anti_aliasing, AntiAliasing::Msaa4x);
        assert!(disk_after_open.vsync);

        // 2. 切换无关设置（VSync）落盘时，CLI 覆盖的 RenderScale/AA 仍保持隔离、不得覆写磁盘原值。
        click_menu_button(&mut app, MenuAction::ToggleVsync);
        let disk_after_vsync = UserSettings::load_or_default(saves_dir.path());
        assert!(!disk_after_vsync.vsync);
        assert_eq!(disk_after_vsync.render_scale, RenderScale::Scale85);
        assert_eq!(disk_after_vsync.anti_aliasing, AntiAliasing::Msaa4x);

        // 3. 在 UI 中显式点击 Render Scale（75% -> 50%）：同帧生效并落盘 50%，未碰的 AA 仍保持 MSAA 4x。
        click_menu_button(&mut app, MenuAction::CycleRenderScale);
        assert_eq!(
            app.world().resource::<RenderScalePresenter>().scale,
            RenderScale::Scale50
        );
        let reopened = UserSettings::load_or_default(saves_dir.path());
        assert_eq!(reopened.render_scale, RenderScale::Scale50);
        assert_eq!(reopened.anti_aliasing, AntiAliasing::Msaa4x);
        assert!(!reopened.vsync);
    }

    #[test]
    fn max_fps_menu_cycles_updates_framepace_same_frame_and_isolates_cli_override() {
        use bevy_framepace::{FramepaceSettings, Limiter};

        use crate::settings::{CliOverrideFlags, SettingsPlugin, UserSettings, limiter_eq};

        let saves_dir = TempWorldDir::prepare().expect("temp saves dir");
        let disk = UserSettings {
            max_fps: MaxFps::from_option(Some(90)),
            vsync: true,
            ..UserSettings::default()
        };
        disk.save_to_dir(saves_dir.path())
            .expect("seed settings.toml");

        let effective = UserSettings {
            max_fps: MaxFps::from_option(Some(120)),
            ..disk.clone()
        };
        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.insert_resource(FramepaceSettings {
            limiter: Limiter::Auto,
        });
        app.add_plugins(SettingsPlugin {
            initial: effective,
            persisted: Some(disk),
            cli_overrides: CliOverrideFlags {
                max_fps: true,
                ..CliOverrideFlags::default()
            },
            data_paths: crate::data_paths::LocalDataPaths::from_root(
                saves_dir.path().to_path_buf(),
            ),
        });
        app.update();

        click_menu_button(&mut app, MenuAction::OpenSettings);
        let max_fps_text = |app: &mut App| -> String {
            let world = app.world_mut();
            let mut q = world.query::<(&MenuTextSlot, &Text)>();
            q.iter(world)
                .find(|(slot, _)| **slot == MenuTextSlot::MaxFps)
                .map(|(_, t)| t.0.clone())
                .unwrap()
        };

        // 1. 仅打开 Settings：运行态显示 CLI 覆盖的 120 FPS 且 FramepaceSettings 同步为 120，磁盘仍保持 90。
        assert_eq!(max_fps_text(&mut app), "120 FPS");
        assert!(limiter_eq(
            &app.world().resource::<FramepaceSettings>().limiter,
            &Limiter::from_framerate(120.0)
        ));
        assert_eq!(
            UserSettings::load_or_default(saves_dir.path()).max_fps,
            MaxFps::from_option(Some(90))
        );

        // 2. 切换 VSync 不得污染磁盘 max_fps=90；随后点击 Max FPS：120 -> 165 -> Unlimited -> 60。
        click_menu_button(&mut app, MenuAction::ToggleVsync);
        assert_eq!(
            UserSettings::load_or_default(saves_dir.path()).max_fps,
            MaxFps::from_option(Some(90))
        );

        for (expected_label, expected_opt) in [
            ("165 FPS", Some(165)),
            ("Unlimited", None),
            ("60 FPS", Some(60)),
            ("90 FPS", Some(90)),
        ] {
            click_menu_button(&mut app, MenuAction::CycleMaxFps);
            let label = max_fps_text(&mut app);
            assert_eq!(label, expected_label);
            assert!(label.is_ascii());
            assert!(limiter_eq(
                &app.world().resource::<FramepaceSettings>().limiter,
                &MaxFps::from_option(expected_opt).to_framepace_limiter()
            ));
            assert_eq!(
                UserSettings::load_or_default(saves_dir.path()).max_fps,
                MaxFps::from_option(expected_opt)
            );
        }
    }
}
