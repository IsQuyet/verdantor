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
use simulation::PlayMode;
use world::LodQuality;

use crate::inventory_ui::{PlayerInventory, set_play_mode};
use crate::persist::{
    PersistExitGuard, discard_active_streamer, save_active_world, shutdown_saved_streamer,
};
use crate::player::PlayerState;
use crate::settings::{
    AntiAliasing, DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, DisplayMode, GraphicsSettingIntent,
    MaxFps, RenderScale, SettingsState, TimeMode, apply_display_mode_toggle,
    current_monitor_physical_size, display_mode_from_window, format_render_scale_label,
};
use renderer::camera::{
    CameraState, ClientStep, DEFAULT_LOOK_SENSITIVITY, FlyCamera, RenderScalePresenter, ViewConfig,
    apply_cursor_lock,
};
use renderer::day_night::TimeOfDay;
use renderer::world_sync::StreamerHost;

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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ButtonTone {
    Normal,
    Accent,
    Danger,
}

#[derive(Resource, Default)]
pub(crate) struct TitleAvailable;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SaveExitTarget {
    Title,
    Quit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PauseSaveFailure {
    pub(crate) target: SaveExitTarget,
    pub(crate) message: String,
}

#[derive(Resource, Default, Debug, Clone)]
pub(crate) struct PauseSaveError(pub(crate) Option<PauseSaveFailure>);

impl PauseSaveError {
    #[inline]
    pub(crate) fn target(&self) -> Option<SaveExitTarget> {
        self.0.as_ref().map(|err| err.target)
    }

    #[inline]
    pub(crate) fn set(&mut self, target: SaveExitTarget, message: String) {
        self.0 = Some(PauseSaveFailure { target, message });
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.0 = None;
    }
}

#[derive(Message, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnloadToTitle {
    CompleteSavedReturn,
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
pub(crate) const fn interactive_focused_update_mode(mode: GameMode) -> UpdateMode {
    match mode {
        GameMode::Playing => UpdateMode::Continuous,
        GameMode::Title => UpdateMode::Reactive {
            wait: ECO_PAUSE_FRAME_INTERVAL,
            react_to_device_events: false,
            react_to_user_events: true,
            react_to_window_events: true,
        },
        GameMode::Paused => UpdateMode::Reactive {
            wait: LIVE_PAUSE_FRAME_INTERVAL,
            react_to_device_events: false,
            react_to_user_events: true,
            react_to_window_events: true,
        },
    }
}

#[inline]
pub(crate) const fn interactive_unfocused_for(mode: GameMode) -> UpdateMode {
    let wait = match mode {
        GameMode::Title => ECO_PAUSE_FRAME_INTERVAL,
        GameMode::Playing | GameMode::Paused => LIVE_PAUSE_FRAME_INTERVAL,
    };
    UpdateMode::Reactive {
        wait,
        react_to_device_events: false,
        react_to_user_events: true,
        react_to_window_events: false,
    }
}

#[inline]
pub(crate) const fn interactive_winit_settings(mode: GameMode) -> WinitSettings {
    WinitSettings {
        focused_mode: interactive_focused_update_mode(mode),
        unfocused_mode: interactive_unfocused_for(mode),
    }
}

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MenuAction {
    Resume,
    OpenSettings,
    SaveAndTitle,
    RetrySave,
    DiscardAndTitle,
    DiscardAndQuit,
    SaveAndQuit,
    TogglePlayMode,
    ToggleDisplayMode,
    CycleRenderScale,
    CycleAntiAliasing,
    ToggleVsync,
    CycleMaxFps,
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
    DiscardAndQuit,
    SaveAndQuit,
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
pub(crate) enum MenuTextSlot {
    Title,
    Subtitle,
    SaveError,
    PlayMode,
    DisplayMode,
    RenderScale,
    AntiAliasing,
    Vsync,
    MaxFps,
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
                    spawn_hidden_action_button(
                        main_page,
                        "Discard & Quit",
                        MenuAction::DiscardAndQuit,
                        QUIT_BG,
                        QUIT_BORDER,
                        PauseMainSlot::DiscardAndQuit,
                    );
                    spawn_action_button(
                        main_page,
                        "Save & Quit",
                        MenuAction::SaveAndQuit,
                        QUIT_BG,
                        QUIT_BORDER,
                        (),
                    )
                    .insert(PauseMainSlot::SaveAndQuit);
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
    save_error_target: Option<SaveExitTarget>,
    action: MenuAction,
) -> bool {
    let has_save_error = save_error_target.is_some();
    match page {
        UiPage::PauseMain => match action {
            MenuAction::SaveAndTitle => can_return_title && !has_save_error,
            MenuAction::SaveAndQuit => !has_save_error,
            MenuAction::RetrySave => match save_error_target {
                Some(SaveExitTarget::Title) => can_return_title,
                Some(SaveExitTarget::Quit) => true,
                None => false,
            },
            MenuAction::DiscardAndTitle => {
                can_return_title && matches!(save_error_target, Some(SaveExitTarget::Title))
            }
            MenuAction::DiscardAndQuit => {
                matches!(save_error_target, Some(SaveExitTarget::Quit))
            }
            MenuAction::Resume | MenuAction::OpenSettings => true,
            MenuAction::TogglePlayMode
            | MenuAction::ToggleDisplayMode
            | MenuAction::CycleRenderScale
            | MenuAction::CycleAntiAliasing
            | MenuAction::ToggleVsync
            | MenuAction::CycleMaxFps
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
            | MenuAction::DiscardAndQuit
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
    mut time_of_day: Option<ResMut<TimeOfDay>>,
) {
    if !cam_state.interactive {
        return;
    }
    sync_winit_update_mode(&menu, &mut winit_settings);
    if let Some(tod) = time_of_day.as_deref_mut() {
        let paused = !menu.is_playing();
        if tod.paused != paused {
            tod.paused = paused;
        }
    }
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
    persist_guard: Option<ResMut<'w, PersistExitGuard>>,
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
    mut streamer_host: NonSendMut<StreamerHost>,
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
    let save_error_target = save_error.target();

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
                        save_error_target,
                        btn.0,
                    ) && rel_cursor.cursor_over
                })
                .map(|(btn, _)| btn.0);
            if let Some(action) = triggered {
                menu.nav.consume_click();
                apply_menu_action(
                    action,
                    &mut menu,
                    &mut save_error,
                    &mut cam_state,
                    &mut view_config,
                    &mut targets,
                    &mut streamer_host,
                    &mut unload_to_title,
                    &mut exit,
                    left_held,
                );
            }
        }
    }

    if menu.is_playing() && save_error.0.is_some() {
        save_error.clear();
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
    mut time_of_day: Option<ResMut<TimeOfDay>>,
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
    if let Some(tod) = time_of_day.as_deref_mut() {
        let paused = !menu.is_playing();
        if tod.paused != paused {
            tod.paused = paused;
        }
    }

    let should_lock = menu.mode == GameMode::Playing && !menu.window_unfocused;
    cam_state.cursor_locked = should_lock;
    let has_active_world = streamer_host.streamer.is_some();
    let can_return_title = title_available.is_some() && has_active_world;
    let save_failure = save_error.as_deref().and_then(|e| e.0.as_ref());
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
            save_failure,
            route_changed,
            &mut nodes,
            &mut texts,
        );
    }
}

fn sync_winit_update_mode(menu: &PauseMenuState, winit_settings: &mut WinitSettings) {
    let target_focused = interactive_focused_update_mode(menu.mode);
    let target_unfocused = interactive_unfocused_for(menu.mode);
    if winit_settings.focused_mode != target_focused {
        winit_settings.focused_mode = target_focused;
    }
    if winit_settings.unfocused_mode != target_unfocused {
        winit_settings.unfocused_mode = target_unfocused;
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "统一执行两段式安全存盘门禁：Phase 1 原子落盘，仅成功后按目标去向执行 Phase 2 卸载或退出"
)]
fn execute_two_phase_save_gate(
    target: SaveExitTarget,
    menu: &mut PauseMenuState,
    save_error: &mut PauseSaveError,
    cam_state: &CameraState,
    targets: &mut MenuActionTargets,
    streamer_host: &mut StreamerHost,
    unload_to_title: &mut MessageWriter<UnloadToTitle>,
    exit: &mut MessageWriter<AppExit>,
    left_held: bool,
) {
    // Phase 1 (Non-destructive atomic save): keep streamer and world state intact on failure.
    if let Some(streamer) = streamer_host.streamer.as_mut() {
        let default_player = PlayerState::default();
        let player = targets.player.as_deref().unwrap_or(&default_player);
        let fly_cam = targets.fly_cam.single().ok();
        let profile = targets.inventory.as_deref().map(|inv| &inv.profile);
        if let Err(err) = save_active_world(streamer, cam_state, player, fly_cam, profile) {
            save_error.set(target, err);
            menu.nav.mark_transition(left_held);
            return;
        }
    }

    // Phase 2 (Teardown & Transition): only runs after Phase 1 fully succeeds.
    save_error.clear();
    menu.nav.mark_transition(left_held);
    match target {
        SaveExitTarget::Title => {
            unload_to_title.write(UnloadToTitle::CompleteSavedReturn);
        }
        SaveExitTarget::Quit => {
            if let Some(err) =
                shutdown_saved_streamer(streamer_host, targets.persist_guard.as_deref_mut())
            {
                eprintln!("verdantor: {err}");
            }
            exit.write(AppExit::Success);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "菜单动作统一分发至状态路由、窗口参数、游玩模式与世界生命周期消息"
)]
fn apply_menu_action(
    action: MenuAction,
    menu: &mut PauseMenuState,
    save_error: &mut PauseSaveError,
    cam_state: &mut CameraState,
    view_config: &mut ViewConfig,
    targets: &mut MenuActionTargets,
    streamer_host: &mut StreamerHost,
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
        (Some(UiPage::PauseMain), MenuAction::SaveAndTitle) => {
            execute_two_phase_save_gate(
                SaveExitTarget::Title,
                menu,
                save_error,
                cam_state,
                targets,
                streamer_host,
                unload_to_title,
                exit,
                left_held,
            );
        }
        (Some(UiPage::PauseMain), MenuAction::SaveAndQuit) => {
            execute_two_phase_save_gate(
                SaveExitTarget::Quit,
                menu,
                save_error,
                cam_state,
                targets,
                streamer_host,
                unload_to_title,
                exit,
                left_held,
            );
        }
        (Some(UiPage::PauseMain), MenuAction::RetrySave) => {
            if let Some(target) = save_error.target() {
                execute_two_phase_save_gate(
                    target,
                    menu,
                    save_error,
                    cam_state,
                    targets,
                    streamer_host,
                    unload_to_title,
                    exit,
                    left_held,
                );
            }
        }
        (Some(UiPage::PauseMain), MenuAction::DiscardAndTitle) => {
            save_error.clear();
            menu.nav.mark_transition(left_held);
            unload_to_title.write(UnloadToTitle::DiscardAndReturn);
        }
        (Some(UiPage::PauseMain), MenuAction::DiscardAndQuit) => {
            save_error.clear();
            discard_active_streamer(streamer_host, targets.persist_guard.as_deref_mut());
            menu.nav.mark_transition(left_held);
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
        (Some(UiPage::Settings), MenuAction::SensitivityDown) => {
            persist_non_display_setting = step_sensitivity(menu, cam_state, -1.0);
        }
        (Some(UiPage::Settings), MenuAction::SensitivityUp) => {
            persist_non_display_setting = step_sensitivity(menu, cam_state, 1.0);
        }
        (Some(UiPage::Settings), MenuAction::ViewDistance(lod)) => {
            let target_lod = lod.clamp(1, world::MAX_LOD_LEVEL);
            if view_config.lod_max != target_lod {
                view_config.lod_max = target_lod;
                if let Some(state) = targets.settings.as_deref_mut() {
                    state.clear_lod_max_cli_override();
                }
                persist_non_display_setting = true;
            }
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

fn step_sensitivity(menu: &mut PauseMenuState, cam_state: &mut CameraState, dir: f32) -> bool {
    let prev = menu.sensitivity_scale;
    let next = (prev + dir * PauseMenuState::SENSITIVITY_STEP).clamp(
        PauseMenuState::MIN_SENSITIVITY_SCALE,
        PauseMenuState::MAX_SENSITIVITY_SCALE,
    );
    if (next - prev).abs() <= f32::EPSILON {
        return false;
    }
    menu.sensitivity_scale = next;
    cam_state.look_sensitivity = DEFAULT_LOOK_SENSITIVITY * next;
    true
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
    save_error: Option<&PauseSaveFailure>,
    route_changed: bool,
    nodes: &mut MenuNodes,
    texts: &mut Query<(&MenuTextSlot, &mut Text, &mut TextColor)>,
) {
    let active_page = menu.active_page();
    let show_overlay = matches!(active_page, Some(UiPage::PauseMain | UiPage::Settings));
    let is_pause_main = active_page == Some(UiPage::PauseMain);
    let save_error_target = save_error.map(|e| e.target);
    if let Ok((mut node, mut vis)) = nodes.overlay.single_mut() {
        set_flex_vis(&mut node, &mut vis, show_overlay);
    }

    for (slot, mut node, mut vis) in &mut nodes.main_slots {
        let active = is_pause_main
            && match *slot {
                PauseMainSlot::SaveAndTitle => menu_action_visible(
                    UiPage::PauseMain,
                    can_return_title,
                    has_active_world,
                    save_error_target,
                    MenuAction::SaveAndTitle,
                ),
                PauseMainSlot::RetrySave => menu_action_visible(
                    UiPage::PauseMain,
                    can_return_title,
                    has_active_world,
                    save_error_target,
                    MenuAction::RetrySave,
                ),
                PauseMainSlot::DiscardAndTitle => menu_action_visible(
                    UiPage::PauseMain,
                    can_return_title,
                    has_active_world,
                    save_error_target,
                    MenuAction::DiscardAndTitle,
                ),
                PauseMainSlot::DiscardAndQuit => menu_action_visible(
                    UiPage::PauseMain,
                    can_return_title,
                    has_active_world,
                    save_error_target,
                    MenuAction::DiscardAndQuit,
                ),
                PauseMainSlot::SaveAndQuit => menu_action_visible(
                    UiPage::PauseMain,
                    can_return_title,
                    has_active_world,
                    save_error_target,
                    MenuAction::SaveAndQuit,
                ),
                PauseMainSlot::ErrorBanner => save_error_target.is_some(),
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
            menu_action_visible(
                p,
                can_return_title,
                has_active_world,
                save_error_target,
                btn.0,
            )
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
            MenuAction::SaveAndQuit | MenuAction::DiscardAndTitle | MenuAction::DiscardAndQuit => {
                ButtonTone::Danger
            }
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
                    let clean = sanitize_ascii_ui(&err.message);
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
    use storage::WorldStorage;
    use world::{ContentRegistry, TerrainConfig, TerrainGenerator, WorldStreamer};

    use super::*;
    use crate::editing::{CrosshairRoot, EditState, EditingPlugin};
    use crate::hud::HudPlugin;
    use crate::persist::{
        PersistExitPlugin, TempWorldDir, create_world_storage, open_world_storage,
    };
    use crate::player::{MoveMode, PlayerPlugin, PlayerState};
    use renderer::camera::{CameraPlugin, FlyCamera, RenderScaleCompositeCamera};
    use renderer::material::{SharedTerrainMaterial, TerrainMaterial};
    use renderer::world_sync::{
        RenderTelemetry, SharedRenderTelemetry, StreamerHost, WorldSyncState,
    };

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
            .insert_resource(renderer::arena::SharedTerrainArena::default())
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
            assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
            assert!(app.world().resource::<PersistExitGuard>().is_flushed());
            assert!(app.world().resource::<PauseSaveError>().0.is_none());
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

    fn assert_single_active_ui_camera(
        app: &mut App,
        expect_fly_active: bool,
        expect_composite_active: bool,
    ) -> Entity {
        let world = app.world_mut();
        let mut fly_q = world.query_filtered::<(Entity, &Camera, Has<IsDefaultUiCamera>), (
            With<FlyCamera>,
            Without<RenderScaleCompositeCamera>,
        )>();
        let (fly_entity, fly_active, fly_default) = {
            let (e, cam, d) = fly_q.single(world).unwrap();
            (e, cam.is_active, d)
        };

        let mut composite_q = world.query_filtered::<(Entity, &Camera, Has<IsDefaultUiCamera>), (
            With<RenderScaleCompositeCamera>,
            Without<FlyCamera>,
        )>();
        let (composite_entity, composite_active, composite_default) = {
            let (e, cam, d) = composite_q.single(world).unwrap();
            (e, cam.is_active, d)
        };

        assert_eq!(fly_active, expect_fly_active);
        assert_eq!(fly_default, !expect_composite_active);
        assert_eq!(composite_active, expect_composite_active);
        assert_eq!(composite_default, expect_composite_active);

        let default_count = world
            .query_filtered::<Entity, (With<Camera>, With<IsDefaultUiCamera>)>()
            .iter(world)
            .count();
        assert_eq!(default_count, 1, "始终只能有唯一一个 IsDefaultUiCamera");

        let expected_cam = if expect_composite_active {
            composite_entity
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
    fn menu_camera_winit_and_ui_target_switch_across_playing_and_paused() {
        let (mut app, window_entity) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.insert_resource(SharedRenderTelemetry(Arc::new(RenderTelemetry::default())));
        app.add_plugins(HudPlugin { enabled: true });
        attach_ui_target_propagation(&mut app);
        app.update();

        // 1. 100% 缩放下 Paused 始终保持单 FlyCamera 正常渲染并承载唯一 UI 目标，focused/unfocused 均为 33ms 响应式。
        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Paused);
            let winit = app.world().resource::<WinitSettings>();
            assert_eq!(
                winit.focused_mode,
                interactive_focused_update_mode(GameMode::Paused)
            );
            assert_eq!(
                winit.unfocused_mode,
                interactive_unfocused_for(GameMode::Paused)
            );
        }
        assert_single_active_ui_camera(&mut app, true, false);
        assert!(
            app.world()
                .resource::<RenderScalePresenter>()
                .offscreen
                .is_none()
        );

        // 2. Resume 进入 Playing：保持 FlyCamera 单相机直连，focused 切至 Continuous。
        click_menu_button(&mut app, MenuAction::Resume);
        {
            let menu = app.world().resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Playing);
            let winit = app.world().resource::<WinitSettings>();
            assert_eq!(winit.focused_mode, UpdateMode::Continuous);
            assert_eq!(
                winit.unfocused_mode,
                interactive_unfocused_for(GameMode::Playing)
            );
        }
        assert_single_active_ui_camera(&mut app, true, false);

        // 3. Playing 按 Esc 暂停：保持 FlyCamera 单相机直连，focused 切回 33ms 响应式。
        press_key_once(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Paused
        );
        assert_eq!(
            app.world().resource::<WinitSettings>().focused_mode,
            interactive_focused_update_mode(GameMode::Paused)
        );
        assert_single_active_ui_camera(&mut app, true, false);

        // 4. 失焦时保持 unfocused 33ms (react_to_window_events = false)。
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
            interactive_unfocused_for(GameMode::Paused)
        );

        // 5. Title 模式保持 100ms 响应式。
        let title = interactive_winit_settings(GameMode::Title);
        assert_eq!(
            title.focused_mode,
            UpdateMode::Reactive {
                wait: Duration::from_millis(100),
                react_to_device_events: false,
                react_to_user_events: true,
                react_to_window_events: true,
            }
        );
        assert_eq!(
            title.unfocused_mode,
            UpdateMode::Reactive {
                wait: Duration::from_millis(100),
                react_to_device_events: false,
                react_to_user_events: true,
                react_to_window_events: false,
            }
        );
    }

    #[test]
    fn menu_syncs_time_of_day_pause_across_title_paused_and_playing() {
        use renderer::day_night::advance_time_of_day;

        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.init_resource::<Time<()>>()
            .add_systems(Update, advance_time_of_day.after(ClientStep::Menu));
        app.update();

        let initial_phase = app.world().resource::<TimeOfDay>().phase;
        assert!(app.world().resource::<TimeOfDay>().paused);

        // Paused 与 Title 均应冻结昼夜流逝。
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs(30));
        app.update();
        assert!(app.world().resource::<TimeOfDay>().paused);
        assert!((app.world().resource::<TimeOfDay>().phase - initial_phase).abs() < 1e-6);

        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Title;
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs(30));
        app.update();
        assert!(app.world().resource::<TimeOfDay>().paused);
        assert!((app.world().resource::<TimeOfDay>().phase - initial_phase).abs() < 1e-6);

        // Resume 进入 Playing：解除暂停并推进昼夜相位。
        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Paused;
        app.world_mut().resource_mut::<PauseMenuState>().page = UiPage::PauseMain;
        app.update();
        click_menu_button(&mut app, MenuAction::Resume);
        app.world_mut()
            .resource_mut::<Time<()>>()
            .advance_by(Duration::from_secs(30));
        app.update();
        assert!(!app.world().resource::<TimeOfDay>().paused);
        assert!(app.world().resource::<TimeOfDay>().phase > initial_phase);
    }

    #[test]
    fn scaled_render_pipeline_ui_camera_uniqueness_across_all_modes() {
        use bevy::camera::RenderTarget;
        use bevy::window::WindowRef;

        use renderer::camera::RenderScaleViewportNode;

        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.insert_resource(SharedRenderTelemetry(Arc::new(RenderTelemetry::default())));
        app.insert_resource(RenderScalePresenter::new(RenderScale::Scale75));
        app.add_plugins(HudPlugin { enabled: true });
        attach_ui_target_propagation(&mut app);
        app.update();

        let assert_scaled_state = |app: &mut App, expected_3d: (u32, u32)| {
            let world = app.world_mut();
            let mut fly_q = world.query_filtered::<(Entity, &Camera, &RenderTarget, Has<IsDefaultUiCamera>), (
                    With<FlyCamera>,
                    Without<RenderScaleCompositeCamera>,
                )>();
            let (fly_active, fly_is_img, fly_default) = {
                let (_, cam, target, d) = fly_q.single(world).unwrap();
                (cam.is_active, target.as_image().cloned(), d)
            };

            let mut composite_q = world.query_filtered::<(Entity, &Camera, Has<IsDefaultUiCamera>), (
                    With<RenderScaleCompositeCamera>,
                    Without<FlyCamera>,
                )>();
            let (composite_entity, composite_active, composite_default) = {
                let (e, cam, d) = composite_q.single(world).unwrap();
                (e, cam.is_active, d)
            };

            assert!(fly_active);
            assert!(!fly_default);
            assert!(composite_active);
            assert!(composite_default);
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

            let handle = fly_is_img.expect("scaled 3D must target offscreen image");
            assert_eq!(vp_img, handle);
            assert_eq!(vp_display, Display::Flex);
            assert_eq!(vp_vis, Visibility::Visible);
            let img = world.resource::<Assets<Image>>().get(&handle).unwrap();
            assert_eq!((img.width(), img.height()), expected_3d);

            let overlay_cam = world
                .query_filtered::<&ComputedUiTargetCamera, With<PauseMenuOverlay>>()
                .single(world)
                .unwrap()
                .get();
            assert_eq!(overlay_cam, Some(composite_entity));
        };

        // 1. Paused @ 75% (1280x720 -> 960x540)：持续渲染至离屏纹理，由 RenderScaleCompositeCamera 承载 UI。
        assert_scaled_state(&mut app, (960, 540));

        // 2. Playing @ 75%
        click_menu_button(&mut app, MenuAction::Resume);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert_scaled_state(&mut app, (960, 540));

        // 3. Title @ 75%
        app.world_mut().resource_mut::<PauseMenuState>().mode = GameMode::Title;
        app.update();
        assert_scaled_state(&mut app, (960, 540));

        // 4. 切回 100% Playing -> 恢复 RenderTarget::Window(Primary) 并释放离屏纹理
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
            needs_backup_before_save: false,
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
                .query_filtered::<&bevy::render::view::Msaa, With<RenderScaleCompositeCamera>>()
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
            slot_display(&mut app, PauseMainSlot::SaveAndQuit),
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
            slot_display(&mut app, PauseMainSlot::DiscardAndQuit),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::ErrorBanner),
            Display::None
        );

        app.world_mut()
            .resource_mut::<PauseSaveError>()
            .set(SaveExitTarget::Title, "disk full".to_owned());
        app.update();

        assert_eq!(
            slot_display(&mut app, PauseMainSlot::SaveAndTitle),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::SaveAndQuit),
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
            slot_display(&mut app, PauseMainSlot::DiscardAndQuit),
            Display::None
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
            slot_display(&mut app, PauseMainSlot::SaveAndQuit),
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
            slot_display(&mut app, PauseMainSlot::DiscardAndQuit),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::ErrorBanner),
            Display::None
        );

        app.world_mut()
            .resource_mut::<PauseSaveError>()
            .set(SaveExitTarget::Quit, "read-only disk".to_owned());
        app.update();

        assert_eq!(
            slot_display(&mut app, PauseMainSlot::SaveAndTitle),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::SaveAndQuit),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::RetrySave),
            Display::Flex
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::DiscardAndTitle),
            Display::None
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::DiscardAndQuit),
            Display::Flex
        );
        assert_eq!(
            slot_display(&mut app, PauseMainSlot::ErrorBanner),
            Display::Flex
        );
    }

    #[test]
    fn save_error_banner_sanitizes_non_ascii_and_control_characters() {
        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.init_resource::<TitleAvailable>();
        app.update();

        app.world_mut()
            .resource_mut::<PauseSaveError>()
            .set(SaveExitTarget::Title, "保存失败: 拒绝访问\n".to_owned());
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
            needs_backup_before_save: false,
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
            needs_backup_before_save: false,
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
                &crate::settings::max_fps_to_framepace_limiter(MaxFps::from_option(expected_opt))
            ));
            assert_eq!(
                UserSettings::load_or_default(saves_dir.path()).max_fps,
                MaxFps::from_option(expected_opt)
            );
        }
    }

    #[test]
    fn save_and_quit_failure_without_title_plugin_recovers_on_retry_and_supports_discard() {
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();

        // Part A: without TitlePlugin (TitleAvailable absent), failure blocks exit and Retry Save succeeds.
        let retry_dir = TempWorldDir::prepare().expect("temp dir");
        {
            let (storage, _, _) =
                create_world_storage(retry_dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, Some(storage));
            assert!(app.world().get_resource::<TitleAvailable>().is_none());

            let orig_y = {
                let world = app.world_mut();
                world.resource_mut::<CameraState>().yaw = 0.88;
                world.resource_mut::<PlayerState>().mode = MoveMode::Walk;
                let mut host = world.non_send_mut::<StreamerHost>();
                assert_eq!(
                    host.streamer
                        .as_mut()
                        .unwrap()
                        .edit_block([2, 20, 2], brick)
                        .modified_voxels,
                    1
                );
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                let mut tf = cam_q.single_mut(world).unwrap();
                let y = tf.translation.y;
                tf.translation.y = f32::NAN;
                y
            };

            click_menu_button(&mut app, MenuAction::SaveAndQuit);
            assert!(app.should_exit().is_none());
            assert!(app.world().non_send::<StreamerHost>().streamer.is_some());
            assert!(!app.world().resource::<PersistExitGuard>().is_flushed());
            assert_eq!(
                app.world().resource::<PauseSaveError>().target(),
                Some(SaveExitTarget::Quit)
            );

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
                Display::None
            );
            assert_eq!(
                slot_display(&mut app, PauseMainSlot::SaveAndQuit),
                Display::None
            );
            assert_eq!(
                slot_display(&mut app, PauseMainSlot::DiscardAndTitle),
                Display::None
            );
            assert_eq!(
                slot_display(&mut app, PauseMainSlot::RetrySave),
                Display::Flex
            );
            assert_eq!(
                slot_display(&mut app, PauseMainSlot::DiscardAndQuit),
                Display::Flex
            );
            assert_eq!(
                slot_display(&mut app, PauseMainSlot::ErrorBanner),
                Display::Flex
            );

            {
                let world = app.world_mut();
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                cam_q.single_mut(world).unwrap().translation.y = orig_y;
            }
            click_menu_button(&mut app, MenuAction::RetrySave);
            assert_eq!(app.should_exit(), Some(AppExit::Success));
            assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
            assert!(app.world().resource::<PersistExitGuard>().is_flushed());
            assert!(app.world().resource::<PauseSaveError>().0.is_none());
        }
        let (reopened, meta, _) = open_world_storage(retry_dir.path(), base_reg).expect("reopen");
        assert_eq!(meta.player_yaw_pitch[0], 0.88);
        assert!(meta.walk_mode);
        assert_eq!(reopened.stats().saved_chunks, 1);
        reopened.flush_and_shutdown().expect("shutdown");

        // Part B: without TitlePlugin, Discard & Quit exits without writing unsaved changes.
        let discard_dir = TempWorldDir::prepare().expect("temp dir");
        {
            let (storage, _, _) =
                create_world_storage(discard_dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, Some(storage));

            {
                let world = app.world_mut();
                world.resource_mut::<CameraState>().yaw = 1.44;
                let mut host = world.non_send_mut::<StreamerHost>();
                assert_eq!(
                    host.streamer
                        .as_mut()
                        .unwrap()
                        .edit_block([2, 20, 2], brick)
                        .modified_voxels,
                    1
                );
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                cam_q.single_mut(world).unwrap().translation.y = f32::NAN;
            }

            click_menu_button(&mut app, MenuAction::SaveAndQuit);
            assert!(app.should_exit().is_none());
            assert_eq!(
                app.world().resource::<PauseSaveError>().target(),
                Some(SaveExitTarget::Quit)
            );

            click_menu_button(&mut app, MenuAction::DiscardAndQuit);
            assert_eq!(app.should_exit(), Some(AppExit::Success));
            assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
            assert!(app.world().resource::<PersistExitGuard>().is_flushed());
            assert!(app.world().resource::<PauseSaveError>().0.is_none());
        }
        let (reopened_discard, meta_discard, _) =
            open_world_storage(discard_dir.path(), base_reg).expect("reopen");
        assert!((meta_discard.player_yaw_pitch[0] - CameraState::DEFAULT_YAW).abs() < 1e-6);
        assert_eq!(reopened_discard.stats().saved_chunks, 0);
        reopened_discard.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn window_close_on_app_exit_preserves_best_effort_save_including_after_save_failure() {
        let temp_dir = TempWorldDir::prepare().expect("temp dir");
        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();
        {
            let (storage, _, _) =
                create_world_storage(temp_dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, Some(storage));

            let orig_y = {
                let world = app.world_mut();
                world.resource_mut::<CameraState>().yaw = 0.55;
                let mut host = world.non_send_mut::<StreamerHost>();
                assert_eq!(
                    host.streamer
                        .as_mut()
                        .unwrap()
                        .edit_block([2, 20, 2], brick)
                        .modified_voxels,
                    1
                );
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                let mut tf = cam_q.single_mut(world).unwrap();
                let y = tf.translation.y;
                tf.translation.y = f32::NAN;
                y
            };

            // Save & Quit fails Phase 1 -> PersistExitGuard stays unflushed and streamer intact.
            click_menu_button(&mut app, MenuAction::SaveAndQuit);
            assert!(!app.world().resource::<PersistExitGuard>().is_flushed());
            assert!(app.world().non_send::<StreamerHost>().streamer.is_some());

            // Restore valid state and simulate OS window close button (AppExit::Success -> OnAppExitSystems).
            {
                let world = app.world_mut();
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                cam_q.single_mut(world).unwrap().translation.y = orig_y;
            }
            app.world_mut().write_message(AppExit::Success);
            app.update();

            assert!(app.world().resource::<PersistExitGuard>().is_flushed());
            assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        }

        let (reopened, meta, _) = open_world_storage(temp_dir.path(), base_reg).expect("reopen");
        assert!((meta.player_yaw_pitch[0] - 0.55).abs() < 1e-6);
        assert_eq!(reopened.stats().saved_chunks, 1);
        reopened.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn pending_save_error_blocks_autosave_across_timer_and_dirty_threshold_until_discard_or_resume()
    {
        use crate::persist::{AUTOSAVE_DIRTY_THRESHOLD, AUTOSAVE_INTERVAL_SECS};

        let base_reg = ContentRegistry::builtin_core();
        let brick = base_reg.block_id_by_name("core:brick").unwrap();

        // Part A: transient failure recovered while PauseSaveError is active must NOT autosave
        // across >30s timer or >=128 dirty chunks, and Discard & Quit leaves disk untouched.
        let discard_dir = TempWorldDir::prepare().expect("temp discard dir");
        {
            let (storage, _, bound) =
                create_world_storage(discard_dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            let (mut app, _) =
                setup_interactive_test_app(PresentMode::AutoVsync, Some(Arc::clone(&storage)));

            let orig_y = {
                let world = app.world_mut();
                world.resource_mut::<CameraState>().yaw = 1.23;
                let mut inv = world.resource_mut::<PlayerInventory>();
                assert_eq!(inv.profile.inventory.add_item("core:brick", 5, &bound), 0);
                let mut host = world.non_send_mut::<StreamerHost>();
                assert_eq!(
                    host.streamer
                        .as_mut()
                        .unwrap()
                        .edit_block([2, 20, 2], brick)
                        .modified_voxels,
                    1
                );
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                let mut tf = cam_q.single_mut(world).unwrap();
                let y = tf.translation.y;
                tf.translation.y = f32::NAN;
                y
            };

            click_menu_button(&mut app, MenuAction::SaveAndQuit);
            assert_eq!(
                app.world().resource::<PauseSaveError>().target(),
                Some(SaveExitTarget::Quit)
            );
            assert!(app.should_exit().is_none());

            // Recover from transient failure while paused on PauseSaveError, then cross both
            // the 30s autosave interval and >=128 dirty-chunk threshold across multiple updates.
            {
                let world = app.world_mut();
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                cam_q.single_mut(world).unwrap().translation.y = orig_y;
                let mut host = world.non_send_mut::<StreamerHost>();
                let streamer = host.streamer.as_mut().unwrap();
                for idx in 0..AUTOSAVE_DIRTY_THRESHOLD {
                    let x = (idx as i64) * 32 + 1;
                    assert_eq!(streamer.edit_block([x, 200, 1], brick).modified_voxels, 1);
                }
                assert!(streamer.pending_dirty_chunks() >= AUTOSAVE_DIRTY_THRESHOLD);
            }

            for _ in 0..4 {
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(Duration::from_secs_f32(AUTOSAVE_INTERVAL_SECS / 3.0 + 1.0));
                app.update();
                assert!(
                    !app.world()
                        .resource::<PersistExitGuard>()
                        .has_pending_autosave(),
                    "autosave must not submit while PauseSaveError is pending"
                );
                assert_eq!(
                    app.world()
                        .non_send::<StreamerHost>()
                        .streamer
                        .as_ref()
                        .unwrap()
                        .last_checkpoint_outcome()
                        .0,
                    0
                );
                assert!(!storage.has_in_flight_checkpoint());
                assert_eq!(storage.saved_chunk_count(), 0);
            }

            click_menu_button(&mut app, MenuAction::DiscardAndQuit);
            assert_eq!(app.should_exit(), Some(AppExit::Success));
            assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
            assert!(app.world().resource::<PersistExitGuard>().is_flushed());
        }
        let (reopened_discard, meta_discard, bound_discard) =
            open_world_storage(discard_dir.path(), base_reg).expect("reopen discard");
        assert!((meta_discard.player_yaw_pitch[0] - CameraState::DEFAULT_YAW).abs() < 1e-6);
        assert_eq!(reopened_discard.saved_chunk_count(), 0);
        assert!(
            crate::persist::persisted_to_profile(
                reopened_discard.load_player_state().unwrap().as_ref(),
                &bound_discard
            )
            .unwrap()
            .inventory
            .instances()
            .is_empty()
        );
        reopened_discard.flush_and_shutdown().expect("shutdown");

        // Part B: Resume clears PauseSaveError and restores normal autosave & Save & Quit.
        let resume_dir = TempWorldDir::prepare().expect("temp resume dir");
        {
            let (storage, _, bound) =
                create_world_storage(resume_dir.path(), TerrainConfig::default().seed, base_reg)
                    .expect("create");
            let (mut app, _) =
                setup_interactive_test_app(PresentMode::AutoVsync, Some(Arc::clone(&storage)));

            let orig_y = {
                let world = app.world_mut();
                world.resource_mut::<CameraState>().yaw = 0.61;
                let mut inv = world.resource_mut::<PlayerInventory>();
                assert_eq!(inv.profile.inventory.add_item("core:brick", 3, &bound), 0);
                let mut host = world.non_send_mut::<StreamerHost>();
                assert_eq!(
                    host.streamer
                        .as_mut()
                        .unwrap()
                        .edit_block([2, 20, 2], brick)
                        .modified_voxels,
                    1
                );
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                let mut tf = cam_q.single_mut(world).unwrap();
                let y = tf.translation.y;
                tf.translation.y = f32::NAN;
                y
            };

            click_menu_button(&mut app, MenuAction::SaveAndQuit);
            assert!(app.world().resource::<PauseSaveError>().0.is_some());

            // Recover pose and advance >30s while still paused on PauseSaveError -> still blocked.
            {
                let world = app.world_mut();
                let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
                cam_q.single_mut(world).unwrap().translation.y = orig_y;
            }
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_secs_f32(AUTOSAVE_INTERVAL_SECS + 1.0));
            app.update();
            assert_eq!(
                app.world()
                    .non_send::<StreamerHost>()
                    .streamer
                    .as_ref()
                    .unwrap()
                    .last_checkpoint_outcome()
                    .0,
                0
            );
            assert!(!storage.has_in_flight_checkpoint());

            // Resume clears PauseSaveError; next autosave interval submits and persists cleanly.
            click_menu_button(&mut app, MenuAction::Resume);
            assert!(app.world().resource::<PauseSaveError>().0.is_none());

            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_secs_f32(AUTOSAVE_INTERVAL_SECS + 0.1));
            app.update();
            assert!(
                app.world()
                    .resource::<PersistExitGuard>()
                    .has_pending_autosave()
                    || app
                        .world()
                        .non_send::<StreamerHost>()
                        .streamer
                        .as_ref()
                        .unwrap()
                        .last_checkpoint_outcome()
                        .0
                        >= 1
            );

            while app
                .world()
                .resource::<PersistExitGuard>()
                .has_pending_autosave()
            {
                std::thread::yield_now();
                app.world_mut()
                    .resource_mut::<Time>()
                    .advance_by(Duration::from_secs_f32(0.05));
                app.update();
            }
            assert!(
                app.world()
                    .non_send::<StreamerHost>()
                    .streamer
                    .as_ref()
                    .unwrap()
                    .last_checkpoint_outcome()
                    .0
                    >= 1
            );
            assert_eq!(storage.saved_chunk_count(), 1);

            press_key_once(&mut app, KeyCode::Escape);
            click_menu_button(&mut app, MenuAction::SaveAndQuit);
            assert_eq!(app.should_exit(), Some(AppExit::Success));
        }
        let (reopened_resume, meta_resume, bound_resume) =
            open_world_storage(resume_dir.path(), base_reg).expect("reopen resume");
        assert!((meta_resume.player_yaw_pitch[0] - 0.61).abs() < 1e-6);
        assert_eq!(reopened_resume.saved_chunk_count(), 1);
        assert_eq!(
            crate::persist::persisted_to_profile(
                reopened_resume.load_player_state().unwrap().as_ref(),
                &bound_resume
            )
            .unwrap()
            .inventory
            .instances()[0]
                .count,
            3
        );
        reopened_resume.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn noop_settings_buttons_do_not_overwrite_damaged_settings_or_create_bak() {
        use crate::settings::{CliOverrideFlags, SETTINGS_FILE_NAME, SettingsPlugin, UserSettings};

        let saves_dir = TempWorldDir::prepare().expect("temp saves dir");
        let settings_path = saves_dir.path().join(SETTINGS_FILE_NAME);
        let bak_path = saves_dir.path().join("settings.toml.bak");
        let raw_damaged =
            b"# user comment\nvsync = \"yes\"\nlod_max = 4\nsensitivity_scale = 0.25\n";
        std::fs::write(&settings_path, raw_damaged).expect("seed damaged settings");

        let loaded = UserSettings::load_or_default_from_path_with_warnings(&settings_path);
        assert!(loaded.had_invalid_content);

        let (mut app, _) = setup_interactive_test_app(PresentMode::AutoVsync, None);
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .sensitivity_scale = PauseMenuState::MIN_SENSITIVITY_SCALE;
        app.world_mut().resource_mut::<ViewConfig>().lod_max = 4;
        app.add_plugins(SettingsPlugin {
            initial: loaded.settings.clone(),
            persisted: Some(loaded.settings),
            cli_overrides: CliOverrideFlags::default(),
            data_paths: crate::data_paths::LocalDataPaths::from_root(
                saves_dir.path().to_path_buf(),
            ),
            needs_backup_before_save: loaded.had_invalid_content,
        });
        app.update();

        click_menu_button(&mut app, MenuAction::OpenSettings);
        // 在灵敏度下限点 SensitivityDown，以及在当前 lod_max=4 点 ViewDistance(4) 均无实质变更，绝不写盘或生成 .bak。
        click_menu_button(&mut app, MenuAction::SensitivityDown);
        click_menu_button(&mut app, MenuAction::ViewDistance(4));
        assert_eq!(std::fs::read(&settings_path).unwrap(), raw_damaged);
        assert!(!bak_path.exists());

        // 切至灵敏度上限并点 SensitivityUp 同样无实质变更，绝不写盘。
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .sensitivity_scale = PauseMenuState::MAX_SENSITIVITY_SCALE;
        click_menu_button(&mut app, MenuAction::SensitivityUp);
        assert_eq!(std::fs::read(&settings_path).unwrap(), raw_damaged);
        assert!(!bak_path.exists());

        // 实际改变 ViewDistance(2) 时才触发 .bak 备份并写回干净配置。
        click_menu_button(&mut app, MenuAction::ViewDistance(2));
        assert_eq!(std::fs::read(&bak_path).unwrap(), raw_damaged);
        let reloaded = UserSettings::load_or_default_with_warnings(saves_dir.path());
        assert!(!reloaded.had_invalid_content);
        assert_eq!(reloaded.settings.lod_max, 2);
    }
}
