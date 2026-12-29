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
use renderer::LodQuality;
use simulation::PlayMode;

use crate::app::persist::{
    PersistExitGuard, discard_active_world, save_active_world, shutdown_saved_world,
};
use crate::app::runtime::WorldRuntime;
use crate::camera::{ClientStep, DEFAULT_LOOK_SENSITIVITY, apply_cursor_lock};
use crate::interaction::player::PlayerState;
use crate::settings::{
    AntiAliasing, DEFAULT_WINDOW_HEIGHT, DEFAULT_WINDOW_WIDTH, DisplayMode, GraphicsSettingIntent,
    MaxFps, RenderScale, SettingsState, TimeMode, apply_display_mode_toggle,
    current_monitor_physical_size, display_mode_from_window, format_render_scale_label,
};
use crate::ui::inventory::{PlayerInventory, set_play_mode};
use renderer::camera::{CameraState, FlyCamera, RenderScalePresenter, ViewConfig};
use renderer::day_night::TimeOfDay;
use renderer::world_sync::{ActiveVoxelWorld, VisualHost};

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
                        let quality_label = format_lod_quality_label(*view_config);
                        spawn_compact_button(
                            row,
                            &quality_label,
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
    mut runtime: ResMut<WorldRuntime>,
    mut voxel_world_slot: NonSendMut<ActiveVoxelWorld>,
    mut visual_host: NonSendMut<VisualHost>,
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
    let has_active_world = voxel_world_slot.0.is_some();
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
                    &mut runtime,
                    &mut voxel_world_slot,
                    &mut visual_host,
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
    voxel_world_slot: NonSend<ActiveVoxelWorld>,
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
    let has_active_world = voxel_world_slot.0.is_some();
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
    runtime: &mut WorldRuntime,
    voxel_world_slot: &mut ActiveVoxelWorld,
    visual_host: &mut VisualHost,
    unload_to_title: &mut MessageWriter<UnloadToTitle>,
    exit: &mut MessageWriter<AppExit>,
    left_held: bool,
) {
    // Phase 1 (Non-destructive atomic save): keep world state intact on failure.
    if let Some(vworld) = voxel_world_slot.0.as_mut() {
        let default_player = PlayerState::default();
        let player = targets.player.as_deref().unwrap_or(&default_player);
        let fly_cam = targets.fly_cam.single().ok();
        let profile = targets.inventory.as_deref().map(|inv| &inv.profile);
        if let Err(err) = save_active_world(runtime, vworld, cam_state, player, fly_cam, profile) {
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
            if let Some(err) = shutdown_saved_world(
                runtime,
                voxel_world_slot,
                visual_host,
                targets.persist_guard.as_deref_mut(),
            ) {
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
    runtime: &mut WorldRuntime,
    voxel_world_slot: &mut ActiveVoxelWorld,
    visual_host: &mut VisualHost,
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
                runtime,
                voxel_world_slot,
                visual_host,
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
                runtime,
                voxel_world_slot,
                visual_host,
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
                    runtime,
                    voxel_world_slot,
                    visual_host,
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
            discard_active_world(
                runtime,
                voxel_world_slot,
                visual_host,
                targets.persist_guard.as_deref_mut(),
            );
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
            let target_lod = lod.clamp(1, voxel::MAX_LOD_LEVEL);
            if view_config.lod_max != target_lod {
                view_config.lod_max = target_lod;
                if let Some(state) = targets.settings.as_deref_mut() {
                    state.clear_lod_max_cli_override();
                }
                persist_non_display_setting = true;
            }
        }
        (Some(UiPage::Settings), MenuAction::CycleLodQuality) => {
            if renderer::sanitize_sse_threshold_override(view_config.sse_threshold_override)
                .is_some()
            {
                // 处于会话级 --sse-threshold 精细覆盖时，首次点击先解除覆盖并退回当前预设，
                // 不跳档也不改动 settings.toml 持久化值。
                view_config.sse_threshold_override = None;
            } else {
                view_config.sse_threshold_override = None;
                view_config.lod_quality = view_config.lod_quality.next();
                if let Some(state) = targets.settings.as_deref_mut() {
                    state.clear_lod_quality_cli_override();
                }
                persist_non_display_setting = true;
            }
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
            MenuAction::CycleLodQuality
                if renderer::sanitize_sse_threshold_override(
                    view_config.sse_threshold_override,
                )
                .is_some()
                    || view_config.lod_quality == LodQuality::High =>
            {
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
                let label = format_lod_quality_label(*view_config);
                set_text(&mut text, &label);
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
fn format_lod_quality_label(view_config: ViewConfig) -> std::borrow::Cow<'static, str> {
    if let Some(tau) = renderer::sanitize_sse_threshold_override(view_config.sse_threshold_override)
    {
        std::borrow::Cow::Owned(format!("SSE {tau:.4}"))
    } else {
        std::borrow::Cow::Borrowed(view_config.lod_quality.label())
    }
}

fn format_view_distance(view_config: ViewConfig, lod: u8) -> String {
    format!("{:.0}m (L{lod})", view_config.radius_for_lod(lod))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use content::ContentRegistry;
    use voxel::ChunkCoord;
    use world::VoxelWorld;
    use worldgen::TerrainConfig;

    use crate::app::persist::{TempWorldDir, create_world_storage, open_world_storage};
    use crate::app::runtime::StorageColdSource;

    use super::*;

    #[test]
    fn two_phase_save_gate_preserves_session_on_failure_and_allows_retry_or_discard() {
        let dir = TempWorldDir::prepare().expect("temp dir");
        let reg = ContentRegistry::builtin_core();
        let seed = TerrainConfig::default().seed;
        let brick = reg.block_id_by_name("core:brick").expect("core:brick");
        let (storage, _, _) = create_world_storage(dir.path(), seed, reg).expect("create");
        let generator = renderer::terrain_generator_from_registry(
            TerrainConfig {
                seed,
                base_height: 16,
                relief: 0.0,
                caves: false,
                sea_level: -64,
                ..TerrainConfig::default()
            },
            reg,
        )
        .expect("generator");
        let mut vworld = VoxelWorld::with_cold_source(
            generator,
            reg.emissive_rules(),
            Arc::new(StorageColdSource(Arc::clone(&storage))),
        );
        vworld.edit_block([4, 20, 4], brick).expect("edit 1");

        let mut runtime = WorldRuntime::new(seed);
        runtime.storage = Some(Arc::clone(&storage));
        let mut cam_state = CameraState::new(true);
        cam_state.yaw = f32::NAN;

        let mut app = App::new();
        app.init_resource::<Messages<UnloadToTitle>>()
            .init_resource::<Messages<AppExit>>()
            .init_resource::<PauseSaveError>()
            .init_resource::<ViewConfig>()
            .init_resource::<PersistExitGuard>()
            .insert_resource(PauseMenuState::for_mode(GameMode::Paused))
            .insert_resource(cam_state)
            .insert_resource(runtime)
            .insert_non_send(ActiveVoxelWorld(Some(vworld)))
            .insert_non_send(VisualHost::empty());

        #[derive(Resource, Clone, Copy)]
        struct PendingAction(MenuAction);

        app.add_systems(
            Update,
            |action: Res<PendingAction>,
             mut menu: ResMut<PauseMenuState>,
             mut save_error: ResMut<PauseSaveError>,
             mut cam_state: ResMut<CameraState>,
             mut view_config: ResMut<ViewConfig>,
             mut targets: MenuActionTargets,
             mut runtime: ResMut<WorldRuntime>,
             mut voxel_world_slot: NonSendMut<ActiveVoxelWorld>,
             mut visual_host: NonSendMut<VisualHost>,
             mut unload_to_title: MessageWriter<UnloadToTitle>,
             mut exit: MessageWriter<AppExit>| {
                apply_menu_action(
                    action.0,
                    &mut menu,
                    &mut save_error,
                    &mut cam_state,
                    &mut view_config,
                    &mut targets,
                    &mut runtime,
                    &mut voxel_world_slot,
                    &mut visual_host,
                    &mut unload_to_title,
                    &mut exit,
                    false,
                );
            },
        );

        // 1. SaveAndTitle 失败：写入错误、保留会话、不发射 UnloadToTitle / AppExit。
        app.insert_resource(PendingAction(MenuAction::SaveAndTitle));
        app.update();
        assert_eq!(
            app.world().resource::<PauseSaveError>().target(),
            Some(SaveExitTarget::Title)
        );
        assert!(app.world().non_send::<ActiveVoxelWorld>().0.is_some());
        assert!(app.world().resource::<Messages<UnloadToTitle>>().is_empty());
        assert!(app.world().resource::<Messages<AppExit>>().is_empty());
        assert_eq!(storage.saved_chunk_count(), 0);

        // 2. 修复位姿后 RetrySave：清除错误并发射 CompleteSavedReturn，脏块已提交。
        app.world_mut().resource_mut::<CameraState>().yaw = 0.5;
        app.insert_resource(PendingAction(MenuAction::RetrySave));
        app.update();
        assert_eq!(app.world().resource::<PauseSaveError>().target(), None);
        let title_msgs: Vec<_> = app
            .world_mut()
            .resource_mut::<Messages<UnloadToTitle>>()
            .drain()
            .collect();
        assert!(matches!(
            title_msgs.as_slice(),
            [UnloadToTitle::CompleteSavedReturn]
        ));
        assert_eq!(storage.saved_chunk_count(), 1);
        assert!((storage.meta().player_yaw_pitch[0] - 0.5).abs() < 1e-6);

        // 3. 再次编辑后 SaveAndQuit 失败 -> 保留会话不写 AppExit；DiscardAndQuit -> 不落盘直接退出。
        app.world_mut()
            .non_send_mut::<ActiveVoxelWorld>()
            .0
            .as_mut()
            .unwrap()
            .edit_block([40, 20, 4], brick)
            .expect("edit 2");
        app.world_mut().resource_mut::<CameraState>().yaw = f32::NAN;
        app.insert_resource(PendingAction(MenuAction::SaveAndQuit));
        app.update();
        assert_eq!(
            app.world().resource::<PauseSaveError>().target(),
            Some(SaveExitTarget::Quit)
        );
        assert!(app.world().resource::<Messages<AppExit>>().is_empty());
        assert!(app.world().non_send::<ActiveVoxelWorld>().0.is_some());

        app.insert_resource(PendingAction(MenuAction::DiscardAndQuit));
        app.update();
        assert_eq!(app.world().resource::<PauseSaveError>().target(), None);
        assert!(!app.world().resource::<Messages<AppExit>>().is_empty());
        assert!(app.world().non_send::<ActiveVoxelWorld>().0.is_none());
        assert!(app.world().resource::<WorldRuntime>().storage().is_none());
        drop(storage);

        let (reopened, meta, _) = open_world_storage(dir.path(), reg).expect("reopen");
        assert_eq!(reopened.saved_chunk_count(), 1);
        assert!((meta.player_yaw_pitch[0] - 0.5).abs() < 1e-6);
        assert!(
            reopened
                .load_chunk(ChunkCoord::from_world_voxel(40, 20, 4))
                .expect("load discarded chunk")
                .is_none()
        );
        reopened.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn settings_lod_quality_shows_override_and_exits_override_before_cycling_preset() {
        use crate::app::data_paths::LocalDataPaths;
        use crate::settings::{CliOverrideFlags, UserSettings};

        let dir = TempWorldDir::prepare().expect("temp dir");
        let data_paths = LocalDataPaths::from_root(dir.path().to_path_buf());
        let settings_path = data_paths.settings_path();
        let settings_state = SettingsState::with_cli_isolation(
            UserSettings {
                lod_quality: LodQuality::Medium,
                ..UserSettings::default()
            },
            UserSettings {
                lod_quality: LodQuality::Medium,
                ..UserSettings::default()
            },
            CliOverrideFlags::default(),
            data_paths,
        );
        let initial_vc = ViewConfig {
            lod_quality: LodQuality::Medium,
            sse_threshold_override: Some(0.0055),
            ..ViewConfig::default()
        };
        assert_eq!(format_lod_quality_label(initial_vc).as_ref(), "SSE 0.0055");
        assert_eq!(
            format_lod_quality_label(ViewConfig {
                sse_threshold_override: None,
                ..initial_vc
            })
            .as_ref(),
            "Medium"
        );

        let mut app = App::new();
        app.init_resource::<Messages<UnloadToTitle>>()
            .init_resource::<Messages<AppExit>>()
            .init_resource::<PauseSaveError>()
            .init_resource::<PersistExitGuard>()
            .insert_resource(initial_vc)
            .insert_resource(CameraState::new(true))
            .insert_resource(WorldRuntime::new(42))
            .insert_resource(settings_state)
            .insert_non_send(ActiveVoxelWorld(None))
            .insert_non_send(VisualHost::empty());

        let mut menu = PauseMenuState::for_mode(GameMode::Paused);
        menu.goto_page(UiPage::Settings, false);
        app.insert_resource(menu);

        #[derive(Resource, Clone, Copy)]
        struct PendingAction(MenuAction);

        app.add_systems(
            Update,
            |action: Res<PendingAction>,
             mut menu: ResMut<PauseMenuState>,
             mut save_error: ResMut<PauseSaveError>,
             mut cam_state: ResMut<CameraState>,
             mut view_config: ResMut<ViewConfig>,
             mut targets: MenuActionTargets,
             mut runtime: ResMut<WorldRuntime>,
             mut voxel_world_slot: NonSendMut<ActiveVoxelWorld>,
             mut visual_host: NonSendMut<VisualHost>,
             mut unload_to_title: MessageWriter<UnloadToTitle>,
             mut exit: MessageWriter<AppExit>| {
                apply_menu_action(
                    action.0,
                    &mut menu,
                    &mut save_error,
                    &mut cam_state,
                    &mut view_config,
                    &mut targets,
                    &mut runtime,
                    &mut voxel_world_slot,
                    &mut visual_host,
                    &mut unload_to_title,
                    &mut exit,
                    false,
                );
            },
        );

        // 首次点击：仅退出精细 SSE 覆盖并回到当前基线预设 Medium，不跳档也不改写 settings.toml。
        app.insert_resource(PendingAction(MenuAction::CycleLodQuality));
        app.update();
        let after_first = *app.world().resource::<ViewConfig>();
        assert_eq!(after_first.sse_threshold_override, None);
        assert_eq!(after_first.lod_quality, LodQuality::Medium);
        assert_eq!(format_lod_quality_label(after_first).as_ref(), "Medium");
        assert!(
            !settings_path.exists(),
            "仅解除临时 CLI 覆盖不应改写 settings.toml"
        );

        // 再次点击：正常轮转预设 Medium -> High 并同步持久化。
        app.update();
        let after_second = *app.world().resource::<ViewConfig>();
        assert_eq!(after_second.sse_threshold_override, None);
        assert_eq!(after_second.lod_quality, LodQuality::High);
        assert!(settings_path.exists());
        let saved = UserSettings::load_or_default_from_path_with_warnings(&settings_path);
        assert_eq!(saved.settings.lod_quality, LodQuality::High);
    }
}
