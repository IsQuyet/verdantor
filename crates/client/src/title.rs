use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use bevy::app::AppExit;
use bevy::ecs::system::SystemParam;
use bevy::input::ButtonState;
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::prelude::*;
use bevy::text::FontSize;
use bevy::ui::RelativeCursorPosition;
use bevy::window::{Ime, PrimaryWindow};
use storage::{
    MAX_WORLD_DISPLAY_NAME_CHARS, WorldHealth, WorldStorage, WorldSummary, create_world_dir,
    delete_world_dir, inspect_world_health, list_worlds, next_default_world_name,
    normalize_world_display_name, parse_seed_input,
};
use voxel::ChunkCoord;
use world::{ContentRegistry, PlayMode, PlayerProfile};

use crate::data_paths::LocalDataPaths;
use crate::editing::EditState;
use crate::inventory_ui::PlayerInventory;
use crate::menu::{
    ACCENT_BG, ACCENT_BORDER, BTN_BG, BTN_BORDER, BTN_HOVER_BORDER, BTN_PRESS_BG, ButtonTone,
    CARD_BG, CARD_BORDER, MenuStep, OVERLAY_BG, PauseMenuState, PauseSaveError, QUIT_BG,
    QUIT_BORDER, ROW_BG, TEXT_MUTED, TEXT_PRIMARY, TEXT_WARN, TitleAvailable, UiPage,
    UnloadToTitle, apply_button_style, set_flex_vis, set_text,
};
use crate::persist::{
    OpenWorldError, discard_active_streamer, format_db_fault_reason, format_io_save_error,
    open_world_storage, save_and_shutdown_streamer, shutdown_saved_streamer,
};
use crate::player::PlayerState;
use renderer::camera::{CameraState, FlyCamera, ViewConfig};
use renderer::light_volume::LightVolumeState;
use renderer::material::{
    BasePbrAtlasSlots, SharedTerrainMaterial, TerrainGlobals, TerrainMaterial,
    refresh_terrain_material,
};
use renderer::world_sync::{SharedRenderTelemetry, StreamerHost, WorldSyncState};

const WORLDS_PER_PAGE: usize = 5;
const MAX_SEED_INPUT_CHARS: usize = 48;
const TEXT_ERROR: Color = Color::srgb(0.96, 0.48, 0.38);
const RECOVER_BG: Color = Color::srgba(0.42, 0.28, 0.08, 0.96);
const RECOVER_HOVER_BG: Color = Color::srgba(0.54, 0.36, 0.11, 0.98);
const RECOVER_BORDER: Color = Color::srgba(0.92, 0.72, 0.30, 0.92);

/// 启动期加载的只读基准内容包（永不被单世界调色板污染）。
#[derive(Resource, Clone)]
pub struct BaseContentRegistry(pub Arc<ContentRegistry>);

impl Default for BaseContentRegistry {
    fn default() -> Self {
        Self(Arc::new(ContentRegistry::builtin_core().clone()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputField {
    Name,
    Seed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ConfirmedDbFault {
    redb_fingerprint: (u64, Option<SystemTime>),
    reason: String,
}

fn redb_file_fingerprint(world_dir: &Path) -> Option<(u64, Option<SystemTime>)> {
    let meta = std::fs::symlink_metadata(world_dir.join("world.redb")).ok()?;
    (meta.is_file() && meta.len() > 0).then(|| (meta.len(), meta.modified().ok()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PendingDelete {
    pub(crate) dir_name: String,
    pub(crate) display_name: String,
    pub(crate) health: WorldHealth,
}

#[derive(Resource)]
pub(crate) struct TitleState {
    pub(crate) worlds: Vec<WorldSummary>,
    pub(crate) page_index: usize,
    pub(crate) pending_delete: Option<PendingDelete>,
    pub(crate) focused_field: InputField,
    pub(crate) name_input: String,
    pub(crate) seed_input: String,
    pub(crate) error: Option<String>,
    confirmed_db_faults: HashMap<PathBuf, ConfirmedDbFault>,
}

impl TitleState {
    fn new(saves_root: &Path) -> Self {
        Self {
            worlds: list_worlds(saves_root),
            page_index: 0,
            pending_delete: None,
            focused_field: InputField::Name,
            name_input: String::new(),
            seed_input: String::new(),
            error: None,
            confirmed_db_faults: HashMap::new(),
        }
    }

    pub(crate) fn refresh_worlds(&mut self, saves_root: &Path) {
        let mut worlds = list_worlds(saves_root);
        let existing_paths: HashSet<PathBuf> = worlds.iter().map(|w| w.path.clone()).collect();
        self.confirmed_db_faults
            .retain(|path, _| existing_paths.contains(path));

        for summary in &mut worlds {
            let Some(recorded) = self.confirmed_db_faults.get(&summary.path).cloned() else {
                continue;
            };
            let current_fp = redb_file_fingerprint(&summary.path);
            if current_fp != Some(recorded.redb_fingerprint) {
                // 主库文件指纹已变更（或已被移除/清空/替换）：仅清除过期缓存并沿用纯文件系统快路径结果，
                // 绝不在列表刷新阶段打开 world.redb，留待下次显式 Play/Recover 时再验库。
                self.confirmed_db_faults.remove(&summary.path);
                continue;
            }
            if summary.is_faulted() {
                continue;
            }
            // 主库文件指纹未变：直接保持已确认的 Faulted，绝不在列表刷新时重复开库。
            summary.health = WorldHealth::Faulted {
                reason: recorded.reason,
            };
            summary.display_name = summary.dir_name.clone();
        }

        self.worlds = worlds;
        let max_page = self.total_pages().saturating_sub(1);
        self.page_index = self.page_index.min(max_page);
    }

    fn verify_pending_delete_matches_disk(
        &self,
        saves_root: &Path,
        pending: &PendingDelete,
    ) -> bool {
        let target_dir = saves_root.join(&pending.dir_name);
        let mut current_health = inspect_world_health(&target_dir);
        let mut current_display_name = match &current_health {
            Some(WorldHealth::Healthy { .. }) => WorldStorage::read_meta(&target_dir)
                .ok()
                .map(|m| m.display_name)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| pending.dir_name.clone()),
            _ => pending.dir_name.clone(),
        };
        if let Some(recorded) = self.confirmed_db_faults.get(&target_dir)
            && redb_file_fingerprint(&target_dir) == Some(recorded.redb_fingerprint)
            && matches!(
                current_health,
                Some(WorldHealth::Healthy { .. } | WorldHealth::Recoverable { .. })
            )
        {
            current_health = Some(WorldHealth::Faulted {
                reason: recorded.reason.clone(),
            });
            current_display_name = pending.dir_name.clone();
        }
        current_health.as_ref() == Some(&pending.health)
            && current_display_name == pending.display_name
    }

    fn record_open_failure(&mut self, world_dir: &Path, confirmed_db_fault: Option<String>) {
        // 仅在目标目录存在非空常规 world.redb 且真实打开/读取边界已确认为主库内容/schema 故障时，
        // 按当前 (len, mtime) 指纹写入 confirmed_db_faults；绝不做二次只读探测，也不缓存纯路径或瞬态错误。
        if let (Some(reason), Some(redb_fingerprint)) =
            (confirmed_db_fault, redb_file_fingerprint(world_dir))
        {
            self.confirmed_db_faults.insert(
                world_dir.to_path_buf(),
                ConfirmedDbFault {
                    redb_fingerprint,
                    reason,
                },
            );
        } else {
            self.confirmed_db_faults.remove(world_dir);
        }
    }

    #[inline]
    fn total_pages(&self) -> usize {
        self.worlds.len().max(1).div_ceil(WORLDS_PER_PAGE)
    }

    fn row_world(&self, row: usize) -> Option<&WorldSummary> {
        self.worlds.get(self.page_index * WORLDS_PER_PAGE + row)
    }

    fn prepare_new_world(&mut self, saves_root: &Path) {
        self.focused_field = InputField::Name;
        self.name_input = next_default_world_name(saves_root);
        self.seed_input.clear();
        self.pending_delete = None;
        self.error = None;
    }

    fn active_input_mut(&mut self) -> &mut String {
        match self.focused_field {
            InputField::Name => &mut self.name_input,
            InputField::Seed => &mut self.seed_input,
        }
    }
}

#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TitleAction {
    PlayRow(usize),
    RecoverRow(usize),
    DeleteRow(usize),
    PrevPage,
    NextPage,
    ConfirmDelete,
    CancelDelete,
    OpenNewWorld,
    OpenSettings,
    Quit,
    FocusField(InputField),
    CreateAndPlay,
    BackToList,
}

#[derive(Component)]
struct TitleOverlay;

#[derive(Component)]
pub(crate) struct TitleButton(pub(crate) TitleAction);

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum TitleRegion {
    ListPage,
    NewWorldPage,
    Row(usize),
    EmptyHint,
    Pager,
    ConfirmBar,
    ErrorBanner,
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum TitleTextSlot {
    Subtitle,
    RowName(usize),
    RowInfo(usize),
    PageInfo,
    DeletePrompt,
    NameField,
    SeedField,
    ErrorText,
}

#[derive(Component, Clone, Copy, PartialEq, Eq)]
struct TitleFieldBox(InputField);

pub struct TitlePlugin;

impl Plugin for TitlePlugin {
    fn build(&self, app: &mut App) {
        if !app.world().contains_resource::<Messages<Ime>>() {
            app.add_message::<Ime>();
        }
        app.init_resource::<TitleAvailable>()
            .init_resource::<PauseSaveError>()
            .init_resource::<BaseContentRegistry>();
        let saves_dir = app
            .world()
            .get_resource::<LocalDataPaths>()
            .expect(
                "TitlePlugin requires LocalDataPaths resource to be inserted before plugin build",
            )
            .saves_dir();
        app.insert_resource(TitleState::new(&saves_dir))
            .add_systems(Startup, spawn_title_ui)
            .add_systems(Update, drive_title_screen.in_set(MenuStep::HandleTitle));
    }
}

fn spawn_title_ui(mut commands: Commands, menu: Res<PauseMenuState>) {
    let active_page = menu.active_page();
    let show_title = matches!(active_page, Some(UiPage::TitleMain | UiPage::TitleNewWorld));
    let show_list = active_page == Some(UiPage::TitleMain);
    let show_new_world = active_page == Some(UiPage::TitleNewWorld);

    commands
        .spawn((
            TitleOverlay,
            GlobalZIndex(21),
            if show_title {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            },
            Node {
                display: if show_title {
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
                    width: Val::Px(560.0),
                    padding: UiRect::all(Val::Px(24.0)),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Stretch,
                    row_gap: Val::Px(12.0),
                    border: UiRect::all(Val::Px(1.5)),
                    border_radius: BorderRadius::all(Val::Px(10.0)),
                    ..default()
                },
                BackgroundColor(CARD_BG),
                BorderColor::all(CARD_BORDER),
            ))
            .with_children(|card| {
                card.spawn(Node {
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::Center,
                    row_gap: Val::Px(4.0),
                    margin: UiRect::bottom(Val::Px(4.0)),
                    ..default()
                })
                .with_children(|header| {
                    header.spawn((
                        Text::new("VERDANTOR"),
                        TextFont::from_font_size(FontSize::Px(28.0)),
                        TextColor(TEXT_PRIMARY),
                    ));
                    header.spawn((
                        TitleTextSlot::Subtitle,
                        Text::new("Select a world or create a new sandbox"),
                        TextFont::from_font_size(FontSize::Px(13.0)),
                        TextColor(TEXT_MUTED),
                    ));
                });

                spawn_list_page(card, show_list);
                spawn_new_world_page(card, show_new_world);

                card.spawn((
                    TitleRegion::ErrorBanner,
                    Visibility::Hidden,
                    Node {
                        display: Display::None,
                        padding: UiRect::axes(Val::Px(10.0), Val::Px(6.0)),
                        border_radius: BorderRadius::all(Val::Px(5.0)),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.28, 0.11, 0.11, 0.85)),
                ))
                .with_child((
                    TitleTextSlot::ErrorText,
                    Text::new(""),
                    TextFont::from_font_size(FontSize::Px(13.0)),
                    TextColor(TEXT_ERROR),
                ));
            });
        });
}

fn spawn_list_page(card: &mut ChildSpawnerCommands, show_list: bool) {
    card.spawn((
        TitleRegion::ListPage,
        if show_list {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        },
        Node {
            display: if show_list {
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
    .with_children(|list_page| {
        list_page
            .spawn((Node {
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Stretch,
                row_gap: Val::Px(8.0),
                min_height: Val::Px(220.0),
                ..default()
            },))
            .with_children(|rows| {
                rows.spawn((
                    TitleRegion::EmptyHint,
                    Visibility::Hidden,
                    Node {
                        display: Display::None,
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(28.0)),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        border_radius: BorderRadius::all(Val::Px(6.0)),
                        ..default()
                    },
                    BackgroundColor(ROW_BG),
                ))
                .with_child((
                    Text::new("No saved worlds yet. Click New World to start."),
                    TextFont::from_font_size(FontSize::Px(14.0)),
                    TextColor(TEXT_MUTED),
                ));

                for idx in 0..WORLDS_PER_PAGE {
                    rows.spawn((
                        TitleRegion::Row(idx),
                        Visibility::Hidden,
                        Node {
                            display: Display::None,
                            flex_direction: FlexDirection::Row,
                            justify_content: JustifyContent::SpaceBetween,
                            align_items: AlignItems::Center,
                            padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                            border_radius: BorderRadius::all(Val::Px(6.0)),
                            ..default()
                        },
                        BackgroundColor(ROW_BG),
                    ))
                    .with_children(|row| {
                        row.spawn(Node {
                            flex_direction: FlexDirection::Column,
                            flex_grow: 1.0,
                            flex_shrink: 1.0,
                            min_width: Val::Px(0.0),
                            row_gap: Val::Px(2.0),
                            margin: UiRect::right(Val::Px(8.0)),
                            ..default()
                        })
                        .with_children(|info| {
                            info.spawn((
                                TitleTextSlot::RowName(idx),
                                Text::new(""),
                                TextFont::from_font_size(FontSize::Px(15.0)),
                                TextColor(TEXT_PRIMARY),
                            ));
                            info.spawn((
                                TitleTextSlot::RowInfo(idx),
                                Text::new(""),
                                TextFont::from_font_size(FontSize::Px(12.0)),
                                TextColor(TEXT_MUTED),
                            ));
                        });
                        row.spawn(Node {
                            flex_direction: FlexDirection::Row,
                            flex_shrink: 0.0,
                            column_gap: Val::Px(8.0),
                            ..default()
                        })
                        .with_children(|btns| {
                            spawn_title_button(
                                btns,
                                "Play",
                                TitleAction::PlayRow(idx),
                                Val::Px(68.0),
                                32.0,
                                ACCENT_BG,
                                ACCENT_BORDER,
                            );
                            spawn_title_button(
                                btns,
                                "Recover",
                                TitleAction::RecoverRow(idx),
                                Val::Px(84.0),
                                32.0,
                                RECOVER_BG,
                                RECOVER_BORDER,
                            );
                            spawn_title_button(
                                btns,
                                "Delete",
                                TitleAction::DeleteRow(idx),
                                Val::Px(74.0),
                                32.0,
                                QUIT_BG,
                                QUIT_BORDER,
                            );
                        });
                    });
                }
            });

        list_page
            .spawn((
                TitleRegion::Pager,
                Visibility::Hidden,
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    ..default()
                },
            ))
            .with_children(|pager| {
                spawn_title_button(
                    pager,
                    "< Prev",
                    TitleAction::PrevPage,
                    Val::Px(84.0),
                    30.0,
                    BTN_BG,
                    BTN_BORDER,
                );
                pager.spawn((
                    TitleTextSlot::PageInfo,
                    Text::new("Page 1 / 1"),
                    TextFont::from_font_size(FontSize::Px(13.0)),
                    TextColor(TEXT_MUTED),
                ));
                spawn_title_button(
                    pager,
                    "Next >",
                    TitleAction::NextPage,
                    Val::Px(84.0),
                    30.0,
                    BTN_BG,
                    BTN_BORDER,
                );
            });

        list_page
            .spawn((
                TitleRegion::ConfirmBar,
                Visibility::Hidden,
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Row,
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(Color::srgba(0.24, 0.12, 0.14, 0.92)),
                BorderColor::all(QUIT_BORDER),
            ))
            .with_children(|bar| {
                bar.spawn((
                    TitleTextSlot::DeletePrompt,
                    Text::new("Delete?"),
                    TextFont::from_font_size(FontSize::Px(13.0)),
                    TextColor(TEXT_WARN),
                ));
                bar.spawn(Node {
                    flex_direction: FlexDirection::Row,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|btns| {
                    spawn_title_button(
                        btns,
                        "Confirm Delete",
                        TitleAction::ConfirmDelete,
                        Val::Px(126.0),
                        30.0,
                        QUIT_BG,
                        QUIT_BORDER,
                    );
                    spawn_title_button(
                        btns,
                        "Cancel",
                        TitleAction::CancelDelete,
                        Val::Px(76.0),
                        30.0,
                        BTN_BG,
                        BTN_BORDER,
                    );
                });
            });

        list_page
            .spawn(Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                column_gap: Val::Px(10.0),
                margin: UiRect::top(Val::Px(4.0)),
                ..default()
            })
            .with_children(|bar| {
                spawn_title_button(
                    bar,
                    "New World",
                    TitleAction::OpenNewWorld,
                    Val::Percent(36.0),
                    40.0,
                    ACCENT_BG,
                    ACCENT_BORDER,
                );
                spawn_title_button(
                    bar,
                    "Settings",
                    TitleAction::OpenSettings,
                    Val::Percent(31.0),
                    40.0,
                    BTN_BG,
                    BTN_BORDER,
                );
                spawn_title_button(
                    bar,
                    "Quit",
                    TitleAction::Quit,
                    Val::Percent(27.0),
                    40.0,
                    QUIT_BG,
                    QUIT_BORDER,
                );
            });
    });
}

fn spawn_new_world_page(card: &mut ChildSpawnerCommands, show_new_world: bool) {
    card.spawn((
        TitleRegion::NewWorldPage,
        if show_new_world {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        },
        Node {
            display: if show_new_world {
                Display::Flex
            } else {
                Display::None
            },
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Stretch,
            row_gap: Val::Px(12.0),
            ..default()
        },
    ))
    .with_children(|nw| {
        spawn_input_box(
            nw,
            "World Name",
            InputField::Name,
            TitleTextSlot::NameField,
            "world-1",
        );
        spawn_input_box(
            nw,
            "Seed (optional)",
            InputField::Seed,
            TitleTextSlot::SeedField,
            "Random (time-based)",
        );

        nw.spawn(Node {
            flex_direction: FlexDirection::Row,
            column_gap: Val::Px(10.0),
            margin: UiRect::top(Val::Px(6.0)),
            ..default()
        })
        .with_children(|btns| {
            spawn_title_button(
                btns,
                "Create & Play",
                TitleAction::CreateAndPlay,
                Val::Percent(58.0),
                42.0,
                ACCENT_BG,
                ACCENT_BORDER,
            );
            spawn_title_button(
                btns,
                "Back",
                TitleAction::BackToList,
                Val::Percent(40.0),
                42.0,
                BTN_BG,
                BTN_BORDER,
            );
        });
    });
}

fn spawn_input_box(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    field: InputField,
    slot: TitleTextSlot,
    placeholder: &str,
) {
    parent
        .spawn(Node {
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Stretch,
            row_gap: Val::Px(6.0),
            ..default()
        })
        .with_children(|col| {
            col.spawn((
                Text::new(label),
                TextFont::from_font_size(FontSize::Px(14.0)),
                TextColor(TEXT_MUTED),
            ));
            col.spawn((
                TitleButton(TitleAction::FocusField(field)),
                TitleFieldBox(field),
                RelativeCursorPosition::default(),
                Node {
                    height: Val::Px(38.0),
                    padding: UiRect::horizontal(Val::Px(12.0)),
                    align_items: AlignItems::Center,
                    border: UiRect::all(Val::Px(1.5)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(ROW_BG),
                BorderColor::all(BTN_BORDER),
            ))
            .with_child((
                slot,
                Text::new(placeholder),
                TextFont::from_font_size(FontSize::Px(15.0)),
                TextColor(TEXT_PRIMARY),
            ));
        });
}

fn spawn_title_button(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    action: TitleAction,
    width: Val,
    height_px: f32,
    bg: Color,
    border: Color,
) {
    parent
        .spawn((
            TitleButton(action),
            RelativeCursorPosition::default(),
            Node {
                width,
                height: Val::Px(height_px),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(6.0)),
                ..default()
            },
            BackgroundColor(bg),
            BorderColor::all(border),
        ))
        .with_child((
            Text::new(label),
            TextFont::from_font_size(FontSize::Px(14.0)),
            TextColor(TEXT_PRIMARY),
        ));
}

#[derive(SystemParam)]
struct WorldLifecycleParams<'w, 's> {
    base_registry: Res<'w, BaseContentRegistry>,
    atlas_slots: Option<Res<'w, BasePbrAtlasSlots>>,
    data_paths: Res<'w, LocalDataPaths>,
    view_config: Res<'w, ViewConfig>,
    cam_state: ResMut<'w, CameraState>,
    player: ResMut<'w, PlayerState>,
    inventory: ResMut<'w, PlayerInventory>,
    edit_state: ResMut<'w, EditState>,
    sync: ResMut<'w, WorldSyncState>,
    light_volume: Option<ResMut<'w, LightVolumeState>>,
    telemetry: Res<'w, SharedRenderTelemetry>,
    shared_mat: Res<'w, SharedTerrainMaterial>,
    materials: ResMut<'w, Assets<TerrainMaterial>>,
    terrain_globals: Option<ResMut<'w, TerrainGlobals>>,
    arena: Res<'w, renderer::arena::SharedTerrainArena>,
    streamer_host: NonSendMut<'w, StreamerHost>,
    fly_cam: Query<'w, 's, &'static mut Transform, With<FlyCamera>>,
    primary: Query<'w, 's, &'static mut Window, With<PrimaryWindow>>,
}

type TitleRegionQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static TitleRegion,
        &'static mut Node,
        &'static mut Visibility,
    ),
    Without<TitleOverlay>,
>;
type TitleButtonQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static TitleButton,
        &'static mut RelativeCursorPosition,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
        &'static mut Node,
        &'static mut Visibility,
        Option<&'static TitleFieldBox>,
    ),
    (Without<TitleOverlay>, Without<TitleRegion>),
>;
type TitleTextQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static TitleTextSlot,
        &'static mut Text,
        &'static mut TextColor,
    ),
>;

type TitleOverlayQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static mut Visibility),
    (With<TitleOverlay>, Without<TitleRegion>),
>;

#[derive(SystemParam)]
struct TitleUiNodes<'w, 's> {
    overlay: TitleOverlayQuery<'w, 's>,
    regions: TitleRegionQuery<'w, 's>,
    buttons: TitleButtonQuery<'w, 's>,
    texts: TitleTextQuery<'w, 's>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "标题状态机与世界生命周期在单帧内协调键盘输入、点击动作、切世界资源清理与 UI 同步"
)]
fn drive_title_screen(
    keys: Res<ButtonInput<KeyCode>>,
    mut key_events: MessageReader<KeyboardInput>,
    mut ime_events: MessageReader<Ime>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut unload_events: MessageReader<UnloadToTitle>,
    mut menu: ResMut<PauseMenuState>,
    mut title: ResMut<TitleState>,
    mut prev_page: Local<Option<UiPage>>,
    mut last_route_key: Local<Option<(Option<UiPage>, u64)>>,
    mut lifecycle: WorldLifecycleParams,
    mut ui: TitleUiNodes,
    mut exit: MessageWriter<AppExit>,
) {
    if !lifecycle.cam_state.interactive {
        key_events.clear();
        ime_events.clear();
        unload_events.clear();
        return;
    }

    let left_held = mouse_buttons.pressed(MouseButton::Left);
    if let Some(unload_action) = unload_events.read().next().copied() {
        unload_events.clear();
        match unload_action {
            UnloadToTitle::CompleteSavedReturn => {
                complete_saved_return_to_title(&mut menu, &mut title, &mut lifecycle, left_held);
            }
            UnloadToTitle::DiscardAndReturn => {
                discard_world_to_title(&mut menu, &mut title, &mut lifecycle, left_held);
            }
        }
    }

    let current_page = menu.active_page();
    if *prev_page == Some(UiPage::TitleNewWorld) && current_page == Some(UiPage::TitleMain) {
        title.error = None;
    }
    *prev_page = current_page;

    let show_title = matches!(
        current_page,
        Some(UiPage::TitleMain | UiPage::TitleNewWorld)
    );
    if !show_title {
        key_events.clear();
        ime_events.clear();
        if let Ok(mut win) = lifecycle.primary.single_mut()
            && win.ime_enabled
        {
            win.ime_enabled = false;
        }
        sync_title_ui(&menu, &title, false, false, &mut last_route_key, &mut ui);
        return;
    }

    if !menu.window_unfocused {
        if current_page == Some(UiPage::TitleNewWorld) {
            if menu.nav.input_consumed_this_frame {
                key_events.clear();
                ime_events.clear();
            } else {
                handle_new_world_keys(
                    &keys,
                    &mut key_events,
                    &mut ime_events,
                    &mut title,
                    &mut menu,
                    &mut lifecycle,
                    left_held,
                );
            }
        } else {
            key_events.clear();
            ime_events.clear();
            if !menu.nav.input_consumed_this_frame
                && keys.just_pressed(KeyCode::Escape)
                && title.pending_delete.is_some()
            {
                title.pending_delete = None;
                menu.nav.consume_click();
            }
        }

        if let Some(active_page) = menu.active_page()
            && matches!(active_page, UiPage::TitleMain | UiPage::TitleNewWorld)
            && menu.nav.can_process_click(&mouse_buttons)
        {
            let triggered = ui
                .buttons
                .iter()
                .find(|(btn, rel_cursor, _, _, _, _, _)| {
                    title_action_visible(active_page, &title, btn.0) && rel_cursor.cursor_over
                })
                .map(|(btn, _, _, _, _, _, _)| btn.0);
            if let Some(action) = triggered {
                menu.nav.consume_click();
                apply_title_action(
                    action,
                    &mut title,
                    &mut menu,
                    &mut lifecycle,
                    &mut exit,
                    left_held,
                );
            }
        }
    } else {
        key_events.clear();
        ime_events.clear();
    }

    let now_page = menu.active_page();
    if *prev_page == Some(UiPage::TitleNewWorld) && now_page == Some(UiPage::TitleMain) {
        title.error = None;
    }
    *prev_page = now_page;

    let want_ime = now_page == Some(UiPage::TitleNewWorld)
        && title.focused_field == InputField::Name
        && !menu.window_unfocused;
    if let Ok(mut win) = lifecycle.primary.single_mut()
        && win.ime_enabled != want_ime
    {
        win.ime_enabled = want_ime;
    }

    let now_visible = matches!(now_page, Some(UiPage::TitleMain | UiPage::TitleNewWorld));
    let visual_left_held = left_held && !menu.nav.await_left_release;
    sync_title_ui(
        &menu,
        &title,
        now_visible,
        visual_left_held,
        &mut last_route_key,
        &mut ui,
    );
}

fn handle_new_world_keys(
    keys: &ButtonInput<KeyCode>,
    key_events: &mut MessageReader<KeyboardInput>,
    ime_events: &mut MessageReader<Ime>,
    title: &mut TitleState,
    menu: &mut PauseMenuState,
    lifecycle: &mut WorldLifecycleParams,
    left_held: bool,
) {
    // 同帧先消费 IME 提交文本，确保随后到达的 Enter / Tab / Backspace 等按键作用于完整输入结果。
    for ev in ime_events.read() {
        if let Ime::Commit { value, .. } = ev {
            push_field_text(title.focused_field, title.active_input_mut(), value);
            title.error = None;
        }
    }

    let ctrl_held = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
    let mut submit = false;
    let mut cancel = false;

    for ev in key_events.read() {
        if ev.state != ButtonState::Pressed {
            continue;
        }
        if ev.logical_key == Key::Escape || ev.key_code == KeyCode::Escape {
            cancel = true;
            break;
        }
        if ev.logical_key == Key::Enter || ev.key_code == KeyCode::Enter {
            submit = true;
            break;
        }
        if ev.logical_key == Key::Tab || ev.key_code == KeyCode::Tab {
            title.focused_field = match title.focused_field {
                InputField::Name => InputField::Seed,
                InputField::Seed => InputField::Name,
            };
            continue;
        }
        if ev.logical_key == Key::Backspace || ev.key_code == KeyCode::Backspace {
            title.active_input_mut().pop();
            title.error = None;
            continue;
        }
        if ctrl_held {
            continue;
        }

        if let Some(ref text) = ev.text {
            push_field_text(title.focused_field, title.active_input_mut(), text);
            title.error = None;
        } else {
            match &ev.logical_key {
                Key::Character(s) => {
                    push_field_text(title.focused_field, title.active_input_mut(), s);
                    title.error = None;
                }
                Key::Space => {
                    push_field_text(title.focused_field, title.active_input_mut(), " ");
                    title.error = None;
                }
                _ => {}
            }
        }
    }

    if cancel {
        if menu.navigate_back(&mut lifecycle.cam_state, None, left_held) {
            title.error = None;
        }
    } else if submit {
        submit_new_world(title, menu, lifecycle, left_held);
    }
}

fn push_field_text(field: InputField, buf: &mut String, raw: &str) {
    match field {
        InputField::Name => {
            for ch in raw.chars() {
                if buf.chars().count() >= MAX_WORLD_DISPLAY_NAME_CHARS {
                    break;
                }
                if !ch.is_control() {
                    buf.push(ch);
                }
            }
        }
        InputField::Seed => {
            for ch in raw.chars() {
                if buf.len() >= MAX_SEED_INPUT_CHARS {
                    break;
                }
                if ch.is_ascii() && !ch.is_ascii_control() {
                    buf.push(ch);
                }
            }
        }
    }
}

fn apply_title_action(
    action: TitleAction,
    title: &mut TitleState,
    menu: &mut PauseMenuState,
    lifecycle: &mut WorldLifecycleParams,
    exit: &mut MessageWriter<AppExit>,
    left_held: bool,
) {
    match action {
        TitleAction::PlayRow(row) => {
            if let Some(summary) = title.row_world(row).cloned() {
                title.pending_delete = None;
                match &summary.health {
                    WorldHealth::Healthy { .. } => match inspect_world_health(&summary.path) {
                        Some(WorldHealth::Healthy { .. }) => {
                            title.error = None;
                            if let Err(err) = load_world(&summary.path, menu, lifecycle, left_held)
                            {
                                title.error = Some(err.message);
                                title.record_open_failure(&summary.path, err.confirmed_db_fault);
                                title.refresh_worlds(&lifecycle.data_paths.saves_dir());
                            } else {
                                title.confirmed_db_faults.remove(&summary.path);
                            }
                        }
                        Some(WorldHealth::Recoverable { reason }) => {
                            title.confirmed_db_faults.remove(&summary.path);
                            title.error = Some(format!(
                                "World '{}' needs metadata recovery before opening ({}). Click Recover to rebuild world.meta.",
                                sanitize_ascii_display(&summary.dir_name),
                                sanitize_ascii_display(&reason),
                            ));
                            title.refresh_worlds(&lifecycle.data_paths.saves_dir());
                        }
                        Some(WorldHealth::Faulted { reason }) => {
                            title.error = Some(format!(
                                "Cannot open faulted world '{}': {}",
                                sanitize_ascii_display(&summary.dir_name),
                                sanitize_ascii_display(&reason),
                            ));
                            title.refresh_worlds(&lifecycle.data_paths.saves_dir());
                        }
                        None => {
                            title.confirmed_db_faults.remove(&summary.path);
                            title.error = Some(format!(
                                "World '{}' is no longer available",
                                sanitize_ascii_display(&summary.dir_name),
                            ));
                            title.refresh_worlds(&lifecycle.data_paths.saves_dir());
                        }
                    },
                    WorldHealth::Recoverable { reason } => {
                        title.error = Some(format!(
                            "World '{}' needs metadata recovery before opening: {}",
                            sanitize_ascii_display(&summary.dir_name),
                            sanitize_ascii_display(reason),
                        ));
                    }
                    WorldHealth::Faulted { reason } => {
                        title.error = Some(format!(
                            "Cannot open faulted world '{}': {}",
                            sanitize_ascii_display(&summary.dir_name),
                            sanitize_ascii_display(reason),
                        ));
                    }
                }
            }
        }
        TitleAction::RecoverRow(row) => {
            if let Some(summary) = title.row_world(row).cloned() {
                title.pending_delete = None;
                match &summary.health {
                    WorldHealth::Recoverable { .. } | WorldHealth::Healthy { .. } => {
                        title.error = None;
                        if let Err(err) = load_world(&summary.path, menu, lifecycle, left_held) {
                            title.error = Some(err.message);
                            title.record_open_failure(&summary.path, err.confirmed_db_fault);
                            title.refresh_worlds(&lifecycle.data_paths.saves_dir());
                        } else {
                            title.confirmed_db_faults.remove(&summary.path);
                        }
                    }
                    WorldHealth::Faulted { reason } => {
                        title.error = Some(format!(
                            "Cannot recover faulted world '{}': {}",
                            sanitize_ascii_display(&summary.dir_name),
                            sanitize_ascii_display(reason),
                        ));
                    }
                }
            }
        }
        TitleAction::DeleteRow(row) => {
            if let Some(summary) = title.row_world(row) {
                title.pending_delete = Some(PendingDelete {
                    dir_name: summary.dir_name.clone(),
                    display_name: summary.display_name.clone(),
                    health: summary.health.clone(),
                });
                title.error = None;
            }
        }
        TitleAction::PrevPage => {
            title.page_index = title.page_index.saturating_sub(1);
            title.pending_delete = None;
        }
        TitleAction::NextPage => {
            let max_page = title.total_pages().saturating_sub(1);
            title.page_index = (title.page_index + 1).min(max_page);
            title.pending_delete = None;
        }
        TitleAction::ConfirmDelete => {
            if let Some(pending) = title.pending_delete.take() {
                let saves_dir = lifecycle.data_paths.saves_dir();
                if !title.verify_pending_delete_matches_disk(&saves_dir, &pending) {
                    title.refresh_worlds(&saves_dir);
                    title.error = Some(format!(
                        "World '{}' changed on disk; delete cancelled. Please confirm again.",
                        sanitize_ascii_display(&pending.display_name),
                    ));
                } else {
                    match delete_world_dir(&saves_dir, &pending.dir_name) {
                        Ok(()) => {
                            title.error = None;
                            title.refresh_worlds(&saves_dir);
                        }
                        Err(err) => {
                            title.error = Some(err);
                        }
                    }
                }
            }
        }
        TitleAction::CancelDelete => {
            title.pending_delete = None;
        }
        TitleAction::OpenNewWorld => {
            title.prepare_new_world(&lifecycle.data_paths.saves_dir());
            menu.goto_page(UiPage::TitleNewWorld, left_held);
        }
        TitleAction::OpenSettings => {
            title.pending_delete = None;
            title.error = None;
            menu.goto_page(UiPage::Settings, left_held);
        }
        TitleAction::Quit => {
            exit.write(AppExit::Success);
        }
        TitleAction::FocusField(field) => {
            title.focused_field = field;
        }
        TitleAction::CreateAndPlay => {
            submit_new_world(title, menu, lifecycle, left_held);
        }
        TitleAction::BackToList => {
            if menu.navigate_back(&mut lifecycle.cam_state, None, left_held) {
                title.error = None;
            }
        }
    }
}

fn submit_new_world(
    title: &mut TitleState,
    menu: &mut PauseMenuState,
    lifecycle: &mut WorldLifecycleParams,
    left_held: bool,
) {
    let valid_name = match normalize_world_display_name(&title.name_input) {
        Ok(name) => name,
        Err(err) => {
            title.error = Some(err);
            return;
        }
    };
    let seed = parse_seed_input(&title.seed_input);
    let default_player = match PlayerProfile::default().to_storage_bytes() {
        Ok(bytes) => bytes,
        Err(err) => {
            title.error = Some(err);
            return;
        }
    };
    let world_dir = match create_world_dir(
        &lifecycle.data_paths.saves_dir(),
        &valid_name,
        seed,
        lifecycle.base_registry.0.natural_palette(),
        lifecycle.base_registry.0.block_palette(),
        Some(&default_player),
    ) {
        Ok(dir) => dir,
        Err(err) => {
            title.error = Some(err);
            return;
        }
    };
    if let Err(err) = load_world(&world_dir, menu, lifecycle, left_held) {
        title.error = Some(err.message);
        title.record_open_failure(&world_dir, err.confirmed_db_fault);
        title.refresh_worlds(&lifecycle.data_paths.saves_dir());
        return;
    }
    title.confirmed_db_faults.remove(&world_dir);
    title.error = None;
}

fn load_world(
    world_dir: &Path,
    menu: &mut PauseMenuState,
    lifecycle: &mut WorldLifecycleParams,
    left_held: bool,
) -> Result<(), OpenWorldError> {
    if lifecycle.streamer_host.streamer.is_some() {
        release_active_world(lifecycle);
    }

    let (storage, meta, bound_registry) =
        open_world_storage(world_dir, &lifecycle.base_registry.0)?;
    let bound_arc = Arc::new(bound_registry);
    let raw_player = storage.load_player_state().map_err(|err| {
        let confirmed_db_fault =
            WorldStorage::is_confirmed_db_fault_error(&err).then(|| format_db_fault_reason(&err));
        OpenWorldError {
            message: format_io_save_error("Failed to load player profile from world.redb", &err),
            confirmed_db_fault,
        }
    })?;
    let profile = PlayerProfile::from_storage_bytes(raw_player.as_deref(), &bound_arc).map_err(
        |message| OpenWorldError {
            message: format!("Failed to load player profile from world.redb: {message}"),
            confirmed_db_fault: None,
        },
    )?;

    let interactive = lifecycle.cam_state.interactive;
    let look_sensitivity = lifecycle.cam_state.look_sensitivity;
    let mut next_cam = CameraState::from_pose(
        interactive,
        meta.player_pos,
        meta.player_yaw_pitch[0],
        meta.player_yaw_pitch[1],
    );
    next_cam.look_sensitivity = look_sensitivity;
    *lifecycle.cam_state = next_cam;

    if let Ok(mut tf) = lifecycle.fly_cam.single_mut() {
        tf.translation = lifecycle.cam_state.local_from_world(meta.player_pos);
        tf.rotation = Quat::from_euler(
            EulerRot::YXZ,
            lifecycle.cam_state.yaw,
            lifecycle.cam_state.pitch,
            0.0,
        );
    }

    let walk_mode = meta.walk_mode || profile.play_mode == PlayMode::Survival;
    *lifecycle.inventory = PlayerInventory::from_profile(profile);
    *lifecycle.player = PlayerState::from_meta(meta.player_pos, walk_mode);
    lifecycle.edit_state.set_registry(Arc::clone(&bound_arc));

    let atlas_slots = lifecycle
        .atlas_slots
        .as_deref()
        .map_or(&[][..], |s| s.0.as_slice());
    refresh_terrain_material(
        &lifecycle.shared_mat,
        &mut lifecycle.materials,
        lifecycle.terrain_globals.as_deref_mut(),
        &bound_arc,
        atlas_slots,
        lifecycle.cam_state.anchor,
    );

    lifecycle.sync.last_focus = None;
    lifecycle.sync.last_lod_max = None;
    let world_name = world_dir
        .file_name()
        .and_then(|n| n.to_str())
        .map(ToOwned::to_owned);
    lifecycle.sync.set_active_world(world_name, meta.seed);
    lifecycle
        .streamer_host
        .install_new(lifecycle.view_config.lod_max, Some(storage), &bound_arc);

    let mut win = lifecycle.primary.single_mut().ok();
    menu.enter_playing(&mut lifecycle.cam_state, win.as_deref_mut(), left_held);
    Ok(())
}

fn complete_saved_return_to_title(
    menu: &mut PauseMenuState,
    title: &mut TitleState,
    lifecycle: &mut WorldLifecycleParams,
    left_held: bool,
) {
    // Phase 2 (Teardown & Return to Title): Phase 1 already succeeded in the unified save gate.
    let shutdown_err = shutdown_saved_streamer(&mut lifecycle.streamer_host, None);
    finish_teardown_to_title(menu, title, lifecycle, left_held, shutdown_err);
}

fn discard_world_to_title(
    menu: &mut PauseMenuState,
    title: &mut TitleState,
    lifecycle: &mut WorldLifecycleParams,
    left_held: bool,
) {
    discard_active_streamer(&mut lifecycle.streamer_host, None);
    finish_teardown_to_title(menu, title, lifecycle, left_held, None);
}

fn finish_teardown_to_title(
    menu: &mut PauseMenuState,
    title: &mut TitleState,
    lifecycle: &mut WorldLifecycleParams,
    left_held: bool,
    title_error: Option<String>,
) {
    teardown_session_state(lifecycle);
    menu.goto_page(UiPage::TitleMain, left_held);
    lifecycle.cam_state.cursor_locked = false;
    lifecycle.cam_state.just_locked_this_frame = false;

    title.pending_delete = None;
    title.error = title_error;
    title.refresh_worlds(&lifecycle.data_paths.saves_dir());
}

fn release_active_world(lifecycle: &mut WorldLifecycleParams) {
    if let Some(streamer) = lifecycle.streamer_host.take_and_reset_channel() {
        let _ = save_and_shutdown_streamer(
            streamer,
            &lifecycle.cam_state,
            &lifecycle.player,
            lifecycle.fly_cam.single().ok(),
            Some(&lifecycle.inventory.profile),
        );
    }
    teardown_session_state(lifecycle);
}

fn teardown_session_state(lifecycle: &mut WorldLifecycleParams) {
    lifecycle.inventory.reset();

    lifecycle.sync.clear_all(&lifecycle.arena);
    if let Some(lv) = lifecycle.light_volume.as_deref_mut() {
        lv.reset_for_world_change();
    }
    lifecycle.telemetry.0.reset_gpu_mesh_counters();

    let interactive = lifecycle.cam_state.interactive;
    let look_sensitivity = lifecycle.cam_state.look_sensitivity;
    let mut reset_cam = CameraState::new(interactive);
    reset_cam.look_sensitivity = look_sensitivity;
    *lifecycle.cam_state = reset_cam;
    if let Ok(mut tf) = lifecycle.fly_cam.single_mut() {
        tf.translation = lifecycle
            .cam_state
            .local_from_world(CameraState::DEFAULT_SPAWN_POS);
        tf.rotation = Quat::from_euler(
            EulerRot::YXZ,
            CameraState::DEFAULT_YAW,
            CameraState::DEFAULT_PITCH,
            0.0,
        );
    }

    *lifecycle.player = PlayerState::default();
    lifecycle
        .edit_state
        .set_registry(Arc::clone(&lifecycle.base_registry.0));
    let atlas_slots = lifecycle
        .atlas_slots
        .as_deref()
        .map_or(&[][..], |s| s.0.as_slice());
    refresh_terrain_material(
        &lifecycle.shared_mat,
        &mut lifecycle.materials,
        lifecycle.terrain_globals.as_deref_mut(),
        &lifecycle.base_registry.0,
        atlas_slots,
        ChunkCoord::default(),
    );
}

#[inline]
fn title_action_visible(page: UiPage, title: &TitleState, action: TitleAction) -> bool {
    match page {
        UiPage::TitleMain => match action {
            TitleAction::PlayRow(i) => title.row_world(i).is_some_and(WorldSummary::is_healthy),
            TitleAction::RecoverRow(i) => {
                title.row_world(i).is_some_and(WorldSummary::is_recoverable)
            }
            TitleAction::DeleteRow(i) => title.row_world(i).is_some(),
            TitleAction::PrevPage | TitleAction::NextPage => title.worlds.len() > WORLDS_PER_PAGE,
            TitleAction::ConfirmDelete | TitleAction::CancelDelete => {
                title.pending_delete.is_some()
            }
            TitleAction::OpenNewWorld | TitleAction::OpenSettings | TitleAction::Quit => true,
            TitleAction::FocusField(_) | TitleAction::CreateAndPlay | TitleAction::BackToList => {
                false
            }
        },
        UiPage::TitleNewWorld => matches!(
            action,
            TitleAction::FocusField(_) | TitleAction::CreateAndPlay | TitleAction::BackToList
        ),
        UiPage::PauseMain
        | UiPage::Settings
        | UiPage::Inventory
        | UiPage::ItemContext
        | UiPage::RadialWheel => false,
    }
}

fn sync_title_ui(
    menu: &PauseMenuState,
    title: &TitleState,
    show_title: bool,
    left_held: bool,
    last_route_key: &mut Option<(Option<UiPage>, u64)>,
    ui: &mut TitleUiNodes,
) {
    let active_page = menu.active_page();
    let route_key = (active_page, menu.nav.route_epoch);
    let route_changed = *last_route_key != Some(route_key);
    *last_route_key = Some(route_key);

    if let Ok((mut node, mut vis)) = ui.overlay.single_mut() {
        set_flex_vis(&mut node, &mut vis, show_title);
    }

    for (region, mut node, mut vis) in &mut ui.regions {
        let active = show_title
            && match *region {
                TitleRegion::ListPage => active_page == Some(UiPage::TitleMain),
                TitleRegion::NewWorldPage => active_page == Some(UiPage::TitleNewWorld),
                TitleRegion::Row(idx) => {
                    active_page == Some(UiPage::TitleMain) && title.row_world(idx).is_some()
                }
                TitleRegion::EmptyHint => {
                    active_page == Some(UiPage::TitleMain) && title.worlds.is_empty()
                }
                TitleRegion::Pager => {
                    active_page == Some(UiPage::TitleMain) && title.worlds.len() > WORLDS_PER_PAGE
                }
                TitleRegion::ConfirmBar => {
                    active_page == Some(UiPage::TitleMain) && title.pending_delete.is_some()
                }
                TitleRegion::ErrorBanner => title.error.is_some(),
            };
        set_flex_vis(&mut node, &mut vis, active);
    }

    if show_title {
        let row_labels = if active_page == Some(UiPage::TitleMain) {
            build_row_display_labels(&title.worlds)
        } else {
            HashMap::new()
        };
        for (slot, mut text, mut color) in &mut ui.texts {
            match *slot {
                TitleTextSlot::Subtitle => {
                    let target = if active_page == Some(UiPage::TitleNewWorld) {
                        "Create a new world in your local saves directory"
                    } else {
                        "Select a world or create a new sandbox"
                    };
                    set_text(&mut text, target);
                }
                TitleTextSlot::RowName(idx) => {
                    if let Some(w) = title.row_world(idx) {
                        let clean_name = row_labels
                            .get(&w.dir_name)
                            .map_or_else(|| sanitize_ascii_display(&w.dir_name), String::clone);
                        match &w.health {
                            WorldHealth::Healthy { .. } => {
                                set_text(&mut text, &clean_name);
                                color.0 = TEXT_PRIMARY;
                            }
                            WorldHealth::Recoverable { .. } => {
                                set_text(&mut text, &format!("[RECOVER] {clean_name}"));
                                color.0 = TEXT_WARN;
                            }
                            WorldHealth::Faulted { .. } => {
                                set_text(&mut text, &format!("[FAULT] {clean_name}"));
                                color.0 = TEXT_ERROR;
                            }
                        }
                    }
                }
                TitleTextSlot::RowInfo(idx) => {
                    if let Some(w) = title.row_world(idx) {
                        let time_str = format_modified_utc(w.modified_secs);
                        match &w.health {
                            WorldHealth::Healthy { seed, .. } => {
                                let info = format!(
                                    "Healthy | Seed #{:08x} | {time_str}",
                                    (seed ^ (seed >> 32)) as u32
                                );
                                set_text(&mut text, &info);
                                color.0 = TEXT_MUTED;
                            }
                            WorldHealth::Recoverable { reason } => {
                                let clean_reason = truncate_ascii_with_ellipsis(
                                    &sanitize_ascii_display(reason),
                                    44,
                                );
                                let info = format!("Recoverable: {clean_reason} | {time_str}");
                                set_text(&mut text, &info);
                                color.0 = TEXT_WARN;
                            }
                            WorldHealth::Faulted { reason } => {
                                let clean_reason = truncate_ascii_with_ellipsis(
                                    &sanitize_ascii_display(reason),
                                    44,
                                );
                                let info = format!("Fault: {clean_reason} | {time_str}");
                                set_text(&mut text, &info);
                                color.0 = TEXT_WARN;
                            }
                        }
                    }
                }
                TitleTextSlot::PageInfo => {
                    let info = format!("Page {} / {}", title.page_index + 1, title.total_pages());
                    set_text(&mut text, &info);
                }
                TitleTextSlot::DeletePrompt => {
                    if let Some(ref pending) = title.pending_delete {
                        let clean_name = row_labels.get(&pending.dir_name).map_or_else(
                            || sanitize_ascii_display(&pending.display_name),
                            String::clone,
                        );
                        set_text(&mut text, &format!("Delete \"{clean_name}\"?"));
                    }
                }
                TitleTextSlot::NameField => {
                    let focused = title.focused_field == InputField::Name;
                    let safe_input = sanitize_ascii_display(&title.name_input);
                    if focused {
                        set_text(&mut text, &format!("{safe_input}_"));
                        color.0 = TEXT_PRIMARY;
                    } else if safe_input.is_empty() {
                        set_text(&mut text, "Enter world name...");
                        color.0 = TEXT_MUTED;
                    } else {
                        set_text(&mut text, &safe_input);
                        color.0 = TEXT_PRIMARY;
                    }
                }
                TitleTextSlot::SeedField => {
                    let focused = title.focused_field == InputField::Seed;
                    if focused {
                        set_text(&mut text, &format!("{}_", title.seed_input));
                        color.0 = TEXT_PRIMARY;
                    } else if title.seed_input.is_empty() {
                        set_text(&mut text, "Random (time-based)");
                        color.0 = TEXT_MUTED;
                    } else {
                        set_text(&mut text, &title.seed_input);
                        color.0 = TEXT_PRIMARY;
                    }
                }
                TitleTextSlot::ErrorText => {
                    if let Some(ref err) = title.error {
                        set_text(&mut text, &sanitize_ascii_display(err));
                    }
                }
            }
        }
    }

    for (btn, mut rel_cursor, mut bg, mut border, mut node, mut vis, field_box) in &mut ui.buttons {
        match btn.0 {
            TitleAction::PlayRow(idx) => {
                let show_play = active_page == Some(UiPage::TitleMain)
                    && title.row_world(idx).is_some_and(WorldSummary::is_healthy);
                set_flex_vis(&mut node, &mut vis, show_play);
            }
            TitleAction::RecoverRow(idx) => {
                let show_recover = active_page == Some(UiPage::TitleMain)
                    && title
                        .row_world(idx)
                        .is_some_and(WorldSummary::is_recoverable);
                set_flex_vis(&mut node, &mut vis, show_recover);
            }
            _ => {}
        }
        let visible = active_page.is_some_and(|p| title_action_visible(p, title, btn.0));
        if route_changed || !visible {
            *rel_cursor = RelativeCursorPosition::default();
        }
        if !show_title {
            continue;
        }
        if let Some(field) = field_box {
            let active = title.focused_field == field.0;
            let next_border = BorderColor::all(if active {
                ACCENT_BORDER
            } else if rel_cursor.cursor_over {
                BTN_HOVER_BORDER
            } else {
                BTN_BORDER
            });
            if *border != next_border {
                *border = next_border;
            }
            continue;
        }

        let hovered = visible && rel_cursor.cursor_over;
        let pressed = hovered && left_held;
        if matches!(btn.0, TitleAction::RecoverRow(_)) {
            let next_bg = if pressed {
                BTN_PRESS_BG
            } else if hovered {
                RECOVER_HOVER_BG
            } else {
                RECOVER_BG
            };
            if bg.0 != next_bg {
                bg.0 = next_bg;
            }
            let next_border = BorderColor::all(RECOVER_BORDER);
            if *border != next_border {
                *border = next_border;
            }
            continue;
        }
        let tone = match btn.0 {
            TitleAction::DeleteRow(_) | TitleAction::ConfirmDelete | TitleAction::Quit => {
                ButtonTone::Danger
            }
            TitleAction::PlayRow(_) | TitleAction::OpenNewWorld | TitleAction::CreateAndPlay => {
                ButtonTone::Accent
            }
            _ => ButtonTone::Normal,
        };
        apply_button_style(tone, hovered, pressed, &mut bg, &mut border);
    }
}

fn build_row_display_labels(worlds: &[WorldSummary]) -> HashMap<String, String> {
    let mut labels: Vec<String> = worlds
        .iter()
        .map(|w| {
            let source = match &w.health {
                WorldHealth::Healthy { .. } => w.display_name.as_str(),
                WorldHealth::Recoverable { .. } | WorldHealth::Faulted { .. } => {
                    w.dir_name.as_str()
                }
            };
            sanitize_ascii_display(source)
        })
        .collect();

    let mut has_dir_suffix = vec![false; worlds.len()];
    loop {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for label in &labels {
            *counts.entry(label.as_str()).or_insert(0) += 1;
        }
        let dup_indices: Vec<usize> = labels
            .iter()
            .enumerate()
            .filter(|(_, label)| counts.get(label.as_str()).copied().unwrap_or(0) > 1)
            .map(|(i, _)| i)
            .collect();
        if dup_indices.is_empty() {
            break;
        }
        let mut progressed = false;
        for &i in &dup_indices {
            if !has_dir_suffix[i] {
                labels[i] = format!(
                    "{} [{}]",
                    labels[i],
                    sanitize_ascii_display(&worlds[i].dir_name)
                );
                has_dir_suffix[i] = true;
                progressed = true;
            }
        }
        if !progressed {
            for (ord, i) in dup_indices.into_iter().enumerate() {
                labels[i] = format!("{} #{}", labels[i], ord + 1);
            }
            break;
        }
    }

    worlds
        .iter()
        .zip(labels)
        .map(|(w, label)| (w.dir_name.clone(), label))
        .collect()
}

fn sanitize_ascii_display(raw: &str) -> String {
    if raw.bytes().all(|b| b.is_ascii() && !b.is_ascii_control()) {
        return raw.to_owned();
    }
    raw.chars()
        .map(|ch| {
            if ch.is_ascii() && !ch.is_ascii_control() {
                ch
            } else {
                '?'
            }
        })
        .collect()
}

fn truncate_ascii_with_ellipsis(text: &str, max_len: usize) -> String {
    if text.len() <= max_len {
        return text.to_owned();
    }
    if max_len <= 3 {
        return ".".repeat(max_len);
    }
    format!("{}...", &text[..max_len - 3])
}

fn format_modified_utc(secs: u64) -> String {
    if secs == 0 {
        return "Unknown".to_owned();
    }
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;

    // Howard Hinnant civil-from-days conversion (proleptic Gregorian calendar, UTC).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02} UTC")
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use bevy::app::TaskPoolPlugin;
    use bevy::gizmos::config::{DefaultGizmoConfigGroup, GizmoConfig, GizmoConfigStore};
    use bevy::gizmos::gizmos::GizmoStorage;
    use bevy::input::mouse::MouseWheel;
    use bevy::window::{CursorOptions, PresentMode, WindowFocused, WindowResolution};
    use bevy::winit::UpdateMode;
    use voxel::{BlockId, ChunkCoord, LocalPos};

    use super::*;
    use crate::editing::{CrosshairRoot, EditingPlugin};
    use crate::hud::{HudPanel, HudPlugin};
    use crate::menu::{GameMode, MenuAction, MenuButton, MenuPlugin, SaveExitTarget};
    use crate::persist::{PersistExitGuard, PersistExitPlugin};
    use crate::player::PlayerPlugin;
    use renderer::camera::{CameraPlugin, RenderScaleCompositeCamera};
    use renderer::world_sync::WorldSyncPlugin;

    struct TempSavesGuard(PathBuf);

    impl TempSavesGuard {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let data_root = std::env::temp_dir().join(format!(
                "verdantor_client_title_{tag}_{}_{id}",
                std::process::id()
            ));
            let saves = data_root.join("saves");
            let _ = fs::remove_dir_all(&data_root);
            fs::create_dir_all(&saves).unwrap();
            Self(saves)
        }
    }

    impl Drop for TempSavesGuard {
        fn drop(&mut self) {
            if let Some(root) = self.0.parent() {
                let _ = fs::remove_dir_all(root);
            }
        }
    }

    fn setup_title_test_app(saves_root: PathBuf) -> (App, Entity) {
        assert_eq!(
            saves_root.file_name(),
            Some(std::ffi::OsStr::new("saves")),
            "title test fixture must use <data_root>/saves layout"
        );
        let data_root = saves_root
            .parent()
            .expect("saves dir must have temp data root parent")
            .to_path_buf();
        let mut app = App::new();
        let mut gizmo_store = GizmoConfigStore::default();
        gizmo_store.insert(GizmoConfig::default(), DefaultGizmoConfigGroup);
        app.add_plugins(TaskPoolPlugin::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<bevy::input::mouse::AccumulatedMouseMotion>()
            .init_resource::<Time>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<TerrainMaterial>>()
            .insert_resource(gizmo_store)
            .init_resource::<GizmoStorage<DefaultGizmoConfigGroup, ()>>()
            .insert_resource(SharedTerrainMaterial(Handle::default()))
            .add_message::<WindowFocused>()
            .add_message::<MouseWheel>()
            .add_message::<KeyboardInput>()
            .add_message::<AppExit>()
            .insert_resource(ViewConfig {
                radius_chunks: 1,
                lod_max: 0,
                ..default()
            })
            .insert_resource(CameraState::new(true))
            .insert_resource(PauseMenuState::for_mode(GameMode::Title))
            .insert_resource(LocalDataPaths::from_root(data_root))
            .insert_resource(BaseContentRegistry::default());

        let window = app
            .world_mut()
            .spawn((
                PrimaryWindow,
                Window {
                    focused: true,
                    present_mode: PresentMode::AutoVsync,
                    resolution: WindowResolution::new(1280, 720),
                    ..default()
                },
                CursorOptions::default(),
            ))
            .id();

        let content = Arc::clone(&app.world().resource::<BaseContentRegistry>().0);
        app.add_plugins((
            WorldSyncPlugin {
                burst_load_budget: false,
                lod_max: 0,
                load_initial_world: false,
                storage: None,
                content,
            },
            CameraPlugin,
            PlayerPlugin,
            EditingPlugin,
            HudPlugin { enabled: true },
            MenuPlugin,
            TitlePlugin,
            PersistExitPlugin,
        ));
        app.update();
        (app, window)
    }

    fn click_title(app: &mut App, action: TitleAction) {
        let world = app.world_mut();
        let mut q = world.query::<(&TitleButton, &mut RelativeCursorPosition)>();
        for (btn, mut rel) in q.iter_mut(world) {
            rel.cursor_over = btn.0 == action;
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
    }

    fn click_menu(app: &mut App, action: MenuAction) {
        let world = app.world_mut();
        let mut q = world.query::<(&MenuButton, &mut RelativeCursorPosition)>();
        for (btn, mut rel) in q.iter_mut(world) {
            rel.cursor_over = btn.0 == action;
        }
        world
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Left);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
    }

    fn assert_page_exclusivity(app: &mut App, expected: Option<UiPage>) {
        let world = app.world_mut();
        let show_title = matches!(expected, Some(UiPage::TitleMain | UiPage::TitleNewWorld));
        let show_pause = matches!(expected, Some(UiPage::PauseMain | UiPage::Settings));
        let (title_node, title_vis) = world
            .query_filtered::<(&Node, &Visibility), With<TitleOverlay>>()
            .single(world)
            .unwrap();
        assert_eq!(
            title_node.display,
            if show_title {
                Display::Flex
            } else {
                Display::None
            }
        );
        assert_eq!(
            *title_vis,
            if show_title {
                Visibility::Inherited
            } else {
                Visibility::Hidden
            }
        );

        let mut list_vis_q = world.query::<(&TitleRegion, &Node, &Visibility)>();
        for (region, node, vis) in list_vis_q.iter(world) {
            let active_region = match *region {
                TitleRegion::ListPage => Some(expected == Some(UiPage::TitleMain)),
                TitleRegion::NewWorldPage => Some(expected == Some(UiPage::TitleNewWorld)),
                _ => None,
            };
            if let Some(active) = active_region {
                assert_eq!(
                    node.display,
                    if active { Display::Flex } else { Display::None }
                );
                assert_eq!(
                    *vis,
                    if active {
                        Visibility::Inherited
                    } else {
                        Visibility::Hidden
                    }
                );
            }
        }
        assert_eq!(
            show_pause,
            matches!(
                world.resource::<PauseMenuState>().active_page(),
                Some(UiPage::PauseMain | UiPage::Settings)
            )
        );
    }

    fn press_key(app: &mut App, key: KeyCode) {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(key);
        app.update();
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.release(key);
        keys.clear();
    }

    fn step_until_world_settled(app: &mut App) {
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        while std::time::Instant::now() < deadline {
            app.update();
            let sync = app.world().resource::<WorldSyncState>();
            if sync.is_settled() && sync.visible_mesh_count() > 0 {
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let sync = app.world().resource::<WorldSyncState>();
        panic!(
            "世界未在超时时间内流式就绪: settled={}, visible={}, stats={:?}",
            sync.is_settled(),
            sync.visible_mesh_count(),
            sync.stats()
        );
    }

    #[test]
    fn title_cold_start_idle_zero_chunks_and_settings_back_returns_to_title() {
        let guard = TempSavesGuard::new("idle");
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        {
            let world = app.world_mut();
            assert_eq!(world.resource::<PauseMenuState>().mode, GameMode::Title);
            assert!(world.non_send::<StreamerHost>().streamer.is_none());
            assert_eq!(
                world
                    .resource::<renderer::arena::SharedTerrainArena>()
                    .stats_snapshot()
                    .active_slots,
                0
            );
            assert_eq!(world.resource::<Assets<Mesh>>().len(), 0);
            let (fly_cam, fly_default) = world
                .query_filtered::<(&Camera, Has<IsDefaultUiCamera>), With<FlyCamera>>()
                .single(world)
                .unwrap();
            assert!(fly_cam.is_active);
            assert!(fly_default);
            let (composite_cam, composite_default) = world
                .query_filtered::<(&Camera, Has<IsDefaultUiCamera>), With<RenderScaleCompositeCamera>>()
                .single(world)
                .unwrap();
            assert!(!composite_cam.is_active);
            assert!(!composite_default);
            assert_eq!(
                world
                    .query_filtered::<Entity, (With<Camera>, With<IsDefaultUiCamera>)>()
                    .iter(world)
                    .count(),
                1
            );
            assert_eq!(
                world.resource::<bevy::winit::WinitSettings>().focused_mode,
                UpdateMode::Reactive {
                    wait: Duration::from_millis(100),
                    react_to_device_events: false,
                    react_to_user_events: true,
                    react_to_window_events: true,
                }
            );
            assert_eq!(
                *world
                    .query_filtered::<&Visibility, With<CrosshairRoot>>()
                    .single(world)
                    .unwrap(),
                Visibility::Hidden
            );
            assert_eq!(
                *world
                    .query_filtered::<&Visibility, With<HudPanel>>()
                    .single(world)
                    .unwrap(),
                Visibility::Hidden
            );
        }

        // Title -> Settings -> Back 按钮 & Esc 均准确回到 TitleMain，且隐藏页保持 Display::None。
        click_title(&mut app, TitleAction::OpenSettings);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::Settings)
        );
        assert_eq!(
            app.world().resource::<PauseMenuState>().settings_return,
            UiPage::TitleMain
        );
        assert_page_exclusivity(&mut app, Some(UiPage::Settings));
        assert!(
            app.world_mut()
                .query::<(&TitleButton, &RelativeCursorPosition)>()
                .iter(app.world())
                .all(|(_, rel)| !rel.cursor_over)
        );

        click_menu(&mut app, MenuAction::Back);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleMain)
        );
        assert_page_exclusivity(&mut app, Some(UiPage::TitleMain));

        // 再次进入 Settings 并通过 Esc 返回，再进 NewWorld 通过 Back/Esc 返回，均走同一回退逻辑。
        click_title(&mut app, TitleAction::OpenSettings);
        press_key(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleMain)
        );
        click_title(&mut app, TitleAction::OpenNewWorld);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleNewWorld)
        );
        assert_page_exclusivity(&mut app, Some(UiPage::TitleNewWorld));
        click_title(&mut app, TitleAction::BackToList);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleMain)
        );
        click_title(&mut app, TitleAction::OpenNewWorld);
        press_key(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleMain)
        );
    }

    fn create_test_world(
        root: &Path,
        name: &str,
        seed: u64,
        reg: &ContentRegistry,
    ) -> Result<PathBuf, String> {
        create_world_dir(
            root,
            name,
            seed,
            reg.natural_palette(),
            reg.block_palette(),
            None,
        )
    }

    #[test]
    fn save_and_title_after_play_row_blocks_same_and_next_frame_click_through() {
        let guard = TempSavesGuard::new("anti_click_through");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        create_test_world(&guard.0, "world-1", 42, &base_reg).unwrap();
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        // 从世界列表 PlayRow(0) 进入世界，再按 Esc 打开暂停菜单。
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_some());
        press_key(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::PauseMain)
        );

        // 1. 同帧穿透防御：Save & Title 与底下 PlayRow(0) 同时处于悬停并触发点击 -> 稳留 TitleMain。
        {
            let world = app.world_mut();
            let mut m_q = world.query::<(&MenuButton, &mut RelativeCursorPosition)>();
            for (btn, mut rel) in m_q.iter_mut(world) {
                rel.cursor_over = btn.0 == MenuAction::SaveAndTitle;
            }
            let mut t_q = world.query::<(&TitleButton, &mut RelativeCursorPosition)>();
            for (btn, mut rel) in t_q.iter_mut(world) {
                rel.cursor_over = btn.0 == TitleAction::PlayRow(0);
            }
            world
                .resource_mut::<ButtonInput<MouseButton>>()
                .press(MouseButton::Left);
        }
        app.update();
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleMain)
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert_page_exclusivity(&mut app, Some(UiPage::TitleMain));

        // 2. 跨帧长按未松防御：左键仍处于按住态且指针落在 PlayRow(0) -> 不触发且不显示按下高亮。
        {
            let world = app.world_mut();
            world.resource_mut::<ButtonInput<MouseButton>>().clear();
            let mut t_q = world.query::<(&TitleButton, &mut RelativeCursorPosition)>();
            for (btn, mut rel) in t_q.iter_mut(world) {
                rel.cursor_over = btn.0 == TitleAction::PlayRow(0);
            }
        }
        app.update();
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleMain)
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        let play_bg = app
            .world_mut()
            .query::<(&TitleButton, &BackgroundColor)>()
            .iter(app.world())
            .find(|(btn, _)| btn.0 == TitleAction::PlayRow(0))
            .unwrap()
            .1
            .0;
        assert_ne!(play_bg, BTN_PRESS_BG);

        // 3. 松开左键当帧仍留在 TitleMain；直到全新按下才进入世界。
        {
            let world = app.world_mut();
            let mut mb = world.resource_mut::<ButtonInput<MouseButton>>();
            mb.clear();
            mb.release(MouseButton::Left);
        }
        app.update();
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleMain)
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());

        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_some());
    }

    #[test]
    fn world_switch_clears_all_residues_and_restores_saved_world_losslessly() {
        let guard = TempSavesGuard::new("switch");
        let (mut app, window) = setup_title_test_app(guard.0.clone());

        // 1. 创建世界 A (默认 world-1，固定种子 "a" 避免随机构造地形偶发悬崖/洞顶影响射线落点) 并放砖 + 旋转视角。
        click_title(&mut app, TitleAction::OpenNewWorld);
        app.world_mut().resource_mut::<TitleState>().seed_input = "a".to_owned();
        click_title(&mut app, TitleAction::CreateAndPlay);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(app.world().resource::<CameraState>().just_locked_this_frame);
        step_until_world_settled(&mut app);
        {
            let world = app.world_mut();
            let reg = Arc::clone(&world.resource::<BaseContentRegistry>().0);
            let mut inv = world.resource_mut::<PlayerInventory>();
            inv.profile.play_mode = PlayMode::Creative;
            assert_eq!(inv.profile.inventory.add_item("core:brick", 14, &reg), 0);
            let _ = inv.profile.dock.bind_type(
                0,
                "core:grass",
                world::PlacementContext::new(
                    world::MaterialForm::Block,
                    world::PlacementShape::Single,
                    1,
                    0,
                ),
            );
            let _ = inv.profile.dock.bind_type(
                2,
                "core:brick",
                world::PlacementContext::new(
                    world::MaterialForm::Block,
                    world::PlacementShape::Wall,
                    2,
                    1,
                ),
            );
            world.resource_mut::<PlayerState>().mode = crate::player::MoveMode::Fly;
        }

        let brick_voxel = {
            let world = app.world_mut();
            let hit = world
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .unwrap();
            let place = hit.place_voxel;
            world.resource_mut::<CameraState>().yaw = 0.42;
            let mut tf = world
                .query_filtered::<&mut Transform, With<FlyCamera>>()
                .single_mut(world)
                .unwrap();
            tf.translation = Vec3::new(8.25, hit.point_m[1] + 4.0, 8.25);
            tf.look_at(Vec3::new(8.25, hit.point_m[1], 8.25), Vec3::NEG_Z);
            place
        };
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .reset_all();

        let b_cc = ChunkCoord::from_world_voxel(brick_voxel[0], brick_voxel[1], brick_voxel[2]);
        let b_lp = LocalPos::from_world_voxel(brick_voxel[0], brick_voxel[1], brick_voxel[2]);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(b_cc)
                .unwrap()
                .get(b_lp.index())
                .block,
            BlockId(1)
        );

        // 2. Esc -> Save & Title：断言零实体、零网格、Streamer 为 None，且世界 A 已落盘。
        press_key(&mut app, KeyCode::Escape);
        click_menu(&mut app, MenuAction::SaveAndTitle);

        {
            let world = app.world_mut();
            assert_eq!(world.resource::<PauseMenuState>().mode, GameMode::Title);
            assert!(world.non_send::<StreamerHost>().streamer.is_none());
            assert_eq!(
                world
                    .resource::<renderer::arena::SharedTerrainArena>()
                    .stats_snapshot()
                    .active_slots,
                0
            );
            assert_eq!(world.resource::<Assets<Mesh>>().len(), 0);
            assert_eq!(world.resource::<WorldSyncState>().visible_mesh_count(), 0);
            let dir_a = &world.resource::<TitleState>().worlds[0];
            assert!(storage::is_date_crockford_world_dir_name(&dir_a.dir_name));
            assert_eq!(dir_a.display_name, "world-1");
            assert!(dir_a.is_healthy());
            assert!(
                !guard.0.join(&dir_a.dir_name).join("player.toml").exists(),
                "保存并退回标题后磁盘不得生成 player.toml"
            );
        }

        // 3. 创建并进入世界 B (seed="b")，断言不含世界 A 的砖块。
        click_title(&mut app, TitleAction::OpenNewWorld);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleNewWorld)
        );
        click_title(&mut app, TitleAction::FocusField(InputField::Seed));
        assert_eq!(
            app.world().resource::<TitleState>().focused_field,
            InputField::Seed
        );
        app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::KeyB,
            logical_key: Key::Character("b".into()),
            state: ButtonState::Pressed,
            text: Some("b".into()),
            repeat: false,
            window,
        });
        click_title(&mut app, TitleAction::CreateAndPlay);
        assert_eq!(app.world().resource::<TitleState>().error, None);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_some());
        step_until_world_settled(&mut app);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(b_cc)
                .unwrap()
                .get(b_lp.index())
                .block,
            BlockId(0)
        );

        // 4. Save & Title -> 重开世界 A，断言砖块与保存的 yaw 无损恢复；同时验证删盘二次确认。
        press_key(&mut app, KeyCode::Escape);
        click_menu(&mut app, MenuAction::SaveAndTitle);

        let dir_a_name = app
            .world()
            .resource::<TitleState>()
            .worlds
            .iter()
            .find(|w| w.display_name == "world-1")
            .unwrap()
            .dir_name
            .clone();
        let row_world2 = app
            .world()
            .resource::<TitleState>()
            .worlds
            .iter()
            .position(|w| w.display_name == "world-2")
            .unwrap();
        let dir_b_name = app.world().resource::<TitleState>().worlds[row_world2]
            .dir_name
            .clone();
        assert!(storage::is_date_crockford_world_dir_name(&dir_b_name));
        assert_ne!(dir_a_name, dir_b_name);
        click_title(&mut app, TitleAction::DeleteRow(row_world2));
        assert_eq!(
            app.world()
                .resource::<TitleState>()
                .pending_delete
                .as_ref()
                .map(|p| p.dir_name.as_str()),
            Some(dir_b_name.as_str())
        );
        click_title(&mut app, TitleAction::CancelDelete);
        assert!(
            app.world()
                .resource::<TitleState>()
                .pending_delete
                .is_none()
        );
        assert!(guard.0.join(&dir_b_name).exists());
        click_title(&mut app, TitleAction::DeleteRow(row_world2));
        click_title(&mut app, TitleAction::ConfirmDelete);
        assert!(!guard.0.join(&dir_b_name).exists());
        assert_eq!(app.world().resource::<TitleState>().worlds.len(), 1);

        click_title(&mut app, TitleAction::PlayRow(0));
        step_until_world_settled(&mut app);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(b_cc)
                .unwrap()
                .get(b_lp.index())
                .block,
            BlockId(1)
        );
        assert!((app.world().resource::<CameraState>().yaw - 0.42).abs() < 1e-5);
        let restored_profile = &app.world().resource::<PlayerInventory>().profile;
        assert_eq!(restored_profile.play_mode, PlayMode::Creative);
        assert_eq!(restored_profile.inventory.total_count("core:brick"), 14);
        assert_eq!(
            restored_profile.dock.entry(2).unwrap().context,
            world::PlacementContext::new(
                world::MaterialForm::Block,
                world::PlacementShape::Wall,
                2,
                1,
            )
        );
        assert!(!guard.0.join(&dir_a_name).join("player.toml").exists());
    }

    #[test]
    fn title_ui_shows_faulted_worlds_blocks_play_allows_delete_and_uses_pure_ascii() {
        assert_eq!(format_modified_utc(0), "Unknown");
        assert_eq!(format_modified_utc(1_700_000_000), "2023-11-14 22:13 UTC");

        let guard = TempSavesGuard::new("fault_ui");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        let healthy_dir = create_test_world(&guard.0, "good-world", 123, &base_reg).unwrap();
        let healthy_dir_name = healthy_dir
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        assert!(storage::is_date_crockford_world_dir_name(&healthy_dir_name));
        let corrupt_dir = guard.0.join("bad-meta");
        fs::create_dir_all(&corrupt_dir).unwrap();
        fs::write(corrupt_dir.join("world.meta"), b"CORRUPT").unwrap();
        let missing_meta_dir = guard.0.join("orphan-log");
        fs::create_dir_all(&missing_meta_dir).unwrap();
        fs::write(missing_meta_dir.join("chunks.log"), b"VDRC").unwrap();
        let diag_dir = guard.0.join("diagnostics");
        fs::create_dir_all(&diag_dir).unwrap();
        fs::write(diag_dir.join("diag-1.toml"), "fps = 60\n").unwrap();

        let t_good = std::time::UNIX_EPOCH + Duration::from_secs(1_700_000_500);
        let t_bad = std::time::UNIX_EPOCH + Duration::from_secs(1_700_000_300);
        let t_orphan = std::time::UNIX_EPOCH + Duration::from_secs(1_700_000_100);
        fs::OpenOptions::new()
            .write(true)
            .open(healthy_dir.join("world.meta"))
            .unwrap()
            .set_modified(t_good)
            .unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(corrupt_dir.join("world.meta"))
            .unwrap()
            .set_modified(t_bad)
            .unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(missing_meta_dir.join("chunks.log"))
            .unwrap()
            .set_modified(t_orphan)
            .unwrap();

        let (mut app, _) = setup_title_test_app(guard.0.clone());

        {
            let world = app.world_mut();
            let worlds = &world.resource::<TitleState>().worlds;
            assert_eq!(worlds.len(), 3);
            assert_eq!(worlds[0].dir_name, healthy_dir_name);
            assert_eq!(worlds[0].display_name, "good-world");
            assert!(worlds[0].is_healthy());
            assert_eq!(worlds[1].dir_name, "bad-meta");
            assert!(!worlds[1].is_healthy());
            assert_eq!(worlds[2].dir_name, "orphan-log");
            assert!(!worlds[2].is_healthy());

            // 全部 Title UI 文本必须保持纯 ASCII，且不出现旧的 saved chunks 字段。
            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                assert!(text.0.is_ascii(), "Non-ASCII UI text: {:?}", text.0);
                assert!(!text.0.contains("saved chunks"));
                match *slot {
                    TitleTextSlot::RowName(0) => assert_eq!(text.0, "good-world"),
                    TitleTextSlot::RowInfo(0) => {
                        assert!(text.0.contains("Healthy"));
                        assert!(text.0.contains("Seed #"));
                        assert!(text.0.contains("UTC"));
                    }
                    TitleTextSlot::RowName(1) => assert_eq!(text.0, "[FAULT] bad-meta"),
                    TitleTextSlot::RowInfo(1) => {
                        assert!(text.0.starts_with("Fault: "));
                        assert!(text.0.contains("UTC"));
                    }
                    TitleTextSlot::RowName(2) => assert_eq!(text.0, "[FAULT] orphan-log"),
                    TitleTextSlot::RowInfo(2) => {
                        assert!(text.0.contains("Missing world.meta"));
                    }
                    _ => {}
                }
            }

            // 健康档显示 Play/Delete；坏档隐藏 Play 但保留 Delete。
            let mut btn_q = world.query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(world) {
                match btn.0 {
                    TitleAction::PlayRow(0) => {
                        assert_eq!(node.display, Display::Flex);
                        assert_eq!(*vis, Visibility::Inherited);
                    }
                    TitleAction::PlayRow(1) | TitleAction::PlayRow(2) => {
                        assert_eq!(node.display, Display::None);
                        assert_eq!(*vis, Visibility::Hidden);
                    }
                    _ => {}
                }
            }
        }

        // 点击坏档 PlayRow(1) 绝不会启动世界或崩溃。
        click_title(&mut app, TitleAction::PlayRow(1));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());

        // 即使直接触发动作也必须显式拒绝并记录错误。
        {
            let mut sys = bevy::ecs::system::SystemState::<(
                ResMut<TitleState>,
                ResMut<PauseMenuState>,
                WorldLifecycleParams,
                MessageWriter<AppExit>,
            )>::new(app.world_mut());
            let (mut title, mut menu, mut lifecycle, mut exit) =
                sys.get_mut(app.world_mut()).unwrap();
            apply_title_action(
                TitleAction::PlayRow(1),
                &mut title,
                &mut menu,
                &mut lifecycle,
                &mut exit,
                false,
            );
            assert!(
                title
                    .error
                    .as_deref()
                    .is_some_and(|e| e.contains("faulted"))
            );
        }

        // 允许对缺失 world.meta 的坏档执行二次确认删除。
        click_title(&mut app, TitleAction::DeleteRow(2));
        assert_eq!(
            app.world()
                .resource::<TitleState>()
                .pending_delete
                .as_ref()
                .map(|p| p.dir_name.as_str()),
            Some("orphan-log")
        );
        click_title(&mut app, TitleAction::ConfirmDelete);
        assert!(!missing_meta_dir.exists());
        assert_eq!(app.world().resource::<TitleState>().worlds.len(), 2);

        // 也允许删除损坏 world.meta 的坏档。
        click_title(&mut app, TitleAction::DeleteRow(1));
        click_title(&mut app, TitleAction::ConfirmDelete);
        assert!(!corrupt_dir.exists());
        assert_eq!(app.world().resource::<TitleState>().worlds.len(), 1);

        // 健康存档仍可正常游玩。
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_some());
    }

    #[test]
    fn save_and_title_failure_preserves_session_and_retry_save_persists_losslessly() {
        let guard = TempSavesGuard::new("two_phase_retry");
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        click_title(&mut app, TitleAction::OpenNewWorld);
        app.world_mut().resource_mut::<TitleState>().seed_input = "a".to_owned();
        click_title(&mut app, TitleAction::CreateAndPlay);
        step_until_world_settled(&mut app);

        let world_dir = storage::list_worlds(&guard.0)
            .into_iter()
            .find(|w| w.display_name == "world-1")
            .unwrap()
            .path;
        let brick_voxel = {
            let world = app.world_mut();
            let reg = Arc::clone(&world.resource::<BaseContentRegistry>().0);
            let mut inv = world.resource_mut::<PlayerInventory>();
            inv.profile.play_mode = PlayMode::Creative;
            assert_eq!(inv.profile.inventory.add_item("core:brick", 5, &reg), 0);
            world.resource_mut::<PlayerState>().mode = crate::player::MoveMode::Walk;
            world.resource_mut::<CameraState>().yaw = 0.63;

            let hit = world
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .unwrap();
            let place = hit.place_voxel;
            let brick_id = reg.block_id_by_name("core:brick").unwrap();
            let out = world
                .non_send_mut::<StreamerHost>()
                .streamer
                .as_mut()
                .unwrap()
                .edit_block(place, brick_id);
            assert_eq!(out.modified_voxels, 1);
            (place, brick_id)
        };
        let (edited_vox, brick_id) = brick_voxel;
        let b_cc = ChunkCoord::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        let b_lp = LocalPos::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);

        let terrain_count_before = app
            .world()
            .resource::<WorldSyncState>()
            .visible_mesh_count();
        assert!(terrain_count_before > 0);

        press_key(&mut app, KeyCode::Escape);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Paused
        );

        // Inject a pre-commit failure via non-finite camera position so Phase 1 atomic snapshot fails.
        let orig_y = {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = cam_q.single_mut(world).expect("single FlyCamera");
            let y = tf.translation.y;
            tf.translation.y = f32::NAN;
            y
        };

        click_menu(&mut app, MenuAction::SaveAndTitle);

        // Active world session must remain 100% intact in Paused state.
        {
            let world = app.world_mut();
            let menu = world.resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Paused);
            assert_eq!(menu.page, UiPage::PauseMain);
            assert!(world.non_send::<StreamerHost>().streamer.is_some());
            assert_eq!(
                world.resource::<WorldSyncState>().visible_mesh_count(),
                terrain_count_before
            );
            assert_eq!(
                world
                    .non_send::<StreamerHost>()
                    .streamer
                    .as_ref()
                    .unwrap()
                    .chunk(b_cc)
                    .unwrap()
                    .get(b_lp.index())
                    .block,
                brick_id
            );
            let inv = world.resource::<PlayerInventory>();
            assert_eq!(inv.profile.play_mode, PlayMode::Creative);
            assert_eq!(inv.profile.inventory.instances().len(), 1);
            assert_eq!(inv.profile.inventory.instances()[0].count, 5);
            assert_eq!(
                world.resource::<crate::player::PlayerState>().mode,
                crate::player::MoveMode::Walk
            );
            assert!((world.resource::<CameraState>().yaw - 0.63).abs() < 1e-6);
            assert!(world.resource::<PauseSaveError>().0.is_some());

            let retry_vis = world
                .query::<(&MenuButton, &Node)>()
                .iter(world)
                .find(|(b, _)| b.0 == MenuAction::RetrySave)
                .unwrap()
                .1
                .display;
            let discard_vis = world
                .query::<(&MenuButton, &Node)>()
                .iter(world)
                .find(|(b, _)| b.0 == MenuAction::DiscardAndTitle)
                .unwrap()
                .1
                .display;
            let save_title_vis = world
                .query::<(&MenuButton, &Node)>()
                .iter(world)
                .find(|(b, _)| b.0 == MenuAction::SaveAndTitle)
                .unwrap()
                .1
                .display;
            let save_quit_vis = world
                .query::<(&MenuButton, &Node)>()
                .iter(world)
                .find(|(b, _)| b.0 == MenuAction::SaveAndQuit)
                .unwrap()
                .1
                .display;
            let discard_quit_vis = world
                .query::<(&MenuButton, &Node)>()
                .iter(world)
                .find(|(b, _)| b.0 == MenuAction::DiscardAndQuit)
                .unwrap()
                .1
                .display;
            assert_eq!(retry_vis, Display::Flex);
            assert_eq!(discard_vis, Display::Flex);
            assert_eq!(save_title_vis, Display::None);
            assert_eq!(save_quit_vis, Display::None);
            assert_eq!(discard_quit_vis, Display::None);
        }

        // Restore valid camera position and click Retry Save -> Phase 1 + Phase 2 succeed cleanly.
        {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            cam_q
                .single_mut(world)
                .expect("single FlyCamera")
                .translation
                .y = orig_y;
        }
        click_menu(&mut app, MenuAction::RetrySave);

        {
            let world = app.world_mut();
            assert_eq!(world.resource::<PauseMenuState>().mode, GameMode::Title);
            assert_eq!(
                world.resource::<PauseMenuState>().active_page(),
                Some(UiPage::TitleMain)
            );
            assert!(world.resource::<PauseSaveError>().0.is_none());
            assert!(world.non_send::<StreamerHost>().streamer.is_none());
            assert_eq!(
                world
                    .resource::<renderer::arena::SharedTerrainArena>()
                    .stats_snapshot()
                    .active_slots,
                0
            );
            assert_eq!(world.resource::<Assets<Mesh>>().len(), 0);
            assert_eq!(world.resource::<WorldSyncState>().visible_mesh_count(), 0);
        }

        // Reopen world and verify chunk edit, inventory, and pose persisted losslessly.
        click_title(&mut app, TitleAction::PlayRow(0));
        step_until_world_settled(&mut app);
        {
            let world = app.world();
            assert_eq!(
                world
                    .non_send::<StreamerHost>()
                    .streamer
                    .as_ref()
                    .unwrap()
                    .chunk(b_cc)
                    .unwrap()
                    .get(b_lp.index())
                    .block,
                brick_id
            );
            let inv = world.resource::<PlayerInventory>();
            assert_eq!(inv.profile.play_mode, PlayMode::Creative);
            assert_eq!(inv.profile.inventory.instances().len(), 1);
            assert_eq!(inv.profile.inventory.instances()[0].count, 5);
            assert!((world.resource::<CameraState>().yaw - 0.63).abs() < 1e-5);
            assert!(!world_dir.join("player.toml").exists());
        }
    }

    #[test]
    fn save_and_title_failure_then_discard_tears_down_with_zero_residue() {
        let guard = TempSavesGuard::new("two_phase_discard");
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        click_title(&mut app, TitleAction::OpenNewWorld);
        app.world_mut().resource_mut::<TitleState>().seed_input = "a".to_owned();
        click_title(&mut app, TitleAction::CreateAndPlay);
        step_until_world_settled(&mut app);

        let initial_yaw = app.world().resource::<CameraState>().yaw;
        {
            let world = app.world_mut();
            let reg = Arc::clone(&world.resource::<BaseContentRegistry>().0);
            let mut inv = world.resource_mut::<PlayerInventory>();
            assert_eq!(inv.profile.inventory.add_item("core:brick", 4, &reg), 0);
            world.resource_mut::<CameraState>().yaw = initial_yaw + 1.25;
        }

        press_key(&mut app, KeyCode::Escape);

        // Inject a pre-commit failure via non-finite camera position before Save & Title.
        {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            cam_q
                .single_mut(world)
                .expect("single FlyCamera")
                .translation
                .y = f32::NAN;
        }

        click_menu(&mut app, MenuAction::SaveAndTitle);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Paused
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_some());
        assert!(app.world().resource::<PauseSaveError>().0.is_some());

        // Player explicitly clicks Discard & Title -> clean teardown without saving metadata/profile.
        click_menu(&mut app, MenuAction::DiscardAndTitle);

        {
            let world = app.world_mut();
            assert_eq!(world.resource::<PauseMenuState>().mode, GameMode::Title);
            assert_eq!(
                world.resource::<PauseMenuState>().active_page(),
                Some(UiPage::TitleMain)
            );
            assert!(world.resource::<PauseSaveError>().0.is_none());
            assert!(world.resource::<TitleState>().error.is_none());
            assert!(world.non_send::<StreamerHost>().streamer.is_none());
            assert_eq!(
                world
                    .resource::<renderer::arena::SharedTerrainArena>()
                    .stats_snapshot()
                    .active_slots,
                0
            );
            assert_eq!(world.resource::<Assets<Mesh>>().len(), 0);
            assert_eq!(world.resource::<WorldSyncState>().visible_mesh_count(), 0);
            assert!(
                world
                    .resource::<PlayerInventory>()
                    .profile
                    .inventory
                    .instances()
                    .is_empty()
            );
        }

        // Reopen world -> discarded yaw and inventory were not saved.
        click_title(&mut app, TitleAction::PlayRow(0));
        step_until_world_settled(&mut app);
        assert!((app.world().resource::<CameraState>().yaw - initial_yaw).abs() < 1e-5);
        assert!(
            app.world()
                .resource::<PlayerInventory>()
                .profile
                .inventory
                .instances()
                .is_empty()
        );
    }

    #[test]
    fn save_and_quit_failure_preserves_active_world_and_recovers_on_retry() {
        let guard = TempSavesGuard::new("two_phase_quit_retry");
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        click_title(&mut app, TitleAction::OpenNewWorld);
        app.world_mut().resource_mut::<TitleState>().seed_input = "quit-retry".to_owned();
        click_title(&mut app, TitleAction::CreateAndPlay);
        step_until_world_settled(&mut app);
        let world_dir = storage::list_worlds(&guard.0)
            .into_iter()
            .find(|w| w.display_name == "world-1")
            .unwrap()
            .path;

        let (edited_vox, brick_id) = {
            let world = app.world_mut();
            let reg = Arc::clone(&world.resource::<BaseContentRegistry>().0);
            {
                let mut inv = world.resource_mut::<PlayerInventory>();
                inv.profile.play_mode = PlayMode::Creative;
                assert_eq!(inv.profile.inventory.add_item("core:brick", 6, &reg), 0);
            }
            world.resource_mut::<crate::player::PlayerState>().mode = crate::player::MoveMode::Walk;
            world.resource_mut::<CameraState>().yaw = 0.72;
            let hit = world
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .unwrap();
            let place = hit.place_voxel;
            let brick_id = reg.block_id_by_name("core:brick").unwrap();
            let out = world
                .non_send_mut::<StreamerHost>()
                .streamer
                .as_mut()
                .unwrap()
                .edit_block(place, brick_id);
            assert_eq!(out.modified_voxels, 1);
            (place, brick_id)
        };
        let b_cc = ChunkCoord::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        let b_lp = LocalPos::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        let terrain_count_before = app
            .world()
            .resource::<WorldSyncState>()
            .visible_mesh_count();
        assert!(terrain_count_before > 0);

        press_key(&mut app, KeyCode::Escape);
        let orig_y = {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = cam_q.single_mut(world).expect("single FlyCamera");
            let y = tf.translation.y;
            tf.translation.y = f32::NAN;
            y
        };

        click_menu(&mut app, MenuAction::SaveAndQuit);
        assert!(app.should_exit().is_none());

        {
            let world = app.world_mut();
            let menu = world.resource::<PauseMenuState>();
            assert_eq!(menu.mode, GameMode::Paused);
            assert_eq!(menu.page, UiPage::PauseMain);
            assert!(world.non_send::<StreamerHost>().streamer.is_some());
            assert!(!world.resource::<PersistExitGuard>().is_flushed());
            assert_eq!(
                world.resource::<WorldSyncState>().visible_mesh_count(),
                terrain_count_before
            );
            assert_eq!(
                world.resource::<PauseSaveError>().target(),
                Some(SaveExitTarget::Quit)
            );

            let mut btn_display = |action: MenuAction| -> Display {
                world
                    .query::<(&MenuButton, &Node)>()
                    .iter(world)
                    .find(|(b, _)| b.0 == action)
                    .unwrap()
                    .1
                    .display
            };
            assert_eq!(btn_display(MenuAction::SaveAndTitle), Display::None);
            assert_eq!(btn_display(MenuAction::SaveAndQuit), Display::None);
            assert_eq!(btn_display(MenuAction::DiscardAndTitle), Display::None);
            assert_eq!(btn_display(MenuAction::RetrySave), Display::Flex);
            assert_eq!(btn_display(MenuAction::DiscardAndQuit), Display::Flex);
            let err_banner_vis = world
                .query::<(&crate::menu::MenuTextSlot, &Text)>()
                .iter(world)
                .find(|(slot, _)| **slot == crate::menu::MenuTextSlot::SaveError)
                .map(|(_, t)| t.0.clone())
                .unwrap();
            assert!(err_banner_vis.starts_with("Save failed:") && err_banner_vis.is_ascii());
        }

        // Restore valid camera position and click Retry Save -> saves atomically and exits.
        {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            cam_q
                .single_mut(world)
                .expect("single FlyCamera")
                .translation
                .y = orig_y;
        }
        click_menu(&mut app, MenuAction::RetrySave);
        assert_eq!(app.should_exit(), Some(AppExit::Success));
        assert!(app.world().resource::<PauseSaveError>().0.is_none());
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert!(app.world().resource::<PersistExitGuard>().is_flushed());

        let base_reg = BaseContentRegistry::default().0;
        let (reopened, meta, bound) = open_world_storage(&world_dir, &base_reg).expect("reopen");
        assert!((meta.player_yaw_pitch[0] - 0.72).abs() < 1e-5);
        assert!(meta.walk_mode);
        let loaded_chunk = reopened.load_chunk(b_cc).unwrap().unwrap();
        assert_eq!(loaded_chunk.get(b_lp.index()).block, brick_id);
        let profile = PlayerProfile::from_storage_bytes(
            reopened.load_player_state().unwrap().as_deref(),
            &bound,
        )
        .unwrap();
        assert_eq!(profile.play_mode, PlayMode::Creative);
        assert_eq!(profile.inventory.instances().len(), 1);
        assert_eq!(profile.inventory.instances()[0].count, 6);
        reopened.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn save_and_quit_failure_then_discard_and_quit_exits_without_saving() {
        let guard = TempSavesGuard::new("two_phase_quit_discard");
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        click_title(&mut app, TitleAction::OpenNewWorld);
        app.world_mut().resource_mut::<TitleState>().seed_input = "quit-discard".to_owned();
        click_title(&mut app, TitleAction::CreateAndPlay);
        step_until_world_settled(&mut app);
        let world_dir = storage::list_worlds(&guard.0)
            .into_iter()
            .find(|w| w.display_name == "world-1")
            .unwrap()
            .path;

        let initial_yaw = app.world().resource::<CameraState>().yaw;
        {
            let world = app.world_mut();
            let reg = Arc::clone(&world.resource::<BaseContentRegistry>().0);
            let mut inv = world.resource_mut::<PlayerInventory>();
            assert_eq!(inv.profile.inventory.add_item("core:brick", 4, &reg), 0);
            world.resource_mut::<CameraState>().yaw = initial_yaw + 1.15;
            let brick_id = reg.block_id_by_name("core:brick").unwrap();
            let hit = world
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .unwrap();
            let out = world
                .non_send_mut::<StreamerHost>()
                .streamer
                .as_mut()
                .unwrap()
                .edit_block(hit.place_voxel, brick_id);
            assert_eq!(out.modified_voxels, 1);
        }

        press_key(&mut app, KeyCode::Escape);
        {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            cam_q
                .single_mut(world)
                .expect("single FlyCamera")
                .translation
                .y = f32::NAN;
        }

        click_menu(&mut app, MenuAction::SaveAndQuit);
        assert!(app.should_exit().is_none());
        assert_eq!(
            app.world().resource::<PauseSaveError>().target(),
            Some(SaveExitTarget::Quit)
        );

        click_menu(&mut app, MenuAction::DiscardAndQuit);
        assert_eq!(app.should_exit(), Some(AppExit::Success));
        assert!(app.world().resource::<PauseSaveError>().0.is_none());
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert!(app.world().resource::<PersistExitGuard>().is_flushed());

        let base_reg = BaseContentRegistry::default().0;
        let (reopened, meta, bound) = open_world_storage(&world_dir, &base_reg).expect("reopen");
        assert!((meta.player_yaw_pitch[0] - initial_yaw).abs() < 1e-5);
        assert_eq!(reopened.saved_chunk_count(), 0);
        assert!(
            PlayerProfile::from_storage_bytes(
                reopened.load_player_state().unwrap().as_deref(),
                &bound
            )
            .unwrap()
            .inventory
            .instances()
            .is_empty()
        );
        reopened.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn pending_save_error_blocks_autosave_until_discard_and_title() {
        use crate::persist::{AUTOSAVE_DIRTY_THRESHOLD, AUTOSAVE_INTERVAL_SECS};

        let guard = TempSavesGuard::new("title_autosave_gate");
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        click_title(&mut app, TitleAction::OpenNewWorld);
        app.world_mut().resource_mut::<TitleState>().seed_input = "title-autosave-gate".to_owned();
        click_title(&mut app, TitleAction::CreateAndPlay);
        step_until_world_settled(&mut app);
        let world_dir = storage::list_worlds(&guard.0)
            .into_iter()
            .find(|w| w.display_name == "world-1")
            .unwrap()
            .path;

        let initial_yaw = app.world().resource::<CameraState>().yaw;
        let brick_id = {
            let world = app.world_mut();
            let reg = Arc::clone(&world.resource::<BaseContentRegistry>().0);
            let mut inv = world.resource_mut::<PlayerInventory>();
            assert_eq!(inv.profile.inventory.add_item("core:brick", 4, &reg), 0);
            world.resource_mut::<CameraState>().yaw = initial_yaw + 1.05;
            let brick_id = reg.block_id_by_name("core:brick").unwrap();
            let hit = world
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .unwrap();
            assert_eq!(
                world
                    .non_send_mut::<StreamerHost>()
                    .streamer
                    .as_mut()
                    .unwrap()
                    .edit_block(hit.place_voxel, brick_id)
                    .modified_voxels,
                1
            );
            brick_id
        };

        press_key(&mut app, KeyCode::Escape);
        let orig_y = {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            let mut tf = cam_q.single_mut(world).expect("single FlyCamera");
            let y = tf.translation.y;
            tf.translation.y = f32::NAN;
            y
        };

        click_menu(&mut app, MenuAction::SaveAndTitle);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Paused
        );
        assert_eq!(
            app.world().resource::<PauseSaveError>().target(),
            Some(SaveExitTarget::Title)
        );

        // Recover transient pose fault while waiting on user choice, then cross both the 30s
        // autosave timer and >=128 dirty-chunk threshold across multiple frames.
        let storage = {
            let world = app.world_mut();
            let mut cam_q = world.query_filtered::<&mut Transform, With<FlyCamera>>();
            cam_q
                .single_mut(world)
                .expect("single FlyCamera")
                .translation
                .y = orig_y;
            let mut host = world.non_send_mut::<StreamerHost>();
            let streamer = host.streamer.as_mut().unwrap();
            for idx in 0..AUTOSAVE_DIRTY_THRESHOLD {
                let x = (idx as i64) * 32 + 1;
                assert_eq!(
                    streamer.edit_block([x, 200, 1], brick_id).modified_voxels,
                    1
                );
            }
            assert!(streamer.pending_dirty_chunks() >= AUTOSAVE_DIRTY_THRESHOLD);
            Arc::clone(streamer.storage().expect("attached storage"))
        };

        for _ in 0..4 {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_secs_f32(AUTOSAVE_INTERVAL_SECS / 3.0 + 1.0));
            app.update();
            assert!(
                !app.world()
                    .resource::<PersistExitGuard>()
                    .has_pending_autosave(),
                "autosave must not submit while PauseSaveError is pending for Title"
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

        click_menu(&mut app, MenuAction::DiscardAndTitle);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().resource::<PauseSaveError>().0.is_none());
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());

        let base_reg = BaseContentRegistry::default().0;
        let (reopened, meta, bound) = open_world_storage(&world_dir, &base_reg).expect("reopen");
        assert!((meta.player_yaw_pitch[0] - initial_yaw).abs() < 1e-5);
        assert_eq!(reopened.saved_chunk_count(), 0);
        assert!(
            PlayerProfile::from_storage_bytes(
                reopened.load_player_state().unwrap().as_deref(),
                &bound
            )
            .unwrap()
            .inventory
            .instances()
            .is_empty()
        );
        reopened.flush_and_shutdown().expect("shutdown");
    }

    #[test]
    fn title_ui_marks_world_missing_redb_with_stray_log_as_faulted_and_deletable() {
        let guard = TempSavesGuard::new("legacy_ui");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        let legacy_dir = create_world_dir(
            &guard.0,
            "legacy-v0",
            99,
            base_reg.natural_palette(),
            base_reg.block_palette(),
            None,
        )
        .unwrap();
        let legacy_dir_name = legacy_dir.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(storage::is_date_crockford_world_dir_name(&legacy_dir_name));
        fs::remove_file(legacy_dir.join("world.redb")).unwrap();
        fs::write(legacy_dir.join("chunks.log"), b"VDRC_LEGACY").unwrap();

        let (mut app, _) = setup_title_test_app(guard.0.clone());

        {
            let world = app.world_mut();
            let worlds = &world.resource::<TitleState>().worlds;
            assert_eq!(worlds.len(), 1);
            assert!(!worlds[0].is_healthy());
            let reason = worlds[0].fault_reason().expect("fault reason");
            assert!(reason.is_ascii() && reason.contains("Missing world.redb"));

            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                assert!(text.0.is_ascii(), "Non-ASCII UI text: {:?}", text.0);
                match *slot {
                    TitleTextSlot::RowName(0) => {
                        assert_eq!(text.0, format!("[FAULT] {legacy_dir_name}"));
                    }
                    TitleTextSlot::RowInfo(0) => {
                        assert!(text.0.contains("Missing world.redb"));
                    }
                    _ => {}
                }
            }

            let mut btn_q = world.query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(world) {
                if btn.0 == TitleAction::PlayRow(0) {
                    assert_eq!(node.display, Display::None);
                    assert_eq!(*vis, Visibility::Hidden);
                }
            }
        }

        // Cannot play legacy save, and can cleanly delete it.
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());

        click_title(&mut app, TitleAction::DeleteRow(0));
        click_title(&mut app, TitleAction::ConfirmDelete);
        assert!(!legacy_dir.exists());
        assert!(app.world().resource::<TitleState>().worlds.is_empty());
    }

    #[test]
    fn title_ui_rejects_world_missing_redb_even_if_deleted_after_listing_without_recreating_db() {
        let guard = TempSavesGuard::new("missing_redb_ui");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        let world_dir = create_test_world(&guard.0, "vanished-db", 77, &base_reg).unwrap();
        let vanished_dir_name = world_dir.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(storage::is_date_crockford_world_dir_name(
            &vanished_dir_name
        ));
        assert!(!world_dir.join("player.toml").exists());

        // 1. 选档前已缺失 world.redb：标题列表必须直接标为 Faulted 且禁止游玩。
        let pre_missing = create_test_world(&guard.0, "already-missing", 88, &base_reg).unwrap();
        let missing_dir_name = pre_missing
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        assert!(storage::is_date_crockford_world_dir_name(&missing_dir_name));
        assert!(!pre_missing.join("player.toml").exists());
        fs::remove_file(pre_missing.join("world.redb")).unwrap();

        let (mut app, _) = setup_title_test_app(guard.0.clone());
        {
            let worlds = &app.world().resource::<TitleState>().worlds;
            let pre = worlds
                .iter()
                .find(|w| w.dir_name == missing_dir_name)
                .expect("already-missing present");
            assert!(!pre.is_healthy());
            assert_eq!(pre.fault_reason(), Some("Missing world.redb"));
            let live = worlds
                .iter()
                .find(|w| w.dir_name == vanished_dir_name)
                .expect("vanished-db present");
            assert!(live.is_healthy());
        }

        // 2. 列出后外部删除 world.redb 再点击 Play：必须留在标题页报错、刷新标为 Faulted、且绝不新建空 world.redb。
        fs::remove_file(world_dir.join("world.redb")).unwrap();
        let row_live = app
            .world()
            .resource::<TitleState>()
            .worlds
            .iter()
            .position(|w| w.dir_name == vanished_dir_name)
            .unwrap();
        click_title(&mut app, TitleAction::PlayRow(row_live));

        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert!(
            app.world()
                .resource::<TitleState>()
                .error
                .as_deref()
                .is_some_and(|e| e.contains("world.redb")),
            "error={:?}",
            app.world().resource::<TitleState>().error
        );
        assert!(
            !world_dir.join("world.redb").exists(),
            "点击播放缺失 world.redb 的世界绝不可静默新建空白 world.redb"
        );
        let refreshed = app
            .world()
            .resource::<TitleState>()
            .worlds
            .iter()
            .find(|w| w.dir_name == vanished_dir_name)
            .unwrap();
        assert!(!refreshed.is_healthy());
        assert_eq!(refreshed.fault_reason(), Some("Missing world.redb"));
    }

    #[test]
    fn title_ui_recovers_corrupt_or_missing_meta_from_intact_redb_and_blocks_corrupted_db() {
        let guard = TempSavesGuard::new("recover_meta_ui");
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        // 1. 创建世界并写入真实地形编辑、玩家朝向与背包状态，随后 Save & Title 落盘。
        click_title(&mut app, TitleAction::OpenNewWorld);
        app.world_mut().resource_mut::<TitleState>().seed_input = "a".to_owned();
        click_title(&mut app, TitleAction::CreateAndPlay);
        step_until_world_settled(&mut app);

        let world_summary = storage::list_worlds(&guard.0)
            .into_iter()
            .find(|w| w.display_name == "world-1")
            .unwrap();
        let world_dir = world_summary.path;
        let world_dir_name = world_summary.dir_name;
        assert!(storage::is_date_crockford_world_dir_name(&world_dir_name));
        let (edited_vox, brick_id) = {
            let world = app.world_mut();
            let reg = Arc::clone(&world.resource::<BaseContentRegistry>().0);
            let mut inv = world.resource_mut::<PlayerInventory>();
            inv.profile.play_mode = PlayMode::Creative;
            assert_eq!(inv.profile.inventory.add_item("core:brick", 9, &reg), 0);
            world.resource_mut::<CameraState>().yaw = 0.85;
            world.resource_mut::<PlayerState>().mode = crate::player::MoveMode::Walk;

            let hit = world
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .collider()
                .raycast([8.25, 24.0, 8.25], [0.0, -1.0, 0.0], 32.0)
                .unwrap();
            let place = hit.place_voxel;
            let brick_id = reg.block_id_by_name("core:brick").unwrap();
            let out = world
                .non_send_mut::<StreamerHost>()
                .streamer
                .as_mut()
                .unwrap()
                .edit_block(place, brick_id);
            assert_eq!(out.modified_voxels, 1);
            (place, brick_id)
        };
        let b_cc = ChunkCoord::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);
        let b_lp = LocalPos::from_world_voxel(edited_vox[0], edited_vox[1], edited_vox[2]);

        press_key(&mut app, KeyCode::Escape);
        click_menu(&mut app, MenuAction::SaveAndTitle);
        assert!(app.world().resource::<TitleState>().worlds[0].is_healthy());
        let expected_meta = storage::WorldStorage::read_meta(&world_dir).unwrap();

        // 2. 损坏 world.meta，刷新标题页：必须显示为 Recoverable，显示 Recover 按钮、隐藏 Play 按钮。
        fs::write(world_dir.join("world.meta"), b"CORRUPT_SUMMARY_BYTES").unwrap();
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();

        {
            let world = app.world_mut();
            let worlds = &world.resource::<TitleState>().worlds;
            assert_eq!(worlds.len(), 1);
            assert!(worlds[0].is_recoverable());
            assert!(!worlds[0].is_healthy());
            assert!(!worlds[0].is_faulted());
            assert_eq!(worlds[0].seed(), None);

            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                assert!(text.0.is_ascii(), "Non-ASCII UI text: {:?}", text.0);
                match *slot {
                    TitleTextSlot::RowName(0) => {
                        assert_eq!(text.0, format!("[RECOVER] {world_dir_name}"));
                    }
                    TitleTextSlot::RowInfo(0) => {
                        assert!(text.0.starts_with("Recoverable: "), "info={}", text.0);
                        assert!(!text.0.contains("Seed #"));
                    }
                    _ => {}
                }
            }

            let mut btn_q = world.query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(world) {
                match btn.0 {
                    TitleAction::PlayRow(0) => {
                        assert_eq!(node.display, Display::None);
                        assert_eq!(*vis, Visibility::Hidden);
                    }
                    TitleAction::RecoverRow(0) => {
                        assert_eq!(node.display, Display::Flex);
                        assert_eq!(*vis, Visibility::Inherited);
                    }
                    _ => {}
                }
            }
        }

        // 直接调用 PlayRow(0) 不应绕过恢复入口。
        {
            let mut sys = bevy::ecs::system::SystemState::<(
                ResMut<TitleState>,
                ResMut<PauseMenuState>,
                WorldLifecycleParams,
                MessageWriter<AppExit>,
            )>::new(app.world_mut());
            let (mut title, mut menu, mut lifecycle, mut exit) =
                sys.get_mut(app.world_mut()).unwrap();
            apply_title_action(
                TitleAction::PlayRow(0),
                &mut title,
                &mut menu,
                &mut lifecycle,
                &mut exit,
                false,
            );
            assert_eq!(menu.mode, GameMode::Title);
            assert!(
                title
                    .error
                    .as_deref()
                    .is_some_and(|e| e.contains("recovery"))
            );
        }

        // 点击 RecoverRow(0)：从完好主库重建 world.meta 并进入世界，原有地形与元数据不丢失。
        click_title(&mut app, TitleAction::RecoverRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert_eq!(app.world().resource::<TitleState>().error, None);
        step_until_world_settled(&mut app);
        {
            let world = app.world();
            assert_eq!(
                world
                    .non_send::<StreamerHost>()
                    .streamer
                    .as_ref()
                    .unwrap()
                    .chunk(b_cc)
                    .unwrap()
                    .get(b_lp.index())
                    .block,
                brick_id
            );
            assert!((world.resource::<CameraState>().yaw - 0.85).abs() < 1e-5);
            let inv = world.resource::<PlayerInventory>();
            assert_eq!(inv.profile.play_mode, PlayMode::Creative);
            assert_eq!(inv.profile.inventory.total_count("core:brick"), 9);
            assert_eq!(
                storage::WorldStorage::read_meta(&world_dir).unwrap(),
                expected_meta
            );
        }

        // 退回标题页：重建后的世界已恢复为 Healthy。
        press_key(&mut app, KeyCode::Escape);
        click_menu(&mut app, MenuAction::SaveAndTitle);
        assert!(app.world().resource::<TitleState>().worlds[0].is_healthy());

        // 3. 删除 world.meta 后刷新标题页 -> 再次判为 Recoverable，点击 RecoverRow(0) 无损恢复并重建 world.meta。
        fs::remove_file(world_dir.join("world.meta")).unwrap();
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        assert!(app.world().resource::<TitleState>().worlds[0].is_recoverable());
        assert_eq!(
            app.world().resource::<TitleState>().worlds[0].recovery_reason(),
            Some("Missing world.meta")
        );

        click_title(&mut app, TitleAction::RecoverRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        step_until_world_settled(&mut app);
        assert_eq!(
            app.world()
                .non_send::<StreamerHost>()
                .streamer
                .as_ref()
                .unwrap()
                .chunk(b_cc)
                .unwrap()
                .get(b_lp.index())
                .block,
            brick_id
        );
        assert!(world_dir.join("world.meta").is_file());

        // 4. 退回标题页后同时损坏 world.meta 与 world.redb：
        //    初列保持无锁快路径判为 Recoverable；点击 RecoverRow(0) 拦截后转为 Faulted 并隐藏 Play/Recover，
        //    且再次 refresh_worlds 后依然维持 Faulted。
        press_key(&mut app, KeyCode::Escape);
        click_menu(&mut app, MenuAction::SaveAndTitle);
        fs::write(world_dir.join("world.meta"), b"CORRUPT_SUMMARY_AND_DB").unwrap();
        let mut bad_db = fs::read(world_dir.join("world.redb")).unwrap();
        bad_db[0] ^= 0xFF;
        bad_db[16] ^= 0xFF;
        fs::write(world_dir.join("world.redb"), &bad_db).unwrap();
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        assert!(app.world().resource::<TitleState>().worlds[0].is_recoverable());

        click_title(&mut app, TitleAction::RecoverRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert!(app.world().resource::<TitleState>().error.is_some());
        assert!(app.world().resource::<TitleState>().worlds[0].is_faulted());
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        assert!(app.world().resource::<TitleState>().worlds[0].is_faulted());
        let mut btn_q = app
            .world_mut()
            .query::<(&TitleButton, &Node, &Visibility)>();
        for (btn, node, vis) in btn_q.iter(app.world()) {
            if matches!(btn.0, TitleAction::PlayRow(0) | TitleAction::RecoverRow(0)) {
                assert_eq!(node.display, Display::None);
                assert_eq!(*vis, Visibility::Hidden);
            }
        }
    }

    #[test]
    fn title_ui_marks_world_faulted_after_play_fails_on_invalid_instance_id_with_intact_meta() {
        use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};

        const META_TABLE: TableDefinition<'_, &str, &[u8]> = TableDefinition::new("world_meta");
        const WORLD_INSTANCE_ID_KEY: &str = "world_instance_id";

        let guard = TempSavesGuard::new("intact_meta_bad_id_ui");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        let world_dir =
            create_test_world(&guard.0, "meta-ok-bad-id", 0xCAFE_1234, &base_reg).unwrap();
        let world_dir_name = world_dir.file_name().unwrap().to_str().unwrap().to_owned();
        let meta_before = fs::read(world_dir.join("world.meta")).unwrap();

        let redb_path = world_dir.join("world.redb");
        let valid_id: [u8; 16] = {
            let db = Database::open(&redb_path).unwrap();
            let rtxn = db.begin_read().unwrap();
            let table = rtxn.open_table(META_TABLE).unwrap();
            let raw = table.get(WORLD_INSTANCE_ID_KEY).unwrap().unwrap();
            raw.value().try_into().expect("initial id must be 16 bytes")
        };

        // 1. 保留合法 world.meta，仅把 world_instance_id 篡改为非法 8 字节。
        {
            let db = Database::open(&redb_path).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(META_TABLE).unwrap();
                table
                    .insert(WORLD_INSTANCE_ID_KEY, &b"BAD_ID_8"[..])
                    .unwrap();
            }
            txn.commit().unwrap();
        }
        assert_eq!(fs::read(world_dir.join("world.meta")).unwrap(), meta_before);

        // 2. 初始标题页保持无锁快路径（Healthy + 显示 Play）。
        let (mut app, _) = setup_title_test_app(guard.0.clone());
        assert!(app.world().resource::<TitleState>().worlds[0].is_healthy());
        {
            let mut btn_q = app
                .world_mut()
                .query::<(&TitleButton, &Node, &Visibility)>();
            let (_, node, vis) = btn_q
                .iter(app.world())
                .find(|(b, _, _)| b.0 == TitleAction::PlayRow(0))
                .unwrap();
            assert_eq!(node.display, Display::Flex);
            assert_eq!(*vis, Visibility::Inherited);
        }

        // 3. 点击 Play 被拦截：定向只读复核确认 schema 故障 -> 转为 Faulted 且隐藏 Play 与 Recover。
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert!(
            app.world()
                .resource::<TitleState>()
                .error
                .as_deref()
                .is_some_and(|e| e.contains("world_instance_id")),
            "error={:?}",
            app.world().resource::<TitleState>().error
        );
        {
            let world = app.world_mut();
            let entry = &world.resource::<TitleState>().worlds[0];
            assert!(entry.is_faulted());
            assert!(!entry.is_healthy());
            assert!(
                entry
                    .fault_reason()
                    .is_some_and(|r| r.contains("world_instance_id")),
                "fault_reason={:?}",
                entry.fault_reason()
            );

            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                if *slot == TitleTextSlot::RowName(0) {
                    assert_eq!(text.0, format!("[FAULT] {world_dir_name}"));
                }
            }
            let mut btn_q = world.query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(world) {
                if matches!(btn.0, TitleAction::PlayRow(0) | TitleAction::RecoverRow(0)) {
                    assert_eq!(node.display, Display::None);
                    assert_eq!(*vis, Visibility::Hidden);
                }
            }
        }

        // 4. 再次刷新列表时（指纹未变），合法 world.meta 不得把已确认坏库重新掩盖回 Healthy。
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        assert!(app.world().resource::<TitleState>().worlds[0].is_faulted());

        // 4b. 指纹变更但主库仍损坏时，refresh_worlds 绝不开库：仅清除旧缓存并回到纯文件系统快判 Healthy，
        //     即使此时对 world.redb 加独占文件锁也不会受阻；待下次显式点击 Play 才重新验库并标回 Faulted。
        let first_bumped =
            fs::metadata(&redb_path).unwrap().modified().unwrap() + Duration::from_secs(2);
        fs::OpenOptions::new()
            .write(true)
            .open(&redb_path)
            .unwrap()
            .set_modified(first_bumped)
            .unwrap();
        #[cfg(windows)]
        let _exclusive_lock = {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&redb_path)
                .unwrap()
        };
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        assert!(
            app.world().resource::<TitleState>().worlds[0].is_healthy(),
            "refresh_worlds 在指纹变更时必须仅清缓存并沿用纯文件系统快判，绝不开库"
        );
        #[cfg(windows)]
        drop(_exclusive_lock);

        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().resource::<TitleState>().worlds[0].is_faulted());

        // 5. 外部修复 world_instance_id 回到合法 16 字节（更新文件指纹 mtime）后，刷新列表清除旧缓存回到 Healthy。
        {
            let db = Database::open(&redb_path).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(META_TABLE).unwrap();
                table
                    .insert(WORLD_INSTANCE_ID_KEY, valid_id.as_slice())
                    .unwrap();
            }
            txn.commit().unwrap();
        }
        let bumped_mtime =
            fs::metadata(&redb_path).unwrap().modified().unwrap() + Duration::from_secs(4);
        fs::OpenOptions::new()
            .write(true)
            .open(&redb_path)
            .unwrap()
            .set_modified(bumped_mtime)
            .unwrap();
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        assert!(app.world().resource::<TitleState>().worlds[0].is_healthy());

        // 6. 一般加载失败（如 world.redb 正被另一打开句柄锁占用）不得把完好世界误标为 Faulted。
        let external_lock = storage::WorldStorage::open_existing(&world_dir).unwrap();
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().resource::<TitleState>().error.is_some());
        assert!(
            app.world().resource::<TitleState>().worlds[0].is_healthy(),
            "lock contention must not misclassify an intact world as Faulted"
        );
        {
            let mut btn_q = app
                .world_mut()
                .query::<(&TitleButton, &Node, &Visibility)>();
            let (_, node, vis) = btn_q
                .iter(app.world())
                .find(|(b, _, _)| b.0 == TitleAction::PlayRow(0))
                .unwrap();
            assert_eq!(node.display, Display::Flex);
            assert_eq!(*vis, Visibility::Inherited);
        }
        external_lock.flush_and_shutdown().unwrap();

        // 释放锁后再次点击 Play 正常进入世界。
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );

        // 7. 退回标题页后把 world.redb 截断至仅剩 9 字节合法魔数（保留合法 world.meta）：
        //    点击 Play 拒开后必须识别 UnexpectedEof 并标为 Faulted、隐藏 Play 与 Recover。
        press_key(&mut app, KeyCode::Escape);
        click_menu(&mut app, MenuAction::SaveAndTitle);
        let magic_only = fs::read(&redb_path).unwrap()[..9].to_vec();
        fs::write(&redb_path, &magic_only).unwrap();
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().resource::<TitleState>().worlds[0].is_faulted());
        {
            let mut btn_q = app
                .world_mut()
                .query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(app.world()) {
                if matches!(btn.0, TitleAction::PlayRow(0) | TitleAction::RecoverRow(0)) {
                    assert_eq!(node.display, Display::None);
                    assert_eq!(*vis, Visibility::Hidden);
                }
            }
        }
    }

    #[test]
    fn title_ui_play_does_not_bypass_recover_when_meta_mutated_after_listing_and_handles_repair_aborted()
     {
        let guard = TempSavesGuard::new("play_boundary_and_repair");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        let world_dir =
            create_test_world(&guard.0, "stale-play-world", 0x2468_ACE0, &base_reg).unwrap();
        let world_dir_name = world_dir.file_name().unwrap().to_str().unwrap().to_owned();
        let (mut app, _) = setup_title_test_app(guard.0.clone());
        assert!(app.world().resource::<TitleState>().worlds[0].is_healthy());

        // 1. 列表列出后外部删除 world.meta，直接点击旧 PlayRow(0)：
        //    不得绕过 Recover 静默重建 world.meta，必须转为 Recoverable 并提示通过 Recover 打开。
        fs::remove_file(world_dir.join("world.meta")).unwrap();
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert!(
            !world_dir.join("world.meta").exists(),
            "PlayRow must not silently recreate deleted world.meta"
        );
        assert!(
            app.world()
                .resource::<TitleState>()
                .error
                .as_deref()
                .is_some_and(|e| e.contains("Recover")),
            "error={:?}",
            app.world().resource::<TitleState>().error
        );
        assert!(app.world().resource::<TitleState>().worlds[0].is_recoverable());
        {
            let mut btn_q = app
                .world_mut()
                .query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(app.world()) {
                match btn.0 {
                    TitleAction::PlayRow(0) => {
                        assert_eq!(node.display, Display::None);
                        assert_eq!(*vis, Visibility::Hidden);
                    }
                    TitleAction::RecoverRow(0) => {
                        assert_eq!(node.display, Display::Flex);
                        assert_eq!(*vis, Visibility::Inherited);
                    }
                    _ => {}
                }
            }
        }

        // 点击 RecoverRow(0) 恢复并进入，随后 Save & Title 回到 Healthy。
        click_title(&mut app, TitleAction::RecoverRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(world_dir.join("world.meta").is_file());
        press_key(&mut app, KeyCode::Escape);
        click_menu(&mut app, MenuAction::SaveAndTitle);
        assert!(app.world().resource::<TitleState>().worlds[0].is_healthy());

        // 2. 列表列出后外部损坏 world.meta，直接点击旧 PlayRow(0)：同样不覆写损坏摘要、转为 Recoverable。
        let corrupt_meta = b"TAMPERED_AFTER_LISTING".to_vec();
        fs::write(world_dir.join("world.meta"), &corrupt_meta).unwrap();
        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert_eq!(
            fs::read(world_dir.join("world.meta")).unwrap(),
            corrupt_meta,
            "PlayRow must not overwrite corrupted world.meta"
        );
        assert!(app.world().resource::<TitleState>().worlds[0].is_recoverable());

        // 3. 崩溃待恢复态（RepairAborted）+ 缺失 world.meta：标题页绝不开库、只读展示 [RECOVER]，
        //    点击 Recover 后走读写打开完成崩溃恢复、重建摘要并正常进入世界。
        fs::remove_file(world_dir.join("world.meta")).unwrap();
        let redb_path = world_dir.join("world.redb");
        let mut repair_bytes = fs::read(&redb_path).unwrap();
        repair_bytes[9] |= 0x02;
        fs::write(&redb_path, &repair_bytes).unwrap();
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        {
            let world = app.world_mut();
            let entry = &world.resource::<TitleState>().worlds[0];
            assert!(matches!(entry.health, WorldHealth::Recoverable { .. }));
            assert_eq!(entry.seed(), None);
            assert_eq!(fs::read(&redb_path).unwrap(), repair_bytes);

            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                assert!(text.0.is_ascii(), "Non-ASCII UI text: {:?}", text.0);
                match *slot {
                    TitleTextSlot::RowName(0) => {
                        assert_eq!(text.0, format!("[RECOVER] {world_dir_name}"));
                    }
                    TitleTextSlot::RowInfo(0) => {
                        assert!(text.0.starts_with("Recoverable: "), "info={}", text.0);
                        assert!(!text.0.contains("Seed #"));
                    }
                    _ => {}
                }
            }
        }

        click_title(&mut app, TitleAction::RecoverRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(world_dir.join("world.meta").is_file());
        assert_eq!(
            storage::WorldStorage::read_meta(&world_dir).unwrap().seed,
            0x2468_ACE0
        );
    }

    #[test]
    fn title_ui_does_not_cache_world_meta_dir_fault_as_db_fault_and_restores_recover_when_cleared()
    {
        let guard = TempSavesGuard::new("meta_dir_no_db_fault_cache");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        let world_dir =
            create_test_world(&guard.0, "meta-dir-world", 0xBEEF_4321, &base_reg).unwrap();
        let world_dir_name = world_dir.file_name().unwrap().to_str().unwrap().to_owned();
        let redb_path = world_dir.join("world.redb");

        // 1. 删除 world.meta，标题页列出为 Recoverable（[RECOVER] + Recover 按钮）。
        fs::remove_file(world_dir.join("world.meta")).unwrap();
        let (mut app, _) = setup_title_test_app(guard.0.clone());
        assert!(app.world().resource::<TitleState>().worlds[0].is_recoverable());

        // 2. 列表已显示 Recoverable 时，外部用目录占住 world.meta 并点击 RecoverRow(0)：
        //    打开失败留在标题页，刷新后按纯文件系统实时显示 Faulted，但绝不写入 confirmed_db_faults。
        fs::create_dir(world_dir.join("world.meta")).unwrap();
        click_title(&mut app, TitleAction::RecoverRow(0));
        let redb_fp_after_fail = redb_file_fingerprint(&world_dir);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert!(app.world().resource::<TitleState>().error.is_some());
        {
            let title = app.world().resource::<TitleState>();
            assert!(title.worlds[0].is_faulted());
            assert_eq!(
                title.worlds[0].fault_reason(),
                Some("world.meta is not a regular file")
            );
            assert!(
                !title.confirmed_db_faults.contains_key(&world_dir),
                "world.meta 路径冲突绝不可写入 confirmed_db_faults"
            );
        }

        // 3. 移除 world.meta 占位目录（相对失败时刻不触碰 world.redb，文件指纹完全不变），刷新后必须立刻恢复 [RECOVER]。
        fs::remove_dir(world_dir.join("world.meta")).unwrap();
        assert_eq!(
            redb_file_fingerprint(&world_dir),
            redb_fp_after_fail,
            "移除 world.meta 占位目录前后 world.redb 文件指纹完全不变"
        );
        assert!(redb_path.is_file());
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        {
            let world = app.world_mut();
            let entry = &world.resource::<TitleState>().worlds[0];
            assert!(
                entry.is_recoverable(),
                "移除 world.meta 占位目录后必须立即恢复 Recoverable，实际={:?}",
                entry.health
            );
            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                if *slot == TitleTextSlot::RowName(0) {
                    assert_eq!(text.0, format!("[RECOVER] {world_dir_name}"));
                }
            }
            let mut btn_q = world.query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(world) {
                match btn.0 {
                    TitleAction::RecoverRow(0) => {
                        assert_eq!(node.display, Display::Flex);
                        assert_eq!(*vis, Visibility::Inherited);
                    }
                    TitleAction::PlayRow(0) => {
                        assert_eq!(node.display, Display::None);
                        assert_eq!(*vis, Visibility::Hidden);
                    }
                    _ => {}
                }
            }
        }

        // 4. 随后点击 RecoverRow(0) 正常从完好主库重建 world.meta 并进入世界。
        click_title(&mut app, TitleAction::RecoverRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(world_dir.join("world.meta").is_file());
        assert_eq!(
            storage::WorldStorage::read_meta(&world_dir).unwrap().seed,
            0xBEEF_4321
        );
    }

    #[test]
    fn title_ui_marks_tail_truncated_redb_faulted_for_both_play_and_recover() {
        let guard = TempSavesGuard::new("tail_trunc_1b_ui");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);

        // 1. 干净关闭的世界保留完整库头与合法 world.meta，仅截去 world.redb 末尾 1 字节：
        //    初列保持纯文件系统 Healthy；点击 Play 后真实打开的完整性校验返回 Corrupted，
        //    通过结构化错误直接写入 confirmed_db_faults，刷新后保持 Faulted 并隐藏 Play/Recover。
        let play_world =
            create_test_world(&guard.0, "tail-trunc-play", 0x1357_2468, &base_reg).unwrap();
        let play_dir_name = play_world.file_name().unwrap().to_str().unwrap().to_owned();
        let play_redb = play_world.join("world.redb");
        let mut play_bytes = fs::read(&play_redb).unwrap();
        play_bytes.pop();
        fs::write(&play_redb, &play_bytes).unwrap();

        let (mut app, _) = setup_title_test_app(guard.0.clone());
        assert!(app.world().resource::<TitleState>().worlds[0].is_healthy());

        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());
        assert!(app.world().resource::<TitleState>().error.is_some());
        {
            let world = app.world_mut();
            let title = world.resource::<TitleState>();
            assert!(
                title.worlds[0].is_faulted(),
                "完整库头截尾 1 字节在 Play 拒开后必须标为 Faulted，实际={:?}",
                title.worlds[0].health
            );
            assert!(title.confirmed_db_faults.contains_key(&play_world));

            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                if *slot == TitleTextSlot::RowName(0) {
                    assert_eq!(text.0, format!("[FAULT] {play_dir_name}"));
                }
            }
            let mut btn_q = world.query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(world) {
                if matches!(btn.0, TitleAction::PlayRow(0) | TitleAction::RecoverRow(0)) {
                    assert_eq!(node.display, Display::None);
                    assert_eq!(*vis, Visibility::Hidden);
                }
            }
        }
        // 再次刷新列表仍保持 Faulted，绝不被合法 world.meta 掩盖回 Healthy。
        {
            let saves = app.world().resource::<LocalDataPaths>().saves_dir();
            app.world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        app.update();
        assert!(app.world().resource::<TitleState>().worlds[0].is_faulted());

        // 2. 删除 world.meta 的同一截尾 1 字节世界（无摘要路径）：
        //    初列保持纯文件系统 Recoverable；点击 Recover 拒开后同样直接标为 Faulted、隐藏 Play/Recover，
        //    且再次 refresh_worlds 后仍保持 Faulted。
        let recover_guard = TempSavesGuard::new("tail_trunc_1b_recover_ui");
        let recover_world = create_test_world(
            &recover_guard.0,
            "tail-trunc-recover",
            0x2468_1357,
            &base_reg,
        )
        .unwrap();
        let recover_dir_name = recover_world
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        fs::remove_file(recover_world.join("world.meta")).unwrap();
        let recover_redb = recover_world.join("world.redb");
        let mut recover_bytes = fs::read(&recover_redb).unwrap();
        recover_bytes.pop();
        fs::write(&recover_redb, &recover_bytes).unwrap();

        let (mut recover_app, _) = setup_title_test_app(recover_guard.0.clone());
        assert!(recover_app.world().resource::<TitleState>().worlds[0].is_recoverable());

        click_title(&mut recover_app, TitleAction::RecoverRow(0));
        assert_eq!(
            recover_app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(
            recover_app
                .world()
                .non_send::<StreamerHost>()
                .streamer
                .is_none()
        );
        assert!(recover_app.world().resource::<TitleState>().error.is_some());
        {
            let world = recover_app.world_mut();
            let title = world.resource::<TitleState>();
            assert!(
                title.worlds[0].is_faulted(),
                "完整库头截尾 1 字节在 Recover 拒开后必须标为 Faulted，实际={:?}",
                title.worlds[0].health
            );
            assert!(title.confirmed_db_faults.contains_key(&recover_world));

            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                if *slot == TitleTextSlot::RowName(0) {
                    assert_eq!(text.0, format!("[FAULT] {recover_dir_name}"));
                }
            }
            let mut btn_q = world.query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(world) {
                if matches!(btn.0, TitleAction::PlayRow(0) | TitleAction::RecoverRow(0)) {
                    assert_eq!(node.display, Display::None);
                    assert_eq!(*vis, Visibility::Hidden);
                }
            }
        }
        {
            let saves = recover_app.world().resource::<LocalDataPaths>().saves_dir();
            recover_app
                .world_mut()
                .resource_mut::<TitleState>()
                .refresh_worlds(&saves);
        }
        recover_app.update();
        assert!(recover_app.world().resource::<TitleState>().worlds[0].is_faulted());
    }

    #[test]
    fn title_ui_supports_unicode_reserved_duplicate_display_names_preserves_on_save_and_disambiguates_rows()
     {
        let guard = TempSavesGuard::new("display_names_ui");
        let (mut app, _) = setup_title_test_app(guard.0.clone());

        // 1. 通过新建世界 UI 依次创建："我的世界" -> "CON" -> "My World" -> "My World"（重名）
        for (input_name, seed_text) in [
            ("我的世界", "101"),
            ("CON", "102"),
            ("My World", "103"),
            ("My World", "104"),
        ] {
            click_title(&mut app, TitleAction::OpenNewWorld);
            {
                let mut title = app.world_mut().resource_mut::<TitleState>();
                title.name_input = input_name.to_owned();
                title.seed_input = seed_text.to_owned();
            }
            click_title(&mut app, TitleAction::CreateAndPlay);
            assert_eq!(
                app.world().resource::<PauseMenuState>().mode,
                GameMode::Playing,
                "failed to create & play '{input_name}'"
            );
            // 移动一点相机位姿后保存退出，验证 display_name 不被覆盖为空。
            app.world_mut().resource_mut::<CameraState>().yaw = 0.75;
            press_key(&mut app, KeyCode::Escape);
            click_menu(&mut app, MenuAction::SaveAndTitle);
            assert_eq!(
                app.world().resource::<PauseMenuState>().active_page(),
                Some(UiPage::TitleMain)
            );
        }

        // 验证磁盘目录名严格符合 YYYY-MM-DD_XXXX（互不冲突、无 -2 后缀），且保存后 display_name 完整保留。
        let (cn_dir_name, _con_dir_name, mw1_dir_name, mw2_dir_name) = {
            let world = app.world_mut();
            let dir_names = {
                let worlds = &world.resource::<TitleState>().worlds;
                assert_eq!(worlds.len(), 4);
                for summary in worlds {
                    assert!(
                        storage::is_date_crockford_world_dir_name(&summary.dir_name),
                        "unexpected dir_name={}",
                        summary.dir_name
                    );
                }
                let unique_dirs: HashSet<&str> =
                    worlds.iter().map(|w| w.dir_name.as_str()).collect();
                assert_eq!(unique_dirs.len(), 4);

                let cn = worlds
                    .iter()
                    .find(|w| w.display_name == "我的世界")
                    .unwrap()
                    .dir_name
                    .clone();
                let con = worlds
                    .iter()
                    .find(|w| w.display_name == "CON")
                    .unwrap()
                    .dir_name
                    .clone();
                let mut mw_dirs: Vec<String> = worlds
                    .iter()
                    .filter(|w| w.display_name == "My World")
                    .map(|w| w.dir_name.clone())
                    .collect();
                assert_eq!(mw_dirs.len(), 2);
                mw_dirs.sort();
                let mw2 = mw_dirs.pop().unwrap();
                let mw1 = mw_dirs.pop().unwrap();
                (cn, con, mw1, mw2)
            };

            // 全部 Title UI 文本保持纯 ASCII，且重名行附带 [<dir_name>] 区分。
            let mut row_names: Vec<String> = Vec::new();
            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                assert!(text.0.is_ascii(), "Non-ASCII UI text: {:?}", text.0);
                if let TitleTextSlot::RowName(idx) = *slot
                    && idx < 4
                {
                    row_names.push(text.0.clone());
                }
            }
            assert!(
                row_names
                    .iter()
                    .any(|s| s == &format!("My World [{}]", dir_names.2))
            );
            assert!(
                row_names
                    .iter()
                    .any(|s| s == &format!("My World [{}]", dir_names.3))
            );
            assert!(row_names.iter().any(|s| s == "CON"));
            assert!(row_names.iter().any(|s| s == "????"));
            dir_names
        };

        // 重新打开 "我的世界" 核对保存的位姿与 display_name 均保留。
        let cn_storage = WorldStorage::open_existing(guard.0.join(&cn_dir_name)).unwrap();
        assert_eq!(cn_storage.meta().display_name, "我的世界");
        assert!((cn_storage.meta().player_yaw_pitch[0] - 0.75).abs() < 1e-4);
        cn_storage.flush_and_shutdown().unwrap();

        // 删除其中一个重名世界：仅删该目录，剩下一个重名世界不再显示目录后缀。
        let dup_row = app
            .world()
            .resource::<TitleState>()
            .worlds
            .iter()
            .position(|w| w.dir_name == mw1_dir_name)
            .unwrap();
        click_title(&mut app, TitleAction::DeleteRow(dup_row));
        click_title(&mut app, TitleAction::ConfirmDelete);
        assert!(!guard.0.join(&mw1_dir_name).exists());
        assert!(guard.0.join(&mw2_dir_name).exists());
        app.update();
        {
            let world = app.world_mut();
            let worlds = &world.resource::<TitleState>().worlds;
            assert_eq!(worlds.len(), 3);
            let remaining_mw_idx = worlds
                .iter()
                .position(|w| w.dir_name == mw2_dir_name)
                .unwrap();
            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            let mut found = false;
            for (slot, text) in text_q.iter(world) {
                if *slot == TitleTextSlot::RowName(remaining_mw_idx) {
                    assert_eq!(text.0, "My World");
                    found = true;
                }
            }
            assert!(found);
        }
    }

    #[test]
    fn title_ui_rejects_v1_world_as_faulted_blocks_play_and_allows_safe_delete() {
        let guard = TempSavesGuard::new("v1_reject_ui");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        let v1_dir = create_world_dir(
            &guard.0,
            "old-v1-save",
            909,
            base_reg.natural_palette(),
            base_reg.block_palette(),
            None,
        )
        .unwrap();
        let v1_dir_name = v1_dir.file_name().unwrap().to_str().unwrap().to_owned();

        let mut v1_meta = vec![0_u8; 41];
        v1_meta[0..4].copy_from_slice(b"VDMT");
        v1_meta[4..8].copy_from_slice(&1_u32.to_le_bytes());
        v1_meta[8..16].copy_from_slice(&909_u64.to_le_bytes());
        for (i, val) in [8.0_f32, 15.5, 8.0].iter().enumerate() {
            v1_meta[16 + i * 4..20 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        for (i, val) in [-0.25_f32, -0.22].iter().enumerate() {
            v1_meta[28 + i * 4..32 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        v1_meta[36] = 0;
        let hdr_crc = storage::crc32(&v1_meta[0..37]);
        v1_meta[37..41].copy_from_slice(&hdr_crc.to_le_bytes());
        v1_meta.extend_from_slice(b"VDPL");
        v1_meta.extend_from_slice(&0_u32.to_le_bytes());
        v1_meta.extend_from_slice(&0_u32.to_le_bytes());
        let trl_crc = storage::crc32(&v1_meta[41..]);
        v1_meta.extend_from_slice(&trl_crc.to_le_bytes());

        fs::write(v1_dir.join("world.meta"), &v1_meta).unwrap();
        {
            const META_TABLE: redb::TableDefinition<'_, &str, &[u8]> =
                redb::TableDefinition::new("world_meta");
            let db = redb::Database::open(v1_dir.join("world.redb")).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut t = txn.open_table(META_TABLE).unwrap();
                t.insert("world_meta", v1_meta.as_slice()).unwrap();
            }
            txn.commit().unwrap();
        }

        let (mut app, _) = setup_title_test_app(guard.0.clone());
        {
            let world = app.world_mut();
            let worlds = &world.resource::<TitleState>().worlds;
            assert_eq!(worlds.len(), 1);
            assert!(worlds[0].is_faulted());
            assert!(worlds[0].fault_reason().is_some_and(|r| r.contains("v1")));

            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                assert!(text.0.is_ascii(), "Non-ASCII UI text: {:?}", text.0);
                if *slot == TitleTextSlot::RowName(0) {
                    assert_eq!(text.0, format!("[FAULT] {v1_dir_name}"));
                }
            }
            let mut btn_q = world.query::<(&TitleButton, &Node, &Visibility)>();
            for (btn, node, vis) in btn_q.iter(world) {
                if matches!(btn.0, TitleAction::PlayRow(0) | TitleAction::RecoverRow(0)) {
                    assert_eq!(node.display, Display::None);
                    assert_eq!(*vis, Visibility::Hidden);
                }
            }
        }

        click_title(&mut app, TitleAction::PlayRow(0));
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Title
        );
        assert!(app.world().non_send::<StreamerHost>().streamer.is_none());

        click_title(&mut app, TitleAction::DeleteRow(0));
        click_title(&mut app, TitleAction::ConfirmDelete);
        assert!(!v1_dir.exists());
        assert!(app.world().resource::<TitleState>().worlds.is_empty());
    }

    #[test]
    fn title_ui_ime_commit_inputs_chinese_toggles_ime_and_keeps_lossless_diag_dir_name() {
        let guard = TempSavesGuard::new("ime_commit_ui");
        let (mut app, window) = setup_title_test_app(guard.0.clone());

        assert!(!app.world().get::<Window>(window).unwrap().ime_enabled);
        click_title(&mut app, TitleAction::OpenNewWorld);
        assert_eq!(
            app.world().resource::<PauseMenuState>().active_page(),
            Some(UiPage::TitleNewWorld)
        );
        assert!(app.world().get::<Window>(window).unwrap().ime_enabled);

        // 切到 Seed 输入框时关闭 IME，切回 Name 输入框时恢复启用。
        click_title(&mut app, TitleAction::FocusField(InputField::Seed));
        assert!(!app.world().get::<Window>(window).unwrap().ime_enabled);
        click_title(&mut app, TitleAction::FocusField(InputField::Name));
        assert!(app.world().get::<Window>(window).unwrap().ime_enabled);

        // 清空默认 world-1 后通过真实的 Bevy Ime::Commit 事件提交中文名称。
        app.world_mut()
            .resource_mut::<TitleState>()
            .name_input
            .clear();
        app.world_mut().write_message(Ime::Commit {
            window,
            value: "我的世界".to_owned(),
        });
        app.update();
        assert_eq!(app.world().resource::<TitleState>().name_input, "我的世界");

        click_title(&mut app, TitleAction::CreateAndPlay);
        assert_eq!(
            app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        assert!(!app.world().get::<Window>(window).unwrap().ime_enabled);

        // 诊断上下文持有无损 YYYY-MM-DD_XXXX 磁盘目录名，绝不传入有损 "????"。
        let listed = storage::list_worlds(&guard.0);
        assert_eq!(listed.len(), 1);
        let active_dir = app
            .world()
            .resource::<WorldSyncState>()
            .active_world_name()
            .expect("active world dir name")
            .to_owned();
        assert!(storage::is_date_crockford_world_dir_name(&active_dir));
        assert_eq!(active_dir, listed[0].dir_name);
        let storage = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .and_then(|s| s.storage())
            .expect("active storage");
        assert_eq!(storage.meta().display_name, "我的世界");
    }

    #[test]
    fn title_ui_disambiguates_colliding_visible_labels_and_resets_faulted_display_name() {
        let guard = TempSavesGuard::new("visible_collision_and_fault_reset");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);

        // 1. 两个不同中文显示名经 ASCII 映射后同为 "????"，必须附带 [<dir_name>] 消除碰撞；
        //    同时覆盖本身含 "[...]" 后缀的显示名碰撞。
        let dir_cn_a = create_test_world(&guard.0, "世界甲", 11, &base_reg).unwrap();
        let dir_cn_b = create_test_world(&guard.0, "世界乙", 22, &base_reg).unwrap();
        let dir_bracket_x = create_test_world(&guard.0, "Alpha", 33, &base_reg).unwrap();
        let dir_bracket_y = create_test_world(&guard.0, "Alpha", 44, &base_reg).unwrap();

        let cn_a_name = dir_cn_a.file_name().unwrap().to_str().unwrap().to_owned();
        let cn_b_name = dir_cn_b.file_name().unwrap().to_str().unwrap().to_owned();
        let bx_name = dir_bracket_x
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let by_name = dir_bracket_y
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let dir_literal =
            create_test_world(&guard.0, &format!("Alpha [{bx_name}]"), 55, &base_reg).unwrap();
        let lit_name = dir_literal
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        for name in [&cn_a_name, &cn_b_name, &bx_name, &by_name, &lit_name] {
            assert!(
                storage::is_date_crockford_world_dir_name(name),
                "unexpected dir_name={name}"
            );
        }
        let unique_dirs: HashSet<&str> = [
            cn_a_name.as_str(),
            cn_b_name.as_str(),
            bx_name.as_str(),
            by_name.as_str(),
            lit_name.as_str(),
        ]
        .into_iter()
        .collect();
        assert_eq!(unique_dirs.len(), 5);

        let (mut app, _) = setup_title_test_app(guard.0.clone());
        {
            let world = app.world_mut();
            let count = world.resource::<TitleState>().worlds.len();
            assert_eq!(count, 5);
            let mut row_labels = Vec::new();
            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                assert!(text.0.is_ascii(), "Non-ASCII UI text: {:?}", text.0);
                if let TitleTextSlot::RowName(idx) = *slot
                    && idx < count
                {
                    row_labels.push(text.0.clone());
                }
            }
            let unique: HashSet<&str> = row_labels.iter().map(String::as_str).collect();
            assert_eq!(
                unique.len(),
                5,
                "every visible row label must be unique: {row_labels:?}"
            );
            assert!(
                row_labels
                    .iter()
                    .any(|s| s == &format!("??? [{cn_a_name}]"))
            );
            assert!(
                row_labels
                    .iter()
                    .any(|s| s == &format!("??? [{cn_b_name}]"))
            );
            assert!(
                row_labels
                    .iter()
                    .any(|s| s == &format!("Alpha [{bx_name}] [{lit_name}]"))
            );
            assert!(
                row_labels
                    .iter()
                    .any(|s| s == &format!("Alpha [{bx_name}]"))
            );
            assert!(
                row_labels
                    .iter()
                    .any(|s| s == &format!("Alpha [{by_name}]"))
            );
        }

        // 2. 运行时确认主库故障后，display_name 必须同步回退为 dir_name 并显示 [FAULT] <dir_name>。
        let fault_guard = TempSavesGuard::new("runtime_fault_display_reset");
        let fault_dir =
            create_test_world(&fault_guard.0, "My Custom World", 77, &base_reg).unwrap();
        let fault_dir_name = fault_dir.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(storage::is_date_crockford_world_dir_name(&fault_dir_name));
        let redb_path = fault_dir.join("world.redb");
        let mut bytes = fs::read(&redb_path).unwrap();
        bytes.pop();
        fs::write(&redb_path, &bytes).unwrap();

        let (mut fault_app, _) = setup_title_test_app(fault_guard.0.clone());
        assert_eq!(
            fault_app.world().resource::<TitleState>().worlds[0].display_name,
            "My Custom World"
        );
        click_title(&mut fault_app, TitleAction::PlayRow(0));
        {
            let world = fault_app.world_mut();
            let entry = &world.resource::<TitleState>().worlds[0];
            assert!(entry.is_faulted());
            assert_eq!(entry.display_name, fault_dir_name);
            let mut text_q = world.query::<(&TitleTextSlot, &Text)>();
            for (slot, text) in text_q.iter(world) {
                if *slot == TitleTextSlot::RowName(0) {
                    assert_eq!(text.0, format!("[FAULT] {fault_dir_name}"));
                }
            }
        }
    }

    #[test]
    fn title_ui_confirm_delete_aborts_if_world_replaced_externally_during_confirmation() {
        let guard = TempSavesGuard::new("confirm_delete_race");
        let base_reg = Arc::clone(&BaseContentRegistry::default().0);
        let world_dir = create_test_world(&guard.0, "CON", 111, &base_reg).unwrap();
        let world_dir_name = world_dir.file_name().unwrap().to_str().unwrap().to_owned();
        assert!(storage::is_date_crockford_world_dir_name(&world_dir_name));

        let (mut app, _) = setup_title_test_app(guard.0.clone());
        click_title(&mut app, TitleAction::DeleteRow(0));
        assert_eq!(
            app.world()
                .resource::<TitleState>()
                .pending_delete
                .as_ref()
                .map(|p| (p.dir_name.as_str(), p.display_name.as_str())),
            Some((world_dir_name.as_str(), "CON"))
        );

        // 待确认期间外部删掉原目录并用同一目录名替换为另一个显示名 "NUL" 的世界。
        fs::remove_dir_all(&world_dir).unwrap();
        let mut replacement_meta = storage::WorldMeta::with_seed(222);
        replacement_meta.display_name = "NUL".to_owned();
        replacement_meta.natural_palette = base_reg.natural_palette().to_vec();
        replacement_meta.block_palette = base_reg.block_palette().to_vec();
        WorldStorage::create_new(&world_dir, replacement_meta)
            .unwrap()
            .flush_and_shutdown()
            .unwrap();

        click_title(&mut app, TitleAction::ConfirmDelete);
        assert!(
            world_dir.is_dir(),
            "ConfirmDelete must abort instead of deleting replaced world"
        );
        assert!(
            app.world()
                .resource::<TitleState>()
                .error
                .as_deref()
                .is_some_and(|e| e.contains("changed on disk"))
        );
        assert_eq!(
            app.world().resource::<TitleState>().worlds[0].display_name,
            "NUL"
        );

        // 重新点击删除并确认，才允许真正删除替换后的 "NUL"。
        click_title(&mut app, TitleAction::DeleteRow(0));
        click_title(&mut app, TitleAction::ConfirmDelete);
        assert!(!world_dir.exists());
        assert!(app.world().resource::<TitleState>().worlds.is_empty());
    }

    #[test]
    fn title_ui_same_frame_ime_commit_before_enter_and_tab_preserves_text_without_misrouting() {
        // 1. 同一帧内先收到 Ime::Commit("我的世界") 再收到 KeyCode::Enter：
        //    单次 app.update() 后必须完整写入 name_input 并立即创建该显示名的世界。
        let enter_guard = TempSavesGuard::new("ime_same_frame_enter");
        let (mut enter_app, enter_win) = setup_title_test_app(enter_guard.0.clone());
        click_title(&mut enter_app, TitleAction::OpenNewWorld);
        enter_app
            .world_mut()
            .resource_mut::<TitleState>()
            .name_input
            .clear();

        enter_app.world_mut().write_message(Ime::Commit {
            window: enter_win,
            value: "我的世界".to_owned(),
        });
        enter_app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::Enter,
            logical_key: Key::Enter,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: enter_win,
        });
        enter_app.update();

        assert_eq!(
            enter_app.world().resource::<TitleState>().name_input,
            "我的世界"
        );
        assert_eq!(
            enter_app.world().resource::<PauseMenuState>().mode,
            GameMode::Playing
        );
        let enter_storage = enter_app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .and_then(|s| s.storage())
            .expect("enter should create and open world");
        assert_eq!(enter_storage.meta().display_name, "我的世界");

        // 2. 同一帧内先收到 Ime::Commit("我的世界") 再收到 KeyCode::Tab：
        //    中文必须完整落入 name_input，随后才切焦点到 Seed（seed_input 保持为空）。
        let tab_guard = TempSavesGuard::new("ime_same_frame_tab");
        let (mut tab_app, tab_win) = setup_title_test_app(tab_guard.0.clone());
        click_title(&mut tab_app, TitleAction::OpenNewWorld);
        tab_app
            .world_mut()
            .resource_mut::<TitleState>()
            .name_input
            .clear();

        tab_app.world_mut().write_message(Ime::Commit {
            window: tab_win,
            value: "我的世界".to_owned(),
        });
        tab_app.world_mut().write_message(KeyboardInput {
            key_code: KeyCode::Tab,
            logical_key: Key::Tab,
            state: ButtonState::Pressed,
            text: None,
            repeat: false,
            window: tab_win,
        });
        tab_app.update();

        let title = tab_app.world().resource::<TitleState>();
        assert_eq!(title.name_input, "我的世界");
        assert!(title.seed_input.is_empty());
        assert_eq!(title.focused_field, InputField::Seed);
        assert!(!tab_app.world().get::<Window>(tab_win).unwrap().ime_enabled);
    }
}
