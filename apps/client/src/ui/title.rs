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
use content::ContentRegistry;
use simulation::{PlayMode, PlayerProfile, SafeSpawnQuery, find_safe_spawn};
use storage::{
    MAX_WORLD_DISPLAY_NAME_CHARS, WorldHealth, WorldStorage, WorldSummary,
    create_world_dir_with_spawn, delete_world_dir, inspect_world_health, list_worlds,
    next_default_world_name, normalize_world_display_name, parse_seed_input,
};
use voxel::ChunkCoord;
use worldgen::{GENERATOR_VERSION, TerrainConfig, TerrainGenerator, TerrainPreset};

use crate::app::data_paths::LocalDataPaths;
use crate::app::persist::{
    OpenWorldError, discard_active_world, format_db_fault_reason, format_io_save_error,
    open_world_storage, save_and_shutdown_world, shutdown_saved_world,
};
use crate::app::runtime::{WorldRuntime, resolve_saved_generator_config};
use crate::interaction::editing::EditState;
use crate::interaction::player::PlayerState;
use crate::ui::inventory::PlayerInventory;
use crate::ui::menu::{
    ACCENT_BG, ACCENT_BORDER, BTN_BG, BTN_BORDER, BTN_HOVER_BORDER, BTN_PRESS_BG, ButtonTone,
    CARD_BG, CARD_BORDER, MenuStep, OVERLAY_BG, PauseMenuState, PauseSaveError, QUIT_BG,
    QUIT_BORDER, ROW_BG, TEXT_MUTED, TEXT_PRIMARY, TEXT_WARN, TitleAvailable, UiPage,
    UnloadToTitle, apply_button_style, set_flex_vis, set_text,
};
use renderer::camera::{CameraState, FlyCamera, ViewConfig};
use renderer::light_volume::LightVolumeState;
use renderer::material::{
    BasePbrAtlasSlots, SharedTerrainMaterial, TerrainGlobals, TerrainMaterial,
    refresh_terrain_material,
};
use renderer::world_sync::{ActiveVoxelWorld, SharedRenderTelemetry, VisualHost, WorldSyncState};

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
    pub(crate) preset: TerrainPreset,
    pub(crate) error: Option<String>,
    confirmed_db_faults: HashMap<PathBuf, ConfirmedDbFault>,
}

/// 标题页「新建世界」表单默认推荐的综合史诗世界预设（底层 `TerrainPreset::default()` 仍保留 `ClassicHills` 以延续历史基准曲线）。
const DEFAULT_NEW_WORLD_PRESET: TerrainPreset = TerrainPreset::EpicOverworld;

impl TitleState {
    fn new(saves_root: &Path) -> Self {
        Self {
            worlds: list_worlds(saves_root),
            page_index: 0,
            pending_delete: None,
            focused_field: InputField::Name,
            name_input: String::new(),
            seed_input: String::new(),
            preset: DEFAULT_NEW_WORLD_PRESET,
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
        self.preset = DEFAULT_NEW_WORLD_PRESET;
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
    CyclePreset,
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
    PresetField,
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
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Stretch,
            row_gap: Val::Px(6.0),
            ..default()
        })
        .with_children(|row| {
            row.spawn((
                Text::new("Terrain Preset"),
                TextFont::from_font_size(FontSize::Px(13.0)),
                TextColor(TEXT_MUTED),
            ));
            row.spawn((
                TitleButton(TitleAction::CyclePreset),
                RelativeCursorPosition::default(),
                Node {
                    width: Val::Percent(100.0),
                    height: Val::Px(38.0),
                    padding: UiRect::horizontal(Val::Px(12.0)),
                    align_items: AlignItems::Center,
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(6.0)),
                    ..default()
                },
                BackgroundColor(BTN_BG),
                BorderColor::all(BTN_BORDER),
            ))
            .with_child((
                TitleTextSlot::PresetField,
                Text::new(DEFAULT_NEW_WORLD_PRESET.label()),
                TextFont::from_font_size(FontSize::Px(14.0)),
                TextColor(TEXT_PRIMARY),
            ));
        });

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
    runtime: ResMut<'w, WorldRuntime>,
    voxel_world_slot: NonSendMut<'w, ActiveVoxelWorld>,
    visual_host: NonSendMut<'w, VisualHost>,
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
        TitleAction::CyclePreset => {
            title.preset = title.preset.next();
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

fn create_new_world_with_safe_spawn(
    saves_dir: &Path,
    display_name: &str,
    seed: u64,
    preset: TerrainPreset,
    base_registry: &ContentRegistry,
) -> Result<PathBuf, String> {
    let generator = TerrainGenerator::new(TerrainConfig::with_preset(seed, preset));
    let spawn = find_safe_spawn(&generator, SafeSpawnQuery::default());
    let default_player = crate::app::persist::profile_to_persisted(&PlayerProfile::default());
    create_world_dir_with_spawn(
        saves_dir,
        display_name,
        seed,
        preset.as_str(),
        GENERATOR_VERSION,
        base_registry.natural_palette(),
        base_registry.block_palette(),
        Some(&default_player),
        Some(spawn.eye_pos),
    )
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
    let world_dir = match create_new_world_with_safe_spawn(
        &lifecycle.data_paths.saves_dir(),
        &valid_name,
        seed,
        title.preset,
        &lifecycle.base_registry.0,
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
    if lifecycle.voxel_world_slot.0.is_some() || lifecycle.runtime.storage().is_some() {
        release_active_world(lifecycle).map_err(|message| OpenWorldError {
            message,
            confirmed_db_fault: None,
        })?;
    }

    let (storage, meta, bound_registry) =
        open_world_storage(world_dir, &lifecycle.base_registry.0)?;
    // 在改写任何客户端相机/背包/材质运行态前，先完成地形生成器版本与规范预设校验。
    let _ = resolve_saved_generator_config(&meta).map_err(|message| OpenWorldError {
        message,
        confirmed_db_fault: None,
    })?;
    let bound_arc = Arc::new(bound_registry);
    let raw_player = storage.load_player_state().map_err(|err| {
        let confirmed_db_fault =
            WorldStorage::is_confirmed_db_fault_error(&err).then(|| format_db_fault_reason(&err));
        OpenWorldError {
            message: format_io_save_error("Failed to load player profile from world.redb", &err),
            confirmed_db_fault,
        }
    })?;
    let profile = crate::app::persist::persisted_to_profile(raw_player.as_ref(), &bound_arc)
        .map_err(|message| OpenWorldError {
            message: format!("Failed to load player profile from world.redb: {message}"),
            confirmed_db_fault: None,
        })?;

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
    lifecycle
        .runtime
        .attach_world(
            &mut lifecycle.voxel_world_slot,
            &mut lifecycle.visual_host,
            &mut lifecycle.sync,
            Some(storage),
            world_name,
            meta.seed,
            TerrainPreset::default(),
            lifecycle.view_config.lod_max,
            &bound_arc,
        )
        .map_err(|message| OpenWorldError {
            message,
            confirmed_db_fault: None,
        })?;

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
    let shutdown_err = shutdown_saved_world(
        &mut lifecycle.runtime,
        &mut lifecycle.voxel_world_slot,
        &mut lifecycle.visual_host,
        None,
    );
    finish_teardown_to_title(menu, title, lifecycle, left_held, shutdown_err);
}

fn discard_world_to_title(
    menu: &mut PauseMenuState,
    title: &mut TitleState,
    lifecycle: &mut WorldLifecycleParams,
    left_held: bool,
) {
    discard_active_world(
        &mut lifecycle.runtime,
        &mut lifecycle.voxel_world_slot,
        &mut lifecycle.visual_host,
        None,
    );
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

fn release_active_world(lifecycle: &mut WorldLifecycleParams) -> Result<(), String> {
    if lifecycle.voxel_world_slot.0.is_some() || lifecycle.runtime.storage().is_some() {
        save_and_shutdown_world(
            &mut lifecycle.runtime,
            &mut lifecycle.voxel_world_slot,
            &mut lifecycle.visual_host,
            &lifecycle.cam_state,
            &lifecycle.player,
            lifecycle.fly_cam.single().ok(),
            Some(&lifecycle.inventory.profile),
        )?;
    }
    teardown_session_state(lifecycle);
    Ok(())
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
            TitleAction::FocusField(_)
            | TitleAction::CyclePreset
            | TitleAction::CreateAndPlay
            | TitleAction::BackToList => false,
        },
        UiPage::TitleNewWorld => matches!(
            action,
            TitleAction::FocusField(_)
                | TitleAction::CyclePreset
                | TitleAction::CreateAndPlay
                | TitleAction::BackToList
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
                TitleTextSlot::PresetField => {
                    set_text(&mut text, title.preset.label());
                    color.0 = TEXT_PRIMARY;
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
    use super::*;
    use crate::app::persist::TempWorldDir;

    #[test]
    fn new_world_title_state_defaults_to_epic_overworld_while_engine_default_stays_classic() {
        assert_eq!(TerrainPreset::default(), TerrainPreset::ClassicHills);
        let dir = TempWorldDir::prepare().expect("temp dir");
        let mut title = TitleState::new(dir.path());
        assert_eq!(title.preset, TerrainPreset::EpicOverworld);
        title.preset = TerrainPreset::SkyIslands;
        title.prepare_new_world(dir.path());
        assert_eq!(title.preset, TerrainPreset::EpicOverworld);
    }

    #[test]
    fn create_new_world_persists_safe_spawn_and_reopen_preserves_saved_player_pos() {
        let dir = TempWorldDir::prepare().expect("temp dir");
        let base_registry = ContentRegistry::builtin_core();
        let seed = 0x2026_1230_u64;

        for preset in [TerrainPreset::EpicOverworld, TerrainPreset::SkyIslands] {
            let expected_spawn = find_safe_spawn(
                &TerrainGenerator::new(TerrainConfig::with_preset(seed, preset)),
                SafeSpawnQuery::default(),
            );
            let world_dir = create_new_world_with_safe_spawn(
                dir.path(),
                preset.as_str(),
                seed,
                preset,
                base_registry,
            )
            .expect("create new world with safe spawn");

            let (storage, meta, _) =
                open_world_storage(&world_dir, base_registry).expect("open created world");
            assert_eq!(meta.player_pos, expected_spawn.eye_pos);
            assert_ne!(meta.player_pos, CameraState::DEFAULT_SPAWN_POS);

            // 模拟玩家移动后保存自定义坐标，再次重开不得被安全出生点覆盖。
            let moved_pos = [123.5_f32, 77.25, -45.75];
            let mut moved_meta = meta;
            moved_meta.player_pos = moved_pos;
            storage
                .save_meta(moved_meta)
                .expect("save moved player_pos");
            storage.flush_and_shutdown().expect("shutdown");

            let (reopened, reopened_meta, _) =
                open_world_storage(&world_dir, base_registry).expect("reopen saved world");
            assert_eq!(reopened_meta.player_pos, moved_pos);
            reopened.flush_and_shutdown().expect("shutdown reopened");
        }
    }
}
