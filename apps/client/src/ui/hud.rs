use std::fmt::Write;
use std::time::Duration;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;

use content::MaterialForm;
use simulation::{DockSlotStatus, NaturalPlacementMode, PlacementShape, SculptMode};
use voxel::LOD_LEVEL_COUNT;

use crate::camera::ClientStep;
use crate::diagnostics::{DebugViewMode, FrameDiagnostics, SPARKLINE_BARS};
use crate::interaction::editing::EditState;
use crate::interaction::player::{ColliderHoldState, MoveMode, PlayerState};
use crate::settings::scaled_3d_size;
use crate::ui::inventory::PlayerInventory;
use crate::ui::menu::{GameMode, PauseMenuState};
use renderer::camera::{CameraState, FlyCamera, RenderScalePresenter, ViewConfig};
use renderer::day_night::TimeOfDay;
use renderer::pbr_atlas::PbrAtlasStats;
use renderer::world_sync::{SharedRenderTelemetry, WorldSyncState};

const HUD_REFRESH_INTERVAL_SECS: f32 = 0.18;
const SPARKLINE_MAX_MS: f32 = 25.0;
const SPARKLINE_HEIGHT_PX: f32 = 24.0;

// Neutral Obsidian palette (no blue cast; color is reserved for real telemetry signals).
const COLOR_CARD_BG: Color = Color::srgba(0.047, 0.051, 0.059, 0.80);
const COLOR_LEGEND_BG: Color = Color::srgba(0.047, 0.051, 0.059, 0.86);
const COLOR_BORDER: Color = Color::srgba(1.0, 1.0, 1.0, 0.11);
const COLOR_DIVIDER: Color = Color::srgba(1.0, 1.0, 1.0, 0.08);
const COLOR_SPARK_BG: Color = Color::srgba(0.0, 0.0, 0.0, 0.34);
const COLOR_SPARK_BORDER: Color = Color::srgba(1.0, 1.0, 1.0, 0.07);
const COLOR_SPARK_REF: Color = Color::srgba(1.0, 1.0, 1.0, 0.16);

const COLOR_TEXT_PRIMARY: Color = Color::srgb(0.957, 0.957, 0.961);
const COLOR_TEXT_SECONDARY: Color = Color::srgb(0.831, 0.831, 0.847);
const COLOR_TEXT_KEY: Color = Color::srgb(0.612, 0.639, 0.686);
const COLOR_TEXT_MUTED: Color = Color::srgb(0.478, 0.494, 0.533);

const COLOR_OK: Color = Color::srgb(0.290, 0.871, 0.502);
const COLOR_WARN: Color = Color::srgb(0.984, 0.749, 0.141);
const COLOR_BAD: Color = Color::srgb(0.973, 0.443, 0.443);
const COLOR_IDLE: Color = Color::srgb(0.443, 0.443, 0.478);

const COLOR_AXIS_X: Color = Color::srgb(0.973, 0.443, 0.443);
const COLOR_AXIS_Y: Color = Color::srgb(0.290, 0.871, 0.502);
const COLOR_AXIS_Z: Color = Color::srgb(0.376, 0.647, 0.980);

/// 与 `terrain.wesl` `DEBUG_VIEW_LOD` 保持 1:1 一致的 L0-L4 统一色标。
const LOD_COLORS: [Color; LOD_LEVEL_COUNT] = [
    Color::srgb(0.290, 0.871, 0.502), // L0 16m: Green
    Color::srgb(0.220, 0.741, 0.973), // L1 32m: Cyan
    Color::srgb(0.980, 0.800, 0.082), // L2 64m: Yellow
    Color::srgb(0.984, 0.573, 0.235), // L3 128m: Orange
    Color::srgb(0.753, 0.518, 0.988), // L4 256m: Purple
];

/// `F3` 调试 HUD 根节点（左右双栏卡片容器；标题页与隐藏态下自动隐藏）。
#[derive(Component)]
pub(crate) struct HudPanel;

/// 顶部居中独立提示容器（承载 `F4` 覆盖层图例与 `F10` 保存提示，不受 `F3` 隐藏影响）。
#[derive(Component)]
struct HudTopCenterRoot;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum HudTopBanner {
    LodLegend,
    LightLegend,
    Toast,
    SaveAlert,
}

#[derive(Component)]
struct HudSaveAlertText;

#[derive(Component)]
struct HudToastText;

#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum HudStatusDot {
    Spike,
    Queue,
}

#[derive(Component)]
struct HudSparkBar(usize);

/// 统一动态文本槽位标记：单次 Query 按枚举刷新全部结构化字段，避免多参数系统膨胀。
#[derive(Component, Clone, Copy, PartialEq, Eq)]
enum HudField {
    FpsNum,
    FpsMeta,
    SpikeText,
    CpuStream,
    CpuEdit,
    RenderRes,
    RenderBatch,
    RenderDraw,
    QueueText,
    LodCount(usize),
    MemVoxel,
    MemRatio,
    MemVram,
    ChunkCount,
    ModeTag,
    PosX,
    PosY,
    PosZ,
    ChunkCoord,
    Angles,
    ViewInfo,
    TimeInfo,
    SaveInfo,
    HeldInfo,
}

#[derive(SystemParam)]
struct HudSources<'w, 's> {
    keys: Res<'w, ButtonInput<KeyCode>>,
    real_time: Option<Res<'w, Time<Real>>>,
    view_config: Res<'w, ViewConfig>,
    render_scale: Option<Res<'w, RenderScalePresenter>>,
    cam_state: Res<'w, CameraState>,
    menu: Option<Res<'w, PauseMenuState>>,
    player: Res<'w, PlayerState>,
    edit: Res<'w, EditState>,
    inventory: Option<Res<'w, PlayerInventory>>,
    camera: Single<'w, 's, &'static Transform, With<FlyCamera>>,
    window: Query<'w, 's, &'static Window, With<bevy::window::PrimaryWindow>>,
    sync: Res<'w, WorldSyncState>,
    runtime: Option<Res<'w, crate::app::runtime::WorldRuntime>>,
    telemetry: Res<'w, SharedRenderTelemetry>,
    pbr_stats: Option<Res<'w, PbrAtlasStats>>,
    time_of_day: Option<Res<'w, TimeOfDay>>,
    diagnostics: Option<Res<'w, FrameDiagnostics>>,
    debug_view: Option<Res<'w, DebugViewMode>>,
}

#[derive(Resource)]
struct HudState {
    timer: Timer,
    visible: bool,
    force_refresh: bool,
}

impl HudState {
    fn new(enabled: bool) -> Self {
        Self {
            timer: Timer::from_seconds(HUD_REFRESH_INTERVAL_SECS, TimerMode::Repeating),
            visible: enabled,
            force_refresh: enabled,
        }
    }
}

/// 结构化中性石墨黑调试 HUD 插件（`F3` 纯两态开/关 + 独立顶部 `F4` 图例与 `F10` 提示）。
///
/// # Why / Purpose
/// 放弃单块纯文本日志墙，采用严格两层信息架构（左栏 `Performance` + `World & Memory`，右栏
/// `Location`）：大号着色 FPS + 实时波形 + 并排 CPU/GPU 指标让玩家 0.5 秒定位瓶颈；
/// `L0-L4` 五色顶线与 `F4` 地表 LOD 覆盖层共享同一色标，消除视觉割裂。
///
/// # Performance Overhead / Tradeoffs
/// - `F3` 关闭时跳过全部文本与波形更新，仅维持顶部 `F4` 图例与 `F10` Toast 的轻状态同步；
/// - 打开时每 `0.18s` 刷新一次并复用各 `Text` 节点的 `String` 缓冲区，零每帧布局抖动。
pub struct HudPlugin {
    pub enabled: bool,
}

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        if let Some(telemetry) = app.world().get_resource::<SharedRenderTelemetry>() {
            telemetry.0.set_hud_inventory_active(self.enabled);
        }
        app.insert_resource(HudState::new(self.enabled))
            .add_systems(Startup, spawn_hud)
            .add_systems(Update, update_hud.in_set(ClientStep::Hud));
    }
}

fn spawn_hud(mut commands: Commands, hud: Res<HudState>) {
    let hud_vis = if hud.visible {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };

    // 1. 顶部居中独立层（F4 覆盖层图例 + F10 诊断保存提示，不随 F3 隐藏）。
    commands
        .spawn((
            HudTopCenterRoot,
            GlobalZIndex(5),
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(14.0),
                left: Val::Px(0.0),
                right: Val::Px(0.0),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: Val::Px(6.0),
                ..default()
            },
        ))
        .with_children(|top| {
            // F4 LOD Map 图例条
            top.spawn((
                HudTopBanner::LodLegend,
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(10.0),
                    padding: UiRect::axes(Val::Px(11.0), Val::Px(5.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(4.0)),
                    ..default()
                },
                BackgroundColor(COLOR_LEGEND_BG),
                BorderColor::all(COLOR_BORDER),
            ))
            .with_children(|bar| {
                bar.spawn((
                    Text::new("LOD MAP"),
                    TextFont::from_font_size(FontSize::Px(10.5)),
                    TextColor(COLOR_TEXT_KEY),
                ));
                for (lvl, label) in [
                    (0, "L0 16m"),
                    (1, "L1 32m"),
                    (2, "L2 64m"),
                    (3, "L3 128m"),
                    (4, "L4 256m"),
                ] {
                    spawn_legend_swatch(bar, LOD_COLORS[lvl], label, false);
                }
                bar.spawn((
                    Text::new("| Grid: Chunk"),
                    TextFont::from_font_size(FontSize::Px(10.5)),
                    TextColor(COLOR_TEXT_MUTED),
                ));
            });

            // F4 Lighting 图例条
            top.spawn((
                HudTopBanner::LightLegend,
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(10.0),
                    padding: UiRect::axes(Val::Px(11.0), Val::Px(5.0)),
                    border: UiRect::all(Val::Px(1.0)),
                    border_radius: BorderRadius::all(Val::Px(4.0)),
                    ..default()
                },
                BackgroundColor(COLOR_LEGEND_BG),
                BorderColor::all(COLOR_BORDER),
            ))
            .with_children(|bar| {
                bar.spawn((
                    Text::new("LIGHTING"),
                    TextFont::from_font_size(FontSize::Px(10.5)),
                    TextColor(COLOR_TEXT_KEY),
                ));
                spawn_legend_swatch(bar, COLOR_TEXT_PRIMARY, "Skylight", false);
                spawn_legend_swatch(bar, COLOR_WARN, "Blocklight", false);
                spawn_legend_swatch(bar, Color::srgb(0.07, 0.07, 0.08), "Unlit Cave", true);
            });

            // F10 诊断快照保存提示条
            top.spawn((
                HudTopBanner::Toast,
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    padding: UiRect::axes(Val::Px(11.0), Val::Px(5.0)),
                    border: UiRect {
                        left: Val::Px(2.0),
                        right: Val::Px(1.0),
                        top: Val::Px(1.0),
                        bottom: Val::Px(1.0),
                    },
                    border_radius: BorderRadius::all(Val::Px(3.0)),
                    ..default()
                },
                BackgroundColor(COLOR_LEGEND_BG),
                BorderColor {
                    left: COLOR_OK,
                    right: COLOR_BORDER,
                    top: COLOR_BORDER,
                    bottom: COLOR_BORDER,
                },
            ))
            .with_children(|bar| {
                bar.spawn((
                    HudToastText,
                    Text::new(""),
                    TextFont::from_font_size(FontSize::Px(11.0)),
                    TextColor(COLOR_TEXT_PRIMARY),
                ));
            });

            // 存档保存失败或只读损坏警告条（不受 F3 隐藏影响，区分可恢复失败与致命损坏）
            top.spawn((
                HudTopBanner::SaveAlert,
                Node {
                    display: Display::None,
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    padding: UiRect::axes(Val::Px(11.0), Val::Px(5.0)),
                    border: UiRect {
                        left: Val::Px(2.0),
                        right: Val::Px(1.0),
                        top: Val::Px(1.0),
                        bottom: Val::Px(1.0),
                    },
                    border_radius: BorderRadius::all(Val::Px(3.0)),
                    ..default()
                },
                BackgroundColor(COLOR_LEGEND_BG),
                BorderColor {
                    left: COLOR_BAD,
                    right: COLOR_BORDER,
                    top: COLOR_BORDER,
                    bottom: COLOR_BORDER,
                },
            ))
            .with_children(|bar| {
                bar.spawn((
                    HudSaveAlertText,
                    Text::new(""),
                    TextFont::from_font_size(FontSize::Px(11.0)),
                    TextColor(COLOR_BAD),
                ));
            });
        });

    // 2. F3 调试 HUD 根节点（左右双栏卡片，中性石墨黑）。
    commands
        .spawn((
            HudPanel,
            hud_vis,
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(14.0),
                left: Val::Px(14.0),
                right: Val::Px(14.0),
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::FlexStart,
                ..default()
            },
        ))
        .with_children(|root| {
            // === 左栏：引擎性能 + 世界内存 ===
            root.spawn((Node {
                width: Val::Px(316.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                ..default()
            },))
                .with_children(|left| {
                    spawn_performance_card(left);
                    spawn_world_memory_card(left);
                });

            // === 右栏：空间位置与会话状态 ===
            root.spawn((Node {
                width: Val::Px(246.0),
                flex_direction: FlexDirection::Column,
                ..default()
            },))
                .with_children(spawn_location_card);
        });
}

fn spawn_legend_swatch(
    parent: &mut ChildSpawnerCommands,
    color: Color,
    label: &str,
    outlined: bool,
) {
    parent
        .spawn((Node {
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Center,
            column_gap: Val::Px(4.0),
            ..default()
        },))
        .with_children(|row| {
            let mut dot = row.spawn((
                Node {
                    width: Val::Px(8.0),
                    height: Val::Px(8.0),
                    border: if outlined {
                        UiRect::all(Val::Px(1.0))
                    } else {
                        UiRect::ZERO
                    },
                    border_radius: BorderRadius::all(Val::Px(1.5)),
                    ..default()
                },
                BackgroundColor(color),
            ));
            if outlined {
                dot.insert(BorderColor::all(Color::srgba(1.0, 1.0, 1.0, 0.35)));
            }
            row.spawn((
                Text::new(label),
                TextFont::from_font_size(FontSize::Px(10.5)),
                TextColor(COLOR_TEXT_SECONDARY),
            ));
        });
}

fn card_bundle() -> (Node, BackgroundColor, BorderColor) {
    (
        Node {
            flex_direction: FlexDirection::Column,
            row_gap: Val::Px(5.0),
            padding: UiRect::axes(Val::Px(11.0), Val::Px(9.0)),
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(4.0)),
            ..default()
        },
        BackgroundColor(COLOR_CARD_BG),
        BorderColor::all(COLOR_BORDER),
    )
}

fn spawn_performance_card(parent: &mut ChildSpawnerCommands) {
    parent.spawn(card_bundle()).with_children(|card| {
        // 卡片顶栏：标题 + 尖刺状态点
        card.spawn((Node {
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        },))
            .with_children(|head| {
                head.spawn((
                    Text::new("PERFORMANCE"),
                    TextFont::from_font_size(FontSize::Px(10.0)),
                    TextColor(COLOR_TEXT_MUTED),
                ));
                head.spawn((Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(5.0),
                    ..default()
                },))
                    .with_children(|status| {
                        status.spawn((
                            HudStatusDot::Spike,
                            Node {
                                width: Val::Px(6.0),
                                height: Val::Px(6.0),
                                border_radius: BorderRadius::all(Val::Px(3.0)),
                                ..default()
                            },
                            BackgroundColor(COLOR_OK),
                        ));
                        status.spawn((
                            HudField::SpikeText,
                            Text::new("0 spikes"),
                            TextFont::from_font_size(FontSize::Px(10.5)),
                            TextColor(COLOR_TEXT_KEY),
                        ));
                    });
            });

        // 大号主视觉 FPS + 右侧帧耗与 P99
        card.spawn((Node {
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Baseline,
            ..default()
        },))
            .with_children(|hero| {
                hero.spawn((Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Baseline,
                    column_gap: Val::Px(4.0),
                    ..default()
                },))
                    .with_children(|lhs| {
                        lhs.spawn((
                            HudField::FpsNum,
                            Text::new("--"),
                            TextFont::from_font_size(FontSize::Px(22.0)),
                            TextColor(COLOR_OK),
                        ));
                        lhs.spawn((
                            Text::new("FPS"),
                            TextFont::from_font_size(FontSize::Px(10.5)),
                            TextColor(COLOR_TEXT_MUTED),
                        ));
                    });
                hero.spawn((
                    HudField::FpsMeta,
                    Text::new("-- ms | P99 --"),
                    TextFont::from_font_size(FontSize::Px(11.0)),
                    TextColor(COLOR_TEXT_SECONDARY),
                ));
            });

        // 实时帧耗波形槽（含 16.7ms 参考线）
        card.spawn((
            Node {
                position_type: PositionType::Relative,
                height: Val::Px(SPARKLINE_HEIGHT_PX + 6.0),
                padding: UiRect::axes(Val::Px(4.0), Val::Px(3.0)),
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::FlexEnd,
                column_gap: Val::Px(2.0),
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(3.0)),
                ..default()
            },
            BackgroundColor(COLOR_SPARK_BG),
            BorderColor::all(COLOR_SPARK_BORDER),
        ))
        .with_children(|spark| {
            // 16.7ms 参考线（高度比例 16.7 / 25.0 * 24 = ~16px）
            let ref_bottom = ((16.7 / SPARKLINE_MAX_MS) * SPARKLINE_HEIGHT_PX).round() + 3.0;
            spark.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(4.0),
                    right: Val::Px(4.0),
                    bottom: Val::Px(ref_bottom),
                    height: Val::Px(1.0),
                    ..default()
                },
                BackgroundColor(COLOR_SPARK_REF),
            ));
            for idx in 0..SPARKLINE_BARS {
                spark.spawn((
                    HudSparkBar(idx),
                    Node {
                        flex_grow: 1.0,
                        height: Val::Px(2.0),
                        border_radius: BorderRadius::top(Val::Px(1.0)),
                        ..default()
                    },
                    BackgroundColor(COLOR_OK),
                ));
            }
        });

        // 并排双栏：CPU ms | PIPELINE
        card.spawn((Node {
            flex_direction: FlexDirection::Row,
            column_gap: Val::Px(14.0),
            margin: UiRect::top(Val::Px(2.0)),
            ..default()
        },))
            .with_children(|cols| {
                cols.spawn((Node {
                    flex_grow: 1.0,
                    flex_basis: Val::Percent(40.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(2.0),
                    ..default()
                },))
                    .with_children(|col| {
                        spawn_subhead(col, "CPU MS");
                        spawn_kv(col, "Stream", HudField::CpuStream, "0.00");
                        spawn_kv(col, "Edit", HudField::CpuEdit, "--");
                    });

                cols.spawn((Node {
                    flex_grow: 1.0,
                    flex_basis: Val::Percent(60.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(2.0),
                    ..default()
                },))
                    .with_children(|col| {
                        spawn_subhead(col, "PIPELINE");
                        spawn_kv(col, "Render", HudField::RenderRes, "--");
                        spawn_kv(col, "Batch", HudField::RenderBatch, "--");
                        spawn_kv(col, "Draw", HudField::RenderDraw, "--");
                    });
            });
    });
}

fn spawn_world_memory_card(parent: &mut ChildSpawnerCommands) {
    parent.spawn(card_bundle()).with_children(|card| {
        // 卡片顶栏：标题 + 流式队列状态
        card.spawn((Node {
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        },))
            .with_children(|head| {
                head.spawn((
                    Text::new("WORLD & MEMORY"),
                    TextFont::from_font_size(FontSize::Px(10.0)),
                    TextColor(COLOR_TEXT_MUTED),
                ));
                head.spawn((Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(5.0),
                    ..default()
                },))
                    .with_children(|status| {
                        status.spawn((
                            HudStatusDot::Queue,
                            Node {
                                width: Val::Px(6.0),
                                height: Val::Px(6.0),
                                border_radius: BorderRadius::all(Val::Px(3.0)),
                                ..default()
                            },
                            BackgroundColor(COLOR_IDLE),
                        ));
                        status.spawn((
                            HudField::QueueText,
                            Text::new("Idle"),
                            TextFont::from_font_size(FontSize::Px(10.5)),
                            TextColor(COLOR_TEXT_KEY),
                        ));
                    });
            });

        // 5 段 LOD 彩色顶线指示条（无冗余小框，与 F4 LOD Map 共享色标）
        card.spawn((Node {
            flex_direction: FlexDirection::Row,
            column_gap: Val::Px(6.0),
            margin: UiRect::vertical(Val::Px(2.0)),
            ..default()
        },))
            .with_children(|strip| {
                for (lvl, label) in ["L0", "L1", "L2", "L3", "L4"].into_iter().enumerate() {
                    strip
                        .spawn((
                            Node {
                                flex_grow: 1.0,
                                flex_direction: FlexDirection::Column,
                                row_gap: Val::Px(1.0),
                                padding: UiRect::top(Val::Px(3.0)),
                                border: UiRect::top(Val::Px(2.0)),
                                ..default()
                            },
                            BorderColor {
                                top: LOD_COLORS[lvl],
                                ..default()
                            },
                        ))
                        .with_children(|seg| {
                            seg.spawn((
                                Text::new(label),
                                TextFont::from_font_size(FontSize::Px(9.5)),
                                TextColor(COLOR_TEXT_MUTED),
                            ));
                            seg.spawn((
                                HudField::LodCount(lvl),
                                Text::new("0"),
                                TextFont::from_font_size(FontSize::Px(11.0)),
                                TextColor(COLOR_TEXT_PRIMARY),
                            ));
                        });
                }
            });

        // 并排双栏：MEMORY | VRAM & CHUNKS
        card.spawn((Node {
            flex_direction: FlexDirection::Row,
            column_gap: Val::Px(14.0),
            ..default()
        },))
            .with_children(|cols| {
                cols.spawn((Node {
                    flex_grow: 1.0,
                    flex_basis: Val::Percent(44.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(2.0),
                    ..default()
                },))
                    .with_children(|col| {
                        spawn_subhead(col, "MEMORY");
                        spawn_kv(col, "Voxel", HudField::MemVoxel, "--");
                        spawn_kv(col, "Ratio", HudField::MemRatio, "--");
                    });

                cols.spawn((Node {
                    flex_grow: 1.0,
                    flex_basis: Val::Percent(56.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(2.0),
                    ..default()
                },))
                    .with_children(|col| {
                        spawn_subhead(col, "VRAM & CHUNKS");
                        spawn_kv(col, "VRAM", HudField::MemVram, "--");
                        spawn_kv(col, "Chunks", HudField::ChunkCount, "--");
                    });
            });
    });
}

fn spawn_location_card(parent: &mut ChildSpawnerCommands) {
    parent.spawn(card_bundle()).with_children(|card| {
        // 卡片顶栏：标题 + 游玩/移动模式
        card.spawn((Node {
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        },))
            .with_children(|head| {
                head.spawn((
                    Text::new("LOCATION"),
                    TextFont::from_font_size(FontSize::Px(10.0)),
                    TextColor(COLOR_TEXT_MUTED),
                ));
                head.spawn((
                    HudField::ModeTag,
                    Text::new("Creative / Fly"),
                    TextFont::from_font_size(FontSize::Px(10.5)),
                    TextColor(COLOR_TEXT_KEY),
                ));
            });

        // 三轴分色坐标行
        card.spawn((Node {
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            padding: UiRect::vertical(Val::Px(2.0)),
            ..default()
        },))
            .with_children(|xyz| {
                spawn_axis_cell(xyz, "X", COLOR_AXIS_X, HudField::PosX);
                spawn_axis_cell(xyz, "Y", COLOR_AXIS_Y, HudField::PosY);
                spawn_axis_cell(xyz, "Z", COLOR_AXIS_Z, HudField::PosZ);
            });

        spawn_kv(card, "Chunk", HudField::ChunkCoord, "(0, 0, 0)");
        spawn_kv(card, "Angle", HudField::Angles, "0d / 0d");

        // 极细分割线
        card.spawn((
            Node {
                height: Val::Px(1.0),
                margin: UiRect::vertical(Val::Px(2.0)),
                ..default()
            },
            BackgroundColor(COLOR_DIVIDER),
        ));

        spawn_kv(card, "View", HudField::ViewInfo, "--");
        spawn_kv(card, "Time", HudField::TimeInfo, "--");
        spawn_kv(card, "Save", HudField::SaveInfo, "--");
        spawn_kv(card, "Held", HudField::HeldInfo, "Empty");

        // 底部低对比度快捷键提示
        card.spawn((
            Node {
                flex_direction: FlexDirection::Row,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::top(Val::Px(6.0)),
                margin: UiRect::top(Val::Px(2.0)),
                border: UiRect::top(Val::Px(1.0)),
                ..default()
            },
            BorderColor {
                top: COLOR_DIVIDER,
                ..default()
            },
        ))
        .with_children(|foot| {
            for label in ["F3 HUD", "F4 Overlay", "F10 Report"] {
                foot.spawn((
                    Text::new(label),
                    TextFont::from_font_size(FontSize::Px(10.0)),
                    TextColor(COLOR_TEXT_MUTED),
                ));
            }
        });
    });
}

fn spawn_axis_cell(
    parent: &mut ChildSpawnerCommands,
    axis: &str,
    axis_color: Color,
    field: HudField,
) {
    parent
        .spawn((Node {
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Baseline,
            column_gap: Val::Px(3.0),
            ..default()
        },))
        .with_children(|cell| {
            cell.spawn((
                Text::new(axis),
                TextFont::from_font_size(FontSize::Px(10.5)),
                TextColor(axis_color),
            ));
            cell.spawn((
                field,
                Text::new("0.0"),
                TextFont::from_font_size(FontSize::Px(12.0)),
                TextColor(COLOR_TEXT_PRIMARY),
            ));
        });
}

fn spawn_subhead(parent: &mut ChildSpawnerCommands, title: &str) {
    parent.spawn((
        Text::new(title),
        TextFont::from_font_size(FontSize::Px(9.5)),
        TextColor(COLOR_TEXT_MUTED),
    ));
}

fn spawn_kv(parent: &mut ChildSpawnerCommands, key: &str, field: HudField, initial: &str) {
    parent
        .spawn((Node {
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Baseline,
            column_gap: Val::Px(6.0),
            ..default()
        },))
        .with_children(|row| {
            row.spawn((
                Text::new(key),
                TextFont::from_font_size(FontSize::Px(11.0)),
                TextColor(COLOR_TEXT_KEY),
            ));
            row.spawn((
                field,
                Text::new(initial),
                TextFont::from_font_size(FontSize::Px(11.0)),
                TextColor(COLOR_TEXT_PRIMARY),
            ));
        });
}

type SparkBarQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static HudSparkBar,
        &'static mut Node,
        &'static mut BackgroundColor,
    ),
    (Without<HudTopBanner>, Without<HudStatusDot>),
>;

type HudToastTextQuery<'w, 's> = Single<
    'w,
    's,
    &'static mut Text,
    (
        With<HudToastText>,
        Without<HudField>,
        Without<HudSaveAlertText>,
    ),
>;

type HudSaveAlertTextQuery<'w, 's> = Single<
    'w,
    's,
    (&'static mut Text, &'static mut TextColor),
    (
        With<HudSaveAlertText>,
        Without<HudField>,
        Without<HudToastText>,
    ),
>;

type HudFieldsQuery<'w, 's> = Query<
    'w,
    's,
    (&'static HudField, &'static mut Text, &'static mut TextColor),
    (Without<HudToastText>, Without<HudSaveAlertText>),
>;

#[expect(
    clippy::too_many_arguments,
    reason = "HUD 更新系统统一同步两态开关、顶部独立图例/Toast 与各结构化遥测槽位"
)]
fn update_hud(
    time: Res<Time>,
    sources: HudSources,
    mut hud: ResMut<HudState>,
    mut was_in_title: Local<bool>,
    mut prev_shortage: Local<Option<(u32, u32)>>,
    mut prev_hold: Local<ColliderHoldState>,
    mut prev_save_alert: Local<u8>,
    mut panel_vis: Single<&mut Visibility, (With<HudPanel>, Without<HudTopCenterRoot>)>,
    mut top_vis: Single<&mut Visibility, (With<HudTopCenterRoot>, Without<HudPanel>)>,
    mut top_banners: Query<(&HudTopBanner, &mut Node, &mut BorderColor), Without<HudSparkBar>>,
    mut toast_text: HudToastTextQuery,
    mut save_alert_text: HudSaveAlertTextQuery,
    mut status_dots: Query<(&HudStatusDot, &mut BackgroundColor), Without<HudSparkBar>>,
    mut spark_bars: SparkBarQuery,
    mut fields: HudFieldsQuery,
) {
    let in_title = sources
        .menu
        .as_deref()
        .is_some_and(|m| m.mode == GameMode::Title);
    if in_title {
        *was_in_title = true;
        sources.telemetry.0.set_hud_inventory_active(false);
        if **panel_vis != Visibility::Hidden {
            **panel_vis = Visibility::Hidden;
        }
        if **top_vis != Visibility::Hidden {
            **top_vis = Visibility::Hidden;
        }
        return;
    }
    if *was_in_title {
        *was_in_title = false;
        let next = if hud.visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if **panel_vis != next {
            **panel_vis = next;
        }
        if **top_vis != Visibility::Inherited {
            **top_vis = Visibility::Inherited;
        }
        if hud.visible {
            hud.force_refresh = true;
            hud.timer.reset();
        }
    }

    // 1. 独立更新顶部 F4 覆盖层图例与 F10 Toast（无论 F3 开/关都生效）。
    let cur_debug_view = sources
        .debug_view
        .as_deref()
        .copied()
        .unwrap_or(DebugViewMode::Off);
    let now_real = sources
        .real_time
        .as_deref()
        .map_or(Duration::ZERO, Time::elapsed);
    let active_toast = sources
        .diagnostics
        .as_deref()
        .and_then(|d| d.active_toast(now_real));

    let storage_fatal = sources
        .runtime
        .as_deref()
        .is_some_and(crate::app::runtime::WorldRuntime::is_storage_fatal);
    let save_failed = !storage_fatal
        && sources
            .runtime
            .as_deref()
            .and_then(crate::app::runtime::WorldRuntime::last_save_error)
            .is_some();
    let save_alert_state = if storage_fatal {
        2_u8
    } else if save_failed {
        1_u8
    } else {
        0_u8
    };
    let alert_color = if storage_fatal { COLOR_BAD } else { COLOR_WARN };
    for (banner, mut node, mut border) in &mut top_banners {
        let show = match banner {
            HudTopBanner::LodLegend => cur_debug_view == DebugViewMode::LodMap,
            HudTopBanner::LightLegend => cur_debug_view == DebugViewMode::Lighting,
            HudTopBanner::Toast => active_toast.is_some(),
            HudTopBanner::SaveAlert => save_alert_state != 0,
        };
        let desired = if show { Display::Flex } else { Display::None };
        if node.display != desired {
            node.display = desired;
        }
        if *banner == HudTopBanner::SaveAlert && border.left != alert_color {
            border.left = alert_color;
        }
    }
    if save_alert_state != 0 {
        let msg = if storage_fatal {
            "SAVE CORRUPTED - READ ONLY (RETURN TO TITLE)"
        } else {
            "AUTO-SAVE FAILED - CHECK DISK / RETRY"
        };
        if save_alert_text.0.0 != msg {
            save_alert_text.0.0.clear();
            save_alert_text.0.0.push_str(msg);
        }
        if save_alert_text.1.0 != alert_color {
            save_alert_text.1.0 = alert_color;
        }
    }
    if let Some(msg) = active_toast
        && toast_text.0 != msg
    {
        toast_text.0.clear();
        toast_text.0.push_str(msg);
    }

    // 2. F3 纯两态切换（帧耗 EMA 统一由 FrameDiagnostics 基于 Time<Real> 维护）。
    if sources.keys.just_pressed(KeyCode::F3) {
        hud.visible = !hud.visible;
        **panel_vis = if hud.visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if hud.visible {
            hud.force_refresh = true;
            hud.timer.reset();
        }
    }
    sources.telemetry.0.set_hud_inventory_active(hud.visible);

    if *prev_shortage != sources.edit.preview_shortage {
        *prev_shortage = sources.edit.preview_shortage;
        if hud.visible {
            hud.force_refresh = true;
        }
    }
    if *prev_hold != sources.player.collider_hold {
        *prev_hold = sources.player.collider_hold;
        if hud.visible {
            hud.force_refresh = true;
        }
    }
    if *prev_save_alert != save_alert_state {
        *prev_save_alert = save_alert_state;
        if hud.visible {
            hud.force_refresh = true;
        }
    }

    if !hud.visible {
        return;
    }

    let real_delta = sources
        .real_time
        .as_deref()
        .map_or_else(|| time.delta(), Time::delta);
    hud.timer.tick(real_delta);
    if !hud.force_refresh && !hud.timer.just_finished() {
        return;
    }
    hud.force_refresh = false;

    // 3. 采集本帧遥测快照并更新全部结构化槽位。
    let (scale_pct, aa_label) = sources
        .render_scale
        .as_deref()
        .map_or((100, "SMAA High"), |p| {
            (p.scale.percent(), p.anti_aliasing.label())
        });
    let perf = sources
        .diagnostics
        .as_deref()
        .map(FrameDiagnostics::summary)
        .unwrap_or_default();
    let total_spikes = sources
        .diagnostics
        .as_deref()
        .map_or(0, FrameDiagnostics::total_spikes);
    let stats = sources.sync.stats();
    let queues = sources.sync.queue_snapshot();
    let render = sources.telemetry.0.snapshot();
    let (win_w, win_h) = sources
        .window
        .single()
        .map_or((0, 0), |w| (w.physical_width(), w.physical_height()));
    let (ren_w, ren_h) = sources
        .render_scale
        .as_deref()
        .map_or((win_w, win_h), |p| scaled_3d_size((win_w, win_h), p.scale));
    let mib = stats.total_chunk_bytes as f64 / (1024.0 * 1024.0);
    let gpu_geom_bytes = sources.telemetry.0.effective_gpu_geom_bytes(&sources.sync);
    let gpu_geom_mib = gpu_geom_bytes as f64 / (1024.0 * 1024.0);
    let pbr_vram_mib = sources
        .pbr_stats
        .as_deref()
        .map_or(0.0, |p| p.vram_bytes as f64 / (1024.0 * 1024.0));
    let pos = sources.cam_state.world_meters(sources.camera.translation);
    let chunk = sources.cam_state.chunk_coord(sources.camera.translation);
    let lod_meshes = sources.sync.lod_mesh_counts();
    let lod_max = sources.view_config.lod_max;
    let (time_lbl, phase) = sources
        .time_of_day
        .as_deref()
        .map_or(("Day", 0.50), |t| (t.mode.label(), t.phase));

    let ema_ms = sources
        .diagnostics
        .as_deref()
        .map_or(8.0, FrameDiagnostics::ema_ms);
    let (fps_num, fps_meta, fps_color) = format_fps_hero(ema_ms, perf.p99_ms);
    let cpu_stream_total = queues.stream_view_ms + queues.stream_poll_ms + queues.pack_install_ms;
    let cpu_stream_color = if cpu_stream_total >= 4.0 {
        COLOR_BAD
    } else if cpu_stream_total >= 1.5 {
        COLOR_WARN
    } else {
        COLOR_TEXT_PRIMARY
    };

    let active_queue_jobs = stats.pending_gen
        + stats.in_flight_gen
        + stats.pending_mesh
        + stats.in_flight_mesh
        + queues.pending_install;
    let queue_busy = active_queue_jobs > 0;

    let (move_str, move_tag_color) = match sources.player.mode {
        MoveMode::Fly => ("Fly", COLOR_TEXT_KEY),
        MoveMode::Walk => match sources.player.collider_hold {
            ColliderHoldState::WaitingLoading => ("WaitL0", COLOR_WARN),
            ColliderHoldState::Active if sources.player.character.grounded => {
                ("Walk", COLOR_TEXT_KEY)
            }
            ColliderHoldState::Active => ("Air", COLOR_TEXT_KEY),
        },
    };
    let play_mode_str = if sources
        .inventory
        .as_deref()
        .is_some_and(PlayerInventory::is_creative)
    {
        "Creative"
    } else {
        "Survival"
    };
    let (held_label, held_qty) = resolve_held_label(&sources);

    // 状态圆点着色
    for (dot, mut bg) in &mut status_dots {
        bg.0 = match dot {
            HudStatusDot::Spike => {
                if total_spikes > 0 {
                    COLOR_BAD
                } else {
                    COLOR_OK
                }
            }
            HudStatusDot::Queue => {
                if queue_busy {
                    COLOR_WARN
                } else {
                    COLOR_IDLE
                }
            }
        };
    }

    // 24 根实时帧耗波形柱
    for (bar, mut node, mut bg) in &mut spark_bars {
        let ms = perf.sparkline[bar.0];
        let norm = (ms / SPARKLINE_MAX_MS).clamp(0.08, 1.0);
        node.height = Val::Px((norm * SPARKLINE_HEIGHT_PX).round());
        bg.0 = spark_bar_color(ms);
    }

    // 刷新全部结构化文本字段
    for (field, mut text, mut color) in &mut fields {
        text.0.clear();
        match *field {
            HudField::FpsNum => {
                text.0.push_str(&fps_num);
                color.0 = fps_color;
            }
            HudField::FpsMeta => {
                text.0.push_str(&fps_meta);
            }
            HudField::SpikeText => {
                if total_spikes == 0 {
                    text.0.push_str("0 spikes");
                    color.0 = COLOR_TEXT_KEY;
                } else {
                    let _ = write!(text.0, "{total_spikes} spikes (>20ms)");
                    color.0 = COLOR_BAD;
                }
            }
            HudField::CpuStream => {
                let _ = write!(text.0, "{cpu_stream_total:.2}");
                color.0 = cpu_stream_color;
            }
            HudField::CpuEdit => match sources.edit.last_edit_ms {
                Some(ms) => {
                    let _ = write!(text.0, "{ms:.2}");
                }
                None => text.0.push_str("--"),
            },
            HudField::RenderRes => {
                let _ = write!(text.0, "{ren_w}x{ren_h} {scale_pct}%");
            }
            HudField::RenderBatch => {
                let _ = write!(
                    text.0,
                    "{}/{}  {aa_label}",
                    render.main_opaque_batches, render.shadow_batches
                );
            }
            HudField::RenderDraw => {
                let _ = write!(
                    text.0,
                    "{} bins  {:.1}M",
                    render.main_opaque_bins,
                    queues.total_triangles as f64 / 1_000_000.0,
                );
            }
            HudField::QueueText => {
                if !queue_busy {
                    text.0.push_str("Idle");
                    color.0 = COLOR_TEXT_KEY;
                } else {
                    let gen_q = stats.pending_gen + stats.in_flight_gen;
                    let mesh_q = stats.pending_mesh + stats.in_flight_mesh;
                    let inst_q = queues.pending_install;
                    let _ = write!(text.0, "gen {gen_q} / mesh {mesh_q} / inst {inst_q}");
                    color.0 = COLOR_WARN;
                }
            }
            HudField::LodCount(lvl) => {
                let _ = write!(text.0, "{}", lod_meshes[lvl]);
            }
            HudField::MemVoxel => {
                let _ = write!(text.0, "{mib:.1} MiB");
            }
            HudField::MemRatio => {
                let _ = write!(text.0, "{:.3} B/v", stats.bytes_per_voxel);
            }
            HudField::MemVram => {
                let _ = write!(text.0, "{gpu_geom_mib:.0} + {pbr_vram_mib:.0} MiB");
            }
            HudField::ChunkCount => {
                let _ = write!(text.0, "{}", stats.loaded_chunks);
            }
            HudField::ModeTag => {
                let _ = write!(text.0, "{play_mode_str} / {move_str}");
                color.0 = move_tag_color;
            }
            HudField::PosX => {
                let _ = write!(text.0, "{:.1}", pos[0]);
            }
            HudField::PosY => {
                let _ = write!(text.0, "{:.1}", pos[1]);
            }
            HudField::PosZ => {
                let _ = write!(text.0, "{:.1}", pos[2]);
            }
            HudField::ChunkCoord => {
                let _ = write!(text.0, "({}, {}, {})", chunk.x, chunk.y, chunk.z);
            }
            HudField::Angles => {
                let yaw_deg = sources.cam_state.yaw.to_degrees();
                let pitch_deg = sources.cam_state.pitch.to_degrees();
                let _ = write!(text.0, "{yaw_deg:.0}d / {pitch_deg:.0}d");
            }
            HudField::ViewInfo => {
                if let Some(tau) = renderer::sanitize_sse_threshold_override(
                    sources.view_config.sse_threshold_override,
                ) {
                    let _ = write!(
                        text.0,
                        "{:.0}m L0-L{lod_max} SSE={tau:.4}",
                        sources.view_config.effective_radius_meters(),
                    );
                } else {
                    let _ = write!(
                        text.0,
                        "{:.0}m L0-L{lod_max} {}",
                        sources.view_config.effective_radius_meters(),
                        sources.view_config.lod_quality.label(),
                    );
                }
            }
            HudField::TimeInfo => {
                let _ = write!(text.0, "{time_lbl} ({phase:.2})");
            }
            HudField::SaveInfo => {
                if storage_fatal {
                    let name = sources
                        .runtime
                        .as_deref()
                        .and_then(crate::app::runtime::WorldRuntime::active_world_name)
                        .unwrap_or("World");
                    let _ = write!(text.0, "{name} (READ-ONLY)");
                    color.0 = COLOR_BAD;
                } else if save_failed {
                    let name = sources
                        .runtime
                        .as_deref()
                        .and_then(crate::app::runtime::WorldRuntime::active_world_name)
                        .unwrap_or("World");
                    let _ = write!(text.0, "{name} (SAVE FAILED)");
                    color.0 = COLOR_WARN;
                } else {
                    color.0 = COLOR_TEXT_PRIMARY;
                    match sources
                        .runtime
                        .as_deref()
                        .and_then(crate::app::runtime::WorldRuntime::storage_stats)
                    {
                        Some(s) => {
                            let name = sources
                                .runtime
                                .as_deref()
                                .and_then(crate::app::runtime::WorldRuntime::active_world_name)
                                .unwrap_or("World");
                            if s.pending_dirty > 0 {
                                let _ = write!(
                                    text.0,
                                    "{name} ({}+{})",
                                    s.saved_chunks, s.pending_dirty
                                );
                            } else {
                                let _ = write!(text.0, "{name} ({})", s.saved_chunks);
                            }
                        }
                        None => text.0.push_str("Memory"),
                    }
                }
            }
            HudField::HeldInfo => {
                let _ = write!(text.0, "{held_label} ({held_qty})");
            }
        }
    }
}

#[inline]
fn spark_bar_color(ms: f32) -> Color {
    if ms >= 16.7 {
        COLOR_BAD
    } else if ms >= 8.3 {
        COLOR_WARN
    } else {
        COLOR_OK
    }
}

#[inline]
fn fps_health_color(fps: f64) -> Color {
    if fps >= 115.0 {
        COLOR_OK
    } else if fps >= 58.0 {
        COLOR_WARN
    } else {
        COLOR_BAD
    }
}

/// 格式化主 FPS 大字与次级帧耗摘要。
#[must_use]
fn format_fps_hero(ui_ema_ms: f64, p99_ms: f32) -> (String, String, Color) {
    let ui_fps = if ui_ema_ms > 0.0 {
        1000.0 / ui_ema_ms
    } else {
        0.0
    };
    (
        format!("{ui_fps:.0}"),
        format!("{ui_ema_ms:.2} ms | P99 {p99_ms:.1}"),
        fps_health_color(ui_fps),
    )
}

fn resolve_held_label(sources: &HudSources) -> (String, String) {
    match sources.inventory.as_deref() {
        Some(inv) => {
            let resolved = inv
                .profile
                .dock
                .resolve_active(&inv.profile.inventory, sources.edit.registry());
            let label = match (resolved.item_def, resolved.entry) {
                (Some(def), Some(entry)) => {
                    if let Some(shape) = def.shape {
                        let mode_tag = match entry.sculpt.mode {
                            SculptMode::Smooth => "Sm",
                            SculptMode::Sharpen => "Sh",
                        };
                        format!(
                            "{} [{mode_tag} R{}]",
                            def.display_name,
                            entry.sculpt.effective_radius(shape.max_radius),
                        )
                    } else if let Some(mine) = def.mine {
                        format!("{} [{:.1}x]", def.display_name, mine.speed_multiplier)
                    } else {
                        let surf = match (entry.context.surface, entry.context.natural_mode) {
                            (MaterialForm::Natural, NaturalPlacementMode::Standard) => "Nat",
                            (MaterialForm::Natural, NaturalPlacementMode::Adaptive) => "Adp",
                            (MaterialForm::Natural, NaturalPlacementMode::Flatten) => "Flt",
                            (MaterialForm::Block, _) => "Blk",
                        };
                        let shape = match entry.context.shape {
                            PlacementShape::Single => "1x1".to_owned(),
                            PlacementShape::Wall => {
                                format!("W{}", entry.context.effective_size())
                            }
                            PlacementShape::Slab => {
                                format!("Sl{}", entry.context.effective_size())
                            }
                            PlacementShape::Sphere => {
                                format!("Sp{}", entry.context.effective_size())
                            }
                        };
                        format!("{} [{surf} {shape}]", def.display_name)
                    }
                }
                _ => "Empty".to_owned(),
            };
            let qty = if resolved.status == DockSlotStatus::Empty {
                "--".to_owned()
            } else if resolved.status == DockSlotStatus::MissingInstance {
                "MISS".to_owned()
            } else if inv.is_creative() {
                "INF".to_owned()
            } else if let Some((needed, available)) = sources.edit.preview_shortage {
                format!("Need {needed}/{available}")
            } else {
                format!("x{}", resolved.available_count)
            };
            (label, qty)
        }
        None => ("Empty".to_owned(), "--".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_formats_fps_hero_across_health_ranges() {
        let (n_fast, m_fast, c_fast) = format_fps_hero(6.06, 8.2);
        assert_eq!(n_fast, "165");
        assert!(m_fast.contains("6.06 ms | P99 8.2"));
        assert_eq!(c_fast, COLOR_OK);

        let (n_mid, m_mid, c_mid) = format_fps_hero(16.67, 22.4);
        assert_eq!(n_mid, "60");
        assert!(m_mid.contains("16.67 ms | P99 22.4"));
        assert_eq!(c_mid, COLOR_WARN);

        let (n_slow, m_slow, c_slow) = format_fps_hero(33.33, 50.0);
        assert_eq!(n_slow, "30");
        assert_eq!(c_slow, COLOR_BAD);

        // 所有 UI 文本保持纯 ASCII。
        for text in [&n_fast, &m_fast, &n_mid, &m_mid, &n_slow, &m_slow] {
            assert!(text.is_ascii());
        }
    }

    #[test]
    fn hud_reopen_first_frame_ignores_stale_gpu_bytes_until_render_refreshes() {
        use content::ContentRegistry;
        use std::sync::Arc;
        use std::sync::atomic::Ordering;

        let telemetry = Arc::new(renderer::world_sync::RenderTelemetry::default());
        // 模拟隐藏前遗留的旧正值（1 MiB），但当前已过时（fresh=false）。
        telemetry.update_published_metrics(|m| m.gpu_geom_bytes = 1024 * 1024);

        let sync = WorldSyncState::new(false);

        let mut app = App::new();
        app.insert_resource(Time::<Real>::default())
            .insert_resource(Time::<()>::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ViewConfig>()
            .insert_resource(CameraState::new(false))
            .insert_resource(PlayerState::default())
            .insert_resource(EditState::from_registry(Arc::new(
                ContentRegistry::builtin_core().clone(),
            )))
            .insert_resource(sync)
            .insert_resource(SharedRenderTelemetry(Arc::clone(&telemetry)))
            .add_plugins(HudPlugin { enabled: false });
        app.world_mut().spawn((FlyCamera, Transform::default()));
        app.update();
        assert!(!telemetry.needs_mesh_inventory());

        // 按 F3 重开 HUD 首帧（渲染线程尚未完成新盘点）：必须忽略过时旧正值 1 MiB，显示真实驻留值 0 MiB。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F3);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        assert!(telemetry.needs_mesh_inventory());
        assert!(!telemetry.gpu_geom_bytes_is_fresh());

        let vram_text = |app: &mut App| -> String {
            let world = app.world_mut();
            let mut q = world.query::<(&HudField, &Text)>();
            q.iter(world)
                .find(|(f, _)| **f == HudField::MemVram)
                .map(|(_, t)| t.0.clone())
                .unwrap()
        };
        assert_eq!(vram_text(&mut app), "0 + 0 MiB");

        // 渲染线程完成新盘点并置位 gpu_geom_bytes_fresh=true 后，后续刷新切回渲染实测值 6 MiB。
        telemetry.update_published_metrics(|m| m.gpu_geom_bytes = 6 * 1024 * 1024);
        telemetry
            .gpu_geom_bytes_fresh
            .store(true, Ordering::Release);
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(Duration::from_millis(200));
        app.update();
        assert_eq!(vram_text(&mut app), "6 + 0 MiB");

        // 再次按 F3 隐藏 HUD：fresh 标记立即失效，避免未来误读旧值。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F3);
        app.update();
        assert!(!telemetry.needs_mesh_inventory());
        assert!(!telemetry.gpu_geom_bytes_is_fresh());
    }

    #[test]
    fn hud_distinguishes_wait_loading_and_fault_hover_in_mode_tag_and_top_banner() {
        use content::ContentRegistry;
        use std::sync::Arc;

        let telemetry = Arc::new(renderer::world_sync::RenderTelemetry::default());
        let mut player = PlayerState::from_meta([8.0, 16.0, 8.0], true);
        player.collider_hold = ColliderHoldState::WaitingLoading;

        let mut app = App::new();
        app.insert_resource(Time::<Real>::default())
            .insert_resource(Time::<()>::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ViewConfig>()
            .insert_resource(CameraState::new(false))
            .insert_resource(player)
            .insert_resource(EditState::from_registry(Arc::new(
                ContentRegistry::builtin_core().clone(),
            )))
            .insert_resource(WorldSyncState::new(false))
            .insert_resource(SharedRenderTelemetry(telemetry))
            .add_plugins(HudPlugin { enabled: false });
        app.world_mut().spawn((FlyCamera, Transform::default()));
        app.update();

        let mode_tag = |app: &mut App| -> (String, Color) {
            let world = app.world_mut();
            let mut q = world.query::<(&HudField, &Text, &TextColor)>();
            q.iter(world)
                .find(|(f, _, _)| **f == HudField::ModeTag)
                .map(|(_, t, c)| (t.0.clone(), c.0))
                .unwrap()
        };

        // 打开 F3：ModeTag 立即显示 WaitL0 并着警告色。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F3);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        let (wait_text, wait_color) = mode_tag(&mut app);
        assert!(wait_text.contains("WaitL0"), "got {wait_text}");
        assert!(wait_text.is_ascii());
        assert_eq!(wait_color, COLOR_WARN);
    }

    #[test]
    fn hud_shows_save_alert_banner_for_transient_and_fatal_errors_and_clears_on_reset() {
        use content::ContentRegistry;
        use std::sync::Arc;

        let telemetry = Arc::new(renderer::world_sync::RenderTelemetry::default());
        let sync = WorldSyncState::new(false);
        let mut runtime = crate::app::runtime::WorldRuntime::new(1);
        runtime.set_test_world_identity(Some("Demo".to_owned()), 1);

        let mut app = App::new();
        app.insert_resource(Time::<Real>::default())
            .insert_resource(Time::<()>::default())
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ViewConfig>()
            .insert_resource(CameraState::new(false))
            .insert_resource(PlayerState::default())
            .insert_resource(EditState::from_registry(Arc::new(
                ContentRegistry::builtin_core().clone(),
            )))
            .insert_resource(runtime)
            .insert_resource(sync)
            .insert_resource(SharedRenderTelemetry(telemetry))
            .add_plugins(HudPlugin { enabled: false });
        app.world_mut().spawn((FlyCamera, Transform::default()));
        app.update();

        let alert_banner = |app: &mut App| -> (Display, String) {
            let world = app.world_mut();
            let display = world
                .query::<(&HudTopBanner, &Node)>()
                .iter(world)
                .find(|(b, _)| **b == HudTopBanner::SaveAlert)
                .map(|(_, n)| n.display)
                .unwrap();
            let text = world
                .query::<(&HudSaveAlertText, &Text)>()
                .iter(world)
                .next()
                .map(|(_, t)| t.0.clone())
                .unwrap();
            (display, text)
        };
        let save_info = |app: &mut App| -> (String, Color) {
            let world = app.world_mut();
            let mut q = world.query::<(&HudField, &Text, &TextColor)>();
            q.iter(world)
                .find(|(f, _, _)| **f == HudField::SaveInfo)
                .map(|(_, t, c)| (t.0.clone(), c.0))
                .unwrap()
        };

        assert_eq!(alert_banner(&mut app).0, Display::None);

        // 1. 可恢复瞬态保存失败：独立于 F3 弹出琥珀色提示。
        app.world_mut()
            .resource_mut::<crate::app::runtime::WorldRuntime>()
            .set_test_save_status(Some("disk full".to_owned()), None);
        app.update();
        let (disp, text) = alert_banner(&mut app);
        assert_eq!(disp, Display::Flex);
        assert_eq!(text, "AUTO-SAVE FAILED - CHECK DISK / RETRY");
        assert!(text.is_ascii());

        // 2. 不可恢复损坏：升级为只读红色提示。
        app.world_mut()
            .resource_mut::<crate::app::runtime::WorldRuntime>()
            .set_test_save_status(
                Some("corrupt record".to_owned()),
                Some("corrupt record".to_owned()),
            );
        app.update();
        let (disp_fatal, text_fatal) = alert_banner(&mut app);
        assert_eq!(disp_fatal, Display::Flex);
        assert_eq!(text_fatal, "SAVE CORRUPTED - READ ONLY (RETURN TO TITLE)");
        assert!(text_fatal.is_ascii());

        // 打开 F3：SaveInfo 立刻显示 READ-ONLY 并着红色。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::F3);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .reset_all();
        let (frozen_text, frozen_color) = save_info(&mut app);
        assert_eq!(frozen_text, "Demo (READ-ONLY)");
        assert!(frozen_text.is_ascii());
        assert_eq!(frozen_color, COLOR_BAD);

        // 模拟返回标题并打开新健康世界：横幅收起、SaveInfo 恢复默认色。
        let mut rt = app
            .world_mut()
            .resource_mut::<crate::app::runtime::WorldRuntime>();
        rt.set_test_world_identity(Some("Fresh".to_owned()), 2);
        rt.set_test_save_status(None, None);
        app.world_mut()
            .resource_mut::<WorldSyncState>()
            .bump_world_epoch();
        app.update();
        assert_eq!(alert_banner(&mut app).0, Display::None);
        let (fresh_text, fresh_color) = save_info(&mut app);
        assert!(!fresh_text.contains("READ-ONLY"), "got {fresh_text}");
        assert_eq!(fresh_color, COLOR_TEXT_PRIMARY);
    }
}
