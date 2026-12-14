use std::fmt::Write;
use std::time::Duration;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;

use world::{DockSlotStatus, MaterialForm, NaturalPlacementMode, PlacementShape, SculptMode};

use crate::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use crate::day_night::TimeOfDay;
use crate::diagnostics::{DebugViewMode, FrameDiagnostics, SPARKLINE_BARS};
use crate::editing::EditState;
use crate::inventory_ui::PlayerInventory;
use crate::menu::{GameMode, PauseMenuState};
use crate::pbr_atlas::PbrAtlasStats;
use crate::player::{MoveMode, PlayerState};
use crate::settings::scaled_3d_size;
use crate::world_sync::{SharedRenderTelemetry, WorldSyncState};

const HUD_REFRESH_INTERVAL_SECS: f32 = 0.18;
const SPARKLINE_MAX_MS: f32 = 25.0;
const SPARKLINE_HEIGHT_PX: f32 = 26.0;

/// 调试 HUD 显示模式（按 `F3` 在 `Compact -> Detailed -> Off` 之间循环）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HudMode {
    Compact,
    Detailed,
    Off,
}

impl HudMode {
    #[inline]
    #[must_use]
    pub(crate) const fn next(self) -> Self {
        match self {
            Self::Compact => Self::Detailed,
            Self::Detailed => Self::Off,
            Self::Off => Self::Compact,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_visible(self) -> bool {
        !matches!(self, Self::Off)
    }
}

#[derive(Component)]
pub(crate) struct HudPanel;

#[derive(Component)]
struct HudText;

#[derive(Component)]
struct HudSparklineRow;

#[derive(Component)]
struct HudSparkBar(usize);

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
    telemetry: Res<'w, SharedRenderTelemetry>,
    pbr_stats: Option<Res<'w, PbrAtlasStats>>,
    time_of_day: Option<Res<'w, TimeOfDay>>,
    diagnostics: Option<Res<'w, FrameDiagnostics>>,
    debug_view: Option<Res<'w, DebugViewMode>>,
}

#[derive(Resource)]
struct HudState {
    timer: Timer,
    ema_ms: f64,
    mode: HudMode,
    force_refresh: bool,
    buffer: String,
}

impl HudState {
    fn new(enabled: bool) -> Self {
        let mode = if enabled {
            HudMode::Compact
        } else {
            HudMode::Off
        };
        Self {
            timer: Timer::from_seconds(HUD_REFRESH_INTERVAL_SECS, TimerMode::Repeating),
            ema_ms: 8.0,
            mode,
            force_refresh: enabled,
            buffer: String::with_capacity(1024),
        }
    }
}

/// 结构化调试 HUD 插件（`F3` 循环 `Compact / Detailed / Off`，`Detailed` 含 24 柱实时帧耗波形）。
///
/// # Why / Purpose
/// 将零散的调试文本重排为可读的分区面板，并在 `Detailed` 档提供 240 帧分位数、CPU 子系统耗时拆解与
/// 实时帧耗彩色条形图，用于游玩期快速定位卡顿来源。
///
/// # Performance Overhead / Tradeoffs
/// - `Compact` 与 `Off` 模式下波形容器为 `Display::None`，零布局与绘制开销；文本仅按 `0.18s` 节流刷新并复用缓冲区。
pub struct HudPlugin {
    pub enabled: bool,
}

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(HudState::new(self.enabled))
            .add_systems(Startup, spawn_hud)
            .add_systems(Update, update_hud.in_set(ClientStep::Hud));
    }
}

fn spawn_hud(mut commands: Commands, hud: Res<HudState>) {
    let visibility = if hud.mode.is_visible() {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    };
    commands
        .spawn((
            HudPanel,
            visibility,
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(10.0),
                left: Val::Px(10.0),
                padding: UiRect::axes(Val::Px(10.0), Val::Px(8.0)),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(6.0),
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(4.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.08, 0.12, 0.78)),
            BorderColor::all(Color::srgba(0.24, 0.34, 0.48, 0.55)),
        ))
        .with_children(|panel| {
            panel.spawn((
                HudText,
                Text::new("Verdantor initializing..."),
                TextFont::from_font_size(FontSize::Px(13.0)),
                TextColor(Color::srgb(0.92, 0.96, 0.99)),
            ));
            panel
                .spawn((
                    HudSparklineRow,
                    Node {
                        display: Display::None,
                        flex_direction: FlexDirection::Row,
                        align_items: AlignItems::FlexEnd,
                        column_gap: Val::Px(2.0),
                        height: Val::Px(SPARKLINE_HEIGHT_PX),
                        padding: UiRect::top(Val::Px(2.0)),
                        ..default()
                    },
                ))
                .with_children(|row| {
                    for idx in 0..SPARKLINE_BARS {
                        row.spawn((
                            HudSparkBar(idx),
                            Node {
                                width: Val::Px(8.0),
                                height: Val::Px(2.0),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.26, 0.85, 0.45)),
                        ));
                    }
                });
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "HUD 更新系统统一汇总时间、遥测、诊断波形与 UI 节点查询"
)]
fn update_hud(
    time: Res<Time>,
    sources: HudSources,
    mut hud: ResMut<HudState>,
    mut was_in_title: Local<bool>,
    mut prev_shortage: Local<Option<(u32, u32)>>,
    mut prev_debug_view: Local<DebugViewMode>,
    mut prev_toast_active: Local<bool>,
    mut panel_vis: Single<&mut Visibility, With<HudPanel>>,
    mut text: Single<&mut Text, With<HudText>>,
    mut spark_row: Single<&mut Node, (With<HudSparklineRow>, Without<HudSparkBar>)>,
    mut spark_bars: Query<
        (&HudSparkBar, &mut Node, &mut BackgroundColor),
        Without<HudSparklineRow>,
    >,
) {
    let in_title = sources
        .menu
        .as_deref()
        .is_some_and(|m| m.mode == GameMode::Title);
    if in_title {
        *was_in_title = true;
        if **panel_vis != Visibility::Hidden {
            **panel_vis = Visibility::Hidden;
        }
        return;
    }
    if *was_in_title {
        *was_in_title = false;
        let next = if hud.mode.is_visible() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if **panel_vis != next {
            **panel_vis = next;
        }
        if hud.mode.is_visible() {
            hud.force_refresh = true;
            hud.timer.reset();
        }
    }

    let dt_ms = f64::from(time.delta_secs()) * 1000.0;
    if dt_ms > 0.0 {
        hud.ema_ms = hud.ema_ms * 0.9 + dt_ms * 0.1;
    }

    if sources.keys.just_pressed(KeyCode::F3) {
        hud.mode = hud.mode.next();
        **panel_vis = if hud.mode.is_visible() {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if hud.mode.is_visible() {
            hud.force_refresh = true;
            hud.timer.reset();
        }
    }

    let cur_debug_view = sources
        .debug_view
        .as_deref()
        .copied()
        .unwrap_or(DebugViewMode::Off);
    if *prev_debug_view != cur_debug_view {
        *prev_debug_view = cur_debug_view;
        if hud.mode.is_visible() {
            hud.force_refresh = true;
        }
    }

    let now_real = sources
        .real_time
        .as_deref()
        .map_or(Duration::ZERO, Time::elapsed);
    let active_toast = sources
        .diagnostics
        .as_deref()
        .and_then(|d| d.active_toast(now_real));
    let toast_active = active_toast.is_some();
    if *prev_toast_active != toast_active {
        *prev_toast_active = toast_active;
        if hud.mode.is_visible() {
            hud.force_refresh = true;
        }
    }

    if *prev_shortage != sources.edit.preview_shortage {
        *prev_shortage = sources.edit.preview_shortage;
        if hud.mode.is_visible() {
            hud.force_refresh = true;
        }
    }

    let desired_spark_display = if hud.mode == HudMode::Detailed {
        Display::Flex
    } else {
        Display::None
    };
    if spark_row.display != desired_spark_display {
        spark_row.display = desired_spark_display;
    }

    if !hud.mode.is_visible() {
        return;
    }

    hud.timer.tick(time.delta());
    if !hud.force_refresh && !hud.timer.just_finished() {
        return;
    }
    hud.force_refresh = false;

    let ema_ms = hud.ema_ms;
    let (three_d_disabled, paused_3d_ema_ms, scale_pct, aa_label) = sources
        .render_scale
        .as_deref()
        .map_or((false, None, 100, "MSAA 4x"), |p| {
            (
                p.three_d_disabled,
                p.paused_3d_ema_ms,
                p.scale.percent(),
                p.anti_aliasing.label(),
            )
        });
    let fps_segment = format_fps_segment(ema_ms, three_d_disabled, paused_3d_ema_ms);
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
    let mib = stats.total_chunk_bytes as f64 / (1024.0 * 1024.0);
    let gpu_geom_mib = render.gpu_geom_bytes as f64 / (1024.0 * 1024.0);
    let pbr_vram_mib = sources
        .pbr_stats
        .as_deref()
        .map_or(0.0, |p| p.vram_bytes as f64 / (1024.0 * 1024.0));
    let pos = sources.cam_state.world_meters(sources.camera.translation);
    let chunk = sources.cam_state.chunk_coord(sources.camera.translation);
    let lod_meshes = sources.sync.lod_mesh_counts();
    let lod_max = sources.view_config.lod_max;

    let move_str = match sources.player.mode {
        MoveMode::Fly => "Fly",
        MoveMode::Walk if sources.player.waiting_collider => "Walk[WaitL0]",
        MoveMode::Walk if sources.player.character.grounded => "Walk[Ground]",
        MoveMode::Walk => "Walk[Air]",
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

    hud.buffer.clear();
    if let Some(toast) = active_toast {
        let _ = writeln!(hud.buffer, "[DIAG] {toast}");
    }

    match hud.mode {
        HudMode::Compact => {
            let debug_suffix = if cur_debug_view == DebugViewMode::Off {
                ""
            } else {
                cur_debug_view.label()
            };
            let _ = if debug_suffix.is_empty() {
                writeln!(
                    hud.buffer,
                    "{fps_segment} | P99 {:4.1}ms | View {:.0}m L0-L{lod_max} {} | Batch {}/{} ({} bins)",
                    perf.p99_ms,
                    sources.view_config.effective_radius_meters(),
                    sources.view_config.lod_quality.label(),
                    render.main_opaque_batches,
                    render.shadow_batches,
                    render.main_opaque_bins,
                )
            } else {
                writeln!(
                    hud.buffer,
                    "{fps_segment} | P99 {:4.1}ms | View {:.0}m L0-L{lod_max} {} | Batch {}/{} | Debug:{debug_suffix}",
                    perf.p99_ms,
                    sources.view_config.effective_radius_meters(),
                    sources.view_config.lod_quality.label(),
                    render.main_opaque_batches,
                    render.shadow_batches,
                )
            };
            let _ = writeln!(
                hud.buffer,
                "Pos ({:.1}, {:.1}, {:.1}) Chunk ({},{},{}) | {play_mode_str} {move_str} | Held: {held_label} ({held_qty})",
                pos[0], pos[1], pos[2], chunk.x, chunk.y, chunk.z,
            );
            let _ = write!(
                hud.buffer,
                "Keys: [F3] HUD | [F4] Debug | [F10] Report | [Tab] Wheel | [E] Bag | [C] Ctx | [Esc] Pause"
            );
        }
        HudMode::Detailed => {
            let (win_w, win_h) = sources
                .window
                .single()
                .map_or((0, 0), |w| (w.physical_width(), w.physical_height()));
            let (ren_w, ren_h) = sources
                .render_scale
                .as_deref()
                .map_or((win_w, win_h), |p| scaled_3d_size((win_w, win_h), p.scale));
            let (time_lbl, phase) = sources
                .time_of_day
                .as_deref()
                .map_or(("Day", 0.50), |t| (t.mode.label(), t.phase));
            let _ = writeln!(
                hud.buffer,
                "[FRAME]  {fps_segment} | P50 {:4.1} P95 {:4.1} P99 {:4.1} Max {:4.1} ms | Spikes>16ms: {} (>20ms total: {total_spikes})",
                perf.p50_ms, perf.p95_ms, perf.p99_ms, perf.max_ms, perf.spikes_over_16ms,
            );
            let edit_str = match sources.edit.last_edit_ms {
                Some(ms) => format!("{ms:.2}ms ({} vox)", sources.edit.last_edit_voxels),
                None => "--".to_owned(),
            };
            let _ = writeln!(
                hud.buffer,
                "[CPU ms] view {:4.2} | poll {:4.2} | pack+install {:4.2} | last_edit {edit_str}",
                queues.stream_view_ms, queues.stream_poll_ms, queues.pack_install_ms,
            );
            let _ = writeln!(
                hud.buffer,
                "[RENDER] {win_w}x{win_h} -> {ren_w}x{ren_h} ({scale_pct}% {aa_label}) | Batch {}/{} (bins {}) | Tris {:.2}M | VRAM geom {gpu_geom_mib:.1} + pbr {pbr_vram_mib:.0} MiB",
                render.main_opaque_batches,
                render.shadow_batches,
                render.main_opaque_bins,
                queues.total_triangles as f64 / 1_000_000.0,
            );
            let _ = writeln!(
                hud.buffer,
                "[STREAM] Chunks {} | Meshes {} {:?} | Q gen {}/{} mesh {}/{} pack {}/{} inst {} sup {} | Vox {mib:.1} MiB ({:.3} B/v)",
                stats.loaded_chunks,
                sources.sync.visible_mesh_count(),
                lod_meshes,
                stats.pending_gen,
                stats.in_flight_gen,
                stats.pending_mesh,
                stats.in_flight_mesh,
                queues.pending_pack,
                queues.in_flight_pack,
                queues.pending_install,
                queues.superseded,
                stats.bytes_per_voxel,
            );
            let persist_str = match sources.sync.storage_stats() {
                Some(s) => format!(
                    "{} (saved={}, dirty={})",
                    sources.sync.active_world_name().unwrap_or("World"),
                    s.saved_chunks,
                    s.pending_dirty
                ),
                None => "Memory".to_owned(),
            };
            let _ = writeln!(
                hud.buffer,
                "[WORLD]  Pos ({:.1}, {:.1}, {:.1}) Yaw {:.2} Pitch {:.2} | Chunk ({},{},{}) | Time {time_lbl} ({phase:.2}) | Save: {persist_str}",
                pos[0],
                pos[1],
                pos[2],
                sources.cam_state.yaw,
                sources.cam_state.pitch,
                chunk.x,
                chunk.y,
                chunk.z,
            );
            let _ = write!(
                hud.buffer,
                "[DEBUG]  View: {} | Mode: {play_mode_str} {move_str} | Held: {held_label} ({held_qty}) | [F3] HUD [F4] View [F10] Export",
                cur_debug_view.label(),
            );

            for (bar, mut node, mut bg) in &mut spark_bars {
                let ms = perf.sparkline[bar.0];
                let norm = (ms / SPARKLINE_MAX_MS).clamp(0.08, 1.0);
                node.height = Val::Px((norm * SPARKLINE_HEIGHT_PX).round());
                bg.0 = spark_bar_color(ms);
            }
        }
        HudMode::Off => {}
    }
    text.0.clone_from(&hud.buffer);
}

#[inline]
fn spark_bar_color(ms: f32) -> Color {
    if ms >= 16.7 {
        Color::srgb(0.95, 0.30, 0.25)
    } else if ms >= 8.3 {
        Color::srgb(0.95, 0.78, 0.22)
    } else {
        Color::srgb(0.26, 0.85, 0.45)
    }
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
                            SculptMode::Smooth => "Smooth",
                            SculptMode::Sharpen => "Sharpen",
                        };
                        format!(
                            "{} [Sculpt {mode_tag} R={}]",
                            def.display_name,
                            entry.sculpt.effective_radius(shape.max_radius),
                        )
                    } else if let Some(mine) = def.mine {
                        format!("{} [Tool {:.1}x]", def.display_name, mine.speed_multiplier)
                    } else {
                        let surf = match (entry.context.surface, entry.context.natural_mode) {
                            (MaterialForm::Natural, NaturalPlacementMode::Standard) => "Nat",
                            (MaterialForm::Natural, NaturalPlacementMode::Adaptive) => "Nat.Adp",
                            (MaterialForm::Natural, NaturalPlacementMode::Flatten) => "Nat.Flt",
                            (MaterialForm::Block, _) => "Blk",
                        };
                        let shape = match entry.context.shape {
                            PlacementShape::Single => "1x1".to_owned(),
                            PlacementShape::Wall => {
                                format!("Wall{}", entry.context.effective_size())
                            }
                            PlacementShape::Slab => {
                                format!("Slab{}", entry.context.effective_size())
                            }
                            PlacementShape::Sphere => {
                                format!("Sph{}", entry.context.effective_size())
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
                format!("Need x{needed} (Have x{available})")
            } else {
                format!("x{}", resolved.available_count)
            };
            (label, qty)
        }
        None => ("Empty".to_owned(), "--".to_owned()),
    }
}

#[must_use]
fn format_fps_segment(
    ui_ema_ms: f64,
    three_d_disabled: bool,
    paused_3d_ema_ms: Option<f64>,
) -> String {
    let ui_fps = if ui_ema_ms > 0.0 {
        1000.0 / ui_ema_ms
    } else {
        0.0
    };
    if three_d_disabled {
        format!("FPS: 3D   OFF / 2D {ui_fps:5.1} ({ui_ema_ms:.2} ms)")
    } else if let Some(three_d_ms) = paused_3d_ema_ms {
        let three_d_fps = if three_d_ms > 0.0 {
            1000.0 / three_d_ms
        } else {
            0.0
        };
        format!("FPS: 3D {three_d_fps:5.1} / 2D {ui_fps:5.1} ({ui_ema_ms:.2} ms)")
    } else {
        format!("FPS: 3D {ui_fps:5.1} / 2D {ui_fps:5.1} ({ui_ema_ms:.2} ms)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_formats_3d_and_2d_fps_across_playing_paused_and_eco_states() {
        let playing = format_fps_segment(6.06, false, None);
        assert!(playing.contains("3D 165.0 / 2D 165.0"));

        let paused_live = format_fps_segment(6.06, false, Some(33.33));
        assert!(paused_live.contains("3D  30.0 / 2D 165.0"));

        let eco = format_fps_segment(100.0, true, None);
        assert!(eco.contains("3D   OFF / 2D  10.0"));

        assert_eq!(HudMode::Compact.next(), HudMode::Detailed);
        assert_eq!(HudMode::Detailed.next(), HudMode::Off);
        assert_eq!(HudMode::Off.next(), HudMode::Compact);
    }
}
