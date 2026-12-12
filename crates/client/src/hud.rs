use std::fmt::Write;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;

use world::{DockSlotStatus, MaterialForm, NaturalPlacementMode, PlacementShape, SculptMode};

use crate::camera::{CameraState, ClientStep, FlyCamera, RenderScalePresenter, ViewConfig};
use crate::editing::EditState;
use crate::inventory_ui::PlayerInventory;
use crate::menu::{GameMode, PauseMenuState};
use crate::player::{MoveMode, PlayerState};
use crate::world_sync::{SharedRenderTelemetry, WorldSyncState};

const HUD_REFRESH_INTERVAL_SECS: f32 = 0.18;

#[derive(Component)]
pub(crate) struct HudPanel;

#[derive(Component)]
struct HudText;

#[derive(SystemParam)]
struct HudSources<'w, 's> {
    keys: Res<'w, ButtonInput<KeyCode>>,
    view_config: Res<'w, ViewConfig>,
    render_scale: Option<Res<'w, RenderScalePresenter>>,
    cam_state: Res<'w, CameraState>,
    menu: Option<Res<'w, PauseMenuState>>,
    player: Res<'w, PlayerState>,
    edit: Res<'w, EditState>,
    inventory: Option<Res<'w, PlayerInventory>>,
    camera: Single<'w, 's, &'static Transform, With<FlyCamera>>,
    sync: Res<'w, WorldSyncState>,
    telemetry: Res<'w, SharedRenderTelemetry>,
}

#[derive(Resource)]
struct HudState {
    timer: Timer,
    ema_ms: f64,
    visible: bool,
    force_refresh: bool,
    buffer: String,
}

impl HudState {
    fn new(visible: bool) -> Self {
        Self {
            timer: Timer::from_seconds(HUD_REFRESH_INTERVAL_SECS, TimerMode::Repeating),
            ema_ms: 8.0,
            visible,
            force_refresh: visible,
            buffer: String::with_capacity(512),
        }
    }
}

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
    let visibility = if hud.visible {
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
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.08, 0.12, 0.72)),
        ))
        .with_child((
            HudText,
            Text::new("Verdantor initializing..."),
            TextFont::from_font_size(FontSize::Px(14.0)),
            TextColor(Color::srgb(0.92, 0.96, 0.99)),
        ));
}

fn update_hud(
    time: Res<Time>,
    sources: HudSources,
    mut hud: ResMut<HudState>,
    mut was_in_title: Local<bool>,
    mut prev_shortage: Local<Option<(u32, u32)>>,
    mut panel_vis: Single<&mut Visibility, With<HudPanel>>,
    mut text: Single<&mut Text, With<HudText>>,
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
        let next = if hud.visible {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if **panel_vis != next {
            **panel_vis = next;
        }
        if hud.visible {
            hud.force_refresh = true;
            hud.timer.reset();
        }
    }

    let dt_ms = f64::from(time.delta_secs()) * 1000.0;
    if dt_ms > 0.0 {
        hud.ema_ms = hud.ema_ms * 0.9 + dt_ms * 0.1;
    }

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

    if *prev_shortage != sources.edit.preview_shortage {
        *prev_shortage = sources.edit.preview_shortage;
        if hud.visible {
            hud.force_refresh = true;
        }
    }

    if !hud.visible {
        return;
    }

    hud.timer.tick(time.delta());
    if !hud.force_refresh && !hud.timer.just_finished() {
        return;
    }
    hud.force_refresh = false;

    let ema_ms = hud.ema_ms;
    let (three_d_disabled, paused_3d_ema_ms) = sources
        .render_scale
        .as_deref()
        .map_or((false, None), |p| (p.three_d_disabled, p.paused_3d_ema_ms));
    let fps_segment = format_fps_segment(ema_ms, three_d_disabled, paused_3d_ema_ms);
    let stats = sources.sync.stats();
    let render = sources.telemetry.0.snapshot();
    let mib = stats.total_chunk_bytes as f64 / (1024.0 * 1024.0);
    let gpu_geom_mib = render.gpu_geom_bytes as f64 / (1024.0 * 1024.0);
    let pos = sources.cam_state.world_meters(sources.camera.translation);
    let lod_meshes = sources.sync.lod_mesh_counts();
    let lod_max = sources.view_config.lod_max;

    hud.buffer.clear();
    let _ = if lod_max == 0 {
        writeln!(
            hud.buffer,
            "{fps_segment} | View: {:.0}m (L0, r={}) | Batches: main {} / shadow {}",
            sources.view_config.effective_radius_meters(),
            sources.view_config.radius_chunks,
            render.main_opaque_batches,
            render.shadow_batches,
        )
    } else {
        writeln!(
            hud.buffer,
            "{fps_segment} | View: {:.0}m (L0-L{lod_max}, {}, r={}) | Batches: main {} / shadow {}",
            sources.view_config.effective_radius_meters(),
            sources.view_config.lod_quality.label(),
            sources.view_config.radius_chunks,
            render.main_opaque_batches,
            render.shadow_batches,
        )
    };

    let move_str = match sources.player.mode {
        MoveMode::Fly => "Fly",
        MoveMode::Walk if sources.player.waiting_collider => "Walk [Wait L0]",
        MoveMode::Walk if sources.player.character.grounded => "Walk [Grounded]",
        MoveMode::Walk => "Walk [Air]",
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
    let (held_label, held_qty) = match sources.inventory.as_deref() {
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
    };
    let _ = writeln!(
        hud.buffer,
        "Pos: ({:.1}, {:.1}, {:.1}) | Mode: {play_mode_str} ({move_str}) | Held: {held_label} ({held_qty})",
        pos[0], pos[1], pos[2],
    );

    let _ = writeln!(
        hud.buffer,
        "World: {} chunks / {} meshes {:?} | Mem: {mib:.1} MiB ({:.3} B/v) | GPU: {gpu_geom_mib:.1} MiB",
        stats.loaded_chunks,
        sources.sync.visible_mesh_count(),
        lod_meshes,
        stats.bytes_per_voxel,
    );

    let _ = match sources.sync.storage_stats() {
        Some(s) => write!(
            hud.buffer,
            "Persist: World (saved={}, pending={}) | Edit: ",
            s.saved_chunks, s.pending_dirty
        ),
        None => write!(hud.buffer, "Persist: Memory | Edit: "),
    };
    let _ = match sources.edit.last_edit_ms {
        Some(ms) => writeln!(
            hud.buffer,
            "{ms:.2} ms ({} vox)",
            sources.edit.last_edit_voxels
        ),
        None => writeln!(hud.buffer, "--"),
    };

    let _ = write!(
        hud.buffer,
        "Keys: [F3] HUD | [Tab] Wheel | [E] Bag | [C] Context | [R] Rotate | [1-8] Dock | [Esc] Pause"
    );
    text.0.clone_from(&hud.buffer);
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
        assert_eq!(playing, "FPS: 3D 165.0 / 2D 165.0 (6.06 ms)");
        assert!(playing.is_ascii());

        let paused_live = format_fps_segment(6.06, false, Some(33.33));
        assert_eq!(paused_live, "FPS: 3D  30.0 / 2D 165.0 (6.06 ms)");
        assert!(paused_live.is_ascii());

        let eco = format_fps_segment(6.06, true, None);
        assert_eq!(eco, "FPS: 3D   OFF / 2D 165.0 (6.06 ms)");
        assert!(eco.is_ascii());
    }
}
