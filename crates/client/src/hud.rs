use std::fmt::Write;

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::FontSize;

use crate::camera::{CameraState, ClientStep, FlyCamera, ViewConfig};
use crate::editing::{EditState, EditTool};
use crate::player::{MoveMode, PlayerState};
use crate::world_sync::{SharedRenderTelemetry, WorldSyncState};

#[derive(Component)]
struct HudText;

#[derive(SystemParam)]
struct HudSources<'w, 's> {
    view_config: Res<'w, ViewConfig>,
    cam_state: Res<'w, CameraState>,
    player: Res<'w, PlayerState>,
    edit: Res<'w, EditState>,
    camera: Single<'w, 's, &'static Transform, With<FlyCamera>>,
    sync: Res<'w, WorldSyncState>,
    telemetry: Res<'w, SharedRenderTelemetry>,
}

#[derive(Resource)]
struct HudState {
    timer: Timer,
    ema_ms: f64,
    buffer: String,
}

impl Default for HudState {
    fn default() -> Self {
        Self {
            timer: Timer::from_seconds(0.1, TimerMode::Repeating),
            ema_ms: 8.0,
            buffer: String::with_capacity(512),
        }
    }
}

pub struct HudPlugin;

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HudState>()
            .add_systems(Startup, spawn_hud)
            .add_systems(Update, update_hud.in_set(ClientStep::Hud));
    }
}

fn spawn_hud(mut commands: Commands) {
    commands
        .spawn((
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
    mut text: Single<&mut Text, With<HudText>>,
) {
    let dt_ms = f64::from(time.delta_secs()) * 1000.0;
    if dt_ms > 0.0 {
        hud.ema_ms = hud.ema_ms * 0.9 + dt_ms * 0.1;
    }

    hud.timer.tick(time.delta());
    if !hud.timer.just_finished() {
        return;
    }

    let ema_ms = hud.ema_ms;
    let fps = if ema_ms > 0.0 { 1000.0 / ema_ms } else { 0.0 };
    let stats = sources.sync.stats();
    let render = sources.telemetry.0.snapshot();
    let mib = stats.total_chunk_bytes as f64 / (1024.0 * 1024.0);
    let gpu_geom_mib = render.gpu_geom_bytes as f64 / (1024.0 * 1024.0);
    let cpu_cache_mib =
        sources.sync.cpu_mesh_cache_bytes(render.gpu_geom_bytes) as f64 / (1024.0 * 1024.0);
    let pos = sources.cam_state.world_meters(sources.camera.translation);

    let lod_meshes = sources.sync.lod_mesh_counts();
    let lod_label = if sources.view_config.lod_max == 0 {
        "L0".to_owned()
    } else {
        format!("L0-L{}", sources.view_config.lod_max)
    };

    hud.buffer.clear();
    let _ = writeln!(
        hud.buffer,
        "FPS: {fps:5.1} ({ema_ms:.2} ms) | LOD: {lod_label} ({:.0} m, r={})",
        sources.view_config.effective_radius_meters(),
        sources.view_config.radius_chunks,
    );
    let _ = writeln!(
        hud.buffer,
        "Chunks: {} loaded ({} uni / {} mix) | Meshes: {} ({} GPU) {:?}",
        stats.loaded_chunks,
        stats.uniform_chunks,
        stats.mixed_chunks,
        sources.sync.visible_mesh_count(),
        render.gpu_ready_meshes,
        lod_meshes,
    );
    let _ = writeln!(
        hud.buffer,
        "Geom: {} verts -> {} GPU | {} tris",
        sources.sync.total_input_vertices,
        sources.sync.total_output_vertices,
        sources.sync.total_triangles,
    );
    let _ = writeln!(
        hud.buffer,
        "Batches: main {} (bins {}) | shadow {} ({} views)",
        render.main_opaque_batches,
        render.main_opaque_bins,
        render.shadow_batches,
        render.shadow_views,
    );
    let _ = writeln!(
        hud.buffer,
        "Mem: voxel {mib:.2} MiB ({:.4} B/vox) | GPU geom {gpu_geom_mib:.2} MiB | CPU cache {cpu_cache_mib:.2} MiB",
        stats.bytes_per_voxel,
    );
    let mode_str = match sources.player.mode {
        MoveMode::Fly => "Fly",
        MoveMode::Walk if sources.player.waiting_collider => "Walk [Wait L0]",
        MoveMode::Walk if sources.player.character.grounded => "Walk [Grounded]",
        MoveMode::Walk => "Walk [Air]",
    };
    let tool_str = match sources.edit.tool {
        EditTool::Block => format!("[1] Block: {}", sources.edit.selected_block().1),
        EditTool::Sculpt => format!("[2] Sculpt ({:.1}m)", sources.edit.sculpt_radius_m()),
    };
    let edit_str = match sources.edit.last_edit_ms {
        Some(ms) => format!("{ms:.2} ms ({} vox)", sources.edit.last_edit_voxels),
        None => "--".to_owned(),
    };
    let _ = writeln!(
        hud.buffer,
        "Pos: ({:.1}, {:.1}, {:.1}) | Mode: {mode_str} | Tool: {tool_str} | Last Edit: {edit_str}",
        pos[0], pos[1], pos[2],
    );
    let _ = write!(
        hud.buffer,
        "Keys: F: Walk/Fly | 1/2: Tool | Q/E: Mat | LMB/RMB: Edit | Esc: Cursor"
    );
    text.0.clone_from(&hud.buffer);
}
