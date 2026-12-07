use std::time::Instant;

use bevy::input::mouse::MouseWheel;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use voxel::{BlockId, CHUNK_EDGE, ChunkCoord, NaturalId};
use world::{
    BLOCK_AIR, BLOCK_BRICK, BLOCK_STONE, BLOCK_WOOD, CHARACTER_RADIUS, CharacterState, MAT_ROCK,
    VOXEL_SIZE_METERS,
};

use crate::camera::{CameraState, ClientStep, FlyCamera};
use crate::material::SharedTerrainMaterial;
use crate::menu::PauseMenuState;
use crate::player::{MoveMode, PlayerState};
use crate::world_sync::{StreamerHost, WorldSyncState};

const MAX_REACH_METERS: f32 = 12.0;
const SCULPT_RADIUS_M: f32 = 1.5;
const SCULPT_DELTA_DENSITY: i16 = 255;

const BLOCK_PALETTE: [(BlockId, &str); 3] = [
    (BLOCK_BRICK, "Brick"),
    (BLOCK_STONE, "Stone"),
    (BLOCK_WOOD, "Wood"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditTool {
    Block,
    Sculpt,
}

#[derive(Resource)]
pub struct EditState {
    pub tool: EditTool,
    pub block_index: usize,
    pub last_edit_ms: Option<f64>,
    pub last_edit_voxels: usize,
}

impl Default for EditState {
    fn default() -> Self {
        Self {
            tool: EditTool::Block,
            block_index: 0,
            last_edit_ms: None,
            last_edit_voxels: 0,
        }
    }
}

impl EditState {
    pub fn selected_block(&self) -> (BlockId, &'static str) {
        BLOCK_PALETTE[self.block_index % BLOCK_PALETTE.len()]
    }

    pub fn sculpt_radius_m(&self) -> f32 {
        SCULPT_RADIUS_M
    }
}

#[derive(Component)]
pub(crate) struct CrosshairRoot;

pub struct EditingPlugin;

impl Plugin for EditingPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<EditState>()
            .add_systems(Startup, spawn_crosshair)
            .add_systems(Update, handle_editing.in_set(ClientStep::Edit));
    }
}

fn spawn_crosshair(mut commands: Commands, cam_state: Res<CameraState>) {
    if !cam_state.interactive {
        return;
    }
    commands
        .spawn((
            CrosshairRoot,
            if cam_state.cursor_locked {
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
        ))
        .with_children(|parent| {
            parent
                .spawn(Node {
                    width: Val::Px(16.0),
                    height: Val::Px(16.0),
                    ..default()
                })
                .with_children(|cross| {
                    cross.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(1.0),
                            top: Val::Px(7.0),
                            width: Val::Px(14.0),
                            height: Val::Px(2.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.85)),
                    ));
                    cross.spawn((
                        Node {
                            position_type: PositionType::Absolute,
                            left: Val::Px(7.0),
                            top: Val::Px(1.0),
                            width: Val::Px(2.0),
                            height: Val::Px(14.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.85)),
                    ));
                });
        });
}

#[expect(
    clippy::too_many_arguments,
    reason = "Bevy 系统直接声明编辑所需只读输入与独占状态参数"
)]
fn handle_editing(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut wheel: MessageReader<MouseWheel>,
    cam_state: Res<CameraState>,
    menu: Option<Res<PauseMenuState>>,
    player: Res<PlayerState>,
    camera: Single<&Transform, With<FlyCamera>>,
    shared_mat: Res<SharedTerrainMaterial>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut streamer_host: NonSendMut<StreamerHost>,
    mut sync: ResMut<WorldSyncState>,
    mut edit_state: ResMut<EditState>,
    primary: Query<&Window, With<PrimaryWindow>>,
    mut crosshair: Query<&mut Visibility, With<CrosshairRoot>>,
    mut gizmos: Gizmos,
) {
    let playing = menu.as_deref().is_none_or(PauseMenuState::is_playing);
    let window_focused = primary.single().is_ok_and(|w| w.focused);
    let active = cam_state.interactive && playing && window_focused && cam_state.cursor_locked;
    if let Ok(mut vis) = crosshair.single_mut() {
        let next = if active {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if *vis != next {
            *vis = next;
        }
    }
    if !active {
        wheel.clear();
        return;
    }

    if keys.just_pressed(KeyCode::Digit1) {
        edit_state.tool = EditTool::Block;
    } else if keys.just_pressed(KeyCode::Digit2) {
        edit_state.tool = EditTool::Sculpt;
    }

    let palette_len = BLOCK_PALETTE.len();
    if keys.just_pressed(KeyCode::KeyQ) {
        edit_state.block_index = (edit_state.block_index + palette_len - 1) % palette_len;
    }
    if keys.just_pressed(KeyCode::KeyE) {
        edit_state.block_index = (edit_state.block_index + 1) % palette_len;
    }
    for ev in wheel.read() {
        if ev.y > 0.0 {
            edit_state.block_index = (edit_state.block_index + 1) % palette_len;
        } else if ev.y < 0.0 {
            edit_state.block_index = (edit_state.block_index + palette_len - 1) % palette_len;
        }
    }

    let origin_m = cam_state.world_meters_f32(camera.translation);
    let forward = *camera.forward();
    let Some(hit) = streamer_host.streamer.collider().raycast(
        origin_m,
        [forward.x, forward.y, forward.z],
        MAX_REACH_METERS,
    ) else {
        return;
    };

    let blocked_by_player =
        player.mode == MoveMode::Walk && voxel_overlaps_capsule(hit.place_voxel, &player.character);

    match edit_state.tool {
        EditTool::Block => {
            if hit.is_block {
                let hit_center = voxel_local_center(cam_state.anchor, hit.hit_voxel);
                gizmos.cube(
                    Transform::from_translation(hit_center)
                        .with_scale(Vec3::splat(VOXEL_SIZE_METERS + 0.008)),
                    Color::srgba(1.0, 0.85, 0.25, 0.95),
                );
            }
            let place_center = voxel_local_center(cam_state.anchor, hit.place_voxel);
            let place_color = if blocked_by_player {
                Color::srgba(0.95, 0.22, 0.20, 0.90)
            } else {
                Color::srgba(0.25, 0.95, 0.45, 0.90)
            };
            gizmos.cube(
                Transform::from_translation(place_center)
                    .with_scale(Vec3::splat(VOXEL_SIZE_METERS + 0.004)),
                place_color,
            );
        }
        EditTool::Sculpt => {
            let local_pt = cam_state.local_from_world(hit.point_m);
            gizmos
                .sphere(
                    Isometry3d::from_translation(local_pt),
                    SCULPT_RADIUS_M,
                    Color::srgba(0.25, 0.85, 1.0, 0.85),
                )
                .resolution(24);
        }
    }

    if cam_state.just_locked_this_frame {
        return;
    }

    let lmb = mouse_buttons.just_pressed(MouseButton::Left);
    let rmb = mouse_buttons.just_pressed(MouseButton::Right);
    if !lmb && !rmb {
        return;
    }

    let start = Instant::now();
    let outcome = match (edit_state.tool, lmb, rmb) {
        (EditTool::Block, true, _) => {
            if !hit.is_block {
                return;
            }
            streamer_host.streamer.edit_block(hit.hit_voxel, BLOCK_AIR)
        }
        (EditTool::Block, false, true) => {
            if blocked_by_player {
                return;
            }
            let (block, _) = edit_state.selected_block();
            streamer_host.streamer.edit_block(hit.place_voxel, block)
        }
        // NaturalSample 密度 convention: 255 = AIR (carve > 0), 0 = SOLID (fill < 0).
        (EditTool::Sculpt, true, _) => streamer_host.streamer.edit_natural_sphere(
            hit.point_m,
            SCULPT_RADIUS_M,
            SCULPT_DELTA_DENSITY,
            NaturalId(0),
        ),
        (EditTool::Sculpt, false, true) => streamer_host.streamer.edit_natural_sphere(
            hit.point_m,
            SCULPT_RADIUS_M,
            -SCULPT_DELTA_DENSITY,
            MAT_ROCK,
        ),
        _ => return,
    };

    if outcome.modified_voxels > 0 {
        sync.apply_edit_meshes_immediately(
            &mut streamer_host.streamer,
            &outcome.updated_meshes,
            &mut commands,
            &mut meshes,
            &shared_mat,
            cam_state.anchor,
        );
        edit_state.last_edit_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        edit_state.last_edit_voxels = outcome.modified_voxels;
    }
}

#[inline]
fn voxel_local_center(anchor: ChunkCoord, voxel: [i64; 3]) -> Vec3 {
    let edge = i64::from(CHUNK_EDGE);
    Vec3::new(
        ((voxel[0] - anchor.x * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
        ((voxel[1] - anchor.y * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
        ((voxel[2] - anchor.z * edge) as f32 + 0.5) * VOXEL_SIZE_METERS,
    )
}

fn voxel_overlaps_capsule(voxel: [i64; 3], character: &CharacterState) -> bool {
    let bmin = [
        voxel[0] as f32 * VOXEL_SIZE_METERS,
        voxel[1] as f32 * VOXEL_SIZE_METERS,
        voxel[2] as f32 * VOXEL_SIZE_METERS,
    ];
    let bmax = [
        bmin[0] + VOXEL_SIZE_METERS,
        bmin[1] + VOXEL_SIZE_METERS,
        bmin[2] + VOXEL_SIZE_METERS,
    ];
    let (seg_a, seg_b) = character.capsule_segment();
    let x = seg_a[0];
    let z = seg_a[2];
    let cx = x.clamp(bmin[0], bmax[0]);
    let cz = z.clamp(bmin[2], bmax[2]);
    let dy = if seg_b[1] < bmin[1] {
        bmin[1] - seg_b[1]
    } else if seg_a[1] > bmax[1] {
        seg_a[1] - bmax[1]
    } else {
        0.0
    };
    let dx = x - cx;
    let dz = z - cz;
    dx * dx + dy * dy + dz * dz < CHARACTER_RADIUS * CHARACTER_RADIUS - 1e-4
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_guard_blocks_body_overlap_but_allows_floor_below_feet() {
        let character = CharacterState::new([8.25, 2.0, 8.25]);
        // 脚底下方紧贴的一格 [16, 3, 16] (y ∈ [1.5, 2.0]) 应允许垫脚放置。
        assert!(!voxel_overlaps_capsule([16, 3, 16], &character));
        // 脚踝/躯干内部 [16, 4, 16] (y ∈ [2.0, 2.5]) 与 [16, 6, 16] (y ∈ [3.0, 3.5]) 必须禁止自卡。
        assert!(voxel_overlaps_capsule([16, 4, 16], &character));
        assert!(voxel_overlaps_capsule([16, 6, 16], &character));
        // 距离胶囊外侧远处的格允许放置。
        assert!(!voxel_overlaps_capsule([18, 4, 16], &character));
    }
}
