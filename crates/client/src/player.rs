use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use voxel::ChunkCoord;
use world::{
    CHARACTER_EYE_HEIGHT, CHARACTER_RADIUS, CharacterInput, CharacterState, WorldCollider,
    WorldStreamer, step_character,
};

use crate::camera::{CameraState, ClientStep, FlyCamera};
use crate::inventory_ui::PlayerInventory;
use crate::menu::PauseMenuState;
use crate::mesh_pack::CHUNK_SIZE_METERS;
use crate::world_sync::StreamerHost;

const FLY_BASE_SPEED_MPS: f32 = 24.0;
const FLY_BOOST_SPEED_MPS: f32 = 96.0;
const GROUND_PROBE_DIST_M: f32 = 80.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveMode {
    Fly,
    Walk,
}

#[derive(Resource)]
pub struct PlayerState {
    pub mode: MoveMode,
    pub character: CharacterState,
    pub waiting_collider: bool,
}

impl PlayerState {
    pub fn from_meta(eye_pos: [f32; 3], walk_mode: bool) -> Self {
        Self {
            mode: if walk_mode {
                MoveMode::Walk
            } else {
                MoveMode::Fly
            },
            character: CharacterState::new([
                eye_pos[0],
                eye_pos[1] - CHARACTER_EYE_HEIGHT,
                eye_pos[2],
            ]),
            waiting_collider: walk_mode,
        }
    }
}

impl Default for PlayerState {
    fn default() -> Self {
        Self::from_meta(crate::camera::CameraState::DEFAULT_SPAWN_POS, false)
    }
}

pub struct PlayerPlugin;

impl Plugin for PlayerPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PlayerState>()
            .add_systems(Update, control_player_movement.in_set(ClientStep::Move));
    }
}

#[derive(SystemParam)]
struct PlayerMoveInput<'w, 's> {
    keys: Res<'w, ButtonInput<KeyCode>>,
    time: Res<'w, Time>,
    cam_state: Res<'w, CameraState>,
    menu: Option<Res<'w, PauseMenuState>>,
    inventory: Option<Res<'w, PlayerInventory>>,
    primary: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
}

fn control_player_movement(
    input: PlayerMoveInput,
    streamer_host: NonSend<StreamerHost>,
    mut player: ResMut<PlayerState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
) {
    let keys = &input.keys;
    let cam_state = &input.cam_state;
    let playing = input.menu.as_deref().is_none_or(PauseMenuState::is_playing);
    let window_focused = input.primary.single().is_ok_and(|w| w.focused);
    if !cam_state.interactive || !playing || !window_focused || !cam_state.cursor_locked {
        return;
    }

    let is_creative = input
        .inventory
        .as_deref()
        .is_some_and(PlayerInventory::is_creative);
    if !is_creative && player.mode == MoveMode::Fly {
        let eye = cam_state.world_meters_f32(camera.translation);
        player.character = CharacterState::new([eye[0], eye[1] - CHARACTER_EYE_HEIGHT, eye[2]]);
        player.mode = MoveMode::Walk;
        player.waiting_collider = false;
    }

    if is_creative && keys.just_pressed(KeyCode::KeyF) {
        match player.mode {
            MoveMode::Fly => {
                let eye = cam_state.world_meters_f32(camera.translation);
                player.character =
                    CharacterState::new([eye[0], eye[1] - CHARACTER_EYE_HEIGHT, eye[2]]);
                player.mode = MoveMode::Walk;
                player.waiting_collider = false;
            }
            MoveMode::Walk => {
                player.mode = MoveMode::Fly;
                player.waiting_collider = false;
            }
        }
    }

    let dt = input.time.delta_secs().min(0.1);
    match player.mode {
        MoveMode::Fly => {
            let mut dir = Vec3::ZERO;
            if keys.pressed(KeyCode::KeyW) {
                dir += *camera.forward();
            }
            if keys.pressed(KeyCode::KeyS) {
                dir -= *camera.forward();
            }
            if keys.pressed(KeyCode::KeyD) {
                dir += *camera.right();
            }
            if keys.pressed(KeyCode::KeyA) {
                dir -= *camera.right();
            }
            if keys.pressed(KeyCode::Space) {
                dir += Vec3::Y;
            }
            if keys.pressed(KeyCode::ControlLeft) {
                dir -= Vec3::Y;
            }
            if dir != Vec3::ZERO {
                let speed = if keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight)
                {
                    FLY_BOOST_SPEED_MPS
                } else {
                    FLY_BASE_SPEED_MPS
                };
                camera.translation += dir.normalize() * speed * dt;
            }
        }
        MoveMode::Walk => {
            let Some(streamer) = streamer_host.streamer.as_ref() else {
                return;
            };
            let collider = streamer.collider();
            if !is_walk_collider_ready(streamer, collider, &player.character) {
                player.waiting_collider = true;
                player.character.velocity = [0.0; 3];
                camera.translation = cam_state.local_from_world(player.character.eye_pos());
                return;
            }
            player.waiting_collider = false;

            let move_xz = horizontal_wish_xz(keys, cam_state.yaw);
            let char_input = CharacterInput {
                move_xz,
                sprint: keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight),
                jump: keys.pressed(KeyCode::Space),
            };
            step_character(&mut player.character, char_input, dt, collider);
            camera.translation = cam_state.local_from_world(player.character.eye_pos());
        }
    }
}

fn horizontal_wish_xz(keys: &ButtonInput<KeyCode>, yaw: f32) -> [f32; 2] {
    let (sin_y, cos_y) = yaw.sin_cos();
    let fwd = [-sin_y, -cos_y];
    let right = [cos_y, -sin_y];
    let mut wish = [0.0_f32; 2];

    if keys.pressed(KeyCode::KeyW) {
        wish[0] += fwd[0];
        wish[1] += fwd[1];
    }
    if keys.pressed(KeyCode::KeyS) {
        wish[0] -= fwd[0];
        wish[1] -= fwd[1];
    }
    if keys.pressed(KeyCode::KeyD) {
        wish[0] += right[0];
        wish[1] += right[1];
    }
    if keys.pressed(KeyCode::KeyA) {
        wish[0] -= right[0];
        wish[1] -= right[1];
    }
    let len_sq = wish[0] * wish[0] + wish[1] * wish[1];
    if len_sq > 1.0 {
        let inv = 1.0 / len_sq.sqrt();
        wish[0] *= inv;
        wish[1] *= inv;
    }
    wish
}

fn is_walk_collider_ready(
    streamer: &WorldStreamer,
    collider: &WorldCollider,
    character: &CharacterState,
) -> bool {
    if character.grounded {
        return true;
    }
    let feet = character.feet_pos;
    if collider
        .raycast(
            [feet[0], feet[1] + 0.5, feet[2]],
            [0.0, -1.0, 0.0],
            GROUND_PROBE_DIST_M,
        )
        .is_some()
    {
        return true;
    }

    let r = CHARACTER_RADIUS;
    let cx_min = ((feet[0] - r) / CHUNK_SIZE_METERS).floor() as i64;
    let cx_max = ((feet[0] + r) / CHUNK_SIZE_METERS).floor() as i64;
    let cz_min = ((feet[2] - r) / CHUNK_SIZE_METERS).floor() as i64;
    let cz_max = ((feet[2] + r) / CHUNK_SIZE_METERS).floor() as i64;
    let cy_cur = (feet[1] / CHUNK_SIZE_METERS).floor() as i64;

    for cz in cz_min..=cz_max {
        for cx in cx_min..=cx_max {
            for cy in (cy_cur - 2)..=cy_cur {
                let coord = ChunkCoord::new(cx, cy, cz);
                let Some(chunk) = streamer.chunk(coord) else {
                    return false;
                };
                if chunk.uniform_value().is_none()
                    && !collider.contains(coord)
                    && !streamer.is_idle()
                {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yaw_zero_maps_w_to_negative_z_and_d_to_positive_x() {
        let mut keys = ButtonInput::<KeyCode>::default();
        keys.press(KeyCode::KeyW);
        let w = horizontal_wish_xz(&keys, 0.0);
        assert!(w[0].abs() < 1e-6 && (w[1] + 1.0).abs() < 1e-6);

        keys.release(KeyCode::KeyW);
        keys.press(KeyCode::KeyD);
        let d = horizontal_wish_xz(&keys, 0.0);
        assert!((d[0] - 1.0).abs() < 1e-6 && d[1].abs() < 1e-6);

        keys.press(KeyCode::KeyW);
        let wd = horizontal_wish_xz(&keys, 0.0);
        let len = (wd[0] * wd[0] + wd[1] * wd[1]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
    }
}
