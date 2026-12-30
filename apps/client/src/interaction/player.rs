use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use physics::{
    CHARACTER_EYE_HEIGHT, CharacterInput, CharacterState, character_sweep_aabb, step_character,
};
use simulation::WorldPhysicsSource;
use world::{DEFAULT_ACTIVE_ANCHOR_RADIUS, LOCAL_PLAYER_ANCHOR};

use crate::app::runtime::WorldRuntime;
use crate::camera::ClientStep;
use crate::ui::inventory::PlayerInventory;
use crate::ui::menu::PauseMenuState;
use renderer::camera::{CameraState, FlyCamera};
use renderer::world_sync::ActiveVoxelWorld;

const FLY_BASE_SPEED_MPS: f32 = 24.0;
const FLY_BOOST_SPEED_MPS: f32 = 96.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoveMode {
    Fly,
    Walk,
}

/// 步行模式下的局部碰撞就绪保护状态（完全由 `PhysicsWorld` 局部碰撞就绪状态驱动，无任意超时）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColliderHoldState {
    /// 局部碰撞就绪（或处于飞行模式），正常推进运动。
    #[default]
    Active,
    /// 局部区块正处于正常流式加载/构网中：冻结位置并完整保留速度矢量，就绪后无缝续跑。
    WaitingLoading,
}

#[derive(Resource)]
pub struct PlayerState {
    pub mode: MoveMode,
    pub character: CharacterState,
    pub collider_hold: ColliderHoldState,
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
            collider_hold: if walk_mode {
                ColliderHoldState::WaitingLoading
            } else {
                ColliderHoldState::Active
            },
        }
    }
}

impl Default for PlayerState {
    fn default() -> Self {
        Self::from_meta(renderer::camera::CameraState::DEFAULT_SPAWN_POS, false)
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
    voxel_world: NonSend<ActiveVoxelWorld>,
    mut runtime: ResMut<WorldRuntime>,
    mut player: ResMut<PlayerState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
) {
    let keys = &input.keys;
    let cam_state = &input.cam_state;
    let current_chunk = cam_state.chunk_coord(camera.translation);
    if let Some(world) = voxel_world.0.as_ref() {
        world.set_active_anchor(
            LOCAL_PLAYER_ANCHOR,
            current_chunk,
            DEFAULT_ACTIVE_ANCHOR_RADIUS,
        );
    }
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
        player.collider_hold = ColliderHoldState::Active;
    }

    if is_creative && keys.just_pressed(KeyCode::KeyF) {
        match player.mode {
            MoveMode::Fly => {
                let eye = cam_state.world_meters_f32(camera.translation);
                player.character =
                    CharacterState::new([eye[0], eye[1] - CHARACTER_EYE_HEIGHT, eye[2]]);
                player.mode = MoveMode::Walk;
                player.collider_hold = ColliderHoldState::Active;
            }
            MoveMode::Walk => {
                player.mode = MoveMode::Fly;
                player.collider_hold = ColliderHoldState::Active;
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
                let next_chunk = cam_state.chunk_coord(camera.translation);
                if next_chunk != current_chunk
                    && let Some(world) = voxel_world.0.as_ref()
                {
                    world.set_active_anchor(
                        LOCAL_PLAYER_ANCHOR,
                        next_chunk,
                        DEFAULT_ACTIVE_ANCHOR_RADIUS,
                    );
                }
            }
        }
        MoveMode::Walk => {
            let Some(world) = voxel_world.0.as_ref() else {
                return;
            };
            let move_xz = horizontal_wish_xz(keys, cam_state.yaw);
            let char_input = CharacterInput {
                move_xz,
                sprint: keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight),
                jump: keys.pressed(KeyCode::Space),
            };
            let (sweep_min, sweep_max) = character_sweep_aabb(&player.character, char_input, dt);
            match runtime.physics.prepare_walk_aabb(
                sweep_min,
                sweep_max,
                &WorldPhysicsSource(world),
            ) {
                Ok(()) => {
                    player.collider_hold = ColliderHoldState::Active;
                    step_character(
                        &mut player.character,
                        char_input,
                        dt,
                        runtime.physics.collider(),
                    );
                    camera.translation = cam_state.local_from_world(player.character.eye_pos());
                    let next_chunk = cam_state.chunk_coord(camera.translation);
                    if next_chunk != current_chunk {
                        world.set_active_anchor(
                            LOCAL_PLAYER_ANCHOR,
                            next_chunk,
                            DEFAULT_ACTIVE_ANCHOR_RADIUS,
                        );
                    }
                }
                Err(err) => {
                    warn!("步行近身物理采样失败，暂停角色移动: {err}");
                    player.collider_hold = ColliderHoldState::WaitingLoading;
                }
            }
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
