use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::window::PrimaryWindow;
use world::{
    CHARACTER_EYE_HEIGHT, CharacterInput, CharacterState, character_sweep_aabb, step_character,
};

use crate::camera::{CameraState, ClientStep, FlyCamera};
use crate::inventory_ui::PlayerInventory;
use crate::menu::PauseMenuState;
use crate::world_sync::StreamerHost;

const FLY_BASE_SPEED_MPS: f32 = 24.0;
const FLY_BOOST_SPEED_MPS: f32 = 96.0;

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
            let move_xz = horizontal_wish_xz(keys, cam_state.yaw);
            let char_input = CharacterInput {
                move_xz,
                sprint: keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight),
                jump: keys.pressed(KeyCode::Space),
            };
            let (sweep_min, sweep_max) = character_sweep_aabb(&player.character, char_input, dt);
            if !streamer.is_aabb_collision_ready(sweep_min, sweep_max) {
                player.waiting_collider = true;
                player.character.velocity = [0.0; 3];
                camera.translation = cam_state.local_from_world(player.character.eye_pos());
                return;
            }
            player.waiting_collider = false;

            step_character(&mut player.character, char_input, dt, streamer.collider());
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use voxel::ChunkCoord;
    use world::{
        LodQuality, LodViewParams, MAX_LOD_LEVEL, StreamerConfig, TerrainConfig, TerrainGenerator,
        WorldEvent, WorldStreamer,
    };

    use super::*;

    fn setup_walk_test_app(streamer: WorldStreamer, feet_pos: [f32; 3]) -> App {
        let mut app = App::new();
        let mut cam_state = CameraState::new(true);
        cam_state.cursor_locked = true;
        app.init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<Time>()
            .insert_resource(cam_state)
            .insert_resource(PlayerState {
                mode: MoveMode::Walk,
                character: CharacterState::new(feet_pos),
                waiting_collider: false,
            })
            .insert_non_send(StreamerHost::from_streamer(streamer))
            .add_plugins(PlayerPlugin);

        app.world_mut().spawn((
            PrimaryWindow,
            Window {
                focused: true,
                ..default()
            },
        ));
        app.world_mut().spawn((
            FlyCamera,
            Transform::from_translation(Vec3::from_array(feet_pos)),
        ));
        app
    }

    fn step_walk_app(app: &mut App, steps: usize) {
        for _ in 0..steps {
            app.world_mut()
                .resource_mut::<Time>()
                .advance_by(Duration::from_millis(16));
            app.update();
        }
    }

    fn ready_streamer(
        config: TerrainConfig,
        camera_pos: [f32; 3],
        camera_forward: [f32; 3],
        root_radius: i64,
    ) -> WorldStreamer {
        let mut streamer = WorldStreamer::new(
            TerrainGenerator::new(config),
            StreamerConfig {
                max_in_flight_gen: 64,
                max_in_flight_mesh: 64,
                unload_hysteresis: 0,
                max_lod: MAX_LOD_LEVEL,
            },
        );
        streamer.update_view(LodViewParams {
            camera_pos,
            camera_forward,
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius,
        });
        let mut ev = Vec::new();
        streamer.wait_until_idle(&mut ev);
        streamer
    }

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

    #[test]
    fn walk_open_air_fall_proceeds_when_local_air_is_ready() {
        // 高空 95m 处（下方超过 80m 才到地面）：局部空气已就绪时应立即自由下落，不得因向下 80m 无命中而冻结。
        let streamer = ready_streamer(
            TerrainConfig::default(),
            [8.0, 96.5, 8.0],
            [0.0, 1.0, 0.0],
            2,
        );
        let mut app = setup_walk_test_app(streamer, [8.0, 95.0, 8.0]);
        step_walk_app(&mut app, 10);

        let player = app.world().resource::<PlayerState>();
        assert!(!player.waiting_collider);
        assert!(
            player.character.feet_pos[1] < 94.8,
            "空旷高空局部空气就绪时角色必须正常下落，当前 y={}",
            player.character.feet_pos[1]
        );
    }

    #[test]
    fn walk_grounded_while_looking_up_and_across_chunk_boundary() {
        let streamer = ready_streamer(
            TerrainConfig::default(),
            [8.0, 16.0, 8.0],
            [0.0, 1.0, 0.0],
            2,
        );
        let hit = streamer
            .collider()
            .raycast([15.2, 28.0, 8.0], [0.0, -1.0, 0.0], 40.0)
            .expect("贴近块边界地面必命中");
        let start_feet = [15.2, hit.point_m[1] + 0.02, 8.0];
        let mut app = setup_walk_test_app(streamer, start_feet);

        // 先稳态落地（仰角看天朝向 [0, 1, 0]，已无强制近身 L0 圈仍由局部碰撞担保）。
        step_walk_app(&mut app, 10);
        assert!(app.world().resource::<PlayerState>().character.grounded);

        // 向 +X 跨过 x = 16.0m 的 Chunk (0, 0, 0) -> (1, 0, 0) 边界。
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyD);
        step_walk_app(&mut app, 25);

        let player = app.world().resource::<PlayerState>();
        assert!(!player.waiting_collider);
        assert!(
            player.character.feet_pos[0] > 16.2,
            "跨块边界步行必须平滑通过，当前 x={}",
            player.character.feet_pos[0]
        );
        assert!(
            player.character.feet_pos[1] > -5.0,
            "跨块边界不得穿模坠落，当前 y={}",
            player.character.feet_pos[1]
        );
    }

    #[test]
    fn walk_pauses_on_unready_or_edited_local_chunk_and_resumes_immediately_with_distant_backlog() {
        let flat_cfg = TerrainConfig {
            base_height: 8,
            relief: 0.0,
            caves: false,
            ..TerrainConfig::default()
        };
        let mut streamer = ready_streamer(flat_cfg, [8.0, 16.0, 8.0], [0.0, 0.0, -1.0], 2);
        let hit = streamer
            .collider()
            .raycast([8.0, 28.0, 8.0], [0.0, -1.0, 0.0], 40.0)
            .expect("地面必命中");
        let start_feet = [8.0, hit.point_m[1] + 0.02, 8.0];

        // 在前方铺设一段 0.5m 高硬砖通道（x ∈ [8.0, 9.5), z ∈ [3.5, 7.5)），
        // 并制造远处数百个未完成的流式/LOD 任务积压：验证刚编辑脚下地形且远处存在大量后台任务时，
        // 局部步行立刻放行、迈上台阶并持续获得真实地面支撑。
        let ground_coord = ChunkCoord::from_world_voxel(
            (hit.point_m[0] / 0.5).floor() as i64,
            (hit.point_m[1] / 0.5).floor() as i64,
            (hit.point_m[2] / 0.5).floor() as i64,
        );
        let brick_y = (hit.point_m[1] / 0.5).round() as i64;
        for lz in 7..=14_i64 {
            for lx in 16..=18_i64 {
                let edit_out = streamer.edit_block([lx, brick_y, lz], voxel::BlockId(1));
                assert!(edit_out.modified_voxels > 0);
            }
        }

        streamer.set_in_flight_limits(1, 0);
        streamer.update_view(LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 8,
        });
        assert!(!streamer.is_idle(), "远处大视距任务队列必须处于积压状态");

        let mut app = setup_walk_test_app(streamer, start_feet);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::KeyW);
        // 即使远处数百个流式/LOD 任务在排队，只要脚下局部碰撞已就绪，步行必须立刻推进且保持真实地面支撑。
        step_walk_app(&mut app, 20);
        let walked = app.world().resource::<PlayerState>();
        let walked_pos = walked.character.feet_pos;
        let walked_support = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .collider()
            .raycast(
                [walked_pos[0], walked_pos[1] + 2.0, walked_pos[2]],
                [0.0, -1.0, 0.0],
                6.0,
            )
            .expect("编辑后步行脚下必须存在真实支撑面");
        assert!(
            !walked.waiting_collider && walked.character.grounded && walked_pos[2] < 7.5,
            "远处队列积压时局部步行不得阻塞且须保持接地，pos={walked_pos:?}, grounded={}",
            walked.character.grounded
        );
        assert!(
            (walked_pos[1] - walked_support.point_m[1]).abs() < 0.08,
            "编辑后步行不得穿地或悬空，feet_y={}, surface_y={}",
            walked_pos[1],
            walked_support.point_m[1]
        );

        // 模拟脚下块正处于重算/未就绪：角色安全暂缓，位置不动且不坠落；局部就绪后（远处仍未空闲）立刻恢复。
        let before_pause = walked_pos;
        {
            let mut host = app.world_mut().non_send_mut::<StreamerHost>();
            let s = host.streamer.as_mut().unwrap();
            s.collider_mut().remove(ground_coord);
            let mut ev = Vec::new();
            s.set_in_flight_limits(64, 64);
            s.update_view(LodViewParams {
                camera_pos: [2000.0, 16.0, 2000.0],
                camera_forward: [0.0, 0.0, -1.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 720.0,
                max_lod: MAX_LOD_LEVEL,
                quality: LodQuality::Medium,
                root_radius: 2,
            });
            s.poll(&mut ev);
            s.set_in_flight_limits(1, 0);
            s.update_view(LodViewParams {
                camera_pos: [8.0, 16.0, 8.0],
                camera_forward: [0.0, 0.0, -1.0],
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 720.0,
                max_lod: MAX_LOD_LEVEL,
                quality: LodQuality::Medium,
                root_radius: 8,
            });
        }

        step_walk_app(&mut app, 4);
        let paused = app.world().resource::<PlayerState>();
        assert!(
            paused.waiting_collider,
            "局部碰撞未就绪时必须进入安全暂缓态"
        );
        assert_eq!(
            paused.character.feet_pos, before_pause,
            "暂缓期间不得穿模或坠落"
        );

        // 恢复派发并仅等待局部扫掠包围盒就绪（保持远处积压 !is_idle()），立即恢复行走并验证真实站立支撑。
        {
            let mut host = app.world_mut().non_send_mut::<StreamerHost>();
            let s = host.streamer.as_mut().unwrap();
            s.set_in_flight_limits(64, 64);
            let mut ev = Vec::new();
            let (smin, smax) = character_sweep_aabb(
                &CharacterState::new(before_pause),
                CharacterInput {
                    move_xz: [0.0, -1.0],
                    ..Default::default()
                },
                0.016,
            );
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            while !s.is_aabb_collision_ready(smin, smax) {
                assert!(std::time::Instant::now() < deadline);
                s.poll(&mut ev);
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        step_walk_app(&mut app, 15);
        let resumed = app.world().resource::<PlayerState>();
        let resumed_pos = resumed.character.feet_pos;
        let support_hit = app
            .world()
            .non_send::<StreamerHost>()
            .streamer
            .as_ref()
            .unwrap()
            .collider()
            .raycast(
                [resumed_pos[0], resumed_pos[1] + 2.0, resumed_pos[2]],
                [0.0, -1.0, 0.0],
                6.0,
            )
            .expect("恢复步行后角色脚下必须存在真实碰撞支撑面");
        assert!(!resumed.waiting_collider);
        assert!(
            resumed.character.grounded,
            "恢复步行后必须保持有效接地支撑，pos={resumed_pos:?}"
        );
        assert!(
            (resumed_pos[1] - support_hit.point_m[1]).abs() < 0.08,
            "恢复步行后不得穿地或悬空，feet_y={}, surface_y={}",
            resumed_pos[1],
            support_hit.point_m[1]
        );
        assert!(
            resumed_pos[2] < before_pause[2] - 0.1,
            "局部几何就绪后必须立即恢复平滑步行"
        );
        let _ = WorldEvent::MeshUnloaded(world::LodCoord::default());
    }
}
