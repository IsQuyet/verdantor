use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow, WindowFocused};
use voxel::ChunkCoord;

use crate::mesh_pack::CHUNK_SIZE_METERS;

const LOOK_SENSITIVITY: f32 = 0.0025;
const REBASE_LIMIT_METERS: f32 = 1024.0;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum ClientStep {
    Look,
    Move,
    Rebase,
    Stream,
    Edit,
    Hud,
}

#[derive(Component)]
pub struct FlyCamera;

/// 相机导航与世界锚点状态。
#[derive(Resource)]
pub struct CameraState {
    pub anchor: ChunkCoord,
    pub initial_pos: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub cursor_locked: bool,
    pub interactive: bool,
    pub just_locked_this_frame: bool,
}

impl CameraState {
    pub const DEFAULT_SPAWN_POS: [f32; 3] = [8.0, 15.5, 8.0];
    pub const DEFAULT_YAW: f32 = -0.25;
    pub const DEFAULT_PITCH: f32 = -0.22;

    pub fn new(interactive: bool) -> Self {
        Self::from_pose(
            interactive,
            Self::DEFAULT_SPAWN_POS,
            Self::DEFAULT_YAW,
            Self::DEFAULT_PITCH,
        )
    }

    pub fn from_pose(interactive: bool, initial_pos: [f32; 3], yaw: f32, pitch: f32) -> Self {
        let anchor = if initial_pos.iter().any(|v| v.abs() > REBASE_LIMIT_METERS) {
            ChunkCoord::new(
                (initial_pos[0] / CHUNK_SIZE_METERS).floor() as i64,
                (initial_pos[1] / CHUNK_SIZE_METERS).floor() as i64,
                (initial_pos[2] / CHUNK_SIZE_METERS).floor() as i64,
            )
        } else {
            ChunkCoord::new(0, 0, 0)
        };
        Self {
            anchor,
            initial_pos,
            yaw,
            pitch,
            cursor_locked: interactive,
            interactive,
            just_locked_this_frame: false,
        }
    }

    pub fn world_meters(&self, local: Vec3) -> [f64; 3] {
        [
            self.anchor.x as f64 * f64::from(CHUNK_SIZE_METERS) + f64::from(local.x),
            self.anchor.y as f64 * f64::from(CHUNK_SIZE_METERS) + f64::from(local.y),
            self.anchor.z as f64 * f64::from(CHUNK_SIZE_METERS) + f64::from(local.z),
        ]
    }

    pub fn world_meters_f32(&self, local: Vec3) -> [f32; 3] {
        let w = self.world_meters(local);
        [w[0] as f32, w[1] as f32, w[2] as f32]
    }

    pub fn local_from_world(&self, world_m: [f32; 3]) -> Vec3 {
        Vec3::new(
            (f64::from(world_m[0]) - self.anchor.x as f64 * f64::from(CHUNK_SIZE_METERS)) as f32,
            (f64::from(world_m[1]) - self.anchor.y as f64 * f64::from(CHUNK_SIZE_METERS)) as f32,
            (f64::from(world_m[2]) - self.anchor.z as f64 * f64::from(CHUNK_SIZE_METERS)) as f32,
        )
    }

    pub fn chunk_coord(&self, local: Vec3) -> ChunkCoord {
        let dx = (local.x / CHUNK_SIZE_METERS).floor() as i64;
        let dy = (local.y / CHUNK_SIZE_METERS).floor() as i64;
        let dz = (local.z / CHUNK_SIZE_METERS).floor() as i64;
        self.anchor.offset(dx, dy, dz).unwrap_or(self.anchor)
    }
}

#[derive(Resource, Clone, Copy)]
pub struct ViewConfig {
    pub radius_chunks: i64,
    pub lod_max: u8,
}

impl ViewConfig {
    pub fn l0_radius_meters(self) -> f32 {
        self.radius_chunks as f32 * CHUNK_SIZE_METERS
    }

    pub fn effective_radius_meters(self) -> f32 {
        self.l0_radius_meters() * (1_u32 << self.lod_max) as f32
    }
}

pub struct CameraPlugin;

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            Update,
            (
                ClientStep::Look,
                ClientStep::Move,
                ClientStep::Rebase,
                ClientStep::Stream,
                ClientStep::Edit,
                ClientStep::Hud,
            )
                .chain(),
        )
        .add_systems(Startup, setup_camera)
        .add_systems(Update, control_look.in_set(ClientStep::Look));
    }
}

fn setup_camera(
    mut commands: Commands,
    state: Res<CameraState>,
    view_config: Res<ViewConfig>,
    mut cursor: Query<&mut CursorOptions, With<PrimaryWindow>>,
) {
    let rotation = Quat::from_euler(EulerRot::YXZ, state.yaw, state.pitch, 0.0);
    let radius_m = view_config.effective_radius_meters();
    let (fog_start, fog_end) = if view_config.lod_max == 0 {
        (radius_m * 0.68, radius_m * 1.02)
    } else {
        (radius_m * 0.58, radius_m * 0.98)
    };

    let local_pos = state.local_from_world(state.initial_pos);
    commands.spawn((
        FlyCamera,
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: std::f32::consts::FRAC_PI_4,
            near: 0.25,
            far: (radius_m * 2.5).max(2048.0),
            ..default()
        }),
        Tonemapping::AcesFitted,
        DistanceFog {
            color: Color::srgb(0.54, 0.73, 0.90),
            falloff: FogFalloff::Linear {
                start: fog_start,
                end: fog_end,
            },
            ..default()
        },
        Transform::from_translation(local_pos).with_rotation(rotation),
    ));

    if let Ok(mut options) = cursor.single_mut() {
        apply_cursor_lock(&mut options, state.cursor_locked);
    }
}

fn control_look(
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    mut focus_events: MessageReader<WindowFocused>,
    mut state: ResMut<CameraState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    mut primary: Query<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
) {
    state.just_locked_this_frame = false;
    if !state.interactive {
        focus_events.clear();
        return;
    }

    let mut lost_focus = false;
    for ev in focus_events.read() {
        if !ev.focused {
            lost_focus = true;
        }
    }

    let window_focused = primary.single().map_or(true, |(w, _)| w.focused);
    if lost_focus || !window_focused {
        if state.cursor_locked {
            state.cursor_locked = false;
            if let Ok((_, mut options)) = primary.single_mut() {
                apply_cursor_lock(&mut options, false);
            }
        }
        return;
    }

    if keys.just_pressed(KeyCode::Escape) {
        state.cursor_locked = !state.cursor_locked;
        if let Ok((_, mut options)) = primary.single_mut() {
            apply_cursor_lock(&mut options, state.cursor_locked);
        }
    } else if !state.cursor_locked && mouse_buttons.just_pressed(MouseButton::Left) {
        state.cursor_locked = true;
        state.just_locked_this_frame = true;
        if let Ok((_, mut options)) = primary.single_mut() {
            apply_cursor_lock(&mut options, true);
        }
    }

    if state.cursor_locked && motion.delta != Vec2::ZERO {
        state.yaw -= motion.delta.x * LOOK_SENSITIVITY;
        state.pitch = (state.pitch - motion.delta.y * LOOK_SENSITIVITY).clamp(-1.54, 1.54);
        camera.rotation = Quat::from_euler(EulerRot::YXZ, state.yaw, state.pitch, 0.0);
    }
}

/// 当相机离锚点过远时整块平移坐标系，确保 `f32` 局部顶点永远保持高精度。
pub fn should_rebase(translation: Vec3) -> Option<[i64; 3]> {
    if translation.abs().max_element() <= REBASE_LIMIT_METERS {
        return None;
    }
    Some([
        (translation.x / CHUNK_SIZE_METERS).floor() as i64,
        (translation.y / CHUNK_SIZE_METERS).floor() as i64,
        (translation.z / CHUNK_SIZE_METERS).floor() as i64,
    ])
}

fn apply_cursor_lock(options: &mut CursorOptions, locked: bool) {
    if locked {
        options.grab_mode = CursorGrabMode::Locked;
        options.visible = false;
    } else {
        options.grab_mode = CursorGrabMode::None;
        options.visible = true;
    }
}
