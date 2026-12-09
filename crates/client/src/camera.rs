use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow};
use voxel::ChunkCoord;

use world::LodQuality;

use crate::menu::PauseMenuState;
use crate::mesh_pack::CHUNK_SIZE_METERS;

pub const DEFAULT_LOOK_SENSITIVITY: f32 = 0.0025;
const REBASE_LIMIT_METERS: f32 = 1024.0;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum ClientStep {
    Menu,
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
    pub look_sensitivity: f32,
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
            look_sensitivity: DEFAULT_LOOK_SENSITIVITY,
            // 交互模式冷启动进入 Paused (Main)，绝不自动强抢鼠标；仅在进入 Playing 时锁定。
            cursor_locked: false,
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
    pub lod_quality: LodQuality,
}

impl Default for ViewConfig {
    fn default() -> Self {
        Self {
            radius_chunks: 8,
            lod_max: world::MAX_LOD_LEVEL,
            lod_quality: LodQuality::Medium,
        }
    }
}

impl ViewConfig {
    pub fn l0_radius_meters(self) -> f32 {
        self.radius_chunks as f32 * CHUNK_SIZE_METERS
    }

    pub fn effective_radius_meters(self) -> f32 {
        self.l0_radius_meters() * (1_u32 << self.lod_max) as f32
    }

    pub fn radius_for_lod(self, lod_max: u8) -> f32 {
        self.l0_radius_meters() * (1_u32 << lod_max) as f32
    }

    pub fn fog_bounds(self) -> (f32, f32) {
        let radius_m = self.effective_radius_meters();
        if self.lod_max == 0 {
            (radius_m * 0.68, radius_m * 1.02)
        } else {
            (radius_m * 0.58, radius_m * 0.98)
        }
    }

    pub fn far_clip(self) -> f32 {
        (self.effective_radius_meters() * 2.5).max(2600.0)
    }

    pub fn window_title(self) -> String {
        let lod_tag = if self.lod_max == 0 {
            "L0".to_owned()
        } else {
            format!("L0-L{}", self.lod_max)
        };
        format!(
            "Verdantor ({:.0}m, {lod_tag})",
            self.effective_radius_meters()
        )
    }
}

pub struct CameraPlugin;

impl Plugin for CameraPlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            Update,
            (
                ClientStep::Menu,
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
        .add_systems(
            Update,
            (
                control_look.in_set(ClientStep::Look),
                sync_view_config_changes
                    .run_if(resource_changed::<ViewConfig>)
                    .after(ClientStep::Menu)
                    .before(ClientStep::Stream),
            ),
        );
    }
}

fn setup_camera(
    mut commands: Commands,
    state: Res<CameraState>,
    view_config: Res<ViewConfig>,
    mut cursor: Query<&mut CursorOptions, With<PrimaryWindow>>,
) {
    let rotation = Quat::from_euler(EulerRot::YXZ, state.yaw, state.pitch, 0.0);
    let (fog_start, fog_end) = view_config.fog_bounds();

    let local_pos = state.local_from_world(state.initial_pos);
    commands.spawn((
        FlyCamera,
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: std::f32::consts::FRAC_PI_4,
            near: 0.25,
            far: view_config.far_clip(),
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

fn sync_view_config_changes(
    view_config: Res<ViewConfig>,
    mut prev: Local<Option<(i64, u8)>>,
    mut camera: Query<(&mut DistanceFog, &mut Projection), With<FlyCamera>>,
    mut primary: Query<&mut Window, With<PrimaryWindow>>,
) {
    let key = (view_config.radius_chunks, view_config.lod_max);
    if *prev == Some(key) {
        return;
    }
    let is_initial = prev.is_none();
    *prev = Some(key);
    if is_initial {
        return;
    }

    let (fog_start, fog_end) = view_config.fog_bounds();
    let far = view_config.far_clip();
    if let Ok((mut fog, mut proj)) = camera.single_mut() {
        fog.falloff = FogFalloff::Linear {
            start: fog_start,
            end: fog_end,
        };
        if let Projection::Perspective(perspective) = &mut *proj {
            perspective.far = far;
        }
    }
    if let Ok(mut window) = primary.single_mut() {
        window.title = view_config.window_title();
    }
}

fn control_look(
    motion: Res<AccumulatedMouseMotion>,
    menu: Option<Res<PauseMenuState>>,
    mut state: ResMut<CameraState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    primary: Query<&Window, With<PrimaryWindow>>,
) {
    let playing = menu.as_deref().is_none_or(PauseMenuState::is_playing);
    let window_focused = primary.single().is_ok_and(|w| w.focused);
    if !state.interactive
        || !playing
        || !window_focused
        || !state.cursor_locked
        || state.just_locked_this_frame
    {
        return;
    }

    if motion.delta != Vec2::ZERO {
        state.yaw -= motion.delta.x * state.look_sensitivity;
        state.pitch = (state.pitch - motion.delta.y * state.look_sensitivity).clamp(-1.54, 1.54);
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

pub(crate) fn apply_cursor_lock(options: &mut CursorOptions, locked: bool) {
    let (target_grab, target_visible) = if locked {
        (CursorGrabMode::Locked, false)
    } else {
        (CursorGrabMode::None, true)
    };
    if options.grab_mode != target_grab {
        options.grab_mode = target_grab;
    }
    if options.visible != target_visible {
        options.visible = target_visible;
    }
}
