//! 客户端交互阶段调度集合、鼠标锁定、第一人称视角控制与窗口标题同步模块。

use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow};
use renderer::camera::{CameraPipelineSync, CameraState, FlyCamera, RenderSyncStep, ViewConfig};
use renderer::day_night::{DayNightStep, HandheldLightStep};

pub(crate) const DEFAULT_LOOK_SENSITIVITY: f32 = 0.0025;

/// 客户端每帧主更新阶段顺序集合。
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum ClientStep {
    Menu,
    Look,
    Move,
    Rebase,
    Stream,
    Edit,
    Hud,
}

/// 客户端相机交互插件：装配 `ClientStep` 阶段顺序并桥接纯渲染调度集合。
pub(crate) struct ClientCameraPlugin;

impl Plugin for ClientCameraPlugin {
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
        .configure_sets(
            Update,
            (
                CameraPipelineSync
                    .after(ClientStep::Menu)
                    .before(ClientStep::Look),
                RenderSyncStep::Rebase.in_set(ClientStep::Rebase),
                RenderSyncStep::Stream.in_set(ClientStep::Stream),
                DayNightStep.after(ClientStep::Menu),
                HandheldLightStep.after(ClientStep::Edit),
            ),
        )
        .add_systems(Startup, sync_initial_cursor_lock)
        .add_systems(
            Update,
            (
                sync_window_title
                    .run_if(resource_changed::<ViewConfig>)
                    .after(ClientStep::Menu)
                    .before(CameraPipelineSync),
                control_look.in_set(ClientStep::Look),
            ),
        );
    }
}

fn sync_initial_cursor_lock(
    state: Res<CameraState>,
    mut cursor: Query<&mut CursorOptions, With<PrimaryWindow>>,
) {
    if let Ok(mut options) = cursor.single_mut() {
        apply_cursor_lock(&mut options, state.cursor_locked);
    }
}

fn sync_window_title(
    view_config: Res<ViewConfig>,
    mut prev: Local<Option<(i64, u8)>>,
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

    if let Ok(mut window) = primary.single_mut() {
        window.title = view_config.window_title();
    }
}

fn control_look(
    motion: Res<AccumulatedMouseMotion>,
    mut state: ResMut<CameraState>,
    mut camera: Single<&mut Transform, With<FlyCamera>>,
    primary: Query<&Window, With<PrimaryWindow>>,
) {
    let window_focused = primary.single().is_ok_and(|w| w.focused);
    if !state.interactive || !window_focused || !state.cursor_locked || state.just_locked_this_frame
    {
        return;
    }

    if motion.delta != Vec2::ZERO {
        state.yaw -= motion.delta.x * state.look_sensitivity;
        state.pitch = (state.pitch - motion.delta.y * state.look_sensitivity).clamp(-1.54, 1.54);
        camera.rotation = Quat::from_euler(EulerRot::YXZ, state.yaw, state.pitch, 0.0);
    }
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
