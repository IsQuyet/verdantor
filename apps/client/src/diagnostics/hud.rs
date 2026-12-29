use super::DebugViewMode;
use crate::ui::menu::{GameMode, PauseMenuState};
use bevy::prelude::{Color, Gizmos, Local, Query, Res, ResMut, Transform, Vec3, With};
use renderer::camera::{CameraState, FlyCamera};
use renderer::material::TerrainGlobals;
use renderer::mesh_pack::CHUNK_SIZE_METERS;

pub(super) fn sync_debug_view_shader(
    debug_view: Res<DebugViewMode>,
    mut last_applied: Local<Option<f32>>,
    mut terrain_globals: Option<ResMut<TerrainGlobals>>,
) {
    let mode_f32 = debug_view.shader_mode_f32();
    if *last_applied == Some(mode_f32) {
        return;
    }
    let Some(globals) = terrain_globals.as_deref_mut() else {
        return;
    };
    globals.set_debug_mode(mode_f32);
    *last_applied = Some(mode_f32);
}

pub(super) fn draw_chunk_bounds_gizmos(
    debug_view: Res<DebugViewMode>,
    menu: Option<Res<PauseMenuState>>,
    cam_state: Res<CameraState>,
    camera: Query<&Transform, With<FlyCamera>>,
    mut gizmos: Gizmos,
) {
    if *debug_view != DebugViewMode::LodMap {
        return;
    }
    if menu.as_deref().is_some_and(|m| m.mode == GameMode::Title) {
        return;
    }
    let Ok(cam_tf) = camera.single() else {
        return;
    };

    // 仅绘制玩家当前所在的 1 个 L0 区块白色参考线框，避免满屏杂乱悬空框。
    let cur_chunk = cam_state.chunk_coord(cam_tf.translation);
    let cur_origin_m = [
        cur_chunk.x as f32 * CHUNK_SIZE_METERS,
        cur_chunk.y as f32 * CHUNK_SIZE_METERS,
        cur_chunk.z as f32 * CHUNK_SIZE_METERS,
    ];
    let cur_center =
        cam_state.local_from_world(cur_origin_m) + Vec3::splat(CHUNK_SIZE_METERS * 0.5);
    gizmos.cube(
        Transform::from_translation(cur_center).with_scale(Vec3::splat(CHUNK_SIZE_METERS)),
        Color::srgba(0.96, 0.96, 0.98, 0.88),
    );
}
