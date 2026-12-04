use bevy::{
    core_pipeline::tonemapping::Tonemapping, ecs::system::SystemParam,
    input::mouse::AccumulatedMouseMotion, prelude::*,
};
use space::{CELL_EDGE_METERS, ChunkKey, Frame, LocalVoxel, SpaceError, SpaceId, WorldPos};

use player_controls::Action;

use crate::controls::Controls;

/// 相机 Transform 的解释参考系，与跨任务的 Chunk 世界身份分开。
#[derive(Resource)]
pub(crate) struct CameraFrame(pub Frame);

#[derive(Component)]
pub(crate) struct FlyCamera;

pub(crate) fn install(app: &mut App) {
    let (frame, _) = world_start(spawn_in(app.world()));
    app.insert_resource(frame);
    app.add_systems(Startup, setup);
    app.add_systems(
        Update,
        navigate.in_set(crate::runtime::ClientWork::Navigate),
    );
}

fn initial_frame() -> CameraFrame {
    CameraFrame(Frame::from(ChunkKey::containing(WorldPos::new(
        SpaceId(1),
        [0; 3],
    ))))
}

fn initial_pose() -> Transform {
    Transform::from_xyz(12.0, 18.0, 26.0).looking_at(Vec3::ZERO, Vec3::Y)
}

fn spawn_in(world: &World) -> Option<character::Pose> {
    world
        .get_resource::<crate::runtime::ClientRuntime>()
        .and_then(crate::runtime::ClientRuntime::walking_spawn)
}

fn world_start(spawn: Option<character::Pose>) -> (CameraFrame, Transform) {
    match spawn {
        Some(spawn) => (
            CameraFrame(spawn.frame()),
            Transform::from_translation(crate::walk::eye(spawn)),
        ),
        None => (initial_frame(), initial_pose()),
    }
}

pub(crate) fn reset_for_new_world(world: &mut World) {
    let (frame, start) = world_start(spawn_in(world));
    *world.resource_mut::<CameraFrame>() = frame;
    for mut pose in world
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .iter_mut(world)
    {
        *pose = start;
    }
    if let Some(mut motion) = world.get_resource_mut::<AccumulatedMouseMotion>() {
        motion.delta = Vec2::ZERO;
    }
}

fn setup(mut commands: Commands<'_, '_>, runtime: Option<Res<'_, crate::runtime::ClientRuntime>>) {
    let (_, pose) = world_start(runtime.and_then(|runtime| runtime.walking_spawn()));
    commands.spawn((
        FlyCamera,
        devtools::PrimaryGameCamera,
        Camera3d::default(),
        Tonemapping::AcesFitted,
        pose,
    ));
}

#[derive(SystemParam)]
struct NavigationInput<'w> {
    controls: Res<'w, Controls>,
    keys: Res<'w, ButtonInput<KeyCode>>,
    motion: Res<'w, AccumulatedMouseMotion>,
    policy: Res<'w, crate::input::GameInputPolicy>,
}

fn navigate(
    input: NavigationInput<'_>,
    time: Res<'_, Time>,
    mut camera: Single<'_, '_, &mut Transform, With<FlyCamera>>,
    mut frame: ResMut<'_, CameraFrame>,
    runtime: Res<'_, crate::runtime::ClientRuntime>,
    session: Res<'_, replica::ClientSession>,
) {
    let runtime = runtime.into_inner();
    if runtime.smoke_active() || session.into_inner().movement_switch_pending() {
        return;
    }
    let NavigationInput {
        controls,
        keys,
        motion,
        policy,
    } = input;
    let policy = policy.into_inner();
    let keys = keys.into_inner();
    let bindings = &controls.into_inner().0;
    let motion = motion.into_inner();
    let time = time.into_inner();
    if policy.look && motion.delta != Vec2::ZERO {
        let (yaw, pitch, _) = camera.rotation.to_euler(EulerRot::YXZ);
        camera.rotation = Quat::from_euler(
            EulerRot::YXZ,
            yaw - motion.delta.x * 0.003,
            (pitch - motion.delta.y * 0.003).clamp(-1.55, 1.55),
            0.0,
        );
    }
    if !policy.movement || runtime.walking_spawn().is_some() {
        return;
    }
    let mut direction = Vec3::ZERO;
    for (action, vector) in [
        (Action::Forward, *camera.forward()),
        (Action::Backward, -*camera.forward()),
        (Action::StrafeRight, *camera.right()),
        (Action::StrafeLeft, -*camera.right()),
        (Action::Ascend, Vec3::Y),
        (Action::Descend, Vec3::NEG_Y),
    ] {
        if bindings.any_key(action, |key| keys.pressed(key)) {
            direction += vector;
        }
    }
    let speed = if bindings.any_key(Action::Boost, |key| keys.pressed(key)) {
        48.0
    } else {
        12.0
    };
    let next =
        camera.translation + direction.normalize_or_zero() * speed * time.delta_secs().min(0.1);
    match rebase(frame.0, next) {
        Ok((new_frame, translation)) => {
            frame.0 = new_frame;
            camera.translation = translation;
        }
        Err(error) => warn!("相机移动越过可寻址世界，保留原位置：{error}"),
    }
}

pub(crate) fn world_chunk(frame: Frame, translation: Vec3) -> Result<ChunkKey, SpaceError> {
    let cells = (translation.as_dvec3() / CELL_EDGE_METERS).floor();
    if !cells.is_finite()
        || cells.min_element() < f64::from(i32::MIN)
        || cells.max_element() > f64::from(i32::MAX)
    {
        return Err(SpaceError::LocalOutOfRange);
    }
    let pos = frame.to_world_voxel(LocalVoxel(cells.as_ivec3().to_array()))?;
    Ok(ChunkKey::containing(pos))
}

pub(crate) fn rebase(frame: Frame, translation: Vec3) -> Result<(Frame, Vec3), SpaceError> {
    let key = world_chunk(frame, translation)?;
    if translation.abs().max_element() <= 1000.0 {
        return Ok((frame, translation));
    }
    let offset = render::chunk_translation(frame, key)?;
    Ok((Frame::from(key), translation - offset))
}

#[cfg(test)]
mod tests {
    use super::*;

    // 当前透视投影覆盖 128m，阴影视距不能替代相机投影视距。
    #[test]
    fn default_camera_projection_covers_128_meters() {
        use bevy::ecs::system::RunSystemOnce;

        let mut world = World::new();
        world.run_system_once(setup).unwrap();
        let mut cameras = world.query_filtered::<&Projection, With<FlyCamera>>();
        let Projection::Perspective(projection) = cameras.single(&world).unwrap() else {
            panic!("正式相机不是预期的透视投影");
        };
        assert!(projection.near > 0.0 && projection.near < 128.0);
        assert!(projection.far >= 128.0);
        assert_eq!(
            projection.fov.to_bits(),
            std::f32::consts::FRAC_PI_4.to_bits()
        );
    }

    // 负方向半格附近的坐标按向下取整确定世界区域。
    #[test]
    fn negative_offsets_use_floor_for_world_chunks() {
        let frame = Frame::new(WorldPos::new(SpaceId(1), [0; 3])).unwrap();
        assert_eq!(
            world_chunk(frame, Vec3::splat(-0.01)).unwrap().coords(),
            [-1; 3]
        );
    }

    // 极远坐标换锚点后保持所属区域和局部小数。
    #[test]
    fn rebasing_extreme_coordinates_preserves_chunk_and_fraction() {
        for coordinate in [i64::MIN + 4096, i64::MAX - 4096] {
            let frame = Frame::from(ChunkKey::containing(WorldPos::new(
                SpaceId(1),
                [coordinate; 3],
            )));
            let position = Vec3::new(1008.25, 0.0, 0.0);
            let before = world_chunk(frame, position).unwrap();
            let (after, local) = rebase(frame, position).unwrap();
            assert_ne!(frame, after);
            assert_eq!(world_chunk(after, local).unwrap(), before);
            assert_eq!(local.x.to_bits(), 0.25_f32.to_bits());
        }
    }

    // 非有限偏移与越出世界范围的位置返回明确错误。
    #[test]
    fn invalid_or_out_of_world_offsets_are_rejected() {
        let frame = Frame::from(ChunkKey::containing(WorldPos::new(
            SpaceId(1),
            [i64::MIN; 3],
        )));
        assert!(world_chunk(frame, Vec3::splat(f32::NAN)).is_err());
        assert_eq!(
            world_chunk(frame, Vec3::new(-0.1, 0.0, 0.0)),
            Err(SpaceError::CoordinateOverflow)
        );
    }
}
