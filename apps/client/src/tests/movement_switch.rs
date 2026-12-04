//! 同一持久世界中，通过游戏菜单往返行走和自由飞行。

use bevy::{
    input::{InputPlugin, keyboard::Key},
    prelude::*,
};
use net::{MotionRejection, MovementSwitch};
use query::PickedContent;
use replica::ClientSession;
use space::{CELL_EDGE_METERS, ChunkKey, Frame, SpaceId};
use terrain_display::NaturalView;
use voxel::BlockId;

use crate::{
    application::finish_shutdown,
    camera::{CameraFrame, FlyCamera},
    play_shell::{self, MenuIntent, MovementSwitchStatus, Overlay, Panel},
    retirement::RetirementWorker,
    runtime::ClientRuntime,
    startup::start,
    world_owner::WorldOwner,
    world_switch::{self, WorldScene},
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    input_events::{press_left, tap},
    lifecycle_support::{await_position, lifecycle_options},
    smooth_edit::{advance_until, camera, presentation},
    walking_saved::{BACKSTOP, aim, cell, edit_applied, pick, pos, prepare_save, settled_spawn},
};

pub(super) fn fixture_camera(app: &mut App) {
    let point = pos([-6, 22, 8]);
    let frame = Frame::from(ChunkKey::containing(point));
    app.world_mut().resource_mut::<CameraFrame>().0 = frame;
    let local = frame
        .to_local_voxel(point)
        .unwrap()
        .0
        .map(|axis| f64::from(axis) + 0.5);
    let mut cameras = app.world_mut().query_filtered::<Entity, With<FlyCamera>>();
    let camera = cameras.single(app.world()).unwrap();
    app.world_mut().entity_mut(camera).insert((
        Camera::default(),
        devtools::PrimaryGameCamera,
        Transform::from_translation(
            (bevy::math::DVec3::from_array(local) * CELL_EDGE_METERS).as_vec3(),
        ),
    ));
}

pub(super) fn menu_intent(app: &mut App, intent: MenuIntent) {
    app.world_mut().write_message(intent);
    app.update();
}

fn assert_outside_landing_leaves_flight(app: &mut App, view_before: Transform) {
    let (eye, _) = crate::edit_pick::sight(&view_before);
    let outside = Frame::from(ChunkKey::new(SpaceId(1), [300, 0, 0]).unwrap());
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request_movement_switch(MovementSwitch::WalkNear {
            frame: outside,
            eye,
        })
        .unwrap();
    let rejected = advance_until(app, "超出批准地形的落脚拒绝", |world| {
        world.resource::<ClientRuntime>().movement_rejection()
    });
    assert_eq!(rejected, MotionRejection::OutsideInterest);
    assert!(
        app.world()
            .resource::<ClientRuntime>()
            .walking_spawn()
            .is_none()
    );
    assert_eq!(camera(app), view_before);
}

// 默认飞行可在当前世界落脚；往返只交接运动与视线，同一存档的编辑与水位继续有效。
#[test]
fn mode_switch_preserves_camera_and_a_saved_edit_in_the_same_session() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let mut options = lifecycle_options(NaturalView::default());
    options.world = Some(dir.path().to_path_buf());
    let (_, stone) = prepare_save(dir.path(), &options);
    let (factory, integrated) = start(&options).unwrap();
    assert!(integrated.connector.spawn_pose().is_none());
    let mut base = App::new();
    base.add_plugins(InputPlugin).init_resource::<Time>();
    let (mut app, host, completed) = headless_integrated(base, &options, integrated);
    let owner = WorldOwner::new(host, factory, RetirementWorker::start().unwrap());
    world_switch::install(&mut app, owner.clone(), WorldScene::new(&options).unwrap());
    play_shell::install_routing(&mut app);
    fixture_camera(&mut app);
    // 首个确认批可能只有中心层；落脚的权威碰撞几何还需要全部邻块。
    await_position(&mut app, [-1, 0, 0]);
    tap(&mut app, KeyCode::Escape, Key::Escape);
    let overlay = app.world().resource::<Overlay>();
    assert_eq!(overlay.panel, Panel::Menu);
    assert_eq!(overlay.movement_switch, MovementSwitchStatus::Ready(None));
    menu_intent(&mut app, MenuIntent::SwitchMovement);
    advance_until(
        &mut app,
        "宿主采用菜单发出的首次落脚请求",
        |world| {
            let runtime = world.resource::<ClientRuntime>();
            assert_eq!(runtime.movement_rejection(), None);
            runtime.walking_spawn()
        },
    );
    let initial = settled_spawn(&mut app, |_| true);

    menu_intent(&mut app, MenuIntent::Resume);
    aim(&mut app, [-5.5, 21.5, 14.5]);
    pick(&mut app, |hit| {
        hit.target == pos(BACKSTOP) && hit.content == PickedContent::Block(stone)
    });
    press_left(&mut app);
    let saved = edit_applied(&mut app, initial.terrain_at);
    advance_until(&mut app, "编辑已由确认视图采用", |world| {
        let view = presentation(world)?;
        (!view.confirmed().at()?.compare(saved).ok()?.is_lt()).then_some(())
    });
    tap(&mut app, KeyCode::Escape, Key::Escape);
    let session_id = app.world().resource::<ClientSession>().id();
    let view_before = camera(&mut app);
    let frame_before = app.world().resource::<CameraFrame>().0;
    menu_intent(&mut app, MenuIntent::SwitchMovement);
    advance_until(&mut app, "同一会话切换为飞行", |world| {
        let session = world.resource::<ClientSession>();
        (!session.movement_switch_pending()
            && world.resource::<ClientRuntime>().walking_spawn().is_none())
        .then_some(())
    });
    assert_eq!(camera(&mut app), view_before);
    assert_eq!(app.world().resource::<CameraFrame>().0, frame_before);

    assert_outside_landing_leaves_flight(&mut app, view_before);
    menu_intent(&mut app, MenuIntent::SwitchMovement);
    let landed = settled_spawn(&mut app, |sample| sample.tick > initial.tick);
    assert_eq!(camera(&mut app).rotation, view_before.rotation);
    assert_eq!(landed.terrain_at.run(), initial.terrain_at.run());
    let session = app.world().resource::<ClientSession>();
    assert_eq!(session.id(), session_id);
    assert!(session.is_commit_saved(saved));
    assert_eq!(
        cell(&presentation(app.world()).unwrap(), pos(BACKSTOP)).block,
        BlockId(0)
    );
    drop(app);
    finish_shutdown(owner, &completed).unwrap();
}
