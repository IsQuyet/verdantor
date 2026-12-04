//! 菜单改键经客户端输入调度生效，配置和世界存档各自保存。

use std::{sync::PoisonError, time::Duration};

use bevy::{
    input::{InputPlugin, keyboard::Key},
    prelude::*,
};
use player_controls::{Action, Bindings, Trigger};
use query::PickedContent;
use terrain_display::NaturalView;
use voxel::BlockId;

use crate::{
    application::finish_shutdown,
    camera::{self, CameraFrame, FlyCamera},
    control_config::ControlConfig,
    controls::Controls,
    edit_interaction::EditInteractionState,
    input::GameInputPolicy,
    play_shell::{self, ControlIntent, MenuIntent, Overlay, Panel, Slot, Target},
    retirement::RetirementWorker,
    startup::start,
    world_owner::WorldOwner,
    world_switch::{self, WorldScene, WorldSwitch},
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    input_events::{press_left, tap},
    lifecycle_support::{await_position, lifecycle_options},
    movement_switch::{fixture_camera, menu_intent},
    smooth_edit::{advance_until, camera, presentation},
    walking_saved::{BACKSTOP, cell, edit_applied, pick, pos, prepare_save},
};

fn bindings(app: &App) -> &Bindings {
    &app.world().resource::<Controls>().0
}

fn begin_capture(app: &mut App, action: Action) {
    menu_intent(
        app,
        MenuIntent::Control(ControlIntent::Capture(Slot {
            action,
            target: Target::Replace(0),
        })),
    );
    app.update();
}

fn change_key(app: &mut App, action: Action, code: KeyCode, logical: Key) {
    begin_capture(app, action);
    tap(app, code, logical);
    assert_eq!(bindings(app).triggers(action), &[Trigger::Key(code)]);
    app.update();
}

fn assert_settings_isolate_input(app: &mut App) {
    assert_eq!(app.world().resource::<Overlay>().panel, Panel::Settings);
    let start = camera(app);
    tap(app, KeyCode::KeyW, Key::Character("w".into()));
    tap(app, KeyCode::F8, Key::F8);
    press_left(app);
    begin_capture(app, Action::Forward);
    tap(app, KeyCode::Escape, Key::Escape);
    assert_eq!(app.world().resource::<Overlay>().panel, Panel::Settings);
    assert!(!app.world().resource::<GameInputPolicy>().allows_menu_key());
    assert!(app.world().resource::<Messages<AppExit>>().is_empty());
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Active
    ));
    assert_eq!(camera(app), start);
    assert!(
        app.world()
            .resource::<EditInteractionState>()
            .last_applied()
            .is_none()
    );
    app.update();

    // F8 已分配给重开；冲突不会替换前进，也不执行 F8 对应的重开。
    begin_capture(app, Action::Forward);
    tap(app, KeyCode::F8, Key::F8);
    assert_eq!(bindings(app), &Bindings::default());
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Active
    ));
    app.update();
}

fn assert_interactive_rebind(app: &mut App, stone: BlockId) {
    menu_intent(app, MenuIntent::Back);
    // 返回帧交还权限前还要经过完整的释放帧。
    assert!(!app.world().resource::<GameInputPolicy>().allows_menu_key());
    app.update();
    menu_intent(app, MenuIntent::Resume);
    let start = camera(app);
    tap(app, KeyCode::KeyW, Key::Character("w".into()));
    assert_eq!(camera(app), start);
    tap(app, KeyCode::KeyE, Key::Character("e".into()));
    assert_ne!(camera(app), start);

    // 自由飞行从相机眼位构造视线，不依赖只有行走才存在的权威角色姿势。
    let frame = app.world().resource::<CameraFrame>().0;
    let local = frame
        .to_local_voxel(pos(BACKSTOP))
        .unwrap()
        .0
        .map(|axis| f64::from(axis) + 0.5);
    let target = (bevy::math::DVec3::from_array(local) * space::CELL_EDGE_METERS).as_vec3();
    // 从石块上方瞄准，避开夹具为行走碰撞准备的前排墙体。
    let pose =
        Transform::from_translation(target + Vec3::new(0.2, 1.2, 0.0)).looking_at(target, Vec3::Z);
    *app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap() = pose;
    pick(app, |hit| {
        hit.target == pos(BACKSTOP) && hit.content == PickedContent::Block(stone)
    });
    let before = presentation(app.world()).unwrap().confirmed().at().unwrap();
    press_left(app);
    assert!(
        app.world()
            .resource::<EditInteractionState>()
            .timing_events()
            .is_empty()
    );
    tap(app, KeyCode::KeyX, Key::Character("x".into()));
    assert!(
        !app.world()
            .resource::<EditInteractionState>()
            .timing_events()
            .is_empty()
    );
    let saved = edit_applied(app, before);
    advance_until(
        app,
        "新键触发的攻击已持久化并被确认视图采用",
        |world| {
            let view = presentation(world)?;
            (view
                .confirmed()
                .at()?
                .compare(saved)
                .is_ok_and(std::cmp::Ordering::is_ge)
                && cell(&view, pos(BACKSTOP)).block == BlockId(0))
            .then_some(())
        },
    );
}

fn assert_menu_key_respects_workspace(app: &mut App) {
    use devtools::{UiInputCapture, UiInputRouting};

    app.world_mut().resource_mut::<UiInputRouting>().0 = Some(UiInputCapture {
        game_view_visible: true,
        keyboard_captured: true,
        look_allowed: false,
    });
    tap(app, KeyCode::KeyM, Key::Character("m".into()));
    assert_eq!(app.world().resource::<Overlay>().panel, Panel::Closed);
    assert!(app.world().resource::<Messages<AppExit>>().is_empty());
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Active
    ));

    app.world_mut().resource_mut::<UiInputRouting>().0 = None;
    app.update();
    tap(app, KeyCode::KeyM, Key::Character("m".into()));
    assert_eq!(app.world().resource::<Overlay>().panel, Panel::Menu);
}

// 同一持久世界内，设置期间的输入归设置使用；新的飞行和攻击按键实际生效并能重新载入。
#[test]
fn menu_remapping_drives_flight_and_a_saved_edit() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let save = dir.path().join("world");
    let path = dir.path().join("config").join("controls.json");
    let mut options = lifecycle_options(NaturalView::default());
    options.world = Some(save.clone());
    let (_, stone) = prepare_save(&save, &options);
    let (factory, integrated) = start(&options).unwrap();
    let mut base = App::new();
    base.add_plugins(InputPlugin).init_resource::<Time>();
    let (mut app, host, completed) = headless_integrated(base, &options, integrated);
    let owner = WorldOwner::new(host, factory, RetirementWorker::start().unwrap());
    world_switch::install(&mut app, owner.clone(), WorldScene::new(&options).unwrap());
    let camera = app
        .world_mut()
        .query_filtered::<Entity, With<FlyCamera>>()
        .single(app.world())
        .unwrap();
    app.world_mut().despawn(camera);
    camera::install(&mut app);
    let (config, controls) = ControlConfig::open(Some(path.clone()));
    app.insert_resource(config).insert_resource(controls);
    play_shell::install_routing(&mut app);
    app.update();
    fixture_camera(&mut app);
    await_position(&mut app, [-1, 0, 0]);
    app.world_mut()
        .resource_mut::<Time>()
        .advance_by(Duration::from_millis(16));

    tap(&mut app, KeyCode::Escape, Key::Escape);
    menu_intent(&mut app, MenuIntent::Settings);
    assert_settings_isolate_input(&mut app);
    assert!(!path.exists());
    change_key(
        &mut app,
        Action::Forward,
        KeyCode::KeyE,
        Key::Character("e".into()),
    );
    change_key(
        &mut app,
        Action::Attack,
        KeyCode::KeyX,
        Key::Character("x".into()),
    );
    change_key(
        &mut app,
        Action::Menu,
        KeyCode::KeyM,
        Key::Character("m".into()),
    );
    assert_interactive_rebind(&mut app, stone);
    let selected = bindings(&app).clone();

    // 用菜单恢复默认，输入采用与配置文件更新在同一次操作里完成。
    assert_menu_key_respects_workspace(&mut app);
    menu_intent(&mut app, MenuIntent::Settings);
    assert_eq!(ControlConfig::open(Some(path.clone())).1.0, selected);
    menu_intent(&mut app, MenuIntent::Control(ControlIntent::Reset));
    assert_eq!(bindings(&app), &Bindings::default());
    drop(app);
    finish_shutdown(owner, &completed).unwrap();
    assert_eq!(ControlConfig::open(Some(path)).1.0, Bindings::default());
}
