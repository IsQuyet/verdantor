use std::{sync::PoisonError, time::Duration};

use bevy::{input::keyboard::Key, prelude::*};
use replica::ClientSession;

use crate::{camera::FlyCamera, edit_interaction::EditInteractionState, edit_timing::Stage};

use super::{
    headless::APPLICATION_RUN,
    lifecycle_support::await_position,
    smooth_edit::{
        HoldReceive, advance_until, aim_at_seam, await_reopened, camera, durable_at_host,
        presentation, start_persistent, tap,
    },
};

// F8 时旧会话仍有待收回执；同档重开后复用操作号，仍从新运行的输入独立计时。
#[test]
fn f8_reopen_separates_timing_for_reused_operation_ids() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_persistent(dir.path(), None);
    await_position(&mut app, [0; 3]);
    aim_at_seam(&mut app);
    let start = presentation(app.world()).unwrap().confirmed().at().unwrap();
    let edit_pose = camera(&mut app);
    tap(&mut app, KeyCode::KeyB, Key::Character("b".into()));
    app.world_mut().resource_mut::<HoldReceive>().0 = true;
    tap(&mut app, KeyCode::KeyF, Key::Character("f".into()));
    let saved = advance_until(
        &mut app,
        "旧运行保存但客户端尚未接收回执",
        |world| {
            durable_at_host(world)
                .filter(|saved| saved.compare(start).is_ok_and(std::cmp::Ordering::is_gt))
        },
    );
    let old = app
        .world()
        .resource::<EditInteractionState>()
        .timing_events();
    let input = *old.front().unwrap();
    assert_eq!(input.stage, Stage::Input);
    assert_eq!(input.run, start.run());
    assert!(old.iter().any(|event| event.stage == Stage::Feedback));
    assert!(!old.iter().any(|event| event.stage == Stage::Receipt));

    tap(&mut app, KeyCode::F8, Key::F8);
    tap(&mut app, KeyCode::Enter, Key::Enter);
    advance_until(&mut app, "移除旧会话", |world| {
        (!world.contains_resource::<ClientSession>()).then_some(())
    });
    app.world_mut().resource_mut::<HoldReceive>().0 = false;
    let reopened = await_reopened(&mut app, start.run(), saved);
    let baseline = reopened.confirmed().at().unwrap();
    let new_session = app.world().resource::<ClientSession>().id();
    assert!(
        app.world()
            .resource::<EditInteractionState>()
            .timing_events()
            .is_empty()
    );

    *app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap() = edit_pose;
    advance_until(&mut app, "新运行已重建视线选取", |world| {
        let preview = world.resource::<crate::edit_pick::EditPick>().preview?;
        preview.anchors[1]
    });
    tap(&mut app, KeyCode::KeyF, Key::Character("f".into()));
    let new = app
        .world()
        .resource::<EditInteractionState>()
        .timing_events();
    assert_eq!(
        new.front().map(|event| (event.stage, event.elapsed)),
        Some((Stage::Input, Duration::ZERO))
    );
    let applied = baseline.next().unwrap();
    advance_until(
        &mut app,
        "新运行的回执、采用和耐久时序",
        |world| {
            let events = world.resource::<EditInteractionState>().timing_events();
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event.stage, Stage::Rejected | Stage::NoChange)),
                "{events:?}"
            );
            [Stage::Receipt, Stage::Adoption, Stage::Durable]
                .into_iter()
                .all(|stage| {
                    events
                        .iter()
                        .any(|event| event.stage == stage && event.commit == Some(applied))
                })
                .then_some(())
        },
    );
    let new = app
        .world()
        .resource::<EditInteractionState>()
        .timing_events();
    assert!(new.iter().all(|event| event.run == baseline.run()
        && event.session == new_session
        && event.op == input.op));
}
