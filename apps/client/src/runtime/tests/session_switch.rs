use std::sync::Arc;

use bevy::prelude::*;
use net::ServerTransport;
use replica::{ClientSession, ClientSet, ViewChangeScope};
use space::{ChunkKey, SpaceId};

use crate::camera::{CameraFrame, FlyCamera};

use super::{
    super::{
        demand::{apply_approved_targets, approved_range, demand, update_targets},
        pipeline::adopt,
        state::{ClientRuntime, GROUP},
    },
    fixtures::{
        accept_interest, confirmed_demand_state, demand_state, demand_state_for_session,
        receive_interest_request, receive_limits, run_demand,
    },
};

// 显示所有者暂缺时保留确认视图交接义务，新变化以最新视图 Reset 交付。
#[test]
fn absent_display_and_new_adoption_preserve_latest_reset_obligation() {
    use net::{BatchChange, BatchId, BatchManifest, ServerControl, ServerTransport};
    use std::num::NonZeroU64;

    let (mut session, mut runtime, mut server) = demand_state(128);
    let display = runtime.world.display.take();
    let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let frame = space::Frame::from(center);
    update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
    assert!(runtime.world.pending_view.is_some());
    let mut app = App::new();
    replica::install_client(&mut app, session).unwrap();
    app.insert_resource(runtime);
    app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
    app.update();

    let (subscription, request) = receive_interest_request(&mut server);
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GROUP)
            .unwrap()
            .confirmed(),
    );
    let at = world_state::CommitPoint::baseline(
        app.world()
            .resource::<ClientSession>()
            .replica(GROUP)
            .unwrap()
            .run_id(),
    );
    let approval = accept_interest(
        &mut app,
        &mut server,
        frame,
        Vec3::ZERO,
        subscription,
        request,
        request.display_radius(),
    );
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::Manifest(
            BatchManifest::new(batch, BatchChange::Snapshot { at }, approval, Vec::new()).unwrap(),
        ))
        .unwrap();
    app.update();

    let runtime = app.world().resource::<ClientRuntime>();
    let pending = runtime.world.pending_view.as_ref().unwrap();
    assert!(matches!(pending.scope, ViewChangeScope::Reset));
    assert_eq!(pending.view.confirmed().at(), Some(at));
    assert!(!Arc::ptr_eq(pending.view.confirmed(), &old));
    assert!(Arc::ptr_eq(
        pending.view.confirmed(),
        app.world()
            .resource::<ClientSession>()
            .replica(GROUP)
            .unwrap()
            .confirmed()
    ));
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(GROUP),
        Some(approval)
    );
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        net::ClientControl::Installed { batch: installed, .. } if installed == batch
    ));

    let moved = Vec3::new(16.0, 0.0, 0.0);
    let next_center = crate::camera::world_chunk(frame, moved).unwrap();
    {
        let mut runtime = app.world_mut().resource_mut::<ClientRuntime>();
        runtime.world.display = display;
    }
    run_demand(&mut app, frame, moved).unwrap();
    let runtime = app.world().resource::<ClientRuntime>();
    assert!(runtime.world.pending_view.is_none());
    assert_eq!(runtime.world.last_center, Some(next_center));
    assert_eq!(runtime.world.applied_approval, Some(approval));
}

// 正式需求系统在审计退役时暂缓且继续发送，回到原中心仍保留新生命周期重试。
#[test]
fn demand_retries_audit_retirement_after_returning_to_the_old_center() {
    use net::{
        AuditEnd, AuditId, AuditOutcome, AuditStop, ClientControl, ServerControl, ServerTransport,
    };
    use std::num::NonZeroU64;

    let (mut app, runtime, mut server, frame, boundary) = confirmed_demand_state();
    let subscription = boundary.batch().subscription();
    let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let round = AuditId::new(subscription, NonZeroU64::MIN);
    app.insert_resource(runtime);
    server
        .try_send_control(ServerControl::AuditBegin { round, boundary })
        .unwrap();
    app.update();
    server.try_receive(receive_limits()).unwrap();
    app.world_mut()
        .resource_mut::<ClientSession>()
        .cancel(GROUP);
    app.insert_resource(CameraFrame(frame));
    let camera = app
        .world_mut()
        .spawn((
            FlyCamera,
            Transform::from_translation(Vec3::new(32.0, 0.0, 0.0)),
        ))
        .id();
    app.add_systems(
        Update,
        demand.after(ClientSet::Adopt).before(ClientSet::Send),
    );
    app.update();
    assert!(app.world().resource::<ClientRuntime>().fault.is_none());
    assert!(
        app.world()
            .resource::<ClientRuntime>()
            .world
            .interest_retry_pending
    );
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::AuditEnded {
            round,
            end: AuditEnd::Stopped(AuditStop::Cancelled)
        }
    );
    app.world_mut()
        .get_mut::<Transform>(camera)
        .unwrap()
        .translation = Vec3::ZERO;
    app.update();
    assert_eq!(
        app.world().resource::<ClientRuntime>().world.last_center,
        Some(center)
    );
    assert!(
        app.world()
            .resource::<ClientRuntime>()
            .world
            .interest_retry_pending
    );
    server
        .try_send_control(ServerControl::AuditClosed {
            round,
            outcome: AuditOutcome::Aborted(AuditStop::Cancelled),
        })
        .unwrap();
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Cancel(subscription)
    );
    app.update();
    let ClientControl::Subscribe {
        subscription: next, ..
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("重试的新订阅");
    };
    assert_ne!(next, subscription);
    let runtime = app.world().resource::<ClientRuntime>();
    assert!(!runtime.world.interest_retry_pending);
    assert!(runtime.fault.is_none());
}

// 新会话先获批准且范围相同或变化时，都保留旧投影至新确认采用，并释放旧视图。
#[test]
fn a_new_session_waits_for_adoption_before_rebinding_the_old_projection() {
    use net::{BatchChange, BatchId, BatchManifest, ServerControl};
    use std::num::NonZeroU64;

    for translation in [Vec3::ZERO, Vec3::new(16.0, 0.0, 0.0)] {
        let (mut app, mut runtime, _old_server, frame, boundary) = confirmed_demand_state();
        let old_approval = runtime.world.applied_approval.unwrap();
        let old_view = Arc::downgrade(
            app.world()
                .resource::<ClientSession>()
                .replica(GROUP)
                .unwrap()
                .confirmed(),
        );
        let identity = net::SessionId::new(uuid::Uuid::from_u128(3));
        let (next, _unused, mut server) = demand_state_for_session(128, identity);
        *app.world_mut().resource_mut::<ClientSession>() = next;
        runtime.world.last_center = None;
        runtime.world.pending_view = None;
        app.insert_resource(runtime);
        run_demand(&mut app, frame, translation).unwrap();
        assert_eq!(
            app.world()
                .resource::<ClientRuntime>()
                .world
                .applied_approval,
            Some(old_approval)
        );
        assert!(old_view.upgrade().is_some());
        app.update();
        let (subscription, request) = receive_interest_request(&mut server);
        assert_eq!(subscription.session(), identity);
        let radius = if translation == Vec3::ZERO {
            request.display_radius()
        } else {
            0
        };
        let approval = accept_interest(
            &mut app,
            &mut server,
            frame,
            translation,
            subscription,
            request,
            radius,
        );
        let runtime = app.world().resource::<ClientRuntime>();
        assert_eq!(runtime.world.applied_approval, Some(old_approval));
        assert_eq!(runtime.display().unwrap().stats().targets, 27);
        assert!(
            runtime
                .world
                .pending_view
                .as_ref()
                .unwrap()
                .view
                .confirmed()
                .at()
                .is_none()
        );
        assert!(old_view.upgrade().is_some());

        let batch = BatchId::new(subscription, NonZeroU64::MIN);
        server
            .try_send_control(ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at: boundary.at() },
                    approval,
                    Vec::new(),
                )
                .unwrap(),
            ))
            .unwrap();
        app.update();
        run_demand(&mut app, frame, translation).unwrap();
        let runtime = app.world().resource::<ClientRuntime>();
        assert_eq!(runtime.world.applied_approval, Some(approval));
        assert!(runtime.world.pending_view.is_none());
        assert_eq!(
            runtime.display().unwrap().stats().targets,
            approved_range(approval).keys().count()
        );
        assert!(old_view.upgrade().is_none());
    }
}

// 同一会话重同步失去批准时继续清除显示组，新会话屏障不影响这条既有语义。
#[test]
fn losing_approval_in_the_same_session_still_removes_the_display_group() {
    let (mut app, runtime, _server, _frame, _) = confirmed_demand_state();
    let identity = app.world().resource::<ClientSession>().id();
    app.insert_resource(runtime);
    app.world_mut()
        .resource_mut::<ClientSession>()
        .cancel(GROUP);
    // 显式取消已退役的组，发送队列推进后有效批准消失。
    app.update();
    let mut state = bevy::ecs::system::SystemState::<(
        ResMut<'_, ClientSession>,
        ResMut<'_, ClientRuntime>,
    )>::new(app.world_mut());
    let (mut session, mut runtime) = state.get_mut(app.world_mut()).unwrap();
    assert_eq!(session.id(), identity);
    assert!(session.interest_approval(GROUP).is_none());
    apply_approved_targets(&mut session, &mut runtime).unwrap();
    assert!(runtime.world.applied_approval.is_none());
    assert_eq!(runtime.display().unwrap().stats().targets, 0);
}
