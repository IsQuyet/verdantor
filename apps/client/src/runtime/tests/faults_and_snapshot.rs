use std::{sync::Arc, time::Instant};

use bevy::prelude::*;
use net::{InterestApproval, ServerTransport};
use replica::{ClientSession, ClientSet, ConnectionStatus, ViewChangeScope};

use crate::{
    camera::{CameraFrame, FlyCamera},
    error::{DemandError, RecoveryError},
    smoke::SmokeRun,
};

use super::{
    super::{
        demand::{PendingView, demand},
        schedule::monitor,
        state::{ClientRuntime, GROUP},
    },
    fixtures::{
        confirmed_demand_state, demand_app, demand_state, demand_state_for_session,
        receive_interest_request, run_demand,
    },
};

// 外部旧版错误批准可由replica接纳，但客户端先按本地目标限额拒绝，保留已有交接义务。
#[test]
fn oversized_old_approval_is_rejected_before_display_allocation() {
    let (mut app, mut server, frame) = demand_app(128);
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    app.update();
    let (subscription, request1) = receive_interest_request(&mut server);

    let moved = Vec3::new(16.0, 0.0, 0.0);
    run_demand(&mut app, frame, moved).unwrap();
    app.update();
    let (updated_subscription, request2) = receive_interest_request(&mut server);
    assert_eq!(updated_subscription, subscription);
    assert_eq!(request1.version().get().get(), 1);
    assert_eq!(request2.version().get().get(), 2);

    let malformed_request = net::InterestRequest::new(
        request1.version(),
        request1.center(),
        u32::MAX,
        request1.required_input_halo(),
        request1.retention_extra(),
        request1.priority(),
        request1.capacity(),
    );
    let approval = InterestApproval::from_request(
        subscription,
        malformed_request,
        u32::MAX,
        malformed_request.retention_extra(),
    )
    .unwrap();
    server
        .try_send_control(net::ServerControl::InterestResult(Box::new(
            net::InterestResponse::new(
                subscription,
                malformed_request,
                net::InterestOutcome::Accepted,
                Some(approval),
            )
            .unwrap(),
        )))
        .unwrap();
    app.update();
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(GROUP),
        Some(approval)
    );

    let view = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GROUP)
            .unwrap()
            .confirmed(),
    );
    app.world_mut()
        .resource_mut::<ClientRuntime>()
        .world
        .pending_view = Some(PendingView {
        view: replica::PresentationView::from_confirmed(Arc::clone(&view)),
        scope: ViewChangeScope::Reset,
    });

    let error = run_demand(&mut app, frame, moved).unwrap_err();
    assert!(matches!(
        error,
        DemandError::TargetRangeExceedsLimit { limit: 27 }
    ));
    assert_eq!(
        error.to_string(),
        "显示批准范围超过客户端工作区上限：最多 27 个目标"
    );
    assert!(std::error::Error::source(&error).is_none());
    let runtime = app.world().resource::<ClientRuntime>();
    assert!(runtime.world.applied_approval.is_none());
    let pending = runtime.world.pending_view.as_ref().unwrap();
    assert!(Arc::ptr_eq(pending.view.confirmed(), &view));
    assert!(matches!(pending.scope, ViewChangeScope::Reset));
    assert_eq!(runtime.display().unwrap().stats().targets, 0);
}

// 接收阶段刚发现断开时，正式采用与需求系统都跳过该连接，不产生需求故障。
#[test]
fn disconnection_observed_during_receive_skips_adoption_and_demand() {
    let (mut app, server, frame) = demand_app(128);
    app.insert_resource(CameraFrame(frame));
    app.world_mut().spawn((FlyCamera, Transform::default()));
    app.add_systems(
        Update,
        demand.after(ClientSet::Adopt).before(ClientSet::Send),
    );
    drop(server);
    app.update();
    assert_eq!(
        app.world().resource::<ClientSession>().status(),
        ConnectionStatus::Disconnected
    );
    let runtime = app.world().resource::<ClientRuntime>();
    assert!(runtime.fault.is_none());
    assert!(runtime.world.last_center.is_none());
    assert!(runtime.world.pending_view.is_none());
}

// 完整 UUID 以文本进入 JSON，当前会话与仍显示的旧投影身份保持独立。
#[test]
fn flow_snapshot_preserves_full_session_and_projection_identities_in_json() {
    let (mut app, mut runtime, _server, frame, _) = confirmed_demand_state();
    let previous = app.world().resource::<ClientSession>().id();
    let identity = net::SessionId::new(uuid::Uuid::from_u128(u128::MAX));
    let (next, _unused, _next_server) = demand_state_for_session(128, identity);
    *app.world_mut().resource_mut::<ClientSession>() = next;
    runtime.world.last_center = None;
    runtime.world.pending_view = None;
    app.insert_resource(runtime);
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    let session = app.world().resource::<ClientSession>();
    let snapshot = app
        .world()
        .resource::<ClientRuntime>()
        .flow_snapshot(session, None)
        .unwrap();
    assert_eq!(snapshot.current_session, identity.uuid().to_string());
    assert_eq!(
        snapshot.applied_projection_session,
        Some(previous.uuid().to_string())
    );
    assert_eq!(snapshot.requested_subscription, Some(1));
    assert_eq!(snapshot.adopted_subscription, None);
    let json = serde_json::to_value(snapshot).unwrap();
    assert_eq!(
        json["current_session"],
        "ffffffff-ffff-ffff-ffff-ffffffffffff"
    );
    assert_eq!(
        json["applied_projection_session"],
        previous.uuid().to_string()
    );
    assert!(json["current_session"].is_string());
    assert!(json["adopted_subscription"].is_null());
}

// 尚未投影时保留缺失身份，失败或退出阶段按真实终态呈现。
#[test]
fn flow_snapshot_distinguishes_absent_projection_and_terminal_states() {
    use devtools::RecoveryStage;

    let (session, mut runtime, _server) = demand_state(128);
    let initial = runtime.flow_snapshot(&session, None).unwrap();
    assert!(initial.applied_projection_session.is_none());
    assert_eq!(initial.recovery_stage, RecoveryStage::Online);
    assert_eq!(
        runtime.recovery_stage(ConnectionStatus::Failed(
            replica::ClientFault::CacheProtocol
        )),
        RecoveryStage::Ended
    );
    runtime.fail("显示域终止".to_owned());
    let ended = runtime.flow_snapshot(&session, None).unwrap();
    assert_eq!(ended.recovery_stage, RecoveryStage::Ended);
    let json = serde_json::to_value(ended).unwrap();
    assert_eq!(json["recovery_stage"], "Ended");
    assert!(json["applied_projection_session"].is_null());
}

// Receive 的真实协议故障保持 Failed，应用报出具体同步故障且不尝试换会话。
#[test]
fn a_receive_protocol_failure_ends_the_application_without_replacing_the_session() {
    let (mut app, mut server, _frame) = demand_app(128);
    let original = app.world().resource::<ClientSession>().id();
    app.init_resource::<crate::controls::Controls>();
    app.init_resource::<crate::input::GameInputPolicy>();
    app.init_resource::<ButtonInput<KeyCode>>();
    app.add_systems(Update, monitor.after(ClientSet::Send));
    server
        .try_send_control(net::ServerControl::CacheReady { accepted: false })
        .unwrap();
    app.update();
    let session = app.world().resource::<ClientSession>();
    assert_eq!(session.id(), original);
    assert_eq!(
        session.status(),
        ConnectionStatus::Failed(replica::ClientFault::CacheProtocol)
    );
    let runtime = app.world().resource::<ClientRuntime>();
    assert!(runtime.fault.as_ref().unwrap().contains("CacheProtocol"));
    assert!(runtime.world.connection.is_none());
    assert!(app.should_exit().is_some_and(|exit| exit.is_error()));
}

// 冒烟只接受单次连续会话，检测断开时先报错且不打开恢复回合。
#[test]
fn smoke_interruption_is_reported_before_starting_recovery() {
    let (mut session, mut runtime, _server) = demand_state(128);
    runtime.smoke = Some(SmokeRun::new(
        crate::config::SmokeScenario::Stationary,
        std::num::NonZeroU32::MIN,
        terrain_display::NaturalView::default(),
    ));
    session.disconnect();
    assert!(matches!(
        runtime.observe_connection(session.status(), Instant::now()),
        Err(RecoveryError::SmokeInterrupted)
    ));
    assert!(runtime.world.connection.is_none());
}
