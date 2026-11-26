use std::{
    path::PathBuf,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy::{prelude::*, window::PrimaryWindow};
use host::ServerExitReason;
use render::{NaturalScene, NaturalView};
use replica::{ClientSession, GroupId};

use crate::{
    camera::FlyCamera,
    config::{ContentInput, Options, ViewDistance},
    runtime::ClientRuntime,
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    lifecycle_support::{
        await_client_checkpoint, await_mode, await_position, headless, headless_options,
        scene_groups,
    },
};

// 同一运行中真正换会话，从空确认重建且复用来源未变的全部网格和场景资产。
#[test]
fn reconnecting_on_the_same_host_preserves_unchanged_meshes_and_assets() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse([]).unwrap().unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    options.mesher = NaturalView::RawCubes;
    let (mut app, host, completed) = headless_options(&options);
    await_position(&mut app, [0; 3]);
    await_mode(&mut app, options.mesher);
    let old_session = app.world().resource::<ClientSession>().id();
    let old_view = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    let old_assets = scene_groups(&mut app);
    let before = app
        .world()
        .resource::<ClientRuntime>()
        .diagnostics()
        .unwrap()
        .work_totals();
    let ticks = host.completed_ticks();
    app.world_mut().resource_mut::<ClientSession>().disconnect();
    app.update();
    let next = app.world().resource::<ClientSession>();
    assert_ne!(next.id(), old_session);
    assert_eq!(next.status(), replica::ConnectionStatus::Online);
    assert!(next.replica(GroupId(0)).unwrap().confirmed().at().is_none());
    assert_eq!(
        app.world()
            .resource::<ClientRuntime>()
            .display()
            .unwrap()
            .stats()
            .targets,
        options.view_distance.display_chunks()
    );
    assert!(
        app.world_mut()
            .query_filtered::<&Window, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap()
            .title
            .contains("正在重新连接")
    );
    assert!(app.should_exit().is_none());
    await_position(&mut app, [0; 3]);
    await_mode(&mut app, options.mesher);
    let session = app.world().resource::<ClientSession>();
    let view = session.replica(GroupId(0)).unwrap().confirmed();
    assert_eq!(view.subscription().session(), session.id());
    assert_eq!(view.at().unwrap().run(), old_view.at().unwrap().run());
    assert!(!Arc::ptr_eq(view, &old_view));
    let after = app
        .world()
        .resource::<ClientRuntime>()
        .diagnostics()
        .unwrap()
        .work_totals();
    assert_eq!(after.mesh_submitted, before.mesh_submitted);
    assert_eq!(after.mesh_installed, before.mesh_installed);
    assert_eq!(after.scene_installed, before.scene_installed);
    let current = scene_groups(&mut app);
    assert_eq!(current.len(), old_assets.len());
    for old in &old_assets {
        let same = current.iter().find(|group| group.key == old.key).unwrap();
        assert_eq!(same.entity, old.entity);
        assert_eq!(same.mesh, old.mesh);
        assert_eq!(same.material, old.material);
        assert_eq!(same.influences, old.influences);
    }
    assert!(host.completed_ticks() > ticks);
    assert!(
        !app.world_mut()
            .query_filtered::<&Window, With<PrimaryWindow>>()
            .single(app.world())
            .unwrap()
            .title
            .contains("正在重新连接")
    );
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 断开期间移动相机，新会话立即重提当前位置，旧投影保留到新确认到达。
#[test]
fn reconnecting_requests_the_current_camera_instead_of_the_old_center() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse([]).unwrap().unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    options.mesher = NaturalView::RawCubes;
    let (mut app, host, completed) = headless_options(&options);
    await_position(&mut app, [0; 3]);
    let previous = app.world().resource::<ClientSession>().id();
    app.world_mut().resource_mut::<ClientSession>().disconnect();
    app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap()
        .translation = Vec3::new(32.0, 0.0, 0.0);
    app.update();
    let session = app.world().resource::<ClientSession>();
    assert_ne!(session.id(), previous);
    let flow = app
        .world()
        .resource::<ClientRuntime>()
        .flow_snapshot(session, Some(app.world().resource::<NaturalScene>()))
        .unwrap();
    assert_eq!(flow.center, Some([2, 0, 0]));
    assert_eq!(flow.display_targets, options.view_distance.display_chunks());
    assert!(
        session
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .at()
            .is_none()
    );
    await_position(&mut app, [2, 0, 0]);
    await_mode(&mut app, options.mesher);
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 真实宿主在未收到 Installed 时触发 TimedOut，正式应用随后在同一运行内恢复确认和显示。
#[test]
fn a_host_batch_timeout_reconnects_the_formal_client_without_restarting_the_world() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse([]).unwrap().unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    options.mesher = NaturalView::RawCubes;
    let (integrated, receipt) =
        super::support::short_batch_integrated(&options, Duration::from_secs(2));
    let (mut app, host, completed) = headless_integrated(App::new(), &options, integrated);
    app.update();
    let original = app.world().resource::<ClientSession>().id();
    let run = app
        .world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .run_id();
    let guard = Instant::now() + Duration::from_secs(15);
    while receipt.end().is_none() {
        assert!(Instant::now() < guard, "宿主未观察到批次超期");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(matches!(
        receipt.end(),
        Some(replication::ConnectionEnd::Disconnected(
            replication::DisconnectReason::TimedOut
        ))
    ));
    // 此时客户端仍持旧资源；先让正式 Receive 观察终态，再由下一帧恢复系统替换。
    assert_eq!(app.world().resource::<ClientSession>().id(), original);
    await_client_checkpoint(
        &mut app,
        "宿主超期后采用新会话的确认投影",
        |world| {
            let session = world.resource::<ClientSession>();
            let runtime = world.resource::<ClientRuntime>();
            session.id() != original
                && runtime
                    .flow_snapshot(session, world.get_resource::<NaturalScene>())
                    .is_some_and(|flow| {
                        flow.applied_projection_session.as_ref() == Some(&flow.current_session)
                            && flow.recovery_stage == crate::developer_tools::RecoveryStage::Online
                            && flow.scene_nonempty_groups != 0
                    })
        },
    );
    let session = app.world().resource::<ClientSession>();
    assert_ne!(session.id(), original);
    let view = session.replica(GroupId(0)).unwrap().confirmed();
    assert_eq!(view.subscription().session(), session.id());
    assert_eq!(view.at().unwrap().run(), run);
    assert!(app.should_exit().is_none());
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 宿主结束以明确故障关闭应用，回执先于接收驱动发现断开时同样成立。
#[test]
fn a_stopped_host_ends_the_client_with_an_explicit_fault() {
    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut app, host, completed) = headless(NaturalView::RawCubes);
    host.request_stop();
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    app.update();
    assert!(app.should_exit().is_some_and(|exit| exit.is_error()));
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.as_ref().unwrap().contains("宿主已结束"));
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
}

// 诊断跟随真实恢复阶段，当前新会话与等待交接的旧投影在同一快照中清晰区分。
#[test]
fn reconnection_flow_reports_current_and_projected_sessions_through_the_handoff() {
    use crate::developer_tools::RecoveryStage;

    let _application = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut options = Options::parse([]).unwrap().unwrap();
    options.content = ContentInput::Packs(vec![
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../content/verdantor.base"),
    ]);
    options.view_distance = ViewDistance::new(16.0).unwrap();
    options.mesher = NaturalView::RawCubes;
    let (mut app, host, completed) = headless_options(&options);
    let sample = |app: &App| {
        app.world()
            .resource::<ClientRuntime>()
            .flow_snapshot(
                app.world().resource::<ClientSession>(),
                Some(app.world().resource::<NaturalScene>()),
            )
            .unwrap()
    };
    await_position(&mut app, [0; 3]);
    let original = sample(&app);
    assert_eq!(original.recovery_stage, RecoveryStage::Online);
    assert_eq!(
        original.applied_projection_session.as_ref(),
        Some(&original.current_session)
    );
    app.world_mut().resource_mut::<ClientSession>().disconnect();
    let waiting = sample(&app);
    assert_eq!(waiting.recovery_stage, RecoveryStage::WaitingForSlot);
    assert_eq!(waiting.current_session, original.current_session);
    app.update();
    let accepted = sample(&app);
    assert_eq!(
        accepted.recovery_stage,
        RecoveryStage::WaitingForConfirmation
    );
    assert_ne!(accepted.current_session, original.current_session);
    assert_eq!(
        accepted.applied_projection_session.as_ref(),
        Some(&original.current_session)
    );
    assert_eq!(accepted.requested_subscription, Some(1));
    assert_eq!(accepted.adopted_subscription, None);
    let json = serde_json::to_value(&accepted).unwrap();
    assert_eq!(json["current_session"], accepted.current_session);
    assert_eq!(json["recovery_stage"], "WaitingForConfirmation");
    await_position(&mut app, [0; 3]);
    let complete = sample(&app);
    assert_eq!(complete.recovery_stage, RecoveryStage::Online);
    assert_eq!(complete.current_session, accepted.current_session);
    assert_eq!(
        complete.applied_projection_session.as_ref(),
        Some(&complete.current_session)
    );
    assert_eq!(complete.adopted_subscription, Some(1));
    host.request_stop();
    drop(app);
    let report = completed.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(report.fault.is_none(), "{:?}", report.fault);
    let shutdown = report.display_shutdown.unwrap();
    assert!(shutdown.wait().unwrap().fault.is_none());
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
