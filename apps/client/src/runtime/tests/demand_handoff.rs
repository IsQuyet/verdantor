use std::sync::Arc;

use bevy::prelude::*;
use net::ServerTransport;
use replica::{ClientSession, ViewChangeScope};
use space::{ChunkKey, SpaceId};

use crate::config::{DEFAULT_RETENTION_EXTRA, required_input_halo_chunks};

use super::{
    super::{
        demand::{PendingView, approved_range},
        state::{ClientRuntime, DISPLAY_GROUP, GROUP},
    },
    fixtures::{
        accept_interest, accepted_interest_result, demand_app, demand_state,
        receive_interest_request, receive_limits, run_demand, send_empty_chunk_update,
    },
};

// 客户端只声明兴趣偏好；首个服务端批准前不建立表现目标。
#[test]
fn initial_interest_has_no_display_targets_before_approval() {
    let (mut app, mut server, frame) = demand_app(128);
    let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    app.update();
    let net::ClientControl::Subscribe {
        subscription,
        request,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("首个观察需求");
    };

    assert_eq!(request.center(), center);
    assert_eq!(request.display_radius(), 1);
    assert_eq!(
        request.required_input_halo(),
        u32::from(required_input_halo_chunks())
    );
    assert_eq!(request.retention_extra(), DEFAULT_RETENTION_EXTRA);
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(GROUP),
        None
    );
    assert_eq!(
        app.world()
            .resource::<ClientRuntime>()
            .display()
            .unwrap()
            .stats()
            .targets,
        0
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GROUP)
            .unwrap()
            .subscription(),
        subscription
    );
}

// 静止相机收到只有InterestResult的批准更新时，表现范围即时按新批准重配置。
#[test]
fn stationary_camera_reconfigures_targets_without_a_manifest() {
    let (mut app, mut server, frame) = demand_app(128);
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    app.update();
    let (subscription, request1) = receive_interest_request(&mut server);
    let approval1 = accept_interest(
        &mut app,
        &mut server,
        frame,
        Vec3::ZERO,
        subscription,
        request1,
        request1.display_radius(),
    );
    assert_eq!(
        app.world()
            .resource::<ClientRuntime>()
            .display()
            .unwrap()
            .stats()
            .targets,
        27
    );

    let moved = Vec3::new(16.0, 0.0, 0.0);
    let current_center = crate::camera::world_chunk(frame, moved).unwrap();
    run_demand(&mut app, frame, moved).unwrap();
    app.update();
    let (updated_subscription, request2) = receive_interest_request(&mut server);
    assert_eq!(updated_subscription, subscription);
    assert_eq!(request2.version().get().get(), 2);
    // 相机保持在 current_center，期间服务端只回了批准结果，没有 Manifest。
    let approval2 = accept_interest(
        &mut app,
        &mut server,
        frame,
        moved,
        subscription,
        request2,
        0,
    );
    let session = app.world().resource::<ClientSession>();
    let runtime = app.world().resource::<ClientRuntime>();
    assert_eq!(session.interest_approval(GROUP), Some(approval2));
    assert_ne!(approval1, approval2);
    assert_eq!(runtime.world.applied_approval, Some(approval2));
    assert_eq!(runtime.world.last_center, Some(current_center));
    assert_eq!(runtime.display().unwrap().stats().targets, 1);
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(net::ReceiveError::Empty)
    );
}

// 旧Manifest的已批准数据仍可采用，表现目标继续由最新批准驱动。
#[test]
fn adopted_old_manifest_does_not_revert_the_current_display_targets() {
    use net::{BatchChange, BatchId, BatchManifest, ServerControl, ServerTransport};
    use std::num::NonZeroU64;
    use world_state::CommitPoint;

    let (mut app, mut server, frame) = demand_app(128);
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    app.update();
    let (subscription, request1) = receive_interest_request(&mut server);
    let approval1 = accept_interest(
        &mut app,
        &mut server,
        frame,
        Vec3::ZERO,
        subscription,
        request1,
        request1.display_radius(),
    );

    let moved = Vec3::new(16.0, 0.0, 0.0);
    let current_center = crate::camera::world_chunk(frame, moved).unwrap();
    run_demand(&mut app, frame, moved).unwrap();
    app.update();
    let (updated_subscription, request2) = receive_interest_request(&mut server);
    assert_eq!(updated_subscription, subscription);
    let approval2 = accept_interest(
        &mut app,
        &mut server,
        frame,
        moved,
        subscription,
        request2,
        0,
    );

    let run = app
        .world()
        .resource::<ClientSession>()
        .replica(GROUP)
        .unwrap()
        .run_id();
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let old_required = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    assert!(approved_range(approval1).contains(old_required));
    assert!(!approved_range(approval2).contains(old_required));
    server
        .try_send_control(ServerControl::Manifest(
            BatchManifest::new(
                batch,
                BatchChange::Snapshot {
                    at: CommitPoint::baseline(run),
                },
                approval1,
                vec![old_required],
            )
            .unwrap(),
        ))
        .unwrap();
    send_empty_chunk_update(&mut server, batch, run, old_required);
    app.update();

    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        net::ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch,
            discarded: Box::new([]),
        }
    );
    assert!(matches!(
        app.world()
            .resource::<ClientSession>()
            .replica(GROUP)
            .unwrap()
            .confirmed()
            .snapshot(old_required),
        voxel::Lookup::Known(_)
    ));
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(GROUP),
        Some(approval2)
    );

    run_demand(&mut app, frame, moved).unwrap();
    let runtime = app.world().resource::<ClientRuntime>();
    assert!(runtime.world.pending_view.is_none());
    assert_eq!(runtime.world.applied_approval, Some(approval2));
    assert_eq!(runtime.world.last_center, Some(current_center));
    assert_eq!(runtime.display().unwrap().stats().targets, 1);
    assert_eq!(runtime.display().unwrap().issue(old_required), None);
}

// 显示更新拒绝后已取走的 Reset 保存在应用层，成功重试才完成交接。
#[test]
fn rejected_display_update_preserves_handoff_until_successful_retry() {
    let (mut app, mut server, frame) = demand_app(1);
    let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    app.update();
    let net::ClientControl::Subscribe {
        subscription,
        request,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("首个观察需求");
    };
    server
        .try_send_control(accepted_interest_result(
            subscription,
            request,
            request.display_radius(),
        ))
        .unwrap();
    app.update();

    assert!(run_demand(&mut app, frame, Vec3::ZERO).is_err());
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .take_changes(GROUP)
            .is_none()
    );
    assert!(matches!(
        app.world().resource::<ClientRuntime>().world.pending_view,
        Some(PendingView {
            scope: ViewChangeScope::Reset,
            ..
        })
    ));
    assert_eq!(
        app.world().resource::<ClientRuntime>().world.last_center,
        Some(center)
    );

    let (_, mut replacement, _replacement_server) = demand_state(128);
    app.world_mut()
        .resource_mut::<ClientRuntime>()
        .world
        .display = replacement.world.display.take();
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    assert!(
        app.world()
            .resource::<ClientRuntime>()
            .world
            .pending_view
            .is_none()
    );
    assert_eq!(
        app.world()
            .resource::<ClientRuntime>()
            .display()
            .unwrap()
            .stats()
            .targets,
        27
    );
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    assert!(
        app.world()
            .resource::<ClientRuntime>()
            .world
            .pending_view
            .is_none()
    );
}

// 已建立组的增量交接失败后保留义务；移动与空通知也继续使用当前确认图。
#[test]
fn incremental_failure_retries_and_movement_without_changes_rebinds_current_view() {
    let (mut app, mut server, frame) = demand_app(128);
    let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    app.update();
    let net::ClientControl::Subscribe {
        subscription,
        request,
    } = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("首个观察需求");
    };
    let approval = net::InterestApproval::from_request(
        subscription,
        request,
        request.display_radius(),
        request.retention_extra(),
    )
    .unwrap();
    server
        .try_send_control(accepted_interest_result(
            subscription,
            request,
            request.display_radius(),
        ))
        .unwrap();
    app.update();
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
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
        scope: ViewChangeScope::Keys(std::collections::HashSet::new()),
    });
    app.world_mut()
        .resource_mut::<ClientRuntime>()
        .world
        .display
        .as_mut()
        .unwrap()
        .remove_group(DISPLAY_GROUP)
        .unwrap();
    assert!(run_demand(&mut app, frame, Vec3::ZERO).is_err());
    assert!(
        app.world()
            .resource::<ClientRuntime>()
            .world
            .pending_view
            .is_some()
    );
    let keys: Vec<_> = approved_range(approval).keys().collect();
    app.world_mut()
        .resource_mut::<ClientRuntime>()
        .world
        .display
        .as_mut()
        .unwrap()
        .set_targets(DISPLAY_GROUP, center, &keys, Arc::clone(&view))
        .unwrap();
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    assert!(
        app.world()
            .resource::<ClientRuntime>()
            .world
            .pending_view
            .is_none()
    );
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .take_changes(GROUP)
            .is_none()
    );
    let moved = Vec3::new(16.0, 0.0, 0.0);
    let next_center = crate::camera::world_chunk(frame, moved).unwrap();
    run_demand(&mut app, frame, moved).unwrap();
    let runtime = app.world().resource::<ClientRuntime>();
    assert_eq!(runtime.world.last_center, Some(next_center));
    assert_eq!(runtime.world.applied_approval, Some(approval));
    assert!(runtime.world.pending_view.is_none());
    assert_eq!(runtime.display().unwrap().stats().targets, 27);
}

#[test]
fn approved_movement_delivers_pending_sources_without_waking_unrelated_targets() {
    let (mut app, mut server, frame) = demand_app(128);
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    app.update();
    let (subscription, request) = receive_interest_request(&mut server);
    accept_interest(
        &mut app,
        &mut server,
        frame,
        Vec3::ZERO,
        subscription,
        request,
        request.display_radius(),
    );
    let moved = Vec3::new(16.0, 0.0, 0.0);
    let center = crate::camera::world_chunk(frame, moved).unwrap();
    let affected = center.checked_offset([0, 1, 1]).unwrap();
    let unrelated = center.checked_offset([-1, -1, -1]).unwrap();
    let missing = {
        let mut runtime = app.world_mut().resource_mut::<ClientRuntime>();
        let display = runtime.world.display.as_mut().unwrap();
        display
            .advance(terrain_display::DisplayBudget {
                results: 0,
                requests: 27,
            })
            .unwrap();
        assert_eq!(display.stats().waiting, 27);
        let Some(terrain_display::DisplayIssue::MissingInput { key }) = display.issue(affected)
        else {
            panic!("目标应等待来源");
        };
        key
    };
    run_demand(&mut app, frame, moved).unwrap();
    app.update();
    let (subscription, request) = receive_interest_request(&mut server);
    let view = app
        .world()
        .resource::<ClientSession>()
        .presentation(GROUP)
        .unwrap();
    app.world_mut()
        .resource_mut::<ClientRuntime>()
        .world
        .pending_view = Some(PendingView {
        view,
        scope: ViewChangeScope::Keys([missing].into()),
    });
    let approval = accept_interest(
        &mut app,
        &mut server,
        frame,
        moved,
        subscription,
        request,
        request.display_radius(),
    );

    let runtime = app.world().resource::<ClientRuntime>();
    assert_eq!(runtime.world.applied_approval, Some(approval));
    assert!(runtime.world.pending_view.is_none());
    let display = runtime.display().unwrap();
    assert_eq!(display.issue(affected), None);
    assert!(matches!(
        display.issue(unrelated),
        Some(terrain_display::DisplayIssue::MissingInput { .. })
    ));
    let keys = display
        .scene_keys()
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(keys, approved_range(approval).keys().collect());
}
