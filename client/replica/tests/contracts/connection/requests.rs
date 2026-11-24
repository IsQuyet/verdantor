use std::time::Instant;

use net::{ClientControl, ReceiveError, ServerTransport};
use replica::{AdoptOutcome, ClientError, ClientSession, ConnectionStatus, GroupId, SyncState};

use super::super::fixtures::{at, batch, count, key, receive_limits};
use super::fixtures::{app, deliver, establish, limits, request, session};

// 会话身份与构造时一致，并在断开后保持，可用于区分显示投影的来源。
#[test]
fn session_identity_remains_available_after_disconnect() {
    let (mut app, _server) = app(limits(), 8);
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    assert_eq!(client.id(), session());
    let subscription = client.request(GroupId(1), key(0), 0, 0, 0, 0).unwrap();
    assert_eq!(subscription.session(), client.id());

    client.disconnect();

    assert_eq!(client.status(), ConnectionStatus::Disconnected);
    assert_eq!(client.id(), session());
}

// 接收系统不替代应用的完整候选采用屏障。
#[test]
fn receive_system_does_not_replace_application_adoption_barrier() {
    let (mut app, mut server) = app(limits(), 8);
    let sub = request(&mut app, GroupId(0), 0);
    app.update();
    server.try_receive(receive_limits()).unwrap();
    deliver(&mut server, sub, 0);
    app.update();
    let now = Instant::now();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    assert_eq!(client.replica(GroupId(0)).unwrap().confirmed().at(), None);
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    assert_eq!(client.replica(GroupId(0)).unwrap().confirmed().at(), None);
    client.adopt(GroupId(0), candidate, now).unwrap();
    assert_eq!(
        client.replica(GroupId(0)).unwrap().confirmed().at(),
        Some(at(0))
    );
}

// 接收与候选准备不生成回执，采用事实在背压和同帧移动下先于需求更新发送。
#[test]
fn install_receipt_survives_backpressure_and_precedes_interest_update() {
    let (mut app, mut server) = app(limits(), 1);
    let sub = request(&mut app, GroupId(0), 0);
    app.update();
    server.try_receive(receive_limits()).unwrap();
    deliver(&mut server, sub, 0);
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    let now = Instant::now();
    let candidate = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    // 先用另一个需求占满发送队列，再产生真实采用事实。
    let other = request(&mut app, GroupId(1), 1);
    app.update();
    app.world_mut()
        .resource_mut::<ClientSession>()
        .adopt(GroupId(0), candidate, now)
        .unwrap();
    let next = request(&mut app, GroupId(0), 2);
    for _ in 0..3 {
        app.update();
    }
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == other)
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: std::num::NonZeroU64::MIN,
            batch: batch(sub, 1),
            discarded: Box::new([]),
        }
    );
    app.update();
    assert_eq!(next, sub);
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::UpdateInterest { subscription, request }
            if subscription == sub
                && request.version().get().get() == 2
                && request.center() == key(2)
    ));
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 控制背压下合并千次移动且按全局分配顺序发送各组最新需求。
#[test]
fn control_backpressure_coalesces_moves_and_sends_latest_group_requests_in_allocation_order() {
    let (mut app, mut server) = app(limits(), 1);
    let first = request(&mut app, GroupId(10), 0);
    app.update();
    let mut latest = first;
    for x in 1..=1000 {
        latest = request(&mut app, GroupId(10), x);
    }
    let other = request(&mut app, GroupId(1), -1);
    for _ in 0..8 {
        app.update();
    }
    assert_eq!(app.world().resource::<ClientSession>().group_count(), 2);
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == first)
    );
    app.update();
    assert_eq!(latest, first);
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::UpdateInterest { subscription, request }
            if subscription == first
                && request.version().get().get() == 2
                && request.center() == key(1000)
    ));
    app.update();
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Subscribe { subscription, request }
            if subscription == other
                && request.version().get().get() == 1
                && request.center() == key(-1)
    ));
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    deliver(&mut server, first, 0);
    app.update();
    let client = app.world().resource::<ClientSession>();
    assert_eq!(client.replica(GroupId(10)).unwrap().subscription(), latest);
    assert_eq!(
        client.replica(GroupId(10)).unwrap().stats().pending_batches,
        1
    );
}

// 相同需求不分配新身份且局部变更不作废其他组候选。
#[test]
fn identical_requests_reuse_identity_and_local_changes_preserve_other_group_candidates() {
    let (mut app, mut server) = app(limits(), 8);
    let left = establish(&mut app, &mut server, GroupId(0), 0);
    let right = request(&mut app, GroupId(1), 1);
    app.update();
    server.try_receive(receive_limits()).unwrap();
    deliver(&mut server, right, 1);
    app.update();
    let now = Instant::now();
    let candidate = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .prepare(GroupId(1), now)
        .unwrap()
        .unwrap();
    assert_eq!(request(&mut app, GroupId(0), 0), left);
    let next = request(&mut app, GroupId(0), 2);
    assert_eq!(next, left);
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    assert!(matches!(
        client.adopt(GroupId(1), candidate, now),
        Ok(AdoptOutcome::Applied(_))
    ));
    assert_eq!(client.replica(GroupId(1)).unwrap().subscription(), right);
    assert_eq!(
        client.replica(GroupId(1)).unwrap().state(),
        SyncState::Following
    );
    assert_eq!(
        client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .subscription(),
        left
    );
}

// 取消目录受组数预算约束且取消接纳后可接收新组。
#[test]
fn cancellation_directory_obeys_group_limit_and_admitted_cancellation_allows_new_groups() {
    let cfg = replica::ClientLimits {
        groups: count(1),
        ..limits()
    };
    let (mut app, mut server) = app(cfg, 1);
    let first = request(&mut app, GroupId(0), 0);
    app.update();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .cancel(GroupId(0))
    );
    for _ in 0..1000 {
        assert_eq!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .request(GroupId(1), key(1), 0, 0, 0, 0),
            Err(ClientError::GroupLimit)
        );
    }
    assert_eq!(app.world().resource::<ClientSession>().group_count(), 1);
    server.try_receive(receive_limits()).unwrap();
    app.update();
    assert_eq!(app.world().resource::<ClientSession>().group_count(), 0);
    let next = request(&mut app, GroupId(1), 1);
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Cancel(first)
    );
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == next)
    );
}
