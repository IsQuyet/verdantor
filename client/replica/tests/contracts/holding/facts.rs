use std::{num::NonZeroU64, sync::Arc, time::Instant};

use net::{ClientControl, ReceiveError, ServerTransport};
use replica::{AdoptOutcome, ClientError, ClientLimits, ClientSession, GroupId, ReplicaError};
use voxel::Lookup;

use super::super::fixtures::{at, batch, count, key, receive_limits};
use super::fixtures::{
    app, deliver_snapshot, empty_delta, establish, installed, limits, request, session_mut, view,
};

// 实际采用与丢弃在真实控制背压下仍按发生顺序报告，丢弃不结束维护。
#[test]
fn installed_and_discarded_facts_preserve_order_under_control_backpressure() {
    let (mut app, mut server) = app(limits(), 1);
    let (sub, approval) = request(&mut app, GroupId(0), key(0), 0);
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
    deliver_snapshot(&mut server, sub, approval, &[0]);
    app.update();
    let now = Instant::now();
    let candidate = session_mut(&mut app)
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    let (blocker, _) = request(&mut app, GroupId(1), key(1), 0);
    app.update();
    {
        let mut client = session_mut(&mut app);
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(batch(sub, 1)))
        );
    }
    app.update();
    assert_eq!(
        session_mut(&mut app).discard(GroupId(0), vec![key(0)]),
        Ok(1)
    );
    for _ in 0..3 {
        app.update();
    }
    assert!(view(&app).maintains(key(0)));
    assert!(matches!(view(&app).snapshot(key(0)), Lookup::NotResident));
    assert!(matches!(
        view(&app).held_snapshot(key(0)),
        Lookup::NotResident
    ));
    assert_eq!(view(&app).held_len(), 0);
    assert_eq!(view(&app).at(), Some(at(0)));
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == blocker)
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: batch(sub, 1),
            discarded: Box::new([]),
        }
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: sub,
            keys: vec![key(0)].into_boxed_slice(),
        }
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 事实条数耗尽时拒绝丢弃，不发布新视图，也不作废已经准备的候选。
#[test]
fn fact_count_limit_rejects_discard_without_changing_view_or_candidate() {
    let cfg = ClientLimits {
        pending_facts: count(1),
        ..limits()
    };
    let (mut app, mut server) = app(cfg, 8);
    let (sub, approval) = establish(&mut app, &mut server, &[0, 1], key(0), 1);
    server
        .try_send_control(empty_delta(sub, approval, 2, 0, 1))
        .unwrap();
    app.update();
    let now = Instant::now();
    let candidate = {
        let mut client = session_mut(&mut app);
        assert_eq!(client.discard(GroupId(0), vec![key(1)]), Ok(1));
        client.prepare(GroupId(0), now).unwrap().unwrap()
    };
    let old = Arc::clone(view(&app));
    let prepared = Arc::clone(candidate.view());
    let stats = app
        .world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .stats();
    assert_eq!(
        session_mut(&mut app).discard(GroupId(0), vec![key(0)]),
        Err(ClientError::FactCapacity)
    );
    assert!(Arc::ptr_eq(view(&app), &old));
    assert!(Arc::ptr_eq(candidate.view(), &prepared));
    assert!(matches!(view(&app).snapshot(key(0)), Lookup::Known(_)));
    assert_eq!(view(&app).held_len(), 1);
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .stats(),
        stats
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: sub,
            keys: vec![key(1)].into_boxed_slice(),
        }
    );
    assert_eq!(
        session_mut(&mut app).adopt(GroupId(0), candidate, now),
        Ok(AdoptOutcome::Applied(batch(sub, 2)))
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: batch(sub, 2),
            discarded: Box::new([]),
        }
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 安装事实目录已满时不能发布候选，事实排空后同一批次可重新准备并完整采用。
#[test]
fn full_fact_queue_rejects_adoption_without_publishing_and_allows_repreparation() {
    let cfg = ClientLimits {
        pending_facts: count(1),
        ..limits()
    };
    let (mut app, mut server) = app(cfg, 8);
    let (sub, approval) = establish(&mut app, &mut server, &[0, 1], key(0), 1);
    server
        .try_send_control(empty_delta(sub, approval, 2, 0, 1))
        .unwrap();
    app.update();
    let now = Instant::now();
    let candidate = {
        let mut client = session_mut(&mut app);
        assert_eq!(client.discard(GroupId(0), vec![key(1)]), Ok(1));
        client.prepare(GroupId(0), now).unwrap().unwrap()
    };
    let old = Arc::clone(view(&app));
    let stats = app
        .world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .stats();
    assert_eq!(candidate.id(), batch(sub, 2));
    assert_eq!(candidate.view().at(), Some(at(1)));
    assert_eq!(
        session_mut(&mut app).adopt(GroupId(0), candidate, now),
        Err(ReplicaError::FactCapacity)
    );
    assert!(Arc::ptr_eq(view(&app), &old));
    assert_eq!(view(&app).at(), Some(at(0)));
    assert_eq!(view(&app).held_len(), 1);
    assert!(view(&app).maintains(key(0)));
    assert!(matches!(view(&app).snapshot(key(0)), Lookup::Known(_)));
    assert_eq!(view(&app).observed_at(key(0)), Some(at(0)));
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .stats(),
        stats
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: sub,
            keys: vec![key(1)].into_boxed_slice(),
        }
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    {
        let mut client = session_mut(&mut app);
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.id(), batch(sub, 2));
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(batch(sub, 2)))
        );
    }
    assert_eq!(view(&app).at(), Some(at(1)));
    assert_eq!(view(&app).observed_at(key(0)), Some(at(1)));
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        installed(sub, 2, 3)
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 即使事实目录尚空，区域列表超过字节预算也不能先丢载荷或破坏候选。
#[test]
fn fact_byte_limit_rejects_discard_without_changing_view_or_candidate() {
    let cfg = ClientLimits {
        pending_fact_bytes: count(1024),
        ..limits()
    };
    let positions: Vec<_> = (0..64).collect();
    let keys: Vec<_> = positions.iter().map(|&x| key(x)).collect();
    assert!(size_of_val(keys.as_slice()) > cfg.pending_fact_bytes.get());
    let (mut app, mut server) = app(cfg, 8);
    // 本场景验证客户端本地事实队列；服务端测试输入独立注入多区域清单。
    let (sub, approval) = establish(&mut app, &mut server, &positions, key(0), 0);
    server
        .try_send_control(empty_delta(sub, approval, 2, 0, 1))
        .unwrap();
    app.update();
    let now = Instant::now();
    let candidate = session_mut(&mut app)
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    let old = Arc::clone(view(&app));
    let prepared = Arc::clone(candidate.view());
    let stats = app
        .world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .stats();
    assert_eq!(
        session_mut(&mut app).discard(GroupId(0), keys),
        Err(ClientError::FactCapacity)
    );
    assert!(Arc::ptr_eq(view(&app), &old));
    assert!(Arc::ptr_eq(candidate.view(), &prepared));
    assert_eq!(view(&app).held_len(), positions.len());
    for x in positions {
        assert!(view(&app).maintains(key(x)));
        assert!(matches!(view(&app).snapshot(key(x)), Lookup::Known(_)));
    }
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .stats(),
        stats
    );
    assert_eq!(
        session_mut(&mut app).adopt(GroupId(0), candidate, now),
        Ok(AdoptOutcome::Applied(batch(sub, 2)))
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: batch(sub, 2),
            discarded: Box::new([]),
        }
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}
