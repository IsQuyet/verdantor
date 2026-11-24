use std::{num::NonZeroU64, sync::Arc, time::Instant};

use net::{
    BatchManifest, ChunkResult, ClientControl, ReceiveError, ServerControl, ServerTransport,
};
use replica::{AdoptOutcome, ClientError, ExitPolicy, GroupId};
use voxel::{ChunkIndex, Lookup, VoxelSample};

use super::super::fixtures::{at, batch, content, key, receive_limits};
use super::fixtures::{
    adopt_and_confirm, app, deliver_snapshot, empty_delta, establish, installed, limits, range,
    request, session_mut, snapshot, view,
};

// 已采用边界独立于接收、准备、失效采用和丢弃，旧 Arc 保留原完整持有元数据。
#[test]
fn holding_boundary_tracks_only_successful_adoption() {
    let (mut app, mut server) = app(limits(), 8);
    let (sub, approval) = request(&mut app, GroupId(0), key(0), 0);
    assert!(view(&app).holding_boundary().is_none());
    assert_eq!(view(&app).holdings().count(), 0);
    app.update();
    server.try_receive(receive_limits()).unwrap();
    deliver_snapshot(&mut server, sub, approval, &[0]);
    app.update();
    assert!(view(&app).holding_boundary().is_none());
    let now = Instant::now();
    let candidate = session_mut(&mut app)
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    let first = net::HoldingBoundary::new(batch(sub, 1), at(0));
    assert_eq!(candidate.view().holding_boundary(), Some(first));
    assert!(view(&app).holding_boundary().is_none());
    session_mut(&mut app)
        .adopt(GroupId(0), candidate, now)
        .unwrap();
    assert_eq!(view(&app).holding_boundary(), Some(first));
    let old = Arc::clone(view(&app));
    let entries: Vec<_> = old.holdings().collect();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].key, key(0));
    assert_eq!(entries[0].revision, snapshot(0, 0, 255).revision_id());
    assert_eq!(entries[0].observed, at(0));
    app.update();
    server.try_receive(receive_limits()).unwrap();
    server
        .try_send_control(empty_delta(sub, approval, 2, 0, 1))
        .unwrap();
    app.update();
    let candidate = session_mut(&mut app)
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    assert_eq!(
        candidate.view().holding_boundary(),
        Some(net::HoldingBoundary::new(batch(sub, 2), at(1)))
    );
    assert_eq!(view(&app).holding_boundary(), Some(first));
    assert_eq!(
        session_mut(&mut app).discard(GroupId(0), vec![key(0)]),
        Ok(1)
    );
    assert_eq!(
        session_mut(&mut app).adopt(GroupId(0), candidate, now),
        Ok(AdoptOutcome::Stale)
    );
    assert_eq!(view(&app).holding_boundary(), Some(first));
    assert_eq!(view(&app).holdings().count(), 0);
    assert_eq!(old.holdings().collect::<Vec<_>>(), entries);
}

// 完整持有账包含缓存，维护项由最新组切点派生，缓存仍使用退出时冻结切点。
#[test]
fn holdings_include_cached_payloads_with_their_frozen_observation() {
    let (mut app, mut server) = app(limits(), 8);
    let (sub, approval) = establish(&mut app, &mut server, &[0, 1], key(0), 1);
    session_mut(&mut app).set_exit_policy(GroupId(0), ExitPolicy::Cache);
    server
        .try_send_control(range(sub, approval, 2, 0, 1, Vec::new(), vec![key(0)]))
        .unwrap();
    app.update();
    let now = Instant::now();
    let candidate = session_mut(&mut app)
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    session_mut(&mut app)
        .adopt(GroupId(0), candidate, now)
        .unwrap();
    app.update();
    server.try_receive(receive_limits()).unwrap();
    server
        .try_send_control(empty_delta(sub, approval, 3, 1, 2))
        .unwrap();
    app.update();
    let candidate = session_mut(&mut app)
        .prepare(GroupId(0), now)
        .unwrap()
        .unwrap();
    session_mut(&mut app)
        .adopt(GroupId(0), candidate, now)
        .unwrap();
    let current = Arc::clone(view(&app));
    let mut holdings: Vec<_> = current.holdings().collect();
    holdings.sort_unstable_by_key(|entry| (entry.key.space().0, entry.key.coords()));
    assert_eq!(holdings.len(), 2);
    assert_eq!(holdings[0].key, key(0));
    assert_eq!(holdings[0].observed, at(0));
    assert_eq!(holdings[1].observed, at(2));
    assert_eq!(holdings[0].revision, snapshot(0, 0, 255).revision_id());
    let boundary = current.holding_boundary().unwrap();
    assert_eq!(boundary, net::HoldingBoundary::new(batch(sub, 3), at(2)));
    let mut builder = net::HoldingDigestBuilder::new(content().id(), boundary);
    for entry in holdings {
        builder.push(entry).unwrap();
    }
    assert_eq!(builder.finish().count(), 2);
    session_mut(&mut app).cancel(GroupId(0));
    assert!(Arc::ptr_eq(view(&app), &current));
    assert_eq!(view(&app).holding_boundary(), Some(boundary));
    assert_eq!(view(&app).holdings().count(), 2);
}

// 丢弃交接保留暂缺载荷的维护键，补齐后交接同一键和最新确认事实。
#[test]
fn discarded_and_restored_payloads_hand_off_the_same_key_with_latest_view() {
    let (mut app, mut server) = app(limits(), 8);
    let (sub, approval) = establish(&mut app, &mut server, &[0], key(0), 0);
    {
        let mut client = session_mut(&mut app);
        let (_, scope) = client.take_changes(GroupId(0)).unwrap().into_parts();
        assert!(matches!(scope, replica::ViewChangeScope::Reset));
        assert_eq!(client.discard(GroupId(0), vec![key(0), key(0)]), Ok(1));
        let (current, scope) = client.take_changes(GroupId(0)).unwrap().into_parts();
        assert!(
            matches!(scope, replica::ViewChangeScope::Keys(keys) if keys == std::collections::HashSet::from([key(0)]))
        );
        assert!(current.maintains(key(0)));
        assert!(matches!(current.snapshot(key(0)), Lookup::NotResident));
        assert_eq!(client.discard(GroupId(0), vec![key(0)]), Ok(0));
        assert!(client.take_changes(GroupId(0)).is_none());
    }
    server
        .try_send_control(range(sub, approval, 2, 0, 0, vec![key(0)], Vec::new()))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: world_state::ChunkUpdate::full(snapshot(0, 0, 255)),
        })
        .unwrap();
    app.update();
    let now = Instant::now();
    let mut client = session_mut(&mut app);
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    client.adopt(GroupId(0), candidate, now).unwrap();
    let (current, scope) = client.take_changes(GroupId(0)).unwrap().into_parts();
    assert!(
        matches!(scope, replica::ViewChangeScope::Keys(keys) if keys == std::collections::HashSet::from([key(0)]))
    );
    assert!(matches!(current.snapshot(key(0)), Lookup::Known(_)));
    assert!(Arc::ptr_eq(
        &current,
        client.replica(GroupId(0)).unwrap().confirmed()
    ));
}

// 取消后的旧确认载荷仍可读取，但不能再为退役生命周期报告实际丢弃。
#[test]
fn cancelled_group_rejects_discard_and_preserves_held_view() {
    let (mut app, mut server) = app(limits(), 8);
    let (sub, _approval) = establish(&mut app, &mut server, &[0], key(0), 0);
    let old = Arc::clone(view(&app));
    assert!(session_mut(&mut app).cancel(GroupId(0)));
    assert_eq!(
        session_mut(&mut app).discard(GroupId(0), vec![key(0)]),
        Err(ClientError::InactiveGroup)
    );
    assert!(Arc::ptr_eq(view(&app), &old));
    assert_eq!(view(&app).held_len(), 1);
    assert_eq!(view(&app).len(), 1);
    assert!(view(&app).maintains(key(0)));
    assert!(matches!(view(&app).snapshot(key(0)), Lookup::Known(_)));
    assert!(matches!(view(&app).held_snapshot(key(0)), Lookup::Known(_)));
    assert_eq!(view(&app).at(), Some(at(0)));
    assert_eq!(view(&app).observed_at(key(0)), Some(at(0)));
    let Lookup::Known(snapshot) = old.held_snapshot(key(0)) else {
        panic!("取消后旧 Arc 仍持有原确认载荷");
    };
    assert_eq!(
        snapshot.data().data().get(ChunkIndex::new(0).unwrap()),
        VoxelSample::AIR
    );
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Cancel(sub)
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    assert!(matches!(old.held_snapshot(key(0)), Lookup::Known(_)));
}

// 候选准备后的真实丢弃作废其基底，但外部保留的旧不可变视图仍可读取。
#[test]
fn discard_invalidates_prepared_candidate_without_mutating_old_views() {
    let (mut app, mut server) = app(limits(), 8);
    let (sub, approval) = establish(&mut app, &mut server, &[0], key(0), 0);
    server
        .try_send_control(empty_delta(sub, approval, 2, 0, 1))
        .unwrap();
    app.update();
    let old = Arc::clone(view(&app));
    let now = Instant::now();
    {
        let mut client = session_mut(&mut app);
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.view().at(), Some(at(1)));
        assert_eq!(client.discard(GroupId(0), vec![key(0)]), Ok(1));
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Stale)
        );
    }
    assert!(view(&app).maintains(key(0)));
    assert!(matches!(view(&app).snapshot(key(0)), Lookup::NotResident));
    assert_eq!(view(&app).at(), Some(at(0)));
    let Lookup::Known(snapshot) = old.snapshot(key(0)) else {
        panic!("旧视图仍持有已确认载荷");
    };
    assert_eq!(snapshot.changed_at(), at(0));
    assert_eq!(
        snapshot.data().data().get(ChunkIndex::new(0).unwrap()),
        VoxelSample::AIR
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
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 缓存退出停在基底切点，不冒充当前维护数据，完整重入只在采用屏障统一发布。
#[test]
fn cached_exit_freezes_observation_until_full_reentry_is_atomically_adopted() {
    let (mut app, mut server) = app(limits(), 8);
    let (sub, approval) = establish(&mut app, &mut server, &[0, 1], key(0), 1);
    assert!(session_mut(&mut app).set_exit_policy(GroupId(0), ExitPolicy::Cache));
    server
        .try_send_control(range(sub, approval, 2, 0, 1, Vec::new(), vec![key(0)]))
        .unwrap();
    app.update();
    let now = Instant::now();
    adopt_and_confirm(&mut app, &mut server, sub, 2);
    assert_eq!(view(&app).at(), Some(at(1)));
    assert_eq!(view(&app).len(), 1);
    assert_eq!(view(&app).held_len(), 2);
    assert!(!view(&app).maintains(key(0)));
    assert!(matches!(view(&app).snapshot(key(0)), Lookup::NotResident));
    assert!(matches!(view(&app).held_snapshot(key(0)), Lookup::Known(_)));
    assert_eq!(view(&app).observed_at(key(0)), Some(at(0)));
    server
        .try_send_control(empty_delta(sub, approval, 3, 1, 2))
        .unwrap();
    app.update();
    adopt_and_confirm(&mut app, &mut server, sub, 3);
    assert_eq!(view(&app).at(), Some(at(2)));
    assert_eq!(view(&app).observed_at(key(0)), Some(at(0)));
    assert_eq!(view(&app).observed_at(key(1)), Some(at(2)));
    assert!(matches!(view(&app).snapshot(key(0)), Lookup::NotResident));
    let cached = Arc::clone(view(&app));
    let Lookup::Known(previous) = cached.held_snapshot(key(0)) else {
        panic!("空增量不能删除或替换已冻结的缓存");
    };
    let index = ChunkIndex::new(0).unwrap();
    assert_eq!(previous.data().data().get(index).natural.density(), 255);
    server
        .try_send_control(range(sub, approval, 4, 2, 3, vec![key(0)], Vec::new()))
        .unwrap();
    app.update();
    assert!(
        session_mut(&mut app)
            .prepare(GroupId(0), now)
            .unwrap()
            .is_none()
    );
    assert!(Arc::ptr_eq(view(&app), &cached));
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 4),
            update: world_state::ChunkUpdate::full(snapshot(0, 2, 200)),
        })
        .unwrap();
    app.update();
    {
        let mut client = session_mut(&mut app);
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.view().observed_at(key(0)), Some(at(3)));
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &cached
        ));
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(batch(sub, 4)))
        );
    }
    assert!(view(&app).maintains(key(0)));
    assert_eq!(view(&app).at(), Some(at(3)));
    assert_eq!(view(&app).observed_at(key(0)), Some(at(3)));
    let Lookup::Known(current) = view(&app).snapshot(key(0)) else {
        panic!("完整重入已发布当前维护载荷");
    };
    assert_eq!(current.changed_at(), at(2));
    assert_eq!(current.data().data().get(index).natural.density(), 200);
    assert_eq!(cached.observed_at(key(0)), Some(at(0)));
    assert!(matches!(cached.snapshot(key(0)), Lookup::NotResident));
    assert_eq!(previous.data().data().get(index).natural.density(), 255);
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        installed(sub, 4, 4)
    );
}

// 默认退出只报告实际丢弃的键，先前已主动丢弃的维护项不能再次计入安装回执。
#[test]
fn default_exit_reports_only_actually_discarded_keys_in_installation_fact() {
    let (mut app, mut server) = app(limits(), 8);
    let (sub, approval) = establish(&mut app, &mut server, &[0, 1, 2], key(1), 1);
    assert_eq!(
        session_mut(&mut app).discard(GroupId(0), vec![key(0)]),
        Ok(1)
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
    let old = Arc::clone(view(&app));
    server
        .try_send_control(ServerControl::Manifest(
            BatchManifest::range(
                batch(sub, 2),
                at(0),
                at(1),
                approval,
                Vec::new(),
                vec![key(0), key(1)],
            )
            .unwrap(),
        ))
        .unwrap();
    app.update();
    let now = Instant::now();
    {
        let mut client = session_mut(&mut app);
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert!(Arc::ptr_eq(
            client.replica(GroupId(0)).unwrap().confirmed(),
            &old
        ));
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(batch(sub, 2)))
        );
    }
    assert_eq!(view(&app).len(), 1);
    assert_eq!(view(&app).held_len(), 1);
    for x in [0, 1] {
        assert!(!view(&app).maintains(key(x)));
        assert!(matches!(view(&app).snapshot(key(x)), Lookup::NotResident));
        assert!(matches!(
            view(&app).held_snapshot(key(x)),
            Lookup::NotResident
        ));
    }
    assert!(view(&app).maintains(key(2)));
    assert!(matches!(view(&app).snapshot(key(2)), Lookup::Known(_)));
    app.update();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: batch(sub, 2),
            discarded: vec![key(1)].into_boxed_slice(),
        }
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}
