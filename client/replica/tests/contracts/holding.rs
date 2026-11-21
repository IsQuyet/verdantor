//! 维护集合、实际持有载荷与有界客户端事实的黑盒合同。

use std::{
    num::NonZeroU64,
    sync::Arc,
    time::{Duration, Instant},
};

use bevy_app::App;
use bevy_ecs::change_detection::Mut;
use content::ContentChunk;
use net::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, LocalLimits, LocalServer, QueueLimits,
    ReceiveError, ServerControl, ServerTransport, SessionId, SubscriptionId, local_connection,
};
use replica::{
    AdoptOutcome, ClientError, ClientLimits, ClientSession, ConfirmedView, ExitPolicy, GroupId,
    ReplicaError, ReplicaLimits, install_client,
};
use space::ChunkKey;
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{BrickChanges, ChunkSnapshot, ColumnVersion, GenerationId};

use super::fixtures::{approval_with_capacity, at, batch, content, count, key, run};

fn limits() -> ClientLimits {
    let replica = ReplicaLimits {
        pending_batches: count(8),
        chunks_per_batch: count(128),
        staged_chunks: count(128),
        staged_bytes: count(1_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(128),
        confirmed_bytes: count(1_000_000),
        max_wait: Duration::from_secs(5),
    };
    ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: count(4),
        pending_facts: count(16),
        pending_fact_bytes: count(1_000_000),
        receive: net::ReceiveLimits {
            owned_bytes: count(128 * 1024 * 1024),
            construction_extra_bytes: 0,
        },
        receive_control: count(8),
        receive_chunks: count(128),
        send_control: count(8),
        resync_attempts: count(2),
        replica,
    }
}

fn app(limits: ClientLimits, requests: usize) -> (App, LocalServer) {
    let queue = QueueLimits {
        messages: count(128),
        bytes: count(1_000_000),
    };
    let (transport, server) = local_connection(LocalLimits {
        requests: QueueLimits {
            messages: count(requests),
            ..queue
        },
        control: queue,
        chunks: queue,
    });
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(
            run(),
            content(),
            SessionId::new(uuid::Uuid::from_u128(2)),
            limits,
            transport,
        )
        .unwrap(),
    )
    .unwrap();
    (app, server)
}

fn session_mut(app: &mut App) -> Mut<'_, ClientSession> {
    app.world_mut().resource_mut::<ClientSession>()
}

fn request(
    app: &mut App,
    group: GroupId,
    center: space::ChunkKey,
    display_radius: u32,
) -> (SubscriptionId, net::InterestApproval) {
    let subscription = session_mut(app)
        .request(group, center, display_radius, 0, 0, 0)
        .unwrap();
    let approval = approval_with_capacity(subscription, center, display_radius, 128, 128, 128);
    (subscription, approval)
}

fn snapshot(x: i64, seq: u64, density: u8) -> ChunkSnapshot {
    ChunkSnapshot::new(
        key(x),
        GenerationId::from_hash(blake3::hash(b"holding-test")),
        ContentChunk::new(
            content(),
            ChunkData::uniform(VoxelSample {
                natural: NaturalSample::new(NaturalId(0), density).unwrap(),
                ..VoxelSample::AIR
            }),
        )
        .unwrap(),
        [
            ColumnVersion::from_commit(at(seq).seq()),
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        at(seq),
        BrickChanges::uniform(at(seq).seq()),
    )
    .unwrap()
}

fn deliver_snapshot(
    server: &mut LocalServer,
    sub: SubscriptionId,
    approval: net::InterestApproval,
    keys: &[i64],
) {
    server
        .try_send_control(ServerControl::Manifest(
            BatchManifest::new(
                batch(sub, 1),
                BatchChange::Snapshot { at: at(0) },
                approval,
                keys.iter().map(|&x| key(x)).collect(),
            )
            .unwrap(),
        ))
        .unwrap();
    for &x in keys {
        server
            .try_send_chunk(ChunkResult {
                batch: batch(sub, 1),
                update: world_state::ChunkUpdate::full(snapshot(x, 0, 255)),
            })
            .unwrap();
    }
}

fn empty_delta(
    sub: SubscriptionId,
    approval: net::InterestApproval,
    serial: u64,
    base: u64,
    target: u64,
) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(sub, serial),
            BatchChange::Delta {
                base: at(base),
                target: at(target),
            },
            approval,
            Vec::new(),
        )
        .unwrap(),
    )
}

fn view(app: &App) -> &Arc<ConfirmedView> {
    app.world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
}

fn range(
    sub: SubscriptionId,
    approval: net::InterestApproval,
    serial: u64,
    base: u64,
    target: u64,
    required: Vec<ChunkKey>,
    unmaintained: Vec<ChunkKey>,
) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::range(
            batch(sub, serial),
            at(base),
            at(target),
            approval,
            required,
            unmaintained,
        )
        .unwrap(),
    )
}

fn installed(sub: SubscriptionId, serial: u64, fact: u64) -> ClientControl {
    ClientControl::Installed {
        fact: NonZeroU64::new(fact).unwrap(),
        batch: batch(sub, serial),
        discarded: Box::new([]),
    }
}

fn establish(
    app: &mut App,
    server: &mut LocalServer,
    keys: &[i64],
    center: space::ChunkKey,
    display_radius: u32,
) -> (SubscriptionId, net::InterestApproval) {
    let (sub, approval) = request(app, GroupId(0), center, display_radius);
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
    deliver_snapshot(server, sub, approval, keys);
    app.update();
    let now = Instant::now();
    {
        let mut client = session_mut(app);
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(batch(sub, 1)))
        );
    }
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: batch(sub, 1),
            discarded: Box::new([]),
        }
    );
    (sub, approval)
}

// 已采用边界独立于接收、准备、失效采用和丢弃，旧 Arc 保留原完整持有元数据。
#[test]
fn holding_boundary_tracks_only_successful_adoption() {
    let (mut app, mut server) = app(limits(), 8);
    let (sub, approval) = request(&mut app, GroupId(0), key(0), 0);
    assert!(view(&app).holding_boundary().is_none());
    assert_eq!(view(&app).holdings().count(), 0);
    app.update();
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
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
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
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
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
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

// 实际采用与丢弃在真实控制背压下仍按发生顺序报告，丢弃不结束维护。
#[test]
fn installed_and_discarded_facts_preserve_order_under_control_backpressure() {
    let (mut app, mut server) = app(limits(), 1);
    let (sub, approval) = request(&mut app, GroupId(0), key(0), 0);
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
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
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == blocker)
    );
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: batch(sub, 1),
            discarded: Box::new([]),
        }
    );
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: sub,
            keys: vec![key(0)].into_boxed_slice(),
        }
    );
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Cancel(sub)
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: sub,
            keys: vec![key(0)].into_boxed_slice(),
        }
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: batch(sub, 2),
            discarded: Box::new([]),
        }
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: sub,
            keys: vec![key(1)].into_boxed_slice(),
        }
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        installed(sub, 2, 3)
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: batch(sub, 2),
            discarded: Box::new([]),
        }
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
}

fn adopt_and_confirm(app: &mut App, server: &mut LocalServer, sub: SubscriptionId, serial: u64) {
    let now = Instant::now();
    {
        let mut client = session_mut(app);
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(batch(sub, serial)))
        );
    }
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        installed(sub, serial, serial)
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: batch(sub, 2),
            discarded: vec![key(1)].into_boxed_slice(),
        }
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
}
