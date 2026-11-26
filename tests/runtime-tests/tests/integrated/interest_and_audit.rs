use std::{
    sync::{Arc, atomic::Ordering},
    thread,
    time::{Duration, Instant},
};

use bevy_app::{App, Update};
use bevy_ecs::schedule::IntoScheduleConfigs;
use host::{ServerConfig, ServerExitReason, spawn_server};
use net::SubscriptionId;
use replica::{AdoptOutcome, ClientSession, ClientSet, ConnectionStatus, GroupId};
use replication::{ConnectionEnd, ConnectionReceipt};
use voxel::Lookup;
use worldgen::Generator;

use super::{
    fixtures::{
        ASYNC_WAIT, VIEW_GROUP, adopt_ready, await_view, bare_client, client, config, confirmed,
        connection, count, interest_keys, key, pool, run, source, subscribe, subscription,
    },
    transports::{
        AuditEvidence, InterestClientTransport, InterestEvidence, InterestTransport,
        LedgerDriftTransport,
    },
};

fn interest_pair(
    config: &ServerConfig,
) -> (
    App,
    host::ServerHandle,
    Arc<InterestEvidence>,
    ConnectionReceipt,
) {
    let generator = source(false);
    let content = Arc::clone(generator.content());
    let (transport, server) = connection(8);
    let evidence = Arc::new(InterestEvidence::default());
    let handle = spawn_server(*config, generator, pool()).unwrap();
    let receipt = handle
        .acceptor()
        .accept(InterestTransport {
            inner: server,
            evidence: Arc::clone(&evidence),
        })
        .unwrap();
    let app = bare_client(
        InterestClientTransport {
            inner: transport,
            evidence: Arc::clone(&evidence),
        },
        content,
        run(),
        receipt.session(),
    );
    (app, handle, evidence, receipt)
}

#[track_caller]
fn await_interest_result(
    app: &mut App,
    evidence: &InterestEvidence,
    subscription: SubscriptionId,
    version: u64,
) -> net::InterestResponse {
    let started = Instant::now();
    let deadline = started + ASYNC_WAIT;
    loop {
        app.update();
        let client = app.world().resource::<ClientSession>();
        assert_eq!(client.status(), ConnectionStatus::Online);
        // 接收记录只在本次 update 的同步消费路径生成，避免用服务端入队代替客户端处理完成。
        if let Some(response) = evidence
            .received_results
            .lock()
            .unwrap()
            .iter()
            .find(|response| {
                response.subscription() == subscription
                    && response.processed_version().get().get() == version
            })
            .copied()
        {
            return response;
        }
        assert!(
            Instant::now() < deadline,
            "观察结果护栏超限：site={} elapsed={:?} subscription={subscription:?} version={version} received={:?}",
            std::panic::Location::caller(),
            started.elapsed(),
            evidence.received_results.lock().unwrap(),
        );
        thread::sleep(Duration::from_millis(1));
    }
}

// 真实两端周期审计发现逐条事实未暴露的漏删，重建持有账后仅用 Full 补齐缺口并正常采用。
#[test]
fn periodic_audit_repairs_a_silent_held_ledger_drift_between_real_apps() {
    let generator = source(false);
    let (transport, server) = connection(8);
    let evidence = Arc::new(AuditEvidence::default());
    let mut cfg = config();
    cfg.sessions.audit.interval = Duration::from_millis(10);
    cfg.sessions.audit.entries_per_tick_per_connection = count(1);
    cfg.sessions.audit.page_entries = std::num::NonZeroU32::MIN;
    let handle = spawn_server(cfg, Arc::clone(&generator), pool()).unwrap();
    let receipt = handle
        .acceptor()
        .accept(LedgerDriftTransport {
            inner: server,
            evidence: Arc::clone(&evidence),
        })
        .unwrap();
    let sub = subscription(receipt.session(), 1);
    let mut app = client(transport, Arc::clone(generator.content()), sub);
    let keys = interest_keys(key(0), 1);
    subscribe(&mut app, sub, 0, 1);
    await_view(&mut app, VIEW_GROUP, sub, &keys);
    let before = confirmed(&app).holding_boundary().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let result = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .discard(VIEW_GROUP, vec![key(0)]);
        match result {
            Ok(1) => break,
            Err(replica::ClientError::AuditFrozen) => app.update(),
            result => panic!("实际丢弃失败：{result:?}"),
        }
        assert!(Instant::now() < deadline, "审计未在预算内释放丢弃门控");
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(confirmed(&app).held_len(), keys.len() - 1);
    assert_eq!(confirmed(&app).holding_boundary(), Some(before));
    loop {
        app.update();
        let session = app.world().resource::<ClientSession>();
        assert_eq!(session.status(), ConnectionStatus::Online);
        if evidence.full_after_close.load(Ordering::Acquire)
            && confirmed(&app).held_len() == keys.len()
            && confirmed(&app)
                .holding_boundary()
                .is_some_and(|boundary| boundary.batch().serial() > before.batch().serial())
        {
            break;
        }
        assert!(Instant::now() < deadline, "持有账漂移未通过完整审计补齐");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(evidence.pages.load(Ordering::Acquire) >= 2);
    assert!(evidence.dropped.load(Ordering::Acquire));
    assert!(evidence.reconciled.load(Ordering::Acquire));
    assert!(evidence.closed.load(Ordering::Acquire));
    assert_eq!(confirmed(&app).subscription(), sub);
    assert_eq!(confirmed(&app).at(), Some(before.at()));
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 容量拒绝保留有效批准与确认视图；释放其他需求后，同偏好保持合并，明确重试使用新版本获批。
#[test]
fn rejected_interest_preserves_the_view_until_an_explicit_retry_gets_capacity() {
    let mut config = config();
    config.residency.max_interest_work = count(27);
    let (mut app, handle, evidence, receipt) = interest_pair(&config);
    evidence.chunks_open.store(true, Ordering::Release);
    app.add_systems(Update, adopt_ready.in_set(ClientSet::Adopt));
    let sub = subscription(receipt.session(), 1);
    subscribe(&mut app, sub, 0, 0);
    let other_group = GroupId(1);
    let other = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(other_group, key(100), 0, 0, 0, 0)
        .unwrap();
    await_view(&mut app, VIEW_GROUP, sub, &[key(0)]);
    await_view(&mut app, other_group, other, &[key(100)]);
    let old = Arc::clone(confirmed(&app));
    let approved = app
        .world()
        .resource::<ClientSession>()
        .interest_approval(VIEW_GROUP)
        .unwrap();
    subscribe(&mut app, sub, 0, 1);
    let rejected = await_interest_result(&mut app, &evidence, sub, 2);
    assert_eq!(
        rejected.outcome(),
        net::InterestOutcome::Rejected(net::InterestRejection::Capacity)
    );
    assert_eq!(rejected.approved(), Some(approved));
    let client = app.world().resource::<ClientSession>();
    assert_eq!(client.status(), ConnectionStatus::Online);
    assert_eq!(client.interest_approval(VIEW_GROUP), Some(approved));
    assert!(Arc::ptr_eq(&old, confirmed(&app)));
    assert_eq!(confirmed(&app).len(), 1);
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .cancel(other_group)
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while !evidence.cancelled.lock().unwrap().contains(&other) {
        app.update();
        assert!(Instant::now() < deadline, "其他组需求未送达取消");
        thread::sleep(Duration::from_millis(1));
    }
    subscribe(&mut app, sub, 0, 1);
    app.update();
    assert!(Arc::ptr_eq(&old, confirmed(&app)));
    app.world_mut()
        .resource_mut::<ClientSession>()
        .retry_interest(VIEW_GROUP)
        .unwrap();
    let retried = await_interest_result(&mut app, &evidence, sub, 3);
    assert_eq!(retried.outcome(), net::InterestOutcome::Accepted);
    let current = retried.approved().unwrap();
    assert_eq!(current.request_version().get().get(), 3);
    assert_eq!(current.display_radius(), 1);
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(VIEW_GROUP),
        Some(current)
    );
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(0), 1));
    assert!(matches!(old.snapshot(key(0)), Lookup::Known(_)));
    assert!(evidence.results.lock().unwrap().iter().all(|response| {
        response.subscription() != sub || response.processed_version().get().get() <= 3
    }));
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 新批准先到且旧载荷背压时，旧批仍按冻结批准完整采用和 Installed，当前批准始终保持新版。
#[test]
fn an_old_frozen_batch_installs_after_a_new_approval_without_reverting_it() {
    let (mut app, handle, evidence, receipt) = interest_pair(&config());
    let sub = subscription(receipt.session(), 1);
    subscribe(&mut app, sub, 0, 1);
    let deadline = Instant::now() + Duration::from_secs(10);
    let old = loop {
        app.update();
        if let Some(manifest) = evidence.manifests.lock().unwrap().first().cloned() {
            break manifest;
        }
        assert!(Instant::now() < deadline, "旧批未冻结并发送清单");
        thread::sleep(Duration::from_millis(1));
    };
    assert!(!old.required().is_empty());
    subscribe(&mut app, sub, 10, 0);
    let current = await_interest_result(&mut app, &evidence, sub, 2)
        .approved()
        .unwrap();
    assert_eq!(current.center(), key(10));
    assert_eq!(old.approval().center(), key(0));
    assert!(old.required().iter().all(|&key| key != current.center()));
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert!(
            client
                .prepare(VIEW_GROUP, Instant::now())
                .unwrap()
                .is_none()
        );
        assert_eq!(client.replica(VIEW_GROUP).unwrap().confirmed().at(), None);
    }
    assert!(evidence.installed.lock().unwrap().is_empty());
    evidence.chunks_open.store(true, Ordering::Release);
    let candidate = loop {
        app.update();
        if let Some(candidate) = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .prepare(VIEW_GROUP, Instant::now())
            .unwrap()
        {
            break candidate;
        }
        assert!(Instant::now() < deadline, "旧冻结目标未组成完整候选");
        thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(candidate.id(), old.id());
    assert_eq!(candidate.approval(), old.approval());
    assert!(
        old.required()
            .iter()
            .all(|&key| { matches!(candidate.view().snapshot(key), Lookup::Known(_)) })
    );
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.interest_approval(VIEW_GROUP), Some(current));
        assert_eq!(
            client.adopt(VIEW_GROUP, candidate, Instant::now()).unwrap(),
            AdoptOutcome::Applied(old.id())
        );
        assert_eq!(client.interest_approval(VIEW_GROUP), Some(current));
    }
    app.add_systems(Update, adopt_ready.in_set(ClientSet::Adopt));
    await_view(&mut app, VIEW_GROUP, sub, &[key(10)]);
    assert!(evidence.installed.lock().unwrap().contains(&old.id()));
    assert!(
        evidence
            .manifests
            .lock()
            .unwrap()
            .iter()
            .any(|manifest| { manifest.id() != old.id() && manifest.approval() == current })
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(VIEW_GROUP),
        Some(current)
    );
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 往返移动在同一订阅内替换真实目录，已离开区域卸载，持有的旧视图仍可读。
#[test]
fn moving_interest_reuses_subscription_and_preserves_old_view() {
    let generator = source(false);
    let (transport, server) = connection(8);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    let sub = subscription(receipt.session(), 1);
    let mut app = client(transport, Arc::clone(generator.content()), sub);
    subscribe(&mut app, sub, 0, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(0), 1));
    let old = Arc::clone(confirmed(&app));
    subscribe(&mut app, sub, 4, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(4), 1));
    assert!(matches!(
        confirmed(&app).snapshot(key(0)),
        Lookup::NotResident
    ));
    assert!(matches!(old.snapshot(key(0)), Lookup::Known(_)));
    subscribe(&mut app, sub, 0, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(0), 1));
    assert_eq!(generator.calls.lock().unwrap().get(&key(0)), Some(&2));
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(report.ticks > 0);
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(Arc::strong_count(&generator), 1);
}

// 控制通知受阻后仍供给各组的最新需求，合并期间的中间移动。
#[test]
fn blocked_control_delivery_coalesces_moves_and_serves_each_groups_latest_request() {
    let generator = source(false);
    let (transport, server) = connection(1);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    let mut app = client(
        transport,
        Arc::clone(generator.content()),
        subscription(receipt.session(), 1),
    );
    let moving_group = GroupId(10);
    let first = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(moving_group, key(0), 0, 0, 0, 0)
        .unwrap();
    assert_eq!(first, subscription(receipt.session(), 1));
    app.update();
    let mut latest = first;
    for x in 1..=1000 {
        latest = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .request(moving_group, key(x), 0, 0, 0, 0)
            .unwrap();
    }
    let other_group = GroupId(1);
    let other = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(other_group, key(-1), 0, 0, 0, 0)
        .unwrap();
    app.update();
    assert_eq!(app.world().resource::<ClientSession>().group_count(), 2);
    assert_eq!(latest, first);
    await_view(&mut app, moving_group, latest, &[key(1000)]);
    await_view(&mut app, other_group, other, &[key(-1)]);
    assert!(matches!(
        app.world()
            .resource::<ClientSession>()
            .replica(moving_group)
            .unwrap()
            .confirmed()
            .snapshot(key(1000)),
        Lookup::Known(_)
    ));
    let calls = generator.calls.lock().unwrap();
    assert!(
        calls
            .keys()
            .all(|observed| [key(0), key(1000), key(-1)].contains(observed))
    );
    drop(calls);
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}
