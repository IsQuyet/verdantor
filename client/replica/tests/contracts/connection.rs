//! 客户端 App 驱动中的最新需求合并、组路由、恢复和连接失效。

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use bevy_app::App;
use content::ContentChunk;
use net::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, ClientTransport, LocalClient,
    LocalLimits, LocalServer, PayloadSharing, QueueLimits, ReceiveError, SendRejected,
    ServerControl, ServerTransport, SessionId, SubscriptionId, local_connection,
};
use replica::{
    AdoptOutcome, ClientError, ClientFault, ClientLimits, ClientSession, ConnectionStatus, GroupId,
    ReplicaError, ReplicaLimits, SyncState, install_client,
};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, WorldRun};

use super::fixtures::{approval_with_capacity, at, batch, content, count, key, run};

fn session() -> SessionId {
    SessionId::new(uuid::Uuid::from_u128(2))
}

fn limits() -> ClientLimits {
    let replica = ReplicaLimits {
        pending_batches: count(8),
        chunks_per_batch: count(8),
        staged_chunks: count(16),
        staged_bytes: count(1_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(8),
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
        receive_chunks: count(8),
        send_control: count(8),
        resync_attempts: count(2),
        replica,
    }
}

fn connection(requests: usize) -> (LocalClient, LocalServer) {
    let queue = QueueLimits {
        messages: count(8),
        bytes: count(1_000_000),
    };
    local_connection(LocalLimits {
        requests: QueueLimits {
            messages: count(requests),
            ..queue
        },
        control: queue,
        chunks: queue,
    })
}

fn app(limits: ClientLimits, requests: usize) -> (App, LocalServer) {
    let (client, server) = connection(requests);
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(run(), content(), session(), limits, client).unwrap(),
    )
    .unwrap();
    (app, server)
}

fn request(app: &mut App, group: GroupId, x: i64) -> SubscriptionId {
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request(group, key(x), 0, 0, 0, 0)
        .unwrap()
}

fn manifest(sub: SubscriptionId, serial: u64, change: BatchChange, x: i64) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(sub, serial),
            change,
            approval_with_capacity(sub, key(x), 0, 8, 8, 16),
            vec![key(x)],
        )
        .unwrap(),
    )
}

fn deliver(server: &mut LocalServer, sub: SubscriptionId, x: i64) {
    server
        .try_send_control(manifest(sub, 1, BatchChange::Snapshot { at: at(0) }, x))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 1),
            update: world_state::ChunkUpdate::full(ChunkSnapshot::baseline(
                run(),
                key(x),
                GenerationId::from_hash(blake3::hash(b"client")),
                ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
            )),
        })
        .unwrap();
}

fn establish(app: &mut App, server: &mut LocalServer, group: GroupId, x: i64) -> SubscriptionId {
    let sub = request(app, group, x);
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
    deliver(server, sub, x);
    app.update();
    let now = Instant::now();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(group, now).unwrap().unwrap();
        assert!(matches!(
            client.adopt(group, candidate, now).unwrap(),
            AdoptOutcome::Applied(_)
        ));
    }
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Installed { batch: installed, .. } if installed == batch(sub, 1))
    );
    sub
}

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
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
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
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
    deliver(&mut server, sub, 0);
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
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
        server.try_receive(super::fixtures::receive_limits()),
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
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == other)
    );
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed {
            fact: std::num::NonZeroU64::MIN,
            batch: batch(sub, 1),
            discarded: Box::new([]),
        }
    );
    app.update();
    assert_eq!(next, sub);
    assert!(matches!(
        server.try_receive(super::fixtures::receive_limits()).unwrap(),
        ClientControl::UpdateInterest { subscription, request }
            if subscription == sub
                && request.version().get().get() == 2
                && request.center() == key(2)
    ));
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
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
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == first)
    );
    app.update();
    assert_eq!(latest, first);
    assert!(matches!(
        server.try_receive(super::fixtures::receive_limits()).unwrap(),
        ClientControl::UpdateInterest { subscription, request }
            if subscription == first
                && request.version().get().get() == 2
                && request.center() == key(1000)
    ));
    app.update();
    assert!(matches!(
        server.try_receive(super::fixtures::receive_limits()).unwrap(),
        ClientControl::Subscribe { subscription, request }
            if subscription == other
                && request.version().get().get() == 1
                && request.center() == key(-1)
    ));
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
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
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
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
    let cfg = ClientLimits {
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
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
    app.update();
    assert_eq!(app.world().resource::<ClientSession>().group_count(), 0);
    let next = request(&mut app, GroupId(1), 1);
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Cancel(first)
    );
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == next)
    );
}

// 错误基底只为相关组重建快照且采用前保留旧视图。
#[test]
fn base_mismatch_resnapshots_only_the_affected_group_and_preserves_view_until_adoption() {
    let (mut app, mut server) = app(limits(), 8);
    let left = establish(&mut app, &mut server, GroupId(0), 0);
    let right = establish(&mut app, &mut server, GroupId(1), 1);
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    server
        .try_send_control(manifest(
            left,
            2,
            BatchChange::Delta {
                base: at(7),
                target: at(8),
            },
            0,
        ))
        .unwrap();
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Resync(left)
    );
    let ClientControl::Subscribe {
        subscription: next, ..
    } = server
        .try_receive(super::fixtures::receive_limits())
        .unwrap()
    else {
        panic!("新完整快照需求");
    };
    let client = app.world().resource::<ClientSession>();
    assert_ne!(next, left);
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
    assert_eq!(client.replica(GroupId(1)).unwrap().subscription(), right);
    assert_eq!(
        client.replica(GroupId(1)).unwrap().state(),
        SyncState::Following
    );
}

// 连续恢复失败按预算结束连接而不无限创建订阅。
#[test]
fn repeated_recovery_failures_end_connection_at_budget_without_unbounded_subscriptions() {
    let cfg = limits();
    let (mut app, mut server) = app(cfg, 8);
    let mut sub = request(&mut app, GroupId(0), 0);
    app.update();
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
    for attempt in 0..=cfg.resync_attempts.get() {
        server
            .try_send_control(manifest(sub, 1, BatchChange::Snapshot { at: at(0) }, 0))
            .unwrap();
        app.update();
        let expired = Instant::now() + Duration::from_secs(10);
        assert!(matches!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .prepare(GroupId(0), expired),
            Err(ReplicaError::TimedOut)
        ));
        app.update();
        if attempt < cfg.resync_attempts.get() {
            assert_eq!(
                server
                    .try_receive(super::fixtures::receive_limits())
                    .unwrap(),
                ClientControl::Resync(sub)
            );
            let ClientControl::Subscribe { subscription, .. } = server
                .try_receive(super::fixtures::receive_limits())
                .unwrap()
            else {
                panic!("恢复请求");
            };
            sub = subscription;
        }
    }
    let client = app.world().resource::<ClientSession>();
    assert_eq!(
        client.status(),
        ConnectionStatus::Failed(ClientFault::ResyncLimit { group: GroupId(0) })
    );
    assert_eq!(client.group_count(), 1);
    assert!(client.replica(GroupId(0)).unwrap().confirmed().is_empty());
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Disconnected)
    );
}

// 非法来源明确结束连接并保留最后完整确认。
#[test]
fn invalid_sources_fail_connection_and_preserve_last_complete_confirmation() {
    let (mut app, mut server) = app(limits(), 8);
    let sub = establish(&mut app, &mut server, GroupId(0), 0);
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    server
        .try_send_control(manifest(
            sub,
            2,
            BatchChange::Delta {
                base: at(0),
                target: at(1),
            },
            0,
        ))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: world_state::ChunkUpdate::full(ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                key(0),
                GenerationId::from_hash(blake3::hash(b"other")),
                ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
            )),
        })
        .unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let expected = ConnectionStatus::Failed(ClientFault::Replica {
        group: GroupId(0),
        error: ReplicaError::SourceMismatch,
    });
    assert_eq!(client.status(), expected);
    client.disconnect();
    assert_eq!(client.status(), expected);
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
}

// 重复安装不会覆盖现有连接或已接纳需求。
#[test]
fn repeated_installation_preserves_existing_connection_and_requests() {
    let (mut app, mut server) = app(limits(), 8);
    let first = request(&mut app, GroupId(0), 0);
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .subscription(),
        first
    );
    let (transport, _) = connection(8);
    assert_eq!(
        install_client(
            &mut app,
            ClientSession::new(run(), content(), session(), limits(), transport).unwrap()
        ),
        Err(ClientError::AlreadyInstalled)
    );
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == first)
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
}

struct DisconnectOnSend {
    inner: LocalClient,
    failed: Arc<AtomicBool>,
}

impl ClientTransport for DisconnectOnSend {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }
    fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
        if self.failed.load(Ordering::Acquire) {
            Err(SendRejected::Disconnected(message))
        } else {
            self.inner.try_send(message)
        }
    }
    fn try_receive_control(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ServerControl, ReceiveError> {
        self.inner.try_receive_control(limits)
    }
    fn try_receive_chunk(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ChunkResult, ReceiveError> {
        self.inner.try_receive_chunk(limits)
    }
}

// 发送时发现断开也会作废全部在途候选而非只改连接标志。
#[test]
fn disconnect_on_send_invalidates_inflight_candidates_not_only_connection_status() {
    let (transport, mut server) = connection(8);
    let failed = Arc::new(AtomicBool::new(false));
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(
            run(),
            content(),
            session(),
            limits(),
            DisconnectOnSend {
                inner: transport,
                failed: Arc::clone(&failed),
            },
        )
        .unwrap(),
    )
    .unwrap();
    let sub = establish(&mut app, &mut server, GroupId(0), 0);
    let old = Arc::clone(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed(),
    );
    let next = request(&mut app, GroupId(0), 1);
    assert_eq!(next, sub);
    failed.store(true, Ordering::Release);
    app.update();
    let client = app.world().resource::<ClientSession>();
    assert_eq!(client.status(), ConnectionStatus::Disconnected);
    assert_eq!(
        client.replica(GroupId(0)).unwrap().state(),
        SyncState::NeedsResync
    );
    assert!(Arc::ptr_eq(
        client.replica(GroupId(0)).unwrap().confirmed(),
        &old
    ));
    assert!(matches!(
        client
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .snapshot(key(0)),
        Lookup::Known(_)
    ));
}
