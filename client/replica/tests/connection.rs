//! 客户端 App 驱动中的最新需求合并、组路由、恢复和连接失效。

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use bevy_app::App;
use content::{CompiledContent, ContentChunk, compile};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, ClientTransport, LocalClient,
    LocalLimits, LocalServer, PayloadSharing, QueueLimits, ReceiveError, SendError, ServerControl,
    ServerTransport, SessionId, SubscriptionId, local_connection,
};
use replica::{
    AdoptOutcome, ClientError, ClientFault, ClientLimits, ClientSession, ConnectionStatus, GroupId,
    ReplicaError, ReplicaLimits, SyncState, install_client,
};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{
    ChunkSnapshot, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}
fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}
fn session() -> SessionId {
    SessionId::new(uuid::Uuid::from_u128(2))
}
fn content() -> Arc<CompiledContent> {
    Arc::new(compile(&[]).unwrap())
}
fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}
fn bounds(x: i64) -> VoxelBox {
    VoxelBox::new(key(x).origin(), RegionId::from(key(x)).max_inclusive()).unwrap()
}
fn at(seq: u64) -> CommitPoint {
    CommitPoint::new(run(), CommitSeq::new(seq))
}
fn batch(sub: SubscriptionId, serial: u64) -> BatchId {
    BatchId::new(sub, NonZeroU64::new(serial).unwrap())
}
fn limits() -> ClientLimits {
    ClientLimits {
        groups: count(4),
        receive_control: count(8),
        receive_chunks: count(8),
        send_control: count(8),
        resync_attempts: count(2),
        replica: ReplicaLimits {
            pending_batches: count(8),
            chunks_per_batch: count(8),
            staged_chunks: count(16),
            staged_bytes: count(1_000_000),
            confirmed_chunks: count(8),
            confirmed_bytes: count(1_000_000),
            max_wait: Duration::from_secs(5),
        },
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
        ClientSession::new(run(), content(), session(), limits, client),
    )
    .unwrap();
    (app, server)
}
fn request(app: &mut App, group: GroupId, x: i64) -> SubscriptionId {
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request(group, bounds(x), bounds(x), 0)
        .unwrap()
}
fn manifest(sub: SubscriptionId, serial: u64, change: BatchChange, x: i64) -> ServerControl {
    ServerControl::Manifest(BatchManifest::new(batch(sub, serial), change, vec![key(x)]).unwrap())
}
fn deliver(server: &mut LocalServer, sub: SubscriptionId, x: i64) {
    server
        .try_send_control(manifest(sub, 1, BatchChange::Snapshot { at: at(0) }, x))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 1),
            snapshot: ChunkSnapshot::baseline(
                run(),
                key(x),
                GenerationId::from_hash(blake3::hash(b"client")),
                ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
            ),
        })
        .unwrap();
}
fn establish(app: &mut App, server: &mut LocalServer, group: GroupId, x: i64) -> SubscriptionId {
    let sub = request(app, group, x);
    app.update();
    assert!(
        matches!(server.try_receive().unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
    deliver(server, sub, x);
    app.update();
    let now = Instant::now();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let candidate = client.prepare(group, now).unwrap().unwrap();
    assert!(matches!(
        client.adopt(group, candidate, now).unwrap(),
        AdoptOutcome::Applied(_)
    ));
    sub
}

#[test]
fn 接收系统不替代应用的完整候选采用屏障() {
    let (mut app, mut server) = app(limits(), 8);
    let sub = request(&mut app, GroupId(0), 0);
    app.update();
    server.try_receive().unwrap();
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

#[test]
fn 控制背压下合并千次移动且按全局分配顺序发送各组最新需求() {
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
        matches!(server.try_receive().unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == first)
    );
    app.update();
    assert_eq!(server.try_receive().unwrap(), ClientControl::Cancel(first));
    app.update();
    assert!(
        matches!(server.try_receive().unwrap(), ClientControl::Subscribe { subscription, load, .. } if subscription == latest && load == bounds(1000))
    );
    app.update();
    assert!(
        matches!(server.try_receive().unwrap(), ClientControl::Subscribe { subscription, load, .. } if subscription == other && load == bounds(-1))
    );
    app.update();
    assert_eq!(server.try_receive(), Err(ReceiveError::Empty));
    deliver(&mut server, first, 0);
    app.update();
    let client = app.world().resource::<ClientSession>();
    assert_eq!(client.replica(GroupId(10)).unwrap().subscription(), latest);
    assert_eq!(
        client.replica(GroupId(10)).unwrap().stats().pending_batches,
        0
    );
}

#[test]
fn 相同需求不分配新身份且局部变更不作废其他组候选() {
    let (mut app, mut server) = app(limits(), 8);
    let left = establish(&mut app, &mut server, GroupId(0), 0);
    let right = request(&mut app, GroupId(1), 1);
    app.update();
    server.try_receive().unwrap();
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
    assert_ne!(next, left);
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

#[test]
fn 取消目录受组数预算约束且取消接纳后可接收新组() {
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
            app.world_mut().resource_mut::<ClientSession>().request(
                GroupId(1),
                bounds(1),
                bounds(1),
                0
            ),
            Err(ClientError::GroupLimit)
        );
    }
    assert_eq!(app.world().resource::<ClientSession>().group_count(), 1);
    server.try_receive().unwrap();
    app.update();
    assert_eq!(app.world().resource::<ClientSession>().group_count(), 0);
    let next = request(&mut app, GroupId(1), 1);
    app.update();
    assert_eq!(server.try_receive().unwrap(), ClientControl::Cancel(first));
    app.update();
    assert!(
        matches!(server.try_receive().unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == next)
    );
}

#[test]
fn 错误基底只为相关组重建快照且采用前保留旧视图() {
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
    assert_eq!(server.try_receive().unwrap(), ClientControl::Resync(left));
    let ClientControl::Subscribe {
        subscription: next, ..
    } = server.try_receive().unwrap()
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

#[test]
fn 连续恢复失败按预算结束连接而不无限创建订阅() {
    let cfg = limits();
    let (mut app, mut server) = app(cfg, 8);
    let mut sub = request(&mut app, GroupId(0), 0);
    app.update();
    server.try_receive().unwrap();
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
            assert_eq!(server.try_receive().unwrap(), ClientControl::Resync(sub));
            let ClientControl::Subscribe { subscription, .. } = server.try_receive().unwrap()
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
    assert_eq!(server.try_receive(), Err(ReceiveError::Disconnected));
}

#[test]
fn 非法来源明确结束连接并保留最后完整确认() {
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
            snapshot: ChunkSnapshot::baseline(
                WorldRun {
                    epoch: run().epoch.next().unwrap(),
                    ..run()
                },
                key(0),
                GenerationId::from_hash(blake3::hash(b"other")),
                ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
            ),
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

#[test]
fn 安装与范围校验不会覆盖现有连接或需求() {
    let (mut app, mut server) = app(limits(), 8);
    let first = request(&mut app, GroupId(0), 0);
    assert_eq!(
        app.world_mut().resource_mut::<ClientSession>().request(
            GroupId(0),
            bounds(0),
            bounds(1),
            0
        ),
        Err(ClientError::InvalidRetention)
    );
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
            ClientSession::new(run(), content(), session(), limits(), transport)
        ),
        Err(ClientError::AlreadyInstalled)
    );
    app.update();
    assert!(
        matches!(server.try_receive().unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == first)
    );
    assert_eq!(server.try_receive(), Err(ReceiveError::Empty));
}

struct DisconnectOnSend {
    inner: LocalClient,
    failed: Arc<AtomicBool>,
}
impl ClientTransport for DisconnectOnSend {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }
    fn try_send(&mut self, message: ClientControl) -> Result<(), SendError<ClientControl>> {
        if self.failed.load(Ordering::Acquire) {
            Err(SendError::Disconnected(message))
        } else {
            self.inner.try_send(message)
        }
    }
    fn try_receive_control(&mut self) -> Result<ServerControl, ReceiveError> {
        self.inner.try_receive_control()
    }
    fn try_receive_chunk(&mut self) -> Result<ChunkResult, ReceiveError> {
        self.inner.try_receive_chunk()
    }
}

#[test]
fn 发送时发现断开也会作废全部在途候选而非只改连接标志() {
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
        ),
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
    assert_ne!(next, sub);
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
