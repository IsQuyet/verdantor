//! 公共协议构造及进程内通道的顺序、容量、共享和关闭语义。

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
};

use content::{CompiledContent, ContentChunk, compile};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, ClientTransport, LocalLimits,
    ManifestError, PayloadSharing, QueueLimits, ReceiveError, SendError, ServerControl,
    ServerTransport, SessionId, SubscriptionId, local_connection,
};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, ColumnKind, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, CommitPoint, CommitSeq, GenerationId, RunEpoch, StateError, WorldId, WorldRun,
};

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}
fn subscription() -> SubscriptionId {
    SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN)
}
fn batch(serial: u64) -> BatchId {
    BatchId::new(subscription(), NonZeroU64::new(serial).unwrap())
}
fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}
fn queue(messages: usize, bytes: usize) -> QueueLimits {
    QueueLimits {
        messages: NonZeroUsize::new(messages).unwrap(),
        bytes: NonZeroUsize::new(bytes).unwrap(),
    }
}
fn limits(messages: usize, bytes: usize) -> LocalLimits {
    let queue = queue(messages, bytes);
    LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    }
}
fn manifest(serial: u64) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(serial),
            BatchChange::Snapshot {
                at: CommitPoint::baseline(run()),
            },
            vec![key(0)],
        )
        .unwrap(),
    )
}
fn chunk() -> ChunkResult {
    let content: Arc<CompiledContent> = Arc::new(compile(&[]).unwrap());
    let data = ChunkData::from_fn(|index| VoxelSample {
        natural: NaturalSample::new(
            NaturalId(0),
            if index.linear() % 2 == 0 { 128 } else { 255 },
        )
        .unwrap(),
        ..VoxelSample::AIR
    });
    ChunkResult {
        batch: batch(1),
        snapshot: ChunkSnapshot::baseline(
            run(),
            key(0),
            GenerationId::from_hash(blake3::hash(b"test")),
            ContentChunk::new(content, data).unwrap(),
        ),
    }
}

#[test]
fn 清单拒绝重复区域并规范必要集合顺序() {
    let change = BatchChange::Snapshot {
        at: CommitPoint::baseline(run()),
    };
    assert_eq!(
        BatchManifest::new(batch(1), change, vec![key(0), key(0)]),
        Err(ManifestError::DuplicateChunk)
    );
    let manifest = BatchManifest::new(batch(1), change, vec![key(1), key(-1), key(0)]).unwrap();
    assert_eq!(manifest.required(), [key(-1), key(0), key(1)]);
}

#[test]
fn 增量只允许同运行且严格前进() {
    let base = CommitPoint::baseline(run());
    for target in [base, CommitPoint::new(run(), CommitSeq::new(1))] {
        let result = BatchManifest::new(batch(1), BatchChange::Delta { base, target }, vec![]);
        assert_eq!(result.is_ok(), target != base);
    }
    let target = CommitPoint::baseline(WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    });
    assert_eq!(
        BatchManifest::new(batch(1), BatchChange::Delta { base, target }, vec![]),
        Err(ManifestError::State(StateError::RunMismatch)),
    );
}

#[test]
fn 控制流有序且区域可先于清单到达并保留共享存储() {
    let (mut client, mut server) = local_connection(limits(4, 1_000_000));
    assert_eq!(client.payload_sharing(), PayloadSharing::Shared);
    assert_eq!(server.payload_sharing(), PayloadSharing::Shared);
    let original = chunk();
    server.try_send_chunk(original.clone()).unwrap();
    let received = client.try_receive_chunk().unwrap();
    assert!(Arc::ptr_eq(
        original.snapshot.data().content(),
        received.snapshot.data().content()
    ));
    assert!(
        original
            .snapshot
            .data()
            .data()
            .shares_column(received.snapshot.data().data(), ColumnKind::Natural)
    );
    assert!(matches!(
        client.try_receive_control(),
        Err(ReceiveError::Empty)
    ));
    for serial in 1..=4 {
        server.try_send_control(manifest(serial)).unwrap();
    }
    for serial in 1..=4 {
        assert_eq!(client.try_receive_control().unwrap(), manifest(serial));
    }
}

#[test]
fn 慢消费者使发送立即满而不占用其他队列() {
    let (mut client, mut server) = local_connection(limits(1, 1_000_000));
    let (release, held) = std::sync::mpsc::sync_channel(0);
    let consumer = thread::spawn(move || {
        held.recv().unwrap();
        client.try_receive_chunk().unwrap();
        client
    });
    server.try_send_chunk(chunk()).unwrap();
    let rejected = server.try_send_chunk(chunk()).unwrap_err();
    assert!(matches!(rejected, SendError::Full(_)));
    server.try_send_control(manifest(1)).unwrap();
    release.send(()).unwrap();
    let mut client = consumer.join().unwrap();
    server.try_send_chunk(rejected.into_message()).unwrap();
    assert_eq!(client.try_receive_control().unwrap(), manifest(1));
    client.try_receive_chunk().unwrap();
}

#[test]
fn 字节预算独立限制排队总量且出队归还容量() {
    let (mut client, mut server) = local_connection(limits(4, size_of::<ClientControl>()));
    client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap();
    let rejected = client
        .try_send(ClientControl::Resync(subscription()))
        .unwrap_err();
    assert!(matches!(rejected, SendError::Full(_)));
    assert_eq!(
        server.try_receive().unwrap(),
        ClientControl::Cancel(subscription())
    );
    client.try_send(rejected.into_message()).unwrap();
    assert_eq!(
        server.try_receive().unwrap(),
        ClientControl::Resync(subscription())
    );
}

#[test]
fn 单条超限不等待且失败不占容量() {
    let (mut client, mut server) = local_connection(limits(4, size_of::<ServerControl>()));
    let rejected = server.try_send_control(manifest(1)).unwrap_err();
    assert!(matches!(rejected, SendError::TooLarge(_)));
    server
        .try_send_control(ServerControl::Cancelled(batch(1)))
        .unwrap();
    assert_eq!(
        client.try_receive_control().unwrap(),
        ServerControl::Cancelled(batch(1))
    );
}

#[test]
fn 满条目队列的失败也归还预留字节() {
    let (mut client, mut server) = local_connection(limits(1, size_of::<ClientControl>() * 2));
    client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap();
    for _ in 0..10 {
        assert!(matches!(
            client.try_send(ClientControl::Resync(subscription())),
            Err(SendError::Full(_))
        ));
    }
    server.try_receive().unwrap();
    client
        .try_send(ClientControl::Resync(subscription()))
        .unwrap();
    server.try_receive().unwrap();
    client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap();
}

#[test]
fn 接收端退出立即释放排队载荷而发送端仍可存活() {
    let (client, mut server) = local_connection(limits(1, 1_000_000));
    let result = chunk();
    let held = Arc::downgrade(result.snapshot.data().content());
    server.try_send_chunk(result).unwrap();
    assert_eq!(held.strong_count(), 1);
    drop(client);
    assert_eq!(held.strong_count(), 0);
    assert!(matches!(
        server.try_send_chunk(chunk()),
        Err(SendError::Disconnected(_))
    ));
}

#[test]
fn 并发发送与接收端退出后不把无人消费的载荷留给存活发送端() {
    let barrier = Arc::new(std::sync::Barrier::new(2));
    let worker_barrier = Arc::clone(&barrier);
    let (jobs, requests) = std::sync::mpsc::sync_channel::<(net::LocalServer, ChunkResult)>(0);
    let (finished, results) = std::sync::mpsc::sync_channel(0);
    let worker = thread::spawn(move || {
        while let Ok((mut server, result)) = requests.recv() {
            worker_barrier.wait();
            let _ = server.try_send_chunk(result);
            if finished.send(server).is_err() {
                break;
            }
        }
    });
    for round in 0..5000 {
        let (client, server) = local_connection(limits(1, 1_000_000));
        let payload = Arc::new(compile(&[]).unwrap());
        let held = Arc::downgrade(&payload);
        let result = ChunkResult {
            batch: batch(1),
            snapshot: ChunkSnapshot::baseline(
                run(),
                key(0),
                GenerationId::from_hash(blake3::hash(b"race")),
                ContentChunk::new(payload, ChunkData::uniform(VoxelSample::AIR)).unwrap(),
            ),
        };
        jobs.send((server, result)).unwrap();
        barrier.wait();
        drop(client);
        let server = results
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(held.strong_count(), 0, "round={round}");
        drop(server);
    }
    drop(jobs);
    worker.join().unwrap();
}

#[test]
fn 发送端退出后先排空再报告断开且接收端退出归还原消息() {
    let (mut client, mut server) = local_connection(limits(1, 1_000_000));
    server.try_send_control(manifest(1)).unwrap();
    drop(server);
    assert_eq!(client.try_receive_control().unwrap(), manifest(1));
    assert_eq!(
        client.try_receive_control(),
        Err(ReceiveError::Disconnected)
    );
    assert!(matches!(
        client.try_receive_chunk(),
        Err(ReceiveError::Disconnected)
    ));
    let rejected = client
        .try_send(ClientControl::Cancel(subscription()))
        .unwrap_err();
    assert!(matches!(rejected, SendError::Disconnected(_)));
    assert_eq!(
        rejected.into_message(),
        ClientControl::Cancel(subscription())
    );
}
