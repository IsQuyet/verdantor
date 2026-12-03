use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use net::{ClientTransport, ReceiveError, ServerControl, ServerTransport, SessionId};
use space::{ChunkKey, SpaceId, WorldPos};
use world_state::{RunEpoch, WorldId, WorldRun};

use super::super::session::{ClientSession, ConnectionStatus};
use super::fixtures::{
    CountedTransport, confirmed_shared_client, receive_limits, receive_session_limits,
    test_approval,
};
use crate::{ClientError, ClientFault, ClientLimits, GroupId, ReplicaLimits};

struct ControlsDuringChunk {
    client: net::LocalClient,
    server: net::LocalServer,
    delayed: Option<[ServerControl; 2]>,
}

impl ClientTransport for ControlsDuringChunk {
    fn payload_sharing(&self) -> net::PayloadSharing {
        self.client.payload_sharing()
    }

    fn try_send(
        &mut self,
        message: net::ClientControl,
    ) -> Result<(), net::SendRejected<net::ClientControl>> {
        self.client.try_send(message)
    }

    fn try_receive_control(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ServerControl, ReceiveError> {
        self.client.try_receive_control(limits)
    }

    fn try_receive_chunk(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<net::ChunkResult, ReceiveError> {
        let chunk = self.client.try_receive_chunk(limits)?;
        if let Some(delayed) = self.delayed.take() {
            for control in delayed {
                self.server.try_send_control(control).unwrap();
            }
        }
        Ok(chunk)
    }
}

// 区块接收期间到达的控制事实同帧可见，但前后两次控制接收共用一个上限。
#[test]
fn controls_arriving_during_chunks_use_only_the_remaining_frame_budget() {
    let queue = net::QueueLimits {
        messages: NonZeroUsize::new(3).unwrap(),
        bytes: NonZeroUsize::new(1_000_000).unwrap(),
    };
    let (client, mut server) = net::local_connection(net::LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let session = SessionId::new(uuid::Uuid::from_u128(2));
    let content = Arc::new(content::compile(&[]).unwrap());
    let watermark = |sequence| {
        world_state::SavedWatermark::from_confirmed(world_state::CommitPoint::new(
            run,
            world_state::CommitSeq::new(sequence),
        ))
    };
    server
        .try_send_control(ServerControl::SavedWatermark(watermark(1)))
        .unwrap();
    server
        .try_send_chunk(net::ChunkResult {
            batch: net::BatchId::new(
                net::SubscriptionId::new(session, NonZeroU64::MIN),
                NonZeroU64::MIN,
            ),
            update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
                run,
                ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
                world_state::GenerationId::from_hash(blake3::hash(b"queued chunk")),
                content::ContentChunk::new(
                    Arc::clone(&content),
                    voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                )
                .unwrap(),
            )),
        })
        .unwrap();
    let mut limits = receive_session_limits(receive_limits());
    limits.receive_control = NonZeroUsize::new(2).unwrap();
    let mut session = ClientSession::new(
        run,
        content,
        session,
        limits,
        ControlsDuringChunk {
            client,
            server,
            delayed: Some(
                [2, 3].map(|sequence| ServerControl::SavedWatermark(watermark(sequence))),
            ),
        },
    )
    .unwrap();

    session.receive(Instant::now());
    assert_eq!(session.saved_watermark(), Some(watermark(2)));
    session.receive(Instant::now());
    assert_eq!(session.saved_watermark(), Some(watermark(3)));
}

// 连接构造以同一 checked E+D 模型拒绝溢出，且接纳前不调用任何接收入口。
#[test]
fn constructor_rejects_unrepresentable_receive_limits_before_transport_reads() {
    let (client, _server) = net::local_connection(net::LocalLimits {
        requests: net::QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(1_000).unwrap(),
        },
        control: net::QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(1_000).unwrap(),
        },
        chunks: net::QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(1_000).unwrap(),
        },
    });
    let reads = Arc::new(AtomicUsize::new(0));
    let exact_boundary = net::ReceiveLimits {
        owned_bytes: NonZeroUsize::MIN,
        construction_extra_bytes: usize::MAX - 1,
    };
    assert_eq!(exact_boundary.checked_max_bytes(), Some(usize::MAX));
    assert!(
        ClientSession::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(content::compile(&[]).unwrap()),
            SessionId::new(uuid::Uuid::from_u128(2)),
            receive_session_limits(exact_boundary),
            CountedTransport {
                inner: client,
                reads: Arc::clone(&reads),
            },
        )
        .is_ok()
    );
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    let (client, _server) = net::local_connection(net::LocalLimits {
        requests: net::QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(1_000).unwrap(),
        },
        control: net::QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(1_000).unwrap(),
        },
        chunks: net::QueueLimits {
            messages: NonZeroUsize::MIN,
            bytes: NonZeroUsize::new(1_000).unwrap(),
        },
    });
    let result = ClientSession::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        },
        Arc::new(content::compile(&[]).unwrap()),
        SessionId::new(uuid::Uuid::from_u128(2)),
        receive_session_limits(net::ReceiveLimits {
            owned_bytes: NonZeroUsize::MIN,
            construction_extra_bytes: usize::MAX,
        }),
        CountedTransport {
            inner: client,
            reads: Arc::clone(&reads),
        },
    );
    assert!(matches!(result, Err(ClientError::InvalidReceiveLimits)));
    assert_eq!(reads.load(Ordering::Relaxed), 0);
}

// 接收超限立即终止真实会话，保留完整确认与事实前缀，不读取后续控制或区域消息。
#[test]
fn oversized_receive_terminates_session_without_consuming_following_messages() {
    let (mut client, mut server, shared, subscription) = confirmed_shared_client();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let content = Arc::new(content::compile(&[]).unwrap());
    let confirmed_at = client.replica(GroupId(0)).unwrap().confirmed().at();
    let fact_prefix = client.fact_prefix();
    client.limits.receive.owned_bytes =
        NonZeroUsize::new(std::mem::size_of::<ServerControl>()).unwrap();
    let oversized_batch = net::BatchId::new(subscription, NonZeroU64::new(2).unwrap());
    server
        .try_send_control(ServerControl::Manifest(
            net::BatchManifest::new(
                oversized_batch,
                net::BatchChange::Snapshot {
                    at: world_state::CommitPoint::baseline(run),
                },
                test_approval(&client, GroupId(0)),
                vec![ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap()],
            )
            .unwrap(),
        ))
        .unwrap();
    let following_control = ServerControl::Cancelled(oversized_batch);
    server.try_send_control(following_control.clone()).unwrap();
    let following_chunk = net::ChunkResult {
        batch: oversized_batch,
        update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
            run,
            ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap(),
            world_state::GenerationId::from_hash(blake3::hash(b"following chunk")),
            content::ContentChunk::new(content, voxel::ChunkData::uniform(voxel::VoxelSample::AIR))
                .unwrap(),
        )),
    };
    server.try_send_chunk(following_chunk.clone()).unwrap();

    client.receive(Instant::now());

    assert_eq!(
        client.status(),
        ConnectionStatus::Failed(ClientFault::MessageTooLarge)
    );
    assert_eq!(
        client.replica(GroupId(0)).unwrap().confirmed().at(),
        confirmed_at
    );
    assert_eq!(client.fact_prefix(), fact_prefix);
    let mut transport = shared.lock().unwrap();
    assert_eq!(
        transport.try_receive_control(receive_limits()).unwrap(),
        following_control
    );
    let received_chunk = transport.try_receive_chunk(receive_limits()).unwrap();
    assert_eq!(received_chunk.batch, following_chunk.batch);
    assert_eq!(received_chunk.update, following_chunk.update);
}

// 接收区域超限立即终止连接，未读取后继区域消息。
#[test]
fn oversized_chunk_terminates_session_without_consuming_following_chunks() {
    let (mut client, mut server, shared, subscription) = confirmed_shared_client();
    let confirmed_at = client.replica(GroupId(0)).unwrap().confirmed().at();
    let fact_prefix = client.fact_prefix();
    let key = client
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
        .snapshot(ChunkKey::new(SpaceId(1), [0; 3]).unwrap());
    let voxel::Lookup::Known(snapshot) = key else {
        panic!("已确认视图应含测试区域");
    };
    let chunk = net::ChunkResult {
        batch: net::BatchId::new(subscription, NonZeroU64::new(2).unwrap()),
        update: world_state::ChunkUpdate::full(snapshot.clone()),
    };
    let charge = std::mem::size_of::<net::ChunkResult>() + chunk.update.memory_usage().heap_bytes;
    client.limits.receive.owned_bytes = NonZeroUsize::new(charge - 1).unwrap();
    server.try_send_chunk(chunk.clone()).unwrap();
    server.try_send_chunk(chunk.clone()).unwrap();

    client.receive(Instant::now());

    assert_eq!(
        client.status(),
        ConnectionStatus::Failed(ClientFault::MessageTooLarge)
    );
    assert_eq!(
        client.replica(GroupId(0)).unwrap().confirmed().at(),
        confirmed_at
    );
    assert_eq!(client.fact_prefix(), fact_prefix);
    let mut transport = shared.lock().unwrap();
    let received = transport.try_receive_chunk(receive_limits()).unwrap();
    assert_eq!(received.batch, chunk.batch);
    assert_eq!(received.update, chunk.update);
    assert!(matches!(
        transport.try_receive_chunk(receive_limits()),
        Err(ReceiveError::Empty)
    ));
}

// 最后一个订阅号可使用且耗尽后保留原需求而不回绕。
#[test]
fn final_subscription_id_is_usable_and_exhaustion_preserves_interest_without_wrapping() {
    let min = NonZeroUsize::MIN;
    let queue = net::QueueLimits {
        messages: min,
        bytes: min,
    };
    let (transport, _server) = net::local_connection(net::LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let replica = ReplicaLimits {
        pending_batches: min,
        chunks_per_batch: min,
        staged_chunks: min,
        staged_bytes: min,
        rebuild_bytes: min,
        confirmed_chunks: min,
        confirmed_bytes: min,
        max_wait: std::time::Duration::from_secs(1),
    };
    let limits = ClientLimits {
        audit: crate::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: min,
        pending_facts: min,
        pending_fact_bytes: NonZeroUsize::new(1_000_000).unwrap(),
        receive: net::ReceiveLimits {
            owned_bytes: NonZeroUsize::new(128 * 1024 * 1024).unwrap(),
            construction_extra_bytes: 0,
        },
        receive_control: min,
        receive_chunks: min,
        send_control: min,
        resync_attempts: min,
        replica,
    };
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let mut client = ClientSession::new(
        run,
        Arc::new(content::compile(&[]).unwrap()),
        SessionId::new(uuid::Uuid::from_u128(2)),
        limits,
        transport,
    )
    .unwrap();
    client.next_serial = Some(NonZeroU64::MAX);
    let pos = WorldPos::new(SpaceId(1), [0; 3]);
    let center = ChunkKey::containing(pos);
    let last = client.request(GroupId(0), center, 0, 0, 0, 0).unwrap();
    assert_eq!(last.serial(), NonZeroU64::MAX);
    assert_eq!(client.request(GroupId(0), center, 0, 0, 0, 1), Ok(last));
    assert!(client.cancel(GroupId(0)));
    assert_eq!(
        client.request(GroupId(0), center, 0, 0, 0, 0),
        Err(ClientError::CounterExhausted)
    );
    assert_eq!(client.group_count(), 0);
    assert_eq!(client.status(), ConnectionStatus::Online);
}
