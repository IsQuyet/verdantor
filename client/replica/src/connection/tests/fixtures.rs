use std::{
    num::NonZeroU64,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use net::{
    ClientControl, InterestApproval, InterestOutcome, InterestRequest, InterestResponse,
    ReceiveError, SendRejected, ServerControl, ServerTransport, SessionId, SubscriptionId,
};
use space::{ChunkKey, SpaceId};
use world_state::{RunEpoch, WorldId, WorldRun};

use super::super::session::ClientSession;
use crate::{ClientLimits, GroupId, ReplicaLimits};

pub(super) fn receive_limits() -> net::ReceiveLimits {
    net::ReceiveLimits {
        owned_bytes: NonZeroUsize::new(128 * 1024 * 1024).unwrap(),
        construction_extra_bytes: 0,
    }
}

pub(super) fn test_key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn test_approval(client: &ClientSession, id: GroupId) -> InterestApproval {
    let group = &client.groups[&id];
    let request = group.interest.last_request.unwrap();
    approval_for_request(
        group.replica.subscription(),
        request,
        request.display_radius(),
        request.retention_extra(),
    )
}

pub(super) fn approval_for_request(
    subscription: SubscriptionId,
    request: InterestRequest,
    display_radius: u32,
    retention_extra: u32,
) -> InterestApproval {
    InterestApproval::from_request(subscription, request, display_radius, retention_extra).unwrap()
}

pub(super) fn interest_result(
    subscription: SubscriptionId,
    request: InterestRequest,
    outcome: InterestOutcome,
    approved: Option<InterestApproval>,
) -> ServerControl {
    ServerControl::InterestResult(Box::new(
        InterestResponse::new(subscription, request, outcome, approved).unwrap(),
    ))
}

pub(super) struct SharedLocalClient(pub(super) Arc<std::sync::Mutex<net::LocalClient>>);

pub(super) struct CountedTransport {
    pub(super) inner: net::LocalClient,
    pub(super) reads: Arc<AtomicUsize>,
}

impl net::ClientTransport for CountedTransport {
    fn payload_sharing(&self) -> net::PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
        self.inner.try_send(message)
    }

    fn try_receive_control(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ServerControl, ReceiveError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.try_receive_control(limits)
    }

    fn try_receive_chunk(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<net::ChunkResult, ReceiveError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.try_receive_chunk(limits)
    }
}

impl net::ClientTransport for SharedLocalClient {
    fn payload_sharing(&self) -> net::PayloadSharing {
        self.0.lock().unwrap().payload_sharing()
    }

    fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
        self.0.lock().unwrap().try_send(message)
    }

    fn try_receive_control(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ServerControl, ReceiveError> {
        self.0.lock().unwrap().try_receive_control(limits)
    }

    fn try_receive_chunk(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<net::ChunkResult, ReceiveError> {
        self.0.lock().unwrap().try_receive_chunk(limits)
    }
}

pub(super) fn established_client() -> (ClientSession, net::LocalServer, SubscriptionId, ChunkKey) {
    let min = NonZeroUsize::MIN;
    let count = NonZeroUsize::new(8).unwrap();
    let queue = net::QueueLimits {
        messages: count,
        bytes: NonZeroUsize::new(1_000_000).unwrap(),
    };
    let (transport, mut server) = net::local_connection(net::LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let content = Arc::new(content::compile(&[]).unwrap());
    let replica = ReplicaLimits {
        pending_batches: count,
        chunks_per_batch: NonZeroUsize::new(7).unwrap(),
        staged_chunks: NonZeroUsize::new(11).unwrap(),
        staged_bytes: queue.bytes,
        rebuild_bytes: queue.bytes,
        confirmed_chunks: NonZeroUsize::new(5).unwrap(),
        confirmed_bytes: queue.bytes,
        max_wait: std::time::Duration::from_secs(5),
    };
    let limits = ClientLimits {
        audit: crate::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: min,
        pending_facts: count,
        pending_fact_bytes: queue.bytes,
        receive: net::ReceiveLimits {
            owned_bytes: queue.bytes,
            construction_extra_bytes: 0,
        },
        receive_control: count,
        receive_chunks: count,
        send_control: count,
        resync_attempts: min,
        replica,
    };
    let mut client = ClientSession::new(
        run,
        Arc::clone(&content),
        SessionId::new(uuid::Uuid::from_u128(2)),
        limits,
        transport,
    )
    .unwrap();
    let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let subscription = client.request(GroupId(0), key, 0, 0, 0, 0).unwrap();
    client.send();
    server.try_receive(receive_limits()).unwrap();
    let batch = net::BatchId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::Manifest(
            net::BatchManifest::new(
                batch,
                net::BatchChange::Snapshot {
                    at: world_state::CommitPoint::baseline(run),
                },
                test_approval(&client, GroupId(0)),
                vec![key],
            )
            .unwrap(),
        ))
        .unwrap();
    server
        .try_send_chunk(net::ChunkResult {
            batch,
            update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
                run,
                key,
                world_state::GenerationId::from_hash(blake3::hash(b"fact-exhaustion")),
                content::ContentChunk::new(
                    content,
                    voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                )
                .unwrap(),
            )),
        })
        .unwrap();
    let now = Instant::now();
    client.receive(now);
    let ready = client.prepare(GroupId(0), now).unwrap().unwrap();
    client.adopt(GroupId(0), ready, now).unwrap();
    client.send();
    server.try_receive(receive_limits()).unwrap();
    (client, server, subscription, key)
}

pub(super) fn receive_session_limits(receive: net::ReceiveLimits) -> ClientLimits {
    let count = NonZeroUsize::new;
    let replica = ReplicaLimits {
        pending_batches: count(1).unwrap(),
        chunks_per_batch: count(1).unwrap(),
        staged_chunks: count(1).unwrap(),
        staged_bytes: count(1_000).unwrap(),
        rebuild_bytes: count(1_000).unwrap(),
        confirmed_chunks: count(1).unwrap(),
        confirmed_bytes: count(1_000).unwrap(),
        max_wait: std::time::Duration::from_secs(1),
    };
    ClientLimits {
        audit: crate::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: count(1).unwrap(),
        pending_facts: count(1).unwrap(),
        pending_fact_bytes: count(1_000).unwrap(),
        receive,
        receive_control: count(1).unwrap(),
        receive_chunks: count(1).unwrap(),
        send_control: count(1).unwrap(),
        resync_attempts: count(1).unwrap(),
        replica,
    }
}

pub(super) fn confirmed_shared_client() -> (
    ClientSession,
    net::LocalServer,
    Arc<std::sync::Mutex<net::LocalClient>>,
    SubscriptionId,
) {
    let count = NonZeroUsize::new;
    let queue = net::QueueLimits {
        messages: count(8).unwrap(),
        bytes: count(1_000_000).unwrap(),
    };
    let (transport, mut server) = net::local_connection(net::LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let shared = Arc::new(std::sync::Mutex::new(transport));
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let content = Arc::new(content::compile(&[]).unwrap());
    let replica_limits = ReplicaLimits {
        pending_batches: count(4).unwrap(),
        chunks_per_batch: count(4).unwrap(),
        staged_chunks: count(4).unwrap(),
        staged_bytes: queue.bytes,
        rebuild_bytes: queue.bytes,
        confirmed_chunks: count(4).unwrap(),
        confirmed_bytes: queue.bytes,
        max_wait: std::time::Duration::from_secs(5),
    };
    let limits = ClientLimits {
        audit: crate::ClientAuditLimits::for_replica(replica_limits).unwrap(),
        groups: count(1).unwrap(),
        pending_facts: count(4).unwrap(),
        pending_fact_bytes: queue.bytes,
        receive: receive_limits(),
        receive_control: count(8).unwrap(),
        receive_chunks: count(8).unwrap(),
        send_control: count(8).unwrap(),
        resync_attempts: count(2).unwrap(),
        replica: replica_limits,
    };
    let mut client = ClientSession::new(
        run,
        Arc::clone(&content),
        SessionId::new(uuid::Uuid::from_u128(2)),
        limits,
        SharedLocalClient(Arc::clone(&shared)),
    )
    .unwrap();
    let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let subscription = client.request(GroupId(0), key, 0, 0, 0, 0).unwrap();
    client.send();
    server.try_receive(receive_limits()).unwrap();
    let first_batch = net::BatchId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(ServerControl::Manifest(
            net::BatchManifest::new(
                first_batch,
                net::BatchChange::Snapshot {
                    at: world_state::CommitPoint::baseline(run),
                },
                test_approval(&client, GroupId(0)),
                vec![key],
            )
            .unwrap(),
        ))
        .unwrap();
    server
        .try_send_chunk(net::ChunkResult {
            batch: first_batch,
            update: world_state::ChunkUpdate::full(world_state::ChunkSnapshot::baseline(
                run,
                key,
                world_state::GenerationId::from_hash(blake3::hash(b"confirmed baseline")),
                content::ContentChunk::new(
                    Arc::clone(&content),
                    voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                )
                .unwrap(),
            )),
        })
        .unwrap();
    let now = Instant::now();
    client.receive(now);
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    client.adopt(GroupId(0), candidate, now).unwrap();
    client.send();
    server.try_receive(receive_limits()).unwrap();
    (client, server, shared, subscription)
}

pub(super) fn establish_other_empty_group(
    client: &mut ClientSession,
    server: &mut net::LocalServer,
    key: ChunkKey,
) -> SubscriptionId {
    client.limits.groups = NonZeroUsize::new(2).unwrap();
    let other = client.request(GroupId(1), key, 0, 0, 0, 0).unwrap();
    client.send();
    server.try_receive(receive_limits()).unwrap();
    server
        .try_send_control(ServerControl::Manifest(
            net::BatchManifest::new(
                net::BatchId::new(other, NonZeroU64::MIN),
                net::BatchChange::Snapshot {
                    at: world_state::CommitPoint::baseline(client.run),
                },
                test_approval(client, GroupId(1)),
                Vec::new(),
            )
            .unwrap(),
        ))
        .unwrap();
    client.receive(Instant::now());
    let candidate = client.prepare(GroupId(1), Instant::now()).unwrap().unwrap();
    client.adopt(GroupId(1), candidate, Instant::now()).unwrap();
    client.send();
    server.try_receive(receive_limits()).unwrap();
    other
}
