use std::time::{Duration, Instant};

use bevy_app::App;
use content::ContentChunk;
use net::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, LocalClient, LocalLimits, LocalServer,
    QueueLimits, ServerControl, ServerTransport, SessionId, SubscriptionId, local_connection,
};
use replica::{AdoptOutcome, ClientLimits, ClientSession, GroupId, ReplicaLimits, install_client};
use voxel::{ChunkData, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId};

use super::super::fixtures::{
    approval_with_capacity, at, batch, content, count, key, receive_limits, run,
};

pub(super) fn session() -> SessionId {
    SessionId::new(uuid::Uuid::from_u128(2))
}

pub(super) fn limits() -> ClientLimits {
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

pub(super) fn connection(requests: usize) -> (LocalClient, LocalServer) {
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

pub(super) fn app(limits: ClientLimits, requests: usize) -> (App, LocalServer) {
    let (client, server) = connection(requests);
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(run(), content(), session(), limits, client).unwrap(),
    )
    .unwrap();
    (app, server)
}

pub(super) fn request(app: &mut App, group: GroupId, x: i64) -> SubscriptionId {
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request(group, key(x), 0, 0, 0, 0)
        .unwrap()
}

pub(super) fn manifest(
    sub: SubscriptionId,
    serial: u64,
    change: BatchChange,
    x: i64,
) -> ServerControl {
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

pub(super) fn deliver(server: &mut LocalServer, sub: SubscriptionId, x: i64) {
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

pub(super) fn establish(
    app: &mut App,
    server: &mut LocalServer,
    group: GroupId,
    x: i64,
) -> SubscriptionId {
    let sub = request(app, group, x);
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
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
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Installed { batch: installed, .. } if installed == batch(sub, 1))
    );
    sub
}
