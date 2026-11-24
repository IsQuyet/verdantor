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
    ServerControl, ServerTransport, SessionId, SubscriptionId, local_connection,
};
use replica::{
    AdoptOutcome, ClientLimits, ClientSession, ConfirmedView, GroupId, ReplicaLimits,
    install_client,
};
use space::ChunkKey;
use voxel::{ChunkData, NaturalId, NaturalSample, VoxelSample};
use world_state::{BrickChanges, ChunkSnapshot, ColumnVersion, GenerationId};

use super::super::fixtures::{
    approval_with_capacity, at, batch, content, count, key, receive_limits, run,
};

pub(super) fn limits() -> ClientLimits {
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

pub(super) fn app(limits: ClientLimits, requests: usize) -> (App, LocalServer) {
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

pub(super) fn session_mut(app: &mut App) -> Mut<'_, ClientSession> {
    app.world_mut().resource_mut::<ClientSession>()
}

pub(super) fn request(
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

pub(super) fn snapshot(x: i64, seq: u64, density: u8) -> ChunkSnapshot {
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

pub(super) fn deliver_snapshot(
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

pub(super) fn empty_delta(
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

pub(super) fn view(app: &App) -> &Arc<ConfirmedView> {
    app.world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
}

pub(super) fn range(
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

pub(super) fn installed(sub: SubscriptionId, serial: u64, fact: u64) -> ClientControl {
    ClientControl::Installed {
        fact: NonZeroU64::new(fact).unwrap(),
        batch: batch(sub, serial),
        discarded: Box::new([]),
    }
}

pub(super) fn establish(
    app: &mut App,
    server: &mut LocalServer,
    keys: &[i64],
    center: space::ChunkKey,
    display_radius: u32,
) -> (SubscriptionId, net::InterestApproval) {
    let (sub, approval) = request(app, GroupId(0), center, display_radius);
    app.update();
    assert!(
        matches!(server.try_receive(receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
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
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: batch(sub, 1),
            discarded: Box::new([]),
        }
    );
    (sub, approval)
}

pub(super) fn adopt_and_confirm(
    app: &mut App,
    server: &mut LocalServer,
    sub: SubscriptionId,
    serial: u64,
) {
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
        server.try_receive(receive_limits()).unwrap(),
        installed(sub, serial, serial)
    );
}
