use std::{
    num::NonZeroU64,
    sync::Arc,
    time::{Duration, Instant},
};

use bevy_app::App;
use content::ContentChunk;
use net::{
    BatchChange, BatchManifest, ChunkResult, LocalLimits, LocalServer, QueueLimits, ServerControl,
    ServerTransport, SessionId, SubscriptionId, local_connection,
};
use replica::{
    ClientLimits, ClientSession, ConfirmedView, GroupId, Replica, ReplicaLimits, install_client,
};
use space::ChunkKey;
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, ChunkUpdate, ColumnVersion};

use super::super::fixtures::{approval, at, batch, content, count, key, receive_limits, run};

pub(super) fn subscription() -> SubscriptionId {
    SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN)
}

pub(super) fn limits() -> ReplicaLimits {
    ReplicaLimits {
        pending_batches: count(8),
        chunks_per_batch: count(8),
        staged_chunks: count(16),
        staged_bytes: count(1_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(8),
        confirmed_bytes: count(1_000_000),
        max_wait: Duration::from_secs(5),
    }
}

pub(super) fn baseline(x: i64) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key(x),
        world_state::GenerationId::from_hash(blake3::hash(b"patch-contract")),
        ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
    )
}

pub(super) fn changed(previous: &ChunkSnapshot, seq: u64, density: u8) -> ChunkSnapshot {
    let first = ChunkIndex::new(0).unwrap();
    let data = ChunkData::from_fn(|index| {
        if index == first {
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), density).unwrap(),
                ..VoxelSample::AIR
            }
        } else {
            previous.data().data().get(index)
        }
    });
    ChunkSnapshot::new(
        previous.key(),
        previous.generation(),
        ContentChunk::new(content(), data).unwrap(),
        [
            ColumnVersion::from_commit(at(seq).seq()),
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        at(seq),
        previous
            .brick_changes()
            .advanced(at(seq).seq(), [1, 0, 0])
            .unwrap(),
    )
    .unwrap()
}

pub(super) fn control(
    sub: SubscriptionId,
    serial: u64,
    change: BatchChange,
    keys: &[ChunkKey],
) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(batch(sub, serial), change, approval(sub), keys.to_vec()).unwrap(),
    )
}

pub(super) fn delta(
    sub: SubscriptionId,
    serial: u64,
    base: u64,
    target: u64,
    keys: &[ChunkKey],
) -> ServerControl {
    control(
        sub,
        serial,
        BatchChange::Delta {
            base: at(base),
            target: at(target),
        },
        keys,
    )
}

pub(super) fn established(
    now: Instant,
    cfg: ReplicaLimits,
    snapshots: &[ChunkSnapshot],
) -> Replica {
    let mut replica = Replica::new(run(), content(), subscription(), cfg);
    replica
        .receive_control(
            control(
                subscription(),
                1,
                BatchChange::Snapshot { at: at(0) },
                &snapshots.iter().map(ChunkSnapshot::key).collect::<Vec<_>>(),
            ),
            now,
        )
        .unwrap();
    for snapshot in snapshots {
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(), 1),
                    update: ChunkUpdate::full(snapshot.clone()),
                },
                now,
            )
            .unwrap();
    }
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    replica
}

pub(super) fn snapshot(view: &ConfirmedView, key: ChunkKey) -> &ChunkSnapshot {
    let Lookup::Known(snapshot) = view.snapshot(key) else {
        panic!("确认区域应持有完整载荷");
    };
    snapshot
}

fn client_limits() -> ClientLimits {
    ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(limits()).unwrap(),
        groups: count(4),
        pending_facts: count(1),
        pending_fact_bytes: count(1_000_000),
        receive: net::ReceiveLimits {
            owned_bytes: count(128 * 1024 * 1024),
            construction_extra_bytes: 0,
        },
        receive_control: count(16),
        receive_chunks: count(16),
        send_control: count(16),
        resync_attempts: count(2),
        replica: limits(),
    }
}

pub(super) fn app(requests: usize) -> (App, LocalServer, SubscriptionId, ChunkSnapshot) {
    let queue = QueueLimits {
        messages: count(16),
        bytes: count(1_000_000),
    };
    let (transport, mut server) = local_connection(LocalLimits {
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
            subscription().session(),
            client_limits(),
            transport,
        )
        .unwrap(),
    )
    .unwrap();
    let sub = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(GroupId(0), key(0), 0, 0, 0, 0)
        .unwrap();
    app.update();
    server.try_receive(receive_limits()).unwrap();
    let base = baseline(0);
    server
        .try_send_control(control(
            sub,
            1,
            BatchChange::Snapshot { at: at(0) },
            &[key(0)],
        ))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 1),
            update: ChunkUpdate::full(base.clone()),
        })
        .unwrap();
    app.update();
    let now = Instant::now();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    server.try_receive(receive_limits()).unwrap();
    (app, server, sub, base)
}

pub(super) fn view(app: &App) -> &Arc<ConfirmedView> {
    app.world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
}
