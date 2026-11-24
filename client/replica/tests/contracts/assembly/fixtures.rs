use std::{
    num::NonZeroU64,
    time::{Duration, Instant},
};

use content::ContentChunk;
use net::{BatchChange, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, ColumnVersion, CommitSeq, GenerationId};

use super::super::fixtures::{approval, at, batch, content, count, key, run};

pub(super) fn subscription(serial: u64) -> SubscriptionId {
    SubscriptionId::new(
        SessionId::new(uuid::Uuid::from_u128(2)),
        NonZeroU64::new(serial).unwrap(),
    )
}

pub(super) fn limits() -> ReplicaLimits {
    ReplicaLimits {
        pending_batches: count(16),
        chunks_per_batch: count(8),
        staged_chunks: count(64),
        staged_bytes: count(1_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(8),
        confirmed_bytes: count(1_000_000),
        max_wait: Duration::from_secs(5),
    }
}

pub(super) fn replica() -> Replica {
    Replica::new(run(), content(), subscription(1), limits())
}

pub(super) fn manifest(
    sub: SubscriptionId,
    serial: u64,
    change: BatchChange,
    keys: &[i64],
) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(sub, serial),
            change,
            approval(sub),
            keys.iter().map(|&x| key(x)).collect(),
        )
        .unwrap(),
    )
}

pub(super) fn snapshot(x: i64, seq: u64, density: u8) -> ChunkSnapshot {
    let data = ChunkData::uniform(VoxelSample {
        natural: NaturalSample::new(NaturalId(0), density).unwrap(),
        ..VoxelSample::AIR
    });
    ChunkSnapshot::new(
        key(x),
        GenerationId::from_hash(blake3::hash(b"replica-test")),
        ContentChunk::new(content(), data).unwrap(),
        [
            if density == 255 {
                ColumnVersion::BASELINE
            } else {
                ColumnVersion::from_commit(CommitSeq::new(seq))
            },
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        at(seq),
        world_state::BrickChanges::uniform((at(seq)).seq()),
    )
    .unwrap()
}

pub(super) fn packet(
    sub: SubscriptionId,
    serial: u64,
    x: i64,
    seq: u64,
    density: u8,
) -> ChunkResult {
    ChunkResult {
        batch: batch(sub, serial),
        update: world_state::ChunkUpdate::full(snapshot(x, seq, density)),
    }
}

pub(super) fn density(view: &ConfirmedView, x: i64) -> Option<u8> {
    match view.snapshot(key(x)) {
        Lookup::Known(snapshot) => Some(
            snapshot
                .data()
                .data()
                .get(ChunkIndex::new(0).unwrap())
                .natural
                .density(),
        ),
        Lookup::NotResident => None,
    }
}

pub(super) fn established(now: Instant) -> Replica {
    let mut replica = replica();
    replica
        .receive_control(
            manifest(
                subscription(1),
                1,
                BatchChange::Snapshot { at: at(0) },
                &[0, 1],
            ),
            now,
        )
        .unwrap();
    for x in [0, 1] {
        replica
            .receive_chunk(packet(subscription(1), 1, x, 0, 255), now)
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    replica
}
