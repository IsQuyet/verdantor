use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use content::{ContentChunk, compile};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, InterestApproval, InterestCapacity,
    InterestRequest, InterestVersion, ServerControl, SessionId, SubscriptionId,
};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkResolvePlan, ChunkSnapshot, ChunkUpdate, CommitPoint, GenerationId, RunEpoch, WorldId,
    WorldRun,
};

use super::super::{
    chunk::{PendingChunk, PendingPayload},
    pending::Pending,
    replica::Replica,
};
use crate::ReplicaLimits;

#[cfg(feature = "profiling")]
#[derive(Clone)]
pub(super) struct ProfilingCapture(pub(super) Arc<std::sync::Mutex<Vec<String>>>);

#[cfg(feature = "profiling")]
impl<S> tracing_subscriber::Layer<S> for ProfilingCapture
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
{
    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        _id: &tracing::span::Id,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        use tracing::field::Visit;

        #[derive(Default)]
        struct Fields(String);
        impl Visit for Fields {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                use std::fmt::Write as _;
                let _ = write!(self.0, "{}={value:?};", field.name());
            }
        }

        let mut fields = Fields::default();
        attrs.record(&mut fields);
        self.0.lock().unwrap().push(format!(
            "span:{}:{}:{}",
            attrs.metadata().target(),
            attrs.metadata().name(),
            fields.0,
        ));
    }
}

thread_local! {
    pub(in crate::assembly) static CANDIDATE_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn subscription(serial: u64) -> SubscriptionId {
    SubscriptionId::new(
        SessionId::new(uuid::Uuid::from_u128(2)),
        NonZeroU64::new(serial).unwrap(),
    )
}

pub(super) fn batch(subscription: SubscriptionId, serial: u64) -> BatchId {
    BatchId::new(subscription, NonZeroU64::new(serial).unwrap())
}

pub(super) fn approval(subscription: SubscriptionId) -> InterestApproval {
    let request = InterestRequest::new(
        InterestVersion::new(NonZeroU64::MIN),
        key(0),
        0,
        0,
        0,
        0,
        InterestCapacity::new(8, 8, 16),
    );
    InterestApproval::from_request(subscription, request, 0, 0).unwrap()
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn snapshot(x: i64, mixed: bool) -> ChunkSnapshot {
    let data = ChunkData::from_fn(|index| {
        if mixed && index == ChunkIndex::new(0).unwrap() {
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                ..VoxelSample::AIR
            }
        } else {
            VoxelSample::AIR
        }
    });
    ChunkSnapshot::baseline(
        run(),
        key(x),
        GenerationId::from_hash(blake3::hash(b"pending-accounting")),
        ContentChunk::new(Arc::new(compile(&[]).unwrap()), data).unwrap(),
    )
}

pub(super) fn manifest(subscription: SubscriptionId, serial: u64, keys: &[i64]) -> BatchManifest {
    BatchManifest::new(
        batch(subscription, serial),
        BatchChange::Snapshot {
            at: CommitPoint::baseline(run()),
        },
        approval(subscription),
        keys.iter().map(|&x| key(x)).collect(),
    )
    .unwrap()
}

// 独立从权威容器重算原计费口径，不调用任何派生计费方法。
pub(super) fn recomputed_bytes(pending: &Pending) -> usize {
    let metadata = pending
        .manifest
        .as_ref()
        .map_or(0, BatchManifest::heap_bytes);
    pending
        .chunks
        .values()
        .fold(size_of::<Pending>() + metadata, |bytes, chunk| {
            bytes
                + size_of::<(ChunkKey, PendingChunk)>()
                + match &chunk.payload {
                    PendingPayload::Full { target, snapshot } => {
                        target.memory_usage().heap_bytes
                            + snapshot.data().data().memory_usage().heap_bytes
                            + snapshot.brick_changes().memory_usage().heap_bytes
                    }
                    PendingPayload::Patch { update, ready, .. } => {
                        update.as_ref().map_or_else(
                            || {
                                chunk
                                    .target
                                    .as_ref()
                                    .map_or(0, |target| target.memory_usage().heap_bytes)
                            },
                            |update| update.memory_usage().heap_bytes,
                        ) + ready
                            .as_ref()
                            .map_or(0, |snapshot| snapshot.memory_usage().heap_bytes)
                    }
                    PendingPayload::Cached { target } => target.memory_usage().heap_bytes,
                }
        })
}

pub(super) fn assert_accounting(replica: &Replica) {
    let bytes = replica
        .pending
        .values()
        .map(|pending| {
            let expected = recomputed_bytes(pending);
            assert_eq!(pending.charged_bytes(), expected);
            expected
        })
        .sum::<usize>();
    let chunks = replica
        .pending
        .values()
        .map(|pending| pending.chunks.len())
        .sum::<usize>();
    assert_eq!(replica.usage(), Some((chunks, bytes)));
    assert_eq!(replica.stats().staged_bytes, bytes);
    assert_eq!(replica.stats().staged_chunks, chunks);
}

pub(super) fn rebuild_peak_bytes(plan: ChunkResolvePlan<'_>) -> usize {
    let layout_peak_bytes = plan.layout_peak_bytes();
    let prepared = plan.prepare(usize::MAX).unwrap();
    layout_peak_bytes.max(prepared.peak_bytes())
}

pub(in crate::assembly) fn limits() -> ReplicaLimits {
    ReplicaLimits {
        pending_batches: NonZeroUsize::new(16).unwrap(),
        chunks_per_batch: NonZeroUsize::new(8).unwrap(),
        staged_chunks: NonZeroUsize::new(64).unwrap(),
        staged_bytes: NonZeroUsize::new(1_000_000).unwrap(),
        rebuild_bytes: NonZeroUsize::new(1_000_000).unwrap(),
        confirmed_chunks: NonZeroUsize::new(8).unwrap(),
        confirmed_bytes: NonZeroUsize::new(1_000_000).unwrap(),
        max_wait: Duration::from_secs(5),
    }
}

pub(super) fn at(sequence: u64) -> CommitPoint {
    CommitPoint::new(run(), world_state::CommitSeq::new(sequence))
}

pub(super) fn changed(
    previous: &ChunkSnapshot,
    sequence: u64,
    index: u16,
    density: u8,
) -> ChunkSnapshot {
    let changed = ChunkIndex::new(index).unwrap();
    let data = ChunkData::from_fn(|index| {
        if index == changed {
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), density).unwrap(),
                ..VoxelSample::AIR
            }
        } else {
            previous.data().data().get(index)
        }
    });
    let differences = previous.data().data().differing_bricks(&data);
    ChunkSnapshot::new(
        previous.key(),
        previous.generation(),
        ContentChunk::new(Arc::clone(previous.data().content()), data).unwrap(),
        [
            world_state::ColumnVersion::from_commit(at(sequence).seq()),
            world_state::ColumnVersion::BASELINE,
            world_state::ColumnVersion::BASELINE,
        ],
        at(sequence),
        previous
            .brick_changes()
            .advanced(at(sequence).seq(), differences)
            .unwrap(),
    )
    .unwrap()
}

pub(super) fn confirmed_replica(now: Instant, snapshot: ChunkSnapshot) -> Replica {
    let mut replica = Replica::new(
        run(),
        Arc::new(compile(&[]).unwrap()),
        subscription(1),
        limits(),
    );
    replica
        .receive_control(
            ServerControl::Manifest(manifest(subscription(1), 1, &[0])),
            now,
        )
        .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 1),
                update: ChunkUpdate::full(snapshot),
            },
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    replica
}

pub(super) fn corrupted_unselected_brick(base: &ChunkSnapshot) -> ChunkSnapshot {
    let changed = ChunkIndex::from_coords([voxel::BRICK_EDGE, 0, 0]).unwrap();
    let data = ChunkData::from_fn(|index| {
        if index == changed {
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), 180).unwrap(),
                ..VoxelSample::AIR
            }
        } else {
            base.data().data().get(index)
        }
    });
    ChunkSnapshot::baseline(
        run(),
        base.key(),
        base.generation(),
        ContentChunk::new(Arc::clone(base.data().content()), data).unwrap(),
    )
}

pub(super) fn delta_manifest() -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(subscription(1), 2),
            BatchChange::Delta {
                base: at(0),
                target: at(1),
            },
            approval(subscription(1)),
            vec![key(0)],
        )
        .unwrap(),
    )
}
