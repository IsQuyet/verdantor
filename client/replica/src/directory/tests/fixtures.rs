use std::{num::NonZeroUsize, sync::Arc, time::Duration};

use content::{ContentChunk, compile};
use net::{InterestApproval, InterestCapacity, InterestRequest, InterestVersion};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
use world_state::{CommitPoint, GenerationId, RunEpoch, WorldId, WorldRun};

use crate::ReplicaLimits;

pub(super) fn at(sequence: u64) -> CommitPoint {
    CommitPoint::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        },
        world_state::CommitSeq::new(sequence),
    )
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn snapshots(count: i64) -> Vec<world_state::ChunkSnapshot> {
    let content = Arc::new(compile(&[]).unwrap());
    let data = ChunkData::from_fn(|index| {
        if index == ChunkIndex::new(0).unwrap() {
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                ..VoxelSample::AIR
            }
        } else {
            VoxelSample::AIR
        }
    });
    let mixed = ContentChunk::new(Arc::clone(&content), data).unwrap();
    let uniform = ContentChunk::new(content, ChunkData::uniform(VoxelSample::AIR)).unwrap();
    (0..count)
        .map(|x| {
            world_state::ChunkSnapshot::baseline(
                at(0).run(),
                key(x),
                GenerationId::from_hash(blake3::hash(b"directory-accounting")),
                if x % 2 == 0 {
                    mixed.clone()
                } else {
                    uniform.clone()
                },
            )
        })
        .collect()
}

pub(super) fn limits(chunks: usize, bytes: usize) -> ReplicaLimits {
    ReplicaLimits {
        pending_batches: NonZeroUsize::MIN,
        chunks_per_batch: NonZeroUsize::new(chunks).unwrap(),
        staged_chunks: NonZeroUsize::new(chunks).unwrap(),
        staged_bytes: NonZeroUsize::new(bytes).unwrap(),
        rebuild_bytes: NonZeroUsize::new(1_000_000).unwrap(),
        confirmed_chunks: NonZeroUsize::new(chunks).unwrap(),
        confirmed_bytes: NonZeroUsize::new(bytes).unwrap(),
        max_wait: Duration::from_secs(5),
    }
}

pub(super) fn candidate_batch() -> net::BatchId {
    let id = net::SubscriptionId::new(
        net::SessionId::new(uuid::Uuid::from_u128(2)),
        std::num::NonZeroU64::MIN,
    );
    net::BatchId::new(id, std::num::NonZeroU64::MIN)
}

pub(super) fn approval() -> InterestApproval {
    let request = InterestRequest::new(
        InterestVersion::new(std::num::NonZeroU64::MIN),
        key(0),
        0,
        0,
        0,
        0,
        InterestCapacity::new(8, 8, 16),
    );
    InterestApproval::from_request(candidate_batch().subscription(), request, 0, 0).unwrap()
}
