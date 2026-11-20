use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
};

use content::{CompiledContent, ContentChunk, compile};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, InterestApproval, InterestCapacity,
    InterestRequest, InterestVersion, LocalLimits, QueueLimits, ServerControl, SessionId,
    SubscriptionId,
};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkData, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ChunkUpdate, CommitPoint, GenerationId, RunEpoch, WorldId, WorldRun,
};

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn subscription() -> SubscriptionId {
    SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN)
}

pub(super) fn batch(serial: u64) -> BatchId {
    BatchId::new(subscription(), NonZeroU64::new(serial).unwrap())
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn interest_request(version: u64) -> InterestRequest {
    InterestRequest::new(
        InterestVersion::new(NonZeroU64::new(version).unwrap()),
        key(0),
        8,
        2,
        4,
        3,
        InterestCapacity::new(128, 64, 256),
    )
}

pub(super) fn approval(version: u64) -> InterestApproval {
    approval_for(subscription(), version)
}

pub(super) fn approval_for(subscription: SubscriptionId, version: u64) -> InterestApproval {
    InterestApproval::from_request(subscription, interest_request(version), 8, 4).unwrap()
}

pub(super) fn queue(messages: usize, bytes: usize) -> QueueLimits {
    QueueLimits {
        messages: NonZeroUsize::new(messages).unwrap(),
        bytes: NonZeroUsize::new(bytes).unwrap(),
    }
}

pub(super) fn limits(messages: usize, bytes: usize) -> LocalLimits {
    let queue = queue(messages, bytes);
    LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    }
}

pub(super) fn receive_limits() -> net::ReceiveLimits {
    net::ReceiveLimits {
        owned_bytes: NonZeroUsize::new(usize::MAX).unwrap(),
        construction_extra_bytes: 0,
    }
}

pub(super) fn manifest(serial: u64) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(serial),
            BatchChange::Snapshot {
                at: CommitPoint::baseline(run()),
            },
            approval(1),
            vec![key(0)],
        )
        .unwrap(),
    )
}

pub(super) fn chunk() -> ChunkResult {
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
        update: ChunkUpdate::full(ChunkSnapshot::baseline(
            run(),
            key(0),
            GenerationId::from_hash(blake3::hash(b"test")),
            ContentChunk::new(content, data).unwrap(),
        )),
    }
}
