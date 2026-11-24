use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::Duration,
};

use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use net::{LocalLimits, QueueLimits, SessionId, SubscriptionId, local_connection};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, VoxelSample};
use world::{Residency, ResidencyLimits};
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
use worldgen::{DensityBounds, Generator};

use crate::{SessionLimits, session::Session, tests::support::RECEIVE_LIMITS};

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}

pub(super) fn bounds(first: i64, last: i64) -> VoxelBox {
    VoxelBox::new(
        key(first).origin(),
        RegionId::from(key(last)).max_inclusive(),
    )
    .unwrap()
}

pub(super) fn subscription(serial: u64) -> SubscriptionId {
    SubscriptionId::new(
        SessionId::new(uuid::Uuid::from_u128(2)),
        NonZeroU64::new(serial).unwrap(),
    )
}

pub(super) fn empty_fixture() -> (
    Residency<worldgen::TerrainGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
) {
    let source = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let generator = worldgen::TerrainGenerator::new(
        Arc::new(compile(&[source]).unwrap()),
        worldgen::TerrainParameters::default(),
        &worldgen::TerrainBindings::default(),
    )
    .unwrap();
    let count = |n| NonZeroUsize::new(n).unwrap();
    let residency = Residency::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        },
        Arc::new(generator),
        ResidencyLimits {
            max_interest_work: count(128),
            max_in_flight: count(128),
            max_resident_chunks: count(128),
            max_resident_bytes: count(16_000_000),
        },
    );
    let queue = QueueLimits {
        messages: count(256),
        bytes: count(16_000_000),
    };
    let (client, server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let session = Session::fixture(subscription(1).session(), server);
    let limits = SessionLimits {
        interest: crate::tests::support::INTEREST_LIMITS,
        connections: count(1),
        subscriptions_per_connection: count(4),
        held_chunks_per_subscription: count(128),
        receive: RECEIVE_LIMITS,
        pending_payload_bytes: count(16_000_000),
        batch_max_age: Duration::from_secs(5),
        audit: crate::HostAuditLimits::for_capacity(count(128), Duration::from_secs(5)).unwrap(),
        cache: crate::HostCacheLimits::for_capacity(count(128), Duration::from_secs(5)).unwrap(),
    };
    (residency, session, client, limits)
}

pub(super) struct UniformGenerator {
    chunk: ContentChunk,
}

impl Generator for UniformGenerator {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        self.chunk.content()
    }

    fn input_id(&self, _space: SpaceId) -> GenerationId {
        GenerationId::from_hash(blake3::hash(b"incremental-supply-uniform"))
    }

    fn point(&self, _pos: WorldPos) -> VoxelSample {
        VoxelSample::AIR
    }

    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 255, max: 255 }
    }

    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        Ok(self.chunk.clone())
    }
}

pub(super) fn cube_bounds(x: i64) -> VoxelBox {
    let first = ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap();
    let last = ChunkKey::new(SpaceId(1), [x + 18, 50, 18]).unwrap();
    VoxelBox::new(first.origin(), RegionId::from(last).max_inclusive()).unwrap()
}

pub(super) fn cube_fixture() -> (
    Residency<UniformGenerator>,
    Session,
    net::LocalClient,
    SessionLimits,
) {
    let count = |n| NonZeroUsize::new(n).unwrap();
    let generator = UniformGenerator {
        chunk: ContentChunk::new(
            Arc::new(compile(&[]).unwrap()),
            ChunkData::uniform(VoxelSample::AIR),
        )
        .unwrap(),
    };
    let residency = Residency::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        },
        Arc::new(generator),
        ResidencyLimits {
            max_interest_work: count(8000),
            max_in_flight: count(8000),
            max_resident_chunks: count(8000),
            max_resident_bytes: count(64_000_000),
        },
    );
    let queue = QueueLimits {
        messages: count(8000),
        bytes: count(64_000_000),
    };
    let (client, server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let session = Session::fixture(subscription(1).session(), server);
    let limits = SessionLimits {
        interest: crate::tests::support::INTEREST_LIMITS,
        connections: count(1),
        subscriptions_per_connection: count(1),
        held_chunks_per_subscription: count(8000),
        receive: RECEIVE_LIMITS,
        pending_payload_bytes: count(64_000_000),
        batch_max_age: Duration::from_secs(5),
        audit: crate::HostAuditLimits::for_capacity(count(8000), Duration::from_secs(5)).unwrap(),
        cache: crate::HostCacheLimits::for_capacity(count(8000), Duration::from_secs(5)).unwrap(),
    };
    (residency, session, client, limits)
}
