use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use content::{CompiledContent, ContentChunk, ContentRuleError};
use net::{
    ClientTransport, InterestCapacity, InterestRequest, InterestResponse, InterestVersion,
    LocalLimits, QueueLimits, ServerControl, SessionId, SubscriptionId,
};
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, VoxelSample};
use world::{Residency, ResidencyLimits};
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
use worldgen::{DensityBounds, Generator};

use super::super::Session;
use crate::{DisconnectReason, HostInterestLimits, SessionLimits, tests::support::RECEIVE_LIMITS};

pub(super) struct AirGenerator {
    content: Arc<CompiledContent>,
}

impl Generator for AirGenerator {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }
    fn input_id(&self, space: SpaceId) -> GenerationId {
        GenerationId::from_hash(blake3::hash(&space.0.to_le_bytes()))
    }
    fn point(&self, _position: WorldPos) -> VoxelSample {
        VoxelSample::AIR
    }
    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 0, max: 0 }
    }
    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        ContentChunk::new(
            Arc::clone(&self.content),
            ChunkData::uniform(VoxelSample::AIR),
        )
    }
}

pub(super) struct Fixture {
    pub(super) world: Residency<AirGenerator>,
    pub(super) session: Session,
    pub(super) client: net::LocalClient,
    pub(super) limits: SessionLimits,
    pub(super) next_interest: u64,
    pub(super) now: Instant,
}

pub(super) fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn version(value: u64) -> InterestVersion {
    InterestVersion::new(NonZeroU64::new(value).unwrap())
}

pub(super) fn capacity(value: u64) -> InterestCapacity {
    InterestCapacity::new(value, value, value)
}

pub(super) fn request(
    v: u64,
    center: ChunkKey,
    r: u32,
    h: u32,
    e: u32,
    cap: InterestCapacity,
) -> InterestRequest {
    InterestRequest::new(version(v), center, r, h, e, 0, cap)
}

impl Fixture {
    pub(super) fn new(work: usize, resident: usize, controls: usize) -> Self {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(91)),
            epoch: RunEpoch::FIRST,
        };
        let queue = QueueLimits {
            messages: count(256),
            bytes: count(4_000_000),
        };
        let (client, server) = net::local_connection(LocalLimits {
            requests: queue,
            control: QueueLimits {
                messages: count(controls),
                ..queue
            },
            chunks: queue,
        });
        let limits = SessionLimits {
            connections: count(1),
            subscriptions_per_connection: count(4),
            interest: HostInterestLimits {
                max_display_radius: 32,
                max_retention_extra: 32,
                max_input_halo: 2,
            },
            held_chunks_per_subscription: count(1024),
            receive: RECEIVE_LIMITS,
            pending_payload_bytes: count(4_000_000),
            batch_max_age: Duration::from_secs(5),
            audit: crate::HostAuditLimits::for_capacity(count(1024), Duration::from_secs(5))
                .unwrap(),
            cache: crate::HostCacheLimits::for_capacity(count(1024), Duration::from_secs(5))
                .unwrap(),
        };
        Self {
            world: Residency::new(
                run,
                Arc::new(AirGenerator {
                    content: Arc::new(content::compile(&[]).unwrap()),
                }),
                ResidencyLimits {
                    max_interest_work: count(work),
                    max_in_flight: count(resident),
                    max_resident_chunks: count(resident),
                    max_resident_bytes: count(4_000_000),
                },
            ),
            session: Session::fixture(SessionId::new(uuid::Uuid::from_u128(92)), server),
            client,
            limits,
            next_interest: 0,
            now: Instant::now(),
        }
    }

    pub(super) fn id(&self, serial: u64) -> SubscriptionId {
        SubscriptionId::new(self.session.id, NonZeroU64::new(serial).unwrap())
    }
    pub(super) fn requests(&mut self) -> Result<(), DisconnectReason> {
        self.session.requests(
            &mut self.world,
            &mut self.next_interest,
            self.limits,
            256,
            self.now,
        )
    }
    pub(super) fn supply(&mut self, budget: usize) -> Result<(), DisconnectReason> {
        self.session
            .supply(&mut self.world, self.limits, budget, self.now)
    }
    pub(super) fn generate(&mut self) -> Vec<ChunkKey> {
        let jobs = self.world.load_requests(1024).unwrap();
        let keys = jobs.iter().map(world::GenerationJob::key).collect();
        for job in jobs {
            self.world.complete(job.run(&mut ())).unwrap();
        }
        keys
    }
    pub(super) fn response(&mut self) -> InterestResponse {
        let ServerControl::InterestResult(response) =
            self.client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("兴趣结果");
        };
        *response
    }
}

pub(super) fn cube_client(
    run: WorldRun,
    session: SessionId,
    transport: net::LocalClient,
) -> bevy_app::App {
    use bevy_app::App;
    use replica::{ClientLimits, ClientSession, GroupId, ReplicaLimits};
    let replica = ReplicaLimits {
        pending_batches: count(4),
        chunks_per_batch: count(27),
        staged_chunks: count(27),
        staged_bytes: count(4_000_000),
        rebuild_bytes: count(4_000_000),
        confirmed_chunks: count(27),
        confirmed_bytes: count(4_000_000),
        max_wait: Duration::from_secs(5),
    };
    let mut client = ClientSession::new(
        run,
        Arc::new(content::compile(&[]).unwrap()),
        session,
        ClientLimits {
            groups: count(1),
            pending_facts: count(16),
            pending_fact_bytes: count(1_000_000),
            receive: RECEIVE_LIMITS,
            receive_control: count(64),
            receive_chunks: count(64),
            send_control: count(64),
            resync_attempts: count(2),
            audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
            replica,
        },
        transport,
    )
    .unwrap();
    client.request(GroupId(0), key(0), 1, 0, 0, 0).unwrap();
    let mut app = App::new();
    replica::install_client(&mut app, client).unwrap();
    app
}
