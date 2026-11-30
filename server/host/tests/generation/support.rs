use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use crossbeam_channel::TryRecvError;
use host::{GenerationEvent, GenerationExecutor};
use rayon::{ThreadPool, ThreadPoolBuilder};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use std::{
    collections::HashSet,
    num::NonZeroUsize,
    sync::{Arc, Condvar, Mutex, PoisonError, mpsc},
    thread::{self, ThreadId},
    time::{Duration, Instant},
};
use voxel::{ChunkData, ChunkIndex, VoxelSample};
use world::{GenerationJob, InstallOutcome, InterestId, InterestOrder, Residency, ResidencyLimits};
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
use worldgen::{DensityBounds, Generator};

const GENERATION_WAIT: Duration = Duration::from_secs(5);

#[derive(Debug, Default)]
pub(super) struct Gate {
    pub(super) open: Mutex<bool>,
    wake: Condvar,
}
impl Gate {
    pub(super) fn wait(&self) {
        let (open, timeout) = self
            .wake
            .wait_timeout_while(self.open.lock().unwrap(), GENERATION_WAIT, |open| !*open)
            .unwrap();
        assert!(
            *open,
            "生成器门闩护栏超限：limit={GENERATION_WAIT:?} wait={timeout:?}"
        );
    }
    fn release(&self) {
        *self.open.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.wake.notify_all();
    }
}
pub(super) struct Release(pub(super) Arc<Gate>);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.release();
    }
}

#[derive(Debug)]
pub(super) struct AirGenerator {
    content: Arc<CompiledContent>,
    pub(super) threads: Mutex<HashSet<ThreadId>>,
    pub(super) capacities: Mutex<Vec<usize>>,
    started: mpsc::Sender<()>,
    gate: Option<Arc<Gate>>,
    panic: bool,
    floor: Option<(i64, VoxelSample)>,
}
impl Generator for AirGenerator {
    type Scratch = Vec<u8>;
    fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }
    fn input_id(&self, space: SpaceId) -> GenerationId {
        let mut hash = blake3::Hasher::new();
        hash.update(b"host-test-air-v1\0");
        hash.update(&space.0.to_le_bytes());
        hash.update(&self.content.id().bytes());
        if let Some((y, _)) = self.floor {
            hash.update(&y.to_le_bytes());
        }
        GenerationId::from_hash(hash.finalize())
    }
    fn point(&self, pos: WorldPos) -> VoxelSample {
        self.floor
            .filter(|(y, _)| *y == pos.coords[1])
            .map_or(VoxelSample::AIR, |(_, sample)| sample)
    }
    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 255, max: 255 }
    }
    fn chunk(
        &self,
        key: ChunkKey,
        scratch: &mut Vec<u8>,
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        self.threads.lock().unwrap().insert(thread::current().id());
        self.capacities.lock().unwrap().push(scratch.capacity());
        let _ = self.started.send(());
        if let Some(gate) = &self.gate {
            gate.wait();
        }
        scratch.resize(64, 1);
        assert!(!self.panic, "生成器故障注入");
        let floor = self.floor.filter(|(y, _)| {
            let [x, _, z] = key.origin().coords;
            ChunkKey::containing(WorldPos::new(key.space(), [x, *y, z])) == key
        });
        let data = floor.map_or_else(
            || ChunkData::uniform(VoxelSample::AIR),
            |(y, sample)| {
                ChunkData::from_fn(|index| {
                    if key.origin().coords[1] + i64::from(index.coords()[1]) == y {
                        sample
                    } else {
                        VoxelSample::AIR
                    }
                })
            },
        );
        ContentChunk::new(Arc::clone(&self.content), data)
    }
}

pub(super) fn source(
    gate: Option<Arc<Gate>>,
    panic: bool,
) -> (Arc<AirGenerator>, mpsc::Receiver<()>) {
    let source = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let (started, receiver) = mpsc::channel();
    (
        Arc::new(AirGenerator {
            content: Arc::new(compile(&[source]).unwrap()),
            threads: Mutex::new(HashSet::new()),
            capacities: Mutex::new(Vec::new()),
            started,
            gate,
            panic,
            floor: None,
        }),
        receiver,
    )
}

pub(super) fn floor_source(gate: Option<Arc<Gate>>) -> (Arc<AirGenerator>, mpsc::Receiver<()>) {
    let (mut generator, receiver) = source(gate, false);
    let unique = Arc::get_mut(&mut generator).unwrap();
    unique.floor = Some((
        16,
        VoxelSample {
            block: unique.content.block_id("verdantor:stone_cube").unwrap(),
            ..VoxelSample::AIR
        },
    ));
    (generator, receiver)
}

pub(super) fn pool(threads: usize) -> Arc<ThreadPool> {
    Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap(),
    )
}
pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn requests(
    generator: &Arc<AirGenerator>,
    count: i64,
) -> (Residency<AirGenerator>, Vec<GenerationJob<AirGenerator>>) {
    requests_in(generator, count, run())
}
pub(super) fn requests_in(
    generator: &Arc<AirGenerator>,
    count: i64,
    run: WorldRun,
) -> (Residency<AirGenerator>, Vec<GenerationJob<AirGenerator>>) {
    let mut residency = Residency::new(
        run,
        Arc::clone(generator),
        ResidencyLimits {
            max_interest_work: NonZeroUsize::new(16).unwrap(),
            max_in_flight: NonZeroUsize::new(16).unwrap(),
            max_resident_chunks: NonZeroUsize::new(16).unwrap(),
            max_resident_bytes: NonZeroUsize::new(4096).unwrap(),
        },
    );
    let first = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let last = ChunkKey::new(SpaceId(1), [count - 1, 0, 0]).unwrap();
    let bounds = VoxelBox::new(first.origin(), RegionId::from(last).max_inclusive()).unwrap();
    residency
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let jobs = residency.load_requests(usize::MAX).unwrap();
    (residency, jobs)
}
#[track_caller]
pub(super) fn receive(executor: &GenerationExecutor<AirGenerator>) -> GenerationEvent {
    let started = Instant::now();
    loop {
        match executor.try_receive() {
            Ok(event) => return event,
            Err(TryRecvError::Empty) if started.elapsed() < GENERATION_WAIT => thread::yield_now(),
            Err(error) => panic!(
                "生成回报等待结束：site={} elapsed={:?} limit={GENERATION_WAIT:?} receive={error:?} accepted={} remaining={} failed={}",
                std::panic::Location::caller(),
                started.elapsed(),
                executor.accepted(),
                executor.remaining(),
                executor.is_failed(),
            ),
        }
    }
}
pub(super) fn install(residency: &mut Residency<AirGenerator>, event: GenerationEvent) {
    match event {
        GenerationEvent::Completed(completion) => assert_eq!(
            residency.complete(completion).unwrap(),
            InstallOutcome::Installed
        ),
        GenerationEvent::Failed(error) => panic!("{error}"),
    }
}

pub(super) fn connection() -> (net::LocalClient, net::LocalServer) {
    let queue = net::QueueLimits {
        messages: NonZeroUsize::new(8).unwrap(),
        bytes: NonZeroUsize::new(1_000_000).unwrap(),
    };
    net::local_connection(net::LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    })
}

pub(super) fn request(center: ChunkKey) -> net::InterestRequest {
    net::InterestRequest::new(
        net::InterestVersion::new(std::num::NonZeroU64::MIN),
        center,
        0,
        0,
        0,
        0,
        net::InterestCapacity::new(1, 1, 1),
    )
}

pub(super) fn server_config() -> host::ServerConfig {
    let count = |value| NonZeroUsize::new(value).unwrap();
    let max_age = Duration::from_secs(5);
    host::ServerConfig {
        run: run(),
        residency: ResidencyLimits {
            max_interest_work: count(16),
            max_in_flight: NonZeroUsize::MIN,
            max_resident_chunks: count(16),
            max_resident_bytes: count(1_000_000),
        },
        generation_capacity: NonZeroUsize::MIN,
        tick_interval: Duration::from_millis(1),
        tick: host::TickBudget {
            requests_per_connection: count(4),
            generation_results: NonZeroUsize::MIN,
            generation_requests: NonZeroUsize::MIN,
            sends_per_connection: count(4),
            evictions: NonZeroUsize::MIN,
        },
        sessions: replication::SessionLimits {
            connections: NonZeroUsize::MIN,
            subscriptions_per_connection: NonZeroUsize::MIN,
            interest: replication::InterestLimits {
                max_display_radius: 0,
                max_retention_extra: 0,
                max_input_halo: 0,
            },
            held_chunks_per_subscription: NonZeroUsize::MIN,
            receive: net::ReceiveLimits {
                owned_bytes: count(1_000_000),
                construction_extra_bytes: 0,
            },
            pending_payload_bytes: count(1_000_000),
            batch_max_age: max_age,
            audit: replication::AuditLimits::for_capacity(NonZeroUsize::MIN, max_age).unwrap(),
            cache: replication::CacheLimits::for_capacity(NonZeroUsize::MIN, max_age).unwrap(),
        },
    }
}
