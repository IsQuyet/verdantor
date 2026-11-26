use std::{
    collections::HashMap,
    num::{NonZeroU64, NonZeroUsize},
    sync::{Arc, Condvar, Mutex, PoisonError, mpsc},
    thread,
    time::{Duration, Instant},
};

use bevy_app::{App, Update};
use bevy_ecs::{prelude::ResMut, schedule::IntoScheduleConfigs};
use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use host::{ServerConfig, TickBudget};
use net::{
    ClientTransport, LocalClient, LocalLimits, LocalServer, QueueLimits, SessionId, SubscriptionId,
    local_connection,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use replica::{
    ClientLimits, ClientSession, ClientSet, ConfirmedView, ConnectionStatus, GroupId,
    ReplicaLimits, SyncState, install_client,
};
use replication::{
    AcceptRejected, AuditLimits, CacheLimits, ConnectionReceipt, InterestLimits, SessionLimits,
};
use space::{ChunkKey, ChunkRange, RegionId, SpaceId, WorldPos};
use voxel::{ChunkIndex, VoxelSample};
use world::ResidencyLimits;
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
use worldgen::{
    DensityBounds, Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters,
};

pub(super) const VIEW_GROUP: GroupId = GroupId(0);
pub(super) const ASYNC_WAIT: Duration = Duration::from_secs(10);

pub(super) struct Gate {
    started: mpsc::Sender<()>,
    pub(super) open: Mutex<bool>,
    wake: Condvar,
}

impl Gate {
    fn wait(&self) {
        let _ = self.started.send(());
        let (open, timeout) = self
            .wake
            .wait_timeout_while(self.open.lock().unwrap(), Duration::from_secs(5), |open| {
                !*open
            })
            .unwrap();
        assert!(*open, "生成任务门闩护栏超限：wait={timeout:?}");
    }

    fn release(&self) {
        *self.open.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.wake.notify_all();
    }
}

pub(super) struct ReleaseGate(pub(super) Arc<Gate>);

impl Drop for ReleaseGate {
    fn drop(&mut self) {
        self.0.release();
    }
}

pub(super) fn gate() -> (Arc<Gate>, mpsc::Receiver<()>) {
    let (started, receiver) = mpsc::channel();
    (
        Arc::new(Gate {
            started,
            open: Mutex::new(false),
            wake: Condvar::new(),
        }),
        receiver,
    )
}

pub(super) struct CountedTerrain {
    pub(super) base: TerrainGenerator,
    pub(super) calls: Mutex<HashMap<ChunkKey, usize>>,
    panic: bool,
    gate: Option<Arc<Gate>>,
}

impl Generator for CountedTerrain {
    type Scratch = Scratch;

    fn content(&self) -> &Arc<CompiledContent> {
        self.base.content()
    }

    fn input_id(&self, space: SpaceId) -> GenerationId {
        self.base.input_id(space)
    }

    fn point(&self, pos: WorldPos) -> VoxelSample {
        self.base.point(pos)
    }

    fn bounds(&self, region: RegionId) -> DensityBounds {
        self.base.bounds(region)
    }

    fn chunk(
        &self,
        key: ChunkKey,
        scratch: &mut Scratch,
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        *self.calls.lock().unwrap().entry(key).or_default() += 1;
        if let Some(gate) = &self.gate {
            gate.wait();
        }
        assert!(!self.panic, "整链生成故障注入");
        self.base.chunk(key, scratch)
    }
}

pub(super) fn source(panic: bool) -> Arc<CountedTerrain> {
    source_with(panic, None)
}

pub(super) fn source_with(panic: bool, gate: Option<Arc<Gate>>) -> Arc<CountedTerrain> {
    let pack = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    Arc::new(CountedTerrain {
        base: TerrainGenerator::new(
            Arc::new(compile(&[pack]).unwrap()),
            TerrainParameters::default(),
            &TerrainBindings::default(),
        )
        .unwrap(),
        calls: Mutex::new(HashMap::new()),
        panic,
        gate,
    })
}

pub(super) fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

pub(super) fn receive_limits() -> net::ReceiveLimits {
    net::ReceiveLimits {
        owned_bytes: count(128 * 1024 * 1024),
        construction_extra_bytes: 0,
    }
}

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn subscription(session: SessionId, serial: u64) -> SubscriptionId {
    SubscriptionId::new(session, NonZeroU64::new(serial).unwrap())
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}

pub(super) fn interest_keys(center: ChunkKey, radius: u32) -> Vec<ChunkKey> {
    ChunkRange::around(center, u64::from(radius))
        .keys()
        .collect()
}

pub(super) fn interest_request(
    center: ChunkKey,
    radius: u32,
    priority: u8,
) -> net::InterestRequest {
    let limits = client_limits().replica;
    net::InterestRequest::new(
        net::InterestVersion::new(NonZeroU64::MIN),
        center,
        radius,
        0,
        0,
        priority,
        net::InterestCapacity::new(
            u64::try_from(limits.confirmed_chunks.get()).unwrap(),
            u64::try_from(limits.chunks_per_batch.get()).unwrap(),
            u64::try_from(limits.staged_chunks.get()).unwrap(),
        ),
    )
}

pub(super) fn pool() -> Arc<ThreadPool> {
    Arc::new(ThreadPoolBuilder::new().num_threads(2).build().unwrap())
}

pub(super) fn config() -> ServerConfig {
    ServerConfig {
        run: run(),
        residency: ResidencyLimits {
            max_interest_work: count(128),
            max_in_flight: count(2),
            max_resident_chunks: count(64),
            max_resident_bytes: count(1_000_000),
        },
        generation_capacity: count(2),
        tick_interval: Duration::from_millis(1),
        tick: TickBudget {
            requests_per_connection: count(2),
            generation_results: count(2),
            generation_requests: count(2),
            sends_per_connection: count(4),
            evictions: count(8),
        },
        sessions: SessionLimits {
            interest: InterestLimits {
                max_display_radius: 1,
                max_retention_extra: 1,
                max_input_halo: 1,
            },
            connections: count(2),
            subscriptions_per_connection: count(4),
            held_chunks_per_subscription: count(32),
            receive: net::ReceiveLimits {
                owned_bytes: count(1_000_000),
                construction_extra_bytes: 0,
            },
            audit: AuditLimits::for_capacity(count(32), Duration::from_secs(5)).unwrap(),
            cache: CacheLimits::for_capacity(count(32), Duration::from_secs(5)).unwrap(),
            pending_payload_bytes: count(1_000_000),
            batch_max_age: Duration::from_secs(5),
        },
    }
}

pub(super) fn connection(messages: usize) -> (LocalClient, LocalServer) {
    let queue = QueueLimits {
        messages: count(messages),
        bytes: count(128 * 1024 * 1024),
    };
    local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    })
}

#[track_caller]
pub(super) fn accept_after_retirement(
    handle: &host::ServerHandle,
    mut transport: LocalServer,
) -> ConnectionReceipt {
    let started = Instant::now();
    let deadline = started + ASYNC_WAIT;
    loop {
        match handle.acceptor().accept(transport) {
            Ok(receipt) => return receipt,
            Err(AcceptRejected::Full(returned)) => transport = returned,
            Err(AcceptRejected::Closed(_)) => panic!("仍在运行的宿主应接纳新会话"),
        }
        assert!(
            Instant::now() < deadline,
            "退役连接责任槽等待护栏超限：site={} elapsed={:?} limit={ASYNC_WAIT:?}",
            std::panic::Location::caller(),
            started.elapsed(),
        );
        thread::sleep(Duration::from_millis(1));
    }
}

pub(super) fn adopt_ready(mut client: ResMut<'_, ClientSession>) {
    let groups: Vec<_> = client.group_ids().collect();
    let now = Instant::now();
    for group in groups {
        while let Some(candidate) = client.prepare(group, now).unwrap() {
            client.adopt(group, candidate, now).unwrap();
        }
    }
}

pub(super) fn client_limits() -> ClientLimits {
    let replica = ReplicaLimits {
        pending_batches: count(8),
        chunks_per_batch: count(32),
        staged_chunks: count(64),
        staged_bytes: count(128 * 1024 * 1024),
        rebuild_bytes: count(128 * 1024 * 1024),
        confirmed_chunks: count(32),
        confirmed_bytes: count(128 * 1024 * 1024),
        max_wait: Duration::from_secs(5),
    };
    ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: count(4),
        pending_facts: count(64),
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

pub(super) fn client(
    transport: LocalClient,
    content: Arc<CompiledContent>,
    sub: SubscriptionId,
) -> App {
    let mut app = bare_client(transport, content, run(), sub.session());
    app.add_systems(Update, adopt_ready.in_set(ClientSet::Adopt));
    app
}

pub(super) fn bare_client(
    transport: impl ClientTransport + Send + Sync + 'static,
    content: Arc<CompiledContent>,
    world_run: WorldRun,
    id: SessionId,
) -> App {
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(world_run, content, id, client_limits(), transport).unwrap(),
    )
    .unwrap();
    app
}

pub(super) fn subscribe(app: &mut App, sub: SubscriptionId, center: i64, radius: u32) {
    let requested = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(VIEW_GROUP, key(center), radius, 0, 0, 0)
        .unwrap();
    assert_eq!(requested, sub);
}

pub(super) fn confirmed(app: &App) -> &Arc<ConfirmedView> {
    app.world()
        .resource::<ClientSession>()
        .replica(VIEW_GROUP)
        .unwrap()
        .confirmed()
}

#[track_caller]
pub(super) fn await_view(app: &mut App, group: GroupId, sub: SubscriptionId, keys: &[ChunkKey]) {
    let started = Instant::now();
    let deadline = started + ASYNC_WAIT;
    loop {
        app.update();
        let session = app.world().resource::<ClientSession>();
        assert_eq!(
            session.status(),
            ConnectionStatus::Online,
            "供给在完整确认前结束"
        );
        let replica = session.replica(group).unwrap();
        // 移动保留订阅身份，旧目录即使同数量且处于 Following 也不代表新范围已经到齐。
        if replica.confirmed().subscription() == sub
            && replica.state() == SyncState::Following
            && replica.confirmed().len() == keys.len()
            && keys
                .iter()
                .all(|&key| matches!(replica.confirmed().snapshot(key), voxel::Lookup::Known(_)))
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "目录供给护栏超限：site={} elapsed={:?} group={group:?} subscription={sub:?} state={:?} stats={:?} expected={keys:?} actual={:?}",
            std::panic::Location::caller(),
            started.elapsed(),
            replica.state(),
            replica.stats(),
            replica
                .confirmed()
                .chunks()
                .map(world_state::ChunkSnapshot::key)
                .collect::<Vec<_>>()
        );
        thread::sleep(Duration::from_millis(1));
    }
}
