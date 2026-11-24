//! 真实服务端 App、模拟线程、共享计算池、进程内传输与客户端 App 的整链证据。

use std::{
    collections::HashMap,
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use bevy_app::{App, Update};
use bevy_ecs::{prelude::ResMut, schedule::IntoScheduleConfigs};
use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use host::{
    AcceptRejected, ConnectionEnd, ConnectionReceipt, DisconnectReason, ServerConfig,
    ServerExitReason, ServerFault, SessionLimits, StartError, TickBudget, spawn_server,
};
use net::{
    ChunkResult, ClientControl, ClientTransport, LocalClient, LocalLimits, LocalServer,
    PayloadSharing, QueueLimits, ReceiveError, SendRejected, ServerControl, ServerTransport,
    SessionId, SubscriptionId, local_connection,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use replica::{
    AdoptOutcome, CachedChunks, ClientCacheLimits, ClientLimits, ClientSession, ClientSet,
    ConfirmedView, ConnectionStatus, GroupId, ReplicaLimits, SyncState, install_client,
};
use space::{ChunkKey, ChunkRange, RegionId, SpaceId, WorldPos};
use voxel::{ChunkIndex, Lookup, VoxelSample};
use world::ResidencyLimits;
use world_state::{ChunkSnapshot, ChunkUpdate, GenerationId, RunEpoch, WorldId, WorldRun};
use worldgen::{
    DensityBounds, Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters,
};

struct Gate {
    started: mpsc::Sender<()>,
    open: Mutex<bool>,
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
struct ReleaseGate(Arc<Gate>);
impl Drop for ReleaseGate {
    fn drop(&mut self) {
        self.0.release();
    }
}
fn gate() -> (Arc<Gate>, mpsc::Receiver<()>) {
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

struct PanickingTransport {
    inner: LocalServer,
    panic: Arc<AtomicBool>,
    triggered: mpsc::Sender<()>,
}
impl ServerTransport for PanickingTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }
    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        self.inner.try_send_control(message)
    }
    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        self.inner.try_send_chunk(message)
    }
    fn try_receive(&mut self, limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        if self.panic.load(Ordering::Acquire) {
            let _ = self.triggered.send(());
            panic!("模拟线程传输故障注入");
        }
        self.inner.try_receive(limits)
    }
}

#[derive(Default)]
struct AuditEvidence {
    pages: AtomicUsize,
    dropped: AtomicBool,
    reconciled: AtomicBool,
    closed: AtomicBool,
    full_after_close: AtomicBool,
}

struct LedgerDriftTransport {
    inner: LocalServer,
    evidence: Arc<AuditEvidence>,
}

impl ServerTransport for LedgerDriftTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        let reconciled = matches!(
            &message,
            ServerControl::AuditFinish {
                outcome: net::AuditOutcome::Reconciled,
                ..
            }
        );
        let closed = matches!(
            &message,
            ServerControl::AuditClosed {
                outcome: net::AuditOutcome::Reconciled,
                ..
            }
        );
        self.inner.try_send_control(message)?;
        if reconciled {
            self.evidence.reconciled.store(true, Ordering::Release);
        }
        if closed {
            self.evidence.closed.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        let refill = self.evidence.closed.load(Ordering::Acquire)
            && message.update.kind() == world_state::ChunkUpdateKind::Full;
        self.inner.try_send_chunk(message)?;
        if refill {
            self.evidence
                .full_after_close
                .store(true, Ordering::Release);
        }
        Ok(())
    }

    fn try_receive(&mut self, limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        let message = self.inner.try_receive(limits)?;
        if matches!(message, ClientControl::AuditPage { .. }) {
            self.evidence.pages.fetch_add(1, Ordering::AcqRel);
        }
        if let ClientControl::Discarded {
            fact, subscription, ..
        } = &message
            && !self.evidence.dropped.swap(true, Ordering::AcqRel)
        {
            // 模拟持有账漏删，保持连续事实号，使单条协议校验无法暴露漂移。
            return Ok(ClientControl::Discarded {
                fact: *fact,
                subscription: *subscription,
                keys: Box::new([]),
            });
        }
        Ok(message)
    }
}

#[derive(Default)]
struct CacheEvidence {
    targets: Mutex<Vec<(net::BatchId, world_state::ChunkTarget)>>,
    transfers: Mutex<Vec<(net::BatchId, ChunkKey, world_state::ChunkRevisionId)>>,
    repairs: Mutex<Vec<(net::BatchId, ChunkKey, world_state::ChunkRevisionId)>>,
    installed: Mutex<Vec<net::BatchId>>,
    replace_claim: Mutex<Option<(ChunkKey, world_state::ChunkContentId)>>,
    pages: AtomicUsize,
}

struct CacheTransport {
    inner: LocalServer,
    evidence: Arc<CacheEvidence>,
}

impl ServerTransport for CacheTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        let target = match &message {
            ServerControl::CachedTarget { batch, target } => {
                Some((*batch, target.as_ref().clone()))
            }
            _ => None,
        };
        self.inner.try_send_control(message)?;
        if let Some(target) = target {
            self.evidence.targets.lock().unwrap().push(target);
        }
        Ok(())
    }

    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        let transfer = (
            message.batch,
            message.update.key(),
            message.update.revision(),
        );
        assert_eq!(message.update.kind(), world_state::ChunkUpdateKind::Full);
        self.inner.try_send_chunk(message)?;
        self.evidence.transfers.lock().unwrap().push(transfer);
        Ok(())
    }

    fn try_receive(&mut self, limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        let mut message = self.inner.try_receive(limits)?;
        match &mut message {
            ClientControl::CachePage { entries, .. } => {
                self.evidence.pages.fetch_add(1, Ordering::AcqRel);
                if let Some((key, content)) = *self.evidence.replace_claim.lock().unwrap() {
                    for entry in entries.iter_mut() {
                        if entry.key == key {
                            // 模拟缓存索引仍报价原哈希，实际缓存载荷已经损坏。
                            entry.content = content;
                        }
                    }
                }
            }
            ClientControl::MissingBase { batch, key, target } => {
                self.evidence
                    .repairs
                    .lock()
                    .unwrap()
                    .push((*batch, *key, *target));
            }
            ClientControl::Installed { batch, .. } => {
                self.evidence.installed.lock().unwrap().push(*batch);
            }
            _ => {}
        }
        Ok(message)
    }
}

#[derive(Default)]
struct InterestEvidence {
    results: Mutex<Vec<net::InterestResponse>>,
    received_results: Mutex<Vec<net::InterestResponse>>,
    manifests: Mutex<Vec<net::BatchManifest>>,
    installed: Mutex<Vec<net::BatchId>>,
    cancelled: Mutex<Vec<SubscriptionId>>,
    chunks_open: AtomicBool,
}

struct InterestTransport {
    inner: LocalServer,
    evidence: Arc<InterestEvidence>,
}

impl ServerTransport for InterestTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send_control(
        &mut self,
        message: ServerControl,
    ) -> Result<(), SendRejected<ServerControl>> {
        let result = match &message {
            ServerControl::InterestResult(response) => Some(**response),
            _ => None,
        };
        let manifest = match &message {
            ServerControl::Manifest(manifest) => Some(manifest.clone()),
            _ => None,
        };
        self.inner.try_send_control(message)?;
        if let Some(result) = result {
            self.evidence.results.lock().unwrap().push(result);
        }
        if let Some(manifest) = manifest {
            self.evidence.manifests.lock().unwrap().push(manifest);
        }
        Ok(())
    }

    fn try_send_chunk(&mut self, message: ChunkResult) -> Result<(), SendRejected<ChunkResult>> {
        if !self.evidence.chunks_open.load(Ordering::Acquire) {
            return Err(SendRejected::Full(message));
        }
        self.inner.try_send_chunk(message)
    }

    fn try_receive(&mut self, limits: net::ReceiveLimits) -> Result<ClientControl, ReceiveError> {
        let message = self.inner.try_receive(limits)?;
        match &message {
            ClientControl::Installed { batch, .. } => {
                self.evidence.installed.lock().unwrap().push(*batch);
            }
            ClientControl::Cancel(subscription) => {
                self.evidence.cancelled.lock().unwrap().push(*subscription);
            }
            _ => {}
        }
        Ok(message)
    }
}

struct InterestClientTransport {
    inner: LocalClient,
    evidence: Arc<InterestEvidence>,
}

impl ClientTransport for InterestClientTransport {
    fn payload_sharing(&self) -> PayloadSharing {
        self.inner.payload_sharing()
    }

    fn try_send(&mut self, message: ClientControl) -> Result<(), SendRejected<ClientControl>> {
        self.inner.try_send(message)
    }

    fn try_receive_control(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ServerControl, ReceiveError> {
        let message = self.inner.try_receive_control(limits)?;
        if let ServerControl::InterestResult(response) = &message {
            self.evidence
                .received_results
                .lock()
                .unwrap()
                .push(**response);
        }
        Ok(message)
    }

    fn try_receive_chunk(
        &mut self,
        limits: net::ReceiveLimits,
    ) -> Result<ChunkResult, ReceiveError> {
        self.inner.try_receive_chunk(limits)
    }
}

struct CountedTerrain {
    base: TerrainGenerator,
    calls: Mutex<HashMap<ChunkKey, usize>>,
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
fn source(panic: bool) -> Arc<CountedTerrain> {
    source_with(panic, None)
}
fn source_with(panic: bool, gate: Option<Arc<Gate>>) -> Arc<CountedTerrain> {
    let pack = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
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
fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}
fn receive_limits() -> net::ReceiveLimits {
    net::ReceiveLimits {
        owned_bytes: count(128 * 1024 * 1024),
        construction_extra_bytes: 0,
    }
}
fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}
fn subscription(session: SessionId, serial: u64) -> SubscriptionId {
    SubscriptionId::new(session, NonZeroU64::new(serial).unwrap())
}
fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}
fn interest_keys(center: ChunkKey, radius: u32) -> Vec<ChunkKey> {
    ChunkRange::around(center, u64::from(radius))
        .keys()
        .collect()
}
fn interest_request(center: ChunkKey, radius: u32, priority: u8) -> net::InterestRequest {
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
fn pool() -> Arc<ThreadPool> {
    Arc::new(ThreadPoolBuilder::new().num_threads(2).build().unwrap())
}
fn config() -> ServerConfig {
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
            interest: host::HostInterestLimits {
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
            audit: host::HostAuditLimits::for_capacity(count(32), Duration::from_secs(5)).unwrap(),
            cache: host::HostCacheLimits::for_capacity(count(32), Duration::from_secs(5)).unwrap(),
            pending_payload_bytes: count(1_000_000),
            batch_max_age: Duration::from_secs(5),
        },
    }
}
fn connection(messages: usize) -> (LocalClient, net::LocalServer) {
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
fn accept_after_retirement(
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

const VIEW_GROUP: GroupId = GroupId(0);
const ASYNC_WAIT: Duration = Duration::from_secs(10);

fn adopt_ready(mut client: ResMut<'_, ClientSession>) {
    let groups: Vec<_> = client.group_ids().collect();
    let now = Instant::now();
    for group in groups {
        while let Some(candidate) = client.prepare(group, now).unwrap() {
            client.adopt(group, candidate, now).unwrap();
        }
    }
}
fn client_limits() -> ClientLimits {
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
fn client(transport: LocalClient, content: Arc<CompiledContent>, sub: SubscriptionId) -> App {
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(run(), content, sub.session(), client_limits(), transport).unwrap(),
    )
    .unwrap();
    app.add_systems(Update, adopt_ready.in_set(ClientSet::Adopt));
    app
}
fn subscribe(app: &mut App, sub: SubscriptionId, center: i64, radius: u32) {
    let requested = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(VIEW_GROUP, key(center), radius, 0, 0, 0)
        .unwrap();
    assert_eq!(requested, sub);
}
fn confirmed(app: &App) -> &Arc<ConfirmedView> {
    app.world()
        .resource::<ClientSession>()
        .replica(VIEW_GROUP)
        .unwrap()
        .confirmed()
}
#[track_caller]
fn await_view(app: &mut App, group: GroupId, sub: SubscriptionId, keys: &[ChunkKey]) {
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

fn cache_center() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

fn cache_keys() -> Vec<ChunkKey> {
    interest_keys(cache_center(), 1)
}

fn cache_limits() -> ClientCacheLimits {
    let mut limits = ClientCacheLimits::for_replica(client_limits().replica).unwrap();
    limits.entries_per_tick = count(1);
    limits.page_entries = NonZeroU32::MIN;
    limits
}

fn cache_config(world_run: WorldRun) -> ServerConfig {
    let mut config = config();
    config.run = world_run;
    config.residency.max_resident_bytes = count(4_000_000);
    config.sessions.pending_payload_bytes = count(4_000_000);
    config.sessions.cache.entries_per_tick_per_connection = count(1);
    config.sessions.cache.page_entries = NonZeroU32::MIN;
    config
}

fn cache_client(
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

struct CachePair {
    generator: Arc<CountedTerrain>,
    previous: App,
    current: App,
    handle: host::ServerHandle,
    evidence: Arc<CacheEvidence>,
    receipts: [ConnectionReceipt; 2],
}

fn cache_pair() -> CachePair {
    let mut generator = source(false);
    let terrain = Arc::get_mut(&mut generator).unwrap();
    terrain.base = TerrainGenerator::new(
        Arc::clone(terrain.content()),
        TerrainParameters {
            base_height: 16,
            relief: 0,
            caves: false,
            ..TerrainParameters::default()
        },
        &TerrainBindings::default(),
    )
    .unwrap();
    let (old_transport, old_server) = connection(8);
    let (new_transport, new_server) = connection(8);
    let evidence = Arc::new(CacheEvidence::default());
    let handle = spawn_server(cache_config(run()), Arc::clone(&generator), pool()).unwrap();
    let previous_receipt = handle.acceptor().accept(old_server).unwrap();
    let mut previous = client(
        old_transport,
        Arc::clone(generator.content()),
        subscription(previous_receipt.session(), 1),
    );
    let current_receipt = handle
        .acceptor()
        .accept(CacheTransport {
            inner: new_server,
            evidence: Arc::clone(&evidence),
        })
        .unwrap();
    let current = cache_client(
        new_transport,
        Arc::clone(generator.content()),
        run(),
        current_receipt.session(),
    );
    let sub = previous
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(VIEW_GROUP, cache_center(), 1, 0, 0, 0)
        .unwrap();
    await_view(&mut previous, VIEW_GROUP, sub, &cache_keys());
    CachePair {
        generator,
        previous,
        current,
        handle,
        evidence,
        receipts: [previous_receipt, current_receipt],
    }
}

fn previous_run_cache() -> (Arc<CountedTerrain>, Arc<ConfirmedView>) {
    let CachePair {
        generator,
        previous,
        current,
        handle,
        ..
    } = cache_pair();
    let view = Arc::clone(confirmed(&previous));
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    drop(current);
    drop(previous);
    (generator, view)
}

struct CacheConnection {
    app: App,
    handle: host::ServerHandle,
    evidence: Arc<CacheEvidence>,
    subscription: SubscriptionId,
    receipt: ConnectionReceipt,
}

fn cache_connection(generator: Arc<CountedTerrain>, world_run: WorldRun) -> CacheConnection {
    let (transport, server) = connection(8);
    let evidence = Arc::new(CacheEvidence::default());
    let content = Arc::clone(generator.content());
    let handle = spawn_server(cache_config(world_run), generator, pool()).unwrap();
    let receipt = handle
        .acceptor()
        .accept(CacheTransport {
            inner: server,
            evidence: Arc::clone(&evidence),
        })
        .unwrap();
    let subscription = subscription(receipt.session(), 1);
    let app = cache_client(transport, content, world_run, receipt.session());
    CacheConnection {
        app,
        handle,
        evidence,
        subscription,
        receipt,
    }
}

fn interest_pair(
    config: &ServerConfig,
) -> (
    App,
    host::ServerHandle,
    Arc<InterestEvidence>,
    ConnectionReceipt,
) {
    let generator = source(false);
    let content = Arc::clone(generator.content());
    let (transport, server) = connection(8);
    let evidence = Arc::new(InterestEvidence::default());
    let handle = spawn_server(*config, generator, pool()).unwrap();
    let receipt = handle
        .acceptor()
        .accept(InterestTransport {
            inner: server,
            evidence: Arc::clone(&evidence),
        })
        .unwrap();
    let app = cache_client(
        InterestClientTransport {
            inner: transport,
            evidence: Arc::clone(&evidence),
        },
        content,
        run(),
        receipt.session(),
    );
    (app, handle, evidence, receipt)
}

#[track_caller]
fn await_interest_result(
    app: &mut App,
    evidence: &InterestEvidence,
    subscription: SubscriptionId,
    version: u64,
) -> net::InterestResponse {
    let started = Instant::now();
    let deadline = started + ASYNC_WAIT;
    loop {
        app.update();
        let client = app.world().resource::<ClientSession>();
        assert_eq!(client.status(), ConnectionStatus::Online);
        // 接收记录只在本次 update 的同步消费路径生成，避免用服务端入队代替客户端处理完成。
        if let Some(response) = evidence
            .received_results
            .lock()
            .unwrap()
            .iter()
            .find(|response| {
                response.subscription() == subscription
                    && response.processed_version().get().get() == version
            })
            .copied()
        {
            return response;
        }
        assert!(
            Instant::now() < deadline,
            "观察结果护栏超限：site={} elapsed={:?} subscription={subscription:?} version={version} received={:?}",
            std::panic::Location::caller(),
            started.elapsed(),
            evidence.received_results.lock().unwrap(),
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn corrupted_cache(snapshot: &ChunkSnapshot) -> Arc<ChunkSnapshot> {
    let mut editor = snapshot.data().data().edit();
    editor.set_block(
        ChunkIndex::from_coords([0, 31, 0]).unwrap(),
        voxel::BlockId(1),
    );
    Arc::new(
        world_state::ChunkSnapshot::new(
            snapshot.key(),
            snapshot.generation(),
            ContentChunk::new(Arc::clone(snapshot.data().content()), editor.finish()).unwrap(),
            snapshot.column_versions(),
            snapshot.changed_at(),
            snapshot.brick_changes().clone(),
        )
        .unwrap(),
    )
}

#[track_caller]
fn await_cache_install(app: &mut App, evidence: &CacheEvidence, batch: net::BatchId) {
    let started = Instant::now();
    let deadline = started + ASYNC_WAIT;
    let installed = || evidence.installed.lock().unwrap().contains(&batch);
    while !installed() {
        app.update();
        assert_eq!(
            app.world().resource::<ClientSession>().status(),
            ConnectionStatus::Online
        );
        if installed() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "缓存采用回执护栏超限：site={} elapsed={:?} batch={batch:?} installed={:?}",
            std::panic::Location::caller(),
            started.elapsed(),
            evidence.installed.lock().unwrap(),
        );
        thread::sleep(Duration::from_millis(1));
    }
}

// 重启后仅用缓存载荷重建当前世代目标，每批候选在显式采用前保持原确认视图。
#[test]
fn restarted_server_rebinds_cached_payloads_before_atomic_adoption() {
    let (generator, previous) = previous_run_cache();
    let original = previous
        .chunks()
        .map(|chunk| (chunk.key(), chunk.revision_id()))
        .collect::<Vec<_>>();
    let world_run = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    let mut cache =
        CachedChunks::new(world_run.world, generator.content().id(), cache_limits()).unwrap();
    for snapshot in previous.chunks() {
        cache.try_insert(Arc::new(snapshot.clone())).unwrap();
    }
    let Lookup::Known(surface) = previous.snapshot(cache_center()) else {
        panic!("缓存中心的真实地表块");
    };
    let sample = surface.data().data().get(ChunkIndex::new(0).unwrap());
    assert_ne!(sample.natural.material(), voxel::NaturalId(0));
    let CacheConnection {
        mut app,
        handle,
        evidence,
        subscription: sub,
        receipt,
    } = cache_connection(generator, world_run);
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        client.import_cache(cache).unwrap();
        assert_eq!(
            client
                .request(VIEW_GROUP, cache_center(), 1, 0, 0, 0)
                .unwrap(),
            sub
        );
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut batches = Vec::new();
    while confirmed(&app).len() != cache_keys().len() {
        let before = Arc::clone(confirmed(&app));
        app.update();
        assert!(Arc::ptr_eq(&before, confirmed(&app)));
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.status(), ConnectionStatus::Online);
        if let Some(candidate) = client.prepare(VIEW_GROUP, Instant::now()).unwrap() {
            let batch = candidate.id();
            assert!(Arc::ptr_eq(
                &before,
                client.replica(VIEW_GROUP).unwrap().confirmed()
            ));
            assert!(candidate.view().len() > before.len());
            assert!(candidate.view().len() <= cache_keys().len());
            assert!(!evidence.installed.lock().unwrap().contains(&batch));
            assert!(evidence.transfers.lock().unwrap().is_empty());
            assert_eq!(
                client.adopt(VIEW_GROUP, candidate, Instant::now()).unwrap(),
                AdoptOutcome::Applied(batch)
            );
            batches.push(batch);
        }
        assert!(Instant::now() < deadline, "缓存目标未形成完整候选");
        thread::sleep(Duration::from_millis(1));
    }
    await_cache_install(&mut app, &evidence, *batches.last().unwrap());
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(
        evidence.installed.lock().unwrap().as_slice(),
        batches.as_slice()
    );
    assert_eq!(evidence.pages.load(Ordering::Acquire), cache_keys().len());
    let targets = evidence.targets.lock().unwrap();
    assert_eq!(targets.len(), cache_keys().len());
    for (target_batch, target) in targets.iter() {
        assert!(batches.contains(target_batch));
        let Lookup::Known(snapshot) = confirmed(&app).snapshot(target.key()) else {
            panic!("缓存目标未采用")
        };
        assert_eq!(snapshot.changed_at().run(), world_run);
        assert_eq!(ChunkUpdate::full(snapshot.clone()).target(), target);
        let voxel::Lookup::Known(old) = previous.snapshot(target.key()) else {
            panic!("原缓存")
        };
        assert_eq!(old.changed_at().run(), run());
        assert_ne!(old.revision_id(), snapshot.revision_id());
        assert_eq!(old.content_id(), snapshot.content_id());
    }
    drop(targets);
    for (key, revision) in original {
        let voxel::Lookup::Known(snapshot) = previous.snapshot(key) else {
            panic!("原缓存")
        };
        assert_eq!(snapshot.revision_id(), revision);
    }
    assert!(evidence.transfers.lock().unwrap().is_empty());
    assert!(evidence.repairs.lock().unwrap().is_empty());
}

// 同宿主新会话保留已验证命中，坏缓存只为该冻结目标回退一次 Full，整批统一采用。
#[test]
fn a_new_session_repairs_only_the_corrupted_cache_entry_in_the_frozen_batch() {
    let CachePair {
        previous,
        mut current,
        handle,
        evidence,
        receipts,
        ..
    } = cache_pair();
    let old = Arc::clone(confirmed(&previous));
    let damaged = cache_center();
    let voxel::Lookup::Known(original) = old.snapshot(damaged) else {
        panic!("原缓存")
    };
    let corrupt = corrupted_cache(original);
    assert_ne!(corrupt.content_id(), original.content_id());
    *evidence.replace_claim.lock().unwrap() = Some((damaged, original.content_id()));
    let mut cache =
        CachedChunks::new(run().world, original.data().content().id(), cache_limits()).unwrap();
    for snapshot in old.chunks() {
        let cached = if snapshot.key() == damaged {
            Arc::clone(&corrupt)
        } else {
            Arc::new(snapshot.clone())
        };
        cache.try_insert(cached).unwrap();
    }
    let sub = subscription(receipts[1].session(), 1);
    {
        let mut client = current.world_mut().resource_mut::<ClientSession>();
        client.import_cache(cache).unwrap();
        assert_eq!(
            client
                .request(VIEW_GROUP, cache_center(), 1, 0, 0, 0)
                .unwrap(),
            sub
        );
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    let candidate = loop {
        current.update();
        let mut client = current.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.status(), ConnectionStatus::Online);
        assert_eq!(client.replica(VIEW_GROUP).unwrap().confirmed().at(), None);
        if let Some(candidate) = client.prepare(VIEW_GROUP, Instant::now()).unwrap() {
            break candidate;
        }
        assert!(Instant::now() < deadline, "单项缓存回退未形成完整候选");
        thread::sleep(Duration::from_millis(1));
    };
    let batch = candidate.id();
    assert_eq!(candidate.view().len(), cache_keys().len());
    assert!(evidence.installed.lock().unwrap().is_empty());
    assert_eq!(
        current
            .world_mut()
            .resource_mut::<ClientSession>()
            .adopt(VIEW_GROUP, candidate, Instant::now())
            .unwrap(),
        AdoptOutcome::Applied(batch)
    );
    await_cache_install(&mut current, &evidence, batch);
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(
        receipts
            .iter()
            .all(|receipt| matches!(receipt.end(), Some(ConnectionEnd::HostEnded)))
    );
    let repaired = (batch, damaged, original.revision_id());
    assert_eq!(evidence.repairs.lock().unwrap().as_slice(), [repaired]);
    assert_eq!(evidence.transfers.lock().unwrap().as_slice(), [repaired]);
    assert_eq!(evidence.installed.lock().unwrap().as_slice(), [batch]);
    assert_eq!(evidence.pages.load(Ordering::Acquire), cache_keys().len());
    let targets = evidence.targets.lock().unwrap();
    assert_eq!(targets.len(), cache_keys().len());
    for (target_batch, target) in targets.iter() {
        assert_eq!(*target_batch, batch);
        assert_eq!(target_batch.subscription(), sub);
        let voxel::Lookup::Known(snapshot) = confirmed(&current).snapshot(target.key()) else {
            panic!("新确认区域")
        };
        assert_eq!(ChunkUpdate::full(snapshot.clone()).target(), target);
        let voxel::Lookup::Known(previous) = old.snapshot(target.key()) else {
            panic!("旧确认区域")
        };
        assert_eq!(snapshot.revision_id(), previous.revision_id());
    }
    drop(targets);
    let corrupted_index = ChunkIndex::from_coords([0, 31, 0]).unwrap();
    assert_eq!(
        original.data().data().get(corrupted_index),
        VoxelSample::AIR
    );
    assert_eq!(
        confirmed(&previous).subscription(),
        subscription(receipts[0].session(), 1)
    );
}

// 真实两端周期审计发现逐条事实未暴露的漏删，重建持有账后仅用 Full 补齐缺口并正常采用。
#[test]
fn periodic_audit_repairs_a_silent_held_ledger_drift_between_real_apps() {
    let generator = source(false);
    let (transport, server) = connection(8);
    let evidence = Arc::new(AuditEvidence::default());
    let mut cfg = config();
    cfg.sessions.audit.interval = Duration::from_millis(10);
    cfg.sessions.audit.entries_per_tick_per_connection = count(1);
    cfg.sessions.audit.page_entries = std::num::NonZeroU32::MIN;
    let handle = spawn_server(cfg, Arc::clone(&generator), pool()).unwrap();
    let receipt = handle
        .acceptor()
        .accept(LedgerDriftTransport {
            inner: server,
            evidence: Arc::clone(&evidence),
        })
        .unwrap();
    let sub = subscription(receipt.session(), 1);
    let mut app = client(transport, Arc::clone(generator.content()), sub);
    let keys = interest_keys(key(0), 1);
    subscribe(&mut app, sub, 0, 1);
    await_view(&mut app, VIEW_GROUP, sub, &keys);
    let before = confirmed(&app).holding_boundary().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let result = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .discard(VIEW_GROUP, vec![key(0)]);
        match result {
            Ok(1) => break,
            Err(replica::ClientError::AuditFrozen) => app.update(),
            result => panic!("实际丢弃失败：{result:?}"),
        }
        assert!(Instant::now() < deadline, "审计未在预算内释放丢弃门控");
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(confirmed(&app).held_len(), keys.len() - 1);
    assert_eq!(confirmed(&app).holding_boundary(), Some(before));
    loop {
        app.update();
        let session = app.world().resource::<ClientSession>();
        assert_eq!(session.status(), ConnectionStatus::Online);
        if evidence.full_after_close.load(Ordering::Acquire)
            && confirmed(&app).held_len() == keys.len()
            && confirmed(&app)
                .holding_boundary()
                .is_some_and(|boundary| boundary.batch().serial() > before.batch().serial())
        {
            break;
        }
        assert!(Instant::now() < deadline, "持有账漂移未通过完整审计补齐");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(evidence.pages.load(Ordering::Acquire) >= 2);
    assert!(evidence.dropped.load(Ordering::Acquire));
    assert!(evidence.reconciled.load(Ordering::Acquire));
    assert!(evidence.closed.load(Ordering::Acquire));
    assert_eq!(confirmed(&app).subscription(), sub);
    assert_eq!(confirmed(&app).at(), Some(before.at()));
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 容量拒绝保留有效批准与确认视图；释放其他需求后，同偏好保持合并，明确重试使用新版本获批。
#[test]
fn rejected_interest_preserves_the_view_until_an_explicit_retry_gets_capacity() {
    let mut config = config();
    config.residency.max_interest_work = count(27);
    let (mut app, handle, evidence, receipt) = interest_pair(&config);
    evidence.chunks_open.store(true, Ordering::Release);
    app.add_systems(Update, adopt_ready.in_set(ClientSet::Adopt));
    let sub = subscription(receipt.session(), 1);
    subscribe(&mut app, sub, 0, 0);
    let other_group = GroupId(1);
    let other = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(other_group, key(100), 0, 0, 0, 0)
        .unwrap();
    await_view(&mut app, VIEW_GROUP, sub, &[key(0)]);
    await_view(&mut app, other_group, other, &[key(100)]);
    let old = Arc::clone(confirmed(&app));
    let approved = app
        .world()
        .resource::<ClientSession>()
        .interest_approval(VIEW_GROUP)
        .unwrap();
    subscribe(&mut app, sub, 0, 1);
    let rejected = await_interest_result(&mut app, &evidence, sub, 2);
    assert_eq!(
        rejected.outcome(),
        net::InterestOutcome::Rejected(net::InterestRejection::Capacity)
    );
    assert_eq!(rejected.approved(), Some(approved));
    let client = app.world().resource::<ClientSession>();
    assert_eq!(client.status(), ConnectionStatus::Online);
    assert_eq!(client.interest_approval(VIEW_GROUP), Some(approved));
    assert!(Arc::ptr_eq(&old, confirmed(&app)));
    assert_eq!(confirmed(&app).len(), 1);
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .cancel(other_group)
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    while !evidence.cancelled.lock().unwrap().contains(&other) {
        app.update();
        assert!(Instant::now() < deadline, "其他组需求未送达取消");
        thread::sleep(Duration::from_millis(1));
    }
    subscribe(&mut app, sub, 0, 1);
    app.update();
    assert!(Arc::ptr_eq(&old, confirmed(&app)));
    app.world_mut()
        .resource_mut::<ClientSession>()
        .retry_interest(VIEW_GROUP)
        .unwrap();
    let retried = await_interest_result(&mut app, &evidence, sub, 3);
    assert_eq!(retried.outcome(), net::InterestOutcome::Accepted);
    let current = retried.approved().unwrap();
    assert_eq!(current.request_version().get().get(), 3);
    assert_eq!(current.display_radius(), 1);
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(VIEW_GROUP),
        Some(current)
    );
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(0), 1));
    assert!(matches!(old.snapshot(key(0)), Lookup::Known(_)));
    assert!(evidence.results.lock().unwrap().iter().all(|response| {
        response.subscription() != sub || response.processed_version().get().get() <= 3
    }));
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 新批准先到且旧载荷背压时，旧批仍按冻结批准完整采用和 Installed，当前批准始终保持新版。
#[test]
fn an_old_frozen_batch_installs_after_a_new_approval_without_reverting_it() {
    let (mut app, handle, evidence, receipt) = interest_pair(&config());
    let sub = subscription(receipt.session(), 1);
    subscribe(&mut app, sub, 0, 1);
    let deadline = Instant::now() + Duration::from_secs(10);
    let old = loop {
        app.update();
        if let Some(manifest) = evidence.manifests.lock().unwrap().first().cloned() {
            break manifest;
        }
        assert!(Instant::now() < deadline, "旧批未冻结并发送清单");
        thread::sleep(Duration::from_millis(1));
    };
    assert!(!old.required().is_empty());
    subscribe(&mut app, sub, 10, 0);
    let current = await_interest_result(&mut app, &evidence, sub, 2)
        .approved()
        .unwrap();
    assert_eq!(current.center(), key(10));
    assert_eq!(old.approval().center(), key(0));
    assert!(old.required().iter().all(|&key| key != current.center()));
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert!(
            client
                .prepare(VIEW_GROUP, Instant::now())
                .unwrap()
                .is_none()
        );
        assert_eq!(client.replica(VIEW_GROUP).unwrap().confirmed().at(), None);
    }
    assert!(evidence.installed.lock().unwrap().is_empty());
    evidence.chunks_open.store(true, Ordering::Release);
    let candidate = loop {
        app.update();
        if let Some(candidate) = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .prepare(VIEW_GROUP, Instant::now())
            .unwrap()
        {
            break candidate;
        }
        assert!(Instant::now() < deadline, "旧冻结目标未组成完整候选");
        thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(candidate.id(), old.id());
    assert_eq!(candidate.approval(), old.approval());
    assert!(
        old.required()
            .iter()
            .all(|&key| { matches!(candidate.view().snapshot(key), Lookup::Known(_)) })
    );
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.interest_approval(VIEW_GROUP), Some(current));
        assert_eq!(
            client.adopt(VIEW_GROUP, candidate, Instant::now()).unwrap(),
            AdoptOutcome::Applied(old.id())
        );
        assert_eq!(client.interest_approval(VIEW_GROUP), Some(current));
    }
    app.add_systems(Update, adopt_ready.in_set(ClientSet::Adopt));
    await_view(&mut app, VIEW_GROUP, sub, &[key(10)]);
    assert!(evidence.installed.lock().unwrap().contains(&old.id()));
    assert!(
        evidence
            .manifests
            .lock()
            .unwrap()
            .iter()
            .any(|manifest| { manifest.id() != old.id() && manifest.approval() == current })
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(VIEW_GROUP),
        Some(current)
    );
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 往返移动在同一订阅内替换真实目录，已离开区域卸载，持有的旧视图仍可读。
#[test]
fn moving_interest_reuses_subscription_and_preserves_old_view() {
    let generator = source(false);
    let (transport, server) = connection(8);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    let sub = subscription(receipt.session(), 1);
    let mut app = client(transport, Arc::clone(generator.content()), sub);
    subscribe(&mut app, sub, 0, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(0), 1));
    let old = Arc::clone(confirmed(&app));
    subscribe(&mut app, sub, 4, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(4), 1));
    assert!(matches!(
        confirmed(&app).snapshot(key(0)),
        voxel::Lookup::NotResident
    ));
    assert!(matches!(old.snapshot(key(0)), voxel::Lookup::Known(_)));
    subscribe(&mut app, sub, 0, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(0), 1));
    assert_eq!(generator.calls.lock().unwrap().get(&key(0)), Some(&2));
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(report.ticks > 0);
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(Arc::strong_count(&generator), 1);
}

// 控制通知受阻后仍供给各组的最新需求，合并期间的中间移动。
#[test]
fn blocked_control_delivery_coalesces_moves_and_serves_each_groups_latest_request() {
    let generator = source(false);
    let (transport, server) = connection(1);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    let mut app = client(
        transport,
        Arc::clone(generator.content()),
        subscription(receipt.session(), 1),
    );
    let moving_group = GroupId(10);
    let first = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(moving_group, key(0), 0, 0, 0, 0)
        .unwrap();
    assert_eq!(first, subscription(receipt.session(), 1));
    app.update();
    let mut latest = first;
    for x in 1..=1000 {
        latest = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .request(moving_group, key(x), 0, 0, 0, 0)
            .unwrap();
    }
    let other_group = GroupId(1);
    let other = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(other_group, key(-1), 0, 0, 0, 0)
        .unwrap();
    app.update();
    assert_eq!(app.world().resource::<ClientSession>().group_count(), 2);
    assert_eq!(latest, first);
    await_view(&mut app, moving_group, latest, &[key(1000)]);
    await_view(&mut app, other_group, other, &[key(-1)]);
    assert!(matches!(
        app.world()
            .resource::<ClientSession>()
            .replica(moving_group)
            .unwrap()
            .confirmed()
            .snapshot(key(1000)),
        voxel::Lookup::Known(_)
    ));
    let calls = generator.calls.lock().unwrap();
    assert!(
        calls
            .keys()
            .all(|observed| [key(0), key(1000), key(-1)].contains(observed))
    );
    drop(calls);
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 慢连接超期后归还责任槽，新会话能重新采用，另一连接持续服务。
#[test]
fn slow_connections_retire_within_bounds_while_other_connections_keep_progressing() {
    let generator = source(false);
    let (mut slow, slow_server) = connection(1);
    let (fast, fast_server) = connection(8);
    let mut cfg = config();
    cfg.sessions.batch_max_age = Duration::from_secs(1);
    let handle = spawn_server(cfg, Arc::clone(&generator), pool()).unwrap();
    let slow_receipt = handle.acceptor().accept(slow_server).unwrap();
    let fast_receipt = handle.acceptor().accept(fast_server).unwrap();
    let slow_sub = subscription(slow_receipt.session(), 1);
    slow.try_send(ClientControl::Subscribe {
        subscription: slow_sub,
        request: interest_request(key(0), 1, 1),
    })
    .unwrap();
    let sub = subscription(fast_receipt.session(), 1);
    let mut app = client(fast, Arc::clone(generator.content()), sub);
    subscribe(&mut app, sub, 4, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(4), 1));
    let before = handle.completed_ticks();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match slow.try_receive_control(receive_limits()) {
            Err(ReceiveError::Disconnected) => break,
            Err(ReceiveError::TooLarge) => panic!("模拟传输意外超出接收额度"),
            Ok(_) | Err(ReceiveError::Empty) => {}
        }
        assert!(Instant::now() < deadline, "慢连接未按预算退出");
        thread::sleep(Duration::from_millis(1));
    }
    assert!(handle.completed_ticks() > before);
    subscribe(&mut app, sub, 8, 1);
    await_view(&mut app, VIEW_GROUP, sub, &interest_keys(key(8), 1));
    let (transport, server) = connection(8);
    let reconnected_receipt = accept_after_retirement(&handle, server);
    assert_ne!(reconnected_receipt.session(), slow_receipt.session());
    let new_sub = subscription(reconnected_receipt.session(), 1);
    let mut reconnected = client(transport, Arc::clone(generator.content()), new_sub);
    subscribe(&mut reconnected, new_sub, 12, 0);
    await_view(&mut reconnected, VIEW_GROUP, new_sub, &[key(12)]);
    assert!(handle.completed_ticks() > before);
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(
        slow_receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::TimedOut))
    ));
    assert!(matches!(fast_receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(
        reconnected_receipt.end(),
        Some(ConnectionEnd::HostEnded)
    ));
}

// 单连接容量故障保持世界服务，新会话复用清理后的槽位取得当前事实。
#[test]
fn delivery_capacity_failures_preserve_other_connections_and_the_world() {
    let mut generator = source(false);
    let terrain = Arc::get_mut(&mut generator).unwrap();
    terrain.base = TerrainGenerator::new(
        Arc::clone(terrain.content()),
        TerrainParameters {
            base_height: 16,
            relief: 0,
            caves: false,
            ..TerrainParameters::default()
        },
        &TerrainBindings::default(),
    )
    .unwrap();
    let surface = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let mut scratch = Scratch::default();
    let mut initial_delivery_bytes = |key: ChunkKey| {
        let snapshot = world_state::ChunkSnapshot::baseline(
            run(),
            key,
            generator.input_id(key.space()),
            generator.base.chunk(key, &mut scratch).unwrap(),
        );
        let full = size_of::<world_state::ChunkUpdate>()
            + snapshot.data().data().memory_usage().heap_bytes
            + snapshot.brick_changes().memory_usage().heap_bytes;
        // 首次交付同时持有冻结目标与待发 Full，传输接纳只释放后者。
        2 * full
    };
    let budget = initial_delivery_bytes(key(4)) + 8 * 1024;
    // 预算另含批次元数据与构造峰值余量；完整地表载荷仍超过该额度。
    assert!(initial_delivery_bytes(surface) > budget);
    let (mut large, large_server) = connection(8);
    let (fast, fast_server) = connection(8);
    let mut cfg = config();
    cfg.sessions.pending_payload_bytes = count(budget);
    let handle = spawn_server(cfg, Arc::clone(&generator), pool()).unwrap();
    let large_receipt = handle.acceptor().accept(large_server).unwrap();
    let fast_receipt = handle.acceptor().accept(fast_server).unwrap();
    large
        .try_send(ClientControl::Subscribe {
            subscription: subscription(large_receipt.session(), 1),
            request: interest_request(surface, 0, 1),
        })
        .unwrap();
    let sub = subscription(fast_receipt.session(), 1);
    let mut app = client(fast, Arc::clone(generator.content()), sub);
    subscribe(&mut app, sub, 4, 0);
    await_view(&mut app, VIEW_GROUP, sub, &[key(4)]);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if matches!(
            large.try_receive_control(receive_limits()),
            Err(ReceiveError::Disconnected)
        ) {
            break;
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let (transport, server) = connection(8);
    let reconnected_receipt = accept_after_retirement(&handle, server);
    assert_ne!(reconnected_receipt.session(), large_receipt.session());
    let new_sub = subscription(reconnected_receipt.session(), 1);
    let mut reconnected = client(transport, Arc::clone(generator.content()), new_sub);
    subscribe(&mut reconnected, new_sub, 8, 0);
    await_view(&mut reconnected, VIEW_GROUP, new_sub, &[key(8)]);
    subscribe(&mut app, sub, 12, 0);
    await_view(&mut app, VIEW_GROUP, sub, &[key(12)]);
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(
        large_receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::Capacity))
    ));
    assert!(matches!(fast_receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(
        reconnected_receipt.end(),
        Some(ConnectionEnd::HostEnded)
    ));
}

// 生成致命故障结束服务运行，并在关闭返回前释放任务持有的生成器。
#[test]
fn fatal_generation_faults_stop_the_host_and_release_the_generator() {
    let generator = source(true);
    let (mut client, server) = connection(8);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(receipt.session(), 1),
            request: interest_request(key(0), 1, 0),
        })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !matches!(
        client.try_receive_control(receive_limits()),
        Err(ReceiveError::Disconnected)
    ) {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(
        report.reason,
        ServerExitReason::Failed(ServerFault::Generation(_))
    ));
    assert_eq!(Arc::strong_count(&generator), 1);
}

// 工作线程直接丢弃服务句柄后及时返回，真实生成完成后才释放生成器。
#[test]
fn dropping_the_handle_on_a_worker_returns_before_generation_completes() {
    let (gate, started) = gate();
    let release = ReleaseGate(Arc::clone(&gate));
    let generator = source_with(false, Some(gate));
    let held = Arc::downgrade(&generator);
    let shared = pool();
    let (mut client, server) = connection(8);
    let handle = spawn_server(config(), generator, Arc::clone(&shared)).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: subscription(receipt.session(), 1),
            request: interest_request(key(0), 0, 0),
        })
        .unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    let (finished, receiver) = mpsc::channel();
    shared.spawn(move || {
        drop(handle);
        finished.send(()).unwrap();
    });
    receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(held.strong_count() > 0);
    drop(release);
    let deadline = Instant::now() + Duration::from_secs(5);
    while held.strong_count() != 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(held.strong_count(), 0);
}

// 停止服务先关闭传输，真实生成仍持有任务资源并阻止最终关闭完成。
#[test]
fn stopping_closes_connections_before_waiting_for_generation() {
    let (gate, started) = gate();
    let release = ReleaseGate(Arc::clone(&gate));
    let generator = source_with(false, Some(Arc::clone(&gate)));
    let (mut client, server) = connection(8);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    let sub = subscription(receipt.session(), 1);
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub,
            request: interest_request(key(0), 0, 0),
        })
        .unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    handle.request_stop();
    let (finished, receiver) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let report = handle.shutdown().wait().unwrap();
        // 断言失败会先丢弃接收端，等待方仍完成任务域回收。
        let _ = finished.send(report);
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match client.try_receive_control(receive_limits()) {
            Err(ReceiveError::Disconnected) => break,
            Ok(_) | Err(ReceiveError::Empty) => {}
            Err(error) => panic!("观察停止后的连接状态失败：{error}"),
        }
        assert!(Instant::now() < deadline, "停止服务仍等待生成才关闭连接");
        thread::yield_now();
    }
    // 门闩超时会污染锁；取得未释放的健康锁证明断开先于真实生成退出。
    assert!(!*gate.open.lock().unwrap());
    assert!(matches!(
        client.try_send(ClientControl::Cancel(sub)),
        Err(SendRejected::Disconnected(_))
    ));
    assert!(matches!(
        client.try_receive_chunk(receive_limits()),
        Err(ReceiveError::Disconnected)
    ));
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    assert!(Arc::strong_count(&generator) > 1);
    drop(release);
    let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert_eq!(receipt.session(), sub.session());
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(Arc::strong_count(&generator), 1);
}

// 模拟故障先隔离连接，最终报告仍等待真实生成结束并保留原世界故障。
#[test]
fn simulation_failure_closes_connections_before_waiting_for_generation() {
    let (gate, started) = gate();
    let release = ReleaseGate(Arc::clone(&gate));
    let generator = source_with(false, Some(Arc::clone(&gate)));
    let panic = Arc::new(AtomicBool::new(false));
    let (triggered, occurred) = mpsc::channel();
    let (mut client, server) = connection(8);
    let transport = PanickingTransport {
        inner: server,
        panic: Arc::clone(&panic),
        triggered,
    };
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(transport).unwrap();
    let sub = subscription(receipt.session(), 1);
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub,
            request: interest_request(key(0), 0, 0),
        })
        .unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    panic.store(true, Ordering::Release);
    occurred.recv_timeout(Duration::from_secs(5)).unwrap();
    let (finished, receiver) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let report = handle.shutdown().wait().unwrap();
        // 断言失败会先丢弃接收端，等待方仍完成任务域回收。
        let _ = finished.send(report);
    });
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        match client.try_receive_control(receive_limits()) {
            Err(ReceiveError::Disconnected) => break,
            Ok(_) | Err(ReceiveError::Empty) => {}
            Err(error) => panic!("观察模拟故障后的连接状态失败：{error}"),
        }
        assert!(Instant::now() < deadline, "模拟故障仍等待生成才关闭连接");
        thread::yield_now();
    }
    assert!(!*gate.open.lock().unwrap());
    assert!(matches!(
        client.try_send(ClientControl::Cancel(sub)),
        Err(SendRejected::Disconnected(_))
    ));
    assert!(matches!(
        client.try_receive_chunk(receive_limits()),
        Err(ReceiveError::Disconnected)
    ));
    assert!(matches!(
        receiver.try_recv(),
        Err(mpsc::TryRecvError::Empty)
    ));
    assert!(Arc::strong_count(&generator) > 1);
    drop(release);
    let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
    assert!(
        matches!(report.reason, ServerExitReason::Failed(ServerFault::Panic(ref message)) if message.contains("模拟线程传输故障注入"))
    );
    assert_eq!(receipt.session(), sub.session());
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(Arc::strong_count(&generator), 1);
}

// 负坐标与远坐标的确认载荷保留生成来源，并与服务端真实生成的采样点一致。
#[test]
fn confirmed_samples_match_generation_at_negative_and_distant_coordinates() {
    let generator = source(false);
    let (transport, server) = connection(8);
    let handle = spawn_server(config(), Arc::clone(&generator), pool()).unwrap();
    let receipt = handle.acceptor().accept(server).unwrap();
    let sub = subscription(receipt.session(), 1);
    let mut app = client(transport, Arc::clone(generator.content()), sub);
    for coords in [[-1, -1, 0], [1_i64 << 50, -1, 0]] {
        let key = ChunkKey::new(SpaceId(1), coords).unwrap();
        let requested = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .request(VIEW_GROUP, key, 0, 0, 0, 0)
            .unwrap();
        assert_eq!(requested, sub);
        await_view(&mut app, VIEW_GROUP, sub, &[key]);
        let voxel::Lookup::Known(snapshot) = confirmed(&app).snapshot(key) else {
            panic!("完整区域");
        };
        assert_eq!(snapshot.generation(), generator.input_id(key.space()));
        assert!(Arc::ptr_eq(snapshot.data().content(), generator.content()));
        for linear in [0, 1023, 16_384, 32_767] {
            let index = ChunkIndex::new(linear).unwrap();
            let local = index.coords();
            let pos = WorldPos::new(
                key.space(),
                std::array::from_fn(|axis| key.origin().coords[axis] + i64::from(local[axis])),
            );
            assert_eq!(snapshot.data().data().get(index), generator.point(pos));
        }
    }
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 停止请求唤醒长 tick 等待，使服务在等待间隔结束前完成关闭。
#[test]
fn stop_requests_wake_long_tick_waits() {
    let mut cfg = config();
    cfg.tick_interval = Duration::from_mins(1);
    let handle = spawn_server(cfg, source(false), pool()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while handle.completed_ticks() == 0 {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        sender.send(handle.shutdown().wait().unwrap()).unwrap();
    });
    let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
}

// 已运行宿主回收旧连接后分配新身份；旧订阅与旧批回执只终止错误连接，后续会话仍能采用。
#[test]
fn runtime_reentry_rejects_old_subscription_and_batch_messages() {
    let generator = source(false);
    let mut cfg = config();
    cfg.sessions.connections = count(1);
    let handle = spawn_server(cfg, Arc::clone(&generator), pool()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while handle.completed_ticks() < 2 {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(1));
    }
    let (transport, server) = connection(8);
    let original = handle.acceptor().accept(server).unwrap();
    let old_sub = subscription(original.session(), 1);
    let mut previous = client(transport, Arc::clone(generator.content()), old_sub);
    subscribe(&mut previous, old_sub, 0, 0);
    await_view(&mut previous, VIEW_GROUP, old_sub, &[key(0)]);
    let old_view = Arc::clone(confirmed(&previous));
    let old_batch = old_view.holding_boundary().unwrap().batch();
    previous
        .world_mut()
        .resource_mut::<ClientSession>()
        .disconnect();

    let stale = [
        ClientControl::Cancel(old_sub),
        ClientControl::Installed {
            fact: NonZeroU64::MIN,
            batch: old_batch,
            discarded: Box::new([]),
        },
    ];
    let mut last_session = original.session();
    for message in stale {
        let (mut client, server) = connection(8);
        let receipt = accept_after_retirement(&handle, server);
        assert_ne!(receipt.session(), original.session());
        assert_ne!(receipt.session(), last_session);
        last_session = receipt.session();
        let sub = subscription(receipt.session(), 1);
        client
            .try_send(ClientControl::Subscribe {
                subscription: sub,
                request: interest_request(key(4), 0, 0),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut manifest = None;
        let mut chunk = None;
        while manifest.is_none() || chunk.is_none() {
            match client.try_receive_control(receive_limits()) {
                Ok(ServerControl::Manifest(value)) => manifest = Some(value),
                Ok(ServerControl::InterestResult(_)) | Err(ReceiveError::Empty) => {}
                other => panic!("新会话清单供给失败：{other:?}"),
            }
            match client.try_receive_chunk(receive_limits()) {
                Ok(value) => chunk = Some(value),
                Err(ReceiveError::Empty) => {}
                other => panic!("新会话区块供给失败：{other:?}"),
            }
            assert!(Instant::now() < deadline, "新会话未供给完整冻结目标");
            thread::sleep(Duration::from_millis(1));
        }
        let manifest = manifest.unwrap();
        assert_eq!(manifest.id().subscription(), sub);
        assert_eq!(chunk.unwrap().batch, manifest.id());
        assert_eq!(sub.serial(), old_sub.serial());
        client.try_send(message).unwrap();
        while receipt.end().is_none() {
            assert!(Instant::now() < deadline, "旧会话消息未被新会话拒绝");
            thread::sleep(Duration::from_millis(1));
        }
        assert!(matches!(
            receipt.end(),
            Some(ConnectionEnd::Disconnected(
                DisconnectReason::InvalidRequest
            ))
        ));
        assert!(Arc::ptr_eq(&old_view, confirmed(&previous)));
        assert!(matches!(old_view.snapshot(key(0)), Lookup::Known(_)));
    }
    assert!(matches!(
        original.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::PeerClosed))
    ));
    let (transport, server) = connection(8);
    let receipt = accept_after_retirement(&handle, server);
    assert_ne!(receipt.session(), last_session);
    let sub = subscription(receipt.session(), 1);
    let mut current = client(transport, Arc::clone(generator.content()), sub);
    subscribe(&mut current, sub, 8, 0);
    await_view(&mut current, VIEW_GROUP, sub, &[key(8)]);
    assert!(handle.completed_ticks() > 2);
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
}

// 宿主完成退出后永久拒绝接纳，返还原 Local 端点且由调用方决定关闭时刻。
#[test]
fn a_stopped_runtime_returns_the_live_offered_endpoint() {
    let handle = spawn_server(config(), source(false), pool()).unwrap();
    let acceptor = handle.acceptor();
    let (mut first, server) = connection(8);
    let receipt = acceptor.accept(server).unwrap();
    assert!(matches!(
        handle.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert!(matches!(
        first.try_receive_control(receive_limits()),
        Err(ReceiveError::Disconnected)
    ));
    let (mut client, server) = connection(8);
    let Err(AcceptRejected::Closed(mut returned)) = acceptor.accept(server) else {
        panic!("退出后的宿主必须返还原端点");
    };
    let sub = subscription(receipt.session(), 1);
    client.try_send(ClientControl::Cancel(sub)).unwrap();
    assert!(
        matches!(returned.try_receive(receive_limits()), Ok(ClientControl::Cancel(id)) if id == sub)
    );
    drop(returned);
    assert!(matches!(
        client.try_send(ClientControl::Cancel(sub)),
        Err(SendRejected::Disconnected(_))
    ));
}

// 启动校验在创建宿主前拒绝零 tick 间隔。
#[test]
fn startup_rejects_a_zero_tick_interval() {
    let mut cfg = config();
    cfg.tick_interval = Duration::ZERO;
    assert!(matches!(
        spawn_server(cfg, source(false), pool()),
        Err(StartError::InvalidConfiguration)
    ));
}

// 共享池内关闭返回可移交的凭证，由池外线程完成等待并接受独立看门狗验证。
#[test]
fn shutdown_on_the_shared_pool_transfers_waiting_outside_the_pool() {
    const CHILD: &str = "VERDANTOR_SERVER_SHUTDOWN_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = std::any::type_name_of_val(
            &shutdown_on_the_shared_pool_transfers_waiting_outside_the_pool,
        );
        let name = name.rsplit("::").next().unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(CHILD, "1")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                let output = child.wait_with_output().unwrap();
                assert!(
                    status.success(),
                    "{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                return;
            }
            if Instant::now() >= deadline {
                child.kill().unwrap();
                let output = child.wait_with_output().unwrap();
                panic!(
                    "服务端池内关闭死锁：{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
    let shared = Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap());
    let worker_pool = Arc::clone(&shared);
    let (mut client, server) = connection(8);
    let (sender, receiver) = mpsc::channel();
    shared.spawn(move || {
        let handle = spawn_server(config(), source(false), worker_pool).unwrap();
        let receipt = handle.acceptor().accept(server).unwrap();
        client
            .try_send(ClientControl::Subscribe {
                subscription: subscription(receipt.session(), 1),
                request: interest_request(key(0), 1, 0),
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while handle.completed_ticks() < 2 {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(1));
        }
        let Err(shutdown) = handle.shutdown().wait() else {
            panic!("不能在共享池内等待服务端任务域");
        };
        sender.send(shutdown).unwrap();
    });
    let report = receiver
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .wait()
        .unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
}
