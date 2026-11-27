use std::{
    num::{NonZeroUsize, TryFromIntError},
    path::PathBuf,
    sync::Arc,
    thread,
    time::Duration,
};

use rayon::ThreadPoolBuilder;
use uuid::Uuid;

use content::CompiledContent;
use content_io::{LoadLimits, load_artifact, load_packs};
use host::{ServerConfig, ServerHandle, TickBudget, spawn_persistent_server, spawn_server};
use net::{LocalClient, LocalLimits, LocalServer, QueueLimits, ReceiveLimits, local_connection};
use render::{DisplayLimits, NaturalDisplay, NaturalView};
use replica::{ClientLimits, ClientSession, ReplicaLimits};
use replication::{
    AcceptRejected, AuditLimits, CacheLimits, ConnectionReceipt, InterestLimits, ServerAcceptor,
    SessionLimits,
};
use world::ResidencyLimits;
use world_state::{RunEpoch, WorldId, WorldRun};
use worldgen::{Generator, TerrainBindings, TerrainGenerator, TerrainParameters};

use crate::config::{
    ContentInput, DEFAULT_RETENTION_EXTRA, DISPLAY_BUILD_BYTES, DISPLAY_MESH_BYTES, MAX_WAIT,
    Options, ThreadBudget, ViewDistance, required_input_halo_chunks,
};

use crate::error::StartupError;

const MIB: usize = 1024 * 1024;

/// 集成运行的装配结果，客户端仅通过会话读取确认事实。
pub(crate) struct Integrated {
    pub connection: ConnectedClient,
    pub connector: ClientConnector,
    pub display: NaturalDisplay,
    pub host: ServerHandle,
    pub threads: ThreadBudget,
}

/// 已由宿主接纳并绑定身份的一次客户端连接。
pub(crate) struct ConnectedClient {
    pub session: ClientSession,
    pub receipt: ConnectionReceipt,
}

/// 一次接纳尝试所持有的本地端点对；Full 时原样保留并重试。
pub(crate) struct PendingConnection {
    client: LocalClient,
    server: LocalServer,
}

/// 运行期建立新会话所需的长期不可变上下文。
pub(crate) struct ClientConnector {
    run: WorldRun,
    content: Arc<CompiledContent>,
    acceptor: ServerAcceptor,
    local_limits: LocalLimits,
    client_limits: ClientLimits,
}

pub(crate) enum ConnectAttempt {
    Accepted(Box<ConnectedClient>),
    Full(PendingConnection),
    Closed,
}

impl ClientConnector {
    pub(crate) fn new(
        run: WorldRun,
        content: Arc<CompiledContent>,
        acceptor: ServerAcceptor,
        local_limits: LocalLimits,
        client_limits: ClientLimits,
    ) -> Self {
        Self {
            run,
            content,
            acceptor,
            local_limits,
            client_limits,
        }
    }

    pub(crate) fn begin(&self) -> PendingConnection {
        let (client, server) = local_connection(self.local_limits);
        PendingConnection { client, server }
    }

    pub(crate) fn accept(
        &self,
        pending: PendingConnection,
    ) -> Result<ConnectAttempt, crate::error::ClientConfigError> {
        match self.acceptor.accept(pending.server) {
            Ok(receipt) => {
                let session = ClientSession::new(
                    self.run,
                    Arc::clone(&self.content),
                    receipt.session(),
                    self.client_limits,
                    pending.client,
                )?;
                Ok(ConnectAttempt::Accepted(Box::new(ConnectedClient {
                    session,
                    receipt,
                })))
            }
            Err(AcceptRejected::Full(server)) => Ok(ConnectAttempt::Full(PendingConnection {
                client: pending.client,
                server,
            })),
            Err(AcceptRejected::Closed(_server)) => Ok(ConnectAttempt::Closed),
        }
    }
}

enum WorldGenerator {
    Terrain(Arc<TerrainGenerator>),
    #[cfg(test)]
    Step(Arc<crate::tests::terrain::StepTerrain>),
}

impl WorldGenerator {
    fn content(&self) -> &Arc<CompiledContent> {
        match self {
            Self::Terrain(generator) => generator.content(),
            #[cfg(test)]
            Self::Step(generator) => generator.content(),
        }
    }
}

/// 跨临时世界复用的内容解释、生成配置及共享计算池。
///
/// 每次装配都创建独立运行身份、宿主、连接和显示任务域。
pub(crate) struct WorldFactory {
    generator: WorldGenerator,
    world_dir: Option<PathBuf>,
    terrain_parameters: TerrainParameters,
    shared: Arc<rayon::ThreadPool>,
    threads: ThreadBudget,
    task_capacity: NonZeroUsize,
    view_distance: ViewDistance,
    client_limits: ClientLimits,
    display_limits: DisplayLimits,
    local_limits: LocalLimits,
    #[cfg(feature = "profiling")]
    seed: u64,
}

impl WorldFactory {
    pub(crate) const fn is_persistent(&self) -> bool {
        self.world_dir.is_some()
    }

    fn prepare(
        options: &Options,
        generator: impl FnOnce(
            Arc<CompiledContent>,
            TerrainParameters,
        ) -> Result<WorldGenerator, StartupError>,
    ) -> Result<Self, StartupError> {
        let content = {
            #[cfg(feature = "profiling")]
            let _load =
                tracing::info_span!(target: "verdantor::profiling", "app.content.load").entered();
            load_content(&options.content).map_err(StartupError::Content)?
        };
        let parameters = TerrainParameters::default();
        let generator = generator(content, parameters)?;
        let threads = ThreadBudget::from_parallelism(
            thread::available_parallelism().map_err(StartupError::Io)?,
        );
        // 服务端 ECS 可懒初始化全局池，先确定进程预算，再启动模拟线程。
        bevy::app::TaskPoolOptions::with_num_threads(threads.bevy).create_default_pools();
        let shared = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(threads.shared)
                .thread_name(|index| format!("verdantor-compute-{index}"))
                .build()
                .map_err(StartupError::Pool)?,
        );
        let task_capacity = NonZeroUsize::try_from(threads.shared)?;
        let view_distance = options.view_distance;
        Ok(Self {
            generator,
            world_dir: options.world.clone(),
            terrain_parameters: parameters,
            shared,
            threads,
            task_capacity,
            view_distance,
            client_limits: client_limits(view_distance).map_err(StartupError::ClientConfig)?,
            display_limits: display_limits(task_capacity, view_distance)?,
            local_limits: LocalLimits {
                requests: QueueLimits {
                    messages: NonZeroUsize::try_from(8_usize)?,
                    bytes: NonZeroUsize::try_from(64_usize * 1024)?,
                },
                control: QueueLimits {
                    messages: NonZeroUsize::try_from(16_usize)?,
                    bytes: NonZeroUsize::try_from(MIB)?,
                },
                chunks: QueueLimits {
                    messages: NonZeroUsize::try_from(32_usize)?,
                    bytes: NonZeroUsize::try_from(16 * MIB)?,
                },
            },
            #[cfg(feature = "profiling")]
            seed: parameters.seed,
        })
    }

    /// 在共享池外装配。接纳失败时先完成新宿主的关闭，再交回错误。
    pub(crate) fn launch(&self, mode: NaturalView) -> Result<Integrated, StartupError> {
        self.launch_inner(mode, None)
    }

    fn launch_inner(
        &self,
        mode: NaturalView,
        probe: Option<&Arc<dyn storage::SaveProbe>>,
    ) -> Result<Integrated, StartupError> {
        let content = self.generator.content();
        let (run, host) = if let (Some(world_dir), WorldGenerator::Terrain(_)) =
            (&self.world_dir, &self.generator)
        {
            #[cfg(test)]
            let opened_pair = match probe {
                Some(probe) => crate::world_storage::open_terrain_world_with_probe(
                    world_dir,
                    Arc::clone(content),
                    self.terrain_parameters,
                    &TerrainBindings::default(),
                    Arc::clone(probe),
                ),
                None => crate::world_storage::open_terrain_world(
                    world_dir,
                    Arc::clone(content),
                    self.terrain_parameters,
                    &TerrainBindings::default(),
                ),
            };
            #[cfg(not(test))]
            let opened_pair = {
                let _ = probe;
                crate::world_storage::open_terrain_world(
                    world_dir,
                    Arc::clone(content),
                    self.terrain_parameters,
                    &TerrainBindings::default(),
                )
            };
            let (opened, terrain) = opened_pair.map_err(StartupError::Storage)?;
            let run = opened.run;
            let config = server_config(run, self.task_capacity, self.view_distance)
                .map_err(StartupError::ServerConfig)?;
            let host = spawn_persistent_server(config, terrain, Arc::clone(&self.shared), opened)
                .map_err(StartupError::Host)?;
            (run, host)
        } else {
            let run = WorldRun {
                world: WorldId::new(Uuid::new_v4()),
                epoch: RunEpoch::FIRST,
            };
            let config = server_config(run, self.task_capacity, self.view_distance)
                .map_err(StartupError::ServerConfig)?;
            let host = match &self.generator {
                WorldGenerator::Terrain(generator) => {
                    spawn_server(config, Arc::clone(generator), Arc::clone(&self.shared))
                }
                #[cfg(test)]
                WorldGenerator::Step(generator) => {
                    spawn_server(config, Arc::clone(generator), Arc::clone(&self.shared))
                }
            }
            .map_err(StartupError::Host)?;
            (run, host)
        };
        let mut display = NaturalDisplay::new(run, Arc::clone(&self.shared), self.display_limits);
        if let Err(error) = display.set_mode(mode) {
            return Err(close_host_after_start_failure(
                host,
                StartupError::Display(error),
            ));
        }
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", message = "profiling.runtime.config",
            run = ?run, content_id = ?content.id(), seed = self.seed,
            shared_threads = self.threads.shared, bevy_threads = self.threads.bevy,
            view_meters = self.view_distance.meters(),
            display_targets = self.view_distance.display_chunks(),
            input_targets = self.view_distance.input_chunks());
        let connector = ClientConnector::new(
            run,
            Arc::clone(content),
            host.acceptor(),
            self.local_limits,
            self.client_limits,
        );
        let (host, connection) = connect_first(host, &connector)?;
        Ok(Integrated {
            connection,
            connector,
            display,
            host,
            threads: self.threads,
        })
    }
}

/// 准备进程共享资源并启动首个临时世界。
pub(crate) fn start(options: &Options) -> Result<(WorldFactory, Integrated), StartupError> {
    start_with_generator(options, |content, parameters| {
        TerrainGenerator::new(content, parameters, &TerrainBindings::default())
            .map(|terrain| WorldGenerator::Terrain(Arc::new(terrain)))
            .map_err(StartupError::Terrain)
    })
}

#[cfg(test)]
pub(crate) fn start_with_step_terrain(
    options: &Options,
) -> Result<(WorldFactory, Integrated), StartupError> {
    start_with_generator(options, |content, _| {
        Ok(WorldGenerator::Step(Arc::new(
            crate::tests::terrain::StepTerrain::new(&content),
        )))
    })
}

#[cfg(test)]
pub(crate) fn start_with_save_probe(
    options: &Options,
    probe: &Arc<dyn storage::SaveProbe>,
) -> Result<(WorldFactory, Integrated), StartupError> {
    let worlds = WorldFactory::prepare(options, |content, parameters| {
        TerrainGenerator::new(content, parameters, &TerrainBindings::default())
            .map(|terrain| WorldGenerator::Terrain(Arc::new(terrain)))
            .map_err(StartupError::Terrain)
    })?;
    let integrated = worlds.launch_inner(options.mesher, Some(probe))?;
    Ok((worlds, integrated))
}

fn start_with_generator(
    options: &Options,
    generator: impl FnOnce(
        Arc<CompiledContent>,
        TerrainParameters,
    ) -> Result<WorldGenerator, StartupError>,
) -> Result<(WorldFactory, Integrated), StartupError> {
    #[cfg(feature = "profiling")]
    let _startup = tracing::info_span!(target: "verdantor::profiling", "app.startup",
        view_meters = options.view_distance.meters(), mesher = ?options.mesher)
    .entered();
    let worlds = WorldFactory::prepare(options, generator)?;
    let integrated = worlds.launch(options.mesher)?;
    Ok((worlds, integrated))
}

fn connect_first(
    host: ServerHandle,
    connector: &ClientConnector,
) -> Result<(ServerHandle, ConnectedClient), StartupError> {
    let failure = match connector.accept(connector.begin()) {
        Ok(ConnectAttempt::Accepted(connection)) => return Ok((host, *connection)),
        Ok(ConnectAttempt::Full(pending)) => {
            drop(pending);
            StartupError::ConnectionFull
        }
        Ok(ConnectAttempt::Closed) => StartupError::ConnectionClosed,
        Err(error) => StartupError::ClientConfig(error),
    };
    Err(close_host_after_start_failure(host, failure))
}

fn close_host_after_start_failure(host: ServerHandle, cause: StartupError) -> StartupError {
    match host.shutdown().wait() {
        Ok(report) => match report.reason {
            host::ServerExitReason::Stopped => cause,
            host::ServerExitReason::Failed(fault) => StartupError::Shutdown {
                cause: Box::new(cause),
                fault,
            },
        },
        Err(_) => StartupError::ShutdownContext {
            cause: Box::new(cause),
        },
    }
}

fn server_config(
    run: WorldRun,
    task_capacity: NonZeroUsize,
    view_distance: ViewDistance,
) -> Result<ServerConfig, crate::error::ServerConfigError> {
    let input_chunks = view_distance.input_chunks();
    let max_display_radius = u32::try_from(view_distance.radius())?;
    Ok(ServerConfig {
        run,
        residency: ResidencyLimits {
            max_interest_work: NonZeroUsize::try_from(input_chunks)?,
            max_in_flight: task_capacity,
            // 移动后旧驻留由有限 tick 预算逐步卸载，不挤占新区域的安装名额。
            max_resident_chunks: NonZeroUsize::try_from(2 * input_chunks)?,
            max_resident_bytes: NonZeroUsize::try_from(128 * MIB)?,
        },
        generation_capacity: task_capacity,
        tick_interval: Duration::from_millis(20),
        tick: TickBudget {
            requests_per_connection: NonZeroUsize::try_from(4_usize)?,
            generation_results: task_capacity,
            generation_requests: task_capacity,
            sends_per_connection: NonZeroUsize::try_from(32_usize)?,
            evictions: NonZeroUsize::try_from(64_usize)?,
        },
        sessions: SessionLimits {
            connections: NonZeroUsize::try_from(2_usize)?,
            subscriptions_per_connection: NonZeroUsize::MIN,
            interest: InterestLimits {
                max_display_radius,
                max_retention_extra: DEFAULT_RETENTION_EXTRA,
                max_input_halo: u32::from(required_input_halo_chunks()),
            },
            held_chunks_per_subscription: NonZeroUsize::try_from(input_chunks)?,
            receive: ReceiveLimits {
                owned_bytes: NonZeroUsize::try_from(128 * MIB)?,
                construction_extra_bytes: 0,
            },
            audit: AuditLimits::for_capacity(NonZeroUsize::try_from(input_chunks)?, MAX_WAIT)?,
            cache: CacheLimits::for_capacity(NonZeroUsize::try_from(input_chunks)?, MAX_WAIT)?,
            pending_payload_bytes: NonZeroUsize::try_from(128 * MIB)?,
            batch_max_age: MAX_WAIT,
        },
    })
}

fn client_limits(
    view_distance: ViewDistance,
) -> Result<ClientLimits, crate::error::ClientConfigError> {
    let input_chunks = view_distance.input_chunks();
    let groups = NonZeroUsize::MIN;
    let pending_batches = NonZeroUsize::try_from(2_usize)?;
    let pending_facts = NonZeroUsize::try_from(groups.get() * pending_batches.get())?;
    let pending_fact_bytes = NonZeroUsize::try_from(
        pending_facts.get()
            * (size_of::<net::ClientControl>() + input_chunks * size_of::<space::ChunkKey>()),
    )?;
    let replica = ReplicaLimits {
        pending_batches,
        chunks_per_batch: NonZeroUsize::try_from(input_chunks)?,
        staged_chunks: NonZeroUsize::try_from(2 * input_chunks)?,
        staged_bytes: NonZeroUsize::try_from(128 * MIB)?,
        rebuild_bytes: NonZeroUsize::try_from(128 * MIB)?,
        confirmed_chunks: NonZeroUsize::try_from(input_chunks)?,
        confirmed_bytes: NonZeroUsize::try_from(128 * MIB)?,
        max_wait: MAX_WAIT,
    };
    let receive = ReceiveLimits {
        owned_bytes: NonZeroUsize::try_from(128 * MIB)?,
        construction_extra_bytes: 0,
    };
    receive
        .checked_max_bytes()
        .ok_or(crate::error::ClientConfigError::ReceiveLimitOverflow)?;
    Ok(ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(replica)?,
        groups,
        pending_facts,
        pending_fact_bytes,
        receive,
        receive_control: NonZeroUsize::try_from(16_usize)?,
        receive_chunks: NonZeroUsize::try_from(32_usize)?,
        send_control: NonZeroUsize::try_from(4_usize)?,
        resync_attempts: NonZeroUsize::try_from(2_usize)?,
        replica,
    })
}

fn display_limits(
    task_capacity: NonZeroUsize,
    view_distance: ViewDistance,
) -> Result<DisplayLimits, TryFromIntError> {
    let display_chunks = view_distance.display_chunks();
    Ok(DisplayLimits {
        max_targets: NonZeroUsize::try_from(display_chunks)?,
        max_in_flight: task_capacity,
        max_input_bytes: NonZeroUsize::try_from(64 * MIB)?,
        max_meshes: NonZeroUsize::try_from(display_chunks)?,
        max_mesh_bytes: NonZeroUsize::try_from(DISPLAY_MESH_BYTES)?,
        max_build_bytes: NonZeroUsize::try_from(DISPLAY_BUILD_BYTES)?,
    })
}

fn load_content(input: &ContentInput) -> Result<Arc<CompiledContent>, content_io::LoadError> {
    let limits = LoadLimits::default();
    let compiled = match input {
        ContentInput::Packs(paths) => load_packs(paths, limits)?,
        ContentInput::Compiled(path) => load_artifact(path, limits.content)?,
    };
    Ok(Arc::new(compiled))
}

#[cfg(test)]
mod tests {
    use super::*;
    use content::{PackSource, compile};
    use net::{ClientControl, ClientTransport, ReceiveError, ServerTransport, SubscriptionId};
    use replica::ConnectionStatus;
    use std::{num::NonZeroU64, time::Instant};

    fn connector_fixture() -> (ClientConnector, ServerHandle) {
        let source = PackSource::parse(
            include_str!("../../../content/verdantor.base/manifest.json"),
            include_str!("../../../content/verdantor.base/definitions.json"),
        )
        .unwrap();
        let content = Arc::new(compile(&[source]).unwrap());
        let generator = Arc::new(
            TerrainGenerator::new(
                Arc::clone(&content),
                TerrainParameters::default(),
                &TerrainBindings::default(),
            )
            .unwrap(),
        );
        let run = WorldRun {
            world: WorldId::new(Uuid::new_v4()),
            epoch: RunEpoch::FIRST,
        };
        let distance = ViewDistance::new(16.0).unwrap();
        let mut config = server_config(run, NonZeroUsize::MIN, distance).unwrap();
        config.sessions.connections = NonZeroUsize::MIN;
        let pool = Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap());
        let host = spawn_server(config, generator, pool).unwrap();
        let queue = QueueLimits {
            messages: NonZeroUsize::new(4).unwrap(),
            bytes: NonZeroUsize::new(MIB).unwrap(),
        };
        let connector = ClientConnector::new(
            run,
            content,
            host.acceptor(),
            LocalLimits {
                requests: queue,
                control: queue,
                chunks: queue,
            },
            client_limits(distance).unwrap(),
        );
        (connector, host)
    }

    // 每次装配绑定独立世界与会话，沿用同一内容快照并应用当前显示模式。
    #[test]
    fn successive_worlds_share_content_and_get_fresh_run_and_session_ids() {
        let options = Options {
            content: ContentInput::Packs(vec![
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("../../content/verdantor.base"),
            ]),
            view_distance: ViewDistance::new(16.0).unwrap(),
            ..Options::parse([]).unwrap().unwrap()
        };
        let (worlds, first) = start(&options).unwrap();
        let first_run = first.connector.run;
        let first_session = first.connection.session.id();
        assert!(Arc::ptr_eq(
            &first.connector.content,
            worlds.generator.content()
        ));
        drop(first.connection.session);
        assert!(first.display.shutdown().wait().unwrap().fault.is_none());
        assert!(matches!(
            first.host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));

        let next = worlds.launch(NaturalView::RawCubes).unwrap();
        assert_ne!(next.connector.run.world, first_run.world);
        assert_eq!(next.connector.run.epoch, RunEpoch::FIRST);
        assert_ne!(next.connection.session.id(), first_session);
        assert_eq!(
            next.connection.session.id(),
            next.connection.receipt.session()
        );
        assert!(Arc::ptr_eq(
            &next.connector.content,
            worlds.generator.content()
        ));
        assert_eq!(next.display.mode(), NaturalView::RawCubes);
        assert!(next.display.shutdown().wait().unwrap().fault.is_none());
        assert!(matches!(
            next.host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
    }

    // 首次装配消费真实接纳回执，客户端身份由同一宿主分配，关闭后回执仍可读。
    #[test]
    fn first_connection_binds_the_accepted_host_session() {
        let (connector, host) = connector_fixture();
        let (host, connection) = connect_first(host, &connector).unwrap();
        assert_eq!(connection.session.id(), connection.receipt.session());
        assert_eq!(connection.session.status(), ConnectionStatus::Online);
        assert!(connection.receipt.end().is_none());
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
        assert!(matches!(
            connection.receipt.end(),
            Some(replication::ConnectionEnd::HostEnded)
        ));
    }

    // Full 原样保留同一 Local 队列，旧连接退役后重试得到新的宿主身份。
    #[test]
    fn full_admission_preserves_the_pending_local_pair_for_retry() {
        let (connector, host) = connector_fixture();
        let ConnectAttempt::Accepted(mut first) = connector.accept(connector.begin()).unwrap()
        else {
            panic!("空宿主应接纳首条连接");
        };
        let sub = SubscriptionId::new(first.receipt.session(), NonZeroU64::MIN);
        let mut pending = connector.begin();
        pending.client.try_send(ClientControl::Cancel(sub)).unwrap();
        let ConnectAttempt::Full(mut pending) = connector.accept(pending).unwrap() else {
            panic!("唯一责任槽应由首条连接持有");
        };
        assert!(
            matches!(pending.server.try_receive(connector.client_limits.receive),
            Ok(ClientControl::Cancel(actual)) if actual == sub)
        );
        assert_eq!(
            pending
                .client
                .try_receive_control(connector.client_limits.receive),
            Err(ReceiveError::Empty)
        );
        first.session.disconnect();
        let deadline = Instant::now() + Duration::from_secs(10);
        let next = loop {
            match connector.accept(pending).unwrap() {
                ConnectAttempt::Accepted(connection) => break connection,
                ConnectAttempt::Full(returned) => pending = returned,
                ConnectAttempt::Closed => panic!("仍在运行的宿主应继续接纳"),
            }
            assert!(Instant::now() < deadline, "退役连接未归还责任槽");
            thread::sleep(Duration::from_millis(1));
        };
        assert_ne!(next.receipt.session(), first.receipt.session());
        assert_eq!(next.session.id(), next.receipt.session());
        assert!(matches!(
            first.receipt.end(),
            Some(replication::ConnectionEnd::Disconnected(
                replication::DisconnectReason::PeerClosed
            ))
        ));
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            host::ServerExitReason::Stopped
        ));
    }

    // 首次容量拒绝关闭整个新启动宿主，保留具体拒绝原因并完成已接纳连接的终态。
    #[test]
    fn a_full_first_connection_closes_the_host_before_returning_failure() {
        let (connector, host) = connector_fixture();
        let ConnectAttempt::Accepted(first) = connector.accept(connector.begin()).unwrap() else {
            panic!("首条连接应接纳");
        };
        assert!(matches!(
            connect_first(host, &connector),
            Err(StartupError::ConnectionFull)
        ));
        assert!(matches!(
            first.receipt.end(),
            Some(replication::ConnectionEnd::HostEnded)
        ));
        assert!(matches!(
            connector.accept(connector.begin()).unwrap(),
            ConnectAttempt::Closed
        ));
    }

    // 接纳入口已关闭时首次装配返回明确原因，并等待宿主退出完成。
    #[test]
    fn a_closed_first_connection_reports_the_admission_failure() {
        let (connector, host) = connector_fixture();
        host.request_stop();
        assert!(matches!(
            connect_first(host, &connector),
            Err(StartupError::ConnectionClosed)
        ));
        assert!(matches!(
            connector.accept(connector.begin()).unwrap(),
            ConnectAttempt::Closed
        ));
    }

    // 接纳后的客户端构造失败仍回收端点并关闭宿主，保留配置错误的具体类型。
    #[test]
    fn failed_session_construction_closes_the_host_and_preserves_the_cause() {
        let (mut connector, host) = connector_fixture();
        connector.client_limits.receive.owned_bytes = NonZeroUsize::new(usize::MAX).unwrap();
        connector.client_limits.receive.construction_extra_bytes = 1;
        assert!(matches!(
            connect_first(host, &connector),
            Err(StartupError::ClientConfig(
                crate::error::ClientConfigError::Replica(
                    replica::ClientError::InvalidReceiveLimits
                )
            ))
        ));
        assert!(matches!(
            connector.accept(connector.begin()).unwrap(),
            ConnectAttempt::Closed
        ));
    }

    // 128m 的数量容量贯穿各层，驻留、副本和构建字节预算保持各自边界。
    #[test]
    fn view_128_meters_propagates_counts_and_preserves_independent_byte_limits() {
        let distance = ViewDistance::new(128.0).unwrap();
        let run = WorldRun {
            world: WorldId::new(Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let server = server_config(run, NonZeroUsize::MIN, distance).unwrap();
        assert_eq!(server.sessions.connections.get(), 2);
        let client = client_limits(distance).unwrap();
        let display = display_limits(NonZeroUsize::MIN, distance).unwrap();
        assert_eq!(server.residency.max_interest_work.get(), 6859);
        assert_eq!(server.residency.max_resident_chunks.get(), 13718);
        assert_eq!(client.replica.chunks_per_batch.get(), 6859);
        assert_eq!(client.replica.confirmed_chunks.get(), 6859);
        assert_eq!(client.replica.staged_chunks.get(), 13718);
        assert_eq!(display.max_targets.get(), 4913);
        assert_eq!(display.max_meshes.get(), 4913);
        assert_eq!(server.residency.max_resident_bytes.get(), 128 * MIB);
        assert_eq!(display.max_mesh_bytes.get(), DISPLAY_MESH_BYTES);
        assert_eq!(DISPLAY_MESH_BYTES, 4 * 1024 * MIB);
        assert_eq!(crate::config::SCENE_ASSET_BYTES, 2 * 1024 * MIB);
        assert_eq!(client.replica.confirmed_bytes.get(), 128 * MIB);
        assert_eq!(client.replica.staged_bytes.get(), 128 * MIB);
        assert_eq!(display.max_input_bytes.get(), 64 * MIB);
        assert_eq!(display.max_build_bytes.get(), DISPLAY_BUILD_BYTES);
        assert_eq!(DISPLAY_BUILD_BYTES, 128 * MIB);
        assert_eq!(server.sessions.batch_max_age, Duration::from_mins(2));
        assert_eq!(client.replica.max_wait, Duration::from_mins(2));
    }

    // 正式启动加载编译产物后保持原内容身份、自然材料映射和资源产物。
    #[test]
    fn startup_loading_preserves_compiled_content_identity_and_resources() {
        let source = PackSource::parse(
            include_str!("../../../content/verdantor.base/manifest.json"),
            include_str!("../../../content/verdantor.base/definitions.json"),
        )
        .unwrap();
        let compiled = compile(&[source]).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let artifact = directory.path().join("content.json");
        std::fs::write(&artifact, compiled.artifact_json().unwrap()).unwrap();

        let loaded = load_content(&ContentInput::Compiled(artifact)).unwrap();

        assert_eq!(loaded.id(), compiled.id());
        assert_eq!(
            loaded.natural_id("verdantor:rock"),
            compiled.natural_id("verdantor:rock")
        );
        assert_eq!(
            loaded.artifact_json().unwrap(),
            compiled.artifact_json().unwrap()
        );
    }
}
