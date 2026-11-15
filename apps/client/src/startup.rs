use std::{
    error::Error,
    fmt, fs,
    num::{NonZeroUsize, TryFromIntError},
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::Duration,
};

use rayon::ThreadPoolBuilder;
use uuid::Uuid;

use content::{CompiledContent, PackSource, ParseError, compile};
use host::{ServerConfig, ServerConnection, ServerHandle, SessionLimits, TickBudget, spawn_server};
use net::{LocalLimits, QueueLimits, SessionId, local_connection};
use render::{DisplayLimits, NaturalDisplay};
use replica::{ClientLimits, ClientSession, ReplicaLimits};
use world::ResidencyLimits;
use world_state::{RunEpoch, WorldId, WorldRun};
use worldgen::{TerrainBindings, TerrainGenerator, TerrainParameters};

use crate::config::{DISPLAY_CHUNKS, INPUT_CHUNKS, Options, ThreadBudget};

const MIB: usize = 1024 * 1024;
const MAX_WAIT: Duration = Duration::from_secs(30);

/// 集成运行的装配结果，客户端仅通过会话读取确认事实。
pub(crate) struct Integrated {
    pub session: ClientSession,
    pub display: NaturalDisplay,
    pub host: ServerHandle,
    pub threads: ThreadBudget,
}

/// 编译一份内容快照并接通本地连接，共享池同时服务生成与显示派生。
pub(crate) fn start(options: &Options) -> Result<Integrated, Box<dyn Error>> {
    let content = load_content(&options.packs)?;
    let generator = Arc::new(TerrainGenerator::new(
        Arc::clone(&content),
        TerrainParameters::default(),
        &TerrainBindings::default(),
    )?);
    let threads = ThreadBudget::from_parallelism(thread::available_parallelism()?);
    // 服务端的 ECS 执行器也会懒初始化全局池，必须在启动模拟线程之前确定预算。
    bevy::app::TaskPoolOptions::with_num_threads(threads.bevy).create_default_pools();
    let shared = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads.shared)
            .thread_name(|index| format!("verdantor-compute-{index}"))
            .build()?,
    );
    let task_capacity = NonZeroUsize::try_from(threads.shared)?;
    let run = WorldRun {
        world: WorldId::new(Uuid::new_v4()),
        epoch: RunEpoch::FIRST,
    };
    let session_id = SessionId::new(Uuid::new_v4());
    let server_config = server_config(run, task_capacity)?;
    let client_limits = client_limits()?;
    let display_limits = display_limits(task_capacity)?;
    let (client, server) = local_connection(LocalLimits {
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
    });
    let session = ClientSession::new(run, content, session_id, client_limits, client);
    let mut display = NaturalDisplay::new(run, Arc::clone(&shared), display_limits);
    display.set_method(options.mesher)?;
    let host = spawn_server(
        server_config,
        generator,
        shared,
        vec![ServerConnection::new(session_id, server)],
    )?;
    Ok(Integrated {
        session,
        display,
        host,
        threads,
    })
}

fn server_config(
    run: WorldRun,
    task_capacity: NonZeroUsize,
) -> Result<ServerConfig, TryFromIntError> {
    Ok(ServerConfig {
        run,
        residency: ResidencyLimits {
            max_interest_work: NonZeroUsize::try_from(INPUT_CHUNKS)?,
            max_in_flight: task_capacity,
            // 移动后旧驻留由有限 tick 预算逐步卸载，不挤占新区域的安装名额。
            max_resident_chunks: NonZeroUsize::try_from(2 * INPUT_CHUNKS)?,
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
            connections: NonZeroUsize::MIN,
            subscriptions_per_connection: NonZeroUsize::MIN,
            pending_payload_bytes: NonZeroUsize::try_from(128 * MIB)?,
            max_wait: MAX_WAIT,
        },
    })
}

fn client_limits() -> Result<ClientLimits, TryFromIntError> {
    Ok(ClientLimits {
        groups: NonZeroUsize::MIN,
        receive_control: NonZeroUsize::try_from(16_usize)?,
        receive_chunks: NonZeroUsize::try_from(32_usize)?,
        send_control: NonZeroUsize::try_from(4_usize)?,
        resync_attempts: NonZeroUsize::try_from(2_usize)?,
        replica: ReplicaLimits {
            pending_batches: NonZeroUsize::try_from(2_usize)?,
            chunks_per_batch: NonZeroUsize::try_from(INPUT_CHUNKS)?,
            staged_chunks: NonZeroUsize::try_from(2 * INPUT_CHUNKS)?,
            staged_bytes: NonZeroUsize::try_from(128 * MIB)?,
            confirmed_chunks: NonZeroUsize::try_from(INPUT_CHUNKS)?,
            confirmed_bytes: NonZeroUsize::try_from(128 * MIB)?,
            max_wait: MAX_WAIT,
        },
    })
}

fn display_limits(task_capacity: NonZeroUsize) -> Result<DisplayLimits, TryFromIntError> {
    Ok(DisplayLimits {
        max_targets: NonZeroUsize::try_from(DISPLAY_CHUNKS)?,
        max_in_flight: task_capacity,
        max_input_bytes: NonZeroUsize::try_from(64 * MIB)?,
        max_meshes: NonZeroUsize::try_from(DISPLAY_CHUNKS)?,
        max_mesh_bytes: NonZeroUsize::try_from(128 * MIB)?,
    })
}

#[derive(Debug)]
struct ContentLoadError {
    context: String,
    source: Box<dyn Error>,
}

impl fmt::Display for ContentLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}：{}", self.context, self.source)
    }
}

impl Error for ContentLoadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.source.as_ref())
    }
}

fn read_source(path: &Path) -> Result<String, ContentLoadError> {
    fs::read_to_string(path).map_err(|source| ContentLoadError {
        context: format!("无法读取内容文件 {}", path.display()),
        source: Box::new(source),
    })
}

fn load_content(paths: &[PathBuf]) -> Result<Arc<CompiledContent>, Box<dyn Error>> {
    let mut sources = Vec::with_capacity(paths.len());
    for directory in paths {
        let manifest_path = directory.join("manifest.json");
        let definitions_path = directory.join("definitions.json");
        let manifest = read_source(&manifest_path)?;
        let definitions = read_source(&definitions_path)?;
        let source = PackSource::parse(&manifest, &definitions).map_err(|source| {
            let path = match &source {
                ParseError::Manifest(_) => &manifest_path,
                ParseError::Definitions(_) => &definitions_path,
            };
            ContentLoadError {
                context: format!("无法解析内容文件 {}", path.display()),
                source: Box::new(source),
            }
        })?;
        sources.push(source);
    }
    let compiled = compile(&sources).map_err(|source| {
        let locations = paths
            .iter()
            .zip(&sources)
            .map(|(path, source)| format!("{} = {}", source.manifest.id, path.display()))
            .collect::<Vec<_>>()
            .join("，");
        ContentLoadError {
            context: format!("内容编译失败，输入包 [{locations}]"),
            source: Box::new(source),
        }
    })?;
    Ok(Arc::new(compiled))
}
