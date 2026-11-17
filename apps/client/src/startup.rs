use std::{
    error::Error,
    num::{NonZeroUsize, TryFromIntError},
    sync::Arc,
    thread,
    time::Duration,
};

use rayon::ThreadPoolBuilder;
use uuid::Uuid;

use content::CompiledContent;
use content_io::{LoadLimits, load_artifact, load_packs};
use host::{ServerConfig, ServerConnection, ServerHandle, SessionLimits, TickBudget, spawn_server};
use net::{LocalLimits, QueueLimits, SessionId, local_connection};
use render::{DisplayLimits, NaturalDisplay};
use replica::{ClientLimits, ClientSession, ReplicaLimits};
use world::ResidencyLimits;
use world_state::{RunEpoch, WorldId, WorldRun};
use worldgen::{TerrainBindings, TerrainGenerator, TerrainParameters};

use crate::config::{ContentInput, DISPLAY_CHUNKS, INPUT_CHUNKS, Options, ThreadBudget};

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
    let content = load_content(&options.content)?;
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
    display.set_mode(options.mesher)?;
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
        max_mesh_bytes: NonZeroUsize::try_from(2 * 1024 * MIB)?,
        max_build_bytes: NonZeroUsize::try_from(128 * MIB)?,
    })
}

fn load_content(input: &ContentInput) -> Result<Arc<CompiledContent>, Box<dyn Error>> {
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

    #[test]
    fn 正式启动加载编译产物后取得相同内容身份和纹理资源() {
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
