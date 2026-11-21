use std::{
    collections::HashSet,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle, Thread},
    time::Instant,
};

use compute::panic_message;
use rayon::ThreadPool;
use worldgen::Generator;

use crate::{ConnectionReport, ServerConfig, ServerConnection, ServerFault, StartError};

/// 整个世界运行的结束原因，连接故障分别记录，不冒充世界故障。
#[derive(Debug)]
pub enum ServerExitReason {
    /// 调用方请求有序停止。
    Stopped,
    /// 关联运行发生必须终止的故障。
    Failed(ServerFault),
}

/// 等待模拟线程与生成任务域退出后的元数据，不携带可查询世界状态。
#[derive(Debug)]
pub struct ServerExit {
    /// 世界运行的结束原因。
    pub reason: ServerExitReason,
    /// 完成的模拟 tick 数。
    pub ticks: u64,
    /// 初始连接的结束情况，数量受启动预算约束。
    pub connections: Vec<ConnectionReport>,
}

struct StopOnDrop {
    requested: Arc<AtomicBool>,
    thread: Thread,
}
impl StopOnDrop {
    fn request(&self) {
        self.requested.store(true, Ordering::Release);
        self.thread.unpark();
    }
}
impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.request();
    }
}

/// 服务端生命周期控制句柄，不暴露 App、ECS、生成器或区域查询。
///
/// 丢弃只请求停止，不等待模拟线程或共享计算池。需确认完全退出时显式取得关闭凭证。
pub struct ServerHandle {
    stop: StopOnDrop,
    join: JoinHandle<ServerExit>,
    pool: Arc<ThreadPool>,
    ticks: Arc<AtomicU64>,
}
impl ServerHandle {
    /// 请求停止并唤醒 tick 等待，多次调用合并为同一个停止事实。
    pub fn request_stop(&self) {
        self.stop.request();
    }

    /// 当前已完成的 tick 数，仅用于生命周期诊断。
    #[must_use]
    pub fn completed_ticks(&self) -> u64 {
        self.ticks.load(Ordering::Acquire)
    }

    /// 请求停止并移交可在池外等待的关闭凭证。
    pub fn shutdown(self) -> ServerShutdown {
        let Self {
            stop,
            join,
            pool,
            ticks,
        } = self;
        drop(stop);
        ServerShutdown { join, pool, ticks }
    }
}

/// 已请求停止的模拟线程，直接丢弃不会阻塞。
///
/// 模拟循环退出后先结束连接服务，再完整等待生成任务域；连接断开后本凭证仍可能等待真实计算。
#[must_use = "有序退出需要在共享计算池外等待服务端关闭凭证"]
pub struct ServerShutdown {
    join: JoinHandle<ServerExit>,
    pool: Arc<ThreadPool>,
    ticks: Arc<AtomicU64>,
}
impl fmt::Debug for ServerShutdown {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ServerShutdown")
            .field("finished", &self.join.is_finished())
            .finish_non_exhaustive()
    }
}
impl ServerShutdown {
    /// 等待模拟线程完成生成任务域的有序退出。
    ///
    /// # Errors
    ///
    /// 在本共享计算池工作线程或模拟线程自身调用时退还原凭证，须移交其他线程。
    /// 模拟线程 panic 作为明确的失败结束原因返回，不冒充正常停止。
    pub fn wait(self) -> Result<ServerExit, Self> {
        if self.pool.current_thread_index().is_some()
            || self.join.thread().id() == thread::current().id()
        {
            return Err(self);
        }
        Ok(match self.join.join() {
            Ok(report) => report,
            Err(payload) => ServerExit {
                reason: ServerExitReason::Failed(ServerFault::Panic(panic_message(payload))),
                ticks: self.ticks.load(Ordering::Acquire),
                connections: Vec::new(),
            },
        })
    }
}

/// 在独立模拟线程内构建并运行服务端 Bevy App，计算使用宿主传入的共享池。
///
/// 连接通过同一窄接口接入，当前接纳启动时给定的连接集合，不创建网络监听器。
/// 客户端只能从这些连接取得区域事实，控制句柄没有读取世界的旁路。
///
/// # Errors
///
/// 配置无效、连接身份重复或操作系统无法创建线程时拒绝启动。
pub fn spawn_server<G: Generator + 'static>(
    config: ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    connections: Vec<ServerConnection>,
) -> Result<ServerHandle, StartError>
where
    G::Scratch: Send,
{
    if config.tick_interval.is_zero()
        || config.sessions.batch_max_age.is_zero()
        || Instant::now().checked_add(config.tick_interval).is_none()
        || connections.len() > config.sessions.connections.get()
        || config
            .sessions
            .receive_combined_bytes()
            .and_then(|bytes| bytes.checked_mul(config.sessions.connections.get()))
            .is_none()
        || !config
            .sessions
            .cache
            .valid(config.sessions.connections.get())
        || Instant::now()
            .checked_add(config.sessions.cache.max_duration)
            .is_none()
        || !config.sessions.audit.valid(
            config.sessions.held_chunks_per_subscription.get(),
            config.sessions.connections.get(),
        )
        || Instant::now()
            .checked_add(config.sessions.audit.max_duration)
            .is_none()
        || Instant::now()
            .checked_add(config.sessions.audit.interval)
            .is_none()
    {
        return Err(StartError::InvalidConfiguration);
    }
    let mut sessions = HashSet::new();
    if connections
        .iter()
        .any(|connection| !sessions.insert(connection.id()))
    {
        return Err(StartError::DuplicateSession);
    }
    let stop = Arc::new(AtomicBool::new(false));
    let ticks = Arc::new(AtomicU64::new(0));
    let worker_stop = Arc::clone(&stop);
    let worker_ticks = Arc::clone(&ticks);
    let worker_pool = Arc::clone(&pool);
    let join = thread::Builder::new()
        .name("verdantor-simulation".to_owned())
        .spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::runtime::run(
                    &config,
                    generator,
                    worker_pool,
                    connections,
                    &worker_stop,
                    &worker_ticks,
                )
            }));
            outcome.unwrap_or_else(|payload| ServerExit {
                reason: ServerExitReason::Failed(ServerFault::Panic(panic_message(payload))),
                ticks: worker_ticks.load(Ordering::Acquire),
                connections: Vec::new(),
            })
        })
        .map_err(StartError::Thread)?;
    Ok(ServerHandle {
        stop: StopOnDrop {
            requested: stop,
            thread: join.thread().clone(),
        },
        join,
        pool,
        ticks,
    })
}
