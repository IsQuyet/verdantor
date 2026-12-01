use std::{
    fmt,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

use compute::panic_message;
use rayon::ThreadPool;
use replication::{AdmissionControl, AdmissionGuard, ServerAcceptor};
use storage::{OpenedWorld, SaveHandle, SaveStatus};
use worldgen::Generator;

use crate::{MotionConfig, ServerConfig, ServerFault, StartError, motion_runtime::MotionSetup};

/// 关闭或切世界前的非破坏性刷盘排空状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainStatus {
    /// 未发起排空。
    Idle,
    /// 已暂停新编辑，正在等待全部已发布编辑落盘确认。
    Draining,
    /// 全部已发布编辑均已耐久落盘，可安全关闭。
    Drained,
    /// 排空期间或之前遇到保存故障，世界与原待保存批次仍在位等待重试或显式放弃。
    Fault,
}

#[derive(Debug)]
struct DrainInner {
    active: bool,
    epoch: u64,
    status: DrainStatus,
}

pub(crate) struct DrainControl(Mutex<DrainInner>);

impl DrainControl {
    fn new() -> Self {
        Self(Mutex::new(DrainInner {
            active: false,
            epoch: 0,
            status: DrainStatus::Idle,
        }))
    }

    fn begin(&self) {
        let mut inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if !inner.active {
            inner.active = true;
            inner.epoch = inner.epoch.wrapping_add(1);
            inner.status = DrainStatus::Draining;
        }
    }

    fn cancel(&self) {
        let mut inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        inner.active = false;
        inner.status = DrainStatus::Idle;
    }

    fn status(&self) -> DrainStatus {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).status
    }

    pub(crate) fn active_epoch(&self) -> Option<u64> {
        let inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        inner.active.then_some(inner.epoch)
    }

    pub(crate) fn report(&self, epoch: u64, status: DrainStatus) {
        let mut inner = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if inner.active && inner.epoch == epoch {
            inner.status = status;
        }
    }
}

pub(crate) struct RuntimeHandles {
    pub(crate) ticks: Arc<AtomicU64>,
    pub(crate) drain: Arc<DrainControl>,
    pub(crate) deferred_count: Arc<AtomicUsize>,
    pub(crate) motion: Option<MotionSetup>,
}

/// 整个世界运行的结束原因，连接故障通过各自回执发布。
#[derive(Debug)]
pub enum ServerExitReason {
    /// 调用方请求有序停止。
    Stopped,
    /// 关联运行发生必须终止的故障。
    Failed(ServerFault),
}

/// 等待模拟线程与生成任务域退出后的元数据，不保留已结束连接的历史集合。
#[derive(Debug)]
pub struct ServerExit {
    /// 世界运行的结束原因。
    pub reason: ServerExitReason,
    /// 完成的模拟 tick 数。
    pub ticks: u64,
}

struct StopOnDrop {
    control: AdmissionControl,
}

impl StopOnDrop {
    fn request(&self) {
        self.control.stop();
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
    save: Option<SaveHandle>,
    drain: Arc<DrainControl>,
    deferred_count: Arc<AtomicUsize>,
}

impl ServerHandle {
    /// 取得可克隆的运行期接纳能力，身份由该宿主统一分配。
    #[must_use]
    pub fn acceptor(&self) -> ServerAcceptor {
        self.stop.control.acceptor()
    }

    /// 与接纳在同一临界区内关闭服务入口，并唤醒模拟线程。
    pub fn request_stop(&self) {
        self.stop.request();
    }

    /// 当前已完成的 tick 数，仅用于生命周期诊断。
    #[must_use]
    pub fn completed_ticks(&self) -> u64 {
        self.ticks.load(Ordering::Acquire)
    }

    /// 持久化宿主的当前保存水位与故障状态；临时内存宿主返回 `None`。
    #[must_use]
    pub fn storage_status(&self) -> Option<SaveStatus> {
        self.save.as_ref().map(SaveHandle::status)
    }

    /// 请求持久化宿主重新刷盘保留的原故障批次；无待重试故障或非持久化宿主返回 `false`。
    #[must_use]
    pub fn retry_save(&self) -> bool {
        let retried = self.save.as_ref().is_some_and(SaveHandle::retry);
        if retried {
            self.join.thread().unpark();
        }
        retried
    }

    /// 当前因存储未确认切点暂缓恢复的驻留槽位数。
    #[must_use]
    pub fn deferred_loads(&self) -> usize {
        self.deferred_count.load(Ordering::Acquire)
    }

    /// 关闭前发起非破坏性排空：暂停接纳新编辑并唤醒后台写线程刷盘，同时保持世界与存储所有者在位。
    pub fn begin_drain(&self) {
        self.drain.begin();
        if let Some(save) = &self.save {
            save.flush();
        }
        self.join.thread().unpark();
    }

    /// 取消未完成的排空请求，恢复编辑接纳（若当前存在保存故障仍由存储层阻止新写）。
    pub fn cancel_drain(&self) {
        self.drain.cancel();
    }

    /// 读取当前非破坏性排空进度，用于判断能否安全退役或需提示保存故障。
    #[must_use]
    pub fn drain_status(&self) -> DrainStatus {
        self.drain.status()
    }

    /// 请求停止并移交可在池外等待的关闭凭证。
    pub fn shutdown(self) -> ServerShutdown {
        let Self {
            stop,
            join,
            pool,
            ticks,
            save: _,
            drain: _,
            deferred_count: _,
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
            },
        })
    }
}

/// 在独立模拟线程内构建并运行服务端 Bevy App，计算使用宿主传入的共享池。
///
/// 启动和运行期间的连接均通过返回句柄的接纳能力移交，不创建网络监听器。
/// 客户端只能从这些连接取得区域事实，控制句柄没有读取世界的旁路。
///
/// # Errors
///
/// 配置无效、宿主身份耗尽、无法预留接纳队列或操作系统无法创建线程时拒绝启动。
pub fn spawn_server<G: Generator + 'static>(
    config: ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
) -> Result<ServerHandle, StartError>
where
    G::Scratch: Send,
{
    spawn_inner(&config, generator, pool, None, None)
}

/// 运行启用了会话角色的临时服务端。出生姿势由宿主指定，客户端只提交行走意图。
///
/// 每连接同一时刻保留一条运动请求。收到权威回执后，下一条可提交行走或静止意图。
/// 尚未获准所需空间时拒绝请求；等待已获准的几何准备期间保留该请求。
///
/// # Errors
///
/// 宿主或行走配置无效、行走步长与 tick 间隔不符、或无法启动模拟线程时返回错误。
pub fn spawn_server_with_motion<G: Generator + 'static>(
    config: ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    motion: MotionConfig,
) -> Result<ServerHandle, StartError>
where
    G::Scratch: Send,
{
    let motion = MotionSetup::new(motion, config.tick_interval)?;
    spawn_inner(&config, generator, pool, None, Some(motion))
}

/// 在独立模拟线程内运行持久化服务端，接入已打开的世界存档与后台单写者保存队列。
///
/// 模拟线程退出时先排空只读恢复任务，再等待 `WorldStore` 完成最终落盘与 WAL 截断。
///
/// # Errors
///
/// 配置无效、存档运行身份与配置不符、宿主身份耗尽、无法预留接纳队列或线程创建失败时拒绝启动。
pub fn spawn_persistent_server<G: Generator + 'static>(
    config: ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    opened: OpenedWorld,
) -> Result<ServerHandle, StartError>
where
    G::Scratch: Send,
{
    spawn_persistent(&config, generator, pool, opened, None)
}

/// 运行持久化服务端并启用会话角色。出生与行走使用已恢复和后续发布的权威地形。
///
/// 启动时的参考姿势应来自与存档匹配的世界配置。每次连接仍需先取得有效兴趣，
/// 最终出生姿势由宿主在已驻留的当前地形中选择。
///
/// # Errors
///
/// 配置无效、存档身份不符、行走步长不匹配 tick 或宿主启动失败时返回错误。
pub fn spawn_persistent_server_with_motion<G: Generator + 'static>(
    config: ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    opened: OpenedWorld,
    motion: MotionConfig,
) -> Result<ServerHandle, StartError>
where
    G::Scratch: Send,
{
    let motion = MotionSetup::new(motion, config.tick_interval)?;
    spawn_persistent(&config, generator, pool, opened, Some(motion))
}

fn spawn_persistent<G: Generator + 'static>(
    config: &ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    opened: OpenedWorld,
    motion: Option<MotionSetup>,
) -> Result<ServerHandle, StartError>
where
    G::Scratch: Send,
{
    if config.run != opened.run
        || opened.published.run() != config.run
        || opened.saved.point().run() != config.run
    {
        return Err(StartError::InvalidConfiguration);
    }
    spawn_inner(config, generator, pool, Some(opened), motion)
}

fn spawn_inner<G: Generator + 'static>(
    config: &ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    opened: Option<OpenedWorld>,
    motion: Option<MotionSetup>,
) -> Result<ServerHandle, StartError>
where
    G::Scratch: Send,
{
    let config = *config;
    let now = Instant::now();
    if config.tick_interval.is_zero() || now.checked_add(config.tick_interval).is_none() {
        return Err(StartError::InvalidConfiguration);
    }
    config.sessions.validate(now)?;
    // 关闭所有权先于 App、Residency 和 Runtime 建立，构造或运行展开也能终结排队项。
    let admission = AdmissionGuard::new(config.sessions.connections)?;
    let control = admission.control();
    let save = opened.as_ref().map(|world| world.save.clone());
    let ticks = Arc::new(AtomicU64::new(0));
    let drain = Arc::new(DrainControl::new());
    let deferred_count = Arc::new(AtomicUsize::new(0));
    let worker_ticks = Arc::clone(&ticks);
    let worker_pool = Arc::clone(&pool);
    let handles = RuntimeHandles {
        ticks: Arc::clone(&ticks),
        drain: Arc::clone(&drain),
        deferred_count: Arc::clone(&deferred_count),
        motion,
    };
    let join = thread::Builder::new()
        .name("verdantor-simulation".to_owned())
        .spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                crate::runtime::run(&config, generator, worker_pool, opened, &admission, handles)
            }));
            admission.close();
            outcome.unwrap_or_else(|payload| ServerExit {
                reason: ServerExitReason::Failed(ServerFault::Panic(panic_message(payload))),
                ticks: worker_ticks.load(Ordering::Acquire),
            })
        })
        .map_err(StartError::Thread)?;
    let worker = join.thread().clone();
    control.bind_wake(move || worker.unpark());
    Ok(ServerHandle {
        stop: StopOnDrop { control },
        join,
        pool,
        ticks,
        save,
        drain,
        deferred_count,
    })
}
