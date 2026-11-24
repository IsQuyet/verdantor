use std::{
    sync::{
        Arc, Mutex, TryLockError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use super::super::model::{GpuAdapterMemory, Observed, ProcessMemory, Reading, Unavailable};

const MODE_MASK: u64 = 3;
const REQUEST_STEP: u64 = MODE_MASK + 1;
const SHUTDOWN_POLL_INTERVAL: Duration = Duration::from_millis(2);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(250);

/// 关闭只影响辅助采样。超时不表示 WMI 已取消，也不表示线程已经退出。
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ShutdownStatus {
    /// 线程已经退出并回收，或此前已完成关闭。
    Stopped,
    /// 已请求停止，原线程仍由关闭句柄持有，不会替换或重开。
    TimedOut,
    /// 线程已经退出，但以 panic 结束。
    WorkerPanicked,
    /// 操作系统没有成功创建采样线程。
    StartFailed(String),
}

/// 仅承载本进程的两类查询，连接及其线程亲和性由实现自己持有。
pub(super) trait Provider {
    fn process_memory(&mut self) -> Reading<ProcessMemory>;
    fn gpu_memory(&mut self) -> Reading<Vec<GpuAdapterMemory>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub(super) enum SampleMode {
    Paused = 0,
    ProcessOnly = 1,
    ProcessAndGpu = 2,
}

impl SampleMode {
    fn from_request(request: u64) -> Option<Self> {
        match request & MODE_MASK {
            0 => Some(Self::Paused),
            1 => Some(Self::ProcessOnly),
            2 => Some(Self::ProcessAndGpu),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub(super) struct Snapshot {
    request: u64,
    pub process: Reading<Observed<ProcessMemory>>,
    /// 保留各 adapter 的 WDDM 进程实例，不与进程 RSS 或 private commit 求和。
    pub gpu: Reading<Observed<Vec<GpuAdapterMemory>>>,
}

#[derive(Default)]
struct Shared {
    stop: AtomicBool,
    finished: AtomicBool,
    request: AtomicU64,
    latest: Mutex<Option<Snapshot>>,
}

impl Shared {
    fn is_current(&self, request: u64) -> bool {
        !self.stop.load(Ordering::Acquire) && self.request.load(Ordering::Acquire) == request
    }

    fn publish(&self, snapshot: Snapshot) -> bool {
        // WMI 调用与数值转换在锁外完成，锁中只有单槽所有权交换。
        let previous = match self.latest.lock() {
            Ok(mut latest) => latest.replace(snapshot),
            Err(_) => return false,
        };
        drop(previous);
        true
    }
}

/// 在 `App::run` 移交 World 之前保留到 ECS 之外的唯一线程回收所有者。
///
/// 资源析构请求停机，句柄仍允许调用者在正常返回或捕获 panic 后显式等待。
#[must_use = "请在 App::run 前保留句柄，并在返回或捕获 panic 后显式 shutdown"]
pub(crate) struct ShutdownHandle {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    start_error: Option<String>,
    completed: Option<ShutdownStatus>,
}

impl ShutdownHandle {
    /// 最多等待 250ms。超时不取消 WMI，保留同一句柄供后续重试。
    pub(crate) fn shutdown(&mut self) -> ShutdownStatus {
        self.shutdown_with_timeout(SHUTDOWN_TIMEOUT)
    }

    fn request_stop(&self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(thread) = &self.thread {
            thread.thread().unpark();
        }
    }

    fn shutdown_with_timeout(&mut self, timeout: Duration) -> ShutdownStatus {
        self.request_stop();
        if let Some(completed) = &self.completed {
            return completed.clone();
        }
        if let Some(error) = &self.start_error {
            return ShutdownStatus::StartFailed(error.clone());
        }
        let started = Instant::now();
        while self
            .thread
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
        {
            let remaining = timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return ShutdownStatus::TimedOut;
            }
            thread::sleep(remaining.min(SHUTDOWN_POLL_INTERVAL));
        }
        // 只有 is_finished 后才 join，等待预算永远不会落到 WMI 调用上。
        let completed = match self.thread.take() {
            Some(thread) => {
                if thread.join().is_err() {
                    ShutdownStatus::WorkerPanicked
                } else {
                    ShutdownStatus::Stopped
                }
            }
            None => ShutdownStatus::Stopped,
        };
        self.completed = Some(completed.clone());
        completed
    }
}

impl Drop for ShutdownHandle {
    fn drop(&mut self) {
        // 遗漏显式关闭也不允许析构卡住，未返回的 WMI 线程由进程退出回收。
        self.request_stop();
    }
}

/// 一个应用保留一个线程身份。暂停、查询失败和关闭超时均不会创建替代线程。
pub(super) struct Worker {
    shared: Arc<Shared>,
    wake: Option<thread::Thread>,
    shutdown: Option<ShutdownHandle>,
    request: u64,
    start_error: Option<String>,
    control_error: Option<String>,
}

impl Worker {
    /// `connect` 在线程内部首次启用时才执行，因此 Provider 不需要 Send。
    pub(super) fn spawn<P, F>(origin: Instant, interval: Duration, connect: F) -> Self
    where
        P: Provider + 'static,
        F: FnMut() -> Result<P, Unavailable> + Send + 'static,
    {
        let shared = Arc::new(Shared::default());
        let io_shared = Arc::clone(&shared);
        let result = thread::Builder::new()
            .name("os-memory-sampler".to_owned())
            .spawn(move || {
                let _completion = CompletionGuard(&io_shared);
                run(&io_shared, origin, interval, connect);
            });
        let (thread, start_error) = match result {
            Ok(thread) => (Some(thread), None),
            Err(error) => (
                None,
                Some(format!("OS telemetry thread creation failed: {error}")),
            ),
        };
        let wake = thread.as_ref().map(|thread| thread.thread().clone());
        let shutdown = ShutdownHandle {
            shared: Arc::clone(&shared),
            thread,
            start_error: start_error.clone(),
            completed: None,
        };
        Self {
            shared,
            wake,
            shutdown: Some(shutdown),
            request: SampleMode::Paused as u64,
            start_error,
            control_error: None,
        }
    }

    pub(super) fn take_shutdown_handle(&mut self) -> Option<ShutdownHandle> {
        self.shutdown.take()
    }

    pub(super) fn is_closing(&self) -> bool {
        self.shared.stop.load(Ordering::Acquire)
    }

    pub(super) fn configure(&mut self, mode: SampleMode) -> bool {
        if self.is_closing() || SampleMode::from_request(self.request) == Some(mode) {
            return false;
        }
        // 同一模式关闭后再打开仍获得新身份，不能安装此前阻塞查询的迟到结果。
        let Some(next) = self.request.checked_add(REQUEST_STEP) else {
            self.control_error = Some("OS telemetry control revision exhausted".to_owned());
            self.request_stop();
            return false;
        };
        self.request = (next & !MODE_MASK) | mode as u64;
        self.shared.request.store(self.request, Ordering::Release);
        if let Some(wake) = &self.wake {
            wake.unpark();
        }
        true
    }

    /// 主线程只尝试交换快照，不等待快照锁，更不等待正在执行的 WMI。
    pub(super) fn latest(&self) -> Result<Option<Snapshot>, Unavailable> {
        if let Some(error) = self.start_error.as_ref().or(self.control_error.as_ref()) {
            return Err(Unavailable::Failed(error.clone()));
        }
        if self.shared.finished.load(Ordering::Acquire) {
            return Err(Unavailable::Failed(
                "OS telemetry sampling thread stopped unexpectedly".to_owned(),
            ));
        }
        let snapshot = match self.shared.latest.try_lock() {
            Ok(mut latest) => latest.take(),
            Err(TryLockError::WouldBlock) => return Ok(None),
            Err(TryLockError::Poisoned(_)) => {
                return Err(Unavailable::Failed(
                    "OS telemetry snapshot exchange was poisoned".to_owned(),
                ));
            }
        };
        Ok(snapshot.filter(|snapshot| snapshot.request == self.request))
    }

    fn request_stop(&self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(wake) = &self.wake {
            wake.unpark();
        }
    }

    #[cfg(test)]
    fn shutdown(&mut self, timeout: Duration) -> ShutdownStatus {
        self.shutdown
            .as_mut()
            .unwrap()
            .shutdown_with_timeout(timeout)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // ECS 析构不能 join。外部 ShutdownHandle 仍持有显式、有界回收机会。
        self.request_stop();
    }
}

struct CompletionGuard<'a>(&'a Shared);

impl Drop for CompletionGuard<'_> {
    fn drop(&mut self) {
        self.0.finished.store(true, Ordering::Release);
    }
}

#[derive(Default)]
struct Cadence {
    completed: Option<Instant>,
}

impl Cadence {
    fn remaining(&self, now: Instant, interval: Duration) -> Duration {
        self.completed.map_or(Duration::ZERO, |completed| {
            interval.saturating_sub(now.saturating_duration_since(completed))
        })
    }
}

fn run<P, F>(shared: &Shared, origin: Instant, interval: Duration, mut connect: F)
where
    P: Provider,
    F: FnMut() -> Result<P, Unavailable>,
{
    let mut provider = None;
    let mut cadence = Cadence::default();
    while !shared.stop.load(Ordering::Acquire) {
        let request = shared.request.load(Ordering::Acquire);
        let Some(mode) = SampleMode::from_request(request) else {
            return;
        };
        if mode == SampleMode::Paused {
            thread::park();
            continue;
        }
        let remaining = cadence.remaining(Instant::now(), interval);
        if !remaining.is_zero() {
            thread::park_timeout(remaining);
            continue;
        }
        if !sample(shared, origin, request, mode, &mut provider, &mut connect) {
            return;
        }
        // 查询完成后才计算下一次期限，慢查询不会积累补采队列或突发重试。
        cadence.completed = Some(Instant::now());
    }
}

fn sample<P, F>(
    shared: &Shared,
    origin: Instant,
    request: u64,
    mode: SampleMode,
    provider: &mut Option<P>,
    connect: &mut F,
) -> bool
where
    P: Provider,
    F: FnMut() -> Result<P, Unavailable>,
{
    if !shared.is_current(request) {
        return true;
    }
    if provider.is_none() {
        match connect() {
            Ok(connected) => *provider = Some(connected),
            Err(reason) => {
                return shared.publish(Snapshot {
                    request,
                    process: Reading::Unavailable(reason.clone()),
                    gpu: Reading::Unavailable(if mode == SampleMode::ProcessAndGpu {
                        reason
                    } else {
                        Unavailable::NoRenderDevice
                    }),
                });
            }
        }
    }
    let Some(provider) = provider else {
        return false;
    };
    if !shared.is_current(request) {
        return true;
    }
    let process = observe(provider.process_memory(), origin);
    if !shared.is_current(request) {
        return true;
    }
    let mut snapshot = Snapshot {
        request,
        process,
        gpu: Reading::Unavailable(if mode == SampleMode::ProcessAndGpu {
            Unavailable::NotSampled
        } else {
            Unavailable::NoRenderDevice
        }),
    };
    // GPU provider 即使阻塞，也不扣住已经取得的进程读数。
    if !shared.publish(snapshot.clone()) {
        return false;
    }
    if mode == SampleMode::ProcessAndGpu && shared.is_current(request) {
        snapshot.gpu = observe(provider.gpu_memory(), origin);
        if shared.is_current(request) {
            return shared.publish(snapshot);
        }
    }
    true
}

fn observe<T>(reading: Reading<T>, origin: Instant) -> Reading<Observed<T>> {
    match reading {
        Reading::Value(value) => Reading::Value(Observed {
            at: origin.elapsed(),
            value,
        }),
        Reading::Unavailable(reason) => Reading::Unavailable(reason),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        atomic::AtomicUsize,
        mpsc::{self, Receiver, Sender},
    };

    use super::*;

    struct FakeProvider {
        process_calls: Arc<AtomicUsize>,
        gpu_calls: Arc<AtomicUsize>,
    }

    impl Provider for FakeProvider {
        fn process_memory(&mut self) -> Reading<ProcessMemory> {
            self.process_calls.fetch_add(1, Ordering::Relaxed);
            Reading::Value(ProcessMemory {
                working_set: 0,
                private_commit: 0,
                peak_working_set: 0,
                virtual_bytes: 0,
            })
        }

        fn gpu_memory(&mut self) -> Reading<Vec<GpuAdapterMemory>> {
            self.gpu_calls.fetch_add(1, Ordering::Relaxed);
            Reading::Unavailable(Unavailable::Failed("fake GPU query failed".to_owned()))
        }
    }

    struct BlockingProvider {
        entered: Sender<()>,
        release: Receiver<()>,
        block_gpu: bool,
    }

    impl Provider for BlockingProvider {
        fn process_memory(&mut self) -> Reading<ProcessMemory> {
            if !self.block_gpu {
                self.entered.send(()).unwrap();
                self.release.recv().unwrap();
            }
            Reading::Value(ProcessMemory {
                working_set: 27,
                private_commit: 31,
                peak_working_set: 40,
                virtual_bytes: 100,
            })
        }

        fn gpu_memory(&mut self) -> Reading<Vec<GpuAdapterMemory>> {
            if self.block_gpu {
                self.entered.send(()).unwrap();
                self.release.recv().unwrap();
            }
            Reading::Value(vec![])
        }
    }

    struct ReleaseOnDrop(Option<Sender<()>>);

    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            if let Some(release) = self.0.take() {
                let _ = release.send(());
            }
        }
    }

    #[track_caller]
    fn wait_for_snapshot(worker: &Worker) -> Snapshot {
        let started = Instant::now();
        loop {
            match worker.latest() {
                Ok(Some(snapshot)) => return snapshot,
                Ok(None) => {}
                Err(fault) => panic!(
                    "采样等待遇到故障：site={} elapsed={:?} fault={fault:?}",
                    std::panic::Location::caller(),
                    started.elapsed(),
                ),
            }
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "采样等待护栏超限：site={} elapsed={:?} request={} stopped={} finished={}",
                std::panic::Location::caller(),
                started.elapsed(),
                worker.shared.request.load(Ordering::Acquire),
                worker.shared.stop.load(Ordering::Acquire),
                worker.shared.finished.load(Ordering::Acquire),
            );
            thread::yield_now();
        }
    }

    // 默认关闭不构造 Provider，显式关闭唤醒暂停线程。
    #[test]
    fn paused_worker_does_not_initialize_the_provider() {
        let connects = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&connects);
        let mut worker = Worker::spawn(Instant::now(), Duration::from_secs(1), move || {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(FakeProvider {
                process_calls: Arc::default(),
                gpu_calls: Arc::default(),
            })
        });
        assert_eq!(
            worker.shutdown(Duration::from_secs(2)),
            ShutdownStatus::Stopped
        );
        assert_eq!(connects.load(Ordering::Relaxed), 0);
    }

    // 无设备只暂停 GPU 查询，CPU 的真实零读数仍可发布。
    #[test]
    fn process_only_mode_preserves_real_zero_without_querying_gpu() {
        let gpu_calls = Arc::new(AtomicUsize::new(0));
        let observed_calls = Arc::clone(&gpu_calls);
        let origin = Instant::now().checked_sub(Duration::from_secs(3)).unwrap();
        let mut worker = Worker::spawn(origin, Duration::from_mins(1), move || {
            Ok(FakeProvider {
                process_calls: Arc::default(),
                gpu_calls: Arc::clone(&gpu_calls),
            })
        });
        worker.configure(SampleMode::ProcessOnly);
        let snapshot = wait_for_snapshot(&worker);
        let process = snapshot.process.value().unwrap();
        assert_eq!(process.value.working_set, 0);
        assert!(process.at >= Duration::from_secs(3));
        assert!(matches!(
            snapshot.gpu,
            Reading::Unavailable(Unavailable::NoRenderDevice)
        ));
        assert_eq!(observed_calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            worker.shutdown(Duration::from_secs(2)),
            ShutdownStatus::Stopped
        );
    }

    // 每次完成后间隔固定，反复唤醒及模式切换不能跳过低频节流。
    #[test]
    fn cadence_is_measured_from_completion_without_catch_up() {
        let completed = Instant::now();
        let cadence = Cadence {
            completed: Some(completed),
        };
        let interval = Duration::from_secs(1);
        assert_eq!(cadence.remaining(completed, interval), interval);
        assert_eq!(
            cadence.remaining(completed + Duration::from_millis(700), interval),
            Duration::from_millis(300)
        );
        assert_eq!(
            cadence.remaining(completed + Duration::from_secs(30), interval),
            Duration::ZERO
        );
    }

    // 单槽保留最新更新，不随采样次数保有历史或排队。
    #[test]
    fn snapshot_exchange_keeps_only_the_latest_value() {
        let shared = Shared::default();
        for request in 0..10 {
            assert!(shared.publish(Snapshot {
                request,
                process: Reading::default(),
                gpu: Reading::default(),
            }));
        }
        assert_eq!(shared.latest.lock().unwrap().take().unwrap().request, 9);
        assert!(shared.latest.lock().unwrap().is_none());
    }

    // 主线程交换遇到占用立即返回，绝不等待 I/O 线程释放快照锁。
    #[test]
    fn latest_snapshot_never_waits_for_a_locked_exchange() {
        let mut worker = Worker::spawn(Instant::now(), Duration::from_secs(1), || {
            Ok(FakeProvider {
                process_calls: Arc::default(),
                gpu_calls: Arc::default(),
            })
        });
        let locked = worker.shared.latest.lock().unwrap();
        assert!(worker.latest().unwrap().is_none());
        drop(locked);
        assert_eq!(
            worker.shutdown(Duration::from_secs(2)),
            ShutdownStatus::Stopped
        );
    }

    // 同样的启用模式重新打开具有不同请求身份，迟到结果不会冒充新样本。
    #[test]
    fn reopening_discards_a_snapshot_from_the_previous_request() {
        let mut worker = Worker::spawn(Instant::now(), Duration::from_mins(1), || {
            Ok(FakeProvider {
                process_calls: Arc::default(),
                gpu_calls: Arc::default(),
            })
        });
        worker.configure(SampleMode::ProcessOnly);
        let old = wait_for_snapshot(&worker);
        worker.configure(SampleMode::Paused);
        worker.configure(SampleMode::ProcessOnly);
        assert!(worker.shared.publish(old));
        assert!(worker.latest().unwrap().is_none());
        assert_eq!(
            worker.shutdown(Duration::from_secs(2)),
            ShutdownStatus::Stopped
        );
    }

    // Provider 初始化失败保留原错误，不产生零内存或替代线程。
    #[test]
    fn connection_failure_is_an_unavailable_reading() {
        let mut worker =
            Worker::spawn::<FakeProvider, _>(Instant::now(), Duration::from_mins(1), || {
                Err(Unavailable::Failed("fake connection failed".to_owned()))
            });
        worker.configure(SampleMode::ProcessAndGpu);
        let snapshot = wait_for_snapshot(&worker);
        assert!(
            matches!(snapshot.process, Reading::Unavailable(Unavailable::Failed(ref error)) if error == "fake connection failed")
        );
        assert!(
            matches!(snapshot.gpu, Reading::Unavailable(Unavailable::Failed(ref error)) if error == "fake connection failed")
        );
        assert_eq!(
            worker.shutdown(Duration::from_secs(2)),
            ShutdownStatus::Stopped
        );
    }

    // GPU 查询失败不覆盖已经成功取得的进程读数，也不能返回零分配作为成功。
    #[test]
    fn gpu_query_failure_keeps_the_successful_process_reading() {
        let shared = Shared::default();
        let request = SampleMode::ProcessAndGpu as u64;
        shared.request.store(request, Ordering::Release);
        let mut provider = Some(FakeProvider {
            process_calls: Arc::default(),
            gpu_calls: Arc::default(),
        });
        let mut connect = || Err(Unavailable::Failed("must reuse the provider".to_owned()));
        assert!(sample(
            &shared,
            Instant::now(),
            request,
            SampleMode::ProcessAndGpu,
            &mut provider,
            &mut connect,
        ));
        let snapshot = shared.latest.lock().unwrap().take().unwrap();
        assert_eq!(snapshot.process.value().unwrap().value.working_set, 0);
        assert!(
            matches!(snapshot.gpu, Reading::Unavailable(Unavailable::Failed(ref error)) if error == "fake GPU query failed")
        );
    }

    // 请求身份变化只影响结果接纳，同一采样线程中的 Provider 继续复用。
    #[test]
    fn changing_requests_reuses_the_persistent_provider() {
        let shared = Shared::default();
        let mut connects = 0;
        let mut connect = || {
            connects += 1;
            Ok(FakeProvider {
                process_calls: Arc::default(),
                gpu_calls: Arc::default(),
            })
        };
        let mut provider = None;
        for request in [1, 5] {
            shared.request.store(request, Ordering::Release);
            assert!(sample(
                &shared,
                Instant::now(),
                request,
                SampleMode::ProcessOnly,
                &mut provider,
                &mut connect,
            ));
        }
        assert_eq!(connects, 1);
    }

    // 辅助线程 panic 转为诊断失败和关闭状态，不扩散到游戏主线程。
    #[test]
    fn panicked_provider_reports_failure_without_panicking_the_caller() {
        let mut worker =
            Worker::spawn::<FakeProvider, _>(Instant::now(), Duration::from_mins(1), || {
                panic!("fake provider initialization panic")
            });
        worker.configure(SampleMode::ProcessOnly);
        let started = Instant::now();
        while !worker.shared.finished.load(Ordering::Acquire) {
            assert!(started.elapsed() < Duration::from_secs(2));
            thread::yield_now();
        }
        assert!(matches!(worker.latest(), Err(Unavailable::Failed(_))));
        assert_eq!(
            worker.shutdown(Duration::from_secs(2)),
            ShutdownStatus::WorkerPanicked
        );
        assert_eq!(
            worker.shutdown(Duration::ZERO),
            ShutdownStatus::WorkerPanicked
        );
    }

    // GPU 调用阻塞时 CPU 结果已经可用，停机超时后仍保留同一线程身份。
    #[test]
    fn blocked_gpu_keeps_cpu_visible_and_shutdown_can_be_retried() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release = ReleaseOnDrop(Some(release_tx));
        let mut provider = Some(BlockingProvider {
            entered: entered_tx,
            release: release_rx,
            block_gpu: true,
        });
        let mut worker = Worker::spawn(Instant::now(), Duration::from_mins(1), move || {
            Ok(provider.take().unwrap())
        });
        worker.configure(SampleMode::ProcessAndGpu);
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let thread_id = worker
            .shutdown
            .as_ref()
            .unwrap()
            .thread
            .as_ref()
            .unwrap()
            .thread()
            .id();
        let snapshot = worker.latest().unwrap().unwrap();
        assert_eq!(snapshot.process.value().unwrap().value.working_set, 27);
        assert_eq!(worker.shutdown(Duration::ZERO), ShutdownStatus::TimedOut);
        assert!(!worker.configure(SampleMode::ProcessOnly));
        assert_eq!(
            worker
                .shutdown
                .as_ref()
                .unwrap()
                .thread
                .as_ref()
                .unwrap()
                .thread()
                .id(),
            thread_id
        );
        drop(release);
        assert_eq!(
            worker.shutdown(Duration::from_secs(2)),
            ShutdownStatus::Stopped
        );
        assert_eq!(worker.shutdown(Duration::ZERO), ShutdownStatus::Stopped);
    }

    // 资源析构只发停止请求，不等待不可中止的 Provider 返回。
    #[test]
    fn dropping_a_blocked_worker_does_not_join() {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release = ReleaseOnDrop(Some(release_tx));
        let mut provider = Some(BlockingProvider {
            entered: entered_tx,
            release: release_rx,
            block_gpu: false,
        });
        let mut worker = Worker::spawn(Instant::now(), Duration::from_mins(1), move || {
            Ok(provider.take().unwrap())
        });
        worker.configure(SampleMode::ProcessOnly);
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let mut shutdown = worker.take_shutdown_handle().unwrap();
        let stop = Arc::clone(&worker.shared);
        drop(worker);
        assert!(stop.stop.load(Ordering::Acquire));
        assert_eq!(
            shutdown.shutdown_with_timeout(Duration::ZERO),
            ShutdownStatus::TimedOut
        );
        drop(release);
        assert_eq!(
            shutdown.shutdown_with_timeout(Duration::from_secs(2)),
            ShutdownStatus::Stopped
        );
    }
}
