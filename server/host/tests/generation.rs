//! 以真实 Rayon 工作线程验证非阻塞接纳、慢消费、缓冲复用与异常隔离。

use std::{
    collections::HashSet,
    num::{NonZeroU64, NonZeroUsize},
    sync::{Arc, Condvar, Mutex, PoisonError, mpsc},
    thread::{self, ThreadId},
    time::{Duration, Instant},
};

use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use crossbeam_channel::TryRecvError;
use host::{GenerationEvent, GenerationExecutor, SubmitError};
use net::{ClientControl, ClientTransport, ReceiveError, SessionId, SubscriptionId};
use rayon::{ThreadPool, ThreadPoolBuilder};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, VoxelSample};
use world::{GenerationJob, InstallOutcome, InterestId, InterestOrder, Residency, ResidencyLimits};
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
use worldgen::{DensityBounds, Generator};

#[derive(Debug, Default)]
struct Gate {
    open: Mutex<bool>,
    wake: Condvar,
}
impl Gate {
    fn wait(&self) {
        let mut open = self.open.lock().unwrap();
        while !*open {
            let (guard, timeout) = self
                .wake
                .wait_timeout(open, Duration::from_secs(5))
                .unwrap();
            open = guard;
            assert!(!timeout.timed_out(), "测试未及时释放生成器门闩");
        }
    }
    fn release(&self) {
        *self.open.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.wake.notify_all();
    }
}
struct Release(Arc<Gate>);
impl Drop for Release {
    fn drop(&mut self) {
        self.0.release();
    }
}

#[derive(Debug)]
struct AirGenerator {
    content: Arc<CompiledContent>,
    threads: Mutex<HashSet<ThreadId>>,
    capacities: Mutex<Vec<usize>>,
    started: mpsc::Sender<()>,
    gate: Option<Arc<Gate>>,
    panic: bool,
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
        GenerationId::from_hash(hash.finalize())
    }
    fn point(&self, _pos: WorldPos) -> VoxelSample {
        VoxelSample::AIR
    }
    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 255, max: 255 }
    }
    fn chunk(
        &self,
        _key: ChunkKey,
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
        ContentChunk::new(
            Arc::clone(&self.content),
            ChunkData::uniform(VoxelSample::AIR),
        )
    }
}

fn source(gate: Option<Arc<Gate>>, panic: bool) -> (Arc<AirGenerator>, mpsc::Receiver<()>) {
    let source = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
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
        }),
        receiver,
    )
}
fn pool(threads: usize) -> Arc<ThreadPool> {
    Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap(),
    )
}
fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

fn requests(
    generator: &Arc<AirGenerator>,
    count: i64,
) -> (Residency<AirGenerator>, Vec<GenerationJob<AirGenerator>>) {
    requests_in(generator, count, run())
}
fn requests_in(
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
fn receive(executor: &GenerationExecutor<AirGenerator>) -> GenerationEvent {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match executor.try_receive() {
            Ok(event) => return event,
            Err(TryRecvError::Empty) if Instant::now() < deadline => thread::yield_now(),
            error => panic!("执行器未按时产生回报：{error:?}"),
        }
    }
}
fn install(residency: &mut Residency<AirGenerator>, event: GenerationEvent) {
    match event {
        GenerationEvent::Completed(completion) => assert_eq!(
            residency.complete(completion).unwrap(),
            InstallOutcome::Installed
        ),
        GenerationEvent::Failed(error) => panic!("{error}"),
    }
}

fn server_config() -> host::ServerConfig {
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
        sessions: host::SessionLimits {
            connections: NonZeroUsize::MIN,
            subscriptions_per_connection: NonZeroUsize::MIN,
            interest: host::HostInterestLimits {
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
            audit: host::HostAuditLimits::for_capacity(NonZeroUsize::MIN, max_age).unwrap(),
            cache: host::HostCacheLimits::for_capacity(NonZeroUsize::MIN, max_age).unwrap(),
        },
    }
}

// 停止服务先断开真实连接；关闭凭证继续等待门闩内的物理任务，并保留迟到的生成故障。
#[test]
fn server_shutdown_disconnects_before_gated_work_finishes_and_collects_late_faults() {
    for panic in [false, true] {
        let gate = Arc::new(Gate::default());
        let release = Release(Arc::clone(&gate));
        let (generator, started) = source(Some(Arc::clone(&gate)), panic);
        let config = server_config();
        let queue = net::QueueLimits {
            messages: NonZeroUsize::new(8).unwrap(),
            bytes: NonZeroUsize::new(1_000_000).unwrap(),
        };
        let (mut client, server) = net::local_connection(net::LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        });
        let session = SessionId::new(uuid::Uuid::from_u128(2));
        let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        client
            .try_send(ClientControl::Subscribe {
                subscription: SubscriptionId::new(session, NonZeroU64::MIN),
                request: net::InterestRequest::new(
                    net::InterestVersion::new(NonZeroU64::MIN),
                    key,
                    0,
                    0,
                    0,
                    0,
                    net::InterestCapacity::new(1, 1, 1),
                ),
            })
            .unwrap();
        let handle = host::spawn_server(
            config,
            Arc::clone(&generator),
            pool(1),
            vec![host::ServerConnection::new(session, server)],
        )
        .unwrap();
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        let (finished, receiver) = mpsc::channel();
        let waiter =
            thread::spawn(move || finished.send(handle.shutdown().wait().unwrap()).unwrap());
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            match client.try_receive_control(config.sessions.receive) {
                Err(ReceiveError::Disconnected) => break,
                Ok(_) | Err(ReceiveError::Empty) => {
                    assert!(Instant::now() < deadline, "停止服务仍等待生成才关闭连接");
                    thread::sleep(Duration::from_millis(1));
                }
                Err(ReceiveError::TooLarge) => panic!("关闭回归的控制消息超限"),
            }
        }
        assert!(matches!(
            client.try_receive_chunk(config.sessions.receive),
            Err(ReceiveError::Disconnected)
        ));
        assert!(!*gate.open.lock().unwrap());
        assert!(matches!(
            receiver.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));
        assert!(Arc::strong_count(&generator) > 1);

        drop(release);
        let report = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
        waiter.join().unwrap();
        if panic {
            assert!(matches!(
                report.reason,
                host::ServerExitReason::Failed(host::ServerFault::Generation(ref fault))
                    if fault.key == Some(key) && fault.message.contains("生成器故障注入")
            ));
        } else {
            assert!(matches!(report.reason, host::ServerExitReason::Stopped));
        }
        assert_eq!(report.connections.len(), 1);
        assert_eq!(report.connections[0].session, session);
        assert!(report.connections[0].disconnected.is_none());
        assert_eq!(Arc::strong_count(&generator), 1);
    }
}

// 兴趣退出与执行器逻辑关闭都等待真实执行返回，compute 和 world 分别归还自身物理占额。
#[test]
fn cancelled_interest_keeps_physical_slots_until_execution_and_completion_return() {
    let gate = Arc::new(Gate::default());
    let (generator, started) = source(Some(Arc::clone(&gate)), false);
    let (mut residency, mut jobs) = requests(&generator, 1);
    let executor = GenerationExecutor::new(run(), pool(1), NonZeroUsize::MIN);
    let release = Release(gate);
    executor.try_submit(jobs.pop().unwrap()).unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    residency.remove_interest(InterestId(1));
    assert_eq!(executor.accepted(), 1);
    assert_eq!(executor.remaining(), 0);
    assert_eq!(residency.stats().in_flight, 1);
    assert!(matches!(executor.try_receive(), Err(TryRecvError::Empty)));
    let shutdown = executor.shutdown();
    assert_eq!(residency.stats().in_flight, 1);
    drop(release);
    let events = shutdown.wait().unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(residency.stats().in_flight, 1);
    for event in events {
        let GenerationEvent::Completed(completion) = event else {
            panic!("正常取消的真实完成回报");
        };
        assert_eq!(
            residency.complete(completion).unwrap(),
            InstallOutcome::Stale
        );
    }
    assert_eq!(residency.stats().in_flight, 0);
    assert_eq!(residency.stats().resident, 0);
}

#[test]
fn 其他世界运行的任务不消耗执行器容量() {
    let (generator, _) = source(None, false);
    let other = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    let (mut residency, mut jobs) = requests_in(&generator, 1, other);
    let executor = GenerationExecutor::new(run(), pool(1), NonZeroUsize::new(1).unwrap());
    let rejected = executor.try_submit(jobs.pop().unwrap()).unwrap_err();
    assert!(matches!(rejected, SubmitError::WrongRun(_)));
    assert_eq!(executor.accepted(), 0);
    assert_eq!(executor.run_id(), run());
    assert_eq!(
        residency.complete(rejected.into_job().cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
    assert!(generator.capacities.lock().unwrap().is_empty());
}

#[test]
fn 工作线程被阻塞时提交仍然立即返回容量不足并归还原请求() {
    let gate = Arc::new(Gate::default());
    let (generator, started) = source(Some(Arc::clone(&gate)), false);
    let (mut residency, mut jobs) = requests(&generator, 3);
    let executor = GenerationExecutor::new(run(), pool(1), NonZeroUsize::new(2).unwrap());
    let release = Release(gate);
    executor.try_submit(jobs.pop().unwrap()).unwrap();
    executor.try_submit(jobs.pop().unwrap()).unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    let rejected = executor.try_submit(jobs.pop().unwrap()).unwrap_err();
    assert!(matches!(rejected, SubmitError::Full(_)));
    assert_eq!(
        residency.complete(rejected.into_job().cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
    assert_eq!(executor.accepted(), 2);
    assert_eq!(executor.remaining(), 0);
    assert!(matches!(executor.try_receive(), Err(TryRecvError::Empty)));
    assert_eq!(residency.stats().resident, 0);
    drop(release);
    install(&mut residency, receive(&executor));
    install(&mut residency, receive(&executor));
    assert_eq!(executor.accepted(), 0);
    assert_eq!(residency.stats().resident, 2);
    assert_eq!(residency.stats().queued, 1);
}

#[test]
fn 工作完成但回报未消费时仍然占用接纳容量() {
    let (generator, started) = source(None, false);
    let (mut residency, mut jobs) = requests(&generator, 3);
    let executor = GenerationExecutor::new(run(), pool(2), NonZeroUsize::new(2).unwrap());
    executor.try_submit(jobs.pop().unwrap()).unwrap();
    executor.try_submit(jobs.pop().unwrap()).unwrap();
    for _ in 0..2 {
        started.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    assert_eq!(executor.accepted(), 2);
    let job = executor
        .try_submit(jobs.pop().unwrap())
        .unwrap_err()
        .into_job();
    assert_eq!(
        residency.complete(job.cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
    install(&mut residency, receive(&executor));
    install(&mut residency, receive(&executor));
    assert_eq!(executor.remaining(), 2);
}

#[test]
fn 工作缓冲在接纳项间复用且生成不在模拟调用线程执行() {
    let (generator, _) = source(None, false);
    let (mut residency, jobs) = requests(&generator, 2);
    let executor = GenerationExecutor::new(run(), pool(1), NonZeroUsize::new(1).unwrap());
    let owner = thread::current().id();
    for job in jobs {
        executor.try_submit(job).unwrap();
        install(&mut residency, receive(&executor));
    }
    let capacities = generator.capacities.lock().unwrap();
    assert_eq!(capacities[0], 0);
    assert!(capacities[1] >= 64);
    let threads = generator.threads.lock().unwrap();
    assert_eq!(threads.len(), 1);
    assert!(!threads.contains(&owner));
}

#[test]
fn 多个执行器共享宿主的同一份_cpu_线程预算() {
    let shared = pool(1);
    let (left, _) = source(None, false);
    let (right, _) = source(None, false);
    let (mut left_world, left_jobs) = requests(&left, 2);
    let other_run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(2)),
        ..run()
    };
    let (mut right_world, right_jobs) = requests_in(&right, 2, other_run);
    let first = GenerationExecutor::new(run(), Arc::clone(&shared), NonZeroUsize::new(2).unwrap());
    let second = GenerationExecutor::new(other_run, shared, NonZeroUsize::new(2).unwrap());
    for job in left_jobs {
        first.try_submit(job).unwrap();
    }
    for job in right_jobs {
        second.try_submit(job).unwrap();
    }
    for _ in 0..2 {
        install(&mut left_world, receive(&first));
    }
    assert_eq!(second.accepted(), 2);
    for _ in 0..2 {
        install(&mut right_world, receive(&second));
    }
    assert_eq!(
        *left.threads.lock().unwrap(),
        *right.threads.lock().unwrap()
    );
    assert_eq!(left.threads.lock().unwrap().len(), 1);
}

#[test]
fn 生成器_panic_明确变成致命回报并停止后续执行() {
    let gate = Arc::new(Gate::default());
    let (generator, started) = source(Some(Arc::clone(&gate)), true);
    let (mut residency, jobs) = requests(&generator, 2);
    let executor = GenerationExecutor::new(run(), pool(1), NonZeroUsize::new(2).unwrap());
    let release = Release(gate);
    for job in jobs {
        executor.try_submit(job).unwrap();
    }
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    drop(release);
    let mut faults = 0;
    let mut cancellations = 0;
    for _ in 0..2 {
        match receive(&executor) {
            GenerationEvent::Failed(fault) => {
                assert!(fault.message.contains("生成器故障注入"));
                assert_eq!(fault.run, run());
                faults += 1;
            }
            GenerationEvent::Completed(completion) => {
                assert_eq!(
                    residency.complete(completion).unwrap(),
                    InstallOutcome::Cancelled
                );
                cancellations += 1;
            }
        }
    }
    assert_eq!((faults, cancellations), (1, 1));
    assert!(executor.is_failed());
    assert_eq!(executor.accepted(), 0);
    assert_eq!(executor.remaining(), 0);
    assert_eq!(generator.capacities.lock().unwrap().len(), 1);
    assert_eq!(residency.stats().resident, 0);
    let job = residency.load_requests(1).unwrap().pop().unwrap();
    let rejected = executor.try_submit(job).unwrap_err();
    assert!(matches!(rejected, SubmitError::Failed(_)));
    residency.complete(rejected.into_job().cancel()).unwrap();
}

#[test]
fn 共享池工作线程释放执行器时不会等待自身() {
    const CHILD: &str = "VERDANTOR_WORKER_DROP_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = std::any::type_name_of_val(&共享池工作线程释放执行器时不会等待自身);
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
                    "池内关闭发生死锁：{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
    let (generator, _) = source(None, false);
    let weak = Arc::downgrade(&generator);
    let (residency, mut jobs) = requests(&generator, 1);
    let shared = pool(1);
    let executor = Arc::new(GenerationExecutor::new(
        run(),
        Arc::clone(&shared),
        NonZeroUsize::new(1).unwrap(),
    ));
    let worker_owner = Arc::clone(&executor);
    let (started, ready) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let (finished, done) = mpsc::channel();
    shared.spawn(move || {
        started.send(()).unwrap();
        released.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(worker_owner);
        finished.send(()).unwrap();
    });
    ready.recv_timeout(Duration::from_secs(5)).unwrap();
    executor.try_submit(jobs.pop().unwrap()).unwrap();
    drop(residency);
    drop(generator);
    drop(executor);
    drop(shared);
    release.send(()).unwrap();
    done.recv_timeout(Duration::from_secs(5)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while weak.strong_count() != 0 && Instant::now() < deadline {
        thread::yield_now();
    }
    assert_eq!(weak.strong_count(), 0);

    let (generator, _) = source(None, false);
    let (mut residency, mut jobs) = requests(&generator, 1);
    let shared = pool(1);
    let worker_pool = Arc::clone(&shared);
    let job = jobs.pop().unwrap();
    let (handoff, receiver) = mpsc::channel();
    shared.spawn(move || {
        let executor = GenerationExecutor::new(run(), worker_pool, NonZeroUsize::new(1).unwrap());
        executor.try_submit(job).unwrap();
        let Err(shutdown) = executor.shutdown().wait() else {
            panic!("池内不应同步等待本池任务");
        };
        handoff.send(shutdown).unwrap();
    });
    let shutdown = receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    let events = shutdown.wait().unwrap();
    assert_eq!(events.len(), 1);
    for event in events {
        match event {
            GenerationEvent::Completed(completion) => assert_eq!(
                residency.complete(completion).unwrap(),
                InstallOutcome::Cancelled
            ),
            GenerationEvent::Failed(error) => panic!("{error}"),
        }
    }
}

#[test]
fn 关闭执行器会释放未消费回报且不会因回报队列满而死锁() {
    let (generator, started) = source(None, false);
    let (residency, jobs) = requests(&generator, 2);
    let executor = GenerationExecutor::new(run(), pool(2), NonZeroUsize::new(2).unwrap());
    for job in jobs {
        executor.try_submit(job).unwrap();
    }
    for _ in 0..2 {
        started.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    let (finished, receiver) = mpsc::channel();
    let dropper = thread::spawn(move || {
        let events = executor.shutdown().wait().unwrap();
        assert_eq!(events.len(), 2);
        drop(events);
        let _ = finished.send(());
    });
    receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    dropper.join().unwrap();
    drop(residency);
    assert_eq!(Arc::strong_count(&generator), 1);
    assert_eq!(Arc::strong_count(generator.content()), 1);
}
