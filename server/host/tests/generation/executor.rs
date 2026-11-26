use super::support::{Gate, Release, install, pool, receive, requests, requests_in, run, source};
use crossbeam_channel::TryRecvError;
use host::{GenerationEvent, GenerationExecutor, SubmitRejected};
use std::{
    num::NonZeroUsize,
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};
use world::{InstallOutcome, InterestId};
use world_state::{WorldId, WorldRun};
use worldgen::Generator;

#[cfg(feature = "profiling")]
#[derive(Clone)]
struct ProfilingCapture(Arc<std::sync::Mutex<Vec<String>>>);

#[cfg(feature = "profiling")]
impl<S> tracing_subscriber::Layer<S> for ProfilingCapture
where
    S: tracing::Subscriber + for<'lookup> tracing_subscriber::registry::LookupSpan<'lookup>,
{
    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        _id: &tracing::span::Id,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        use tracing::field::Visit;

        #[derive(Default)]
        struct Fields(String);
        impl Visit for Fields {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                use std::fmt::Write as _;
                let _ = write!(self.0, "{}={value:?};", field.name());
            }
        }

        let mut fields = Fields::default();
        attrs.record(&mut fields);
        self.0.lock().unwrap().push(format!(
            "span:{}:{}:{}",
            attrs.metadata().target(),
            attrs.metadata().name(),
            fields.0,
        ));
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

// 拒绝其他世界运行的任务时归还原请求，执行器容量与生成器保持未使用。
#[test]
fn tasks_from_another_world_run_preserve_executor_capacity() {
    let (generator, _) = source(None, false);
    let other = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    let (mut residency, mut jobs) = requests_in(&generator, 1, other);
    let executor = GenerationExecutor::new(run(), pool(1), NonZeroUsize::new(1).unwrap());
    let rejected = executor.try_submit(jobs.pop().unwrap()).unwrap_err();
    assert!(matches!(rejected, SubmitRejected::WrongRun(_)));
    assert_eq!(executor.accepted(), 0);
    assert_eq!(executor.run_id(), run());
    assert_eq!(
        residency.complete(rejected.into_job().cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
    assert!(generator.capacities.lock().unwrap().is_empty());
}

// 工作线程阻塞时仍立即退还超容量请求，已接纳任务继续占额并最终安装。
#[test]
fn blocked_workers_return_over_capacity_requests_without_waiting() {
    let gate = Arc::new(Gate::default());
    let (generator, started) = source(Some(Arc::clone(&gate)), false);
    let (mut residency, mut jobs) = requests(&generator, 3);
    let executor = GenerationExecutor::new(run(), pool(1), NonZeroUsize::new(2).unwrap());
    let release = Release(gate);
    executor.try_submit(jobs.pop().unwrap()).unwrap();
    executor.try_submit(jobs.pop().unwrap()).unwrap();
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    let rejected = executor.try_submit(jobs.pop().unwrap()).unwrap_err();
    assert!(matches!(rejected, SubmitRejected::Full(_)));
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

// 已完成任务在回报消费前继续占用接纳容量，消费后归还全部容量。
#[test]
fn completed_work_retains_admission_capacity_until_reports_are_consumed() {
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

// 接纳项复用工作缓冲，生成始终由共享池工作线程执行。
#[test]
fn admitted_jobs_reuse_buffers_and_generate_on_worker_threads() {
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

// 不同世界运行的执行器共用宿主线程池，并受同一线程预算约束。
#[test]
fn executors_share_the_hosts_cpu_thread_budget() {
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

// 生成器 panic 产生一次致命回报、取消其余任务，并使后续提交归还原请求。
#[test]
fn generator_panics_report_fatal_faults_and_stop_further_execution() {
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
    assert!(matches!(rejected, SubmitRejected::Failed(_)));
    residency.complete(rejected.into_job().cancel()).unwrap();
}

// 池内释放执行器及时返回；显式关闭把等待移交池外，由子进程看门狗检查。
#[test]
fn dropping_executors_on_shared_workers_transfers_waiting_outside_the_pool() {
    const CHILD: &str = "VERDANTOR_WORKER_DROP_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = std::any::type_name_of_val(
            &dropping_executors_on_shared_workers_transfers_waiting_outside_the_pool,
        );
        let name = name.split_once("::").unwrap().1;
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

// 关闭执行器可回收满队列中的未消费回报，并释放生成器与内容引用。
#[test]
fn shutdown_releases_unconsumed_reports_without_blocking_on_a_full_queue() {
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

// scoped subscriber 的提交上下文在 worker 实际线程中重新进入。
#[cfg(feature = "profiling")]
#[test]
fn scoped_subscriber_observes_submit_and_worker_generation_spans() {
    use tracing_subscriber::layer::SubscriberExt;

    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    tracing::subscriber::with_default(subscriber, || {
        let (generator, _) = source(None, false);
        let (mut residency, mut jobs) = requests(&generator, 1);
        let executor = GenerationExecutor::new(run(), pool(1), NonZeroUsize::MIN);
        executor.try_submit(jobs.pop().unwrap()).unwrap();
        install(&mut residency, receive(&executor));
    });
    let records = records.lock().unwrap().join("\n");
    assert!(records.contains("verdantor::profiling:host.generation.submit"));
    assert!(records.contains("world_run="));
    assert!(records.contains("verdantor::profiling:world.generation.execute"));
    assert!(records.contains("generation_serial="));
    assert!(records.contains("verdantor::profiling:world.generation.install"));
}
