//! 隔离验证执行、取消、缓冲析构与调用方展开的组合不会 abort 共享计算进程。

use std::{
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use compute::{ComputeExecutor, ComputeTask, TaskEvent, TaskInput};
use crossbeam_channel::TryRecvError;

use super::support::{isolated, pool};

static SCRATCH_DROPS: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct BadScratch;

impl Drop for BadScratch {
    fn drop(&mut self) {
        SCRATCH_DROPS.fetch_add(1, Ordering::SeqCst);
        panic!("缓冲清理阶段故障");
    }
}

struct BadExecution;

impl ComputeTask for BadExecution {
    type Scratch = BadScratch;
    type Output = ();
    fn execute(self, _scratch: &mut BadScratch) {
        panic!("执行阶段故障");
    }
    fn cancel(self) {}
}

struct BadCancel;

impl ComputeTask for BadCancel {
    type Scratch = BadScratch;
    type Output = ();
    fn execute(self, _scratch: &mut BadScratch) {
        panic!("停止后不应执行");
    }
    fn cancel(self) {
        panic!("取消阶段故障");
    }
}

struct CleanupOnly;

impl ComputeTask for CleanupOnly {
    type Scratch = BadScratch;
    type Output = ();
    fn execute(self, _scratch: &mut BadScratch) {}
    fn cancel(self) {}
}

// 执行与私有缓冲清理同时故障也不终止进程。
#[test]
fn execution_and_scratch_cleanup_failures_do_not_abort_the_process() {
    if isolated(
        std::any::type_name_of_val(
            &execution_and_scratch_cleanup_failures_do_not_abort_the_process,
        ),
        "VERDANTOR_COMPUTE_DOUBLE_FAILURE_CHILD",
    ) {
        return;
    }
    let executor = ComputeExecutor::new(pool(1), NonZeroUsize::MIN);
    assert!(executor.try_submit(TaskInput::new(7, BadExecution)).is_ok());
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match executor.try_receive() {
            Ok(TaskEvent::Failed { key, message }) => {
                assert_eq!(key, Some(7));
                assert!(message.contains("执行阶段故障"));
                assert!(message.contains("缓冲清理阶段故障"));
                break;
            }
            Err(TryRecvError::Empty) if Instant::now() < deadline => thread::yield_now(),
            _ => panic!("没有得到双重故障回报"),
        }
    }
    assert!(executor.is_failed());
    assert_eq!(executor.accepted(), 0);
    assert!(executor.shutdown().wait().unwrap().is_empty());
    assert_eq!(SCRATCH_DROPS.load(Ordering::SeqCst), 1);
}

// 多个缓存缓冲清理故障只产生无任务键的任务域诊断。
#[test]
fn cached_scratch_cleanup_failures_produce_only_unkeyed_domain_diagnostics() {
    if isolated(
        std::any::type_name_of_val(
            &cached_scratch_cleanup_failures_produce_only_unkeyed_domain_diagnostics,
        ),
        "VERDANTOR_COMPUTE_CACHE_FAILURE_CHILD",
    ) {
        return;
    }
    let shared = pool(1);
    let executor = ComputeExecutor::<u64, CleanupOnly>::new(
        Arc::clone(&shared),
        NonZeroUsize::new(4).unwrap(),
    );
    let events = executor.shutdown().wait().unwrap();
    assert_eq!(events.len(), 1);
    assert!(
        matches!(&events[0], TaskEvent::Failed { key: None, message } if message.contains("缓冲清理阶段故障"))
    );
    assert_eq!(SCRATCH_DROPS.load(Ordering::SeqCst), 4);
    assert_eq!(shared.install(|| 42), 42);
}

// 取消与多个缓存缓冲清理同时失败仍返回各任务及域诊断。
#[test]
fn cancellation_and_scratch_cleanup_failures_preserve_task_and_domain_reports() {
    if isolated(
        std::any::type_name_of_val(
            &cancellation_and_scratch_cleanup_failures_preserve_task_and_domain_reports,
        ),
        "VERDANTOR_COMPUTE_CANCEL_FAILURE_CHILD",
    ) {
        return;
    }
    let shared = pool(1);
    let (started, ready) = mpsc::channel();
    let (release, released) = mpsc::channel();
    shared.spawn(move || {
        started.send(()).unwrap();
        released.recv_timeout(Duration::from_secs(5)).unwrap();
    });
    ready.recv_timeout(Duration::from_secs(5)).unwrap();
    let executor = ComputeExecutor::new(Arc::clone(&shared), NonZeroUsize::new(2).unwrap());
    for key in [7, 8] {
        assert!(executor.try_submit(TaskInput::new(key, BadCancel)).is_ok());
    }
    let shutdown = executor.shutdown();
    release.send(()).unwrap();
    let events = shutdown.wait().unwrap();
    assert_eq!(events.len(), 3);
    for expected in [7, 8] {
        assert!(events.iter().any(|event| matches!(event, TaskEvent::Failed { key: Some(key), message } if *key == expected && message.contains("取消阶段故障"))));
    }
    assert!(events.iter().any(|event| matches!(event, TaskEvent::Failed { key: None, message } if message.contains("缓冲清理阶段故障"))));
    assert_eq!(SCRATCH_DROPS.load(Ordering::SeqCst), 2);
    assert_eq!(shared.install(|| 42), 42);
}

// 调用方展开时缓存缓冲的多次析构故障也不覆盖原异常。
#[test]
fn scratch_cleanup_failures_during_owner_unwind_preserve_the_original_panic() {
    if isolated(
        std::any::type_name_of_val(
            &scratch_cleanup_failures_during_owner_unwind_preserve_the_original_panic,
        ),
        "VERDANTOR_COMPUTE_OWNER_FAILURE_CHILD",
    ) {
        return;
    }
    let shared = pool(1);
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _executor = ComputeExecutor::<u64, CleanupOnly>::new(
            Arc::clone(&shared),
            NonZeroUsize::new(3).unwrap(),
        );
        panic!("调用方原异常");
    }));
    let payload = result.unwrap_err();
    assert_eq!(compute::panic_message(payload), "调用方原异常");
    assert_eq!(SCRATCH_DROPS.load(Ordering::SeqCst), 3);
    assert_eq!(shared.install(|| 42), 42);
}
