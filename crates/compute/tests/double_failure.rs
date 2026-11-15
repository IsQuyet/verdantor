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
use rayon::ThreadPoolBuilder;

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

fn isolated(name: &str, flag: &str) -> bool {
    if std::env::var_os(flag).is_some() {
        return false;
    }
    let name = name.rsplit("::").next().unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name])
        .env(flag, "1")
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
                "子进程异常退出 {status}：{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return true;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            let output = child.wait_with_output().unwrap();
            panic!(
                "组合故障处理超时：{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        thread::sleep(Duration::from_millis(10));
    }
}
fn pool() -> Arc<rayon::ThreadPool> {
    Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap())
}

#[test]
fn 执行与私有缓冲清理同时故障也不终止进程() {
    if isolated(
        std::any::type_name_of_val(&执行与私有缓冲清理同时故障也不终止进程),
        "VERDANTOR_COMPUTE_DOUBLE_FAILURE_CHILD",
    ) {
        return;
    }
    let executor = ComputeExecutor::new(pool(), NonZeroUsize::MIN);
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

#[test]
fn 多个缓存缓冲清理故障只产生无任务键的任务域诊断() {
    if isolated(
        std::any::type_name_of_val(&多个缓存缓冲清理故障只产生无任务键的任务域诊断),
        "VERDANTOR_COMPUTE_CACHE_FAILURE_CHILD",
    ) {
        return;
    }
    let shared = pool();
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

#[test]
fn 取消与多个缓存缓冲清理同时失败仍返回各任务及域诊断() {
    if isolated(
        std::any::type_name_of_val(&取消与多个缓存缓冲清理同时失败仍返回各任务及域诊断),
        "VERDANTOR_COMPUTE_CANCEL_FAILURE_CHILD",
    ) {
        return;
    }
    let shared = pool();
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

#[test]
fn 调用方展开时缓存缓冲的多次析构故障也不覆盖原异常() {
    if isolated(
        std::any::type_name_of_val(&调用方展开时缓存缓冲的多次析构故障也不覆盖原异常),
        "VERDANTOR_COMPUTE_OWNER_FAILURE_CHILD",
    ) {
        return;
    }
    let shared = pool();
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
