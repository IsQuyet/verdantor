//! 共用执行器的容量、类型隔离、故障、私有资源释放和池外关闭。

use std::{
    num::NonZeroUsize,
    sync::{Arc, Condvar, Mutex, PoisonError, mpsc},
    thread::{self, ThreadId},
    time::{Duration, Instant},
};

use compute::{ComputeExecutor, ComputeTask, SubmitError, TaskEvent, TaskInput};
use crossbeam_channel::TryRecvError;

use super::support::{isolated, pool};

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
            assert!(!timeout.timed_out() || *open, "计算门闩未及时释放");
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
struct Job {
    id: u64,
    started: Option<mpsc::Sender<()>>,
    gate: Option<Arc<Gate>>,
    panic: bool,
}

#[derive(Debug)]
struct Output {
    id: u64,
    capacity: usize,
    thread: ThreadId,
    cancelled: bool,
}

impl ComputeTask for Job {
    type Scratch = Vec<u8>;
    type Output = Output;
    fn execute(self, scratch: &mut Vec<u8>) -> Output {
        if let Some(started) = &self.started {
            let _ = started.send(());
        }
        if let Some(gate) = &self.gate {
            gate.wait();
        }
        assert!(!self.panic, "通用计算故障注入");
        let capacity = scratch.capacity();
        scratch.resize(64, 1);
        Output {
            id: self.id,
            capacity,
            thread: thread::current().id(),
            cancelled: false,
        }
    }
    fn cancel(self) -> Output {
        Output {
            id: self.id,
            capacity: 0,
            thread: thread::current().id(),
            cancelled: true,
        }
    }
}

fn job(id: u64) -> Job {
    Job {
        id,
        started: None,
        gate: None,
        panic: false,
    }
}

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn receive<K: Copy + Send + 'static, T: ComputeTask>(
    executor: &ComputeExecutor<K, T>,
) -> TaskEvent<K, T::Output> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match executor.try_receive() {
            Ok(event) => return event,
            Err(TryRecvError::Empty) if Instant::now() < deadline => thread::yield_now(),
            _ => panic!("任务回报未及时到达"),
        }
    }
}

// 执行与未消费回报都占容量且拒绝时保留标签和原输入。
#[test]
fn execution_and_unconsumed_results_hold_capacity_and_rejection_preserves_input() {
    let gate = Arc::new(Gate::default());
    let release = Release(Arc::clone(&gate));
    let (started, receiver) = mpsc::channel();
    let executor = ComputeExecutor::new(pool(1), count(1));
    executor
        .try_submit(TaskInput::new(
            11,
            Job {
                started: Some(started),
                gate: Some(gate),
                ..job(1)
            },
        ))
        .unwrap();
    receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    let rejected = executor.try_submit(TaskInput::new(22, job(2))).unwrap_err();
    assert!(matches!(rejected, SubmitError::Full(_)));
    let input = rejected.into_input();
    assert_eq!(input.key(), 22);
    assert_eq!(input.into_task().id, 2);
    assert_eq!(executor.accepted(), 1);
    drop(release);
    assert_eq!(executor.remaining(), 0);
    let TaskEvent::Completed { key, output } = receive(&executor) else {
        panic!("正常计算");
    };
    assert_eq!(key, 11);
    assert_eq!(output.id, 1);
    assert!(!output.cancelled);
    assert_ne!(output.thread, thread::current().id());
    assert_eq!(executor.accepted(), 0);
    executor.try_submit(TaskInput::new(33, job(3))).unwrap();
    let TaskEvent::Completed { output, .. } = receive(&executor) else {
        panic!("缓冲复用");
    };
    assert!(output.capacity >= 64);
}

#[derive(Debug)]
struct Counter;

impl ComputeTask for Counter {
    type Scratch = usize;
    type Output = (usize, ThreadId);
    fn execute(self, scratch: &mut usize) -> Self::Output {
        *scratch += 1;
        (*scratch, thread::current().id())
    }
    fn cancel(self) -> Self::Output {
        (0, thread::current().id())
    }
}

// 不同工作类型复用同一线程预算但不混用缓冲或回报容量。
#[test]
fn task_types_share_threads_without_sharing_scratch_or_result_capacity() {
    let shared = pool(1);
    let first = ComputeExecutor::new(Arc::clone(&shared), count(1));
    let second = ComputeExecutor::new(shared, count(1));
    for expected in 1..=2 {
        first.try_submit(TaskInput::new(1, job(1))).unwrap();
        second
            .try_submit(TaskInput::new("counter", Counter))
            .unwrap();
        let TaskEvent::Completed { output: left, .. } = receive(&first) else {
            panic!("数组任务");
        };
        let TaskEvent::Completed { key, output: right } = receive(&second) else {
            panic!("计数任务");
        };
        assert_eq!(key, "counter");
        assert_eq!(right.0, expected);
        assert_eq!(left.thread, right.1);
    }
}

// 计算故障保留原标签并让排队任务取消且拒绝后续接纳。
#[test]
fn task_failure_preserves_keys_cancels_queued_work_and_rejects_new_input() {
    let gate = Arc::new(Gate::default());
    let release = Release(Arc::clone(&gate));
    let (started, receiver) = mpsc::channel();
    let executor = ComputeExecutor::new(pool(1), count(2));
    executor
        .try_submit(TaskInput::new(
            10,
            Job {
                started: Some(started),
                gate: Some(gate),
                panic: true,
                ..job(1)
            },
        ))
        .unwrap();
    receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    executor.try_submit(TaskInput::new(20, job(2))).unwrap();
    drop(release);
    let mut failed = false;
    let mut cancelled = false;
    for _ in 0..2 {
        match receive(&executor) {
            TaskEvent::Failed { key, message } => {
                assert_eq!(key, Some(10));
                assert!(message.contains("通用计算故障注入"));
                failed = true;
            }
            TaskEvent::Completed { key, output } => {
                assert_eq!(key, 20);
                assert!(output.cancelled);
                cancelled = true;
            }
        }
    }
    assert!(failed && cancelled);
    assert!(executor.is_failed());
    assert_eq!(executor.accepted(), 0);
    assert_eq!(executor.remaining(), 0);
    assert!(matches!(
        executor.try_submit(TaskInput::new(30, job(3))),
        Err(SubmitError::Failed(_))
    ));
}

// 池内关闭退还凭证并在池外交回取消结果。
#[test]
fn shutdown_inside_the_pool_returns_a_receipt_for_waiting_outside() {
    let shared = pool(1);
    let worker_pool = Arc::clone(&shared);
    let (sender, receiver) = mpsc::channel();
    shared.spawn(move || {
        let executor = ComputeExecutor::new(worker_pool, count(1));
        executor.try_submit(TaskInput::new(1, job(1))).unwrap();
        let Err(shutdown) = executor.shutdown().wait() else {
            panic!("池内不能等待自身");
        };
        sender.send(shutdown).unwrap();
    });
    let events = receiver
        .recv_timeout(Duration::from_secs(5))
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(events.len(), 1);
    assert!(matches!(&events[0], TaskEvent::Completed { key: 1, output } if output.cancelled));
}

struct DropFault;

impl Default for DropFault {
    fn default() -> Self {
        Self
    }
}

impl Drop for DropFault {
    fn drop(&mut self) {
        panic!("私有工作缓冲释放故障");
    }
}

struct CleanupJob {
    gate: Arc<Gate>,
    started: mpsc::Sender<()>,
}

impl ComputeTask for CleanupJob {
    type Scratch = DropFault;
    type Output = ();
    fn execute(self, _scratch: &mut DropFault) {
        self.started.send(()).unwrap();
        self.gate.wait();
    }
    fn cancel(self) {}
}

// 关闭后私有缓冲的最后引用在捕获边界内释放。
#[test]
fn shutdown_releases_the_last_scratch_reference_inside_the_panic_boundary() {
    if isolated(
        std::any::type_name_of_val(
            &shutdown_releases_the_last_scratch_reference_inside_the_panic_boundary,
        ),
        "VERDANTOR_COMPUTE_CLEANUP_CHILD",
    ) {
        return;
    }
    let shared = pool(1);
    let gate = Arc::new(Gate::default());
    let release = Release(Arc::clone(&gate));
    let (started, receiver) = mpsc::channel();
    let executor = ComputeExecutor::new(Arc::clone(&shared), count(1));
    assert!(
        executor
            .try_submit(TaskInput::new(7, CleanupJob { gate, started }))
            .is_ok()
    );
    receiver.recv_timeout(Duration::from_secs(5)).unwrap();
    let shutdown = executor.shutdown();
    drop(release);
    let events = shutdown.wait().unwrap();
    assert!(events.iter().any(|event| matches!(event, TaskEvent::Failed { key: None, message } if message.contains("私有工作缓冲释放故障"))));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, TaskEvent::Completed { key: 7, .. }))
    );
    let next = ComputeExecutor::new(shared, count(1));
    next.try_submit(TaskInput::new(8, job(8))).unwrap();
    assert!(matches!(
        receive(&next),
        TaskEvent::Completed { key: 8, .. }
    ));
}
