use std::{
    fmt,
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use rayon::ThreadPool;

use crate::{ComputeTask, SubmitError, TaskEvent, TaskInput, panic_message};

struct State {
    accepted: AtomicUsize,
    failed: AtomicBool,
    stopping: AtomicBool,
}
struct StopOnDrop(Arc<State>);
impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.stopping.store(true, Ordering::Release);
    }
}
struct Permit(Arc<State>);
impl Drop for Permit {
    fn drop(&mut self) {
        self.0.accepted.fetch_sub(1, Ordering::AcqRel);
    }
}
struct Finished<K, O> {
    event: TaskEvent<K, O>,
    permit: Permit,
}

/// 接入已有共享计算池的有界任务域，不创建另一份线程预算。
///
/// 每个 permit 覆盖排队、执行和未消费回报，工作完成不会提前释放容量。
/// 工作缓冲按本任务类型和接纳容量准备，不在计算时持有缓冲池锁。
/// 直接析构只请求停止，不等待任务或回报；有序退出须显式移交关闭凭证。
pub struct ComputeExecutor<K, T: ComputeTask> {
    // 先公布停止，再释放端点。没有阻塞 Drop 实现。
    stop: StopOnDrop,
    sender: Sender<Finished<K, T::Output>>,
    receiver: Receiver<Finished<K, T::Output>>,
    pool: Arc<ThreadPool>,
    capacity: NonZeroUsize,
    state: Arc<State>,
    scratch: Arc<Mutex<Vec<T::Scratch>>>,
}
impl<K: Copy + Send + 'static, T: ComputeTask> ComputeExecutor<K, T> {
    /// 将一种私有工作接入共享池，来源与用途由调用方的领域入口校验。
    #[must_use]
    pub fn new(pool: Arc<ThreadPool>, capacity: NonZeroUsize) -> Self {
        let (sender, receiver) = bounded(capacity.get());
        let state = Arc::new(State {
            accepted: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
        });
        Self {
            stop: StopOnDrop(Arc::clone(&state)),
            sender,
            receiver,
            pool,
            capacity,
            state,
            scratch: Arc::new(Mutex::new(
                (0..capacity.get()).map(|_| T::Scratch::default()).collect(),
            )),
        }
    }

    /// 非阻塞接纳，原输入在拒绝时完整归还。
    ///
    /// # Errors
    ///
    /// 工作域已失败或排队、执行、未消费回报的总数达到容量时拒绝，不等待消费者。
    pub fn try_submit(&self, input: TaskInput<K, T>) -> Result<(), SubmitError<K, T>> {
        if self.is_failed() {
            return Err(SubmitError::Failed(input));
        }
        if self
            .state
            .accepted
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < self.capacity.get()).then(|| count + 1)
            })
            .is_err()
        {
            return Err(SubmitError::Full(input));
        }
        let permit = Permit(Arc::clone(&self.state));
        let state = Arc::clone(&self.state);
        let scratch = Arc::clone(&self.scratch);
        let sender = self.sender.clone();
        self.pool.spawn(move || {
            let TaskInput { key, task } = input;
            let work_state = Arc::clone(&state);
            // scratch 的最后引用也随 move 闭包在捕获边界内释放，关闭时不会漏掉私有缓冲析构。
            let output = catch_unwind(AssertUnwindSafe(move || -> Result<_, &'static str> {
                if work_state.failed.load(Ordering::Acquire)
                    || work_state.stopping.load(Ordering::Acquire)
                {
                    return Ok(task.cancel());
                }
                let mut buffer = {
                    let mut available = scratch.lock().map_err(|_| "工作缓冲池锁中毒")?;
                    available.pop().ok_or("工作缓冲与接纳容量不一致")?
                };
                let result = task.execute(&mut buffer);
                scratch.lock().map_err(|_| "工作缓冲归还失败")?.push(buffer);
                Ok(result)
            }));
            let event = match output {
                Ok(Ok(output)) => TaskEvent::Completed { key, output },
                Ok(Err(message)) => TaskEvent::Failed {
                    key,
                    message: message.to_owned(),
                },
                Err(payload) => TaskEvent::Failed {
                    key,
                    message: panic_message(payload),
                },
            };
            if matches!(event, TaskEvent::Failed { .. }) {
                state.failed.store(true, Ordering::Release);
            }
            // 所有在途回报都持有 permit，队列有足够空间容纳全部已接纳结果。
            let _ = sender.send(Finished { event, permit });
        });
        Ok(())
    }

    /// 取走一次回报并归还本层接纳容量，不代表领域结果已经发布。
    ///
    /// # Errors
    ///
    /// 没有消息时返回 Empty，所有发送端退出并排空后返回 Disconnected。
    pub fn try_receive(&self) -> Result<TaskEvent<K, T::Output>, TryRecvError> {
        let Finished { event, permit } = self.receiver.try_recv()?;
        drop(permit);
        Ok(event)
    }

    /// 请求停止并移交任务域，不在调用线程等待。
    pub fn shutdown(self) -> ComputeShutdown<K, T::Output> {
        let Self {
            stop,
            sender,
            receiver,
            pool,
            ..
        } = self;
        drop(stop);
        drop(sender);
        ComputeShutdown { pool, receiver }
    }

    /// 已接纳但尚未消费回报的任务数。
    #[must_use]
    pub fn accepted(&self) -> usize {
        self.state.accepted.load(Ordering::Acquire)
    }
    /// 当前可接纳任务数，致命故障后为零。
    #[must_use]
    pub fn remaining(&self) -> usize {
        if self.is_failed() {
            0
        } else {
            self.capacity.get() - self.accepted()
        }
    }
    /// 任务执行、取消或私有缓冲已发生致命故障。
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.state.failed.load(Ordering::Acquire)
    }
}

/// 已经停止接纳的计算域，凭证可从工作线程移交到池外等待。
#[must_use = "需要有序退出时应在共享计算池外等待并处理全部回报"]
pub struct ComputeShutdown<K, O> {
    pool: Arc<ThreadPool>,
    receiver: Receiver<Finished<K, O>>,
}
impl<K, O> fmt::Debug for ComputeShutdown<K, O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ComputeShutdown")
            .field("queued_results", &self.receiver.len())
            .finish_non_exhaustive()
    }
}
impl<K, O> ComputeShutdown<K, O> {
    /// 等待所有工作发送端退出，逐个释放 permit 后交回未消费结果。
    ///
    /// # Errors
    ///
    /// 本共享池工作线程调用时退还原凭证，不等待自身所在池的排队工作。
    pub fn wait(self) -> Result<Vec<TaskEvent<K, O>>, Self> {
        if self.pool.current_thread_index().is_some() {
            return Err(self);
        }
        Ok(self
            .receiver
            .into_iter()
            .map(|Finished { event, permit }| {
                drop(permit);
                event
            })
            .collect())
    }
}
