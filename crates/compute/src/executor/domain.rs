use std::{
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use crossbeam_channel::{Receiver, Sender, TryRecvError, bounded};
use rayon::ThreadPool;

use super::{
    ComputeShutdown,
    state::{Finished, Permit, State, StopOnDrop},
    worker::run_accepted,
};
use crate::{ComputeTask, SubmitRejected, TaskEvent, TaskInput, buffer::ScratchValue};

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
    scratch: Arc<Mutex<Vec<ScratchValue<T::Scratch>>>>,
}

impl<K: Copy + Send + 'static, T: ComputeTask> ComputeExecutor<K, T> {
    /// 将一种私有工作接入共享池，来源与用途由调用方的领域入口校验。
    #[must_use]
    pub fn new(pool: Arc<ThreadPool>, capacity: NonZeroUsize) -> Self {
        let (sender, receiver) = bounded(capacity.get());
        let state = Arc::new(State::new());
        let scratch = Arc::new(Mutex::new(
            (0..capacity.get())
                .map(|_| ScratchValue::new(T::Scratch::default(), Arc::clone(&state)))
                .collect(),
        ));
        Self {
            stop: StopOnDrop::new(Arc::clone(&state)),
            sender,
            receiver,
            pool,
            capacity,
            state,
            scratch,
        }
    }

    /// 非阻塞接纳，原输入在拒绝时完整归还。
    ///
    /// # Errors
    ///
    /// 工作域已失败或排队、执行、未消费回报的总数达到容量时拒绝，不等待消费者。
    pub fn try_submit(&self, input: TaskInput<K, T>) -> Result<(), SubmitRejected<K, T>> {
        #[cfg(feature = "profiling")]
        let source = tracing::Span::current();
        #[cfg(feature = "profiling")]
        let submit = tracing::info_span!(
            target: "verdantor::profiling",
            "compute.submit",
            capacity = self.capacity.get(),
            outcome = tracing::field::Empty,
        );
        #[cfg(feature = "profiling")]
        let _submit = submit.enter();
        if self.is_failed() {
            #[cfg(feature = "profiling")]
            crate::profiling::submit_result(&submit, "rejected_failed", None);
            return Err(SubmitRejected::Failed(input));
        }
        if !self.state.try_acquire(self.capacity) {
            #[cfg(feature = "profiling")]
            crate::profiling::submit_result(&submit, "rejected_full", None);
            return Err(SubmitRejected::Full(input));
        }
        #[cfg(feature = "profiling")]
        let context = crate::profiling::Context::task::<T>(source);
        #[cfg(feature = "profiling")]
        crate::profiling::submit_result(&submit, "accepted", context.id());
        let permit = Permit::new(Arc::clone(&self.state));
        let state = Arc::clone(&self.state);
        let scratch = Arc::clone(&self.scratch);
        let sender = self.sender.clone();
        self.pool.spawn(move || {
            run_accepted(
                input,
                scratch,
                &state,
                &sender,
                permit,
                #[cfg(feature = "profiling")]
                context,
            );
        });
        Ok(())
    }

    /// 取走一次回报并归还本层接纳容量，不代表领域结果已经发布。
    ///
    /// # Errors
    ///
    /// 没有消息时返回 Empty，所有发送端退出并排空后返回 Disconnected。
    pub fn try_receive(&self) -> Result<TaskEvent<K, T::Output>, TryRecvError> {
        let finished = self.receiver.try_recv()?;
        Ok(finished.into_event(
            #[cfg(feature = "profiling")]
            "try_receive",
        ))
    }

    /// 请求停止并移交任务域，不在调用线程等待。
    pub fn shutdown(self) -> ComputeShutdown<K, T::Output> {
        #[cfg(feature = "profiling")]
        let context = crate::profiling::Context::shutdown();
        #[cfg(feature = "profiling")]
        let request = tracing::info_span!(
            target: "verdantor::profiling",
            parent: &context.span,
            "compute.shutdown_request",
            shutdown_span_id = context.id(),
            pending = self.accepted(),
        );
        #[cfg(feature = "profiling")]
        let _request = request.enter();
        let Self {
            stop,
            sender,
            receiver,
            pool,
            state,
            ..
        } = self;
        drop(stop);
        drop(sender);
        ComputeShutdown::new(
            pool,
            receiver,
            state,
            #[cfg(feature = "profiling")]
            Box::new(context),
        )
    }

    /// 已接纳但尚未消费回报的任务数。
    #[must_use]
    pub fn accepted(&self) -> usize {
        self.state.accepted()
    }

    /// 此刻已进入回报队列、尚待消费的数量，用于区分计算与交付积压。
    #[must_use]
    pub fn queued_results(&self) -> usize {
        self.receiver.len()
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
        self.state.is_failed()
    }
}
