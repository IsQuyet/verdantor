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

use crate::{ComputeTask, SubmitError, TaskEvent, TaskInput, buffer::ScratchValue, panic_message};

pub(crate) struct State {
    accepted: AtomicUsize,
    failed: AtomicBool,
    stopping: AtomicBool,
    cleanup: Mutex<Option<String>>,
}

impl State {
    pub(crate) fn cleanup_failed(&self, message: String) {
        #[cfg(feature = "profiling")]
        tracing::event!(name: "compute.cleanup_failed", target: "verdantor::profiling", tracing::Level::INFO, fault = %message, "compute.cleanup_failed");
        self.failed.store(true, Ordering::Release);
        // 这里只保存首个诊断，不从中毒的工作缓冲恢复运行。
        let mut cleanup = self
            .cleanup
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cleanup.is_none() {
            *cleanup = Some(message);
        }
    }

    fn take_cleanup(&self) -> Option<String> {
        self.cleanup
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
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
    #[cfg(feature = "profiling")]
    report: crate::profiling::Report,
}

impl<K, O> Finished<K, O> {
    fn into_event(self, #[cfg(feature = "profiling")] consumer: &'static str) -> TaskEvent<K, O> {
        #[cfg(feature = "profiling")]
        let report_wait_ms = self.report.enqueued_at.elapsed().as_secs_f64() * 1_000.0;
        #[cfg(feature = "profiling")]
        let _dispatcher = tracing::dispatcher::set_default(&self.report.context.dispatcher);
        // 重新进入来源 span，让只读取当前 zone 字段的后端也能看到调用方业务信息。
        #[cfg(feature = "profiling")]
        let _source = self.report.context.source.enter();
        #[cfg(feature = "profiling")]
        let report_outcome = match &self.event {
            TaskEvent::Completed { .. } => "completed",
            TaskEvent::Failed { .. } => "fault",
        };
        #[cfg(feature = "profiling")]
        let receive = tracing::info_span!(
            target: "verdantor::profiling",
            parent: &self.report.context.span,
            "compute.receive",
            task_span_id = self.report.context.id(),
            consumer,
            report_wait_ms,
            report_outcome,
        );
        #[cfg(feature = "profiling")]
        let _receive = receive.enter();
        drop(self.permit);
        #[cfg(feature = "profiling")]
        tracing::event!(
            name: "compute.report_consumed",
            target: "verdantor::profiling",
            tracing::Level::INFO,
            task_span_id = self.report.context.id(),
            consumer,
            report_wait_ms,
            report_outcome,
            "compute.report_consumed",
        );
        self.event
    }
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
    scratch: Arc<Mutex<Vec<ScratchValue<T::Scratch>>>>,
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
            cleanup: Mutex::new(None),
        });
        let scratch = Arc::new(Mutex::new(
            (0..capacity.get())
                .map(|_| ScratchValue::new(T::Scratch::default(), Arc::clone(&state)))
                .collect(),
        ));
        Self {
            stop: StopOnDrop(Arc::clone(&state)),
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
    pub fn try_submit(&self, input: TaskInput<K, T>) -> Result<(), SubmitError<K, T>> {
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
            #[cfg(feature = "profiling")]
            crate::profiling::submit_result(&submit, "rejected_full", None);
            return Err(SubmitError::Full(input));
        }
        #[cfg(feature = "profiling")]
        let context = crate::profiling::Context::task::<T>(source);
        #[cfg(feature = "profiling")]
        crate::profiling::submit_result(&submit, "accepted", context.id());
        let permit = Permit(Arc::clone(&self.state));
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
        ComputeShutdown {
            pool,
            receiver,
            state,
            #[cfg(feature = "profiling")]
            context: Box::new(context),
        }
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

fn run_accepted<K, T: ComputeTask>(
    input: TaskInput<K, T>,
    scratch: Arc<Mutex<Vec<ScratchValue<T::Scratch>>>>,
    state: &State,
    sender: &Sender<Finished<K, T::Output>>,
    permit: Permit,
    #[cfg(feature = "profiling")] context: crate::profiling::Context,
) {
    #[cfg(feature = "profiling")]
    let queue_wait_ms = context.started_at.elapsed().as_secs_f64() * 1_000.0;
    #[cfg(feature = "profiling")]
    let _dispatcher = tracing::dispatcher::set_default(&context.dispatcher);
    #[cfg(feature = "profiling")]
    let source = context.source.clone();
    #[cfg(feature = "profiling")]
    let _source = source.enter();
    #[cfg(feature = "profiling")]
    let task_span_id = context.id();
    #[cfg(feature = "profiling")]
    let worker = tracing::info_span!(
        target: "verdantor::profiling",
        parent: &context.span,
        "compute.worker",
        task_span_id,
        queue_wait_ms,
        outcome = tracing::field::Empty,
        fault = tracing::field::Empty,
    );
    #[cfg(feature = "profiling")]
    let _worker = worker.enter();
    let TaskInput { key, task } = input;
    // 回调先在借用缓冲的内层边界结束展开；缓冲所有者和缓存 Arc 留在该边界外。
    let output = catch_unwind(AssertUnwindSafe(|| {
        run_task(
            task,
            &scratch,
            state,
            #[cfg(feature = "profiling")]
            &context,
        )
    }));
    let output = output.unwrap_or_else(|payload| Err(panic_message(payload)));
    if output.is_err() {
        state.failed.store(true, Ordering::Release);
    }
    #[cfg(feature = "profiling")]
    {
        let outcome = if output.is_ok() { "completed" } else { "fault" };
        worker.record("outcome", outcome);
        if let Err(message) = &output {
            worker.record("fault", message.as_str());
        }
        tracing::event!(
            name: "compute.worker_result",
            target: "verdantor::profiling",
            tracing::Level::INFO,
            task_span_id,
            outcome,
            fault = output.as_ref().err().map(String::as_str),
            "compute.worker_result",
        );
    }
    drop(scratch);
    let event = match output {
        Ok(output) => TaskEvent::Completed { key, output },
        Err(message) => TaskEvent::Failed {
            key: Some(key),
            message,
        },
    };
    // 所有在途回报都持有 permit，队列有足够空间容纳全部已接纳结果。
    let delivered = sender.send(Finished {
        event,
        permit,
        #[cfg(feature = "profiling")]
        report: crate::profiling::Report::new(context),
    });
    #[cfg(feature = "profiling")]
    tracing::event!(
        name: "compute.report_enqueue",
        target: "verdantor::profiling",
        tracing::Level::INFO,
        task_span_id,
        outcome = if delivered.is_ok() { "enqueued" } else { "receiver_dropped" },
        "compute.report_enqueue",
    );
    // 发送端丢失时，沿既有路径释放回报及其 permit。
    drop(delivered);
}

fn run_task<T: ComputeTask>(
    task: T,
    scratch: &Mutex<Vec<ScratchValue<T::Scratch>>>,
    state: &State,
    #[cfg(feature = "profiling")] context: &crate::profiling::Context,
) -> Result<T::Output, String> {
    if state.failed.load(Ordering::Acquire) || state.stopping.load(Ordering::Acquire) {
        #[cfg(feature = "profiling")]
        let cancel = tracing::info_span!(
            target: "verdantor::profiling",
            "compute.cancel",
            task_span_id = context.id(),
            reason = if state.failed.load(Ordering::Acquire) { "domain_failed" } else { "stopping" },
            callback_outcome = tracing::field::Empty,
        );
        #[cfg(feature = "profiling")]
        let _cancel = cancel.enter();
        let output = catch_unwind(AssertUnwindSafe(|| task.cancel())).map_err(panic_message);
        #[cfg(feature = "profiling")]
        context.callback_result(&cancel, "cancel", output.is_ok());
        return output;
    }
    let mut buffer = scratch
        .lock()
        .map_err(|_| "工作缓冲池锁中毒")?
        .pop()
        .ok_or("工作缓冲与接纳容量不一致")?;
    let value = buffer.get_mut().ok_or("工作缓冲已释放")?;
    // 这里只借用缓冲，execute 的展开结束前不会触发它的析构。
    let output = {
        #[cfg(feature = "profiling")]
        let execute = tracing::info_span!(
            target: "verdantor::profiling",
            "compute.execute",
            task_span_id = context.id(),
            callback_outcome = tracing::field::Empty,
        );
        #[cfg(feature = "profiling")]
        let _execute = execute.enter();
        let output = catch_unwind(AssertUnwindSafe(|| task.execute(value)));
        #[cfg(feature = "profiling")]
        context.callback_result(&execute, "execute", output.is_ok());
        output
    };
    match output {
        Ok(output) => {
            if let Err(buffer) = recycle(scratch, buffer) {
                state.failed.store(true, Ordering::Release);
                return Err(with_cleanup(
                    "工作缓冲归还失败".to_owned(),
                    buffer.discard(),
                ));
            }
            Ok(output)
        }
        Err(payload) => {
            state.failed.store(true, Ordering::Release);
            Err(with_cleanup(panic_message(payload), buffer.discard()))
        }
    }
}

// 锁结果先在这里销毁，调用方才析构未归还的用户缓冲。
fn recycle<S>(
    pool: &Mutex<Vec<ScratchValue<S>>>,
    buffer: ScratchValue<S>,
) -> Result<(), ScratchValue<S>> {
    if let Ok(mut available) = pool.lock() {
        available.push(buffer);
        Ok(())
    } else {
        Err(buffer)
    }
}

fn with_cleanup(primary: String, cleanup: Option<String>) -> String {
    match cleanup {
        Some(message) => format!("{primary}，随后工作缓冲清理也失败：{message}"),
        None => primary,
    }
}

/// 已经停止接纳的计算域，凭证可从工作线程移交到池外等待。
#[must_use = "需要有序退出时应在共享计算池外等待并处理全部回报"]
pub struct ComputeShutdown<K, O> {
    pool: Arc<ThreadPool>,
    receiver: Receiver<Finished<K, O>>,
    state: Arc<State>,
    #[cfg(feature = "profiling")]
    context: Box<crate::profiling::Context>,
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
    /// 缓存缓冲的清理若失败，最后附加一条没有任务键的故障诊断，不占任务回报队列。
    ///
    /// # Errors
    ///
    /// 本共享池工作线程调用时退还原凭证，不等待自身所在池的排队工作。
    pub fn wait(self) -> Result<Vec<TaskEvent<K, O>>, Self> {
        #[cfg(feature = "profiling")]
        let _dispatcher = tracing::dispatcher::set_default(&self.context.dispatcher);
        #[cfg(feature = "profiling")]
        let drain = tracing::info_span!(
            target: "verdantor::profiling",
            parent: &self.context.span,
            "compute.shutdown_drain",
            shutdown_span_id = self.context.id(),
            since_request_ms = self.context.started_at.elapsed().as_secs_f64() * 1_000.0,
            pending = self.state.accepted.load(Ordering::Acquire),
            outcome = tracing::field::Empty,
            reports = tracing::field::Empty,
        );
        #[cfg(feature = "profiling")]
        let _drain = drain.enter();
        if self.pool.current_thread_index().is_some() {
            #[cfg(feature = "profiling")]
            crate::profiling::shutdown_result(&drain, "rejected_pool_thread", self.context.id(), 0);
            return Err(self);
        }
        let mut events: Vec<_> = self
            .receiver
            .into_iter()
            .map(|finished| {
                finished.into_event(
                    #[cfg(feature = "profiling")]
                    "shutdown_drain",
                )
            })
            .collect();
        if let Some(message) = self.state.take_cleanup() {
            #[cfg(feature = "profiling")]
            tracing::event!(name: "compute.cleanup_report", target: "verdantor::profiling", tracing::Level::INFO, shutdown_span_id = self.context.id(), fault = %message, "compute.cleanup_report");
            events.push(TaskEvent::Failed { key: None, message });
        }
        #[cfg(feature = "profiling")]
        crate::profiling::shutdown_result(&drain, "drained", self.context.id(), events.len());
        Ok(events)
    }
}
