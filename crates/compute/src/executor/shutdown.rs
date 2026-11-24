use std::{fmt, sync::Arc};

use crossbeam_channel::Receiver;
use rayon::ThreadPool;

use super::state::{Finished, State};
use crate::TaskEvent;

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
    pub(super) fn new(
        pool: Arc<ThreadPool>,
        receiver: Receiver<Finished<K, O>>,
        state: Arc<State>,
        #[cfg(feature = "profiling")] context: Box<crate::profiling::Context>,
    ) -> Self {
        Self {
            pool,
            receiver,
            state,
            #[cfg(feature = "profiling")]
            context,
        }
    }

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
            pending = self.state.accepted(),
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
            tracing::event!(
                name: "compute.cleanup_report",
                target: "verdantor::profiling",
                tracing::Level::INFO,
                shutdown_span_id = self.context.id(),
                fault = %message,
                "compute.cleanup_report"
            );
            events.push(TaskEvent::Failed { key: None, message });
        }
        #[cfg(feature = "profiling")]
        crate::profiling::shutdown_result(&drain, "drained", self.context.id(), events.len());
        Ok(events)
    }
}
