use std::{
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use crate::TaskEvent;

pub(crate) struct State {
    accepted: AtomicUsize,
    failed: AtomicBool,
    stopping: AtomicBool,
    cleanup: Mutex<Option<String>>,
}

impl State {
    pub(super) fn new() -> Self {
        Self {
            accepted: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            cleanup: Mutex::new(None),
        }
    }

    pub(super) fn accepted(&self) -> usize {
        self.accepted.load(Ordering::Acquire)
    }

    pub(super) fn try_acquire(&self, capacity: NonZeroUsize) -> bool {
        self.accepted
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < capacity.get()).then(|| count + 1)
            })
            .is_ok()
    }

    pub(super) fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    pub(super) fn is_stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    pub(super) fn mark_failed(&self) {
        self.failed.store(true, Ordering::Release);
    }

    pub(crate) fn cleanup_failed(&self, message: String) {
        #[cfg(feature = "profiling")]
        tracing::event!(
            name: "compute.cleanup_failed",
            target: "verdantor::profiling",
            tracing::Level::INFO,
            fault = %message,
            "compute.cleanup_failed"
        );
        self.failed.store(true, Ordering::Release);
        // 这里只保存首个诊断，不从中毒的工作缓冲恢复运行。
        let mut cleanup = self.cleanup.lock().unwrap_or_else(PoisonError::into_inner);
        if cleanup.is_none() {
            *cleanup = Some(message);
        }
    }

    pub(super) fn take_cleanup(&self) -> Option<String> {
        self.cleanup
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

pub(super) struct StopOnDrop(Arc<State>);

impl StopOnDrop {
    pub(super) fn new(state: Arc<State>) -> Self {
        Self(state)
    }
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.stopping.store(true, Ordering::Release);
    }
}

pub(super) struct Permit(Arc<State>);

impl Permit {
    pub(super) fn new(state: Arc<State>) -> Self {
        Self(state)
    }
}

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.accepted.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) struct Finished<K, O> {
    event: TaskEvent<K, O>,
    permit: Permit,
    #[cfg(feature = "profiling")]
    report: crate::profiling::Report,
}

impl<K, O> Finished<K, O> {
    pub(super) fn new(
        event: TaskEvent<K, O>,
        permit: Permit,
        #[cfg(feature = "profiling")] report: crate::profiling::Report,
    ) -> Self {
        Self {
            event,
            permit,
            #[cfg(feature = "profiling")]
            report,
        }
    }

    pub(super) fn into_event(
        self,
        #[cfg(feature = "profiling")] consumer: &'static str,
    ) -> TaskEvent<K, O> {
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
