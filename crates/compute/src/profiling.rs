use std::time::Instant;

use tracing::{Dispatch, Span};

/// 只携带诊断关联和提交时的 subscriber；进入凭证始终留在实际运行线程。
pub(crate) struct Context {
    pub(crate) dispatcher: Dispatch,
    pub(crate) span: Span,
    pub(crate) source: Span,
    pub(crate) started_at: Instant,
}

impl Context {
    pub(crate) fn task<T>(source: Span) -> Self {
        let started_at = Instant::now();
        Self {
            dispatcher: tracing::dispatcher::get_default(Clone::clone),
            // 这个未进入的 span 只维持关联，生命周期不表示排队或执行时长。
            span: tracing::info_span!(
                target: "verdantor::profiling",
                "compute.task",
                task_type = std::any::type_name::<T>(),
            ),
            source,
            started_at,
        }
    }

    pub(crate) fn shutdown() -> Self {
        let started_at = Instant::now();
        Self {
            dispatcher: tracing::dispatcher::get_default(Clone::clone),
            source: Span::current(),
            span: tracing::info_span!(target: "verdantor::profiling", "compute.shutdown"),
            started_at,
        }
    }

    pub(crate) fn id(&self) -> Option<u64> {
        self.span.id().map(|id| id.into_u64())
    }

    pub(crate) fn callback_result(&self, span: &Span, phase: &'static str, returned: bool) {
        let callback_outcome = if returned { "returned" } else { "panicked" };
        span.record("callback_outcome", callback_outcome);
        tracing::event!(
            name: "compute.callback_result",
            target: "verdantor::profiling",
            tracing::Level::INFO,
            task_span_id = self.id(),
            phase,
            callback_outcome,
            "compute.callback_result",
        );
    }
}

pub(crate) fn submit_result(span: &Span, outcome: &'static str, task_span_id: Option<u64>) {
    span.record("outcome", outcome);
    tracing::event!(
        name: "compute.submit_result",
        target: "verdantor::profiling",
        tracing::Level::INFO,
        task_span_id,
        outcome,
        "compute.submit_result",
    );
}

pub(crate) fn shutdown_result(
    span: &Span,
    outcome: &'static str,
    shutdown_span_id: Option<u64>,
    reports: usize,
) {
    span.record("outcome", outcome);
    span.record("reports", reports);
    tracing::event!(
        name: "compute.shutdown_result",
        target: "verdantor::profiling",
        tracing::Level::INFO,
        shutdown_span_id,
        outcome,
        reports,
        "compute.shutdown_result",
    );
}

pub(crate) struct Report {
    pub(crate) context: Context,
    // 回报已构造完成，紧邻有界队列 send；permit 保证此发送无需等待容量。
    pub(crate) enqueued_at: Instant,
}

impl Report {
    pub(crate) fn new(context: Context) -> Self {
        Self {
            context,
            enqueued_at: Instant::now(),
        }
    }
}
