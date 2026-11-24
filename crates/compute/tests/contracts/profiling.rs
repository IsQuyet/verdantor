//! 用局部 subscriber 验证跨线程关联、等待、回调结果与关闭回报。

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    num::NonZeroUsize,
    sync::{Arc, Mutex, mpsc},
    thread::{self, ThreadId},
    time::{Duration, Instant},
};

use compute::{ComputeExecutor, ComputeTask, SubmitError, TaskEvent, TaskInput};
use tracing::{Dispatch, Event, Id, Subscriber, field::Visit, span};
use tracing_subscriber::{Layer, Registry, layer::Context, prelude::*, registry::LookupSpan};

use super::support::{COMPLETION_TIMEOUT as TIMEOUT, pool, receive};
const TARGET: &str = "verdantor::profiling";

#[derive(Default)]
struct Fields(BTreeMap<String, String>);

impl Visit for Fields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }
}

struct RecordedSpan {
    name: &'static str,
    target: &'static str,
    parent: Option<u64>,
    fields: Fields,
}

struct RecordedEvent {
    name: &'static str,
    parent: Option<u64>,
    fields: Fields,
}

#[derive(Default)]
struct Records {
    spans: BTreeMap<u64, RecordedSpan>,
    events: Vec<RecordedEvent>,
    entries: Vec<(u64, ThreadId, bool)>,
}

impl Records {
    fn named(&self, name: &str) -> Vec<&RecordedSpan> {
        self.spans
            .values()
            .filter(|span| span.name == name)
            .collect()
    }

    fn one(&self, name: &str) -> &RecordedSpan {
        let spans = self.named(name);
        assert_eq!(spans.len(), 1, "{name} 的记录数");
        spans[0]
    }

    fn assert_thread_local_zones(&self) {
        let mut stacks: HashMap<ThreadId, Vec<u64>> = HashMap::new();
        for &(id, thread, entered) in &self.entries {
            let stack = stacks.entry(thread).or_default();
            if entered {
                stack.push(id);
            } else {
                assert_eq!(stack.pop(), Some(id), "区间必须在原线程按嵌套顺序退出");
            }
        }
        assert!(stacks.values().all(Vec::is_empty));
        for &(id, _, _) in &self.entries {
            assert!(!matches!(
                self.spans[&id].name,
                "compute.task" | "compute.shutdown"
            ));
        }
        assert!(
            self.spans
                .values()
                .all(|span| { !span.name.starts_with("compute.") || span.target == TARGET })
        );
        for event in &self.events {
            assert_eq!(event.fields.0["message"], event.name);
            if let Some(id) = event.fields.0.get("task_span_id") {
                assert_eq!(self.spans[&id.parse::<u64>().unwrap()].name, "compute.task");
            }
            let field = match event.name {
                "compute.callback_result" => Some("callback_outcome"),
                "compute.submit_result" | "compute.worker_result" | "compute.shutdown_result" => {
                    Some("outcome")
                }
                _ => None,
            };
            if let Some(field) = field {
                assert_eq!(
                    event.fields.0[field],
                    self.spans[&event.parent.unwrap()].fields.0[field]
                );
            }
        }
    }
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Records>>);

impl Capture {
    fn dispatch(&self) -> Dispatch {
        Dispatch::new(Registry::default().with(self.clone()))
    }

    #[track_caller]
    fn wait_for_enqueues(&self, count: usize) {
        let started = Instant::now();
        loop {
            let actual = self
                .0
                .lock()
                .unwrap()
                .events
                .iter()
                .filter(|event| event.name == "compute.report_enqueue")
                .count();
            if actual >= count {
                return;
            }
            assert!(
                started.elapsed() < TIMEOUT,
                "回报入队事件护栏超限：site={} elapsed={:?} expected={count} actual={actual} events={:?}",
                std::panic::Location::caller(),
                started.elapsed(),
                self.0
                    .lock()
                    .unwrap()
                    .events
                    .iter()
                    .map(|event| event.name)
                    .collect::<Vec<_>>(),
            );
            thread::yield_now();
        }
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Capture {
    fn on_new_span(&self, attrs: &span::Attributes<'_>, id: &Id, context: Context<'_, S>) {
        let parent = context
            .span(id)
            .unwrap()
            .parent()
            .map(|span| span.id().into_u64());
        let mut fields = Fields::default();
        attrs.record(&mut fields);
        self.0.lock().unwrap().spans.insert(
            id.into_u64(),
            RecordedSpan {
                name: attrs.metadata().name(),
                target: attrs.metadata().target(),
                parent,
                fields,
            },
        );
    }

    fn on_record(&self, id: &Id, values: &span::Record<'_>, _context: Context<'_, S>) {
        values.record(
            &mut self
                .0
                .lock()
                .unwrap()
                .spans
                .get_mut(&id.into_u64())
                .unwrap()
                .fields,
        );
    }

    fn on_event(&self, event: &Event<'_>, context: Context<'_, S>) {
        assert_eq!(event.metadata().target(), TARGET);
        let mut fields = Fields::default();
        event.record(&mut fields);
        let parent = context.event_span(event).map(|span| span.id().into_u64());
        self.0.lock().unwrap().events.push(RecordedEvent {
            name: event.metadata().name(),
            parent,
            fields,
        });
    }

    fn on_enter(&self, id: &Id, _context: Context<'_, S>) {
        self.0
            .lock()
            .unwrap()
            .entries
            .push((id.into_u64(), thread::current().id(), true));
    }

    fn on_exit(&self, id: &Id, _context: Context<'_, S>) {
        self.0
            .lock()
            .unwrap()
            .entries
            .push((id.into_u64(), thread::current().id(), false));
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Job {
    Normal,
    BusinessFailure,
    ExecutePanic,
    CancelPanic,
}

impl ComputeTask for Job {
    type Scratch = ();
    type Output = Result<(), &'static str>;

    fn execute(self, (): &mut ()) -> Self::Output {
        tracing::event!(name: "compute.test_callback", target: "verdantor::profiling", tracing::Level::INFO, "compute.test_callback");
        assert!(self != Self::ExecutePanic, "执行故障");
        if self == Self::BusinessFailure {
            Err("业务失败")
        } else {
            Ok(())
        }
    }

    fn cancel(self) -> Self::Output {
        assert!(self != Self::CancelPanic, "取消故障");
        Err("已取消")
    }
}

fn block_worker(pool: &rayon::ThreadPool) -> mpsc::Sender<()> {
    let (ready, started) = mpsc::channel();
    let (release, wait) = mpsc::channel();
    pool.spawn(move || {
        ready.send(()).unwrap();
        wait.recv_timeout(TIMEOUT).unwrap();
    });
    started.recv_timeout(TIMEOUT).unwrap();
    release
}

// 提交方的局部 subscriber、业务父级和诊断关联在 worker 与消费端持续有效。
#[test]
fn scoped_context_propagates_and_waits_measure_monotonic_boundaries() {
    #[derive(Clone, Copy)]
    struct Key;

    let capture = Capture::default();
    let dispatch = capture.dispatch();
    let shared = pool(1);
    let release = block_worker(&shared);
    let executor = ComputeExecutor::new(shared, NonZeroUsize::MIN);
    let caller = thread::current().id();
    tracing::dispatcher::with_default(&dispatch, || {
        let source = tracing::info_span!("source", owner = "owner-17");
        let _source = source.enter();
        assert!(
            executor
                .try_submit(TaskInput::new(Key, Job::BusinessFailure))
                .is_ok()
        );
    });
    // 门闩和入队事件确定阶段；休眠只为真实等待度量建立已知下界。
    thread::sleep(Duration::from_millis(10));
    release.send(()).unwrap();
    capture.wait_for_enqueues(1);
    thread::sleep(Duration::from_millis(10));
    assert!(matches!(
        receive(&executor),
        TaskEvent::Completed {
            output: Err("业务失败"),
            ..
        }
    ));
    assert_eq!(executor.accepted(), 0);
    assert!(executor.shutdown().wait().unwrap().is_empty());

    let records = capture.0.lock().unwrap();
    let submit = records.one("compute.submit");
    assert_eq!(submit.fields.0["outcome"], "accepted");
    let source = &records.spans[&submit.parent.unwrap()];
    assert_eq!(source.fields.0["owner"], "owner-17");
    let worker = records.one("compute.worker");
    let task_id = worker.parent.unwrap();
    assert_eq!(worker.fields.0["task_span_id"], task_id.to_string());
    assert_eq!(records.spans[&task_id].name, "compute.task");
    assert_eq!(
        records.spans[&task_id].parent,
        records
            .spans
            .iter()
            .find_map(|(&id, span)| { (span.name == "compute.submit").then_some(id) })
    );
    assert!(worker.fields.0["queue_wait_ms"].parse::<f64>().unwrap() >= 10.0);
    assert_eq!(worker.fields.0["outcome"], "completed");
    assert_eq!(
        records.one("compute.execute").fields.0["callback_outcome"],
        "returned"
    );
    let receive = records.one("compute.receive");
    assert_eq!(receive.parent, Some(task_id));
    assert_eq!(receive.fields.0["task_span_id"], task_id.to_string());
    assert_eq!(receive.fields.0["consumer"], "try_receive");
    assert!(receive.fields.0["report_wait_ms"].parse::<f64>().unwrap() >= 10.0);
    let callback = records
        .events
        .iter()
        .find(|event| event.name == "compute.test_callback")
        .unwrap();
    assert_eq!(
        records.spans[&callback.parent.unwrap()].name,
        "compute.execute"
    );
    assert!(records.entries.iter().any(|&(id, thread, entered)| {
        entered && records.spans[&id].name == "compute.execute" && thread != caller
    }));
    assert!(records.entries.iter().any(|&(id, thread, entered)| {
        entered && records.spans[&id].name == "compute.receive" && thread == caller
    }));
    assert!(records.entries.iter().any(|&(id, thread, entered)| {
        entered && id == submit.parent.unwrap() && thread != caller
    }));
    let result = records
        .events
        .iter()
        .find(|event| event.name == "compute.callback_result")
        .unwrap();
    assert_eq!(result.fields.0["phase"], "execute");
    assert_eq!(result.fields.0["callback_outcome"], "returned");
    assert_eq!(result.fields.0["task_span_id"], task_id.to_string());
    records.assert_thread_local_zones();
}

// 容量拒绝只产生提交记录，接纳任务继续保有 permit 直至回报消费。
#[test]
fn full_rejection_has_no_worker_or_task_context() {
    let capture = Capture::default();
    let shared = pool(1);
    let release = block_worker(&shared);
    let executor = ComputeExecutor::new(shared, NonZeroUsize::MIN);
    tracing::dispatcher::with_default(&capture.dispatch(), || {
        executor.try_submit(TaskInput::new(1, Job::Normal)).unwrap();
        assert!(matches!(
            executor.try_submit(TaskInput::new(2, Job::Normal)),
            Err(SubmitError::Full(_))
        ));
        assert_eq!(executor.accepted(), 1);
    });
    release.send(()).unwrap();
    capture.wait_for_enqueues(1);
    assert_eq!(executor.accepted(), 1);
    assert!(matches!(
        executor.try_receive(),
        Ok(TaskEvent::Completed { output: Ok(()), .. })
    ));
    assert!(executor.shutdown().wait().unwrap().is_empty());
    let records = capture.0.lock().unwrap();
    assert_eq!(records.named("compute.task").len(), 1);
    assert_eq!(records.named("compute.worker").len(), 1);
    assert_eq!(
        records
            .named("compute.submit")
            .iter()
            .filter(|span| span.fields.0["outcome"] == "rejected_full")
            .count(),
        1
    );
    records.assert_thread_local_zones();
}

// 执行 panic 形成故障回报并拒绝后续提交，callback 字段保留实际展开事实。
#[test]
fn execution_panic_records_fault_and_failed_rejection() {
    let capture = Capture::default();
    let dispatch = capture.dispatch();
    let executor = ComputeExecutor::new(pool(1), NonZeroUsize::MIN);
    tracing::dispatcher::with_default(&dispatch, || {
        executor
            .try_submit(TaskInput::new(1, Job::ExecutePanic))
            .unwrap();
    });
    capture.wait_for_enqueues(1);
    assert!(matches!(
        executor.try_receive(),
        Ok(TaskEvent::Failed { key: Some(1), .. })
    ));
    tracing::dispatcher::with_default(&dispatch, || {
        assert!(matches!(
            executor.try_submit(TaskInput::new(2, Job::Normal)),
            Err(SubmitError::Failed(_))
        ));
    });
    assert!(executor.shutdown().wait().unwrap().is_empty());
    let records = capture.0.lock().unwrap();
    assert_eq!(
        records.one("compute.execute").fields.0["callback_outcome"],
        "panicked"
    );
    assert_eq!(records.one("compute.worker").fields.0["outcome"], "fault");
    assert!(records.one("compute.worker").fields.0["fault"].contains("执行故障"));
    assert_eq!(
        records.one("compute.receive").fields.0["report_outcome"],
        "fault"
    );
    assert_eq!(
        records
            .named("compute.submit")
            .iter()
            .filter(|span| span.fields.0["outcome"] == "rejected_failed")
            .count(),
        1
    );
    records.assert_thread_local_zones();
}

// 关闭上下文可以移交到另一个线程，排空保留各任务来源并区分取消返回与取消 panic。
#[test]
fn shutdown_drains_cancellation_and_panic_with_scoped_context() {
    let capture = Capture::default();
    let shared = pool(1);
    let release = block_worker(&shared);
    let executor = ComputeExecutor::new(shared, NonZeroUsize::new(2).unwrap());
    let shutdown = tracing::dispatcher::with_default(&capture.dispatch(), || {
        for (key, job) in [(1, Job::Normal), (2, Job::CancelPanic)] {
            executor.try_submit(TaskInput::new(key, job)).unwrap();
        }
        executor.shutdown()
    });
    release.send(()).unwrap();
    let events = thread::spawn(move || shutdown.wait().unwrap())
        .join()
        .unwrap();
    assert!(events.iter().any(|event| matches!(
        event,
        TaskEvent::Completed {
            key: 1,
            output: Err("已取消")
        }
    )));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, TaskEvent::Failed { key: Some(2), .. }))
    );
    let records = capture.0.lock().unwrap();
    assert!(records.named("compute.execute").is_empty());
    let cancels = records.named("compute.cancel");
    assert_eq!(cancels.len(), 2);
    assert!(
        cancels
            .iter()
            .any(|span| span.fields.0["callback_outcome"] == "returned")
    );
    assert!(
        cancels
            .iter()
            .any(|span| span.fields.0["callback_outcome"] == "panicked")
    );
    assert!(
        records
            .named("compute.receive")
            .iter()
            .all(|span| span.fields.0["consumer"] == "shutdown_drain")
    );
    let drain = records.one("compute.shutdown_drain");
    assert_eq!(drain.fields.0["outcome"], "drained");
    assert_eq!(drain.fields.0["reports"], "2");
    assert!(drain.fields.0["since_request_ms"].parse::<f64>().unwrap() >= 0.0);
    assert!(
        records
            .events
            .iter()
            .filter(|event| event.name == "compute.report_enqueue")
            .all(|event| event.fields.0["outcome"] == "enqueued")
    );
    records.assert_thread_local_zones();
}

// 池内等待保留关闭凭证，池外再次等待沿用原 subscriber 并真正排空。
#[test]
fn rejected_pool_wait_preserves_context_for_retry() {
    let capture = Capture::default();
    let dispatch = capture.dispatch();
    let shared = pool(1);
    let worker_pool = Arc::clone(&shared);
    let (sender, receiver) = mpsc::channel();
    shared.spawn(move || {
        tracing::dispatcher::with_default(&dispatch, || {
            let executor = ComputeExecutor::new(worker_pool, NonZeroUsize::MIN);
            executor.try_submit(TaskInput::new(1, Job::Normal)).unwrap();
            let shutdown = executor.shutdown().wait().unwrap_err();
            sender.send(shutdown).unwrap();
        });
    });
    let events = receiver.recv_timeout(TIMEOUT).unwrap().wait().unwrap();
    assert!(matches!(
        &events[..],
        [TaskEvent::Completed {
            output: Err("已取消"),
            ..
        }]
    ));
    let records = capture.0.lock().unwrap();
    let drains = records.named("compute.shutdown_drain");
    assert_eq!(drains.len(), 2);
    assert!(
        drains
            .iter()
            .any(|span| span.fields.0["outcome"] == "rejected_pool_thread")
    );
    assert!(
        drains
            .iter()
            .any(|span| span.fields.0["outcome"] == "drained")
    );
    assert_eq!(
        drains[0].fields.0["shutdown_span_id"],
        drains[1].fields.0["shutdown_span_id"]
    );
    records.assert_thread_local_zones();
}

// 接收端释放后仍完成取消和回报发送尝试，诊断明确标注回报端点已关闭。
#[test]
fn receiver_drop_is_observed_without_retaining_the_executor() {
    let capture = Capture::default();
    let shared = pool(1);
    let release = block_worker(&shared);
    let executor = ComputeExecutor::new(Arc::clone(&shared), NonZeroUsize::MIN);
    tracing::dispatcher::with_default(&capture.dispatch(), || {
        executor.try_submit(TaskInput::new(1, Job::Normal)).unwrap();
    });
    drop(executor);
    release.send(()).unwrap();
    capture.wait_for_enqueues(1);
    let (done, finished) = mpsc::channel();
    shared.spawn(move || done.send(()).unwrap());
    finished.recv_timeout(TIMEOUT).unwrap();
    let records = capture.0.lock().unwrap();
    assert!(records.named("compute.receive").is_empty());
    assert_eq!(
        records.one("compute.cancel").fields.0["callback_outcome"],
        "returned"
    );
    let enqueue = records
        .events
        .iter()
        .find(|event| event.name == "compute.report_enqueue")
        .unwrap();
    assert_eq!(enqueue.fields.0["outcome"], "receiver_dropped");
    records.assert_thread_local_zones();
}

#[derive(Default)]
struct BadScratch;

impl Drop for BadScratch {
    fn drop(&mut self) {
        panic!("观测缓冲清理故障");
    }
}

struct CleanupJob;

impl ComputeTask for CleanupJob {
    type Scratch = BadScratch;
    type Output = ();

    fn execute(self, _scratch: &mut BadScratch) {}
    fn cancel(self) {}
}

// 缓存清理故障沿关闭来源发布域诊断，排空结果同时保留故障回报数。
#[test]
fn shutdown_cleanup_fault_is_reported_with_its_drain() {
    let capture = Capture::default();
    let shutdown = tracing::dispatcher::with_default(&capture.dispatch(), || {
        ComputeExecutor::<u8, CleanupJob>::new(pool(1), NonZeroUsize::MIN).shutdown()
    });
    let events = shutdown.wait().unwrap();
    assert!(
        matches!(&events[..], [TaskEvent::Failed { key: None, message }] if message.contains("观测缓冲清理故障"))
    );
    let records = capture.0.lock().unwrap();
    let cleanup = records
        .events
        .iter()
        .find(|event| event.name == "compute.cleanup_report")
        .unwrap();
    assert_eq!(
        records.spans[&cleanup.parent.unwrap()].name,
        "compute.shutdown_drain"
    );
    assert!(cleanup.fields.0["fault"].contains("观测缓冲清理故障"));
    assert!(
        records
            .events
            .iter()
            .any(|event| event.name == "compute.cleanup_failed")
    );
    assert_eq!(
        records.one("compute.shutdown_drain").fields.0["reports"],
        "1"
    );
    records.assert_thread_local_zones();
}
