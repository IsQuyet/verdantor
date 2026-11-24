//! 验证关闭排空、池内重试、接收端释放与缓冲清理故障剖析。

use std::{
    num::NonZeroUsize,
    sync::{Arc, mpsc},
    thread,
};

use compute::{ComputeExecutor, ComputeTask, TaskEvent, TaskInput};

use super::{
    super::support::{COMPLETION_TIMEOUT as TIMEOUT, pool},
    capture::{Capture, Job, block_worker},
};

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
