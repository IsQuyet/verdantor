//! 验证提交接纳、跨线程关联、等待下界与执行故障剖析。

use std::{num::NonZeroUsize, thread, time::Duration};

use compute::{ComputeExecutor, SubmitRejected, TaskEvent, TaskInput};

use super::{
    super::support::{pool, receive},
    capture::{Capture, Job, block_worker},
};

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
            Err(SubmitRejected::Full(_))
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
            Err(SubmitRejected::Failed(_))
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
