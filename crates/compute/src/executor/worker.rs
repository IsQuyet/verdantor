use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex},
};

use crossbeam_channel::Sender;

use super::state::{Finished, Permit, State};
use crate::{ComputeTask, TaskEvent, TaskInput, buffer::ScratchValue, panic_message};

pub(super) fn run_accepted<K, T: ComputeTask>(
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
        state.mark_failed();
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
    let delivered = sender.send(Finished::new(
        event,
        permit,
        #[cfg(feature = "profiling")]
        crate::profiling::Report::new(context),
    ));
    #[cfg(feature = "profiling")]
    tracing::event!(
        name: "compute.report_enqueue",
        target: "verdantor::profiling",
        tracing::Level::INFO,
        task_span_id,
        outcome = if delivered.is_ok() {
            "enqueued"
        } else {
            "receiver_dropped"
        },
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
    if state.is_failed() || state.is_stopping() {
        #[cfg(feature = "profiling")]
        let cancel = tracing::info_span!(
            target: "verdantor::profiling",
            "compute.cancel",
            task_span_id = context.id(),
            reason = if state.is_failed() {
                "domain_failed"
            } else {
                "stopping"
            },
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
                state.mark_failed();
                return Err(with_cleanup(
                    "工作缓冲归还失败".to_owned(),
                    buffer.discard(),
                ));
            }
            Ok(output)
        }
        Err(payload) => {
            state.mark_failed();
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
