use std::{
    collections::HashMap,
    fs::File,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, PoisonError},
    thread::{self, JoinHandle},
};

use rusqlite::Connection;
use world_state::{CommitPoint, SavedWatermark};

use crate::{
    BaselineProvider, SaveFault, SaveProbe, SaveProbePoint, StorageError,
    db::{self, Checkpoint, Numbers},
    identity::Source,
    limits::{BATCH_INTERVAL, CHECKPOINT_BATCHES},
};

use super::{
    Shared,
    handoff::{Item, Lifecycle},
};

pub(crate) struct Writer<P> {
    pub(crate) connection: Connection,
    pub(crate) owner: File,
    pub(crate) source: Arc<Source>,
    pub(crate) numbers: Arc<Numbers>,
    pub(crate) provider: P,
    pub(crate) probe: Option<Arc<dyn SaveProbe>>,
}

pub(crate) fn spawn<P: BaselineProvider>(
    mut writer: Writer<P>,
    shared: Arc<Shared>,
) -> Result<JoinHandle<()>, StorageError> {
    Ok(thread::Builder::new()
        .name("verdantor-storage".into())
        .spawn(move || {
            run(&mut writer, &shared);
            disable_reads(&shared);
            drop(writer.connection);
            drop(writer.owner);
            let mut inner = shared.lock();
            inner.lifecycle = Lifecycle::Closed;
            shared.changed.notify_all();
        })?)
}

enum Work {
    Write,
    Checkpoint,
    Stop,
}

fn run(writer: &mut Writer<impl BaselineProvider>, shared: &Shared) {
    let mut pending = Vec::new();
    let mut successful = 0;
    loop {
        match next_work(shared, &mut pending) {
            Work::Write => {
                let previous = shared.saved().point();
                let through = pending.last().map_or(previous, |item| item.package.point);
                let periodic = successful + 1 == CHECKPOINT_BATCHES;
                let result = catch_unwind(AssertUnwindSafe(|| {
                    attempt(writer, &pending, previous, through)
                }))
                .unwrap_or_else(|_| {
                    Err(StorageError::Baseline(
                        "生成实现或探针在保存期间异常退出".into(),
                    ))
                });
                let mut run_passive = false;
                {
                    let mut inner = shared.lock();
                    inner.retry_requested = false;
                    match result {
                        Ok(()) => {
                            inner.saved = SavedWatermark::from_confirmed(through);
                            inner.fault = None;
                            for accepted in pending.drain(..) {
                                inner.release(accepted.charge);
                            }
                            if periodic {
                                successful = 0;
                                run_passive = true;
                            } else {
                                successful += 1;
                            }
                        }
                        Err(source) => inner.fault = Some(Arc::new(SaveFault { through, source })),
                    }
                    shared.changed.notify_all();
                }
                if run_passive {
                    // 水位已对外确认后再执行周期 PASSIVE 检查点，避免阻塞或拉长未确认读窗口。
                    let _ = db::checkpoint(&writer.connection, Checkpoint::Passive);
                }
            }
            Work::Checkpoint => {
                disable_reads(shared);
                match db::checkpoint(&writer.connection, Checkpoint::Truncate) {
                    Ok(()) => return,
                    Err(error) => {
                        let mut inner = shared.lock();
                        if inner.lifecycle == Lifecycle::Abandoned {
                            return;
                        }
                        inner.shutdown_error = Some(error);
                        shared.changed.notify_all();
                    }
                }
            }
            Work::Stop => return,
        }
    }
}

fn next_work(shared: &Shared, pending: &mut Vec<Item>) -> Work {
    let mut inner = shared.lock();
    loop {
        if inner.fault.is_some() {
            if inner.lifecycle == Lifecycle::Abandoned && inner.outstanding() == 0 {
                return Work::Stop;
            }
            if inner.retry_requested {
                return Work::Write;
            }
        } else if let Some(first) = inner.first {
            let delay = BATCH_INTERVAL.saturating_sub(first.elapsed());
            if inner.lifecycle != Lifecycle::Open || delay.is_zero() {
                pending.extend(inner.queue.drain(..));
                inner.first = None;
                return Work::Write;
            }
            inner = shared.wait_with_timeout(inner, delay);
            continue;
        } else if inner.lifecycle != Lifecycle::Open
            && inner.outstanding() == 0
            && inner.checkpoint_requested
        {
            inner.checkpoint_requested = false;
            return Work::Checkpoint;
        } else if inner.lifecycle != Lifecycle::Open
            && inner.outstanding() == 0
            && inner.lifecycle == Lifecycle::Abandoned
        {
            return Work::Stop;
        }
        inner = shared.wait(inner);
    }
}

fn disable_reads(shared: &Shared) {
    *shared
        .read_gate
        .write()
        .unwrap_or_else(PoisonError::into_inner) = false;
}

fn attempt(
    writer: &mut Writer<impl BaselineProvider>,
    pending: &[Item],
    previous: CommitPoint,
    through: CommitPoint,
) -> Result<(), StorageError> {
    let mut cursor = previous;
    let mut drafts = HashMap::new();
    for item in pending {
        let package = &item.package;
        cursor = cursor.next()?;
        if package.point != cursor
            || package.chunks.len() > item.charge.chunks
            || super::CommitPackage::voxel_bytes(&package.chunks) > item.charge.payload
        {
            return Err(StorageError::Invalid("移交包跳过发布序号或超出票的预算"));
        }
        for snapshot in &package.chunks {
            if snapshot.changed_at() != package.point {
                return Err(StorageError::SourceMismatch(snapshot.key()));
            }
            if drafts
                .insert(snapshot.key(), snapshot)
                .is_some_and(|prior| prior.changed_at() == cursor)
            {
                return Err(StorageError::Invalid("一个提交包含有重复 Chunk"));
            }
        }
    }
    db::save_batch(
        &mut writer.connection,
        &writer.source,
        &writer.numbers,
        &writer.provider,
        &drafts,
        db::SaveCut { previous, through },
        || {
            if let Some(probe) = &writer.probe {
                probe.at(SaveProbePoint::BeforeCommit, through)?;
            }
            Ok(())
        },
    )?;
    if let Some(probe) = &writer.probe {
        probe.at(SaveProbePoint::BeforeConfirmation, through)?;
    }
    Ok(())
}
