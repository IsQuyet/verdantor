use std::{num::NonZeroUsize, sync::Arc};

use compute::{ComputeExecutor, ComputeTask, TaskEvent, TaskInput};
use crossbeam_channel::TryRecvError;
use edit::EditCommand;
use net::{EditOutcome, EditRejectReason};
use rayon::ThreadPool;
use replication::{EditDispatch, EditTicket, ServerSessions, map_edit_publish_error};
use storage::{CommitPackage, ReserveError, SaveHandle};
use world::{EditPublishError, FrozenWorldEdit, Residency, WorldEditCandidate};
use worldgen::Generator;

use crate::ServerFault;

const QUEUE: NonZeroUsize = NonZeroUsize::new(2).unwrap();
const INPUT_BYTES: usize = 64 << 20;
const SYNC_SAMPLES_PER_EDIT: u32 = 16;
const SYNC_SAMPLES_PER_TICK: u32 = 64;
const REQUESTS_PER_TICK: usize = 8;

struct Work {
    frozen: FrozenWorldEdit,
    ticket: EditTicket,
    retried: bool,
}

struct Prepared {
    result: Result<WorldEditCandidate, EditPublishError>,
    retried: bool,
}

impl ComputeTask for Work {
    type Scratch = ();
    type Output = Option<Prepared>;

    fn execute(self, (): &mut ()) -> Self::Output {
        Some(Prepared {
            result: prepare(self.frozen, self.ticket, "worker", self.retried),
            retried: self.retried,
        })
    }

    fn cancel(self) -> Self::Output {
        None
    }
}

pub(crate) struct EditScheduler {
    executor: ComputeExecutor<EditTicket, Work>,
}

pub(crate) struct EditTick {
    requests: usize,
    sync_samples: u32,
}

impl Default for EditTick {
    fn default() -> Self {
        Self {
            requests: REQUESTS_PER_TICK,
            sync_samples: SYNC_SAMPLES_PER_TICK,
        }
    }
}

impl EditScheduler {
    pub(crate) fn new(pool: Arc<ThreadPool>) -> Self {
        Self {
            executor: ComputeExecutor::new(pool, QUEUE),
        }
    }

    pub(crate) fn idle(&self) -> bool {
        self.executor.accepted() == 0
    }

    pub(crate) fn dispatch<G: Generator + 'static>(
        &self,
        world: &mut Residency<G>,
        ticket: EditTicket,
        command: &EditCommand,
        save: Option<&SaveHandle>,
        tick: &mut EditTick,
    ) -> EditDispatch {
        if tick.requests == 0 {
            return rejected(EditRejectReason::Backpressure);
        }
        tick.requests -= 1;
        if save.is_some_and(|save| save.status().fault.is_some()) {
            return rejected(EditRejectReason::SaveFault);
        }
        let frozen = match world.freeze_edit(*command) {
            Ok(frozen) => frozen,
            Err(error) => return rejected(error.kind().into()),
        };
        let (samples, roots) = frozen.work_upper_bound();
        let samples = samples.max(1);
        // 任一完整邻域可能需要接触裁剪，即使只写一格也交给计算池。
        if roots == 0 && samples <= SYNC_SAMPLES_PER_EDIT && samples <= tick.sync_samples {
            tick.sync_samples -= samples;
            EditDispatch::Ready(publish(
                world,
                prepare(frozen, ticket, "owner", false),
                save,
                ticket,
            ))
        } else {
            self.submit(ticket, frozen, false)
        }
    }

    fn submit(&self, ticket: EditTicket, frozen: FrozenWorldEdit, retried: bool) -> EditDispatch {
        if frozen.payload_bytes() > INPUT_BYTES {
            return rejected(EditRejectReason::Capacity);
        }
        let task = TaskInput::new(
            ticket,
            Work {
                frozen,
                ticket,
                retried,
            },
        );
        match self.executor.try_submit(task) {
            Ok(()) => EditDispatch::Deferred,
            Err(_) => rejected(EditRejectReason::Backpressure),
        }
    }

    /// 每 tick 至多复核一条后台结果。输入失配最多重做一次，后续冲突回报给发起方。
    pub(crate) fn finish_one<G: Generator + 'static>(
        &self,
        sessions: &mut ServerSessions,
        world: &mut Residency<G>,
        save: Option<&SaveHandle>,
        draining: bool,
    ) -> Result<(), ServerFault> {
        match self.executor.try_receive() {
            Ok(TaskEvent::Completed { key, output }) => {
                sessions.complete_edit(key, world, |world, command| {
                    let Some(Prepared { result, retried }) = output else {
                        return rejected(EditRejectReason::Backpressure);
                    };
                    let outcome = publish(world, result, save, key);
                    if !draining
                        && !retried
                        && outcome == EditOutcome::Rejected(EditRejectReason::Conflict)
                    {
                        match world.freeze_edit(*command) {
                            Ok(frozen) => return self.submit(key, frozen, true),
                            Err(error) => return rejected(error.kind().into()),
                        }
                    }
                    EditDispatch::Ready(outcome)
                });
                Ok(())
            }
            Ok(TaskEvent::Failed { message, .. }) => Err(ServerFault::Panic(message)),
            Err(TryRecvError::Empty) => Ok(()),
            Err(TryRecvError::Disconnected) => Err(ServerFault::ExecutorState),
        }
    }

    pub(crate) fn shutdown(self) -> Result<(), ServerFault> {
        let events = self
            .executor
            .shutdown()
            .wait()
            .map_err(|_| ServerFault::ExecutorState)?;
        for event in events {
            if let TaskEvent::Failed { message, .. } = event {
                return Err(ServerFault::Panic(message));
            }
        }
        Ok(())
    }
}

fn rejected(reason: EditRejectReason) -> EditDispatch {
    EditDispatch::Ready(EditOutcome::Rejected(reason))
}

fn prepare(
    frozen: FrozenWorldEdit,
    ticket: EditTicket,
    path: &'static str,
    retried: bool,
) -> Result<WorldEditCandidate, EditPublishError> {
    #[cfg(not(feature = "profiling"))]
    let _ = (ticket, path, retried);
    #[cfg(feature = "profiling")]
    let start = std::time::Instant::now();
    let result = frozen.prepare();
    #[cfg(feature = "profiling")]
    tracing::info!(target: "verdantor::profiling", ?ticket, path, retried, elapsed_us = %start.elapsed().as_micros(), success = result.is_ok(), "host.edit.prepare");
    result
}

fn publish<G: Generator + 'static>(
    world: &mut Residency<G>,
    result: Result<WorldEditCandidate, EditPublishError>,
    save: Option<&SaveHandle>,
    edit_ticket: EditTicket,
) -> EditOutcome {
    #[cfg(not(feature = "profiling"))]
    let _ = edit_ticket;
    let candidate = match result {
        Ok(candidate) => candidate,
        Err(error) => {
            return EditOutcome::Rejected(map_edit_publish_error(&error, |never| match *never {}));
        }
    };
    let result = world.publish_candidate(&candidate, |_, snapshots| {
        save.map(|save| save.try_reserve(snapshots.len(), CommitPackage::voxel_bytes(snapshots)))
            .transpose()
    });
    match result {
        Ok(Some((commit, ticket))) => {
            let (point, chunks) = commit.into_parts();
            if let Some(ticket) = ticket {
                ticket.commit(CommitPackage::new(point, chunks));
            }
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", ticket = ?edit_ticket, commit = ?point, "host.edit.applied");
            EditOutcome::Applied { at: point }
        }
        Ok(None) => EditOutcome::NoChange,
        Err(error) => {
            EditOutcome::Rejected(map_edit_publish_error(&error, |reserve| match reserve {
                ReserveError::Backpressure => EditRejectReason::Backpressure,
                ReserveError::SaveFault(_) | ReserveError::Closed => EditRejectReason::SaveFault,
            }))
        }
    }
}
