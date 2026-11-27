use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

use bevy_app::{App, Update};
use bevy_ecs::{
    prelude::{Resource, World},
    world::Mut,
};
use compute::panic_message;
use crossbeam_channel::TryRecvError;
use edit::EditCommand;
use net::{EditOutcome, EditRejectReason};
use rayon::ThreadPool;
use replication::{
    AdmissionControl, AdmissionGuard, DisconnectReason, ServerSessions, map_edit_publish_error,
};
use storage::{CommitPackage, OpenedWorld, ReserveError, SaveHandle, WorldStore};
use world::{InstallOutcome, Residency, ResidencyError};
use world_state::SavedWatermark;
use worldgen::Generator;

use crate::{
    DrainStatus, GenerationEvent, GenerationExecutor, ServerConfig, ServerExit, ServerExitReason,
    ServerFault, SubmitRejected,
    lifecycle::{DrainControl, RuntimeHandles},
};

struct Persistence {
    store: WorldStore,
    save: SaveHandle,
    saved: SavedWatermark,
}

#[derive(Resource)]
struct Runtime<G: Generator + 'static>
where
    G::Scratch: Send,
{
    config: ServerConfig,
    executor: Option<GenerationExecutor<G>>,
    persistence: Option<Persistence>,
    drain: Arc<DrainControl>,
    deferred_count: Arc<AtomicUsize>,
    sessions: ServerSessions,
    control: AdmissionControl,
    failure: Option<ServerFault>,
}

fn apply_persistent_edit<G: Generator + 'static>(
    residency: &mut Residency<G>,
    command: &EditCommand,
    save: &SaveHandle,
) -> EditOutcome {
    match residency.apply_edit(command, |_at, snapshots| {
        save.try_reserve(snapshots.len(), CommitPackage::voxel_bytes(snapshots))
    }) {
        Ok(Some((commit, ticket))) => {
            let (point, chunks) = commit.into_parts();
            ticket.commit(CommitPackage::new(point, chunks));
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

impl<G: Generator + 'static> Runtime<G>
where
    G::Scratch: Send,
{
    fn sync_persistence(
        &mut self,
        residency: &mut Residency<G>,
        drain_epoch: Option<u64>,
        resume_deferred: bool,
    ) {
        let Some(persistence) = &mut self.persistence else {
            if let Some(epoch) = drain_epoch {
                self.drain.report(epoch, DrainStatus::Drained);
            }
            return;
        };
        if drain_epoch.is_some() {
            persistence.save.flush();
        }
        let status = persistence.save.status();
        if status.saved.point() != persistence.saved.point() {
            persistence.saved = status.saved;
            self.sessions.set_watermark(status.saved);
        }
        // 每 tick 最多按一次预算将未确认读暂缓项重新入队，避免单 tick 超预算重排。
        if resume_deferred && status.fault.is_none() && residency.deferred_count() > 0 {
            let _ = residency.resume_deferred(self.config.tick.generation_requests.get());
        }
        if let Some(epoch) = drain_epoch {
            let next = if status.fault.is_some() {
                DrainStatus::Fault
            } else if status
                .saved
                .covers(residency.published_at())
                .unwrap_or(false)
            {
                DrainStatus::Drained
            } else {
                DrainStatus::Draining
            };
            self.drain.report(epoch, next);
        }
    }

    fn advance(&mut self, residency: &mut Residency<G>) -> Result<(), ServerFault> {
        let mut clock = Instant::now;
        let drain_epoch = self.drain.active_epoch();
        self.sync_persistence(residency, drain_epoch, true);
        self.sessions.accept_queued(&self.control);
        if drain_epoch.is_some() {
            // 排空期间无论持久化或临时宿主均停止接纳新编辑，确保 Drained 契约一致。
            self.sessions.receive_requests_with_edits(
                residency,
                self.config.tick.requests_per_connection.get(),
                &mut clock,
                |_residency, _command| EditOutcome::Rejected(EditRejectReason::Backpressure),
            );
        } else if let Some(persistence) = &self.persistence {
            let save = &persistence.save;
            self.sessions.receive_requests_with_edits(
                residency,
                self.config.tick.requests_per_connection.get(),
                &mut clock,
                |residency, command| apply_persistent_edit(residency, command, save),
            );
        } else {
            self.sessions.receive_requests(
                residency,
                self.config.tick.requests_per_connection.get(),
                &mut clock,
            );
        }
        let Some(executor) = &self.executor else {
            return Ok(());
        };
        for _ in 0..self.config.tick.generation_results.get() {
            match executor.try_receive() {
                Ok(GenerationEvent::Completed(completion)) => {
                    let key = completion.key();
                    match residency.complete(completion) {
                        Ok(InstallOutcome::Deferred | _) => {}
                        Err(
                            ResidencyError::PayloadLimit { .. }
                            | ResidencyError::ResidentLimit { .. },
                        ) => {
                            self.sessions.disconnect_wanting(
                                key,
                                DisconnectReason::Capacity,
                                residency,
                            );
                        }
                        Err(error) => return Err(ServerFault::World(error)),
                    }
                }
                Ok(GenerationEvent::Failed(fault)) => return Err(ServerFault::Generation(fault)),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(ServerFault::ExecutorState),
            }
        }
        let saved = self
            .persistence
            .as_ref()
            .map_or_else(|| SavedWatermark::baseline(self.config.run), |p| p.saved);
        residency
            .evict_saved(self.config.tick.evictions.get(), saved)
            .map_err(ServerFault::World)?;
        let budget = executor
            .remaining()
            .min(self.config.tick.generation_requests.get());
        let jobs = residency
            .load_requests(budget)
            .map_err(ServerFault::World)?;
        for job in jobs {
            if let Err(rejected) = executor.try_submit(job) {
                let fatal = matches!(rejected, SubmitRejected::WrongRun(_));
                residency
                    .complete(rejected.into_job().cancel())
                    .map_err(ServerFault::World)?;
                if fatal {
                    return Err(ServerFault::ExecutorState);
                }
            }
        }
        self.sessions.supply(
            residency,
            self.config.tick.sends_per_connection.get(),
            &mut clock,
        );
        self.deferred_count
            .store(residency.deferred_count(), Ordering::Release);
        self.sync_persistence(residency, self.drain.active_epoch(), false);
        Ok(())
    }
}

fn advance<G: Generator + 'static>(world: &mut World)
where
    G::Scratch: Send,
{
    world.resource_scope(|world, mut runtime: Mut<'_, Runtime<G>>| {
        if runtime.failure.is_some() {
            return;
        }
        let mut residency = world.resource_mut::<Residency<G>>();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.advance(&mut residency)
        }));
        runtime.failure = match result {
            Ok(Ok(())) => None,
            Ok(Err(error)) => Some(error),
            Err(payload) => Some(ServerFault::Panic(panic_message(payload))),
        };
    });
}

struct RuntimeParts<G: Generator + 'static>
where
    G::Scratch: Send,
{
    residency: Residency<G>,
    executor: GenerationExecutor<G>,
    persistence: Option<Persistence>,
}

fn build_runtime_state<G: Generator + 'static>(
    config: &ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    opened: Option<OpenedWorld>,
    sessions: &mut ServerSessions,
) -> Result<RuntimeParts<G>, ServerFault>
where
    G::Scratch: Send,
{
    let Some(opened) = opened else {
        return Ok(RuntimeParts {
            residency: Residency::new(config.run, generator, config.residency),
            executor: GenerationExecutor::<G>::new(config.run, pool, config.generation_capacity),
            persistence: None,
        });
    };
    let mut residency =
        Residency::new_at(config.run, opened.published, generator, config.residency)
            .map_err(ServerFault::World)?;
    residency.set_allowed_spaces(opened.spaces().iter().map(|space| space.id));
    sessions.set_watermark(opened.saved);
    let executor = GenerationExecutor::<G>::with_loader(
        config.run,
        pool,
        config.generation_capacity,
        opened.load,
    );
    let persistence = Persistence {
        store: opened.store,
        save: opened.save,
        saved: opened.saved,
    };
    Ok(RuntimeParts {
        residency,
        executor,
        persistence: Some(persistence),
    })
}

pub(crate) fn run<G: Generator + 'static>(
    config: &ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    opened: Option<OpenedWorld>,
    admission: &AdmissionGuard,
    handles: RuntimeHandles,
) -> ServerExit
where
    G::Scratch: Send,
{
    let RuntimeHandles {
        ticks,
        drain,
        deferred_count,
    } = handles;
    let ticks = ticks.as_ref();
    let mut app = App::new();
    let mut sessions = ServerSessions::new(config.sessions);
    let RuntimeParts {
        residency,
        executor,
        persistence,
    } = match build_runtime_state(config, generator, pool, opened, &mut sessions) {
        Ok(parts) => parts,
        Err(error) => {
            return ServerExit {
                reason: ServerExitReason::Failed(error),
                ticks: 0,
            };
        }
    };
    app.insert_resource(residency);
    app.insert_resource(Runtime {
        config: *config,
        executor: Some(executor),
        persistence,
        drain,
        deferred_count,
        sessions,
        control: admission.control(),
        failure: None,
    });
    app.add_systems(Update, advance::<G>);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut deadline = Instant::now();
        loop {
            if admission.stopped() {
                return if admission.identity_exhausted() {
                    ServerExitReason::Failed(ServerFault::SessionIdsExhausted)
                } else {
                    ServerExitReason::Stopped
                };
            }
            app.update();
            if let Some(error) = app.world_mut().resource_mut::<Runtime<G>>().failure.take() {
                return ServerExitReason::Failed(error);
            }
            let Some(next_tick) = ticks.load(Ordering::Relaxed).checked_add(1) else {
                return ServerExitReason::Failed(ServerFault::ClockExhausted);
            };
            ticks.store(next_tick, Ordering::Release);
            let now = Instant::now();
            let Some(next) = deadline.checked_add(config.tick_interval) else {
                return ServerExitReason::Failed(ServerFault::ClockExhausted);
            };
            deadline = if next > now {
                next
            } else if let Some(next) = now.checked_add(config.tick_interval) {
                next
            } else {
                return ServerExitReason::Failed(ServerFault::ClockExhausted);
            };
            while !admission.stopped() {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                std::thread::park_timeout(deadline.saturating_duration_since(now));
            }
        }
    }));
    let reason = outcome.unwrap_or_else(|payload| {
        ServerExitReason::Failed(ServerFault::Panic(panic_message(payload)))
    });
    let reason = finish_runtime::<G>(app.world_mut(), admission, reason);
    ServerExit {
        reason,
        ticks: ticks.load(Ordering::Acquire),
    }
}

fn finish_runtime<G: Generator + 'static>(
    world: &mut World,
    admission: &AdmissionGuard,
    mut reason: ServerExitReason,
) -> ServerExitReason
where
    G::Scratch: Send,
{
    let pending_cleanup =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| admission.close()));
    if let Err(payload) = pending_cleanup
        && matches!(reason, ServerExitReason::Stopped)
    {
        reason = ServerExitReason::Failed(ServerFault::Panic(panic_message(payload)));
    }
    if let Some(mut runtime) = world.remove_resource::<Runtime<G>>() {
        let session_cleanup = {
            let mut residency = world.resource_mut::<Residency<G>>();
            runtime.sessions.finish(&mut residency)
        };
        if let Err(payload) = session_cleanup
            && matches!(reason, ServerExitReason::Stopped)
        {
            reason = ServerExitReason::Failed(ServerFault::Panic(panic_message(payload)));
        }
        // 外部端点清理即使展开，真实任务及其物理占额仍完整等待，而不随退出提前释放。
        if let Some(executor) = runtime.executor.take() {
            match executor.shutdown().wait() {
                Ok(events) => {
                    for event in events {
                        let fault = match event {
                            // 世界正在结束，不再安装新结果，完成凭证随唯一所有者一同释放。
                            GenerationEvent::Completed(completion) => {
                                drop(completion);
                                None
                            }
                            GenerationEvent::Failed(fault) => Some(ServerFault::Generation(fault)),
                        };
                        if let Some(fault) = fault
                            && matches!(reason, ServerExitReason::Stopped)
                        {
                            reason = ServerExitReason::Failed(fault);
                        }
                    }
                }
                Err(_) => reason = ServerExitReason::Failed(ServerFault::ExecutorState),
            }
        }
        // 所有只读恢复任务结束且无在途容量票后，再排空保存队列并截断 WAL。
        if let Some(mut persistence) = runtime.persistence.take()
            && let Err(error) = persistence.store.shutdown()
            && matches!(reason, ServerExitReason::Stopped)
        {
            reason = ServerExitReason::Failed(ServerFault::Storage(error));
        }
    }
    reason
}
