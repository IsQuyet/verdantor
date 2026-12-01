use std::{
    num::NonZeroU64,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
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
use rayon::ThreadPool;
use replication::{AdmissionControl, AdmissionGuard, DisconnectReason, ServerSessions};
use storage::{OpenedWorld, SaveHandle, WorldStore};
use world::{InstallOutcome, Residency, ResidencyError};
use world_state::SavedWatermark;
use worldgen::Generator;

use crate::{
    DrainStatus, GenerationEvent, GenerationExecutor, ServerConfig, ServerExit, ServerExitReason,
    ServerFault, SubmitRejected,
    editing::{EditGate, EditScheduler},
    lifecycle::{DrainControl, RuntimeHandles},
    motion_runtime::MotionRuntime,
};

struct Persistence {
    store: WorldStore,
    save: SaveHandle,
}

#[derive(Resource)]
struct Runtime<G: Generator + 'static>
where
    G::Scratch: Send,
{
    config: ServerConfig,
    tick: NonZeroU64,
    motion: MotionRuntime,
    executor: Option<GenerationExecutor<G>>,
    edits: EditScheduler,
    persistence: Option<Persistence>,
    drain: Arc<DrainControl>,
    deferred_count: Arc<AtomicUsize>,
    sessions: ServerSessions,
    control: AdmissionControl,
    failure: Option<ServerFault>,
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
    ) -> Result<SavedWatermark, ServerFault> {
        let Some(persistence) = &self.persistence else {
            if let Some(epoch) = drain_epoch {
                let next = if self.edits.idle() {
                    DrainStatus::Drained
                } else {
                    DrainStatus::Draining
                };
                self.drain.report(epoch, next);
            }
            return Ok(SavedWatermark::baseline(self.config.run));
        };
        if drain_epoch.is_some() {
            persistence.save.flush();
        }
        let status = persistence.save.status();
        // 兴趣接纳与卸载共享同一次耐久观察，公布水位前先解除已保存区域的驻留保护。
        if residency
            .observe_saved(status.saved)
            .map_err(ServerFault::World)?
        {
            self.sessions.set_watermark(status.saved);
        }
        // 每 tick 最多按一次预算将未确认读暂缓项重新入队，避免单 tick 超预算重排。
        if resume_deferred && status.fault.is_none() && residency.deferred_count() > 0 {
            let _ = residency.resume_deferred(self.config.tick.generation_requests.get());
        }
        if let Some(epoch) = drain_epoch {
            let next = if status.fault.is_some() {
                DrainStatus::Fault
            } else if self.edits.idle()
                && status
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
        Ok(status.saved)
    }

    fn advance(&mut self, residency: &mut Residency<G>) -> Result<(), ServerFault> {
        let mut clock = Instant::now;
        let drain_epoch = self.drain.active_epoch();
        let saved = self.sync_persistence(residency, drain_epoch, true)?;
        self.sessions.accept_queued(&self.control);
        let save = self
            .persistence
            .as_ref()
            .map(|persistence| &persistence.save);
        self.edits.receive_requests(
            &mut self.sessions,
            residency,
            self.config.tick.requests_per_connection.get(),
            &mut clock,
            &EditGate {
                save,
                motion: &self.motion,
                draining: drain_epoch.is_some(),
            },
        );
        // 先消费控制流中的取消与兴趣变化，再尝试发布同一 tick 收到的后台回报。
        self.edits
            .finish_one(&mut self.sessions, residency, save, drain_epoch.is_some())?;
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
        // 在本 tick 的编辑发布与区块安装完成后，按同一权威地形切点推进运动。
        self.motion
            .advance(&mut self.sessions, residency, self.tick);
        self.sessions.supply(
            residency,
            self.config.tick.sends_per_connection.get(),
            &mut clock,
        );
        self.motion.retain_active(&self.sessions);
        self.deferred_count
            .store(residency.deferred_count(), Ordering::Release);
        self.sync_persistence(residency, self.drain.active_epoch(), false)?;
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
        motion,
    } = handles;
    let ticks = ticks.as_ref();
    let mut app = App::new();
    let mut sessions = ServerSessions::new(config.sessions);
    let RuntimeParts {
        residency,
        executor,
        persistence,
    } = match build_runtime_state(config, generator, Arc::clone(&pool), opened, &mut sessions) {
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
        tick: NonZeroU64::MIN,
        motion: MotionRuntime::new(motion),
        executor: Some(executor),
        edits: EditScheduler::new(pool),
        persistence,
        drain,
        deferred_count,
        sessions,
        control: admission.control(),
        failure: None,
    });
    app.add_systems(Update, advance::<G>);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drive::<G>(&mut app, config, admission, ticks)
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

fn drive<G: Generator + 'static>(
    app: &mut App,
    config: &ServerConfig,
    admission: &AdmissionGuard,
    ticks: &AtomicU64,
) -> ServerExitReason
where
    G::Scratch: Send,
{
    let mut deadline = Instant::now();
    #[cfg(feature = "profiling")]
    let origin = deadline;
    #[cfg(feature = "profiling")]
    let mut woke_at = deadline;
    loop {
        if admission.stopped() {
            return if admission.identity_exhausted() {
                ServerExitReason::Failed(ServerFault::SessionIdsExhausted)
            } else {
                ServerExitReason::Stopped
            };
        }
        let Some(next_tick) = ticks
            .load(Ordering::Relaxed)
            .checked_add(1)
            .and_then(NonZeroU64::new)
        else {
            return ServerExitReason::Failed(ServerFault::ClockExhausted);
        };
        app.world_mut().resource_mut::<Runtime<G>>().tick = next_tick;
        app.update();
        if let Some(error) = app.world_mut().resource_mut::<Runtime<G>>().failure.take() {
            return ServerExitReason::Failed(error);
        }
        ticks.store(next_tick.get(), Ordering::Release);
        let now = Instant::now();
        let Some(next) = deadline.checked_add(config.tick_interval) else {
            return ServerExitReason::Failed(ServerFault::ClockExhausted);
        };
        #[cfg(feature = "profiling")]
        let scheduled = deadline;
        deadline = if next > now {
            next
        } else if let Some(next) = now.checked_add(config.tick_interval) {
            next
        } else {
            return ServerExitReason::Failed(ServerFault::ClockExhausted);
        };
        // 统一使用本次运行的单调时钟原点，区分唤醒迟到、工作耗时和截止时刻重排。
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", tick = next_tick.get(),
                scheduled_ns = %scheduled.duration_since(origin).as_nanos(),
                woke_ns = %woke_at.duration_since(origin).as_nanos(),
                finished_ns = %now.duration_since(origin).as_nanos(),
                nominal_next_ns = %next.duration_since(origin).as_nanos(),
                scheduled_next_ns = %deadline.duration_since(origin).as_nanos(),
                world_run = ?config.run, "host.tick.timing");
        while !admission.stopped() {
            let now = Instant::now();
            if now >= deadline {
                #[cfg(feature = "profiling")]
                {
                    woke_at = now;
                }
                break;
            }
            std::thread::park_timeout(deadline.saturating_duration_since(now));
        }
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
        if let Err(error) = runtime.edits.shutdown()
            && matches!(reason, ServerExitReason::Stopped)
        {
            reason = ServerExitReason::Failed(error);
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
