use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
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
use world::{Residency, ResidencyError};
use world_state::SavedWatermark;
use worldgen::Generator;

use crate::{
    GenerationEvent, GenerationExecutor, ServerAcceptor, ServerConfig, ServerExit,
    ServerExitReason, ServerFault, SubmitRejected, admission::AdmissionGuard, session::Session,
};

#[derive(Resource)]
struct Runtime<G: Generator + 'static>
where
    G::Scratch: Send,
{
    config: ServerConfig,
    executor: Option<GenerationExecutor<G>>,
    sessions: Vec<Session>,
    acceptor: ServerAcceptor,
    next_interest: u64,
    failure: Option<ServerFault>,
}
impl<G: Generator + 'static> Runtime<G>
where
    G::Scratch: Send,
{
    fn advance(&mut self, residency: &mut Residency<G>) -> Result<(), ServerFault> {
        let mut clock = Instant::now;
        for _ in 0..self.config.sessions.connections.get() {
            let Some(connection) = self.acceptor.take_connection() else {
                break;
            };
            self.sessions.push(Session::new(connection));
        }
        for session in &mut self.sessions {
            if let Err(reason) = session.requests_with_clock(
                residency,
                &mut self.next_interest,
                self.config.sessions,
                self.config.tick.requests_per_connection.get(),
                &mut clock,
            ) {
                session.disconnect(reason, residency);
            }
        }
        let Some(executor) = &self.executor else {
            return Ok(());
        };
        for _ in 0..self.config.tick.generation_results.get() {
            match executor.try_receive() {
                Ok(GenerationEvent::Completed(completion)) => {
                    let key = completion.key();
                    match residency.complete(completion) {
                        Ok(_) => {}
                        Err(
                            ResidencyError::PayloadLimit { .. }
                            | ResidencyError::ResidentLimit { .. },
                        ) => {
                            for session in &mut self.sessions {
                                if session.wants(key) {
                                    session
                                        .disconnect(crate::DisconnectReason::Capacity, residency);
                                }
                            }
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
            .evict_saved(
                self.config.tick.evictions.get(),
                SavedWatermark::baseline(self.config.run),
            )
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
        for session in &mut self.sessions {
            if let Err(reason) = session.supply_with_clock(
                residency,
                self.config.sessions,
                self.config.tick.sends_per_connection.get(),
                &mut clock,
            ) {
                session.disconnect(reason, residency);
            }
        }
        // supply 已按每连接预算推进退役，这里只读取完成事实，不再次消费清理预算。
        self.sessions
            .retain(|session| !session.retirement_complete());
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

pub(crate) fn run<G: Generator + 'static>(
    config: &ServerConfig,
    generator: Arc<G>,
    pool: Arc<ThreadPool>,
    admission: &AdmissionGuard,
    ticks: &AtomicU64,
) -> ServerExit
where
    G::Scratch: Send,
{
    let acceptor = admission.acceptor();
    let mut app = App::new();
    app.insert_resource(Residency::new(config.run, generator, config.residency));
    app.insert_resource(Runtime {
        config: *config,
        executor: Some(GenerationExecutor::<G>::new(
            config.run,
            pool,
            config.generation_capacity,
        )),
        sessions: Vec::with_capacity(config.sessions.connections.get()),
        acceptor: acceptor.clone(),
        next_interest: 0,
        failure: None,
    });
    app.add_systems(Update, advance::<G>);
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut deadline = Instant::now();
        loop {
            if acceptor.stopped() {
                return if acceptor.identity_exhausted() {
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
            while !acceptor.stopped() {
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
        for session in runtime.sessions {
            let session_cleanup = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut residency = world.resource_mut::<Residency<G>>();
                session.finish(&mut residency);
            }));
            if let Err(payload) = session_cleanup
                && matches!(reason, ServerExitReason::Stopped)
            {
                reason = ServerExitReason::Failed(ServerFault::Panic(panic_message(payload)));
            }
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
    }
    reason
}
