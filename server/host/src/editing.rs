use std::{num::NonZeroUsize, sync::Arc, time::Instant};

use compute::{ComputeExecutor, ComputeTask, TaskEvent, TaskInput};
use crossbeam_channel::TryRecvError;
use edit::EditCommand;
use net::{EditOutcome, EditRejectReason, SessionId};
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
    #[cfg(test)]
    gate: Option<tests::WorkerGate>,
}

struct Prepared {
    result: Result<WorldEditCandidate, EditPublishError>,
    retried: bool,
}

impl ComputeTask for Work {
    type Scratch = ();
    type Output = Option<Prepared>;

    fn execute(self, (): &mut ()) -> Self::Output {
        let result = prepare(self.frozen, self.ticket, "worker", self.retried);
        #[cfg(test)]
        if let Some(gate) = self.gate {
            gate.before_report(self.ticket);
        }
        Some(Prepared {
            result,
            retried: self.retried,
        })
    }

    fn cancel(self) -> Self::Output {
        None
    }
}

pub(crate) struct EditScheduler {
    executor: ComputeExecutor<EditTicket, Work>,
    last_admitted: Option<SessionId>,
    #[cfg(test)]
    gate: Option<tests::WorkerGate>,
}

struct EditTick {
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
            last_admitted: None,
            #[cfg(test)]
            gate: None,
        }
    }

    pub(crate) fn idle(&self) -> bool {
        self.executor.accepted() == 0
    }

    pub(crate) fn receive_requests<G: Generator + 'static>(
        &mut self,
        sessions: &mut ServerSessions,
        world: &mut Residency<G>,
        budget: usize,
        clock: &mut impl FnMut() -> Instant,
        save: Option<&SaveHandle>,
        draining: bool,
    ) {
        // 满载时，普通轮转继续分配请求预算；后台优先次序留到确有空位的轮次。
        // 优先权只使用一次：若本轮没有后台接纳，下一轮从普通请求起点继续扫描。
        let after = if !draining && self.executor.remaining() > 0 {
            self.last_admitted.take()
        } else {
            None
        };
        let mut tick = EditTick::default();
        sessions.receive_requests_with_dispatch(
            world,
            budget,
            clock,
            after,
            |world, ticket, command| {
                if draining {
                    rejected(EditRejectReason::Backpressure)
                } else {
                    self.dispatch(world, ticket, command, save, &mut tick)
                }
            },
        );
    }

    fn dispatch<G: Generator + 'static>(
        &mut self,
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
            let dispatch = self.submit(ticket, frozen, false);
            if matches!(dispatch, EditDispatch::Deferred) {
                self.last_admitted = Some(ticket.session());
            }
            dispatch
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
                #[cfg(test)]
                gate: self.gate.clone(),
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

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU64, time::Duration};

    use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
    use crossbeam_channel::{Receiver, Sender, bounded};
    use edit::{EditMode, EditShape, OpId, Precondition, SphereBrush};
    use net::{
        ClientControl, ClientTransport, InterestCapacity, InterestRequest, InterestVersion,
        LocalClient, LocalLimits, QueueLimits, ReceiveLimits, ServerControl, SubscriptionId,
        local_connection,
    };
    use rayon::ThreadPoolBuilder;
    use replication::{AdmissionGuard, AuditLimits, CacheLimits, InterestLimits, SessionLimits};
    use space::{ChunkKey, RegionId, SpaceId, WorldPos};
    use voxel::{ChunkData, ChunkIndex, VoxelSample};
    use world::ResidencyLimits;
    use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
    use worldgen::DensityBounds;

    use super::*;

    const WAIT: Duration = Duration::from_secs(10);
    const RECEIVE: ReceiveLimits = ReceiveLimits {
        owned_bytes: NonZeroUsize::new(1_000_000).unwrap(),
        construction_extra_bytes: 0,
    };

    #[derive(Clone)]
    pub(super) struct WorkerGate {
        ready: Sender<EditTicket>,
        release: Receiver<()>,
    }

    impl WorkerGate {
        pub(super) fn before_report(&self, ticket: EditTicket) {
            if self.ready.send(ticket).is_ok() {
                let _ = self.release.recv();
            }
        }
    }

    fn gated_scheduler() -> (EditScheduler, Receiver<EditTicket>, Sender<()>) {
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let mut scheduler = EditScheduler::new(Arc::new(pool));
        let (ready, arrived) = bounded(1);
        let (open, release) = bounded(0);
        scheduler.gate = Some(WorkerGate { ready, release });
        (scheduler, arrived, open)
    }

    struct Air(Arc<CompiledContent>);

    impl Generator for Air {
        type Scratch = ();

        fn content(&self) -> &Arc<CompiledContent> {
            &self.0
        }

        fn input_id(&self, _: SpaceId) -> GenerationId {
            GenerationId::from_hash(blake3::hash(b"host edit admission test"))
        }

        fn point(&self, _: WorldPos) -> VoxelSample {
            VoxelSample::AIR
        }

        fn bounds(&self, _: RegionId) -> DensityBounds {
            DensityBounds { min: 255, max: 255 }
        }

        fn chunk(
            &self,
            _: ChunkKey,
            (): &mut (),
        ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
            ContentChunk::new(Arc::clone(&self.0), ChunkData::uniform(VoxelSample::AIR))
        }
    }

    struct Peer {
        client: LocalClient,
        id: SessionId,
        center: WorldPos,
    }

    impl Peer {
        fn brush(&mut self, content: &CompiledContent, op_id: OpId) {
            self.client
                .try_send(ClientControl::SubmitEdit(EditCommand {
                    op_id,
                    shape: EditShape::Sphere(SphereBrush::new(self.center, [0.5; 3], 5.0).unwrap()),
                    mode: EditMode::FillSmooth(content.natural_id("verdantor:rock").unwrap()),
                    precondition: Precondition::None,
                }))
                .unwrap();
        }

        fn outcomes(&mut self) -> Vec<(OpId, EditOutcome)> {
            let mut outcomes = Vec::new();
            while let Ok(control) = self.client.try_receive_control(RECEIVE) {
                if let ServerControl::EditOutcome { op_id, outcome } = control {
                    outcomes.push((op_id, outcome));
                }
            }
            outcomes
        }
    }

    fn connected_world() -> (
        Residency<Air>,
        Arc<CompiledContent>,
        ServerSessions,
        [Peer; 3],
    ) {
        let pack = PackSource::parse(
            include_str!("../../../content/verdantor.base/manifest.json"),
            include_str!("../../../content/verdantor.base/definitions.json"),
        )
        .unwrap();
        let content = Arc::new(compile(&[pack]).unwrap());
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let three = NonZeroUsize::new(3).unwrap();
        let one = NonZeroUsize::MIN;
        let mut world = Residency::new(
            run,
            Arc::new(Air(Arc::clone(&content))),
            ResidencyLimits {
                max_interest_work: three,
                max_in_flight: three,
                max_resident_chunks: three,
                max_resident_bytes: RECEIVE.owned_bytes,
            },
        );
        let limits = SessionLimits {
            connections: three,
            subscriptions_per_connection: one,
            interest: InterestLimits {
                max_display_radius: 0,
                max_retention_extra: 0,
                max_input_halo: 0,
            },
            held_chunks_per_subscription: one,
            receive: RECEIVE,
            pending_payload_bytes: RECEIVE.owned_bytes,
            batch_max_age: WAIT,
            audit: AuditLimits::for_capacity(one, WAIT).unwrap(),
            cache: CacheLimits::for_capacity(one, WAIT).unwrap(),
        };
        let mut sessions = ServerSessions::new(limits);
        let admission = AdmissionGuard::new(three).unwrap();
        let acceptor = admission.acceptor();
        let peers = [12, 140, 268].map(|x| {
            let queue = QueueLimits {
                messages: NonZeroUsize::new(32).unwrap(),
                bytes: RECEIVE.owned_bytes,
            };
            let (mut client, server) = local_connection(LocalLimits {
                requests: queue,
                control: queue,
                chunks: queue,
            });
            let id = acceptor.accept(server).unwrap().session();
            let center = WorldPos::new(SpaceId(1), [x, 12, 12]);
            client
                .try_send(ClientControl::Subscribe {
                    subscription: SubscriptionId::new(id, NonZeroU64::MIN),
                    request: InterestRequest::new(
                        InterestVersion::new(NonZeroU64::MIN),
                        ChunkKey::containing(center),
                        0,
                        0,
                        0,
                        0,
                        InterestCapacity::new(1, 1, 1),
                    ),
                })
                .unwrap();
            Peer { client, id, center }
        });
        sessions.accept_queued(&admission.control());
        for _ in 0..3 {
            sessions.receive_requests(&mut world, 8, &mut Instant::now);
        }
        let jobs = world.load_requests(3).unwrap();
        assert_eq!(jobs.len(), 3);
        for job in jobs {
            world.complete(job.run(&mut ())).unwrap();
        }
        (world, content, sessions, peers)
    }

    // 容量为二且每三 tick 只回收一份回报时，持续重试的第三个会话须拿到下一空位。
    #[test]
    fn periodic_worker_completions_admit_the_third_session() {
        let (mut world, content, mut sessions, mut peers) = connected_world();
        let (mut scheduler, ready, release) = gated_scheduler();
        let ids = peers.each_ref().map(|peer| peer.id);
        let mut op_id = OpId::FIRST;
        let mut first_c_grant = None;
        let mut c_outcomes = Vec::new();
        for tick in 0..9 {
            for peer in &mut peers {
                peer.brush(&content, op_id);
            }
            scheduler.receive_requests(
                &mut sessions,
                &mut world,
                8,
                &mut Instant::now,
                None,
                false,
            );
            assert_eq!(scheduler.executor.accepted(), 2, "tick {tick}");
            assert_eq!(scheduler.executor.remaining(), 0, "tick {tick}");
            if tick == 0 {
                assert_eq!(ready.recv_timeout(WAIT).unwrap().session(), ids[0]);
            }
            if scheduler.last_admitted == Some(ids[2]) && first_c_grant.is_none() {
                first_c_grant = Some((tick, op_id));
            }
            if tick % 3 == 2 {
                release.send_timeout((), WAIT).unwrap();
                // 只有一个 worker，下一门闩到达前上一回报已进入真实执行器的结果队列。
                let next = ready.recv_timeout(WAIT).unwrap().session();
                if tick == 2 {
                    assert_eq!(next, ids[1]);
                }
            }
            scheduler
                .finish_one(&mut sessions, &mut world, None, false)
                .unwrap();
            assert_eq!(
                scheduler.executor.accepted(),
                if tick % 3 == 2 { 1 } else { 2 }
            );
            sessions.supply(&mut world, 16, &mut Instant::now);
            c_outcomes.extend(peers[2].outcomes());
            op_id = op_id.next().unwrap();
        }
        let (tick, granted) = first_c_grant.expect("持续重试的第三个会话未获得空位");
        assert_eq!(tick, 3);
        assert_eq!(c_outcomes.len(), 9);
        assert!(c_outcomes.iter().all(|&(op_id, outcome)| {
            if op_id == granted {
                matches!(outcome, EditOutcome::Applied { .. })
            } else {
                outcome == EditOutcome::Rejected(EditRejectReason::Backpressure)
            }
        }));
        assert!(c_outcomes.windows(2).all(|pair| pair[0].0 < pair[1].0));
        drop((ready, release));
        scheduler.shutdown().unwrap();
    }

    // 优先轮被同步编辑用完请求预算时，空位留给下一轮普通轮转访问到的后台请求。
    #[test]
    fn a_vacant_slot_does_not_pin_the_request_budget_to_a_sync_sender() {
        let (mut world, content, mut sessions, [mut a, mut b, mut c]) = connected_world();
        let (mut scheduler, ready, release) = gated_scheduler();
        let mut receive = |scheduler: &mut EditScheduler| {
            scheduler.receive_requests(
                &mut sessions,
                &mut world,
                REQUESTS_PER_TICK,
                &mut Instant::now,
                None,
                false,
            );
            sessions.supply(&mut world, 16, &mut Instant::now);
        };
        b.brush(&content, OpId::FIRST);
        receive(&mut scheduler);
        assert_eq!(ready.recv_timeout(WAIT).unwrap().session(), b.id);
        assert_eq!(scheduler.executor.remaining(), 1);

        let mut c_op = OpId::FIRST;
        for a_op in [OpId::FIRST, OpId::FIRST.next().unwrap()] {
            for _ in 0..REQUESTS_PER_TICK {
                c.client
                    .try_send(ClientControl::SubmitEdit(EditCommand::remove_voxel(
                        c_op,
                        c.center,
                        voxel::ColumnKind::Block,
                        Precondition::None,
                    )))
                    .unwrap();
                c_op = c_op.next().unwrap();
            }
            a.brush(&content, a_op);
            receive(&mut scheduler);
            if a_op == OpId::FIRST {
                assert_eq!(scheduler.executor.remaining(), 1);
                assert_eq!(
                    a.outcomes(),
                    [(a_op, EditOutcome::Rejected(EditRejectReason::Backpressure))]
                );
                let outcomes = c.outcomes();
                assert_eq!(outcomes.len(), REQUESTS_PER_TICK);
                assert!(
                    outcomes
                        .iter()
                        .all(|&(_, outcome)| outcome == EditOutcome::NoChange)
                );
            }
        }
        assert_eq!(scheduler.executor.remaining(), 0);
        assert_eq!(scheduler.last_admitted, Some(a.id));
        drop((ready, release));
        scheduler.shutdown().unwrap();
    }
}
