use std::{num::NonZeroUsize, sync::Arc, time::Instant};

use compute::{ComputeExecutor, ComputeTask, TaskEvent, TaskInput};
use crossbeam_channel::TryRecvError;
use edit::EditCommand;
use net::{EditOutcome, EditRejectReason, SessionId};
use rayon::ThreadPool;
use replication::{EditDispatch, EditTicket, PickDispatch, ServerSessions, map_edit_publish_error};
use storage::{CommitPackage, ReserveError, SaveHandle};
use world::{EditPublishError, FrozenWorldEdit, Residency, WorldEditCandidate};
use worldgen::Generator;

use crate::{
    ServerFault,
    motion_runtime::MotionRuntime,
    picking::{FrozenPick, PickProof},
};

const QUEUE: NonZeroUsize = NonZeroUsize::new(2).unwrap();
const INPUT_BYTES: usize = 64 << 20;
const SYNC_SAMPLES_PER_EDIT: u32 = 16;
const SYNC_SAMPLES_PER_TICK: u32 = 64;
const REQUESTS_PER_TICK: usize = 8;

struct Work {
    frozen: FrozenWorldEdit,
    ticket: EditTicket,
    retried: bool,
    selection: Option<SelectionWork>,
    #[cfg(test)]
    gate: Option<tests::WorkerGate>,
}

enum SelectionWork {
    Verify(Box<FrozenPick>),
    Recheck(PickProof),
}

struct Prepared {
    result: Result<WorldEditCandidate, EditPublishError>,
    retried: bool,
    pick: Option<PickProof>,
}

impl ComputeTask for Work {
    type Scratch = ();
    type Output = Option<Result<Prepared, EditRejectReason>>;

    fn execute(self, (): &mut ()) -> Self::Output {
        let proof = match self.selection {
            Some(SelectionWork::Verify(frozen)) => frozen.verify().map(Some),
            Some(SelectionWork::Recheck(proof)) => Ok(Some(proof)),
            None => Ok(None),
        };
        let prepared = proof.map(|pick| Prepared {
            result: prepare(self.frozen, self.ticket, "worker", self.retried),
            retried: self.retried,
            pick,
        });
        #[cfg(test)]
        if let Some(gate) = self.gate {
            gate.before_report(self.ticket);
        }
        Some(prepared)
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

pub(crate) struct EditGate<'a> {
    pub(crate) save: Option<&'a SaveHandle>,
    pub(crate) motion: &'a MotionRuntime,
    pub(crate) draining: bool,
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
        gate: &EditGate<'_>,
    ) {
        // 满载时，普通轮转继续分配请求预算；后台优先次序留到确有空位的轮次。
        // 优先权只使用一次：若本轮没有后台接纳，下一轮从普通请求起点继续扫描。
        let after = if !gate.draining && self.executor.remaining() > 0 {
            self.last_admitted.take()
        } else {
            None
        };
        let mut tick = EditTick::default();
        sessions.receive_requests_with_picks(
            world,
            budget,
            clock,
            after,
            |world, ticket, command, picked| {
                if gate.draining {
                    rejected(EditRejectReason::Backpressure)
                } else {
                    self.dispatch(world, ticket, command, picked.as_ref(), gate, &mut tick)
                }
            },
        );
    }

    fn dispatch<G: Generator + 'static>(
        &mut self,
        world: &mut Residency<G>,
        ticket: EditTicket,
        command: &EditCommand,
        picked: Option<&PickDispatch<'_>>,
        gate: &EditGate<'_>,
        tick: &mut EditTick,
    ) -> EditDispatch {
        if tick.requests == 0 {
            return rejected(EditRejectReason::Backpressure);
        }
        tick.requests -= 1;
        if gate.save.is_some_and(|save| save.status().fault.is_some()) {
            return rejected(EditRejectReason::SaveFault);
        }
        let selection = if let Some(picked) = picked {
            if self.executor.remaining() == 0 {
                return rejected(EditRejectReason::Backpressure);
            }
            match FrozenPick::capture(world, gate.motion, ticket.session(), picked) {
                Ok(frozen) => Some(SelectionWork::Verify(Box::new(frozen))),
                Err(reason) => return rejected(reason),
            }
        } else {
            None
        };
        let frozen = match world.freeze_edit(*command) {
            Ok(frozen) => frozen,
            Err(error) => return rejected(error.kind().into()),
        };
        let (samples, roots) = frozen.work_upper_bound();
        let samples = samples.max(1);
        // 任一完整邻域可能需要接触裁剪，即使只写一格也交给计算池。
        if selection.is_none()
            && roots == 0
            && samples <= SYNC_SAMPLES_PER_EDIT
            && samples <= tick.sync_samples
        {
            tick.sync_samples -= samples;
            EditDispatch::Ready(publish(
                world,
                prepare(frozen, ticket, "owner", false),
                gate.save,
                ticket,
            ))
        } else {
            let dispatch = self.submit(ticket, frozen, false, selection);
            if matches!(dispatch, EditDispatch::Deferred) {
                self.last_admitted = Some(ticket.session());
            }
            dispatch
        }
    }

    fn submit(
        &self,
        ticket: EditTicket,
        frozen: FrozenWorldEdit,
        retried: bool,
        selection: Option<SelectionWork>,
    ) -> EditDispatch {
        let pick_bytes = match &selection {
            Some(SelectionWork::Verify(frozen)) => frozen.payload_bytes(),
            Some(SelectionWork::Recheck(_)) | None => 0,
        };
        if frozen.payload_bytes().saturating_add(pick_bytes) > INPUT_BYTES {
            return rejected(EditRejectReason::Capacity);
        }
        let task = TaskInput::new(
            ticket,
            Work {
                frozen,
                ticket,
                retried,
                selection,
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
                let pick_current = match output.as_ref() {
                    Some(Ok(prepared)) => prepared.pick.as_ref().is_none_or(|pick| {
                        pick.is_current(world, |source| sessions.edit_allows(key, source))
                    }),
                    _ => true,
                };
                sessions.complete_edit(key, world, |world, command| {
                    let Prepared {
                        result,
                        retried,
                        pick,
                    } = match output {
                        Some(Ok(prepared)) => prepared,
                        Some(Err(reason)) => return rejected(reason),
                        None => return rejected(EditRejectReason::Backpressure),
                    };
                    if !pick_current {
                        return rejected(EditRejectReason::PreconditionFailed);
                    }
                    let outcome = publish(world, result, save, key);
                    if !draining
                        && !retried
                        && outcome == EditOutcome::Rejected(EditRejectReason::Conflict)
                    {
                        match world.freeze_edit(*command) {
                            Ok(frozen) => {
                                return self.submit(
                                    key,
                                    frozen,
                                    true,
                                    pick.map(SelectionWork::Recheck),
                                );
                            }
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
    use edit::{EditContent, EditMode, EditShape, OpId, Precondition, SphereBrush};
    use interaction::Action;
    use net::{
        ClientControl, ClientTransport, EditAim, InterestCapacity, InterestRequest,
        InterestVersion, LocalClient, LocalLimits, PickIntent, QueueLimits, ReceiveLimits,
        ServerControl, SubscriptionId, local_connection,
    };
    use query::{PickedContent, VoxelPick};
    use rayon::ThreadPoolBuilder;
    use replication::{AdmissionGuard, AuditLimits, CacheLimits, InterestLimits, SessionLimits};
    use space::{ChunkKey, Frame, RegionId, SpaceId, WorldPos};
    use voxel::{ChunkData, ChunkIndex, ColumnKind, Lookup, VoxelSample};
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

    fn subscribe(peer: &mut Peer, radius: u32, halo: u32, chunks: u64) {
        peer.client
            .try_send(ClientControl::Subscribe {
                subscription: SubscriptionId::new(peer.id, NonZeroU64::MIN),
                request: InterestRequest::new(
                    InterestVersion::new(NonZeroU64::MIN),
                    ChunkKey::containing(peer.center),
                    radius,
                    halo,
                    0,
                    0,
                    InterestCapacity::new(chunks, chunks, chunks),
                ),
            })
            .unwrap();
    }

    fn local_limits(bytes: NonZeroUsize) -> LocalLimits {
        let queue = QueueLimits {
            messages: NonZeroUsize::new(32).unwrap(),
            bytes,
        };
        LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        }
    }

    fn test_content() -> Arc<CompiledContent> {
        let pack = PackSource::parse(
            include_str!("../../../content/verdantor.base/manifest.json"),
            include_str!("../../../content/verdantor.base/definitions.json"),
        )
        .unwrap();
        Arc::new(compile(&[pack]).unwrap())
    }

    fn open_gate(motion: &MotionRuntime) -> EditGate<'_> {
        EditGate {
            save: None,
            motion,
            draining: false,
        }
    }

    fn connected_world() -> (
        Residency<Air>,
        Arc<CompiledContent>,
        ServerSessions,
        [Peer; 3],
    ) {
        let content = test_content();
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
            let (client, server) = local_connection(local_limits(RECEIVE.owned_bytes));
            let id = acceptor.accept(server).unwrap().session();
            let center = WorldPos::new(SpaceId(1), [x, 12, 12]);
            let mut peer = Peer { client, id, center };
            subscribe(&mut peer, 0, 0, 1);
            peer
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

    fn player_world(center: ChunkKey) -> (Residency<Air>, ServerSessions, Peer) {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(2)),
            epoch: RunEpoch::FIRST,
        };
        let count = NonZeroUsize::new(125).unwrap();
        let bytes = NonZeroUsize::new(64 << 20).unwrap();
        let one = NonZeroUsize::MIN;
        let mut world = Residency::new(
            run,
            Arc::new(Air(test_content())),
            ResidencyLimits {
                max_interest_work: count,
                max_in_flight: count,
                max_resident_chunks: count,
                max_resident_bytes: bytes,
            },
        );
        let mut sessions = ServerSessions::new(SessionLimits {
            connections: one,
            subscriptions_per_connection: one,
            interest: InterestLimits {
                max_display_radius: 1,
                max_retention_extra: 0,
                max_input_halo: 1,
            },
            held_chunks_per_subscription: count,
            receive: RECEIVE,
            pending_payload_bytes: bytes,
            batch_max_age: WAIT,
            audit: AuditLimits::for_capacity(count, WAIT).unwrap(),
            cache: CacheLimits::for_capacity(count, WAIT).unwrap(),
        });
        let admission = AdmissionGuard::new(one).unwrap();
        let (client, server) = local_connection(local_limits(bytes));
        let id = admission
            .acceptor()
            .accept_local_player(server)
            .unwrap()
            .session();
        sessions.accept_queued(&admission.control());
        let mut peer = Peer {
            client,
            id,
            center: center.origin(),
        };
        subscribe(&mut peer, 1, 1, 125);
        sessions.receive_requests(&mut world, 8, &mut Instant::now);
        let jobs = world.load_requests(count.get()).unwrap();
        assert_eq!(jobs.len(), count.get());
        for job in jobs {
            world.complete(job.run(&mut ())).unwrap();
        }
        (world, sessions, peer)
    }

    fn wait_for_outcome(
        scheduler: &EditScheduler,
        world: &mut Residency<Air>,
        sessions: &mut ServerSessions,
        peer: &mut Peer,
    ) -> EditOutcome {
        let start = Instant::now();
        loop {
            scheduler.finish_one(sessions, world, None, false).unwrap();
            sessions.supply(world, 16, &mut Instant::now);
            if let Some((_, outcome)) = peer.outcomes().first() {
                return *outcome;
            }
            assert!(start.elapsed() < WAIT, "宿主没有回报权威选取结果");
            std::thread::yield_now();
        }
    }

    // 背景准备时另一块新增的遮挡必须使旧点击失效，清除遮挡后同一视线可以正常编辑。
    #[test]
    fn picked_edit_rechecks_occlusion_before_the_publication_barrier() {
        let target = WorldPos::new(SpaceId(1), [20, 16, 16]);
        let occluder = WorldPos::new(SpaceId(1), [33, 16, 16]);
        let root = ChunkKey::containing(target);
        let (mut world, mut sessions, mut peer) = player_world(root);
        let (mut scheduler, ready, release) = gated_scheduler();
        let motion = MotionRuntime::new(world.run_id(), None);
        let gate = open_gate(&motion);
        let stone = world.content().block_id("verdantor:stone_cube").unwrap();
        let place = |pos| {
            EditCommand::place_voxel(
                OpId::FIRST,
                pos,
                EditContent::Block(stone),
                Precondition::None,
            )
        };
        let reserve = |_, _: &[_]| Ok::<_, std::convert::Infallible>(());
        world.apply_edit(&place(target), reserve).unwrap().unwrap();
        let click = |op_id| ClientControl::SubmitPickedEdit {
            op_id,
            intent: Box::new(PickIntent {
                aim: EditAim::LocalCamera {
                    frame: Frame::from(root),
                    eye: [34.5, 16.5, 16.5],
                    direction: [-1.0, 0.0, 0.0],
                },
                expected: VoxelPick {
                    target,
                    content: PickedContent::Block(stone),
                    place: Some(target.checked_offset([1, 0, 0]).unwrap()),
                },
                action: Action::RemoveCell,
            }),
        };
        peer.client.try_send(click(OpId::FIRST)).unwrap();
        scheduler.receive_requests(&mut sessions, &mut world, 8, &mut Instant::now, &gate);
        assert_eq!(ready.recv_timeout(WAIT).unwrap().session(), peer.id);
        world
            .apply_edit(&place(occluder), reserve)
            .unwrap()
            .unwrap();
        let at = world.published_at();
        release.send_timeout((), WAIT).unwrap();
        assert_eq!(
            wait_for_outcome(&scheduler, &mut world, &mut sessions, &mut peer),
            EditOutcome::Rejected(EditRejectReason::PreconditionFailed)
        );
        assert_eq!(world.published_at(), at);
        assert!(
            matches!(world.sample(target), Lookup::Known(sample) if sample.sample().block == stone)
        );
        assert!(
            matches!(world.sample(occluder), Lookup::Known(sample) if sample.sample().block == stone)
        );
        world
            .apply_edit(
                &EditCommand::remove_voxel(
                    OpId::FIRST,
                    occluder,
                    ColumnKind::Block,
                    Precondition::None,
                ),
                reserve,
            )
            .unwrap()
            .unwrap();
        peer.client
            .try_send(click(OpId::FIRST.next().unwrap()))
            .unwrap();
        scheduler.receive_requests(&mut sessions, &mut world, 8, &mut Instant::now, &gate);
        assert_eq!(ready.recv_timeout(WAIT).unwrap().session(), peer.id);
        release.send_timeout((), WAIT).unwrap();
        assert!(matches!(
            wait_for_outcome(&scheduler, &mut world, &mut sessions, &mut peer),
            EditOutcome::Applied { .. }
        ));
        assert!(
            matches!(world.sample(target), Lookup::Known(sample) if sample.sample() == VoxelSample::AIR)
        );
        scheduler.shutdown().unwrap();
    }

    // 容量为二且每三 tick 只回收一份回报时，持续重试的第三个会话须拿到下一空位。
    #[test]
    fn periodic_worker_completions_admit_the_third_session() {
        let (mut world, content, mut sessions, mut peers) = connected_world();
        let (mut scheduler, ready, release) = gated_scheduler();
        let motion = MotionRuntime::new(world.run_id(), None);
        let gate = open_gate(&motion);
        let ids = peers.each_ref().map(|peer| peer.id);
        let mut op_id = OpId::FIRST;
        let mut first_c_grant = None;
        let mut c_outcomes = Vec::new();
        for tick in 0..9 {
            for peer in &mut peers {
                peer.brush(&content, op_id);
            }
            scheduler.receive_requests(&mut sessions, &mut world, 8, &mut Instant::now, &gate);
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
        let motion = MotionRuntime::new(world.run_id(), None);
        let gate = open_gate(&motion);
        let mut receive = |scheduler: &mut EditScheduler| {
            scheduler.receive_requests(
                &mut sessions,
                &mut world,
                REQUESTS_PER_TICK,
                &mut Instant::now,
                &gate,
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
