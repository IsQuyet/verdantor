//! 客户端固定步输入流：有界发送记录与依据权威进度的预测回放。

use std::{
    collections::VecDeque,
    num::{NonZeroU64, NonZeroUsize},
};

use character::{MoveError, Pose, WalkIntent, WalkOutcome, Walker};
use net::{
    ClientControl, MotionBatch, MotionPose, MotionProgress, MotionRejection, MotionStream,
    MovementSwitch, MovementSwitchOutcome, SendRejected,
};
use query::TerrainChunk;
use space::ChunkKey;
use world_state::{CommitPoint, WorldRun};

use super::{
    motion::{MotionQueueError, MotionReplay},
    outbound::SendProgress,
    session::{ClientSession, ConnectionStatus, Link, PendingMovementSwitch},
};
use crate::{ClientFault, GroupId, SyncState};

#[derive(Debug, Clone, Copy, Default)]
enum Phase {
    #[default]
    Dormant,
    SendSpawn,
    AwaitSpawn,
    Flying,
    Running {
        progress: MotionProgress,
        window: NonZeroU64,
    },
}

struct Entry {
    tick: NonZeroU64,
    intent: WalkIntent,
    sent: bool,
}

pub(super) struct MotionState {
    walker: Walker,
    capacity: NonZeroUsize,
    phase: Phase,
    entries: VecDeque<Entry>,
    prediction: Option<Pose>,
    rejection: Option<MotionRejection>,
}

impl MotionState {
    fn new(walker: Walker, capacity: NonZeroUsize) -> Self {
        Self {
            walker,
            capacity,
            phase: Phase::Dormant,
            entries: VecDeque::new(),
            prediction: None,
            rejection: None,
        }
    }

    fn is_walking(&self) -> bool {
        matches!(self.phase, Phase::Running { .. })
    }

    fn can_request_walk_near(&self) -> bool {
        matches!(self.phase, Phase::Dormant | Phase::Flying)
    }

    fn prepare_switch(&mut self) {
        self.entries.clear();
        self.prediction = None;
        self.rejection = None;
    }

    fn enter_flying(&mut self) {
        self.prepare_switch();
        self.phase = Phase::Flying;
    }

    fn enter_walking(
        &mut self,
        run: WorldRun,
        sampled: MotionPose,
        future_ticks: NonZeroU64,
    ) -> Result<(), ClientFault> {
        if sampled.terrain_at.run() != run {
            return Err(ClientFault::UnexpectedMotion);
        }
        let progress =
            MotionProgress::new(sampled.tick, sampled).ok_or(ClientFault::UnexpectedMotion)?;
        self.prepare_switch();
        self.phase = Phase::Running {
            progress,
            window: future_ticks,
        };
        Ok(())
    }

    fn receive(&mut self, run: WorldRun, update: MotionStream) -> Result<(), ClientFault> {
        match (self.phase, update) {
            (
                Phase::AwaitSpawn,
                MotionStream::Spawned {
                    sampled,
                    future_ticks,
                },
            ) if sampled.terrain_at.run() == run => {
                self.phase = Phase::Running {
                    progress: MotionProgress::new(sampled.tick, sampled)
                        .ok_or(ClientFault::UnexpectedMotion)?,
                    window: future_ticks,
                };
            }
            (Phase::AwaitSpawn, MotionStream::SpawnRejected(reason)) => {
                self.phase = Phase::Dormant;
                self.rejection = Some(reason);
            }
            (
                Phase::Running {
                    progress: previous,
                    window,
                },
                MotionStream::Progress(progress),
            ) if progresses(previous, progress) => {
                self.phase = Phase::Running { progress, window };
                // 此前的槽全部结束，尚未送达的意图也不能重新编号追赶。
                while self
                    .entries
                    .front()
                    .is_some_and(|entry| entry.tick <= progress.through_tick())
                {
                    self.entries.pop_front();
                }
            }
            _ => return Err(ClientFault::UnexpectedMotion),
        }
        Ok(())
    }

    fn progress(&self) -> Option<MotionProgress> {
        match self.phase {
            Phase::Running { progress, .. } => Some(progress),
            _ => None,
        }
    }

    fn queue(&mut self, target: NonZeroU64, intent: WalkIntent) -> Result<(), MotionQueueError> {
        let Phase::Running { progress, window } = self.phase else {
            return Err(MotionQueueError::AwaitingSpawn);
        };
        let through = progress.through_tick();
        if target <= through
            || target.get() - through.get() > window.get()
            || usize::try_from(target.get() - through.get())
                .map_or(true, |distance| distance > self.capacity.get())
            || self
                .entries
                .back()
                .is_some_and(|entry| entry.tick >= target)
        {
            return Err(MotionQueueError::TargetTick);
        }
        self.entries.push_back(Entry {
            tick: target,
            intent,
            sent: false,
        });
        Ok(())
    }

    fn outbound(&self) -> Result<Option<ClientControl>, ClientFault> {
        if matches!(self.phase, Phase::SendSpawn) {
            return Ok(Some(ClientControl::SpawnCharacter));
        }
        let mut unsent = self.entries.iter().skip_while(|entry| entry.sent);
        let Some(first) = unsent.next() else {
            return Ok(None);
        };
        let mut intents = vec![first.intent];
        let mut previous = first.tick;
        for entry in unsent {
            if previous.checked_add(1) != Some(entry.tick) {
                break;
            }
            intents.push(entry.intent);
            previous = entry.tick;
        }
        let batch = MotionBatch::new(first.tick, intents.into_boxed_slice())
            .map_err(|_| ClientFault::UnexpectedMotion)?;
        Ok(Some(ClientControl::MoveCharacterBatch(batch)))
    }

    fn mark_sent(&mut self, through: Option<NonZeroU64>) {
        if let Some(through) = through {
            for entry in self
                .entries
                .iter_mut()
                .take_while(|entry| entry.tick <= through)
            {
                entry.sent = true;
            }
        } else {
            self.phase = Phase::AwaitSpawn;
        }
    }

    fn replay<'a>(
        &mut self,
        terrain_at: Option<CommitPoint>,
        idle_lookahead: u64,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionReplay, MoveError> {
        let Phase::Running { progress, window } = self.phase else {
            return Ok(MotionReplay::AwaitingAuthority);
        };
        let base = progress.sampled();
        if !terrain_at.is_some_and(|at| {
            at.compare(base.terrain_at)
                .is_ok_and(|order| !order.is_lt())
        }) {
            return Ok(MotionReplay::AwaitingTerrain(base.terrain_at));
        }
        let mut pose = base.pose;
        // 结束水位之前没有成功求解的槽不补积分。未来无输入的槽与宿主一样用空意图推进。
        let through = progress.through_tick();
        let bounded_lead = idle_lookahead
            .min(window.get())
            .min(u64::try_from(self.capacity.get()).unwrap_or(u64::MAX));
        let frontier = through
            .saturating_add(bounded_lead)
            .max(self.entries.back().map_or(through, |entry| entry.tick));
        let mut entries = self.entries.iter().peekable();
        for completed in through.get()..frontier.get() {
            let intent = entries
                .next_if(|entry| entry.tick.get() == completed + 1)
                .map_or(WalkIntent::IDLE, |entry| entry.intent);
            pose = match self.walker.step(pose, intent, &mut lookup)? {
                WalkOutcome::Resolved(pose) => pose,
                WalkOutcome::NotReady { key } => return Ok(MotionReplay::NotReady(key)),
                WalkOutcome::InitiallyIntersecting => {
                    return Ok(MotionReplay::InitiallyIntersecting);
                }
            };
        }
        self.prediction = Some(pose);
        Ok(MotionReplay::Resolved(pose))
    }
}

fn progresses(previous: MotionProgress, next: MotionProgress) -> bool {
    let start = previous.sampled();
    let end = next.sampled();
    next.through_tick() > previous.through_tick()
        && (end == start
            || (end.tick > previous.through_tick()
                && end
                    .terrain_at
                    .compare(start.terrain_at)
                    .is_ok_and(|order| !order.is_lt())))
}

impl ClientSession {
    /// 最近成功回放的完整姿势。断开后保留最近权威姿势。
    #[must_use]
    pub fn motion_prediction(&self) -> Option<Pose> {
        self.motion.as_ref()?.prediction
    }

    /// 取走最近一次权威出生拒绝原因。
    pub fn take_motion_rejection(&mut self) -> Option<MotionRejection> {
        self.motion.as_mut()?.rejection.take()
    }

    /// 请求在同一连接内切换运动方式，旧编辑入可靠控制流后才发送切换请求。
    ///
    /// 每个请求必须与当前权威模式匹配；上一切换结果取走前不接纳下一请求。
    ///
    /// # Errors
    ///
    /// 连接已结束、运动流未启用、切换尚未完成或请求方向与当前模式不符时返回错误。
    pub fn request_movement_switch(
        &mut self,
        request: MovementSwitch,
    ) -> Result<(), MotionQueueError> {
        if self.status() != ConnectionStatus::Online {
            return Err(MotionQueueError::Closed);
        }
        if self.movement_switch.is_some() || self.movement_switch_outcome.is_some() {
            return Err(MotionQueueError::SwitchPending);
        }
        let motion = self.motion.as_mut().ok_or(MotionQueueError::NotEnabled)?;
        let allowed = match request {
            MovementSwitch::Fly => motion.is_walking(),
            MovementSwitch::WalkNear { .. } => motion.can_request_walk_near(),
        };
        if !allowed {
            return Err(MotionQueueError::InvalidSwitch);
        }
        motion.prepare_switch();
        self.movement_switch = Some(PendingMovementSwitch {
            request,
            sent: false,
        });
        Ok(())
    }

    /// 当前是否仍在等待宿主完成运动方式切换。
    #[must_use]
    pub fn movement_switch_pending(&self) -> bool {
        self.movement_switch.is_some()
    }

    /// 一次性取走宿主对最近一次运动方式切换的终态结果。
    pub fn take_movement_switch_outcome(&mut self) -> Option<MovementSwitchOutcome> {
        self.movement_switch_outcome.take()
    }

    pub(super) fn clear_motion(&mut self) {
        if let Some(motion) = &mut self.motion {
            motion.entries.clear();
            motion.prediction = motion.progress().map(|progress| progress.sampled().pose);
        }
    }

    /// 启用宿主 tick 编号的有界运动流，暂不发出出生请求。
    ///
    /// # Errors
    ///
    /// 连接不在线或已经启用运动流时返回错误。
    pub fn enable_motion_stream(
        &mut self,
        walker: Walker,
        capacity: NonZeroUsize,
    ) -> Result<(), MotionQueueError> {
        if self.status() != ConnectionStatus::Online {
            return Err(MotionQueueError::Closed);
        }
        if self.motion.is_some() {
            return Err(MotionQueueError::AlreadyEnabled);
        }
        self.motion = Some(MotionState::new(walker, capacity));
        Ok(())
    }

    /// 在批准兴趣后请求安全出生。已经请求或成功出生时不重复发送。
    ///
    /// # Errors
    ///
    /// 连接关闭或尚未启用定时流时返回错误。
    pub fn request_motion_spawn(&mut self) -> Result<(), MotionQueueError> {
        if self.status() != ConnectionStatus::Online {
            return Err(MotionQueueError::Closed);
        }
        if self.movement_switch.is_some() {
            return Err(MotionQueueError::SwitchPending);
        }
        let motion = self.motion.as_mut().ok_or(MotionQueueError::NotEnabled)?;
        if matches!(motion.phase, Phase::Dormant) {
            motion.phase = Phase::SendSpawn;
        }
        Ok(())
    }

    /// 排队一个有效未来槽；本地顺序严格递增，传输背压不改变目标 tick。
    ///
    /// # Errors
    ///
    /// 连接不可用、尚未出生、目标越过宿主或本地窗口、顺序无效时拒绝。
    pub fn queue_motion_at(
        &mut self,
        target: NonZeroU64,
        intent: WalkIntent,
    ) -> Result<(), MotionQueueError> {
        if self.status() != ConnectionStatus::Online {
            return Err(MotionQueueError::Closed);
        }
        if self.movement_switch.is_some() {
            return Err(MotionQueueError::SwitchPending);
        }
        self.motion
            .as_mut()
            .ok_or(MotionQueueError::NotEnabled)?
            .queue(target, intent)
    }

    /// 最近验证的权威进度，可用于计划之后仍开放的输入槽。
    #[must_use]
    pub fn motion_stream_progress(&self) -> Option<MotionProgress> {
        self.motion.as_ref()?.progress()
    }

    /// 宿主接纳窗口；客户端可根据呈现与模拟节拍选择更短的提前量。
    #[must_use]
    pub fn motion_stream_window(&self) -> Option<NonZeroU64> {
        match self.motion.as_ref()?.phase {
            Phase::Running { window, .. } => Some(window),
            _ => None,
        }
    }

    /// 在一个确认切点上预测尚有效的固定步；缺少几何时保留此前完整结果。
    ///
    /// 回放覆盖在途输入，且至少从权威水位向前推演 `idle_lookahead` 步（受双方输入窗口限制）。
    /// 无输入的未来步采用空意图，只供本地预测，不进入传输队列。
    ///
    /// # Errors
    ///
    /// 共享行走规则未能求解时返回原诊断。
    pub fn replay_motion_stream<'a>(
        &mut self,
        group: GroupId,
        idle_lookahead: u64,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionReplay, MoveError> {
        if self.movement_switch.is_some() {
            return Ok(MotionReplay::AwaitingAuthority);
        }
        let Some(motion) = &mut self.motion else {
            return Ok(MotionReplay::AwaitingAuthority);
        };
        let view = self.groups.get(&group).and_then(|group| {
            let view = group.replica.confirmed();
            (group.replica.state() == SyncState::Following
                && group.replica.subscription() == view.subscription())
            .then_some(view)
        });
        motion.replay(view.and_then(|view| view.at()), idle_lookahead, |key| {
            let view = view?;
            let terrain = lookup(key)?;
            terrain
                .matches_confirmed(|source| view.snapshot(source))
                .then_some(terrain)
        })
    }

    pub(super) fn receive_movement_switch(
        &mut self,
        outcome: MovementSwitchOutcome,
    ) -> Result<(), ClientFault> {
        let pending = self
            .movement_switch
            .as_ref()
            .filter(|pending| pending.sent)
            .ok_or(ClientFault::UnexpectedMotion)?;
        match (pending.request, outcome) {
            (MovementSwitch::Fly, MovementSwitchOutcome::Flying) => self
                .motion
                .as_mut()
                .ok_or(ClientFault::UnexpectedMotion)?
                .enter_flying(),
            (
                MovementSwitch::WalkNear { .. },
                MovementSwitchOutcome::Walking {
                    sampled,
                    future_ticks,
                },
            ) => self
                .motion
                .as_mut()
                .ok_or(ClientFault::UnexpectedMotion)?
                .enter_walking(self.run, sampled, future_ticks)?,
            (MovementSwitch::WalkNear { .. }, MovementSwitchOutcome::WalkRejected(_)) => {
                if !self
                    .motion
                    .as_ref()
                    .is_some_and(MotionState::can_request_walk_near)
                {
                    return Err(ClientFault::UnexpectedMotion);
                }
            }
            _ => return Err(ClientFault::UnexpectedMotion),
        }
        self.movement_switch = None;
        self.movement_switch_outcome = Some(outcome);
        Ok(())
    }

    pub(super) fn receive_motion_stream(
        &mut self,
        update: MotionStream,
    ) -> Result<(), ClientFault> {
        self.motion
            .as_mut()
            .ok_or(ClientFault::UnexpectedMotion)?
            .receive(self.run, update)?;
        #[cfg(feature = "profiling")]
        if let Some(progress) = self.motion_stream_progress() {
            tracing::info!(target: "verdantor::profiling", session = ?self.session,
                through_tick = progress.through_tick().get(), pose_tick = progress.sampled().tick.get(),
                "replica.motion.stream_ack");
        }
        Ok(())
    }

    pub(super) fn send_motion_stream(&mut self) -> Result<SendProgress, ClientFault> {
        if self.movement_switch.is_some() {
            return Ok(SendProgress::Idle);
        }
        let Some(motion) = &mut self.motion else {
            return Ok(SendProgress::Idle);
        };
        let Some(control) = motion.outbound()? else {
            return Ok(SendProgress::Idle);
        };
        let Link::Online(transport) = &mut self.link else {
            return Ok(SendProgress::Idle);
        };
        let through = match &control {
            ClientControl::MoveCharacterBatch(batch) => Some(batch.last_tick()),
            _ => None,
        };
        #[cfg(feature = "profiling")]
        let first = match &control {
            ClientControl::MoveCharacterBatch(batch) => Some(batch.first_tick().get()),
            _ => None,
        };
        match transport.try_send(control) {
            Ok(()) => {
                motion.mark_sent(through);
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", session = ?self.session,
                    first_tick = ?first, last_tick = ?through, "replica.motion.stream_sent");
                Ok(SendProgress::Sent)
            }
            Err(SendRejected::Full(_)) => Ok(SendProgress::Blocked),
            Err(SendRejected::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => {
                self.link = Link::Disconnected;
                Ok(SendProgress::Idle)
            }
        }
    }
}
