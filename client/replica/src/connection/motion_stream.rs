//! 客户端固定步输入流：有界发送记录与依据权威进度的预测回放。

use std::{
    collections::VecDeque,
    num::{NonZeroU64, NonZeroUsize},
};

use character::{MoveError, Pose, WalkIntent, WalkOutcome, Walker};
use net::{
    ClientControl, MotionBatch, MotionProgress, MotionRejection, MotionStream, SendRejected,
};
use query::TerrainChunk;
use space::ChunkKey;
use world_state::{CommitPoint, WorldRun};

use super::{
    motion::{MotionQueueError, MotionReplay},
    outbound::SendProgress,
    session::{ClientSession, ConnectionStatus, Link},
};
use crate::{ClientFault, GroupId, SyncState};

#[derive(Debug, Clone, Copy, Default)]
enum Phase {
    #[default]
    Dormant,
    SendSpawn,
    AwaitSpawn,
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

pub(super) struct TimedMotion {
    walker: Walker,
    capacity: NonZeroUsize,
    phase: Phase,
    entries: VecDeque<Entry>,
    prediction: Option<Pose>,
    rejection: Option<MotionRejection>,
}

impl TimedMotion {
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
        if self.entries.len() >= self.capacity.get() {
            return Err(MotionQueueError::Full);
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
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionReplay, MoveError> {
        let Some(progress) = self.progress() else {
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
        // 已结束但没有成功求解的槽不补积分；只模拟水位后的有效槽和其中的静止间隔。
        let mut cursor = progress.through_tick().get();
        for entry in &self.entries {
            for tick in cursor + 1..=entry.tick.get() {
                let intent = if tick == entry.tick.get() {
                    entry.intent
                } else {
                    WalkIntent::IDLE
                };
                pose = match self.walker.step(pose, intent, &mut lookup)? {
                    WalkOutcome::Resolved(pose) => pose,
                    WalkOutcome::NotReady { key } => return Ok(MotionReplay::NotReady(key)),
                    WalkOutcome::InitiallyIntersecting => {
                        return Ok(MotionReplay::InitiallyIntersecting);
                    }
                };
            }
            cursor = entry.tick.get();
        }
        self.prediction = Some(pose);
        Ok(MotionReplay::Resolved(pose))
    }

    pub(super) const fn prediction(&self) -> Option<Pose> {
        self.prediction
    }

    pub(super) fn take_rejection(&mut self) -> Option<MotionRejection> {
        self.rejection.take()
    }

    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.prediction = self.progress().map(|progress| progress.sampled().pose);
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
    /// 启用宿主 tick 编号的有界运动流，暂不发出出生请求。
    ///
    /// # Errors
    ///
    /// 连接不在线或已经选择运动模式时返回错误。
    pub fn enable_motion_stream(
        &mut self,
        walker: Walker,
        capacity: NonZeroUsize,
    ) -> Result<(), MotionQueueError> {
        if self.status() != ConnectionStatus::Online {
            return Err(MotionQueueError::Closed);
        }
        if self.motion.is_some() || self.timed_motion.is_some() {
            return Err(MotionQueueError::AlreadyEnabled);
        }
        self.timed_motion = Some(TimedMotion::new(walker, capacity));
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
        let motion = self
            .timed_motion
            .as_mut()
            .ok_or(MotionQueueError::NotEnabled)?;
        if matches!(motion.phase, Phase::Dormant) {
            motion.phase = Phase::SendSpawn;
        }
        Ok(())
    }

    /// 排队一个有效未来槽；本地顺序严格递增，传输背压不改变目标 tick。
    ///
    /// # Errors
    ///
    /// 连接不可用、尚未出生、目标越界或本地窗口已满时拒绝。
    pub fn queue_motion_at(
        &mut self,
        target: NonZeroU64,
        intent: WalkIntent,
    ) -> Result<(), MotionQueueError> {
        if self.status() != ConnectionStatus::Online {
            return Err(MotionQueueError::Closed);
        }
        self.timed_motion
            .as_mut()
            .ok_or(MotionQueueError::NotEnabled)?
            .queue(target, intent)
    }

    /// 最近验证的权威进度，可用于计划之后仍开放的输入槽。
    #[must_use]
    pub fn motion_stream_progress(&self) -> Option<MotionProgress> {
        self.timed_motion.as_ref()?.progress()
    }

    /// 宿主接纳窗口；客户端可根据呈现与模拟节拍选择更短的提前量。
    #[must_use]
    pub fn motion_stream_window(&self) -> Option<NonZeroU64> {
        match self.timed_motion.as_ref()?.phase {
            Phase::Running { window, .. } => Some(window),
            _ => None,
        }
    }

    /// 在一个确认切点上预测尚有效的固定步；缺少几何时保留此前完整结果。
    ///
    /// # Errors
    ///
    /// 共享行走规则未能求解时返回原诊断。
    pub fn replay_motion_stream<'a>(
        &mut self,
        group: GroupId,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionReplay, MoveError> {
        let Some(motion) = &mut self.timed_motion else {
            return Ok(MotionReplay::AwaitingAuthority);
        };
        let view = self.groups.get(&group).and_then(|group| {
            let view = group.replica.confirmed();
            (group.replica.state() == SyncState::Following
                && group.replica.subscription() == view.subscription())
            .then_some(view)
        });
        motion.replay(view.and_then(|view| view.at()), |key| {
            let view = view?;
            let terrain = lookup(key)?;
            terrain
                .matches_confirmed(|source| view.snapshot(source))
                .then_some(terrain)
        })
    }

    pub(super) fn receive_motion_stream(
        &mut self,
        update: MotionStream,
    ) -> Result<(), ClientFault> {
        self.timed_motion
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
        let Some(motion) = &mut self.timed_motion else {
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
