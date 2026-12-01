use std::{
    cmp::Ordering,
    collections::VecDeque,
    num::{NonZeroU64, NonZeroUsize},
};

use character::{MoveError, Pose, WalkIntent, WalkOutcome, Walker};
use net::{
    ClientControl, MotionInput, MotionRejection, MotionResponse, MotionSnapshot, SendRejected,
};
use query::TerrainChunk;
use space::ChunkKey;
use world_state::{CommitPoint, WorldRun};

use super::{
    outbound::SendProgress,
    session::{ClientSession, ConnectionStatus, Link},
};
use crate::{ClientFault, GroupId, SyncState};

/// 本地行走输入无法进入会话的原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MotionQueueError {
    /// 连接已结束。
    #[error("连接已结束")]
    Closed,
    /// 本连接已有运动预测状态。
    #[error("连接已启用运动预测")]
    AlreadyEnabled,
    /// 本连接未启用运动预测。
    #[error("连接尚未启用运动预测")]
    NotEnabled,
    /// 待确认输入窗口已经满了。
    #[error("待确认运动输入已达窗口上限")]
    Full,
    /// 正等待当前连接的权威出生。
    #[error("尚未取得权威出生")]
    AwaitingSpawn,
    /// 目标槽已结束、超过窗口或未严格递增。
    #[error("目标运动 tick 不在可接纳窗口或顺序无效")]
    TargetTick,
    /// 输入编号已耗尽。
    #[error("运动输入编号已耗尽")]
    Exhausted,
}

/// 执行一次完整预测回放的状态。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionReplay {
    /// 尚无可信的权威姿势。
    AwaitingAuthority,
    /// 当前组尚未确认到权威姿势所用的地形切点。
    AwaitingTerrain(CommitPoint),
    /// 仍有一个必要区块缺少同版本碰撞形状。
    NotReady(ChunkKey),
    /// 校正或回放起点已与地形相交。
    InitiallyIntersecting,
    /// 整个窗口重放完成，预测姿势可采用。
    Resolved(Pose),
}

pub(super) struct Motion {
    walker: Walker,
    capacity: NonZeroUsize,
    intents: VecDeque<WalkIntent>,
    on_wire: bool,
    authority: Option<MotionSnapshot>,
    prediction: Option<Pose>,
    rejected: Option<MotionRejection>,
}

impl Motion {
    fn new(walker: Walker, capacity: NonZeroUsize) -> Self {
        Self {
            walker,
            capacity,
            intents: VecDeque::new(),
            on_wire: false,
            authority: None,
            prediction: None,
            rejected: None,
        }
    }

    fn next_sequence(&self) -> Option<NonZeroU64> {
        match self.authority.and_then(|state| state.through_input) {
            Some(sequence) => sequence.checked_add(1),
            None => Some(NonZeroU64::MIN),
        }
    }

    fn queue(&mut self, intent: WalkIntent) -> Result<(), MotionQueueError> {
        if self.intents.len() >= self.capacity.get() {
            return Err(MotionQueueError::Full);
        }
        let offset = u64::try_from(self.intents.len()).map_err(|_| MotionQueueError::Exhausted)?;
        if self
            .next_sequence()
            .and_then(|next| next.checked_add(offset))
            .is_none()
        {
            return Err(MotionQueueError::Exhausted);
        }
        self.intents.push_back(intent);
        Ok(())
    }

    fn outbound(&self) -> Option<MotionInput> {
        if self.on_wire {
            return None;
        }
        Some(MotionInput {
            sequence: self.next_sequence()?,
            intent: *self.intents.front()?,
        })
    }

    fn receive(&mut self, run: WorldRun, response: MotionResponse) -> Result<(), ClientFault> {
        let expected = self
            .next_sequence()
            .filter(|_| self.on_wire)
            .ok_or(ClientFault::UnexpectedMotion)?;
        match response {
            MotionResponse::Applied(state)
                if state.through_input == Some(expected)
                    && state.terrain_at.run() == run
                    && self.authority.is_none_or(|prior| {
                        state.tick > prior.tick
                            && state
                                .terrain_at
                                .compare(prior.terrain_at)
                                .is_ok_and(|order| order != Ordering::Less)
                    }) =>
            {
                self.authority = Some(state);
                self.intents.pop_front();
            }
            MotionResponse::Rejected { sequence, reason } if sequence == expected => {
                self.rejected = Some(reason);
                self.clear_unconfirmed();
            }
            _ => return Err(ClientFault::UnexpectedMotion),
        }
        self.on_wire = false;
        Ok(())
    }

    fn clear_unconfirmed(&mut self) {
        self.intents.clear();
        self.on_wire = false;
        self.prediction = self.authority.map(|state| state.pose);
    }

    fn replay<'a>(
        &mut self,
        terrain_at: Option<CommitPoint>,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionReplay, MoveError> {
        let Some(authority) = self.authority else {
            return Ok(MotionReplay::AwaitingAuthority);
        };
        if !terrain_at.is_some_and(|at| {
            at.compare(authority.terrain_at)
                .is_ok_and(|order| order != Ordering::Less)
        }) {
            return Ok(MotionReplay::AwaitingTerrain(authority.terrain_at));
        }
        let mut pose = authority.pose;
        for &intent in &self.intents {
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

impl ClientSession {
    /// 启用本连接的运动预测。步长和行走规则由调用方与服务端装配一致。
    ///
    /// # Errors
    ///
    /// 连接已关闭或已启用时拒绝，不替换现有队列。
    pub fn enable_motion(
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
        self.motion = Some(Motion::new(walker, capacity));
        Ok(())
    }

    /// 排队一个本地固定步意图。窗口包含已发送但尚未确认的输入。
    ///
    /// # Errors
    ///
    /// 连接结束、未启用、窗口已满或编号耗尽时不接受输入。
    pub fn queue_motion(&mut self, intent: WalkIntent) -> Result<(), MotionQueueError> {
        if self.status() != ConnectionStatus::Online {
            return Err(MotionQueueError::Closed);
        }
        self.motion
            .as_mut()
            .ok_or(MotionQueueError::NotEnabled)?
            .queue(intent)
    }

    /// 最近已接收并验证的权威姿势，可能尚未具备可回放的本地地形。
    #[must_use]
    pub fn motion_authority(&self) -> Option<MotionSnapshot> {
        self.motion.as_ref()?.authority
    }

    /// 最近成功回放的完整姿势；拒绝和断开时回到最后权威姿势。
    #[must_use]
    pub fn motion_prediction(&self) -> Option<Pose> {
        match &self.timed_motion {
            Some(motion) => motion.prediction(),
            None => self.motion.as_ref()?.prediction,
        }
    }

    /// 取走最近一次拒绝原因。拒绝丢弃此前缀之后的本地预期输入。
    pub fn take_motion_rejection(&mut self) -> Option<MotionRejection> {
        match &mut self.timed_motion {
            Some(motion) => motion.take_rejection(),
            None => self.motion.as_mut()?.rejected.take(),
        }
    }

    /// 在当前组已确认、且不早于权威切点的地形上，重放所有尚未确认的输入。
    ///
    /// 同一次回放仅读一份完整确认视图。所需索引不存在、版本不符或求解失败时，
    /// 保留此前完整预测，调用方可准备几何后在后续更新重试。
    ///
    /// # Errors
    ///
    /// 未启用时返回空等待状态；共享行走规则出错时返回原诊断。
    pub fn replay_motion<'a>(
        &mut self,
        group: GroupId,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionReplay, MoveError> {
        let Some(motion) = &mut self.motion else {
            return Ok(MotionReplay::AwaitingAuthority);
        };
        let view = self.groups.get(&group).and_then(|group| {
            let view = group.replica.confirmed();
            (group.replica.state() == SyncState::Following
                && group.replica.subscription() == view.subscription())
            .then_some(view)
        });
        let terrain_at = view.and_then(|view| view.at());
        #[cfg(feature = "profiling")]
        let _replay = tracing::info_span!(target: "verdantor::profiling", "replica.motion.replay",
            session = ?self.session, pending = motion.intents.len(), terrain_at = ?terrain_at,
            through_input = ?motion.authority.and_then(|authority| authority.through_input))
        .entered();
        let result = motion.replay(terrain_at, |key| {
            let view = view?;
            let terrain = lookup(key)?;
            terrain
                .matches_confirmed(|source| view.snapshot(source))
                .then_some(terrain)
        });
        #[cfg(feature = "profiling")]
        match &result {
            Ok(MotionReplay::AwaitingTerrain(required)) => {
                tracing::info!(target: "verdantor::profiling", session = ?self.session,
                    required = ?required, reason = "confirmation", "replica.motion.wait");
            }
            Ok(MotionReplay::NotReady(key)) => {
                tracing::info!(target: "verdantor::profiling", session = ?self.session,
                    root = ?key, reason = "index", "replica.motion.wait");
            }
            _ => {}
        }
        result
    }

    pub(super) fn receive_motion(&mut self, response: MotionResponse) -> Result<(), ClientFault> {
        self.motion
            .as_mut()
            .ok_or(ClientFault::UnexpectedMotion)?
            .receive(self.run, response)?;
        #[cfg(feature = "profiling")]
        match response {
            MotionResponse::Applied(state) => {
                tracing::info!(target: "verdantor::profiling", session = ?self.session,
                    sequence = ?state.through_input, tick = state.tick.get(),
                    terrain_at = ?state.terrain_at, "replica.motion.ack");
            }
            MotionResponse::Rejected { sequence, reason } => {
                tracing::info!(target: "verdantor::profiling", session = ?self.session,
                    sequence = sequence.get(), ?reason, "replica.motion.reject");
            }
        }
        Ok(())
    }

    pub(super) fn clear_motion(&mut self) {
        if let Some(motion) = &mut self.timed_motion {
            motion.clear();
        }
        if let Some(motion) = &mut self.motion {
            motion.clear_unconfirmed();
        }
    }

    pub(super) fn send_motion(&mut self) -> Result<SendProgress, ClientFault> {
        if self.timed_motion.is_some() {
            return self.send_motion_stream();
        }
        let Some(motion) = &mut self.motion else {
            return Ok(SendProgress::Idle);
        };
        let Some(input) = motion.outbound() else {
            return Ok(SendProgress::Idle);
        };
        let Link::Online(transport) = &mut self.link else {
            return Ok(SendProgress::Idle);
        };
        match transport.try_send(ClientControl::MoveCharacter(input)) {
            Ok(()) => {
                motion.on_wire = true;
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", session = ?self.session,
                    sequence = input.sequence.get(), "replica.motion.sent");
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
