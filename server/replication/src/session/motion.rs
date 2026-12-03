//! 会话内有序角色运动输入槽与控制回执交付。

use std::{collections::BTreeMap, num::NonZeroU64};

use character::WalkIntent;
use net::{
    EditAim, MotionBatch, MotionPose, MotionProgress, MotionRejection, MotionStream,
    MovementSwitch, MovementSwitchOutcome, SendRejected, ServerControl, ServerTransport, SessionId,
};
use space::{ChunkKey, Frame};

use super::owner::Session;
use crate::DisconnectReason;

pub(super) struct StreamState {
    phase: StreamPhase,
    last_advance_tick: Option<NonZeroU64>,
    intents: BTreeMap<u64, WalkIntent>,
    boundary: Option<MotionControl>,
    pending_progress: Option<MotionProgress>,
}

#[derive(Clone, Copy)]
enum StartSource {
    Initial,
    NearCamera { frame: Frame, eye: [f64; 3] },
}

enum StreamPhase {
    Starting(StartSource),
    Running {
        future_ticks: NonZeroU64,
        through_tick: NonZeroU64,
        sampled: MotionPose,
    },
    Stopping,
    Finished,
}

#[derive(Clone, Copy)]
enum MotionControl {
    Stream(MotionStream),
    Switch(MovementSwitchOutcome),
}

impl MotionControl {
    fn control(self) -> ServerControl {
        match self {
            Self::Stream(update) => ServerControl::CharacterStream(Box::new(update)),
            Self::Switch(outcome) => ServerControl::MovementSwitched(Box::new(outcome)),
        }
    }

    fn matches(self, returned: &ServerControl) -> bool {
        match (self, returned) {
            (Self::Stream(sent), ServerControl::CharacterStream(returned)) => sent == **returned,
            (Self::Switch(sent), ServerControl::MovementSwitched(returned)) => sent == **returned,
            _ => false,
        }
    }

    fn responsibility(self) -> MotionResponsibility {
        match self {
            Self::Stream(MotionStream::Progress(_)) => MotionResponsibility::Progress,
            Self::Stream(MotionStream::Spawned { .. } | MotionStream::SpawnRejected(_)) => {
                MotionResponsibility::Spawn
            }
            Self::Switch(_) => MotionResponsibility::Switch,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MotionResponsibility {
    Spawn,
    Switch,
    Progress,
}

impl StreamState {
    fn new(source: StartSource) -> Self {
        Self {
            phase: StreamPhase::Starting(source),
            last_advance_tick: None,
            intents: BTreeMap::new(),
            boundary: None,
            pending_progress: None,
        }
    }

    fn ingest(&mut self, batch: &MotionBatch) -> Result<(), DisconnectReason> {
        let StreamPhase::Running {
            future_ticks,
            through_tick,
            ..
        } = &self.phase
        else {
            return Err(DisconnectReason::InvalidRequest);
        };
        if matches!(self.boundary, Some(MotionControl::Switch(_))) {
            return Err(DisconnectReason::InvalidRequest);
        }
        let through = through_tick.get();
        let Some(first_future_tick) = through.checked_add(1) else {
            return Ok(());
        };
        let first = batch.first_tick().get();
        let last = batch.last_tick().get();
        let lower = first.max(first_future_tick);
        let upper = last.min(through.saturating_add(future_ticks.get()));
        if lower > upper {
            return Ok(());
        }
        let first_index = usize::try_from(lower - first)
            .map_err(|_| DisconnectReason::DeliveryInvariant("运动批偏移超出内存范围"))?;
        let included_len = usize::try_from(upper - lower + 1)
            .map_err(|_| DisconnectReason::DeliveryInvariant("运动批范围超出内存范围"))?;
        for (offset, intent) in batch
            .intents()
            .iter()
            .copied()
            .skip(first_index)
            .take(included_len)
            .enumerate()
        {
            let tick =
                lower
                    .checked_add(u64::try_from(offset).map_err(|_| {
                        DisconnectReason::DeliveryInvariant("运动批索引超出 tick 范围")
                    })?)
                    .ok_or(DisconnectReason::DeliveryInvariant("运动批 tick 溢出"))?;
            self.intents.entry(tick).or_insert(intent);
        }
        Ok(())
    }

    fn advance(
        &mut self,
        id: SessionId,
        tick: NonZeroU64,
        future_ticks: NonZeroU64,
        step: &mut impl FnMut(
            SessionId,
            MotionWork,
            &dyn Fn(ChunkKey) -> bool,
        ) -> Option<Result<MotionPose, MotionRejection>>,
        allows: &dyn Fn(ChunkKey) -> bool,
    ) {
        if self.last_advance_tick.is_some_and(|last| tick <= last) {
            return;
        }
        self.last_advance_tick = Some(tick);
        match self.phase {
            StreamPhase::Starting(source) => {
                let work = match source {
                    StartSource::Initial => MotionWork::Spawn,
                    StartSource::NearCamera { frame, eye } => MotionWork::LandNear { frame, eye },
                };
                if let Some(result) = step(id, work, allows) {
                    let result = result.and_then(|sampled| {
                        (sampled.tick == tick)
                            .then_some(sampled)
                            .ok_or(MotionRejection::Blocked)
                    });
                    self.finish_start(source, result, future_ticks);
                }
                return;
            }
            StreamPhase::Stopping => {
                self.intents.clear();
                self.pending_progress = None;
                self.phase = StreamPhase::Finished;
                self.boundary = Some(MotionControl::Switch(MovementSwitchOutcome::Flying));
                return;
            }
            StreamPhase::Finished => return,
            StreamPhase::Running { .. } => {}
        }
        let StreamPhase::Running {
            through_tick,
            sampled,
            ..
        } = &mut self.phase
        else {
            return;
        };
        if tick <= *through_tick {
            return;
        }
        let intent = self.intents.remove(&tick.get());
        self.intents.retain(|target, _| *target > tick.get());
        let result = step(id, MotionWork::Step(intent), allows);
        if let Some(Ok(next_sampled)) = result
            && next_sampled.tick == tick
        {
            *sampled = next_sampled;
        }
        *through_tick = tick;
        if let Some(progress) = MotionProgress::new(tick, *sampled) {
            self.pending_progress = Some(progress);
        }
    }

    fn finish_start(
        &mut self,
        source: StartSource,
        result: Result<MotionPose, MotionRejection>,
        future_ticks: NonZeroU64,
    ) {
        self.phase = match result {
            Ok(sampled) => StreamPhase::Running {
                future_ticks,
                through_tick: sampled.tick,
                sampled,
            },
            Err(_) => StreamPhase::Finished,
        };
        self.boundary = Some(match (source, result) {
            (StartSource::Initial, Ok(sampled)) => MotionControl::Stream(MotionStream::Spawned {
                sampled,
                future_ticks,
            }),
            (StartSource::Initial, Err(reason)) => {
                MotionControl::Stream(MotionStream::SpawnRejected(reason))
            }
            (StartSource::NearCamera { .. }, Ok(sampled)) => {
                MotionControl::Switch(MovementSwitchOutcome::Walking {
                    sampled,
                    future_ticks,
                })
            }
            (StartSource::NearCamera { .. }, Err(reason)) => {
                MotionControl::Switch(MovementSwitchOutcome::WalkRejected(reason))
            }
        });
    }

    fn pending(&self) -> Option<MotionControl> {
        self.boundary.or(self
            .pending_progress
            .map(|progress| MotionControl::Stream(MotionStream::Progress(progress))))
    }
}

/// 固定 tick 传给宿主的角色工作项。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionWork {
    /// 在批准的权威地形中为会话寻找安全出生点。
    Spawn,
    /// 为正在自由飞行的本地会话在相机附近寻找安全站姿。
    LandNear {
        /// 相机眼位所在的区块参考系。
        frame: Frame,
        /// 相对参考系原点的相机眼位，单位为 L0 格。
        eye: [f64; 3],
    },
    /// 结束当前 tick 的输入槽；无输入时传入 `None`。
    Step(Option<WalkIntent>),
}

impl Session {
    pub(super) fn motion_responsibility(&self) -> Option<MotionResponsibility> {
        self.motion
            .as_ref()?
            .pending()
            .map(MotionControl::responsibility)
    }

    pub(crate) fn needs_motion_actor(&self) -> bool {
        self.motion
            .as_ref()
            .is_some_and(|state| !matches!(state.phase, StreamPhase::Finished))
    }

    pub(super) fn allows_player_aim(&self, aim: EditAim) -> bool {
        match aim {
            EditAim::LocalCamera { .. } => self.motion.is_none(),
            EditAim::Character { .. } => self.motion.as_ref().is_some_and(|state| {
                matches!(state.phase, StreamPhase::Running { .. })
                    && !matches!(state.boundary, Some(MotionControl::Switch(_)))
            }),
        }
    }

    pub(crate) fn advance_motion_stream(
        &mut self,
        tick: NonZeroU64,
        future_ticks: NonZeroU64,
        advance: &mut impl FnMut(
            SessionId,
            MotionWork,
            &dyn Fn(ChunkKey) -> bool,
        ) -> Option<Result<MotionPose, MotionRejection>>,
    ) {
        let subscriptions = &self.subscriptions;
        if let Some(state) = &mut self.motion {
            state.advance(self.id, tick, future_ticks, advance, &|key| {
                subscriptions
                    .values()
                    .any(|subscription| !subscription.retiring && subscription.range.contains(key))
            });
        }
    }

    pub(super) fn send_motion(
        motion: &mut Option<Box<StreamState>>,
        connection: &mut dyn ServerTransport,
    ) -> Result<bool, DisconnectReason> {
        let Some(state) = motion.as_mut() else {
            return Err(DisconnectReason::DeliveryInvariant(
                "发送运动回执所有者缺失",
            ));
        };
        let Some(message) = state.pending() else {
            return Err(DisconnectReason::DeliveryInvariant(
                "发送空角色运动流所有者",
            ));
        };
        match connection.try_send_control(message.control()) {
            Ok(()) => {
                if matches!(state.phase, StreamPhase::Finished) {
                    *motion = None;
                } else if state.boundary.is_some() {
                    state.boundary = None;
                } else {
                    state.pending_progress = None;
                }
                Ok(true)
            }
            Err(SendRejected::Full(returned)) if message.matches(&returned) => Ok(false),
            Err(SendRejected::Full(_)) => Err(DisconnectReason::DeliveryInvariant(
                "传输归还错误的角色运动回执",
            )),
            Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
        }
    }

    pub(super) fn ingest_motion_batch(
        &mut self,
        batch: &MotionBatch,
    ) -> Result<(), DisconnectReason> {
        let motion = self
            .motion
            .as_mut()
            .ok_or(DisconnectReason::InvalidRequest)?;
        #[cfg(feature = "profiling")]
        if let StreamPhase::Running { through_tick, .. } = &motion.phase {
            tracing::info!(target: "verdantor::profiling", session = ?self.id,
                first_tick = batch.first_tick().get(), last_tick = batch.last_tick().get(),
                through_tick = through_tick.get(), "host.motion.stream_received");
        }
        motion.ingest(batch)
    }

    pub(super) fn request_spawn(&mut self) -> Result<(), DisconnectReason> {
        if self.motion.is_some() {
            return Err(DisconnectReason::InvalidRequest);
        }
        self.motion = Some(Box::new(StreamState::new(StartSource::Initial)));
        Ok(())
    }

    pub(super) fn request_movement_switch(
        &mut self,
        request: MovementSwitch,
    ) -> Result<(), DisconnectReason> {
        match request {
            MovementSwitch::Fly => {
                let state = self
                    .motion
                    .as_mut()
                    .filter(|state| {
                        matches!(state.phase, StreamPhase::Running { .. })
                            && state.boundary.is_none()
                    })
                    .ok_or(DisconnectReason::InvalidRequest)?;
                state.phase = StreamPhase::Stopping;
            }
            MovementSwitch::WalkNear { frame, eye } if self.motion.is_none() => {
                self.motion = Some(Box::new(StreamState::new(StartSource::NearCamera {
                    frame,
                    eye,
                })));
            }
            MovementSwitch::WalkNear { .. } => return Err(DisconnectReason::InvalidRequest),
        }
        Ok(())
    }
}
