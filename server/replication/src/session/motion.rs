//! 会话内有序角色运动输入槽与控制回执交付。

use std::{collections::BTreeMap, num::NonZeroU64};

use character::WalkIntent;
use net::{
    MotionBatch, MotionInput, MotionPose, MotionProgress, MotionRejection, MotionResponse,
    MotionStream, SendRejected, ServerControl, ServerTransport, SessionId,
};
use space::ChunkKey;

use super::owner::Session;
use crate::DisconnectReason;

pub(super) enum MotionSlot {
    LegacyReady,
    LegacyRequest(MotionInput),
    LegacyResponse {
        sequence: NonZeroU64,
        response: Box<MotionResponse>,
    },
    Stream(Box<StreamState>),
}

pub(super) struct StreamState {
    phase: StreamPhase,
    last_advance_tick: Option<NonZeroU64>,
    intents: BTreeMap<u64, WalkIntent>,
    pending_spawn: Option<MotionStream>,
    pending_progress: Option<MotionProgress>,
}

enum StreamPhase {
    PendingSpawn,
    Running {
        future_ticks: NonZeroU64,
        through_tick: NonZeroU64,
        sampled: MotionPose,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MotionResponsibility {
    Legacy(NonZeroU64),
    Spawn,
    Progress,
}

impl StreamState {
    fn new() -> Self {
        Self {
            phase: StreamPhase::PendingSpawn,
            last_advance_tick: None,
            intents: BTreeMap::new(),
            pending_spawn: None,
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
        if matches!(&self.phase, StreamPhase::PendingSpawn) {
            if self.pending_spawn.is_some() {
                return;
            }
            let Some(result) = step(id, MotionWork::Spawn, allows) else {
                return;
            };
            match result {
                Ok(sampled) if sampled.tick == tick => {
                    self.phase = StreamPhase::Running {
                        future_ticks,
                        through_tick: tick,
                        sampled,
                    };
                    self.pending_spawn = Some(MotionStream::Spawned {
                        sampled,
                        future_ticks,
                    });
                }
                Ok(_) => {
                    self.pending_spawn =
                        Some(MotionStream::SpawnRejected(MotionRejection::Blocked));
                }
                Err(reason) => {
                    self.pending_spawn = Some(MotionStream::SpawnRejected(reason));
                }
            }
            return;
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

    fn responsibility(&self) -> Option<MotionResponsibility> {
        if self.pending_spawn.is_some() {
            Some(MotionResponsibility::Spawn)
        } else if self.pending_progress.is_some() {
            Some(MotionResponsibility::Progress)
        } else {
            None
        }
    }
}

/// 固定 tick 传给宿主的角色工作项。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionWork {
    /// 在批准的权威地形中为会话寻找安全出生点。
    Spawn,
    /// 结束当前 tick 的输入槽；无输入时传入 `None`。
    Step(Option<WalkIntent>),
}

impl Session {
    pub(super) fn motion_responsibility(&self) -> Option<MotionResponsibility> {
        match self.motion.as_ref()? {
            MotionSlot::LegacyResponse { sequence, .. } => {
                Some(MotionResponsibility::Legacy(*sequence))
            }
            MotionSlot::Stream(state) => state.responsibility(),
            MotionSlot::LegacyReady | MotionSlot::LegacyRequest(_) => None,
        }
    }

    #[cfg(test)]
    pub(super) fn motion_sequence(&self) -> Option<NonZeroU64> {
        match &self.motion {
            Some(MotionSlot::LegacyResponse { sequence, .. }) => Some(*sequence),
            Some(
                MotionSlot::LegacyReady | MotionSlot::LegacyRequest(_) | MotionSlot::Stream(_),
            )
            | None => None,
        }
    }

    pub(crate) fn advance_motion(
        &mut self,
        advance: &mut impl FnMut(
            SessionId,
            MotionInput,
            &dyn Fn(ChunkKey) -> bool,
        ) -> Option<MotionResponse>,
    ) {
        let Some(MotionSlot::LegacyRequest(input)) = self.motion.as_ref() else {
            return;
        };
        let input = *input;
        let Some(response) = advance(self.id, input, &|key| self.wants_active(key)) else {
            return;
        };
        self.motion = Some(MotionSlot::LegacyResponse {
            sequence: input.sequence,
            response: Box::new(response),
        });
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
        if let Some(MotionSlot::Stream(state)) = &mut self.motion {
            state.advance(self.id, tick, future_ticks, advance, &|key| {
                subscriptions
                    .values()
                    .any(|subscription| !subscription.retiring && subscription.range.contains(key))
            });
        }
    }

    pub(super) fn send_motion(
        motion: &mut Option<MotionSlot>,
        connection: &mut dyn ServerTransport,
    ) -> Result<bool, DisconnectReason> {
        match motion.take() {
            Some(MotionSlot::LegacyResponse { sequence, response }) => {
                match connection.try_send_control(ServerControl::CharacterMotion(response)) {
                    Ok(()) => {
                        *motion = Some(MotionSlot::LegacyReady);
                        Ok(true)
                    }
                    Err(SendRejected::Full(ServerControl::CharacterMotion(response))) => {
                        *motion = Some(MotionSlot::LegacyResponse { sequence, response });
                        Ok(false)
                    }
                    Err(SendRejected::Full(_)) => Err(DisconnectReason::DeliveryInvariant(
                        "传输归还错误的运动回执类型",
                    )),
                    Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
                    Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
                }
            }
            Some(MotionSlot::Stream(mut state)) => {
                if let Some(message) = state.pending_spawn {
                    match connection
                        .try_send_control(ServerControl::CharacterStream(Box::new(message)))
                    {
                        Ok(()) => {
                            state.pending_spawn = None;
                            if matches!(message, MotionStream::SpawnRejected(_)) {
                                *motion = None;
                            } else {
                                *motion = Some(MotionSlot::Stream(state));
                            }
                            Ok(true)
                        }
                        Err(SendRejected::Full(ServerControl::CharacterStream(returned)))
                            if *returned == message =>
                        {
                            *motion = Some(MotionSlot::Stream(state));
                            Ok(false)
                        }
                        Err(SendRejected::Full(_)) => Err(DisconnectReason::DeliveryInvariant(
                            "传输归还错误的角色出生回执",
                        )),
                        Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
                        Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
                    }
                } else if let Some(progress) = state.pending_progress {
                    match connection.try_send_control(ServerControl::CharacterStream(Box::new(
                        MotionStream::Progress(progress),
                    ))) {
                        Ok(()) => {
                            state.pending_progress = None;
                            *motion = Some(MotionSlot::Stream(state));
                            Ok(true)
                        }
                        Err(SendRejected::Full(ServerControl::CharacterStream(returned)))
                            if *returned == MotionStream::Progress(progress) =>
                        {
                            *motion = Some(MotionSlot::Stream(state));
                            Ok(false)
                        }
                        Err(SendRejected::Full(_)) => Err(DisconnectReason::DeliveryInvariant(
                            "传输归还错误的角色进度回执",
                        )),
                        Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
                        Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
                    }
                } else {
                    *motion = Some(MotionSlot::Stream(state));
                    Err(DisconnectReason::DeliveryInvariant(
                        "发送空角色运动流所有者",
                    ))
                }
            }
            Some(slot @ (MotionSlot::LegacyReady | MotionSlot::LegacyRequest(_))) => {
                *motion = Some(slot);
                Err(DisconnectReason::DeliveryInvariant(
                    "发送运动回执所有者缺失",
                ))
            }
            None => Err(DisconnectReason::DeliveryInvariant(
                "发送运动回执所有者缺失",
            )),
        }
    }

    pub(super) fn ingest_motion_batch(
        &mut self,
        batch: &MotionBatch,
    ) -> Result<(), DisconnectReason> {
        match self.motion.as_mut() {
            Some(MotionSlot::Stream(state)) => state.ingest(batch),
            Some(
                MotionSlot::LegacyReady
                | MotionSlot::LegacyRequest(_)
                | MotionSlot::LegacyResponse { .. },
            )
            | None => Err(DisconnectReason::InvalidRequest),
        }
    }

    pub(super) fn request_spawn(&mut self) -> Result<(), DisconnectReason> {
        if self.motion.is_some() {
            return Err(DisconnectReason::InvalidRequest);
        }
        self.motion = Some(MotionSlot::Stream(Box::new(StreamState::new())));
        Ok(())
    }
}
