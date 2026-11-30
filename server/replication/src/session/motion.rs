//! 会话内有序角色运动输入槽与控制回执交付。

use std::num::NonZeroU64;

use net::{MotionInput, MotionResponse, SendRejected, ServerControl, ServerTransport, SessionId};
use space::ChunkKey;

use crate::{DisconnectReason, session::owner::Session};

pub(super) enum MotionSlot {
    Request(MotionInput),
    Response {
        sequence: NonZeroU64,
        response: Box<MotionResponse>,
    },
}

impl Session {
    pub(super) fn motion_sequence(&self) -> Option<NonZeroU64> {
        match &self.motion {
            Some(MotionSlot::Response { sequence, .. }) => Some(*sequence),
            Some(MotionSlot::Request(_)) | None => None,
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
        let Some(MotionSlot::Request(input)) = self.motion.as_ref() else {
            return;
        };
        let input = *input;
        let Some(response) = advance(self.id, input, &|key| self.wants_active(key)) else {
            return;
        };
        self.motion = Some(MotionSlot::Response {
            sequence: input.sequence,
            response: Box::new(response),
        });
    }

    pub(super) fn send_motion(
        motion: &mut Option<MotionSlot>,
        connection: &mut dyn ServerTransport,
    ) -> Result<bool, DisconnectReason> {
        let Some(MotionSlot::Response { sequence, response }) = motion.take() else {
            return Err(DisconnectReason::DeliveryInvariant(
                "发送运动回执所有者缺失",
            ));
        };
        match connection.try_send_control(ServerControl::CharacterMotion(response)) {
            Ok(()) => Ok(true),
            Err(SendRejected::Full(ServerControl::CharacterMotion(response))) => {
                *motion = Some(MotionSlot::Response { sequence, response });
                Ok(false)
            }
            Err(SendRejected::Full(_)) => Err(DisconnectReason::DeliveryInvariant(
                "传输归还错误的运动回执类型",
            )),
            Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
        }
    }
}
