use std::{cmp::Ordering, collections::VecDeque};

use edit::{EditCommand, EditError, OpId, RevalidateError};
use net::{EditOutcome, EditRejectReason, SendRejected, ServerControl, ServerTransport};
use world::{EditPublishError, Residency, ResidencyError};
use world_state::SavedWatermark;
use worldgen::Generator;

use crate::DisconnectReason;

/// 单连接待发编辑回执队列上限，防止慢消费连接无限积累控制消息。
const MAX_PENDING_EDIT_OUTCOMES: usize = 64;

/// 将权威世界编辑发布错误映射为协议级拒绝原因。
#[must_use]
pub fn map_edit_publish_error<R>(
    error: &EditPublishError<R>,
    map_reservation: impl FnOnce(&R) -> EditRejectReason,
) -> EditRejectReason {
    match error {
        EditPublishError::Evaluation(edit) => match edit {
            EditError::NotResident(key) => EditRejectReason::NotResident(*key),
            EditError::ContentMismatch { .. } => EditRejectReason::ContentMismatch,
            EditError::InvalidContent(_)
            | EditError::EmptyPlacement(_)
            | EditError::CounterExhausted => EditRejectReason::InvalidContent,
            EditError::TargetOccupied { .. } => EditRejectReason::TargetOccupied,
            EditError::CoexistenceConflict { .. } => EditRejectReason::CoexistenceConflict,
            EditError::PreconditionFailed { .. } => EditRejectReason::PreconditionFailed,
        },
        EditPublishError::Revalidate(revalidate) => match revalidate {
            RevalidateError::ContentChanged { .. } => EditRejectReason::ContentMismatch,
            RevalidateError::NotResident(key) => EditRejectReason::NotResident(*key),
            RevalidateError::BrickConflict { .. } => EditRejectReason::Conflict,
            RevalidateError::InvalidMergedChunk { .. } => EditRejectReason::InvalidContent,
        },
        EditPublishError::Residency(residency) => match residency {
            ResidencyError::NotResident { key } => EditRejectReason::NotResident(*key),
            ResidencyError::SourceMismatch { .. } => EditRejectReason::ContentMismatch,
            ResidencyError::PublicationConflict { .. } => EditRejectReason::Conflict,
            ResidencyError::ResidencyBudget { .. }
            | ResidencyError::ResidentLimit { .. }
            | ResidencyError::PayloadLimit { .. } => EditRejectReason::Capacity,
            _ => EditRejectReason::InvalidContent,
        },
        EditPublishError::Reservation(reason) => map_reservation(reason),
    }
}

pub(crate) fn apply_default_edit<G: Generator + 'static>(
    residency: &mut Residency<G>,
    command: &EditCommand,
) -> EditOutcome {
    match residency.apply_edit(command, |_, _| -> Result<(), std::convert::Infallible> {
        Ok(())
    }) {
        Ok(Some((commit, ()))) => EditOutcome::Applied { at: commit.point() },
        Ok(None) => EditOutcome::NoChange,
        Err(error) => {
            EditOutcome::Rejected(map_edit_publish_error(&error, |never| match *never {}))
        }
    }
}

/// 单连接的编辑回执与耐久水位发送状态。
#[derive(Default)]
pub(super) struct EditState {
    last_op_id: Option<OpId>,
    pending_outcomes: VecDeque<(OpId, EditOutcome)>,
    pending_watermark: Option<SavedWatermark>,
    last_sent_watermark: Option<SavedWatermark>,
}

impl EditState {
    pub(super) fn can_accept_outcome(&self) -> bool {
        self.pending_outcomes.len() < MAX_PENDING_EDIT_OUTCOMES
    }

    pub(super) fn accept_op(&mut self, op_id: OpId) -> Result<(), DisconnectReason> {
        if self.last_op_id.is_some_and(|previous| op_id <= previous) {
            return Err(DisconnectReason::InvalidRequest);
        }
        self.last_op_id = Some(op_id);
        Ok(())
    }

    pub(super) fn push_outcome(
        &mut self,
        op_id: OpId,
        outcome: EditOutcome,
    ) -> Result<(), DisconnectReason> {
        if self.pending_outcomes.len() >= MAX_PENDING_EDIT_OUTCOMES {
            return Err(DisconnectReason::Capacity);
        }
        self.pending_outcomes.push_back((op_id, outcome));
        Ok(())
    }

    pub(super) fn queue_watermark(&mut self, watermark: SavedWatermark) {
        let superseded = |existing: SavedWatermark| {
            existing
                .point()
                .compare(watermark.point())
                .is_ok_and(|order| order != Ordering::Less)
        };
        if self.pending_watermark.is_some_and(superseded)
            || self.last_sent_watermark.is_some_and(superseded)
        {
            return;
        }
        self.pending_watermark = Some(watermark);
    }

    pub(super) fn head_outcome(&self) -> Option<OpId> {
        self.pending_outcomes.front().map(|(op_id, _)| *op_id)
    }

    pub(super) const fn pending_watermark(&self) -> Option<SavedWatermark> {
        self.pending_watermark
    }

    pub(super) fn send_outcome(
        &mut self,
        transport: &mut dyn ServerTransport,
    ) -> Result<bool, DisconnectReason> {
        let Some((op_id, outcome)) = self.pending_outcomes.pop_front() else {
            return Err(DisconnectReason::DeliveryInvariant("编辑回执发送责任缺失"));
        };
        match transport.try_send_control(ServerControl::EditOutcome { op_id, outcome }) {
            Ok(()) => Ok(true),
            Err(SendRejected::Full(ServerControl::EditOutcome { op_id, outcome })) => {
                self.pending_outcomes.push_front((op_id, outcome));
                Ok(false)
            }
            Err(SendRejected::Full(_)) => Err(DisconnectReason::DeliveryInvariant(
                "传输归还错误的编辑回执类型",
            )),
            Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
        }
    }

    pub(super) fn send_watermark(
        &mut self,
        transport: &mut dyn ServerTransport,
    ) -> Result<bool, DisconnectReason> {
        let Some(watermark) = self.pending_watermark.take() else {
            return Err(DisconnectReason::DeliveryInvariant("耐久水位发送责任缺失"));
        };
        match transport.try_send_control(ServerControl::SavedWatermark(watermark)) {
            Ok(()) => {
                self.last_sent_watermark = Some(watermark);
                Ok(true)
            }
            Err(SendRejected::Full(ServerControl::SavedWatermark(watermark))) => {
                self.pending_watermark = Some(watermark);
                Ok(false)
            }
            Err(SendRejected::Full(_)) => Err(DisconnectReason::DeliveryInvariant(
                "传输归还错误的耐久水位类型",
            )),
            Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
        }
    }

    pub(super) fn clear(&mut self) {
        self.pending_outcomes.clear();
        self.pending_watermark = None;
    }
}
