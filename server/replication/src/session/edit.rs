use std::{cmp::Ordering, collections::VecDeque};

use edit::{EditCommand, OpId, RevalidateError};
use net::{
    EditOutcome, EditRejectReason, PickIntent, SendRejected, ServerControl, ServerTransport,
    SessionId,
};
use space::ChunkKey;
use world::{EditPublishError, Residency, ResidencyError};
use world_state::{CommitPoint, SavedWatermark};
use worldgen::Generator;

use crate::DisconnectReason;

/// 单连接待发编辑回执队列上限，防止慢消费连接无限积累控制消息。
const MAX_PENDING_EDIT_OUTCOMES: usize = 64;

/// 后台回报凭证，绑定原始会话和操作号；会话退役后旧凭证不能发布。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditTicket {
    pub(crate) session: SessionId,
    pub(crate) op_id: OpId,
}

impl EditTicket {
    /// 原始操作所属的会话，用于宿主安排后续接纳顺序。
    #[must_use]
    pub const fn session(self) -> SessionId {
        self.session
    }
}

/// 编辑调度接手后的状态；延迟完成保留原操作对应的唯一回执槽。
#[derive(Debug, Clone, Copy)]
pub enum EditDispatch {
    /// 操作在本次调用已完成。
    Ready(EditOutcome),
    /// 操作由后台准备，回报须通过原凭证进入发布屏障。
    Deferred,
}

/// 本地玩家编辑的原意图及接纳时的会话范围。
pub struct PickDispatch<'a> {
    pub(super) intent: &'a PickIntent,
    pub(super) allows: &'a dyn Fn(ChunkKey) -> bool,
}

impl PickDispatch<'_> {
    /// 原客户端意图；宿主仍须复核视线与地形。
    #[must_use]
    pub const fn intent(&self) -> &PickIntent {
        self.intent
    }

    /// 检查一个查询依赖是否在当前获准的订阅范围内。
    #[must_use]
    pub fn allows(&self, key: ChunkKey) -> bool {
        (self.allows)(key)
    }
}

/// 将权威世界编辑发布错误映射为协议级拒绝原因。
#[must_use]
pub fn map_edit_publish_error<R>(
    error: &EditPublishError<R>,
    map_reservation: impl FnOnce(&R) -> EditRejectReason,
) -> EditRejectReason {
    match error {
        EditPublishError::Evaluation(edit) => edit.kind().into(),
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
            error if error.is_edit_capacity() => EditRejectReason::Capacity,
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
    pending_outcomes: VecDeque<(OpId, Option<EditOutcome>)>,
    in_progress: Option<EditCommand>,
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

    pub(super) fn reject(&mut self, op_id: OpId, reason: EditRejectReason) {
        self.pending_outcomes
            .push_back((op_id, Some(EditOutcome::Rejected(reason))));
    }

    pub(super) fn push_dispatch(&mut self, command: EditCommand, dispatch: EditDispatch) {
        let outcome = match dispatch {
            EditDispatch::Ready(outcome) => Some(outcome),
            EditDispatch::Deferred => {
                self.in_progress = Some(command);
                None
            }
        };
        self.pending_outcomes.push_back((command.op_id, outcome));
    }

    pub(super) const fn in_progress(&self) -> Option<&EditCommand> {
        self.in_progress.as_ref()
    }

    pub(super) fn complete(
        &mut self,
        op_id: OpId,
        outcome: EditOutcome,
    ) -> Result<(), DisconnectReason> {
        let Some((_, slot)) = self
            .pending_outcomes
            .iter_mut()
            .find(|(pending, slot)| *pending == op_id && slot.is_none())
        else {
            return Err(DisconnectReason::DeliveryInvariant(
                "后台编辑缺少已保留的回执槽",
            ));
        };
        *slot = Some(outcome);
        self.in_progress = None;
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
        self.pending_outcomes
            .front()
            .and_then(|(op_id, outcome)| outcome.map(|_| *op_id))
    }

    // 发往编辑者的有序控制流先通知生效点，随后交付覆盖该点的清单。
    // 这样完整采用时能直接移除已覆盖的预测，避免把本次操作再次重放到自己的结果上。
    pub(super) fn blocks_manifest(&self, target: CommitPoint) -> bool {
        self.pending_outcomes.iter().any(|&(_, outcome)| {
            if let Some(EditOutcome::Applied { at }) = outcome {
                at.compare(target).is_ok_and(Ordering::is_le)
            } else {
                false
            }
        })
    }

    pub(super) const fn pending_watermark(&self) -> Option<SavedWatermark> {
        self.pending_watermark
    }

    pub(super) fn send_outcome(
        &mut self,
        transport: &mut dyn ServerTransport,
    ) -> Result<bool, DisconnectReason> {
        let Some((op_id, Some(outcome))) = self.pending_outcomes.front().copied() else {
            return Err(DisconnectReason::DeliveryInvariant("编辑回执发送责任缺失"));
        };
        match transport.try_send_control(ServerControl::EditOutcome { op_id, outcome }) {
            Ok(()) => {
                self.pending_outcomes.pop_front();
                Ok(true)
            }
            Err(SendRejected::Full(ServerControl::EditOutcome { .. })) => Ok(false),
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
        self.in_progress = None;
        self.pending_watermark = None;
    }
}
