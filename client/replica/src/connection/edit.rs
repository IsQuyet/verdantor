use std::{cmp::Ordering, collections::VecDeque};

use edit::{EditCommand, EditMode, EditShape, OpId, Precondition};
use net::{ClientControl, EditOutcome, SendRejected};
use world_state::{CommitPoint, SavedWatermark, WorldRun};

use super::{
    outbound::SendProgress,
    session::{ClientSession, ConnectionStatus, Link},
};
use crate::{ClientError, ClientFault};

const MAX_QUEUED_EDITS: usize = 32;
const MAX_RECORDED_OUTCOMES: usize = 64;

/// 客户端单连接的编辑提交、回执与耐久水位状态。
pub(super) struct EditClientState {
    next_op_id: Option<OpId>,
    outbound: VecDeque<EditCommand>,
    outcomes: VecDeque<(OpId, EditOutcome)>,
    saved_watermark: Option<SavedWatermark>,
}

impl Default for EditClientState {
    fn default() -> Self {
        Self {
            next_op_id: Some(OpId::FIRST),
            outbound: VecDeque::new(),
            outcomes: VecDeque::new(),
            saved_watermark: None,
        }
    }
}

impl EditClientState {
    pub(super) fn clear_outbound(&mut self) {
        self.outbound.clear();
    }

    pub(super) fn receive_outcome(
        &mut self,
        run: WorldRun,
        op_id: OpId,
        outcome: EditOutcome,
    ) -> Result<(), ClientFault> {
        if let EditOutcome::Applied { at } = outcome
            && at.run() != run
        {
            return Err(ClientFault::EditProtocol);
        }
        if self.outcomes.len() >= MAX_RECORDED_OUTCOMES {
            self.outcomes.pop_front();
        }
        self.outcomes.push_back((op_id, outcome));
        Ok(())
    }

    pub(super) fn receive_watermark(
        &mut self,
        run: WorldRun,
        watermark: SavedWatermark,
    ) -> Result<(), ClientFault> {
        if watermark.point().run() != run {
            return Err(ClientFault::EditProtocol);
        }
        if let Some(previous) = self.saved_watermark {
            let order = previous
                .point()
                .compare(watermark.point())
                .map_err(|_| ClientFault::EditProtocol)?;
            if order == Ordering::Greater {
                return Err(ClientFault::EditProtocol);
            }
        }
        self.saved_watermark = Some(watermark);
        Ok(())
    }
}

impl ClientSession {
    /// 排队提交一条离散编辑命令，由连接自动分配单调递增的会话操作号。
    ///
    /// # Errors
    ///
    /// 连接未在线、待发队列已满或操作号耗尽时返回 [`ClientError`]。
    pub fn submit_edit(
        &mut self,
        shape: EditShape,
        mode: EditMode,
        precondition: Precondition,
    ) -> Result<OpId, ClientError> {
        if self.status() != ConnectionStatus::Online {
            return Err(ClientError::ConnectionClosed);
        }
        if self.edit.outbound.len() >= MAX_QUEUED_EDITS {
            return Err(ClientError::EditQueueFull);
        }
        let op_id = self.edit.next_op_id.ok_or(ClientError::CounterExhausted)?;
        self.edit.next_op_id = op_id.next().ok();
        self.edit.outbound.push_back(EditCommand {
            op_id,
            shape,
            mode,
            precondition,
        });
        Ok(op_id)
    }

    /// 取出已收到的全部服务端编辑回执，按接收顺序返回。
    pub fn drain_edit_outcomes(&mut self) -> impl Iterator<Item = (OpId, EditOutcome)> + '_ {
        self.edit.outcomes.drain(..)
    }

    /// 服务端最近公布的同运行已保存耐久水位。
    #[must_use]
    pub const fn saved_watermark(&self) -> Option<SavedWatermark> {
        self.edit.saved_watermark
    }

    /// 判断某次已生效提交是否已被当前已保存水位覆盖。
    #[must_use]
    pub fn is_commit_saved(&self, at: CommitPoint) -> bool {
        self.edit
            .saved_watermark
            .is_some_and(|watermark| watermark.covers(at).unwrap_or(false))
    }

    pub(super) fn send_edit(&mut self) -> Result<SendProgress, ClientFault> {
        let Some(command) = self.edit.outbound.pop_front() else {
            return Ok(SendProgress::Idle);
        };
        let Link::Online(transport) = &mut self.link else {
            self.edit.outbound.push_front(command);
            return Ok(SendProgress::Blocked);
        };
        match transport.try_send(ClientControl::SubmitEdit(command)) {
            Ok(()) => Ok(SendProgress::Sent),
            Err(SendRejected::Full(ClientControl::SubmitEdit(command))) => {
                self.edit.outbound.push_front(command);
                Ok(SendProgress::Blocked)
            }
            Err(SendRejected::Full(_)) => Err(ClientFault::EditProtocol),
            Err(SendRejected::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => {
                self.link = Link::Disconnected;
                Ok(SendProgress::Blocked)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use world_state::{CommitPoint, CommitSeq, RunEpoch, SavedWatermark, WorldId, WorldRun};

    use super::*;

    fn run(id: u128) -> WorldRun {
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(id)),
            epoch: RunEpoch::FIRST,
        }
    }

    // 耐久水位须严格绑定同运行并单调前进，跨运行或后退水位触发协议故障。
    #[test]
    fn watermark_tracks_monotonic_progress_and_rejects_regression_or_foreign_run() {
        let mut state = EditClientState::default();
        let r1 = run(1);
        let r2 = run(2);
        let p1 = CommitPoint::new(r1, CommitSeq::new(3));
        let p2 = CommitPoint::new(r1, CommitSeq::new(5));
        let w1 = SavedWatermark::from_confirmed(p1);
        let w2 = SavedWatermark::from_confirmed(p2);

        state.receive_watermark(r1, w1).expect("初始水位合法");
        state.receive_watermark(r1, w2).expect("单调推进合法");
        assert_eq!(state.saved_watermark, Some(w2));
        assert_eq!(
            state.receive_watermark(r1, w1),
            Err(ClientFault::EditProtocol)
        );
        assert_eq!(
            state.receive_watermark(r1, SavedWatermark::baseline(r2)),
            Err(ClientFault::EditProtocol)
        );
    }

    // 跨运行的编辑生效回执属于协议故障，同运行回执按序记录。
    #[test]
    fn edit_outcome_rejects_foreign_run_and_records_same_run_in_order() {
        let mut state = EditClientState::default();
        let r1 = run(1);
        let r2 = run(2);
        let at = CommitPoint::new(r1, CommitSeq::new(1));
        state
            .receive_outcome(r1, OpId::FIRST, EditOutcome::Applied { at })
            .expect("同运行回执合法");
        assert_eq!(state.outcomes.len(), 1);
        assert_eq!(
            state.receive_outcome(
                r1,
                OpId::FIRST.next().unwrap(),
                EditOutcome::Applied {
                    at: CommitPoint::baseline(r2),
                },
            ),
            Err(ClientFault::EditProtocol)
        );
    }
}
