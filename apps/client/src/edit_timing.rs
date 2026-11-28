use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use bevy::log::{info, warn};
use edit::OpId;
use net::{EditOutcome, SessionId, SubscriptionId};
use replica::PredictionMiss;
use space::ChunkKey;
use world_state::{CommitPoint, SavedWatermark, WorldRun};

const MAX_TRACKED_EDITS: usize = 128;
const MAX_WATERMARKS: usize = 128;

#[derive(Debug, Default)]
pub(crate) struct EditTiming {
    persistent: bool,
    pending_feedback: Option<OpId>,
    tracked: VecDeque<TrackedEdit>,
    watermarks: VecDeque<(SavedWatermark, Instant)>,
    evicted_through: Option<SavedWatermark>,
    events: EventSink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    Input,
    Feedback,
    Prediction(Result<bool, PredictionMiss>),
    Receipt,
    NoChange,
    Rejected,
    Adoption,
    Durable,
    DurableObservationEvicted,
}

impl Stage {
    const fn name(self) -> &'static str {
        match self {
            Self::Input => "local_input",
            Self::Feedback => "local_feedback",
            Self::Prediction(Ok(true)) => "prediction_geometry_ready",
            Self::Prediction(Ok(false)) => "prediction_geometry_unavailable",
            Self::Prediction(Err(PredictionMiss::NoChange)) => "prediction_no_change",
            Self::Prediction(Err(PredictionMiss::StateRejected)) => "prediction_state_rejected",
            Self::Prediction(Err(PredictionMiss::Budget)) => "prediction_budget",
            Self::Prediction(Err(PredictionMiss::Unavailable)) => "prediction_unavailable",
            Self::Receipt => "authority_receipt",
            Self::NoChange => "no_change",
            Self::Rejected => "rejected",
            Self::Adoption => "confirmed_adoption",
            Self::Durable => "durable_watermark",
            Self::DurableObservationEvicted => "durable_watermark_observation_evicted",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TimingEvent {
    pub(crate) run: WorldRun,
    pub(crate) session: SessionId,
    pub(crate) op: OpId,
    pub(crate) commit: Option<CommitPoint>,
    pub(crate) stage: Stage,
    pub(crate) elapsed: Duration,
}

#[derive(Debug, Default)]
struct EventSink {
    context: Option<(WorldRun, SessionId)>,
    #[cfg(test)]
    recorded: VecDeque<TimingEvent>,
}

impl EventSink {
    fn record(&mut self, edit: &TrackedEdit, stage: Stage, now: Instant) {
        let Some((run, session)) = self.context else {
            return;
        };
        let event = TimingEvent {
            run,
            session,
            op: edit.op,
            commit: edit.at,
            stage,
            elapsed: now.saturating_duration_since(edit.start),
        };
        info!(
            target: "verdantor::edit_timing",
            run = ?event.run,
            session = ?event.session,
            op = event.op.value(),
            commit = event.commit.map(|at| at.seq().value()),
            stage = event.stage.name(),
            elapsed_us = %event.elapsed.as_micros(),
            "client.edit.stage",
        );
        #[cfg(test)]
        {
            if self.recorded.len() == MAX_TRACKED_EDITS {
                self.recorded.pop_front();
            }
            self.recorded.push_back(event);
        }
    }
}

#[derive(Debug)]
struct TrackedEdit {
    op: OpId,
    start: Instant,
    at: Option<CommitPoint>,
    adopted: bool,
    durable: bool,
    prediction: PredictionProgress,
}

#[derive(Debug)]
enum PredictionProgress {
    Uncovered,
    Waiting {
        subscription: SubscriptionId,
        roots: Box<[ChunkKey]>,
    },
    Ready,
    Settled,
}

impl EditTiming {
    pub(crate) fn set_session(&mut self, run: WorldRun, session: SessionId, persistent: bool) {
        let context = Some((run, session));
        if self.events.context != context {
            *self = Self {
                persistent,
                events: EventSink {
                    context,
                    #[cfg(test)]
                    recorded: VecDeque::new(),
                },
                ..Self::default()
            };
        }
    }

    pub(crate) fn submitted(&mut self, op: OpId, start: Instant) {
        let Some(context) = self.events.context else {
            return;
        };
        if self.tracked.len() == MAX_TRACKED_EDITS
            && let Some(expired) = self.tracked.pop_front()
        {
            warn!(
                ?context,
                op = expired.op.value(),
                "client.edit.timing_evicted"
            );
        }
        let edit = TrackedEdit {
            op,
            start,
            at: None,
            adopted: false,
            durable: !self.persistent,
            prediction: PredictionProgress::Uncovered,
        };
        self.events.record(&edit, Stage::Input, start);
        self.tracked.push_back(edit);
        self.pending_feedback = Some(op);
    }

    /// 窗口标题写入时刻与输入采样、图形呈现分别计时。
    pub(crate) fn feedback(&mut self) {
        if let Some(op) = self.pending_feedback.take()
            && let Some(edit) = self.tracked.back().filter(|edit| edit.op == op)
        {
            self.events.record(edit, Stage::Feedback, Instant::now());
        }
    }

    pub(crate) fn prediction_missed(&mut self, op: OpId, miss: PredictionMiss) {
        if let Some(edit) = self.tracked.iter().find(|edit| edit.op == op) {
            self.events
                .record(edit, Stage::Prediction(Err(miss)), Instant::now());
        }
    }

    pub(crate) fn predicted(
        &mut self,
        op: OpId,
        subscription: SubscriptionId,
        roots: &[ChunkKey],
        ready: bool,
    ) {
        if let Some(edit) = self.tracked.iter_mut().find(|edit| edit.op == op)
            && matches!(edit.prediction, PredictionProgress::Uncovered)
        {
            edit.prediction = if ready {
                PredictionProgress::Ready
            } else {
                PredictionProgress::Waiting {
                    subscription,
                    roots: roots.into(),
                }
            };
            self.events
                .record(edit, Stage::Prediction(Ok(ready)), Instant::now());
        }
    }

    pub(crate) fn retry_predictions(
        &mut self,
        confirmed: Option<(SubscriptionId, CommitPoint)>,
        mut prepare: impl FnMut(&[ChunkKey]) -> bool,
    ) {
        for edit in &mut self.tracked {
            let PredictionProgress::Waiting {
                subscription: covered,
                roots,
            } = &edit.prediction
            else {
                continue;
            };
            // 确认切点也可能先于回执到达；回执一旦给出提交号就可结清。
            if confirmed.is_none_or(|(subscription, confirmed)| {
                subscription != *covered || edit.at.is_some_and(|at| covers(confirmed, at))
            }) {
                edit.prediction = PredictionProgress::Settled;
            } else if prepare(roots) {
                edit.prediction = PredictionProgress::Ready;
                self.events
                    .record(edit, Stage::Prediction(Ok(true)), Instant::now());
            }
        }
    }

    pub(crate) fn receipt(&mut self, op: OpId, outcome: EditOutcome, now: Instant) {
        let Some(index) = self.tracked.iter().position(|tracked| tracked.op == op) else {
            return;
        };
        let edit = &mut self.tracked[index];
        let stage = match outcome {
            EditOutcome::Applied { at }
                if self.events.context.is_some_and(|(run, _)| run == at.run()) =>
            {
                edit.at = Some(at);
                Stage::Receipt
            }
            EditOutcome::Applied { .. } => return,
            EditOutcome::NoChange => Stage::NoChange,
            EditOutcome::Rejected(_) => Stage::Rejected,
        };
        self.events.record(edit, stage, now);
        if stage != Stage::Receipt {
            self.tracked.remove(index);
        }
        self.settle(None, now);
    }

    /// 记录客户端接收阶段结束后的帧级进度；同帧的多次推进只观察到最终水位。
    pub(crate) fn observe_watermark(&mut self, saved: SavedWatermark, now: Instant) {
        if !self.persistent
            || self
                .events
                .context
                .is_none_or(|(run, _)| run != saved.point().run())
            || self
                .watermarks
                .back()
                .is_some_and(|(last, _)| last.covers(saved.point()).unwrap_or(false))
        {
            return;
        }
        if self.watermarks.len() == MAX_WATERMARKS {
            self.evicted_through = self.watermarks.pop_front().map(|(watermark, _)| watermark);
        }
        self.watermarks.push_back((saved, now));
        self.settle(None, now);
    }

    pub(crate) fn observe_adoption(&mut self, confirmed: Option<CommitPoint>, now: Instant) {
        self.settle(confirmed, now);
    }

    fn settle(&mut self, confirmed: Option<CommitPoint>, now: Instant) {
        self.tracked.retain_mut(|edit| {
            let Some(at) = edit.at else {
                return true;
            };
            if !edit.adopted && confirmed.is_some_and(|observed| covers(observed, at)) {
                edit.adopted = true;
                if !matches!(edit.prediction, PredictionProgress::Ready) {
                    edit.prediction = PredictionProgress::Settled;
                }
                self.events.record(edit, Stage::Adoption, now);
            }
            if !edit.durable {
                let covers = |watermark: SavedWatermark| watermark.covers(at).unwrap_or(false);
                let durable = if self.evicted_through.is_some_and(covers) {
                    Some((Stage::DurableObservationEvicted, now))
                } else {
                    self.watermarks
                        .iter()
                        .find(|&&(watermark, _)| covers(watermark))
                        .map(|&(_, observed)| (Stage::Durable, observed))
                };
                if let Some((stage, observed)) = durable {
                    edit.durable = true;
                    self.events.record(edit, stage, observed);
                }
            }
            !(edit.adopted && edit.durable)
        });
    }

    #[cfg(test)]
    pub(crate) const fn events(&self) -> &VecDeque<TimingEvent> {
        &self.events.recorded
    }
}

fn covers(confirmed: CommitPoint, applied: CommitPoint) -> bool {
    confirmed
        .compare(applied)
        .is_ok_and(std::cmp::Ordering::is_ge)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use world_state::{CommitSeq, RunEpoch, WorldId};

    use super::*;

    fn run(epoch: u64) -> WorldRun {
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::new(NonZeroU64::new(epoch).unwrap()),
        }
    }

    // 水位先到且再次推进时，耐久延迟仍对应第一次覆盖该提交号的客户端采样帧。
    #[test]
    fn delayed_receipt_uses_first_covering_watermark_timestamp() {
        let mut timing = EditTiming::default();
        let run = run(1);
        let start = Instant::now();
        let at = |seq| CommitPoint::new(run, CommitSeq::new(seq));
        let ms = Duration::from_millis;
        timing.set_session(run, SessionId::new(uuid::Uuid::from_u128(1)), true);
        timing.submitted(OpId::FIRST, start);
        for (seq, offset) in [(1, 2), (2, 5), (2, 6), (3, 9)] {
            timing.observe_watermark(SavedWatermark::from_confirmed(at(seq)), start + ms(offset));
        }
        timing.receipt(
            OpId::FIRST,
            EditOutcome::Applied { at: at(2) },
            start + ms(20),
        );
        timing.observe_adoption(Some(at(2)), start + ms(21));
        assert_eq!(
            timing
                .events()
                .iter()
                .map(|event| (event.stage, event.elapsed))
                .collect::<Vec<_>>(),
            [
                (Stage::Input, Duration::ZERO),
                (Stage::Receipt, ms(20)),
                (Stage::Durable, ms(5)),
                (Stage::Adoption, ms(21)),
            ]
        );
        assert!(timing.tracked.is_empty());
    }

    // 同一个会话标识出现在另一运行时，编号相同的编辑也只有新运行自己的追踪。
    #[test]
    fn timing_context_includes_world_run_even_when_session_id_is_reused() {
        let mut timing = EditTiming::default();
        let session = SessionId::new(uuid::Uuid::from_u128(1));
        let now = Instant::now();
        let op = OpId::FIRST;
        timing.set_session(run(1), session, true);
        timing.submitted(op, now);
        timing.set_session(run(2), session, true);
        assert!(timing.tracked.is_empty());
        assert!(timing.pending_feedback.is_none());
        assert!(timing.events().is_empty());
        timing.submitted(op, now + Duration::from_secs(5));
        assert_eq!(timing.events()[0].run, run(2));
        assert_eq!(timing.events()[0].op, op);
        assert_eq!(timing.events()[0].elapsed, Duration::ZERO);
    }

    // 拒绝、无变化、完整采用和订阅退出都结清待就绪；持久保存计时可独立继续。
    #[test]
    fn settled_predictions_are_not_retried() {
        let mut timing = EditTiming::default();
        let run = run(1);
        let now = Instant::now();
        let session = SessionId::new(uuid::Uuid::from_u128(1));
        timing.set_session(run, session, true);
        let sub = SubscriptionId::new(session, NonZeroU64::MIN);
        let root = ChunkKey::new(space::SpaceId(1), [0; 3]).unwrap();
        let at = CommitPoint::baseline(run).next().unwrap();
        let rejected = OpId::FIRST;
        let unchanged = rejected.next().unwrap();
        let applied = unchanged.next().unwrap();
        let receipt_after_adoption = applied.next().unwrap();
        let cancelled = receipt_after_adoption.next().unwrap();
        for op in [
            rejected,
            unchanged,
            applied,
            receipt_after_adoption,
            cancelled,
        ] {
            timing.submitted(op, now);
            timing.predicted(op, sub, &[root], false);
        }
        timing.receipt(
            rejected,
            EditOutcome::Rejected(net::EditRejectReason::Backpressure),
            now,
        );
        timing.receipt(unchanged, EditOutcome::NoChange, now);
        timing.receipt(applied, EditOutcome::Applied { at }, now);
        timing.observe_adoption(Some(at), now);
        timing.receipt(receipt_after_adoption, EditOutcome::Applied { at }, now);
        let mut attempts = 0;
        timing.retry_predictions(Some((sub, at)), |roots| {
            assert_eq!(roots, [root]);
            attempts += 1;
            false
        });
        assert_eq!(attempts, 1);
        timing.retry_predictions(None, |_| panic!("已退订的覆盖不得重试"));
        timing.retry_predictions(Some((sub, at)), |_| panic!("已结清的待就绪不得恢复"));
        timing.observe_watermark(SavedWatermark::from_confirmed(at), now);
        assert!(
            timing
                .events()
                .iter()
                .any(|event| event.op == applied && event.stage == Stage::Durable)
        );
        assert!(
            !timing
                .events()
                .iter()
                .any(|event| event.stage == Stage::Prediction(Ok(true)))
        );
    }

    // 历史淘汰后不伪造耐久延迟；另一笔未预测也不复用第一笔的几何事件。
    #[test]
    fn history_eviction_and_prediction_miss_have_distinct_stages() {
        let mut timing = EditTiming::default();
        let run = run(1);
        let now = Instant::now();
        let first = OpId::FIRST;
        let second = first.next().unwrap();
        let at = |seq| CommitPoint::new(run, CommitSeq::new(seq));
        let session = SessionId::new(uuid::Uuid::from_u128(1));
        timing.set_session(run, session, true);
        timing.submitted(first, now);
        let subscription = SubscriptionId::new(session, NonZeroU64::MIN);
        let root = ChunkKey::new(space::SpaceId(1), [0; 3]).unwrap();
        timing.predicted(first, subscription, &[root], true);
        timing.submitted(second, now);
        timing.prediction_missed(second, PredictionMiss::NoChange);
        for seq in 1..=u64::try_from(MAX_WATERMARKS).unwrap() + 1 {
            timing.observe_watermark(SavedWatermark::from_confirmed(at(seq)), now);
        }
        timing.receipt(first, EditOutcome::Applied { at: at(1) }, now);
        assert!(
            timing
                .events()
                .iter()
                .any(|event| event.op == first && event.stage == Stage::DurableObservationEvicted)
        );
        assert!(timing.events().iter().any(|event| event.op == second
            && event.stage == Stage::Prediction(Err(PredictionMiss::NoChange))));
        assert!(
            !timing
                .events()
                .iter()
                .any(|event| event.op == second && event.stage == Stage::Prediction(Ok(true)))
        );
    }
}
