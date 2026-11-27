use std::{collections::VecDeque, time::Instant};

use bevy::log::{info, warn};
use edit::OpId;
use net::{EditOutcome, SessionId};
use world_state::{CommitPoint, SavedWatermark};

const MAX_TRACKED_EDITS: usize = 128;

#[derive(Debug, Default)]
pub(crate) struct EditTiming {
    session: Option<SessionId>,
    persistent: bool,
    pending_feedback: Option<OpId>,
    tracked: VecDeque<TrackedEdit>,
}

#[derive(Debug)]
struct TrackedEdit {
    session: SessionId,
    op: OpId,
    start: Instant,
    at: Option<CommitPoint>,
    adopted: bool,
    durable: bool,
}

impl EditTiming {
    pub(crate) fn set_session(&mut self, session: SessionId, persistent: bool) {
        self.persistent = persistent;
        if self.session != Some(session) {
            self.tracked.clear();
            self.pending_feedback = None;
            self.session = Some(session);
        }
    }

    pub(crate) fn submitted(&mut self, op: OpId, start: Instant) {
        let Some(session) = self.session else {
            return;
        };
        if self.tracked.len() == MAX_TRACKED_EDITS
            && let Some(expired) = self.tracked.pop_front()
        {
            warn!(
                ?session,
                op = expired.op.value(),
                "client.edit.timing_evicted"
            );
        }
        self.tracked.push_back(TrackedEdit {
            session,
            op,
            start,
            at: None,
            adopted: false,
            durable: !self.persistent,
        });
        self.pending_feedback = Some(op);
    }

    /// 窗口状态已写入；显示网格采用与窗口系统呈现有各自的时序。
    pub(crate) fn feedback(&mut self) {
        if let Some(op) = self.pending_feedback.take()
            && let Some(edit) = self.tracked.back().filter(|edit| edit.op == op)
        {
            edit.event("local_feedback", Instant::now());
        }
    }

    pub(crate) fn prepared(&self, op: OpId, ready: bool) {
        if let Some(edit) = self.tracked.back().filter(|edit| edit.op == op) {
            edit.event(
                if ready {
                    "prediction_geometry_ready"
                } else {
                    "prediction_geometry_unavailable"
                },
                Instant::now(),
            );
        }
    }

    pub(crate) fn receipt(&mut self, op: OpId, outcome: EditOutcome, now: Instant) {
        let Some(index) = self.tracked.iter().position(|tracked| tracked.op == op) else {
            return;
        };
        let edit = &mut self.tracked[index];
        match outcome {
            EditOutcome::Applied { at } => {
                edit.at = Some(at);
                edit.event("authority_receipt", now);
            }
            EditOutcome::NoChange => {
                edit.event("no_change", now);
                self.tracked.remove(index);
            }
            EditOutcome::Rejected(_) => {
                edit.event("rejected", now);
                self.tracked.remove(index);
            }
        }
    }

    pub(crate) fn observe(
        &mut self,
        confirmed: Option<CommitPoint>,
        saved: Option<SavedWatermark>,
        now: Instant,
    ) {
        self.tracked.retain_mut(|edit| {
            let Some(at) = edit.at else {
                return true;
            };
            if !edit.adopted
                && confirmed
                    .and_then(|observed| observed.compare(at).ok())
                    .is_some_and(std::cmp::Ordering::is_ge)
            {
                edit.adopted = true;
                edit.event("confirmed_adoption", now);
            }
            if !edit.durable && saved.is_some_and(|watermark| watermark.covers(at).unwrap_or(false))
            {
                edit.durable = true;
                edit.event("durable_watermark", now);
            }
            !(edit.adopted && edit.durable)
        });
    }
}

impl TrackedEdit {
    fn event(&self, stage: &'static str, now: Instant) {
        info!(
            target: "verdantor::edit_timing",
            session = ?self.session,
            op = self.op.value(),
            commit = self.at.map(|at| at.seq().value()),
            stage,
            elapsed_us = %now.saturating_duration_since(self.start).as_micros(),
            "client.edit.stage",
        );
    }
}
