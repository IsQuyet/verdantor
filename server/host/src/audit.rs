use std::{num::NonZeroU32, time::Instant};

use content::ContentId;
use net::{
    AuditEnd, AuditId, AuditOutcome, AuditStop, HoldingBoundary, HoldingDigest,
    HoldingDigestBuilder, HoldingEntry, HoldingInventoryBuilder, SendRejected, ServerControl,
    ServerTransport,
};

use crate::{
    DisconnectReason, HostAuditLimits,
    reconciliation::{HoldingEntries, HoldingReplacement, HoldingRetirement, Reconciliation},
};

#[derive(Clone, Copy)]
pub(crate) struct FrozenClaim {
    pub(crate) at: Instant,
    pub(crate) boundary: HoldingBoundary,
    pub(crate) digest: HoldingDigest,
    pub(crate) page_entries: NonZeroU32,
}

struct Building {
    input: Option<HoldingEntries>,
    builder: HoldingInventoryBuilder,
    expected: HoldingDigest,
    page_entries: NonZeroU32,
}

struct Reading {
    expected: HoldingDigest,
    digest: HoldingDigestBuilder,
    replacement: HoldingReplacement,
    received: u64,
    credit: NonZeroU32,
    requested: bool,
    page: Option<std::vec::IntoIter<HoldingEntry>>,
}

enum Stage {
    AwaitingFrozen,
    Building(Box<Building>),
    Reading(Box<Reading>),
    Deriving(Box<HoldingReplacement>),
    Ending(AuditOutcome),
    Closing { retiring: bool },
}

#[derive(Default)]
struct Garbage {
    input: Option<HoldingEntries>,
    builder: Option<HoldingInventoryBuilder>,
    replacement: Option<HoldingReplacement>,
    retirement: Option<HoldingRetirement>,
}

impl Garbage {
    fn advance(&mut self, work: &mut usize) -> bool {
        while *work > 0 {
            if let Some(input) = &mut self.input {
                let done = input.retire_step(1);
                *work -= 1;
                if done {
                    self.input = None;
                }
                continue;
            }
            if let Some(builder) = &mut self.builder {
                let done = builder.retire_step(1);
                *work -= 1;
                if done {
                    self.builder = None;
                }
                continue;
            }
            if let Some(replacement) = &mut self.replacement {
                let done = replacement.retire_step(1);
                *work -= 1;
                if done {
                    self.replacement = None;
                }
                continue;
            }
            if let Some(retirement) = &mut self.retirement {
                let done = retirement.advance(1);
                *work -= 1;
                if done {
                    self.retirement = None;
                }
                continue;
            }
            return true;
        }
        self.input.is_none()
            && self.builder.is_none()
            && self.replacement.is_none()
            && self.retirement.is_none()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuditControlId {
    Begin,
    Read { offset: u64, credit: NonZeroU32 },
    Finish(AuditOutcome),
    Closed(AuditOutcome),
}

/// 一个连接只保留一轮，目标订阅的 gate 随整轮持有，其他订阅独立供给。
pub(crate) struct AuditRound {
    id: AuditId,
    boundary: HoldingBoundary,
    started: Instant,
    ending_started: Option<Instant>,
    begin_sent: bool,
    frozen_seen: bool,
    control: Option<ServerControl>,
    stage: Stage,
    garbage: Garbage,
    #[cfg(test)]
    work_done: usize,
}

impl AuditRound {
    pub(crate) fn required_bytes(entries: usize) -> Option<usize> {
        // Stage 的最大箱装对象单独计入，Garbage 内联槽已包含于 Self。
        let stage = size_of::<Building>()
            .max(size_of::<Reading>())
            .max(size_of::<HoldingReplacement>());
        let builder = HoldingInventoryBuilder::required_bytes(entries)?;
        let page = entries.checked_mul(size_of::<HoldingEntry>())?;
        size_of::<Self>()
            .checked_add(stage)?
            .checked_add(builder)?
            .checked_add(page)
    }

    pub(crate) fn new(id: AuditId, boundary: HoldingBoundary, now: Instant) -> Self {
        Self {
            id,
            boundary,
            started: now,
            ending_started: None,
            begin_sent: false,
            frozen_seen: false,
            control: Some(ServerControl::AuditBegin {
                round: id,
                boundary,
            }),
            stage: Stage::AwaitingFrozen,
            garbage: Garbage::default(),
            #[cfg(test)]
            work_done: 0,
        }
    }

    pub(crate) const fn id(&self) -> AuditId {
        self.id
    }
    pub(crate) fn accepts_facts(&self) -> bool {
        !self.frozen_seen
    }

    pub(crate) const fn announced(&self) -> bool {
        self.begin_sent
    }

    pub(crate) fn ending(&self) -> bool {
        matches!(self.stage, Stage::Ending(_) | Stage::Closing { .. })
    }

    pub(crate) fn frozen(
        &mut self,
        claim: FrozenClaim,
        content: ContentId,
        reconciliation: &Reconciliation,
        held_limit: usize,
        limits: HostAuditLimits,
    ) -> Result<(), DisconnectReason> {
        self.check_deadline(claim.at, limits)?;
        if matches!(self.stage, Stage::Ending(_) | Stage::Closing { .. }) {
            return Ok(());
        }
        let FrozenClaim {
            at,
            boundary,
            digest: expected,
            page_entries,
        } = claim;
        if !matches!(self.stage, Stage::AwaitingFrozen)
            || !self.begin_sent
            || boundary != self.boundary
            || reconciliation.holding_boundary() != Some(boundary)
            || expected.count()
                > u64::try_from(held_limit).map_err(|_| DisconnectReason::Capacity)?
            || !limits.valid(held_limit, 1)
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        self.frozen_seen = true;
        if reconciliation.holding_work_len() > held_limit {
            let outcome = AuditOutcome::Aborted(AuditStop::Capacity);
            self.finish(outcome, at);
            return Ok(());
        }
        let input = reconciliation
            .holding_entries()
            .ok_or(DisconnectReason::InvalidRequest)?;
        let builder = HoldingInventoryBuilder::new(content, boundary, input.len())
            .map_err(|_| DisconnectReason::Capacity)?;
        self.stage = Stage::Building(Box::new(Building {
            input: Some(input),
            builder,
            expected,
            page_entries,
        }));
        Ok(())
    }

    pub(crate) fn page(
        &mut self,
        offset: u64,
        entries: Box<[HoldingEntry]>,
        now: Instant,
        limits: HostAuditLimits,
    ) -> Result<(), DisconnectReason> {
        self.check_deadline(now, limits)?;
        if matches!(self.stage, Stage::Ending(_) | Stage::Closing { .. }) {
            return Ok(());
        }
        let Stage::Reading(reading) = &mut self.stage else {
            return Err(DisconnectReason::InvalidRequest);
        };
        let remaining = reading
            .expected
            .count()
            .checked_sub(reading.received)
            .ok_or(DisconnectReason::InvalidRequest)?;
        let expected = remaining.min(u64::from(reading.credit.get()));
        if !reading.requested
            || reading.page.is_some()
            || offset != reading.received
            || u64::try_from(entries.len()).ok() != Some(expected)
            || expected == 0
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        reading.requested = false;
        reading.page = Some(entries.into_vec().into_iter());
        Ok(())
    }

    fn discard_stage(&mut self, next: Stage) {
        let previous = std::mem::replace(&mut self.stage, next);
        match previous {
            Stage::Building(building) => {
                let Building { input, builder, .. } = *building;
                if input.is_some() {
                    self.garbage.input = input;
                }
                self.garbage.builder = Some(builder);
            }
            Stage::Reading(reading) => self.garbage.replacement = Some(reading.replacement),
            Stage::Deriving(replacement) => self.garbage.replacement = Some(*replacement),
            Stage::AwaitingFrozen | Stage::Ending(_) | Stage::Closing { .. } => {}
        }
    }

    fn finish(&mut self, outcome: AuditOutcome, now: Instant) {
        self.discard_stage(Stage::Ending(outcome));
        self.control = Some(ServerControl::AuditFinish {
            round: self.id,
            outcome,
        });
        self.ending_started.get_or_insert(now);
    }

    pub(crate) fn ended(
        &mut self,
        end: AuditEnd,
        now: Instant,
        limits: HostAuditLimits,
    ) -> Result<(), DisconnectReason> {
        self.check_deadline(now, limits)?;
        if let Stage::Closing { .. } = self.stage {
            return Ok(());
        }
        let outcome = match (&self.stage, end) {
            (Stage::Ending(outcome), _) => *outcome,
            (_, AuditEnd::Stopped(reason)) => AuditOutcome::Aborted(reason),
            (_, AuditEnd::Finished) => return Err(DisconnectReason::InvalidRequest),
        };
        let retiring = matches!(
            end,
            AuditEnd::Stopped(AuditStop::Cancelled | AuditStop::Recovering)
        );
        self.discard_stage(Stage::Closing { retiring });
        self.control = Some(ServerControl::AuditClosed {
            round: self.id,
            outcome,
        });
        self.ending_started.get_or_insert(now);
        Ok(())
    }

    pub(crate) fn retire_disconnected(&mut self, work: usize) -> bool {
        if !matches!(self.stage, Stage::Closing { .. }) {
            self.discard_stage(Stage::Closing { retiring: true });
            self.control = None;
        }
        let mut work = work;
        self.garbage.advance(&mut work)
    }

    pub(crate) fn removed(&mut self, now: Instant) {
        if !matches!(self.stage, Stage::Ending(_) | Stage::Closing { .. }) {
            self.finish(AuditOutcome::Aborted(AuditStop::Cancelled), now);
        }
    }

    pub(crate) fn check_deadline(
        &mut self,
        now: Instant,
        limits: HostAuditLimits,
    ) -> Result<(), DisconnectReason> {
        if let Some(ending) = self.ending_started {
            if now.saturating_duration_since(ending) >= limits.max_duration {
                return Err(DisconnectReason::TimedOut);
            }
        } else if now.saturating_duration_since(self.started) >= limits.max_duration {
            if !self.begin_sent {
                return Err(DisconnectReason::TimedOut);
            }
            self.finish(AuditOutcome::Aborted(AuditStop::TimedOut), now);
        }
        Ok(())
    }

    pub(crate) fn advance(
        &mut self,
        reconciliation: Option<&mut Reconciliation>,
        content: ContentId,
        held_limit: usize,
        limits: HostAuditLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.check_deadline(now, limits)?;
        let mut work = limits.entries_per_tick_per_connection.get();
        let initial = work;
        self.garbage.advance(&mut work);
        if let Some(reconciliation) = reconciliation {
            while work > 0 {
                let progressed = self.step(reconciliation, content, held_limit, limits, now)?;
                if !progressed {
                    break;
                }
                work -= 1;
            }
        }
        #[cfg(test)]
        {
            self.work_done = initial - work;
        }
        #[cfg(not(test))]
        let _ = initial;
        Ok(())
    }

    fn step(
        &mut self,
        reconciliation: &mut Reconciliation,
        content: ContentId,
        held_limit: usize,
        limits: HostAuditLimits,
        now: Instant,
    ) -> Result<bool, DisconnectReason> {
        match &mut self.stage {
            Stage::Building(building) => {
                if let Some(input) = &mut building.input {
                    if let Some(entry) = input.next() {
                        building
                            .builder
                            .insert(entry)
                            .map_err(|_| DisconnectReason::InvalidRequest)?;
                        return Ok(true);
                    }
                    self.garbage.input = building.input.take();
                }
                if !building
                    .builder
                    .advance(1)
                    .map_err(|_| DisconnectReason::InvalidRequest)?
                {
                    return Ok(true);
                }
                self.finish_build(reconciliation, content, held_limit, limits, now)?;
                Ok(true)
            }
            Stage::Reading(reading) => {
                if let Some(page) = &mut reading.page {
                    if let Some(entry) = page.next() {
                        reading
                            .digest
                            .push(entry)
                            .map_err(|_| DisconnectReason::InvalidRequest)?;
                        reading.replacement.push(entry)?;
                        reading.received = reading
                            .received
                            .checked_add(1)
                            .ok_or(DisconnectReason::Capacity)?;
                        return Ok(true);
                    }
                    reading.page = None;
                }
                if reading.received == reading.expected.count() {
                    self.finish_read()?;
                    return Ok(true);
                }
                if !reading.requested && self.control.is_none() {
                    self.control = Some(ServerControl::AuditRead {
                        round: self.id,
                        offset: reading.received,
                        credit: reading.credit,
                    });
                }
                Ok(false)
            }
            Stage::Deriving(replacement) => {
                if reconciliation.advance_holdings(replacement, 1)? {
                    let previous =
                        std::mem::replace(&mut self.stage, Stage::Ending(AuditOutcome::Reconciled));
                    let Stage::Deriving(replacement) = previous else {
                        return Err(DisconnectReason::InvalidRequest);
                    };
                    self.garbage.retirement = Some(reconciliation.install_holdings(*replacement)?);
                    self.finish(AuditOutcome::Reconciled, now);
                }
                Ok(true)
            }
            Stage::AwaitingFrozen | Stage::Ending(_) | Stage::Closing { .. } => Ok(false),
        }
    }

    fn finish_build(
        &mut self,
        reconciliation: &Reconciliation,
        content: ContentId,
        held_limit: usize,
        limits: HostAuditLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let previous = std::mem::replace(&mut self.stage, Stage::AwaitingFrozen);
        let Stage::Building(building) = previous else {
            return Err(DisconnectReason::InvalidRequest);
        };
        let Building {
            builder,
            expected,
            page_entries,
            ..
        } = *building;
        let inventory = builder
            .finish()
            .map_err(|_| DisconnectReason::InvalidRequest)?;
        if inventory.digest() == expected {
            self.finish(AuditOutcome::Matched, now);
        } else {
            let credit = NonZeroU32::new(page_entries.get().min(limits.page_entries.get()).min(
                u32::try_from(limits.entries_per_tick_per_connection.get()).unwrap_or(u32::MAX),
            ))
            .ok_or(DisconnectReason::Capacity)?;
            self.stage = Stage::Reading(Box::new(Reading {
                expected,
                digest: HoldingDigestBuilder::new(content, self.boundary),
                replacement: reconciliation.begin_holdings(self.boundary, held_limit)?,
                received: 0,
                credit,
                requested: false,
                page: None,
            }));
        }
        Ok(())
    }

    fn finish_read(&mut self) -> Result<(), DisconnectReason> {
        let previous = std::mem::replace(&mut self.stage, Stage::AwaitingFrozen);
        let Stage::Reading(reading) = previous else {
            return Err(DisconnectReason::InvalidRequest);
        };
        let Reading {
            digest,
            expected,
            replacement,
            ..
        } = *reading;
        if digest.finish() != expected {
            self.garbage.replacement = Some(replacement);
            return Err(DisconnectReason::InvalidRequest);
        }
        self.stage = Stage::Deriving(Box::new(replacement));
        Ok(())
    }

    pub(crate) fn control_id(&self) -> Option<AuditControlId> {
        if matches!(self.stage, Stage::Closing { .. })
            && (self.garbage.input.is_some()
                || self.garbage.builder.is_some()
                || self.garbage.replacement.is_some()
                || self.garbage.retirement.is_some())
        {
            return None;
        }
        match self.control.as_ref()? {
            ServerControl::AuditBegin { .. } => Some(AuditControlId::Begin),
            ServerControl::AuditRead { offset, credit, .. } => Some(AuditControlId::Read {
                offset: *offset,
                credit: *credit,
            }),
            ServerControl::AuditFinish { outcome, .. } => Some(AuditControlId::Finish(*outcome)),
            ServerControl::AuditClosed { outcome, .. } => Some(AuditControlId::Closed(*outcome)),
            _ => None,
        }
    }

    pub(crate) fn send(
        &mut self,
        transport: &mut dyn ServerTransport,
        budget: &mut usize,
        limits: HostAuditLimits,
        now: Instant,
    ) -> Result<Option<bool>, DisconnectReason> {
        self.check_deadline(now, limits)?;
        if *budget == 0 {
            return Ok(None);
        }
        if matches!(self.stage, Stage::Closing { .. }) {
            let mut zero = 0;
            if !self.garbage.advance(&mut zero) {
                return Ok(None);
            }
        }
        let Some(control) = self.control.take() else {
            return Ok(None);
        };
        match transport.try_send_control(control) {
            Ok(()) => {
                *budget -= 1;
                match &mut self.stage {
                    Stage::AwaitingFrozen => self.begin_sent = true,
                    Stage::Reading(reading) => reading.requested = true,
                    Stage::Closing { retiring } => return Ok(Some(*retiring)),
                    Stage::Building(_) | Stage::Deriving(_) | Stage::Ending(_) => {}
                }
                Ok(None)
            }
            Err(SendRejected::Full(control)) => {
                self.control = Some(control);
                Ok(None)
            }
            Err(SendRejected::TooLarge(_)) => Err(DisconnectReason::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => Err(DisconnectReason::PeerClosed),
        }
    }

    #[cfg(test)]
    pub(crate) fn replacement_retirement_pending(&self) -> bool {
        self.garbage.replacement.is_some()
    }

    #[cfg(test)]
    pub(crate) const fn work_done(&self) -> usize {
        self.work_done
    }
}
