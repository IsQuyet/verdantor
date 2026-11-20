use std::{
    num::{NonZeroU32, NonZeroU64},
    sync::Arc,
    time::Instant,
};

use content::ContentId;
use net::{
    AuditEnd, AuditId, AuditOutcome, AuditStop, ClientControl, HoldingBoundary, HoldingInventory,
    HoldingInventoryBuilder,
};

use crate::{
    ClientAuditLimits, ClientFault, ConfirmedView, GroupId, ReplicaLimits,
    directory::HoldingEntries,
    facts::{AuditBarrier, Facts},
};

struct Construction {
    input: Option<HoldingEntries>,
    builder: HoldingInventoryBuilder,
}

struct Page {
    offset: u64,
    end: usize,
    entries: Vec<net::HoldingEntry>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BarrierPhase {
    Building,
    FrozenQueued,
    FrozenSent,
    EndedQueued,
    EndedSent,
}

pub(crate) struct ClientAudit {
    pub(crate) round: AuditId,
    pub(crate) group: Option<GroupId>,
    boundary: HoldingBoundary,
    started: Instant,
    ending_at: Option<Instant>,
    construction: Option<Construction>,
    inventory: Option<HoldingInventory>,
    page: Option<Page>,
    outgoing_page: Option<ClientControl>,
    next_offset: u64,
    phase: BarrierPhase,
    stop: Option<AuditStop>,
    outcome: Option<AuditOutcome>,
}

impl ClientAudit {
    pub(crate) fn new(
        round: AuditId,
        group: Option<GroupId>,
        boundary: HoldingBoundary,
        now: Instant,
    ) -> Self {
        Self {
            round,
            group,
            boundary,
            started: now,
            ending_at: None,
            construction: None,
            inventory: None,
            page: None,
            outgoing_page: None,
            next_offset: 0,
            phase: BarrierPhase::Building,
            stop: None,
            outcome: None,
        }
    }

    pub(crate) fn begin(
        &mut self,
        content: ContentId,
        view: &Arc<ConfirmedView>,
        replica: ReplicaLimits,
        limits: ClientAuditLimits,
        now: Instant,
    ) {
        let entries = view.held_len();
        if view.holding_boundary() != Some(self.boundary) {
            self.stop(AuditStop::BoundaryChanged, now);
            return;
        }
        if limits.max_duration.is_zero()
            || ClientAuditLimits::required_bytes(
                replica,
                entries,
                limits.page_entries.get() as usize,
            )
            .is_none_or(|bytes| bytes > limits.metadata_bytes.get())
        {
            self.stop(AuditStop::Capacity, now);
            return;
        }
        let Some(input) = view.holding_entries() else {
            self.stop(AuditStop::BoundaryChanged, now);
            return;
        };
        match HoldingInventoryBuilder::new(content, self.boundary, entries) {
            Ok(builder) => {
                self.construction = Some(Construction {
                    input: Some(input),
                    builder,
                });
            }
            Err(_) => self.stop(AuditStop::Capacity, now),
        }
    }

    pub(crate) const fn boundary(&self) -> HoldingBoundary {
        self.boundary
    }

    pub(crate) fn can_send_frozen(&self) -> bool {
        self.phase == BarrierPhase::FrozenQueued && self.stop.is_none() && self.outcome.is_none()
    }

    pub(crate) fn stop(&mut self, reason: AuditStop, now: Instant) {
        if self.stop.is_none() || matches!(reason, AuditStop::Cancelled | AuditStop::Recovering) {
            self.stop = Some(reason);
        }
        self.ending_at.get_or_insert(now);
        self.page = None;
        self.outgoing_page = None;
    }

    pub(crate) fn finish(
        &mut self,
        outcome: AuditOutcome,
        now: Instant,
        limits: ClientAuditLimits,
    ) -> Result<(), ClientFault> {
        self.check_deadline(now, limits)?;
        if self.outcome.is_some_and(|previous| previous != outcome) {
            return Err(ClientFault::AuditProtocol);
        }
        if self.phase != BarrierPhase::FrozenSent
            && !matches!(outcome, AuditOutcome::Aborted(_))
            && self.stop.is_none()
        {
            return Err(ClientFault::AuditProtocol);
        }
        self.outcome = Some(outcome);
        self.ending_at.get_or_insert(now);
        self.page = None;
        self.outgoing_page = None;
        Ok(())
    }

    pub(crate) fn closed(
        &mut self,
        outcome: AuditOutcome,
        now: Instant,
        limits: ClientAuditLimits,
    ) -> Result<(), ClientFault> {
        self.check_deadline(now, limits)?;
        if self.phase != BarrierPhase::EndedSent
            || self.outcome.is_some_and(|previous| previous != outcome)
        {
            return Err(ClientFault::AuditProtocol);
        }
        Ok(())
    }

    pub(crate) fn check_deadline(
        &mut self,
        now: Instant,
        limits: ClientAuditLimits,
    ) -> Result<(), ClientFault> {
        if let Some(ending) = self.ending_at {
            if now.saturating_duration_since(ending) >= limits.max_duration {
                return Err(ClientFault::AuditTimedOut);
            }
        } else if now.saturating_duration_since(self.started) >= limits.max_duration {
            self.stop(AuditStop::TimedOut, now);
        }
        Ok(())
    }

    pub(crate) fn read(
        &mut self,
        offset: u64,
        credit: NonZeroU32,
        limits: ClientAuditLimits,
        now: Instant,
    ) -> Result<(), ClientFault> {
        self.check_deadline(now, limits)?;
        if self.stop.is_some()
            || matches!(
                self.phase,
                BarrierPhase::EndedQueued | BarrierPhase::EndedSent
            )
        {
            return Ok(());
        }
        if self.phase != BarrierPhase::FrozenSent
            || self.outcome.is_some()
            || self.page.is_some()
            || self.outgoing_page.is_some()
            || offset != self.next_offset
            || credit > limits.page_entries
        {
            return Err(ClientFault::AuditProtocol);
        }
        let inventory = self.inventory.as_ref().ok_or(ClientFault::AuditProtocol)?;
        let slice = inventory
            .page(offset, credit)
            .map_err(|_| ClientFault::AuditProtocol)?;
        let start = usize::try_from(offset).map_err(|_| ClientFault::AuditProtocol)?;
        let mut entries = Vec::new();
        if entries.try_reserve_exact(slice.len()).is_err() {
            self.stop(AuditStop::Capacity, now);
            return Ok(());
        }
        self.page = Some(Page {
            offset,
            end: start + slice.len(),
            entries,
        });
        Ok(())
    }

    pub(crate) fn advance(
        &mut self,
        now: Instant,
        limits: ClientAuditLimits,
        through: Option<NonZeroU64>,
        facts: &mut Facts,
    ) -> Result<(), ClientFault> {
        self.check_deadline(now, limits)?;
        let mut work = limits.entries_per_tick.get();
        if self.stop.is_some() || self.outcome.is_some() {
            self.ending_at.get_or_insert(now);
            self.retire(&mut work);
            if self.construction.is_none()
                && !matches!(
                    self.phase,
                    BarrierPhase::EndedQueued | BarrierPhase::EndedSent
                )
            {
                let end = self.stop.map_or(AuditEnd::Finished, AuditEnd::Stopped);
                facts.push_barrier(AuditBarrier::Ended {
                    round: self.round,
                    end,
                })?;
                self.phase = BarrierPhase::EndedQueued;
                self.ending_at.get_or_insert(now);
            }
            return Ok(());
        }
        self.construct(&mut work, now)?;
        if self.inventory.is_some() && self.phase == BarrierPhase::Building {
            let digest = self
                .inventory
                .as_ref()
                .ok_or(ClientFault::AuditProtocol)?
                .digest();
            facts.push_barrier(AuditBarrier::Frozen {
                round: self.round,
                boundary: self.boundary,
                through,
                digest,
                page_entries: limits.page_entries,
            })?;
            self.phase = BarrierPhase::FrozenQueued;
        }
        self.copy_page(&mut work)
    }

    fn construct(&mut self, work: &mut usize, now: Instant) -> Result<(), ClientFault> {
        let Some(construction) = &mut self.construction else {
            return Ok(());
        };
        while *work > 0 {
            let Some(input) = &mut construction.input else {
                break;
            };
            let Some(entry) = input.next() else {
                construction.input = None;
                break;
            };
            *work -= 1;
            if construction.builder.insert(entry).is_err() {
                self.stop(AuditStop::Capacity, now);
                return Ok(());
            }
        }
        if construction.input.is_some() || *work == 0 {
            return Ok(());
        }
        let steps = *work;
        *work = 0;
        if construction
            .builder
            .advance(steps)
            .map_err(|_| ClientFault::AuditProtocol)?
        {
            let construction = self.construction.take().ok_or(ClientFault::AuditProtocol)?;
            self.inventory = Some(
                construction
                    .builder
                    .finish()
                    .map_err(|_| ClientFault::AuditProtocol)?,
            );
        }
        Ok(())
    }

    fn copy_page(&mut self, work: &mut usize) -> Result<(), ClientFault> {
        let Some(page) = &mut self.page else {
            return Ok(());
        };
        let inventory = self.inventory.as_ref().ok_or(ClientFault::AuditProtocol)?;
        let start = usize::try_from(page.offset).map_err(|_| ClientFault::AuditProtocol)?;
        while *work > 0 && start + page.entries.len() < page.end {
            page.entries
                .push(inventory.entries()[start + page.entries.len()]);
            *work -= 1;
        }
        if start + page.entries.len() == page.end {
            let page = self.page.take().ok_or(ClientFault::AuditProtocol)?;
            self.outgoing_page = Some(ClientControl::AuditPage {
                round: self.round,
                offset: page.offset,
                entries: page.entries.into_boxed_slice(),
            });
        }
        Ok(())
    }

    fn retire(&mut self, work: &mut usize) {
        let Some(construction) = &mut self.construction else {
            return;
        };
        while *work > 0 {
            let Some(input) = &mut construction.input else {
                break;
            };
            if input.next().is_none() {
                construction.input = None;
                break;
            }
            *work -= 1;
        }
        if construction.input.is_none() && *work > 0 && construction.builder.retire_step(*work) {
            self.construction = None;
        }
        *work = 0;
    }

    #[cfg(test)]
    pub(crate) fn force_frozen_for_test(&mut self) {
        self.phase = BarrierPhase::FrozenSent;
    }

    #[cfg(test)]
    pub(crate) fn queue_page_for_test(&mut self, control: ClientControl) {
        self.outgoing_page = Some(control);
    }

    #[cfg(test)]
    pub(crate) fn queue_frozen_for_test(&mut self) {
        self.phase = BarrierPhase::FrozenQueued;
    }

    #[cfg(test)]
    pub(crate) fn queue_ended_for_test(&mut self) {
        self.phase = BarrierPhase::EndedQueued;
    }

    #[cfg(test)]
    pub(crate) fn force_ended_for_test(&mut self, outcome: AuditOutcome, now: Instant) {
        self.phase = BarrierPhase::EndedSent;
        self.ending_at = Some(now);
        self.outcome = Some(outcome);
    }

    pub(crate) fn retire_disconnected(&mut self, work: usize) -> bool {
        self.page = None;
        self.outgoing_page = None;
        self.inventory = None;
        let mut remaining = work;
        self.retire(&mut remaining);
        self.construction.is_none()
    }

    pub(crate) fn take_page(&mut self) -> Option<ClientControl> {
        self.outgoing_page.take()
    }

    pub(crate) fn return_page(&mut self, control: ClientControl) {
        self.outgoing_page = Some(control);
    }

    pub(crate) fn sent(&mut self, control: &ClientControl) -> Result<(), ClientFault> {
        match control {
            ClientControl::AuditFrozen { round, .. } if *round == self.round => {
                if self.phase == BarrierPhase::FrozenQueued {
                    self.phase = BarrierPhase::FrozenSent;
                }
            }
            ClientControl::AuditEnded { round, .. }
                if *round == self.round && self.phase == BarrierPhase::EndedQueued =>
            {
                self.phase = BarrierPhase::EndedSent;
            }
            _ => return Err(ClientFault::AuditProtocol),
        }
        Ok(())
    }

    pub(crate) fn page_sent(&mut self, offset: u64, len: usize) -> Result<(), ClientFault> {
        if offset != self.next_offset {
            return Err(ClientFault::AuditProtocol);
        }
        self.next_offset = offset
            .checked_add(u64::try_from(len).map_err(|_| ClientFault::AuditProtocol)?)
            .ok_or(ClientFault::AuditProtocol)?;
        Ok(())
    }
}
