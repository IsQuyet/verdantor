use std::time::Instant;

use net::{AuditId, AuditStop, ReceiveError, ServerControl};

use super::session::{ClientSession, Link, Retirement};
use crate::{ClientFault, SyncState, audit::ClientAudit};

impl ClientSession {
    pub(super) fn receive_control(
        &mut self,
        control: ServerControl,
        now: Instant,
    ) -> Result<(), ClientFault> {
        match control {
            ServerControl::InterestResult(response) => {
                let response = *response;
                if let Some(id) = self.group_for(response.subscription())
                    && let Some(group) = self.groups.get_mut(&id)
                {
                    group.interest.receive(response, self.interest_capacity)?;
                }
                Ok(())
            }
            ServerControl::CacheRead { offset, credit } => self
                .cache
                .as_mut()
                .ok_or(ClientFault::CacheProtocol)?
                .read(offset, credit, now),
            ServerControl::CacheReady { accepted } => self
                .cache
                .as_mut()
                .ok_or(ClientFault::CacheProtocol)?
                .finish(accepted, now),
            ServerControl::CachedTarget { batch, target } => {
                if let Some(id) = self.group_for(batch.subscription()) {
                    let cached = self
                        .cache
                        .as_ref()
                        .and_then(|cache| cache.get(target.key()));
                    let result = self
                        .groups
                        .get_mut(&id)
                        .map(|group| group.replica.receive_cached(batch, *target, cached, now));
                    if let Some(Err(error)) = result {
                        self.handle_error(id, error);
                    }
                }
                Ok(())
            }
            ServerControl::AuditBegin { round, boundary } => self.begin_audit(round, boundary, now),
            ServerControl::AuditRead {
                round,
                offset,
                credit,
            } => self.receive_audit_read(round, offset, credit, now),
            ServerControl::AuditFinish { round, outcome } => {
                if self.last_closed_audit == Some((round, outcome)) {
                    return Ok(());
                }
                let audit = self
                    .audit
                    .as_mut()
                    .filter(|audit| audit.round == round)
                    .ok_or(ClientFault::AuditProtocol)?;
                audit.finish(outcome, now, self.limits.audit)
            }
            ServerControl::AuditClosed { round, outcome } => {
                if self.last_closed_audit == Some((round, outcome)) {
                    return Ok(());
                }
                let audit = self
                    .audit
                    .as_mut()
                    .filter(|audit| audit.round == round)
                    .ok_or(ClientFault::AuditProtocol)?;
                audit.closed(outcome, now, self.limits.audit)?;
                self.last_closed_audit = Some((round, outcome));
                self.audit = None;
                Ok(())
            }
            ServerControl::EditOutcome { op_id, outcome } => {
                self.receive_edit_outcome(op_id, outcome)
            }
            ServerControl::SavedWatermark(watermark) => {
                self.edit.receive_watermark(self.run, watermark)
            }
            ServerControl::CharacterMotion(response) => self.receive_motion(*response),
            ServerControl::CharacterStream(update) => self.receive_motion_stream(*update),
            control => {
                let subscription = match &control {
                    ServerControl::Manifest(manifest) => manifest.id().subscription(),
                    ServerControl::Cancelled(batch) => batch.subscription(),
                    _ => return Err(ClientFault::AuditProtocol),
                };
                if let Some(id) = self.group_for(subscription) {
                    if let ServerControl::Manifest(manifest) = &control {
                        self.validate_manifest_approval(subscription, manifest.approval())?;
                    }
                    let result = self
                        .groups
                        .get_mut(&id)
                        .map(|group| group.replica.receive_control(control, now));
                    if let Some(Err(error)) = result {
                        self.handle_error(id, error);
                    }
                }
                Ok(())
            }
        }
    }

    fn receive_audit_read(
        &mut self,
        round: AuditId,
        offset: u64,
        credit: std::num::NonZeroU32,
        now: Instant,
    ) -> Result<(), ClientFault> {
        if self
            .last_closed_audit
            .is_some_and(|(closed, _)| closed == round)
        {
            return Ok(());
        }
        let audit = self
            .audit
            .as_mut()
            .filter(|audit| audit.round == round)
            .ok_or(ClientFault::AuditProtocol)?;
        audit.read(offset, credit, self.limits.audit, now)
    }

    pub(super) fn begin_audit(
        &mut self,
        round: AuditId,
        boundary: net::HoldingBoundary,
        now: Instant,
    ) -> Result<(), ClientFault> {
        if round.subscription().session() != self.session
            || boundary.batch().subscription() != round.subscription()
        {
            return Err(ClientFault::AuditProtocol);
        }
        if let Some(audit) = &self.audit {
            return if audit.round == round && audit.boundary() == boundary {
                Ok(())
            } else {
                Err(ClientFault::AuditProtocol)
            };
        }
        if round.serial().get() <= self.latest_audit {
            return Err(ClientFault::AuditProtocol);
        }
        self.latest_audit = round.serial().get();
        let group_id = self
            .groups
            .iter()
            .find_map(|(&id, group)| (group.sent == Some(round.subscription())).then_some(id));
        let mut audit = ClientAudit::new(round, group_id, boundary, now);
        if let Some(id) = group_id {
            let group = self.groups.get_mut(&id).ok_or(ClientFault::AuditProtocol)?;
            group.replica.freeze_candidates();
            if group.desired.is_none() {
                group.audit_retiring = true;
                audit.stop(AuditStop::Cancelled, now);
            } else if group.replica.subscription() != round.subscription() {
                group.audit_retiring = true;
                group.retirement = Retirement::DeferredRestart;
                audit.stop(AuditStop::Cancelled, now);
            } else if group.replica.state() == SyncState::NeedsResync {
                group.audit_retiring = true;
                group.retirement = Retirement::DeferredRecovery;
                audit.stop(AuditStop::Recovering, now);
            } else {
                audit.begin(
                    self.content.id(),
                    group.replica.confirmed(),
                    self.limits.replica,
                    self.limits.audit,
                    now,
                );
            }
        } else {
            audit.stop(AuditStop::Cancelled, now);
        }
        self.audit = Some(audit);
        Ok(())
    }

    pub(crate) fn receive(&mut self, now: Instant) {
        for _ in 0..self.limits.receive_control.get() {
            let incoming = match &mut self.link {
                Link::Online(transport) => transport.try_receive_control(self.limits.receive),
                _ => return,
            };
            match incoming {
                Ok(control) => {
                    if let Err(fault) = self.receive_control(control, now) {
                        self.fail(fault);
                        return;
                    }
                }
                Err(ReceiveError::Empty) => break,
                Err(ReceiveError::Disconnected) => {
                    self.disconnect();
                    return;
                }
                Err(ReceiveError::TooLarge) => {
                    self.fail(ClientFault::MessageTooLarge);
                    return;
                }
            }
        }
        for _ in 0..self.limits.receive_chunks.get() {
            let incoming = match &mut self.link {
                Link::Online(transport) => transport.try_receive_chunk(self.limits.receive),
                _ => return,
            };
            match incoming {
                Ok(result) => {
                    if let Some(id) = self.group_for(result.batch.subscription())
                        && let Some(group) = self.groups.get_mut(&id)
                        && let Err(error) = group.replica.receive_chunk(result, now)
                    {
                        self.handle_error(id, error);
                    }
                }
                Err(ReceiveError::Empty) => break,
                Err(ReceiveError::Disconnected) => {
                    self.disconnect();
                    return;
                }
                Err(ReceiveError::TooLarge) => {
                    self.fail(ClientFault::MessageTooLarge);
                    return;
                }
            }
        }
        for group in self.groups.values_mut() {
            if group.replica.expire(now) {
                group
                    .prediction
                    .clear(self.limits.replica.confirmed_chunks.get());
            }
        }
    }
}
