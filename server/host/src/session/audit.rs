use std::time::Instant;

use net::{AuditId, ClientControl};
use world::Residency;
use worldgen::Generator;

use super::owner::Session;
use crate::{
    DisconnectReason, SessionLimits,
    audit::{AuditRound, FrozenClaim},
    cache::CacheClaim,
};

impl Session {
    pub(super) fn cache_control<G: Generator + 'static>(
        &mut self,
        control: ClientControl,
        residency: &Residency<G>,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<Option<ClientControl>, DisconnectReason> {
        match control {
            ClientControl::CacheOffer {
                world,
                content,
                entries,
                page_entries,
            } => {
                self.cache.offer(
                    CacheClaim {
                        world,
                        content,
                        entries,
                        page_entries,
                        at: now,
                    },
                    (residency.run_id().world, residency.content_id()),
                    limits.cache,
                )?;
            }
            ClientControl::CachePage { offset, entries } => {
                self.cache.page(offset, entries, now)?;
            }
            other => return Ok(Some(other)),
        }
        Ok(None)
    }

    pub(super) fn audit_control(
        &mut self,
        control: ClientControl,
        content: content::ContentId,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<Option<ClientControl>, DisconnectReason> {
        let round = match &control {
            ClientControl::AuditFrozen { round, .. }
            | ClientControl::AuditPage { round, .. }
            | ClientControl::AuditEnded { round, .. } => *round,
            _ => return Ok(Some(control)),
        };
        if round.subscription().session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        let Some(audit) = &mut self.audit else {
            return if self.retired_audit == Some(round) {
                Ok(None)
            } else {
                Err(DisconnectReason::InvalidRequest)
            };
        };
        if audit.id() != round {
            return Err(DisconnectReason::InvalidRequest);
        }
        audit.check_deadline(now, limits.audit)?;
        match control {
            ClientControl::AuditFrozen {
                boundary,
                through,
                digest,
                page_entries,
                ..
            } => {
                if audit.accepts_facts()
                    && self.last_fact.as_ref().map(|(fact, _)| *fact) != through
                {
                    return Err(DisconnectReason::InvalidRequest);
                }
                if audit.ending() {
                    return Ok(None);
                }
                let reconciliation = &self
                    .subscriptions
                    .get(&round.subscription().serial().get())
                    .ok_or(DisconnectReason::InvalidRequest)?
                    .reconciliation;
                audit.frozen(
                    FrozenClaim {
                        at: now,
                        boundary,
                        digest,
                        page_entries,
                    },
                    content,
                    reconciliation,
                    limits.held_chunks_per_subscription.get(),
                    limits.audit,
                )?;
            }
            ClientControl::AuditPage {
                offset, entries, ..
            } => audit.page(offset, entries, now, limits.audit)?,
            ClientControl::AuditEnded { end, .. } => audit.ended(end, now, limits.audit)?,
            _ => return Err(DisconnectReason::InvalidRequest),
        }
        Ok(None)
    }

    pub(super) fn start_audit(
        &mut self,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        for subscription in self.subscriptions.values_mut() {
            if subscription.audit_at.is_none()
                && subscription.reconciliation.holding_boundary().is_some()
            {
                subscription.audit_at = now.checked_add(limits.audit.interval);
                if subscription.audit_at.is_none() {
                    return Err(DisconnectReason::TimedOut);
                }
            }
        }
        if self.audit.is_some() {
            return Ok(());
        }
        if self.draining_audit.is_none() {
            self.draining_audit = self
                .subscriptions
                .values()
                .filter(|subscription| {
                    !subscription.retiring && subscription.audit_at.is_some_and(|at| at <= now)
                })
                .min_by_key(|subscription| (subscription.audit_at, subscription.id.serial()))
                .map(|subscription| subscription.id);
        }
        let Some(id) = self.draining_audit else {
            return Ok(());
        };
        let subscription = &self.subscriptions[&id.serial().get()];
        if subscription.delivery.is_some() || subscription.reconciliation.has_pending() {
            return Ok(());
        }
        let boundary = subscription
            .reconciliation
            .holding_boundary()
            .ok_or(DisconnectReason::InvalidRequest)?;
        let serial = self.next_audit.ok_or(DisconnectReason::InvalidRequest)?;
        self.next_audit = serial.checked_add(1);
        self.audit = Some(AuditRound::new(AuditId::new(id, serial), boundary, now));
        self.draining_audit = None;
        Ok(())
    }

    pub(super) fn advance_audit<G: Generator + 'static>(
        &mut self,
        residency: &Residency<G>,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let Some(audit) = &mut self.audit else {
            return Ok(());
        };
        let reconciliation = self
            .subscriptions
            .get_mut(&audit.id().subscription().serial().get())
            .map(|subscription| &mut subscription.reconciliation);
        audit.advance(
            reconciliation,
            residency.content_id(),
            limits.held_chunks_per_subscription.get(),
            limits.audit,
            now,
        )
    }
}
