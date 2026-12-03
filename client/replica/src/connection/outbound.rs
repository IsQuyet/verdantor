use std::time::Instant;

use net::{AuditStop, ClientControl, SendRejected};

use super::session::{ClientSession, ConnectionStatus, Link, Retirement};
use crate::{ClientFault, SyncState, cache::CacheExchange};

pub(super) enum SendProgress {
    Sent,
    Idle,
    Blocked,
}

impl ClientSession {
    fn recover(&mut self, now: Instant) -> Result<(), ClientFault> {
        let failed: Vec<_> = self
            .groups
            .iter()
            .filter_map(|(&id, group)| {
                (group.desired.is_some()
                    && group.replica.state() == SyncState::NeedsResync
                    && group.retirement != Retirement::DeferredRecovery)
                    .then_some(id)
            })
            .collect();
        for id in failed {
            if let Some(audit) = &mut self.audit
                && audit.group == Some(id)
            {
                audit.check_deadline(now, self.limits.audit)?;
                audit.stop(AuditStop::Recovering, now);
                if let Some(group) = self.groups.get_mut(&id) {
                    group.audit_retiring = true;
                    group.retirement = Retirement::DeferredRecovery;
                }
                continue;
            }
            if self
                .groups
                .get(&id)
                .is_some_and(|group| group.attempts >= self.limits.resync_attempts.get())
            {
                return Err(ClientFault::ResyncLimit { group: id });
            }
            let subscription = self.allocate().ok_or(ClientFault::CounterExhausted)?;
            if let Some(group) = self.groups.get_mut(&id) {
                group
                    .replica
                    .restart(subscription)
                    .map_err(|error| ClientFault::Replica { group: id, error })?;
                group.interest.restart();
                group.attempts += 1;
                group.retirement = Retirement::Resync;
            }
        }
        Ok(())
    }

    pub(crate) fn send(&mut self) {
        if self.status() != ConnectionStatus::Online {
            if self.audit.as_mut().is_some_and(|audit| {
                audit.retire_disconnected(self.limits.audit.entries_per_tick.get())
            }) {
                self.audit = None;
            }
            if self
                .cache
                .as_mut()
                .is_some_and(CacheExchange::retire_disconnected)
            {
                self.cache = None;
            }
            return;
        }
        let now = Instant::now();
        let result = self.recover(now).and_then(|()| {
            if let Some(cache) = &mut self.cache {
                cache.advance(now)?;
            }
            let through = self.fact_prefix();
            if let Some(audit) = &mut self.audit {
                audit.advance(now, self.limits.audit, through, &mut self.facts)?;
            }
            self.send_latest()
        });
        match result {
            Err(fault) => self.fail(fault),
            Ok(()) if self.status() == ConnectionStatus::Disconnected => self.disconnect(),
            Ok(()) => {}
        }
    }

    fn send_latest(&mut self) -> Result<(), ClientFault> {
        const CLASSES: u8 = 6;
        if self.cache.as_ref().is_some_and(|cache| !cache.ready()) {
            self.send_cache()?;
            return Ok(());
        }
        let mut sent = 0;
        let mut idle = 0;
        while sent < self.limits.send_control.get() && idle < CLASSES {
            let class = self.send_class;
            let progress = match class {
                0 => self.send_fact(Instant::now())?,
                1 => self.send_page(Instant::now())?,
                2 => self.send_edit()?,
                3 => self.send_group_control()?,
                4 => self.send_motion_stream()?,
                _ => self.send_movement_switch()?,
            };
            match progress {
                SendProgress::Sent => {
                    self.send_class = (class + 1) % CLASSES;
                    sent += 1;
                    idle = 0;
                }
                SendProgress::Idle => {
                    self.send_class = (class + 1) % CLASSES;
                    idle += 1;
                }
                // 字节背压保留本类的服务责任，后到小消息不能抢走正在积累的空间。
                SendProgress::Blocked => break,
            }
        }
        Ok(())
    }

    fn send_movement_switch(&mut self) -> Result<SendProgress, ClientFault> {
        let Some(pending) = self.movement_switch.as_ref() else {
            return Ok(SendProgress::Idle);
        };
        if pending.sent || !self.edit.outbound_is_empty() {
            return Ok(SendProgress::Idle);
        }
        let control = ClientControl::SwitchMovement(pending.request);
        if send_one(&mut self.link, control)? {
            self.movement_switch
                .as_mut()
                .ok_or(ClientFault::UnexpectedMotion)?
                .sent = true;
            Ok(SendProgress::Sent)
        } else if self.status() == ConnectionStatus::Online {
            Ok(SendProgress::Blocked)
        } else {
            Ok(SendProgress::Idle)
        }
    }

    fn send_cache(&mut self) -> Result<(), ClientFault> {
        let Some(cache) = &mut self.cache else {
            return Ok(());
        };
        let now = Instant::now();
        let Some((control, sent)) = cache.take_control(now)? else {
            return Ok(());
        };
        let Link::Online(transport) = &mut self.link else {
            cache.return_control(control);
            return Ok(());
        };
        match transport.try_send(control) {
            Ok(()) => cache.control_sent(sent, now),
            Err(SendRejected::Full(control)) => {
                cache.return_control(control);
                Ok(())
            }
            Err(SendRejected::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => {
                self.link = Link::Disconnected;
                Ok(())
            }
        }
    }

    pub(super) fn send_fact(&mut self, now: Instant) -> Result<SendProgress, ClientFault> {
        if self.facts.front().is_none() {
            return Ok(SendProgress::Idle);
        }
        if let Some(audit) = &mut self.audit {
            audit.check_deadline(now, self.limits.audit)?;
        }
        if let Some(crate::facts::QueuedFact::Barrier(barrier)) = self.facts.front() {
            let (round, frozen) = match barrier {
                crate::facts::AuditBarrier::Frozen { round, .. } => (*round, true),
                crate::facts::AuditBarrier::Ended { round, .. } => (*round, false),
            };
            let audit = self
                .audit
                .as_ref()
                .filter(|audit| audit.round == round)
                .ok_or(ClientFault::AuditProtocol)?;
            if frozen && !audit.can_send_frozen() {
                self.facts.pop();
                return Ok(SendProgress::Sent);
            }
        }
        let Some(pending) = self.facts.front() else {
            return Ok(SendProgress::Idle);
        };
        let control = pending.control();
        #[cfg(feature = "profiling")]
        let installed_receipt = match &control {
            ClientControl::Installed { fact, batch, .. } => Some((*fact, *batch)),
            _ => None,
        };
        #[cfg(feature = "profiling")]
        let _installed_span = installed_receipt.map(|(fact, batch)| {
            tracing::info_span!(
                target: "verdantor::profiling",
                "replica.installed.send",
                subscription = ?batch.subscription(),
                batch = ?batch,
                fact_serial = fact.get(),
            )
            .entered()
        });
        let barrier = matches!(
            control,
            ClientControl::AuditFrozen { .. } | ClientControl::AuditEnded { .. }
        );
        let notification = barrier.then(|| control.clone());
        let sent = match send_one(&mut self.link, control) {
            Ok(sent) => sent,
            Err(error) => {
                #[cfg(feature = "profiling")]
                if let Some((fact, batch)) = installed_receipt {
                    tracing::info!(
                        target: "verdantor::profiling",
                        subscription = ?batch.subscription(),
                        batch = ?batch,
                        fact_serial = fact.get(),
                        outcome = "message_too_large",
                        "replica.installed.send.result",
                    );
                }
                return Err(error);
            }
        };
        if !sent {
            #[cfg(feature = "profiling")]
            if let Some((fact, batch)) = installed_receipt {
                tracing::info!(
                    target: "verdantor::profiling",
                    subscription = ?batch.subscription(),
                    batch = ?batch,
                    fact_serial = fact.get(),
                    outcome = if self.status() == ConnectionStatus::Online {
                        "capacity_blocked"
                    } else {
                        "disconnected"
                    },
                    "replica.installed.send.result",
                );
            }
            return Ok(SendProgress::Blocked);
        }
        self.facts.pop();
        #[cfg(feature = "profiling")]
        if let Some((fact, batch)) = installed_receipt {
            tracing::info!(
                target: "verdantor::profiling",
                subscription = ?batch.subscription(),
                batch = ?batch,
                fact_serial = fact.get(),
                outcome = "accepted_by_transport",
                "replica.installed.send.result",
            );
        }
        if let Some(control) = notification {
            self.audit
                .as_mut()
                .ok_or(ClientFault::AuditProtocol)?
                .sent(&control)?;
        }
        Ok(SendProgress::Sent)
    }

    pub(super) fn send_page(&mut self, now: Instant) -> Result<SendProgress, ClientFault> {
        let Some(audit) = &mut self.audit else {
            return Ok(SendProgress::Idle);
        };
        audit.check_deadline(now, self.limits.audit)?;
        let Some(control) = audit.take_page() else {
            return Ok(SendProgress::Idle);
        };
        let (offset, len) = match &control {
            ClientControl::AuditPage {
                offset, entries, ..
            } => (*offset, entries.len()),
            _ => return Err(ClientFault::AuditProtocol),
        };
        let Link::Online(transport) = &mut self.link else {
            audit.return_page(control);
            return Ok(SendProgress::Blocked);
        };
        match transport.try_send(control) {
            Ok(()) => {
                audit.page_sent(offset, len)?;
                Ok(SendProgress::Sent)
            }
            Err(SendRejected::Full(control)) => {
                audit.return_page(control);
                Ok(SendProgress::Blocked)
            }
            Err(SendRejected::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
            Err(SendRejected::Disconnected(_)) => {
                self.link = Link::Disconnected;
                Ok(SendProgress::Blocked)
            }
        }
    }
}

pub(super) fn send_one(link: &mut Link, message: ClientControl) -> Result<bool, ClientFault> {
    let Link::Online(transport) = link else {
        return Ok(false);
    };
    match transport.try_send(message) {
        Ok(()) => Ok(true),
        // 需求事实仍由组持有，下次按最新事实重建控制消息，不另建无界重试队列。
        Err(SendRejected::Full(_)) => Ok(false),
        Err(SendRejected::TooLarge(_)) => Err(ClientFault::MessageTooLarge),
        Err(SendRejected::Disconnected(_)) => {
            *link = Link::Disconnected;
            Ok(false)
        }
    }
}
