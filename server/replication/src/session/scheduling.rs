use std::{
    collections::BTreeMap,
    num::NonZeroU64,
    ops::Bound::{Excluded, Unbounded},
    time::Instant,
};

use edit::OpId;
use net::{AuditId, InterestResponse, SessionId};
use world::Residency;
use world_state::SavedWatermark;
use worldgen::Generator;

use crate::{DisconnectReason, SessionLimits, audit::AuditControlId, cache::CacheControlId};

use super::{
    delivery::{Channel, DeliveryHead, SendOutcome},
    motion::MotionResponsibility,
    owner::Session,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OwnerSlot {
    Cache,
    Audit,
    EditOutcome,
    Motion,
    Watermark,
    Interest(u64),
    Subscription(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ItemIdentity {
    Cache(CacheControlId),
    Audit(AuditId, AuditControlId),
    EditOutcome(OpId),
    Motion(NonZeroU64),
    MotionStream(MotionResponsibility),
    Watermark(SavedWatermark),
    Delivery(DeliveryHead),
    Interest(InterestResponse),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Responsibility {
    session: SessionId,
    pub(super) owner: OwnerSlot,
    pub(super) item: ItemIdentity,
    channel: Channel,
}

/// 一个 token 只保留原 owner 的身份，不移动或复制消息。
pub(super) struct SendScheduler {
    pub(super) after: Option<OwnerSlot>,
    pub(super) control: Option<Responsibility>,
    pub(super) chunk: Option<Responsibility>,
}

impl SendScheduler {
    pub(super) const fn new() -> Self {
        Self {
            after: None,
            control: None,
            chunk: None,
        }
    }

    pub(super) fn clear(&mut self) {
        *self = Self::new();
    }

    pub(super) fn responsibility(&self, channel: Channel) -> Option<Responsibility> {
        match channel {
            Channel::Control => self.control,
            Channel::Chunk => self.chunk,
        }
    }

    fn set(&mut self, channel: Channel, value: Option<Responsibility>) {
        match channel {
            Channel::Control => self.control = value,
            Channel::Chunk => self.chunk = value,
        }
    }
}

impl Session {
    pub(crate) fn supply_with_clock<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        limits: SessionLimits,
        mut budget: usize,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "replication.sync.supply",
            session = ?self.id,
            send_budget = budget,
        )
        .entered();
        let bytes = self.pending_payload_bytes()?;
        if bytes > limits.pending_payload_bytes.get() {
            return Err(DisconnectReason::DeliveryInvariant("连接冻结预留超出限额"));
        }
        if self.connection.is_none() {
            self.advance_retirement(limits);
            return Ok(());
        }
        // 各 owner 在自身生效点采样；准备和生成等待不建立批次期限。
        self.check_batch_deadlines(limits, clock())?;
        self.cache.advance(limits.cache, clock())?;
        self.start_audit(limits, clock())?;
        self.advance_audit(residency, limits, clock())?;
        self.prepare_round(residency, limits, clock, bytes)?;
        self.invalidate_responsibilities();
        while budget > 0 {
            let audit_before = self.audit.as_ref().map(crate::audit::AuditRound::id);
            if !self.send_round(&mut budget, limits, clock)? {
                break;
            }
            if audit_before.is_some() && self.audit.is_none() {
                // Closed 接纳后同 tick 恢复该组供给，保留既有结束屏障的交接行为。
                self.prepare_round(residency, limits, clock, self.pending_payload_bytes()?)?;
            }
            self.invalidate_responsibilities();
        }
        self.refresh_send_deadlines(limits, clock())
    }

    #[cfg(test)]
    pub(crate) fn supply<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        limits: SessionLimits,
        budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.supply_with_clock(residency, limits, budget, &mut || now)
    }

    fn refresh_send_deadlines(
        &mut self,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.check_batch_deadlines(limits, now)?;
        self.cache.check_deadline(now)?;
        if let Some(audit) = &mut self.audit {
            audit.check_deadline(now, limits.audit)?;
        }
        self.invalidate_responsibilities();
        Ok(())
    }

    fn current_responsibility(&self, owner: OwnerSlot) -> Option<Responsibility> {
        let (item, channel) = match owner {
            OwnerSlot::Cache => (
                ItemIdentity::Cache(self.cache.control_id()?),
                Channel::Control,
            ),
            OwnerSlot::Audit => {
                let audit = self.audit.as_ref()?;
                (
                    ItemIdentity::Audit(audit.id(), audit.control_id()?),
                    Channel::Control,
                )
            }
            OwnerSlot::EditOutcome => (
                ItemIdentity::EditOutcome(self.edit.head_outcome()?),
                Channel::Control,
            ),
            OwnerSlot::Motion => {
                let responsibility = self.motion_responsibility()?;
                let identity = match responsibility {
                    MotionResponsibility::Legacy(sequence) => ItemIdentity::Motion(sequence),
                    stream => ItemIdentity::MotionStream(stream),
                };
                (identity, Channel::Control)
            }
            OwnerSlot::Watermark => (
                ItemIdentity::Watermark(self.edit.pending_watermark()?),
                Channel::Control,
            ),
            OwnerSlot::Interest(key) => (
                ItemIdentity::Interest(*self.interests.get(&key)?.pending.as_deref()?),
                Channel::Control,
            ),
            OwnerSlot::Subscription(key) => {
                let subscription = self.subscriptions.get(&key)?;
                if subscription.retiring
                    || self
                        .audit
                        .as_ref()
                        .is_some_and(|audit| audit.id().subscription() == subscription.id)
                {
                    return None;
                }
                let delivery = subscription.delivery.as_ref()?;
                if delivery
                    .manifest_target()
                    .is_some_and(|target| self.edit.blocks_manifest(target))
                {
                    return None;
                }
                let head = delivery.head()?;
                (ItemIdentity::Delivery(head), head.channel)
            }
        };
        Some(Responsibility {
            session: self.id,
            owner,
            item,
            channel,
        })
    }

    fn invalidate_responsibilities(&mut self) {
        let control = self
            .scheduler
            .control
            .filter(|token| self.current_responsibility(token.owner) == Some(*token));
        let chunk = self
            .scheduler
            .chunk
            .filter(|token| self.current_responsibility(token.owner) == Some(*token));
        self.scheduler.control = control;
        self.scheduler.chunk = chunk;
    }

    fn send_round(
        &mut self,
        budget: &mut usize,
        limits: SessionLimits,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<bool, DisconnectReason> {
        let probes = self
            .interests
            .len()
            .checked_mul(2)
            .and_then(|slots| slots.checked_add(5))
            .ok_or(DisconnectReason::DeliveryInvariant("发送探查数量溢出"))?;
        let mut previous = self.scheduler.after;
        for _ in 0..probes {
            self.refresh_send_deadlines(limits, clock())?;
            let owner = next_owner(&self.interests, previous);
            previous = Some(owner);
            let Some(candidate) = self.current_responsibility(owner) else {
                continue;
            };
            if self
                .scheduler
                .responsibility(candidate.channel)
                .is_some_and(|token| token != candidate)
            {
                continue;
            }
            let now = clock();
            self.refresh_send_deadlines(limits, now)?;
            if self.current_responsibility(owner) != Some(candidate) {
                continue;
            }
            if self.attempt_owner(owner, budget, limits, now)? {
                self.scheduler.set(candidate.channel, None);
                self.scheduler.after = Some(owner);
                return Ok(true);
            }
            self.scheduler.set(candidate.channel, Some(candidate));
        }
        Ok(false)
    }

    fn attempt_owner(
        &mut self,
        owner: OwnerSlot,
        budget: &mut usize,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<bool, DisconnectReason> {
        let connection = self
            .connection
            .as_mut()
            .ok_or(DisconnectReason::DeliveryInvariant("发送仲裁时连接缺失"))?;
        let before = *budget;
        match owner {
            OwnerSlot::Cache => self.cache.send(connection.as_mut(), budget, now)?,
            OwnerSlot::Audit => {
                let audit = self
                    .audit
                    .as_mut()
                    .ok_or(DisconnectReason::DeliveryInvariant("发送审计所有者缺失"))?;
                if let Some(retiring) =
                    audit.send(connection.as_mut(), budget, limits.audit, now)?
                {
                    let id = audit.id();
                    self.retired_audit = Some(id);
                    self.audit = None;
                    if let Some(subscription) = self
                        .subscriptions
                        .get_mut(&id.subscription().serial().get())
                    {
                        subscription.retiring = retiring;
                        subscription.audit_at = now.checked_add(limits.audit.interval);
                    }
                }
            }
            OwnerSlot::EditOutcome => {
                if self.edit.send_outcome(connection.as_mut())? {
                    *budget -= 1;
                }
            }
            OwnerSlot::Motion => {
                if Session::send_motion(&mut self.motion, connection.as_mut())? {
                    *budget -= 1;
                }
            }
            OwnerSlot::Watermark => {
                if self.edit.send_watermark(connection.as_mut())? {
                    *budget -= 1;
                }
            }
            OwnerSlot::Interest(key) => {
                let state =
                    self.interests
                        .get_mut(&key)
                        .ok_or(DisconnectReason::DeliveryInvariant(
                            "发送兴趣结果所有者缺失",
                        ))?;
                if state.send(connection.as_mut())? {
                    *budget -= 1;
                }
            }
            OwnerSlot::Subscription(key) => {
                let subscription = self
                    .subscriptions
                    .get_mut(&key)
                    .ok_or(DisconnectReason::DeliveryInvariant("发送订阅所有者缺失"))?;
                let delivery = subscription
                    .delivery
                    .as_mut()
                    .ok_or(DisconnectReason::DeliveryInvariant("发送交付所有者缺失"))?;
                match delivery.send_one(connection.as_mut())? {
                    SendOutcome::Full => return Ok(false),
                    SendOutcome::Accepted { repair, finished } => {
                        *budget -= 1;
                        if let Some(key) = repair {
                            subscription.reconciliation.repair_sent(key)?;
                        }
                        if finished {
                            subscription.delivery = None;
                            subscription.materialize_repair()?;
                        }
                    }
                }
            }
        }
        Ok(*budget < before)
    }
}

fn next_owner(
    interests: &BTreeMap<u64, super::interest::InterestState>,
    previous: Option<OwnerSlot>,
) -> OwnerSlot {
    match previous {
        None => OwnerSlot::Cache,
        Some(OwnerSlot::Cache) => OwnerSlot::Audit,
        Some(OwnerSlot::Audit) => OwnerSlot::EditOutcome,
        Some(OwnerSlot::EditOutcome) => OwnerSlot::Motion,
        Some(OwnerSlot::Motion) => OwnerSlot::Watermark,
        Some(OwnerSlot::Watermark) => interests
            .first_key_value()
            .map_or(OwnerSlot::Cache, |(&key, _)| OwnerSlot::Interest(key)),
        Some(OwnerSlot::Interest(key)) if interests.contains_key(&key) => {
            OwnerSlot::Subscription(key)
        }
        Some(OwnerSlot::Interest(key) | OwnerSlot::Subscription(key)) => interests
            .range((Excluded(key), Unbounded))
            .next()
            .map_or(OwnerSlot::Cache, |(&key, _)| OwnerSlot::Interest(key)),
    }
}
