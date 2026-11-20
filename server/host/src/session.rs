use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroU64,
    time::Instant,
};

use net::{
    AuditId, ChunkResult, ClientControl, ReceiveError, SendRejected, ServerControl,
    ServerTransport, SessionId, SubscriptionId,
};
use space::{ChunkKey, ChunkRange, VoxelBox};
use world::{InterestId, Residency};
use worldgen::Generator;

use crate::{
    DisconnectReason, SessionLimits,
    audit::{AuditRound, FrozenClaim},
    reconciliation::Reconciliation,
};

/// 已建立的窄传输连接。宿主只装配能力，不读取传输实现的内部状态。
///
/// 不同实现可以同时接入同一次运行，连接身份由建立会话的调用方分配。
pub struct ServerConnection {
    pub(crate) id: SessionId,
    transport: Box<dyn ServerTransport + Send + Sync>,
}
impl ServerConnection {
    /// 移交一条已建立的连接，不通过控制句柄暴露世界查询。
    #[must_use]
    pub fn new(id: SessionId, transport: impl ServerTransport + Send + Sync + 'static) -> Self {
        Self {
            id,
            transport: Box::new(transport),
        }
    }

    /// 本连接身份。
    #[must_use]
    pub const fn id(&self) -> SessionId {
        self.id
    }
}

struct DeliveryChunk {
    result: ChunkResult,
    repair: bool,
    // 随不可变结果一同移动，Full 归还原消息时复用，不重新遍历区域载荷。
    payload_bytes: usize,
}

struct Delivery {
    control: Option<ServerControl>,
    chunks: VecDeque<DeliveryChunk>,
    // 当前队列的派生合计，不用于解释结果身份，所有增删封装在本所有者内。
    payload_bytes: usize,
}
impl Delivery {
    fn new(
        control: ServerControl,
        chunks: impl IntoIterator<Item = ChunkResult>,
    ) -> Result<Self, DisconnectReason> {
        let mut delivery = Self {
            control: Some(control),
            chunks: VecDeque::new(),
            payload_bytes: 0,
        };
        for result in chunks {
            let payload_bytes = result.update.memory_usage().total_bytes();
            let total = delivery
                .payload_bytes
                .checked_add(payload_bytes)
                .ok_or(DisconnectReason::Capacity)?;
            delivery.chunks.push_back(DeliveryChunk {
                result,
                repair: false,
                payload_bytes,
            });
            delivery.payload_bytes = total;
        }
        Ok(delivery)
    }

    const fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    fn queue_repair(&mut self, result: ChunkResult) -> Result<(), DisconnectReason> {
        let payload_bytes = result.update.memory_usage().total_bytes();
        let total = self
            .payload_bytes
            .checked_add(payload_bytes)
            .ok_or(DisconnectReason::Capacity)?;
        self.chunks.push_back(DeliveryChunk {
            result,
            repair: true,
            payload_bytes,
        });
        self.payload_bytes = total;
        Ok(())
    }

    fn take_front(&mut self) -> Result<Option<DeliveryChunk>, DisconnectReason> {
        let Some(front) = self.chunks.front() else {
            return Ok(None);
        };
        let remaining = self
            .payload_bytes
            .checked_sub(front.payload_bytes)
            .ok_or(DisconnectReason::Capacity)?;
        let chunk = self.chunks.pop_front().ok_or(DisconnectReason::Capacity)?;
        self.payload_bytes = remaining;
        Ok(Some(chunk))
    }

    fn return_front(&mut self, chunk: DeliveryChunk) -> Result<(), DisconnectReason> {
        let total = self
            .payload_bytes
            .checked_add(chunk.payload_bytes)
            .ok_or(DisconnectReason::Capacity)?;
        self.chunks.push_front(chunk);
        self.payload_bytes = total;
        Ok(())
    }

    fn send(
        &mut self,
        transport: &mut dyn ServerTransport,
        budget: &mut usize,
        mut repair_sent: impl FnMut(ChunkKey) -> Result<(), DisconnectReason>,
    ) -> Result<bool, DisconnectReason> {
        if *budget == 0 {
            return Ok(false);
        }
        if let Some(control) = self.control.take() {
            match transport.try_send_control(control) {
                Ok(()) => *budget -= 1,
                Err(SendRejected::Full(control)) => {
                    self.control = Some(control);
                    return Ok(false);
                }
                Err(SendRejected::TooLarge(_)) => return Err(DisconnectReason::MessageTooLarge),
                Err(SendRejected::Disconnected(_)) => return Err(DisconnectReason::PeerClosed),
            }
        }
        while *budget != 0 {
            let Some(DeliveryChunk {
                result,
                repair,
                payload_bytes,
            }) = self.take_front()?
            else {
                break;
            };
            let key = result.update.key();
            match transport.try_send_chunk(result) {
                Ok(()) => {
                    *budget -= 1;
                    if repair {
                        repair_sent(key)?;
                    }
                }
                Err(SendRejected::Full(result)) => {
                    self.return_front(DeliveryChunk {
                        result,
                        repair,
                        payload_bytes,
                    })?;
                    return Ok(false);
                }
                Err(SendRejected::TooLarge(_)) => return Err(DisconnectReason::MessageTooLarge),
                Err(SendRejected::Disconnected(_)) => return Err(DisconnectReason::PeerClosed),
            }
        }
        Ok(self.control.is_none() && self.chunks.is_empty())
    }
}

#[derive(Clone, Copy)]
struct Demand {
    load: VoxelBox,
    retention: VoxelBox,
    priority: u8,
}

#[derive(Clone, Copy)]
struct Admission {
    sessions: SessionLimits,
    resident_chunks: usize,
}

struct Subscription {
    id: SubscriptionId,
    interest: InterestId,
    load: VoxelBox,
    retention: VoxelBox,
    priority: u8,
    range: ChunkRange,
    reconciliation: Reconciliation,
    delivery: Option<Delivery>,
    audit_at: Option<Instant>,
    retiring: bool,
}

pub(crate) struct Session {
    id: SessionId,
    connection: Option<ServerConnection>,
    latest_serial: u64,
    last_fact: Option<(std::num::NonZeroU64, ClientControl)>,
    subscriptions: HashMap<u64, Subscription>,
    reason: Option<DisconnectReason>,
    audit: Option<AuditRound>,
    next_audit: Option<NonZeroU64>,
    retired_audit: Option<AuditId>,
    draining_audit: Option<SubscriptionId>,
}
impl Session {
    pub(crate) fn new(connection: ServerConnection) -> Self {
        Self {
            id: connection.id,
            connection: Some(connection),
            latest_serial: 0,
            last_fact: None,
            subscriptions: HashMap::new(),
            reason: None,
            audit: None,
            next_audit: Some(NonZeroU64::MIN),
            retired_audit: None,
            draining_audit: None,
        }
    }

    pub(crate) fn disconnect<G: Generator + 'static>(
        &mut self,
        reason: DisconnectReason,
        residency: &mut Residency<G>,
    ) {
        self.connection = None;
        for (_, subscription) in self.subscriptions.drain() {
            residency.remove_interest(subscription.interest);
        }
        if let Some(audit) = &mut self.audit {
            audit.retire_disconnected(0);
        }
        self.draining_audit = None;
        self.reason = Some(reason);
    }

    pub(crate) fn requests<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        limits: SessionLimits,
        resident_limit: usize,
        budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        if self.connection.is_none() {
            return Ok(());
        }
        for _ in 0..budget {
            let control = match self
                .connection
                .as_mut()
                .map(|connection| connection.transport.try_receive())
            {
                Some(Ok(control)) => control,
                Some(Err(ReceiveError::Empty)) | None => break,
                Some(Err(ReceiveError::Disconnected)) => return Err(DisconnectReason::PeerClosed),
            };
            let Some(control) = self.audit_control(control, residency.content_id(), limits, now)?
            else {
                continue;
            };
            if matches!(
                control,
                ClientControl::Installed { .. } | ClientControl::Discarded { .. }
            ) {
                self.fact(control, limits.held_chunks_per_subscription.get(), now)?;
                continue;
            }
            if let ClientControl::MissingBase { batch, key, target } = control {
                self.missing_base(batch, key, target, limits.pending_payload_bytes.get())?;
                continue;
            }
            self.interest_control(
                &control,
                residency,
                next_interest,
                Admission {
                    sessions: limits,
                    resident_chunks: resident_limit,
                },
                now,
            )?;
        }
        Ok(())
    }

    fn interest_control<G: Generator + 'static>(
        &mut self,
        control: &ClientControl,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        admission: Admission,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let subscription = match control {
            ClientControl::UpdateInterest { subscription, .. }
            | ClientControl::Subscribe { subscription, .. }
            | ClientControl::Cancel(subscription)
            | ClientControl::Resync(subscription) => *subscription,
            ClientControl::Installed { .. }
            | ClientControl::Discarded { .. }
            | ClientControl::MissingBase { .. }
            | ClientControl::AuditFrozen { .. }
            | ClientControl::AuditPage { .. }
            | ClientControl::AuditEnded { .. } => {
                return Err(DisconnectReason::InvalidRequest);
            }
        };
        if subscription.session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        let serial = subscription.serial().get();
        match *control {
            ClientControl::Subscribe {
                subscription,
                load,
                retention,
                priority,
            } => {
                self.subscribe(
                    residency,
                    next_interest,
                    admission,
                    subscription,
                    Demand {
                        load,
                        retention,
                        priority,
                    },
                    now,
                )?;
            }
            ClientControl::Cancel(_) | ClientControl::Resync(_) => {
                if self.draining_audit == Some(subscription) {
                    self.draining_audit = None;
                }
                if let Some(previous) = self.subscriptions.remove(&serial) {
                    residency.remove_interest(previous.interest);
                }
                if self.audit.as_ref().is_some_and(|audit| {
                    audit.id().subscription() == subscription && !audit.announced()
                }) {
                    self.audit = None;
                } else if let Some(audit) = &mut self.audit
                    && audit.id().subscription() == subscription
                {
                    audit.removed(now);
                }
            }
            ClientControl::UpdateInterest {
                subscription,
                load,
                retention,
                priority,
            } => {
                self.update_interest(
                    residency,
                    subscription,
                    Demand {
                        load,
                        retention,
                        priority,
                    },
                    admission.resident_chunks,
                    now,
                )?;
            }
            ClientControl::Installed { .. }
            | ClientControl::Discarded { .. }
            | ClientControl::MissingBase { .. }
            | ClientControl::AuditFrozen { .. }
            | ClientControl::AuditPage { .. }
            | ClientControl::AuditEnded { .. } => {
                return Err(DisconnectReason::InvalidRequest);
            }
        }
        self.latest_serial = self.latest_serial.max(serial);
        Ok(())
    }

    fn audit_control(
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
            } => audit.page(offset, entries)?,
            ClientControl::AuditEnded { end, .. } => audit.ended(end, now)?,
            _ => return Err(DisconnectReason::InvalidRequest),
        }
        Ok(None)
    }

    fn start_audit(&mut self, limits: SessionLimits, now: Instant) -> Result<(), DisconnectReason> {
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

    fn advance_audit<G: Generator + 'static>(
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

    #[cfg(test)]
    pub(crate) fn audit_due(&mut self, id: SubscriptionId, now: Instant) {
        self.subscriptions
            .get_mut(&id.serial().get())
            .unwrap()
            .audit_at = Some(now);
    }

    #[cfg(test)]
    pub(crate) fn audit_work(&self) -> usize {
        self.audit.as_ref().map_or(0, AuditRound::work_done)
    }

    #[cfg(test)]
    pub(crate) fn has_audit(&self) -> bool {
        self.audit.is_some()
    }

    #[cfg(test)]
    pub(crate) fn replacement_retirement_pending(&self) -> bool {
        self.audit
            .as_ref()
            .is_some_and(AuditRound::replacement_retirement_pending)
    }

    #[cfg(test)]
    pub(crate) fn holding_entries(&self, id: SubscriptionId) -> Vec<net::HoldingEntry> {
        let mut entries: Vec<_> = self.subscriptions[&id.serial().get()]
            .reconciliation
            .holding_entries()
            .unwrap()
            .collect();
        entries.sort_unstable_by_key(|entry| (entry.key.space().0, entry.key.coords()));
        entries
    }

    fn subscribe<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        admission: Admission,
        subscription: SubscriptionId,
        demand: Demand,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let Admission {
            sessions: limits,
            resident_chunks: resident_limit,
        } = admission;
        let Demand {
            load,
            retention,
            priority,
        } = demand;
        let serial = subscription.serial().get();
        if serial <= self.latest_serial {
            if let Some(previous) = self.subscriptions.get(&serial)
                && (previous.load != load
                    || previous.retention != retention
                    || previous.priority != priority)
            {
                return Err(DisconnectReason::InvalidRequest);
            }
            return Ok(());
        }
        if self.subscriptions.len() == limits.subscriptions_per_connection.get() {
            return Err(DisconnectReason::Capacity);
        }
        *next_interest = next_interest
            .checked_add(1)
            .ok_or(DisconnectReason::InvalidRequest)?;
        let interest = InterestId(*next_interest);
        residency
            .set_interest(interest, load, retention, priority)
            .map_err(DisconnectReason::Request)?;
        if residency.desired_len() > resident_limit {
            residency.remove_interest(interest);
            return Err(DisconnectReason::Capacity);
        }
        let range = ChunkRange::from_box(load);
        let mut reconciliation = Reconciliation::new();
        reconciliation.change_range(None, &range, now);
        self.subscriptions.insert(
            serial,
            Subscription {
                id: subscription,
                interest,
                load,
                retention,
                priority,
                range,
                reconciliation,
                delivery: None,
                audit_at: None,
                retiring: false,
            },
        );
        Ok(())
    }

    fn update_interest<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        id: SubscriptionId,
        demand: Demand,
        resident_limit: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let Demand {
            load,
            retention,
            priority,
        } = demand;
        if id.session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.id().subscription() == id && !audit.accepts_facts())
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        let subscription = self
            .subscriptions
            .get_mut(&id.serial().get())
            .ok_or(DisconnectReason::InvalidRequest)?;
        residency
            .set_interest(subscription.interest, load, retention, priority)
            .map_err(DisconnectReason::Request)?;
        if residency.desired_len() > resident_limit {
            return Err(DisconnectReason::Capacity);
        }
        let range = ChunkRange::from_box(load);
        subscription
            .reconciliation
            .change_range(Some(&subscription.range), &range, now);
        subscription.load = load;
        subscription.retention = retention;
        subscription.priority = priority;
        subscription.range = range;
        Ok(())
    }

    fn pending_payload_bytes(&self) -> Result<usize, DisconnectReason> {
        self.subscriptions
            .values()
            .try_fold(0_usize, |bytes, subscription| {
                bytes
                    .checked_add(subscription.reconciliation.payload_bytes())
                    .and_then(|bytes| {
                        bytes.checked_add(
                            subscription
                                .delivery
                                .as_ref()
                                .map_or(0, Delivery::payload_bytes),
                        )
                    })
                    .ok_or(DisconnectReason::Capacity)
            })
    }

    fn missing_base(
        &mut self,
        batch: net::BatchId,
        key: ChunkKey,
        target: world_state::ChunkRevisionId,
        limit: usize,
    ) -> Result<(), DisconnectReason> {
        if batch.subscription().session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        let bytes = self.pending_payload_bytes()?;
        let subscription = self
            .subscriptions
            .get_mut(&batch.subscription().serial().get())
            .ok_or(DisconnectReason::InvalidRequest)?;
        let Some(full) = subscription
            .reconciliation
            .repair_target(batch, key, target)?
        else {
            return Ok(());
        };
        if bytes
            .checked_add(full.memory_usage().total_bytes())
            .is_none_or(|bytes| bytes > limit)
        {
            return Err(DisconnectReason::Capacity);
        }
        let result = ChunkResult {
            batch,
            update: full.clone(),
        };
        let delivery = subscription.delivery.get_or_insert_with(|| Delivery {
            control: None,
            chunks: VecDeque::new(),
            payload_bytes: 0,
        });
        delivery.queue_repair(result)?;
        subscription.reconciliation.queue_repair(key)
    }

    fn fact(
        &mut self,
        control: ClientControl,
        held_limit: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let (fact, id, keys) = match &control {
            ClientControl::Installed {
                fact,
                batch,
                discarded,
            } => (*fact, batch.subscription(), discarded.as_ref()),
            ClientControl::Discarded {
                fact,
                subscription,
                keys,
            } => (*fact, *subscription, keys.as_ref()),
            _ => return Err(DisconnectReason::InvalidRequest),
        };
        if id.session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.id().subscription() == id && !audit.accepts_facts())
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        if self
            .last_fact
            .as_ref()
            .is_some_and(|(last, previous)| *last == fact && *previous == control)
        {
            return Ok(());
        }
        let expected = self
            .last_fact
            .as_ref()
            .map_or(Some(1), |(last, _)| last.get().checked_add(1));
        if expected != Some(fact.get()) {
            return Err(DisconnectReason::InvalidRequest);
        }
        let subscription = self
            .subscriptions
            .get_mut(&id.serial().get())
            .ok_or(DisconnectReason::InvalidRequest)?;
        if keys.len()
            > subscription
                .reconciliation
                .desired_len()
                .max(subscription.reconciliation.held_len())
            || keys.windows(2).any(|pair| {
                (pair[0].space().0, pair[0].coords()) >= (pair[1].space().0, pair[1].coords())
            })
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        match &control {
            ClientControl::Installed {
                batch, discarded, ..
            } => subscription.reconciliation.acknowledge(
                *batch,
                subscription.delivery.is_some(),
                discarded,
                held_limit,
                now,
            )?,
            ClientControl::Discarded { keys, .. } => subscription.reconciliation.discard(keys, now),
            _ => return Err(DisconnectReason::InvalidRequest),
        }
        self.last_fact = Some((fact, control));
        Ok(())
    }

    pub(crate) fn wants(&self, key: ChunkKey) -> bool {
        self.subscriptions
            .values()
            .any(|subscription| subscription.range.contains(key))
    }

    pub(crate) fn supply<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        limits: SessionLimits,
        mut budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let mut bytes = self.pending_payload_bytes()?;
        if bytes > limits.pending_payload_bytes.get() {
            return Err(DisconnectReason::Capacity);
        }
        if self.connection.is_none() {
            if let Some(audit) = &mut self.audit
                && audit.retire_disconnected(limits.audit.entries_per_tick_per_connection.get())
            {
                self.audit = None;
            }
            return Ok(());
        }
        self.start_audit(limits, now)?;
        self.advance_audit(residency, limits, now)?;
        let Some(connection) = &mut self.connection else {
            return Ok(());
        };
        if let Some(audit) = &mut self.audit
            && let Some(retiring) = audit.send(connection.transport.as_mut(), &mut budget)?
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
        let audit_target = self.audit.as_ref().map(|audit| audit.id().subscription());
        let draining_audit = self.draining_audit;
        if self
            .subscriptions
            .values()
            .any(|subscription| subscription.reconciliation.timed_out(now, limits.max_wait))
        {
            return Err(DisconnectReason::TimedOut);
        }
        for subscription in self.subscriptions.values_mut() {
            if subscription.retiring || audit_target == Some(subscription.id) {
                continue;
            }
            if subscription.delivery.is_none() {
                // pending 的后继变化仍由 world 持有；ACK 只结算冻结批，不清理这些通知。
                // take、目标切点、快照读取与冻结在同一个 world owner 阶段内完成。
                if !subscription.reconciliation.has_pending() {
                    if draining_audit == Some(subscription.id) {
                        continue;
                    }
                    let changes = residency
                        .take_interest_changes(subscription.interest)
                        .ok_or(DisconnectReason::InvalidRequest)?;
                    subscription.reconciliation.changes(changes);
                }
                let Some((manifest, updates)) =
                    subscription
                        .reconciliation
                        .prepare(subscription.id, residency, now)?
                else {
                    continue;
                };
                let batch = manifest.id();
                let delivery = Delivery::new(
                    ServerControl::Manifest(manifest),
                    updates
                        .into_iter()
                        .map(|update| ChunkResult { batch, update }),
                )?;
                bytes = bytes
                    .checked_add(subscription.reconciliation.payload_bytes())
                    .and_then(|bytes| bytes.checked_add(delivery.payload_bytes()))
                    .ok_or(DisconnectReason::Capacity)?;
                if bytes > limits.pending_payload_bytes.get() {
                    return Err(DisconnectReason::Capacity);
                }
                subscription.delivery = Some(delivery);
            }
            if let Some(delivery) = &mut subscription.delivery {
                let before = delivery.payload_bytes();
                let sent = delivery.send(connection.transport.as_mut(), &mut budget, |key| {
                    subscription.reconciliation.repair_sent(key)
                })?;
                let released = before
                    .checked_sub(delivery.payload_bytes())
                    .ok_or(DisconnectReason::Capacity)?;
                bytes = bytes
                    .checked_sub(released)
                    .ok_or(DisconnectReason::Capacity)?;
                if sent {
                    subscription.delivery = None;
                } else {
                    break;
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn take_supply_work(&mut self, id: SubscriptionId) -> (usize, usize, [usize; 7]) {
        let reconciliation = &mut self
            .subscriptions
            .get_mut(&id.serial().get())
            .unwrap()
            .reconciliation;
        (
            reconciliation.take_snapshot_checks(),
            reconciliation.take_range_changes(),
            reconciliation.work_sizes(),
        )
    }

    #[cfg(test)]
    pub(crate) fn supply_key_capacities(&self, id: SubscriptionId) -> [usize; 5] {
        self.subscriptions[&id.serial().get()]
            .reconciliation
            .key_capacities()
    }

    pub(crate) fn finish(self) -> ConnectionReport {
        ConnectionReport {
            session: self.id,
            disconnected: self.reason,
        }
    }
}

/// 一条初始连接的结束原因，不携带权威数据或客户端副本。
#[derive(Debug)]
pub struct ConnectionReport {
    /// 连接身份。
    pub session: SessionId,
    /// 因连接故障提前退出时的原因，正常随世界停止时为 None。
    pub disconnected: Option<DisconnectReason>,
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU64, sync::Arc};

    use content::{ContentChunk, compile};
    use net::{BatchChange, BatchId, BatchManifest, PayloadSharing};
    use space::SpaceId;
    use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
    use world_state::{
        ChunkSnapshot, ChunkUpdate, CommitPoint, GenerationId, RunEpoch, UpdateResolution, WorldId,
        WorldRun,
    };

    use super::*;

    #[derive(Clone, Copy, Default)]
    enum Attempt {
        #[default]
        Accept,
        Full,
        TooLarge,
        Disconnected,
    }
    impl Attempt {
        fn apply<M>(self, message: M, accepted: &mut Vec<M>) -> Result<(), SendRejected<M>> {
            match self {
                Self::Accept => {
                    accepted.push(message);
                    Ok(())
                }
                Self::Full => Err(SendRejected::Full(message)),
                Self::TooLarge => Err(SendRejected::TooLarge(message)),
                Self::Disconnected => Err(SendRejected::Disconnected(message)),
            }
        }
    }

    #[derive(Default)]
    struct Transport {
        control_attempts: VecDeque<Attempt>,
        chunk_attempts: VecDeque<Attempt>,
        controls: Vec<ServerControl>,
        chunks: Vec<ChunkResult>,
    }
    impl ServerTransport for Transport {
        fn payload_sharing(&self) -> PayloadSharing {
            PayloadSharing::Shared
        }

        fn try_send_control(
            &mut self,
            message: ServerControl,
        ) -> Result<(), SendRejected<ServerControl>> {
            self.control_attempts
                .pop_front()
                .unwrap_or_default()
                .apply(message, &mut self.controls)
        }

        fn try_send_chunk(
            &mut self,
            message: ChunkResult,
        ) -> Result<(), SendRejected<ChunkResult>> {
            self.chunk_attempts
                .pop_front()
                .unwrap_or_default()
                .apply(message, &mut self.chunks)
        }

        fn try_receive(&mut self) -> Result<ClientControl, ReceiveError> {
            Err(ReceiveError::Empty)
        }
    }

    fn run() -> WorldRun {
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        }
    }

    fn batch() -> BatchId {
        BatchId::new(
            SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
            NonZeroU64::MIN,
        )
    }

    fn result(x: i64, mixed: bool) -> ChunkResult {
        let data = ChunkData::from_fn(|index| {
            if mixed && index == ChunkIndex::new(0).unwrap() {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        ChunkResult {
            batch: batch(),
            update: ChunkUpdate::full(ChunkSnapshot::baseline(
                run(),
                ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap(),
                GenerationId::from_hash(blake3::hash(b"delivery-accounting")),
                ContentChunk::new(Arc::new(compile(&[]).unwrap()), data).unwrap(),
            )),
        }
    }

    fn control(chunks: &[ChunkResult]) -> ServerControl {
        ServerControl::Manifest(
            BatchManifest::new(
                batch(),
                BatchChange::Snapshot {
                    at: CommitPoint::baseline(run()),
                },
                chunks.iter().map(|result| result.update.key()).collect(),
            )
            .unwrap(),
        )
    }

    fn delivery() -> Delivery {
        let chunks = [result(0, false), result(1, true), result(2, false)];
        Delivery::new(control(&chunks), chunks).unwrap()
    }

    fn full_snapshot(update: &ChunkUpdate) -> ChunkSnapshot {
        let UpdateResolution::Ready(snapshot) = update.resolve(None).unwrap() else {
            panic!("完整结果")
        };
        snapshot
    }

    // 从实际快照与对象布局独立重算，不使用条目费或合计缓存作为 oracle。
    fn assert_accounting(delivery: &Delivery) {
        let mut bytes = 0_usize;
        for chunk in &delivery.chunks {
            let snapshot = full_snapshot(&chunk.result.update);
            let actual = size_of::<ChunkUpdate>()
                + snapshot.data().data().memory_usage().heap_bytes
                + snapshot.brick_changes().memory_usage().heap_bytes;
            assert_eq!(chunk.payload_bytes, actual);
            bytes = bytes.checked_add(actual).unwrap();
        }
        assert_eq!(delivery.payload_bytes(), bytes);
    }

    // 完整更新内联对象和每份可达载荷均计费，不跨区域抵扣共享 Arc。
    #[test]
    fn delivery_accounts_for_complete_update_objects_without_shared_payload_discounts() {
        let first = result(0, true);
        let original = full_snapshot(&first.update);
        let second = ChunkResult {
            batch: batch(),
            update: ChunkUpdate::full(ChunkSnapshot::baseline(
                run(),
                ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap(),
                original.generation(),
                original.data().clone(),
            )),
        };
        let expected = (size_of::<ChunkUpdate>()
            + original.data().data().memory_usage().heap_bytes
            + original.brick_changes().memory_usage().heap_bytes)
            .checked_mul(2)
            .unwrap();
        let chunks = [first, second];
        let delivery = Delivery::new(control(&chunks), chunks).unwrap();
        assert_accounting(&delivery);
        assert_eq!(delivery.payload_bytes(), expected);
    }

    // 部分成功和反复 Full 只释放实际移交项，保留原结果与队列顺序。
    #[test]
    fn partial_delivery_and_repeated_full_preserve_payload_accounting_and_order() {
        let mut delivery = delivery();
        let mut transport = Transport::default();
        let original = delivery.payload_bytes();
        let keys = delivery
            .chunks
            .iter()
            .map(|chunk| chunk.result.update.key())
            .collect::<Vec<_>>();
        let mut budget = 0;
        assert!(
            !delivery
                .send(&mut transport, &mut budget, |_| Ok(()))
                .unwrap()
        );
        assert_eq!(delivery.payload_bytes(), original);
        assert_accounting(&delivery);
        transport.control_attempts.push_back(Attempt::Full);
        budget = 8;
        assert!(
            !delivery
                .send(&mut transport, &mut budget, |_| Ok(()))
                .unwrap()
        );
        assert_eq!(budget, 8);
        assert!(delivery.control.is_some());
        assert_accounting(&delivery);
        transport
            .chunk_attempts
            .extend([Attempt::Accept, Attempt::Full]);
        assert!(
            !delivery
                .send(&mut transport, &mut budget, |_| Ok(()))
                .unwrap()
        );
        assert_eq!(budget, 6);
        assert_eq!(delivery.chunks.len(), 2);
        assert_eq!(transport.chunks[0].update.key(), keys[0]);
        assert_accounting(&delivery);
        let remaining = delivery.payload_bytes();
        for _ in 0..4 {
            transport.chunk_attempts.push_back(Attempt::Full);
            assert!(
                !delivery
                    .send(&mut transport, &mut budget, |_| Ok(()))
                    .unwrap()
            );
            assert_eq!(delivery.payload_bytes(), remaining);
            assert_eq!(
                delivery.chunks.front().unwrap().result.update.key(),
                keys[1]
            );
            assert_accounting(&delivery);
        }
        budget = 1;
        assert!(
            !delivery
                .send(&mut transport, &mut budget, |_| Ok(()))
                .unwrap()
        );
        assert_eq!(budget, 0);
        assert_accounting(&delivery);
        budget = 1;
        assert!(
            delivery
                .send(&mut transport, &mut budget, |_| Ok(()))
                .unwrap()
        );
        assert_eq!(delivery.payload_bytes(), 0);
        assert_accounting(&delivery);
        assert_eq!(
            transport
                .chunks
                .iter()
                .map(|chunk| chunk.update.key())
                .collect::<Vec<_>>(),
            keys
        );
    }

    // 致命发送错误也保持剩余队列的派生费用精确。
    #[test]
    fn fatal_send_failure_keeps_remaining_queue_accounting_exact() {
        for attempt in [Attempt::TooLarge, Attempt::Disconnected] {
            let mut delivery = delivery();
            let mut transport = Transport::default();
            transport.chunk_attempts.extend([Attempt::Accept, attempt]);
            let mut budget = 8;
            let error = delivery
                .send(&mut transport, &mut budget, |_| Ok(()))
                .unwrap_err();
            assert!(matches!(
                (attempt, error),
                (Attempt::TooLarge, DisconnectReason::MessageTooLarge)
                    | (Attempt::Disconnected, DisconnectReason::PeerClosed)
            ));
            assert_eq!(budget, 6);
            assert_eq!(delivery.chunks.len(), 1);
            assert_accounting(&delivery);
            let mut delivery = self::delivery();
            let before = delivery.payload_bytes();
            let mut transport = Transport::default();
            transport.control_attempts.push_back(attempt);
            assert!(
                delivery
                    .send(&mut transport, &mut budget, |_| Ok(()))
                    .is_err()
            );
            assert_eq!(delivery.payload_bytes(), before);
            assert_eq!(delivery.chunks.len(), 3);
            assert_accounting(&delivery);
        }
    }

    // 空队列不计载荷，整体取消释放队列持有的完整目标。
    #[test]
    fn empty_delivery_and_cancellation_release_payload_ownership() {
        let mut delivery = Delivery::new(control(&[]), []).unwrap();
        assert_eq!(delivery.payload_bytes(), 0);
        let mut transport = Transport::default();
        let mut budget = 1;
        assert!(
            delivery
                .send(&mut transport, &mut budget, |_| Ok(()))
                .unwrap()
        );
        assert_accounting(&delivery);
        let chunk = result(0, true);
        let held = Arc::downgrade(chunk.update.content());
        let mut delivery =
            Some(Delivery::new(control(std::slice::from_ref(&chunk)), [chunk]).unwrap());
        assert_eq!(held.strong_count(), 1);
        drop(delivery.take());
        assert!(delivery.is_none());
        assert_eq!(held.strong_count(), 0);
    }

    // 冻结目标和初发对象分别计费，exact 可接纳，少一字节失败后断连释放。
    #[test]
    fn initial_capacity_exact_boundary_and_failure_disconnect_release_all_retention() {
        use crate::tests::publication::publication_fixture;

        for short in [false, true] {
            let (mut residency, mut session, _client, mut limits) = publication_fixture();
            let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
            let voxel::Lookup::Known(snapshot) = residency.snapshot(key) else {
                panic!("驻留事实")
            };
            let charge = size_of::<ChunkUpdate>()
                + snapshot.data().data().memory_usage().heap_bytes
                + snapshot.brick_changes().memory_usage().heap_bytes;
            let strong = Arc::strong_count(snapshot.data().content());
            limits.pending_payload_bytes =
                std::num::NonZeroUsize::new(2 * charge - usize::from(short)).unwrap();
            let now = Instant::now();
            let supplied = session.supply(&mut residency, limits, 0, now);
            if short {
                assert!(matches!(supplied, Err(DisconnectReason::Capacity)));
                assert_eq!(session.pending_payload_bytes().unwrap(), charge);
                assert!(
                    session
                        .subscriptions
                        .values()
                        .all(|subscription| subscription.delivery.is_none())
                );
                // prepare 已冻结，接纳失败是连接终止路径，断连必须释放该冻结对象。
                session.disconnect(DisconnectReason::Capacity, &mut residency);
                assert_eq!(session.pending_payload_bytes().unwrap(), 0);
                assert_eq!(Arc::strong_count(snapshot.data().content()), strong);
            } else {
                supplied.unwrap();
                assert_eq!(session.pending_payload_bytes().unwrap(), 2 * charge);
                session.supply(&mut residency, limits, 8, now).unwrap();
                assert_eq!(session.pending_payload_bytes().unwrap(), charge);
                session
                    .fact(
                        ClientControl::Installed {
                            fact: NonZeroU64::MIN,
                            batch: batch(),
                            discarded: Box::new([]),
                        },
                        4,
                        now,
                    )
                    .unwrap();
                assert_eq!(session.pending_payload_bytes().unwrap(), 0);
            }
        }
    }

    // Patch 初发的独立 oracle 同时包含冻结 Full 与只选一 Brick 的自有载荷。
    #[test]
    fn initial_patch_capacity_charges_frozen_full_and_owned_patch_at_exact_boundary() {
        use crate::tests::publication::{acknowledged_fixture, edited_update};

        for short in [false, true] {
            let (mut residency, mut session, _client, mut limits, _, originals) =
                acknowledged_fixture(1);
            residency
                .publish(vec![edited_update(&originals[0], 200)])
                .unwrap();
            let voxel::Lookup::Known(snapshot) = residency.snapshot(originals[0].key()) else {
                panic!("真实 Patch 目标")
            };
            let history = snapshot.brick_changes().memory_usage().heap_bytes;
            let full = size_of::<ChunkUpdate>()
                + snapshot.data().data().memory_usage().heap_bytes
                + history;
            let owned = voxel::ChunkPatch::from_chunk(snapshot.data().data(), [1, 0, 0]);
            let patch = size_of::<ChunkUpdate>() + owned.memory_usage().heap_bytes + history;
            let exact = full + patch;
            limits.pending_payload_bytes =
                std::num::NonZeroUsize::new(exact - usize::from(short)).unwrap();
            let supplied = session.supply(&mut residency, limits, 0, Instant::now());
            if short {
                assert!(matches!(supplied, Err(DisconnectReason::Capacity)));
                assert_eq!(session.pending_payload_bytes().unwrap(), full);
                session.disconnect(DisconnectReason::Capacity, &mut residency);
                assert_eq!(session.pending_payload_bytes().unwrap(), 0);
            } else {
                supplied.unwrap();
                assert_eq!(session.pending_payload_bytes().unwrap(), exact);
                let delivery = session
                    .subscriptions
                    .values()
                    .next()
                    .unwrap()
                    .delivery
                    .as_ref()
                    .unwrap();
                assert_eq!(
                    delivery.chunks[0].result.update.kind(),
                    world_state::ChunkUpdateKind::Patch
                );
                assert_eq!(delivery.payload_bytes(), patch);
            }
        }
    }

    // 修复追加先做总预算校验，失败不动状态，重复和 Full 背压不增加费用。
    #[test]
    fn repair_capacity_is_atomic_and_repeated_requests_and_full_keep_original_retention() {
        use crate::tests::publication::{acknowledged_fixture, edited_update};

        let (mut residency, mut session, mut client, mut limits, _, originals) =
            acknowledged_fixture(1);
        let now = Instant::now();
        residency
            .publish(vec![edited_update(&originals[0], 200)])
            .unwrap();
        session.supply(&mut residency, limits, 8, now).unwrap();
        let ServerControl::Manifest(manifest) =
            net::ClientTransport::try_receive_control(&mut client).unwrap()
        else {
            panic!("补丁清单")
        };
        let patch = net::ClientTransport::try_receive_chunk(&mut client).unwrap();
        let key = patch.update.key();
        let revision = patch.update.revision();
        let voxel::Lookup::Known(snapshot) = residency.snapshot(key) else {
            panic!("冻结事实")
        };
        let charge = size_of::<ChunkUpdate>()
            + snapshot.data().data().memory_usage().heap_bytes
            + snapshot.brick_changes().memory_usage().heap_bytes;
        assert_eq!(session.pending_payload_bytes().unwrap(), charge);
        assert!(matches!(
            session.missing_base(manifest.id(), key, revision, 2 * charge - 1),
            Err(DisconnectReason::Capacity)
        ));
        assert_eq!(session.pending_payload_bytes().unwrap(), charge);
        assert!(
            session
                .subscriptions
                .values()
                .all(|subscription| subscription.delivery.is_none())
        );
        session
            .missing_base(manifest.id(), key, revision, 2 * charge)
            .unwrap();
        let original = session
            .subscriptions
            .values()
            .next()
            .unwrap()
            .delivery
            .as_ref()
            .unwrap()
            .chunks[0]
            .result
            .update
            .clone();
        assert_eq!(session.pending_payload_bytes().unwrap(), 2 * charge);
        limits.pending_payload_bytes = std::num::NonZeroUsize::new(2 * charge).unwrap();
        let transport = Transport {
            chunk_attempts: [Attempt::Full; 4].into(),
            ..Transport::default()
        };
        session.connection = Some(ServerConnection::new(session.id, transport));
        for _ in 0..4 {
            session
                .missing_base(manifest.id(), key, revision, 2 * charge)
                .unwrap();
            session.supply(&mut residency, limits, 8, now).unwrap();
            assert_eq!(session.pending_payload_bytes().unwrap(), 2 * charge);
            let delivery = session
                .subscriptions
                .values()
                .next()
                .unwrap()
                .delivery
                .as_ref()
                .unwrap();
            assert_eq!(delivery.chunks.len(), 1);
            assert_eq!(delivery.chunks.front().unwrap().result.update, original);
            assert_accounting(delivery);
        }
        session.supply(&mut residency, limits, 8, now).unwrap();
        assert_eq!(session.pending_payload_bytes().unwrap(), charge);
        session
            .missing_base(manifest.id(), key, revision, 2 * charge)
            .unwrap();
        assert_eq!(session.pending_payload_bytes().unwrap(), charge);
        session
            .fact(
                ClientControl::Installed {
                    fact: NonZeroU64::new(2).unwrap(),
                    batch: manifest.id(),
                    discarded: Box::new([]),
                },
                4,
                now,
            )
            .unwrap();
        assert_eq!(session.pending_payload_bytes().unwrap(), 0);
    }

    // 取消、重同步、超时后的断连和普通断连都释放冻结目标及待发修复。
    #[test]
    fn subscription_and_connection_endings_release_frozen_and_queued_repair_payloads() {
        use crate::tests::publication::{acknowledged_fixture, edited_update};
        use net::ClientTransport;

        for ending in 0..4 {
            let (mut residency, mut session, mut client, limits, _, originals) =
                acknowledged_fixture(1);
            let now = Instant::now();
            residency
                .publish(vec![edited_update(&originals[0], 200)])
                .unwrap();
            session.supply(&mut residency, limits, 8, now).unwrap();
            let ServerControl::Manifest(manifest) = client.try_receive_control().unwrap() else {
                panic!("补丁清单")
            };
            let patch = client.try_receive_chunk().unwrap();
            session
                .missing_base(
                    manifest.id(),
                    patch.update.key(),
                    patch.update.revision(),
                    limits.pending_payload_bytes.get(),
                )
                .unwrap();
            assert!(session.pending_payload_bytes().unwrap() > 0);
            match ending {
                0 | 1 => {
                    client
                        .try_send(if ending == 0 {
                            ClientControl::Cancel(manifest.id().subscription())
                        } else {
                            ClientControl::Resync(manifest.id().subscription())
                        })
                        .unwrap();
                    session
                        .requests(&mut residency, &mut 1, limits, 4, 8, now)
                        .unwrap();
                }
                2 => {
                    let reason = session
                        .supply(&mut residency, limits, 8, now + limits.max_wait)
                        .unwrap_err();
                    assert!(matches!(reason, DisconnectReason::TimedOut));
                    session.disconnect(reason, &mut residency);
                }
                _ => session.disconnect(DisconnectReason::PeerClosed, &mut residency),
            }
            assert_eq!(session.pending_payload_bytes().unwrap(), 0);
            assert!(session.subscriptions.is_empty());
        }
    }

    // 订阅登记丢失时明确拒绝供给，即使世界切点前进也不冻结空批或改变确认位置。
    #[test]
    fn missing_world_interest_registration_rejects_supply_without_advancing_confirmed() {
        use crate::tests::publication::{acknowledged_fixture, edited_update};
        use net::{ClientTransport, ReceiveError};

        let (mut residency, mut session, mut client, limits, initial, originals) =
            acknowledged_fixture(1);
        let now = Instant::now();
        let id = initial.id().subscription();
        let interest = session.subscriptions[&id.serial().get()].interest;
        let confirmed = session.subscriptions[&id.serial().get()]
            .reconciliation
            .confirmed_position();
        assert_eq!(confirmed, Some((initial.id(), initial.change().target())));
        assert!(residency.remove_interest(interest));
        let key = originals[0].key();
        let bounds =
            space::VoxelBox::new(key.origin(), space::RegionId::from(key).max_inclusive()).unwrap();
        residency
            .set_interest(world::InterestId(99), bounds, bounds, 0)
            .unwrap();
        let at = residency
            .publish(vec![edited_update(&originals[0], 200)])
            .unwrap()
            .unwrap();
        assert_ne!(at, initial.change().target());
        assert!(matches!(
            session.supply(&mut residency, limits, 8, now),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(client.try_receive_control(), Err(ReceiveError::Empty));
        assert!(matches!(
            client.try_receive_chunk(),
            Err(ReceiveError::Empty)
        ));
        let subscription = &session.subscriptions[&id.serial().get()];
        assert_eq!(subscription.reconciliation.confirmed_position(), confirmed);
        assert!(!subscription.reconciliation.has_pending());
        assert!(subscription.delivery.is_none());
    }

    // 算术失败必须先于队列修改，避免缓存与对象所有权分离。
    #[test]
    fn checked_accounting_failure_precedes_queue_mutation() {
        let mut delivery = delivery();
        let original = delivery.payload_bytes();
        let len = delivery.chunks.len();
        // 只注入私有派生计数字段，验证实际分配无法触达的算术失败路径。
        delivery.payload_bytes = 0;
        assert!(matches!(
            delivery.take_front(),
            Err(DisconnectReason::Capacity)
        ));
        assert_eq!(delivery.chunks.len(), len);
        assert_eq!(delivery.payload_bytes(), 0);
        delivery.payload_bytes = original;
        let chunk = delivery.take_front().unwrap().unwrap();
        assert_accounting(&delivery);
        delivery.payload_bytes = usize::MAX;
        assert!(matches!(
            delivery.return_front(chunk),
            Err(DisconnectReason::Capacity)
        ));
        assert_eq!(delivery.chunks.len(), len - 1);
        assert_eq!(delivery.payload_bytes(), usize::MAX);
    }
}
