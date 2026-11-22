use std::{collections::BTreeMap, num::NonZeroU64, time::Instant};

use net::{AuditId, ClientControl, ReceiveError, ServerTransport, SessionId, SubscriptionId};
use space::{ChunkKey, ChunkRange, VoxelBox};
use world::{InterestId, Residency};
use worldgen::Generator;

use super::{
    delivery::Delivery, interest::InterestState, preparation::PreparationTicket,
    scheduling::SendScheduler,
};

use crate::{
    ConnectionEnd, DisconnectReason, SessionLimits,
    admission::{AcceptedConnection, ConnectionResponsibility},
    audit::{AuditRound, FrozenClaim},
    cache::{CacheClaim, CacheExchange},
    reconciliation::Reconciliation,
};

pub(super) struct Subscription {
    pub(super) id: SubscriptionId,
    pub(super) interest: InterestId,
    pub(super) load: VoxelBox,
    pub(super) retention: VoxelBox,
    pub(super) priority: u8,
    pub(super) range: ChunkRange,
    pub(super) reconciliation: Reconciliation,
    pub(super) delivery: Option<Delivery>,
    pub(super) preparation: Option<PreparationTicket>,
    pub(super) audit_at: Option<Instant>,
    pub(super) retiring: bool,
}

#[cfg(feature = "profiling")]
fn trace_fact_result(
    id: SubscriptionId,
    fact: NonZeroU64,
    batch: Option<net::BatchId>,
    outcome: &str,
) {
    tracing::info!(
        target: "verdantor::profiling",
        subscription = ?id,
        fact_serial = fact.get(),
        batch = ?batch,
        outcome = outcome,
        "host.sync.receipt.result",
    );
}

#[cfg(feature = "profiling")]
fn trace_fact_error(
    id: SubscriptionId,
    fact: NonZeroU64,
    batch: Option<net::BatchId>,
    error: &DisconnectReason,
) {
    let outcome = match error {
        DisconnectReason::TimedOut => "timed_out",
        DisconnectReason::InvalidRequest => "invalid_or_stale_batch",
        _ => "acknowledgement_failed",
    };
    tracing::info!(
        target: "verdantor::profiling",
        subscription = ?id,
        fact_serial = fact.get(),
        batch = ?batch,
        outcome,
        error = ?error,
        "host.sync.receipt.result",
    );
}

pub(crate) struct Session {
    pub(super) id: SessionId,
    pub(super) connection: Option<Box<dyn ServerTransport + Send + Sync>>,
    pub(super) latest_serial: u64,
    pub(super) last_fact: Option<(std::num::NonZeroU64, ClientControl)>,
    pub(super) subscriptions: BTreeMap<u64, Subscription>,
    pub(super) interests: BTreeMap<u64, InterestState>,
    pub(super) audit: Option<AuditRound>,
    pub(super) next_audit: Option<NonZeroU64>,
    pub(super) retired_audit: Option<AuditId>,
    pub(super) draining_audit: Option<SubscriptionId>,
    pub(super) cache: CacheExchange,
    pub(super) scheduler: SendScheduler,
    pub(super) prepare_serial: Option<NonZeroU64>,
    // 唯一终态写入方及槽位最后析构，早先字段的自有资源清完后才归还接纳容量。
    responsibility: ConnectionResponsibility,
}
impl Session {
    pub(crate) fn new(connection: AcceptedConnection) -> Self {
        let AcceptedConnection {
            transport,
            responsibility,
        } = connection;
        Self {
            id: responsibility.session(),
            connection: Some(transport),
            latest_serial: 0,
            last_fact: None,
            subscriptions: BTreeMap::new(),
            interests: BTreeMap::new(),
            audit: None,
            next_audit: Some(NonZeroU64::MIN),
            retired_audit: None,
            draining_audit: None,
            cache: CacheExchange::new(),
            scheduler: SendScheduler::new(),
            prepare_serial: Some(NonZeroU64::MIN),
            responsibility,
        }
    }

    #[cfg(test)]
    pub(crate) fn fixture(
        id: SessionId,
        transport: impl ServerTransport + Send + Sync + 'static,
    ) -> Self {
        Self::new(AcceptedConnection::fixture(id, transport))
    }

    #[cfg(test)]
    pub(crate) fn receipt(&self) -> crate::ConnectionReceipt {
        self.responsibility.receipt()
    }

    pub(crate) fn disconnect<G: Generator + 'static>(
        &mut self,
        reason: DisconnectReason,
        residency: &mut Residency<G>,
    ) {
        self.retire(residency);
        self.responsibility
            .publish(ConnectionEnd::Disconnected(reason));
    }

    fn retire<G: Generator + 'static>(&mut self, residency: &mut Residency<G>) {
        self.connection = None;
        self.last_fact = None;
        self.cache.disconnect();
        self.scheduler.clear();
        self.interests.clear();
        for subscription in std::mem::take(&mut self.subscriptions).into_values() {
            residency.remove_interest(subscription.interest);
        }
        if let Some(audit) = &mut self.audit {
            audit.retire_disconnected(0);
        }
        self.draining_audit = None;
    }

    pub(crate) fn requests_with_clock<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        limits: SessionLimits,
        budget: usize,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        if self.connection.is_none() {
            return Ok(());
        }
        self.check_batch_deadlines(limits, clock())?;
        for _ in 0..budget {
            let control = match self
                .connection
                .as_mut()
                .map(|connection| connection.try_receive(limits.receive))
            {
                Some(Ok(control)) => control,
                Some(Err(ReceiveError::Empty)) | None => break,
                Some(Err(ReceiveError::Disconnected)) => return Err(DisconnectReason::PeerClosed),
                Some(Err(ReceiveError::TooLarge)) => {
                    self.disconnect(DisconnectReason::MessageTooLarge, residency);
                    return Err(DisconnectReason::MessageTooLarge);
                }
            };
            let now = clock();
            self.check_batch_deadlines(limits, now)?;
            let Some(control) = self.cache_control(control, residency, limits, now)? else {
                continue;
            };
            let Some(control) = self.audit_control(control, residency.content_id(), limits, now)?
            else {
                continue;
            };
            if matches!(
                control,
                ClientControl::Installed { .. } | ClientControl::Discarded { .. }
            ) {
                self.fact(control, limits, clock)?;
                continue;
            }
            if let ClientControl::MissingBase { batch, key, target } = control {
                self.missing_base(batch, key, target, limits, clock)?;
                continue;
            }
            let now = clock();
            self.check_batch_deadlines(limits, now)?;
            self.interest_control(&control, residency, next_interest, limits, now)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn requests<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        limits: SessionLimits,
        budget: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.requests_with_clock(residency, next_interest, limits, budget, &mut || now)
    }

    pub(super) fn check_batch_deadlines(
        &self,
        limits: SessionLimits,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let timed_out = self.subscriptions.values().find_map(|subscription| {
            subscription
                .reconciliation
                .timed_out_batch(now, limits.batch_max_age)
                .map(|batch| (subscription.id, batch))
        });
        if timed_out.is_some() {
            #[cfg(feature = "profiling")]
            if let Some((subscription, batch)) = &timed_out {
                tracing::info!(
                    target: "verdantor::profiling",
                    subscription = ?subscription,
                    batch = ?batch,
                    outcome = "timed_out",
                    "host.sync.batch.result",
                );
            }
            Err(DisconnectReason::TimedOut)
        } else {
            Ok(())
        }
    }

    fn cache_control<G: Generator + 'static>(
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

    #[cfg(test)]
    pub(crate) fn cache_work(&self) -> usize {
        self.cache.work_done()
    }

    #[cfg(test)]
    pub(crate) fn cached_entries(&self) -> usize {
        self.cache.retained_entries()
    }

    #[cfg(test)]
    pub(crate) fn held_len(&self, id: SubscriptionId) -> usize {
        self.subscriptions[&id.serial().get()]
            .reconciliation
            .held_len()
    }

    #[cfg(test)]
    pub(crate) fn holding_boundary(&self, id: SubscriptionId) -> Option<net::HoldingBoundary> {
        self.subscriptions[&id.serial().get()]
            .reconciliation
            .holding_boundary()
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

    pub(super) fn pending_payload_bytes(&self) -> Result<usize, DisconnectReason> {
        self.subscriptions
            .values()
            .try_fold(0_usize, |bytes, subscription| {
                bytes
                    .checked_add(subscription.reconciliation.payload_bytes())
                    .ok_or(DisconnectReason::DeliveryInvariant("连接批次预留合计溢出"))
            })
    }

    fn missing_base(
        &mut self,
        batch: net::BatchId,
        key: ChunkKey,
        target: world_state::ChunkRevisionId,
        limits: SessionLimits,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        if batch.subscription().session() != self.id {
            return Err(DisconnectReason::InvalidRequest);
        }
        self.check_batch_deadlines(limits, clock())?;
        if self.pending_payload_bytes()? > limits.pending_payload_bytes.get() {
            return Err(DisconnectReason::DeliveryInvariant(
                "修复资格超出已接纳预留",
            ));
        }
        let subscription = self
            .subscriptions
            .get_mut(&batch.subscription().serial().get())
            .ok_or(DisconnectReason::InvalidRequest)?;
        subscription
            .reconciliation
            .request_repair(batch, key, target, limits.batch_max_age, clock)
    }

    fn fact(
        &mut self,
        control: ClientControl,
        limits: SessionLimits,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        let (fact, id) = match &control {
            ClientControl::Installed { fact, batch, .. } => (*fact, batch.subscription()),
            ClientControl::Discarded {
                fact, subscription, ..
            } => (*fact, *subscription),
            _ => return Err(DisconnectReason::InvalidRequest),
        };
        #[cfg(feature = "profiling")]
        let profile_batch = match &control {
            ClientControl::Installed { batch, .. } => Some(*batch),
            _ => None,
        };
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(
            target: "verdantor::profiling",
            "host.sync.receipt",
            subscription = ?id,
            fact_serial = fact.get(),
            batch = ?profile_batch,
        )
        .entered();
        if id.session() != self.id {
            #[cfg(feature = "profiling")]
            trace_fact_result(id, fact, profile_batch, "invalid_session");
            return Err(DisconnectReason::InvalidRequest);
        }
        if self
            .audit
            .as_ref()
            .is_some_and(|audit| audit.id().subscription() == id && !audit.accepts_facts())
        {
            #[cfg(feature = "profiling")]
            trace_fact_result(id, fact, profile_batch, "audit_rejects_receipt");
            return Err(DisconnectReason::InvalidRequest);
        }
        if self
            .last_fact
            .as_ref()
            .is_some_and(|(last, previous)| *last == fact && *previous == control)
        {
            if let Err(error) = self.check_batch_deadlines(limits, clock()) {
                #[cfg(feature = "profiling")]
                trace_fact_result(id, fact, profile_batch, "timed_out");
                return Err(error);
            }
            #[cfg(feature = "profiling")]
            trace_fact_result(id, fact, profile_batch, "duplicate_receipt");
            return Ok(());
        }
        let expected = self
            .last_fact
            .as_ref()
            .map_or(Some(1), |(last, _)| last.get().checked_add(1));
        if expected != Some(fact.get()) {
            #[cfg(feature = "profiling")]
            trace_fact_result(id, fact, profile_batch, "invalid_fact_sequence");
            return Err(DisconnectReason::InvalidRequest);
        }
        self.apply_fact(control, id, fact, limits, clock)
    }

    fn apply_fact(
        &mut self,
        control: ClientControl,
        id: SubscriptionId,
        fact: NonZeroU64,
        limits: SessionLimits,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        #[cfg(feature = "profiling")]
        let profile_batch = match &control {
            ClientControl::Installed { batch, .. } => Some(*batch),
            _ => None,
        };
        #[cfg(feature = "profiling")]
        let installed = profile_batch.is_some();
        let keys = match &control {
            ClientControl::Installed { discarded, .. } => discarded.as_ref(),
            ClientControl::Discarded { keys, .. } => keys.as_ref(),
            _ => return Err(DisconnectReason::InvalidRequest),
        };
        let Some(subscription) = self.subscriptions.get(&id.serial().get()) else {
            #[cfg(feature = "profiling")]
            trace_fact_result(id, fact, profile_batch, "unknown_subscription");
            return Err(DisconnectReason::InvalidRequest);
        };
        if keys.len()
            > subscription
                .reconciliation
                .desired_len()
                .max(subscription.reconciliation.held_len())
            || keys.windows(2).any(|pair| {
                (pair[0].space().0, pair[0].coords()) >= (pair[1].space().0, pair[1].coords())
            })
        {
            #[cfg(feature = "profiling")]
            trace_fact_result(id, fact, profile_batch, "invalid_discarded_members");
            return Err(DisconnectReason::InvalidRequest);
        }
        if let Err(error) = self.check_batch_deadlines(limits, clock()) {
            #[cfg(feature = "profiling")]
            trace_fact_result(id, fact, profile_batch, "timed_out");
            return Err(error);
        }
        let subscription = self
            .subscriptions
            .get_mut(&id.serial().get())
            .ok_or(DisconnectReason::InvalidRequest)?;
        match &control {
            ClientControl::Installed {
                batch, discarded, ..
            } => {
                if let Err(error) = subscription.reconciliation.acknowledge(
                    *batch,
                    subscription.delivery.is_some(),
                    discarded,
                    limits.held_chunks_per_subscription.get(),
                    limits.batch_max_age,
                    clock,
                ) {
                    #[cfg(feature = "profiling")]
                    trace_fact_error(id, fact, profile_batch, &error);
                    return Err(error);
                }
            }
            ClientControl::Discarded { keys, .. } => subscription.reconciliation.discard(keys),
            _ => return Err(DisconnectReason::InvalidRequest),
        }
        self.last_fact = Some((fact, control));
        #[cfg(feature = "profiling")]
        trace_fact_result(
            id,
            fact,
            profile_batch,
            if installed { "installed" } else { "discarded" },
        );
        Ok(())
    }

    pub(crate) fn wants(&self, key: ChunkKey) -> bool {
        self.subscriptions
            .values()
            .any(|subscription| subscription.range.contains(key))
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

    pub(crate) fn retirement_complete(&self) -> bool {
        self.connection.is_none() && self.cache.retired() && self.audit.is_none()
    }

    pub(super) fn advance_retirement(&mut self, limits: SessionLimits) -> bool {
        if self.connection.is_some() {
            return false;
        }
        let cache_done = self
            .cache
            .retire_step(limits.cache.entries_per_tick_per_connection.get());
        if let Some(audit) = &mut self.audit
            && audit.retire_disconnected(limits.audit.entries_per_tick_per_connection.get())
        {
            self.audit = None;
        }
        cache_done && self.audit.is_none()
    }

    pub(crate) fn finish<G: Generator + 'static>(mut self, residency: &mut Residency<G>) {
        self.retire(residency);
        self.responsibility.publish(ConnectionEnd::HostEnded);
    }
}

#[cfg(test)]
mod tests {
    use crate::tests::support::RECEIVE_LIMITS;

    use std::{
        num::NonZeroU64,
        sync::{
            Arc, Mutex,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use net::{
        ChunkResult, ClientTransport, PayloadSharing, ReceiveLimits, SendRejected, ServerControl,
    };
    use space::SpaceId;
    use voxel::Lookup;

    use super::*;
    use crate::tests::publication::{acknowledged_fixture, edited_update};

    #[derive(Default)]
    struct RepairTransport {
        full: Arc<AtomicUsize>,
        accepted: Arc<Mutex<Vec<ChunkResult>>>,
    }

    impl ServerTransport for RepairTransport {
        fn payload_sharing(&self) -> PayloadSharing {
            PayloadSharing::Shared
        }
        fn try_send_control(
            &mut self,
            _message: ServerControl,
        ) -> Result<(), SendRejected<ServerControl>> {
            Ok(())
        }
        fn try_send_chunk(
            &mut self,
            message: ChunkResult,
        ) -> Result<(), SendRejected<ChunkResult>> {
            if self
                .full
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                .is_ok()
            {
                return Err(SendRejected::Full(message));
            }
            self.accepted.lock().unwrap().push(message);
            Ok(())
        }
        fn try_receive(&mut self, _limits: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
            Err(ReceiveError::Empty)
        }
    }

    type InitialPatchFixture = (
        Residency<worldgen::TerrainGenerator>,
        Session,
        net::LocalClient,
        SessionLimits,
        net::BatchManifest,
        Vec<world_state::ChunkSnapshot>,
        Instant,
    );

    fn initial_patch_fixture() -> InitialPatchFixture {
        let (mut residency, mut session, mut client, limits, _, originals) =
            acknowledged_fixture(2);
        let now = Instant::now();
        residency
            .publish(
                originals
                    .iter()
                    .map(|snapshot| edited_update(snapshot, 200))
                    .collect(),
            )
            .unwrap();
        session.supply(&mut residency, limits, 1, now).unwrap();
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("补丁清单");
        };
        let frozen = originals
            .iter()
            .map(|original| {
                let Lookup::Known(snapshot) = residency.snapshot(original.key()) else {
                    panic!("冻结事实");
                };
                snapshot
            })
            .collect();
        (residency, session, client, limits, manifest, frozen, now)
    }

    // MissingBase 只登记意图；初发结束且容量释放后物化一项，Queued 始终阻止提前采用。
    #[test]
    fn queued_repairs_wait_for_initial_release_and_materialize_one_at_a_time() {
        let (mut residency, mut session, mut client, limits, manifest, frozen, now) =
            initial_patch_fixture();
        let serial = manifest.id().subscription().serial().get();
        let retained = session.pending_payload_bytes().unwrap();
        let initial = session.subscriptions[&serial]
            .delivery
            .as_ref()
            .unwrap()
            .owned_bytes();
        for snapshot in &frozen {
            for _ in 0..2 {
                session
                    .missing_base(
                        manifest.id(),
                        snapshot.key(),
                        snapshot.revision_id(),
                        limits,
                        &mut || now,
                    )
                    .unwrap();
            }
        }
        assert_eq!(session.pending_payload_bytes().unwrap(), retained);
        assert_eq!(
            session.subscriptions[&serial]
                .delivery
                .as_ref()
                .unwrap()
                .owned_bytes(),
            initial
        );
        let ack = ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: manifest.id(),
            discarded: Box::new([]),
        };
        assert!(matches!(
            session.fact(ack.clone(), limits, &mut || now),
            Err(DisconnectReason::InvalidRequest)
        ));
        session.supply(&mut residency, limits, 2, now).unwrap();
        for _ in 0..2 {
            client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
        }
        let first = session.subscriptions[&serial].delivery.as_ref().unwrap();
        assert_eq!(first.initial_items().count(), 0);
        assert_eq!(first.repair_result().unwrap().update.key(), frozen[0].key());
        let original = first.repair_result().unwrap().update.clone();
        residency
            .publish(vec![edited_update(&frozen[0], 201)])
            .unwrap();
        let full = Arc::new(AtomicUsize::new(1));
        let accepted = Arc::new(Mutex::new(Vec::new()));
        session.connection = Some(Box::new(RepairTransport {
            full,
            accepted: Arc::clone(&accepted),
        }));
        session.supply(&mut residency, limits, 8, now).unwrap();
        assert_eq!(session.pending_payload_bytes().unwrap(), retained);
        let blocked = session.subscriptions[&serial].delivery.as_ref().unwrap();
        assert_eq!(blocked.repair_result().unwrap().update, original);
        session.supply(&mut residency, limits, 1, now).unwrap();
        assert_eq!(accepted.lock().unwrap().len(), 1);
        assert_eq!(
            session.subscriptions[&serial]
                .delivery
                .as_ref()
                .unwrap()
                .repair_result()
                .unwrap()
                .update
                .key(),
            frozen[1].key()
        );
        assert!(matches!(
            session.fact(ack.clone(), limits, &mut || now),
            Err(DisconnectReason::InvalidRequest)
        ));
        session.supply(&mut residency, limits, 1, now).unwrap();
        let accepted = accepted.lock().unwrap();
        assert_eq!(accepted.len(), 2);
        assert_eq!(accepted[0].update, original);
        assert_eq!(accepted[1].update.revision(), frozen[1].revision_id());
        assert!(session.subscriptions[&serial].delivery.is_none());
        session
            .missing_base(
                manifest.id(),
                frozen[0].key(),
                frozen[0].revision_id(),
                limits,
                &mut || now,
            )
            .unwrap();
        assert!(session.subscriptions[&serial].delivery.is_none());
        session.fact(ack, limits, &mut || now).unwrap();
        assert_eq!(session.pending_payload_bytes().unwrap(), 0);
    }

    // 取消、重同步、超时和断连都释放冻结预留、唯一修复对象及其责任 token。
    #[test]
    fn subscription_and_connection_endings_release_frozen_and_queued_repair_payloads() {
        for ending in 0..4 {
            let (mut residency, mut session, mut client, limits, _, originals) =
                acknowledged_fixture(1);
            let now = Instant::now();
            residency
                .publish(vec![edited_update(&originals[0], 200)])
                .unwrap();
            session.supply(&mut residency, limits, 8, now).unwrap();
            let ServerControl::Manifest(manifest) =
                client.try_receive_control(RECEIVE_LIMITS).unwrap()
            else {
                panic!("补丁清单");
            };
            let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
            session
                .missing_base(
                    manifest.id(),
                    patch.update.key(),
                    patch.update.revision(),
                    limits,
                    &mut || now,
                )
                .unwrap();
            session.supply(&mut residency, limits, 0, now).unwrap();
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
                        .requests(&mut residency, &mut 1, limits, 8, now)
                        .unwrap();
                }
                2 => {
                    let reason = session
                        .supply(&mut residency, limits, 8, now + limits.batch_max_age)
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

    // 丢失世界兴趣登记明确拒绝，切点前进也不冻结空批或吞掉确认事实。
    #[test]
    fn missing_world_interest_registration_rejects_supply_without_advancing_confirmed() {
        let (mut residency, mut session, mut client, limits, initial, originals) =
            acknowledged_fixture(1);
        let now = Instant::now();
        let id = initial.id().subscription();
        let interest = session.subscriptions[&id.serial().get()].interest;
        let confirmed = session.subscriptions[&id.serial().get()]
            .reconciliation
            .confirmed_position();
        assert!(residency.remove_interest(interest));
        let key = originals[0].key();
        let bounds =
            VoxelBox::new(key.origin(), space::RegionId::from(key).max_inclusive()).unwrap();
        residency
            .set_interest(
                world::InterestId(99),
                bounds,
                bounds,
                0,
                world::InterestOrder::RangeMidpoint,
            )
            .unwrap();
        residency
            .publish(vec![edited_update(&originals[0], 200)])
            .unwrap();
        assert!(matches!(
            session.supply(&mut residency, limits, 8, now),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS),
            Err(ReceiveError::Empty)
        );
        assert!(matches!(
            client.try_receive_chunk(RECEIVE_LIMITS),
            Err(ReceiveError::Empty)
        ));
        let subscription = &session.subscriptions[&id.serial().get()];
        assert_eq!(subscription.reconciliation.confirmed_position(), confirmed);
        assert!(!subscription.reconciliation.has_pending());
        assert!(subscription.delivery.is_none());
    }

    struct OversizedReceiver {
        calls: Arc<AtomicUsize>,
        seen: Arc<Mutex<Vec<ReceiveLimits>>>,
    }

    impl ServerTransport for OversizedReceiver {
        fn payload_sharing(&self) -> PayloadSharing {
            PayloadSharing::Encoded
        }
        fn try_send_control(
            &mut self,
            _message: ServerControl,
        ) -> Result<(), SendRejected<ServerControl>> {
            Ok(())
        }
        fn try_send_chunk(
            &mut self,
            _message: ChunkResult,
        ) -> Result<(), SendRejected<ChunkResult>> {
            Ok(())
        }
        fn try_receive(&mut self, limits: ReceiveLimits) -> Result<ClientControl, ReceiveError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.seen.lock().unwrap().push(limits);
            Err(ReceiveError::TooLarge)
        }
    }

    // 输入超限立即退役连接；同一调用的剩余预算和后续调用都不再接收，旧 LastFact 随退休释放。
    #[test]
    fn oversized_receive_stops_all_further_reads_and_retires_last_fact() {
        let (mut residency, mut session, _client, mut limits, _, _) = acknowledged_fixture(1);
        assert!(session.last_fact.is_some());
        limits.receive = ReceiveLimits {
            owned_bytes: std::num::NonZeroUsize::new(1024).unwrap(),
            construction_extra_bytes: 32,
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(Mutex::new(Vec::new()));
        session.connection = Some(Box::new(OversizedReceiver {
            calls: Arc::clone(&calls),
            seen: Arc::clone(&seen),
        }));
        let now = Instant::now();
        assert!(matches!(
            session.requests(&mut residency, &mut 1, limits, 8, now),
            Err(DisconnectReason::MessageTooLarge)
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(seen.lock().unwrap().as_slice(), &[limits.receive]);
        assert!(session.connection.is_none());
        assert!(session.last_fact.is_none());
        assert!(session.subscriptions.is_empty());
        session
            .requests(&mut residency, &mut 1, limits, 8, now)
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    // 输入限额组合涵盖独立 LastFact 和当前输入，乘加溢出在启动前拒绝。
    #[test]
    fn receive_configuration_counts_last_fact_and_current_input_with_checked_arithmetic() {
        let (_, _, _, mut limits) = crate::tests::publication::publication_fixture();
        limits.receive = ReceiveLimits {
            owned_bytes: std::num::NonZeroUsize::new(1024).unwrap(),
            construction_extra_bytes: 13,
        };
        assert_eq!(
            limits.receive_combined_bytes(),
            Some(
                2 * 1024 + 13 + size_of::<Session>() - size_of::<ClientControl>()
                    + ConnectionResponsibility::terminal_bytes()
            )
        );
        limits.receive.owned_bytes = std::num::NonZeroUsize::MAX;
        assert_eq!(limits.receive_combined_bytes(), None);
    }

    // 共同退役释放连接及冻结同步责任，宿主结束通过独立终态表达。
    #[test]
    fn retirement_releases_synchronization_owners_without_recording_a_connection_fault() {
        let (mut residency, mut session, mut client, limits, manifest, _, now) =
            initial_patch_fixture();
        let interest = session.subscriptions[&manifest.id().subscription().serial().get()].interest;
        assert!(session.last_fact.is_some());
        assert!(!session.interests.is_empty());
        assert!(session.pending_payload_bytes().unwrap() > 0);
        assert!(residency.stats().desired > 0);

        session.retire(&mut residency);

        assert!(session.connection.is_none());
        assert!(session.last_fact.is_none());
        assert!(session.subscriptions.is_empty());
        assert!(session.interests.is_empty());
        assert_eq!(session.cached_entries(), 0);
        assert_eq!(session.pending_payload_bytes().unwrap(), 0);
        assert!(!residency.remove_interest(interest));
        assert_eq!(residency.stats().desired, 0);
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS),
            Err(ReceiveError::Disconnected)
        );
        assert!(matches!(
            client.try_receive_chunk(RECEIVE_LIMITS),
            Err(ReceiveError::Disconnected)
        ));
        session.supply(&mut residency, limits, 0, now).unwrap();
        let receipt = session.receipt();
        session.finish(&mut residency);
        assert_eq!(receipt.session(), manifest.id().subscription().session());
        assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    }

    // 宿主结束只撤销逻辑兴趣；真实在途凭证到完成确认时归还，原有连接终态完整保留。
    #[test]
    fn finishing_a_session_preserves_report_reasons_and_physical_inflight_work() {
        for disconnected in [false, true] {
            let (mut residency, mut session, _client, _, manifest, _) = acknowledged_fixture(1);
            let id = manifest.id().subscription();
            let first = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
            let last = ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap();
            let bounds =
                VoxelBox::new(first.origin(), space::RegionId::from(last).max_inclusive()).unwrap();
            session.fixture_range(&mut residency, id, bounds, bounds, 0);
            let job = residency.load_requests(1).unwrap().pop().unwrap();
            assert_eq!(residency.stats().in_flight, 1);
            if disconnected {
                session.disconnect(DisconnectReason::TimedOut, &mut residency);
            }

            let receipt = session.receipt();
            session.finish(&mut residency);

            assert_eq!(receipt.session(), id.session());
            if disconnected {
                assert!(matches!(
                    receipt.end(),
                    Some(ConnectionEnd::Disconnected(DisconnectReason::TimedOut))
                ));
            } else {
                assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
            }
            assert_eq!(residency.stats().desired, 0);
            assert_eq!(residency.stats().in_flight, 1);
            assert_eq!(
                residency.complete(job.cancel()).unwrap(),
                world::InstallOutcome::Stale
            );
            assert_eq!(residency.stats().in_flight, 0);
        }
    }

    // 错误目标不登记修复意图，原批与冻结费用完整保留。
    #[test]
    fn invalid_repair_identity_preserves_the_original_batch_reservation() {
        let (mut residency, mut session, mut client, limits, _, originals) =
            acknowledged_fixture(1);
        let now = Instant::now();
        residency
            .publish(vec![edited_update(&originals[0], 200)])
            .unwrap();
        session.supply(&mut residency, limits, 8, now).unwrap();
        let ServerControl::Manifest(manifest) = client.try_receive_control(RECEIVE_LIMITS).unwrap()
        else {
            panic!("补丁清单");
        };
        let patch = client.try_receive_chunk(RECEIVE_LIMITS).unwrap();
        let before = session.pending_payload_bytes().unwrap();
        assert!(matches!(
            session.missing_base(
                manifest.id(),
                ChunkKey::new(SpaceId(1), [99, 0, 0]).unwrap(),
                patch.update.revision(),
                limits,
                &mut || now
            ),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert!(matches!(
            session.missing_base(
                manifest.id(),
                patch.update.key(),
                originals[0].revision_id(),
                limits,
                &mut || now
            ),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(session.pending_payload_bytes().unwrap(), before);
        assert!(
            session
                .subscriptions
                .values()
                .all(|subscription| subscription.delivery.is_none())
        );
    }
}
