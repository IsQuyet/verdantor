use std::{num::NonZeroU64, time::Instant};

use net::{ClientControl, SubscriptionId};
use space::ChunkKey;

use super::owner::Session;
use crate::{DisconnectReason, SessionLimits};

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
        "replication.sync.receipt.result",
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
        "replication.sync.receipt.result",
    );
}

impl Session {
    pub(super) fn missing_base(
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

    pub(super) fn fact(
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
            "replication.sync.receipt",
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
            let deadline = self.check_batch_deadlines(limits, clock());
            #[cfg(feature = "profiling")]
            let deadline =
                deadline.inspect_err(|_| trace_fact_result(id, fact, profile_batch, "timed_out"));
            deadline?;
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
        let deadline = self.check_batch_deadlines(limits, clock());
        #[cfg(feature = "profiling")]
        let deadline =
            deadline.inspect_err(|_| trace_fact_result(id, fact, profile_batch, "timed_out"));
        deadline?;
        let subscription = self
            .subscriptions
            .get_mut(&id.serial().get())
            .ok_or(DisconnectReason::InvalidRequest)?;
        match &control {
            ClientControl::Installed {
                batch, discarded, ..
            } => {
                let acknowledged = subscription.reconciliation.acknowledge(
                    *batch,
                    subscription.delivery.is_some(),
                    discarded,
                    limits.held_chunks_per_subscription.get(),
                    limits.batch_max_age,
                    clock,
                );
                #[cfg(feature = "profiling")]
                let acknowledged = acknowledged
                    .inspect_err(|error| trace_fact_error(id, fact, profile_batch, error));
                acknowledged?;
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
}
