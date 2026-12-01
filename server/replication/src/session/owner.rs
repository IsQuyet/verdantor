use std::{collections::BTreeMap, num::NonZeroU64, time::Instant};

use edit::{EditCommand, OpId};
use net::{
    AuditId, ClientControl, EditOutcome, EditRejectReason, PickIntent, ReceiveError,
    ServerTransport, SessionId, SubscriptionId,
};
use space::{ChunkKey, ChunkRange, VoxelBox};
use world::{InterestId, Residency};
use world_state::SavedWatermark;
use worldgen::Generator;

#[cfg(test)]
use super::edit::apply_default_edit;
use super::{
    delivery::Delivery,
    edit::{EditDispatch, EditState, EditTicket, PickDispatch},
    interest::InterestState,
    preparation::PreparationTicket,
    scheduling::SendScheduler,
};

use crate::{
    ConnectionEnd, DisconnectReason, SessionLimits,
    admission::{AcceptedConnection, ConnectionResponsibility},
    audit::AuditRound,
    cache::CacheExchange,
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
    pub(super) edit: EditState,
    local_player: bool,
    pub(super) motion: Option<super::motion::MotionSlot>,
    pub(super) scheduler: SendScheduler,
    pub(super) prepare_serial: Option<NonZeroU64>,
    // 唯一终态写入方及槽位最后析构，早先字段的自有资源清完后才归还接纳容量。
    responsibility: ConnectionResponsibility,
}

impl Session {
    pub(crate) fn new(connection: AcceptedConnection) -> Self {
        let AcceptedConnection {
            transport,
            local_player,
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
            edit: EditState::default(),
            local_player,
            motion: None,
            scheduler: SendScheduler::new(),
            prepare_serial: Some(NonZeroU64::MIN),
            responsibility,
        }
    }

    pub(crate) const fn id(&self) -> SessionId {
        self.id
    }

    pub(crate) const fn is_active(&self) -> bool {
        self.connection.is_some()
    }

    pub(crate) fn queue_watermark(&mut self, watermark: SavedWatermark) {
        if self.connection.is_some() {
            self.edit.queue_watermark(watermark);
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

    pub(super) fn retire<G: Generator + 'static>(&mut self, residency: &mut Residency<G>) {
        self.connection = None;
        self.last_fact = None;
        self.cache.disconnect();
        self.edit.clear();
        self.motion = None;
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

    #[cfg(test)]
    pub(crate) fn requests_with_clock<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        limits: SessionLimits,
        budget: usize,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        self.requests_with_edits(
            residency,
            next_interest,
            limits,
            budget,
            clock,
            &mut |world, _, command, _| EditDispatch::Ready(apply_default_edit(world, command)),
        )
    }

    pub(crate) fn requests_with_edits<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        next_interest: &mut u64,
        limits: SessionLimits,
        budget: usize,
        clock: &mut impl FnMut() -> Instant,
        handle_edit: &mut impl FnMut(
            &mut Residency<G>,
            EditTicket,
            &EditCommand,
            Option<PickDispatch<'_>>,
        ) -> EditDispatch,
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
            let control = match control {
                ClientControl::SubmitEdit(command) => {
                    let command_result = (!self.local_player)
                        .then_some(command)
                        .ok_or(EditRejectReason::InvalidContent);
                    self.route_edit(residency, command.op_id, command_result, None, handle_edit)?;
                    continue;
                }
                ClientControl::SubmitPickedEdit { op_id, intent } => {
                    let command_result = if self.local_player {
                        intent
                            .action
                            .command(op_id, &intent.expected)
                            .map_err(|error| error.kind().into())
                            .and_then(|command| command.ok_or(EditRejectReason::PreconditionFailed))
                    } else {
                        Err(EditRejectReason::InvalidContent)
                    };
                    self.route_edit(residency, op_id, command_result, Some(&intent), handle_edit)?;
                    continue;
                }
                other => other,
            };
            let control = match control {
                ClientControl::MoveCharacter(input) => {
                    if !matches!(
                        &self.motion,
                        None | Some(super::motion::MotionSlot::LegacyReady)
                    ) {
                        return Err(DisconnectReason::InvalidRequest);
                    }
                    self.motion = Some(super::motion::MotionSlot::LegacyRequest(input));
                    continue;
                }
                ClientControl::SpawnCharacter => {
                    self.request_spawn()?;
                    continue;
                }
                ClientControl::MoveCharacterBatch(batch) => {
                    self.ingest_motion_batch(&batch)?;
                    continue;
                }
                other => other,
            };
            let now = clock();
            self.check_batch_deadlines(limits, now)?;
            self.interest_control(&control, residency, next_interest, limits, now)?;
        }
        Ok(())
    }

    fn route_edit<G: Generator + 'static>(
        &mut self,
        residency: &mut Residency<G>,
        op_id: OpId,
        command: Result<EditCommand, EditRejectReason>,
        intent: Option<&PickIntent>,
        handle: &mut impl FnMut(
            &mut Residency<G>,
            EditTicket,
            &EditCommand,
            Option<PickDispatch<'_>>,
        ) -> EditDispatch,
    ) -> Result<(), DisconnectReason> {
        if !self.edit.can_accept_outcome() {
            return Err(DisconnectReason::Capacity);
        }
        self.edit.accept_op(op_id)?;
        let command = match command {
            Ok(command) => command,
            Err(reason) => {
                self.edit.reject(op_id, reason);
                return Ok(());
            }
        };
        if let Some(reason) = self.edit_rejection(&command) {
            self.edit.reject(op_id, reason);
        } else if self.edit.in_progress().is_some() {
            // 同会话后续操作不得越过未完成的操作，拒绝回执仍按顺序排队。
            self.edit.reject(op_id, EditRejectReason::Backpressure);
        } else {
            let ticket = EditTicket {
                session: self.id,
                op_id,
            };
            let allows = |key| self.wants_active(key);
            let picked = intent.map(|intent| PickDispatch {
                intent,
                allows: &allows,
            });
            let dispatch = handle(residency, ticket, &command, picked);
            self.edit.push_dispatch(command, dispatch);
        }
        Ok(())
    }

    fn edit_rejection(&self, command: &EditCommand) -> Option<EditRejectReason> {
        match command.scope() {
            Ok(scope) => scope
                .chunks()
                .find(|&key| !self.wants_active(key))
                .map(EditRejectReason::NotResident),
            Err(error) => Some(error.kind().into()),
        }
    }

    pub(crate) fn holds_edit(&self, ticket: EditTicket) -> bool {
        self.id == ticket.session
            && self.connection.is_some()
            && self
                .edit
                .in_progress()
                .is_some_and(|command| command.op_id == ticket.op_id)
    }

    pub(crate) fn finish_edit<G: Generator + 'static>(
        &mut self,
        ticket: EditTicket,
        residency: &mut Residency<G>,
        finish: impl FnOnce(&mut Residency<G>, &EditCommand) -> EditDispatch,
    ) -> Result<(), DisconnectReason> {
        let command = self
            .edit
            .in_progress()
            .ok_or(DisconnectReason::DeliveryInvariant("缺少后台编辑请求"))?;
        let outcome = if let Some(reason) = self.edit_rejection(command) {
            EditDispatch::Ready(EditOutcome::Rejected(reason))
        } else {
            finish(residency, command)
        };
        if let EditDispatch::Ready(outcome) = outcome {
            self.edit.complete(ticket.op_id, outcome)?;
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
                    "replication.sync.batch.result",
                );
            }
            Err(DisconnectReason::TimedOut)
        } else {
            Ok(())
        }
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

    pub(crate) fn wants(&self, key: ChunkKey) -> bool {
        self.subscriptions
            .values()
            .any(|subscription| subscription.range.contains(key))
    }

    pub(crate) fn wants_active(&self, key: ChunkKey) -> bool {
        self.subscriptions
            .values()
            .any(|subscription| !subscription.retiring && subscription.range.contains(key))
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
