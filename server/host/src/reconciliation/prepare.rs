use std::{
    num::NonZeroU64,
    time::{Duration, Instant},
};

#[cfg(test)]
use net::SubscriptionId;
use net::{BatchChange, BatchId, InterestApproval};
use space::ChunkKey;
use voxel::Lookup;
use world::Residency;
use world_state::{ChunkContentId, ChunkUpdate, CommitPoint};
use worldgen::Generator;

use crate::{
    DisconnectReason,
    allocation::{ExactVec, PreparationReservation},
    session::Delivery,
};

use super::{
    materialize::materialize,
    pending::InitialSource,
    quote::{
        BatchFees, BatchReservation, BatchShape, MemberFees, checked_sum, planning_extra,
        quote_costs, workspace_bytes,
    },
    selection::{PreparationCapacity, PreparationReadiness, Selection, WindowSelection},
    state::{Reconciliation, compact_keys},
};

pub(crate) enum PreparationOutcome {
    Idle,
    NotReady,
    Waiting { needed: usize },
    Admitted(Delivery),
}

pub(super) struct PlanEntry<'a> {
    pub(super) key: ChunkKey,
    pub(super) inspected: Inspected<'a>,
}

pub(super) enum Inspected<'a> {
    Blocked,
    Unchanged,
    Update {
        plan: ChunkUpdatePlan<'a>,
        initial: InitialSource,
        fees: MemberFees,
    },
}

use world_state::ChunkUpdatePlan;

pub(super) struct Workspace<'a> {
    pub(super) plans: ExactVec<PlanEntry<'a>>,
    pub(super) maintained: ExactVec<ChunkKey>,
    pub(super) exits: ExactVec<ChunkKey>,
}

impl Reconciliation {
    pub(crate) fn prepare<G: Generator + 'static>(
        &mut self,
        approval: InterestApproval,
        residency: &Residency<G>,
        capacity: PreparationCapacity,
        max_age: Duration,
        clock: &mut impl FnMut() -> Instant,
        cached: impl FnMut(ChunkKey, ChunkContentId) -> bool,
    ) -> Result<PreparationOutcome, DisconnectReason> {
        match self.preparation_readiness(residency) {
            PreparationReadiness::Idle => return Ok(PreparationOutcome::Idle),
            PreparationReadiness::NotReady => return Ok(PreparationOutcome::NotReady),
            PreparationReadiness::Ready => {}
        }
        let target = residency.published_at();
        self.check_preflight(target)?;
        let selection = match self.select_window(approval, residency, capacity)? {
            WindowSelection::Selected(selection) => selection,
            WindowSelection::Waiting { needed } => {
                return Ok(PreparationOutcome::Waiting { needed });
            }
        };
        let plans = selection.plans()?;
        let workspace_bytes = workspace_bytes(plans, self.exits.len(), selection.candidates)?;
        let planning_peak = checked_sum([workspace_bytes, planning_extra(plans)])?;
        let Some(mut reservation) = PreparationReservation::new(planning_peak, capacity.available)
        else {
            return Err(DisconnectReason::DeliveryInvariant("窗口 W 未经许可"));
        };
        let workspace = self.preview(residency, selection, cached)?;
        if workspace
            .plans
            .iter()
            .any(|entry| matches!(entry.inspected, Inspected::Blocked))
        {
            self.finish_inspection(&workspace, residency, false);
            return Ok(PreparationOutcome::NotReady);
        }
        let Some(shape) = self.batch_shape(approval, target, &workspace)? else {
            self.finish_inspection(&workspace, residency, true);
            return Ok(PreparationOutcome::Idle);
        };
        let counts = approval.capacity();
        if u64::try_from(shape.required).ok().is_none_or(|count| {
            count > counts.required_per_batch() || count > counts.staged_chunks()
        }) || u64::try_from(shape.maintained)
            .ok()
            .is_none_or(|count| count > counts.maintenance_chunks())
        {
            return Err(DisconnectReason::Capacity);
        }
        let quote = quote(&workspace, shape, workspace_bytes)?;
        if quote.total > capacity.total {
            return Err(DisconnectReason::Capacity);
        }
        if !reservation.upgrade(quote.total)? {
            return Ok(PreparationOutcome::Waiting {
                needed: quote.total,
            });
        }
        // B 获准并绑定本次目标后起算，材化耗时属于同一有限批次。
        let started = clock();
        let (pending, delivery) = materialize(workspace, shape, quote, started)?;
        #[cfg(test)]
        {
            self.full_builds += shape.required;
        }
        if pending.timed_out(clock(), max_age) {
            return Err(DisconnectReason::TimedOut);
        }
        // 构造与真实所有者费用核验完成后，才同次发布冻结事实并承接原检查责任。
        self.invalidate_holdings();
        self.pending = Some(pending);
        self.consume_checked_work(residency);
        self.exits = std::collections::HashSet::new();
        Ok(PreparationOutcome::Admitted(delivery))
    }

    #[cfg(test)]
    pub(crate) fn prepare_at<G: Generator + 'static>(
        &mut self,
        id: SubscriptionId,
        residency: &Residency<G>,
        now: Instant,
        capacity: PreparationCapacity,
        cached: impl FnMut(ChunkKey, ChunkContentId) -> bool,
    ) -> Result<Option<Delivery>, DisconnectReason> {
        match self.prepare(
            crate::tests::support::approval(id),
            residency,
            capacity,
            Duration::from_secs(5),
            &mut || now,
            cached,
        )? {
            PreparationOutcome::Admitted(delivery) => Ok(Some(delivery)),
            PreparationOutcome::Idle
            | PreparationOutcome::NotReady
            | PreparationOutcome::Waiting { .. } => Ok(None),
        }
    }

    fn check_preflight(&self, target: CommitPoint) -> Result<(), DisconnectReason> {
        if let Some(previous) = &self.confirmed {
            if target
                .compare(previous.at)
                .map_err(|_| DisconnectReason::DeliveryInvariant("冻结切点跨运行"))?
                == std::cmp::Ordering::Less
            {
                return Err(DisconnectReason::DeliveryInvariant("冻结切点后退"));
            }
            if previous.at != target || !self.exits.is_empty() {
                previous
                    .batch
                    .serial()
                    .get()
                    .checked_add(1)
                    .and_then(NonZeroU64::new)
                    .ok_or(DisconnectReason::DeliveryInvariant("批次序号耗尽"))?;
            }
        }
        Ok(())
    }

    pub(super) fn preview<'a, G: Generator + 'static>(
        &mut self,
        residency: &'a Residency<G>,
        selection: Selection,
        mut cached: impl FnMut(ChunkKey, ChunkContentId) -> bool,
    ) -> Result<Workspace<'a>, DisconnectReason> {
        let plans = selection.plans()?;
        let mut workspace = Workspace {
            plans: ExactVec::new(plans)?,
            maintained: ExactVec::new(selection.candidates)?,
            exits: ExactVec::new(self.exits.len())?,
        };
        if let Some(previous) = &self.confirmed {
            for key in &previous.maintained {
                if !self.exits.contains(key) {
                    workspace.maintained.push(*key)?;
                }
            }
        }
        for key in &self.exits {
            workspace.exits.push(*key)?;
        }
        let mut optional = 0;
        for &key in &self.dirty {
            let maintained_before = self.was_maintained(key);
            let snapshot = residency.snapshot_ref(key);
            if !maintained_before {
                if optional == selection.optional || matches!(snapshot, Lookup::NotResident) {
                    continue;
                }
                optional += 1;
                workspace.maintained.push(key)?;
            }
            #[cfg(test)]
            {
                self.snapshot_checks += 1;
            }
            let inspected = match snapshot {
                Lookup::NotResident => Inspected::Blocked,
                Lookup::Known(snapshot) => {
                    let base = self.effective_base(key);
                    if maintained_before
                        && base.is_some_and(|base| {
                            snapshot.brick_changes().since(base.observed.seq()) == [0; 3]
                        })
                    {
                        Inspected::Unchanged
                    } else {
                        let plan = ChunkUpdate::plan(snapshot);
                        let initial = match base {
                            Some(base) => InitialSource::Patch(base),
                            None if cached(key, plan.content_id()) => InitialSource::Cache,
                            None => InitialSource::Full,
                        };
                        Inspected::Update {
                            plan,
                            initial,
                            fees: MemberFees::new(snapshot, initial)?,
                        }
                    }
                }
            };
            workspace.plans.push(PlanEntry { key, inspected })?;
        }
        if workspace.plans.len() != plans || optional != selection.optional {
            return Err(DisconnectReason::DeliveryInvariant(
                "窗口预检与同切点选择不一致",
            ));
        }
        workspace
            .plans
            .sort_unstable_by_key(|entry| key_order(&entry.key));
        workspace.maintained.sort_unstable_by_key(key_order);
        workspace.exits.sort_unstable_by_key(key_order);
        Ok(workspace)
    }

    fn finish_inspection<G: Generator + 'static>(
        &mut self,
        workspace: &Workspace<'_>,
        residency: &Residency<G>,
        complete: bool,
    ) {
        self.invalidate_holdings();
        for entry in workspace.plans.iter() {
            if matches!(entry.inspected, Inspected::Blocked) {
                self.blocked.insert(entry.key);
            }
        }
        if complete {
            self.consume_checked_work(residency);
        }
    }

    fn consume_checked_work<G: Generator + 'static>(&mut self, residency: &Residency<G>) {
        let confirmed = self.confirmed.as_ref();
        let pending = self.pending.as_ref();
        self.dirty.retain(|key| {
            if confirmed.is_some_and(|previous| previous.maintained.contains(key))
                || pending.is_some_and(|pending| pending.manifest.contains(*key))
            {
                return false;
            }
            match residency.snapshot_ref(*key) {
                Lookup::Known(_) => true,
                Lookup::NotResident => {
                    #[cfg(test)]
                    {
                        self.snapshot_checks += 1;
                    }
                    false
                }
            }
        });
        compact_keys(&mut self.dirty);
    }

    #[cfg(test)]
    pub(crate) fn initial_full_owned_bytes(&self, delivery: &Delivery) -> usize {
        let pending = self.pending.as_ref().unwrap();
        assert!(self.confirmed.is_none());
        let count = self.desired.len();
        assert_eq!(pending.targets.len(), count);
        assert!(
            pending
                .targets
                .iter()
                .all(|target| target.initial() == InitialSource::Full)
        );
        super::tests::prepare_fixtures::owner_costs(pending, delivery, [count, count, 0])[5]
    }

    fn batch_shape(
        &self,
        approval: InterestApproval,
        target: CommitPoint,
        workspace: &Workspace<'_>,
    ) -> Result<Option<BatchShape>, DisconnectReason> {
        let required = workspace
            .plans
            .iter()
            .filter(|entry| matches!(entry.inspected, Inspected::Update { .. }))
            .count();
        let membership_changed = !workspace.exits.is_empty()
            || workspace.plans.iter().any(|entry| {
                matches!(entry.inspected, Inspected::Update { .. })
                    && !self
                        .confirmed
                        .as_ref()
                        .is_some_and(|previous| previous.maintained.contains(&entry.key))
            });
        let (serial, change) = if let Some(previous) = &self.confirmed {
            if !membership_changed && previous.at == target && required == 0 {
                return Ok(None);
            }
            let serial = previous
                .batch
                .serial()
                .get()
                .checked_add(1)
                .and_then(NonZeroU64::new)
                .ok_or(DisconnectReason::DeliveryInvariant("批次序号耗尽"))?;
            let change = if membership_changed || previous.at == target {
                BatchChange::Range {
                    base: previous.at,
                    target,
                }
            } else {
                BatchChange::Delta {
                    base: previous.at,
                    target,
                }
            };
            (serial, change)
        } else {
            if workspace.maintained.is_empty() && !self.desired.is_empty() {
                return Ok(None);
            }
            (NonZeroU64::MIN, BatchChange::Snapshot { at: target })
        };
        Ok(Some(BatchShape {
            id: BatchId::new(approval.subscription(), serial),
            approval,
            change,
            required,
            exits: workspace.exits.len(),
            maintained: workspace.maintained.len(),
        }))
    }
}

fn quote(
    workspace: &Workspace<'_>,
    shape: BatchShape,
    workspace_bytes: usize,
) -> Result<BatchReservation, DisconnectReason> {
    let mut fees = BatchFees::default();
    for entry in workspace.plans.iter() {
        if let Inspected::Update { fees: member, .. } = entry.inspected {
            fees.push(member)?;
        }
    }
    quote_costs(fees, shape, workspace_bytes, workspace.plans.len())
}

fn key_order(key: &ChunkKey) -> (u32, [i64; 3]) {
    (key.space().0, key.coords())
}
