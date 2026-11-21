use std::num::NonZeroU64;
use std::time::{Duration, Instant};

#[cfg(test)]
use net::SubscriptionId;
use net::{BatchChange, BatchId, BatchManifest, ChunkResult, InterestApproval, ServerControl};
use space::ChunkKey;
use voxel::{Lookup, MemoryUsage};
use world::Residency;
use world_state::{ChunkContentId, ChunkTarget, ChunkUpdate, ChunkUpdatePlan, CommitPoint};
use worldgen::Generator;

use crate::{
    DisconnectReason,
    allocation::{ExactVec, PreparationReservation},
    session::{Delivery, DeliveryItem},
};

use super::{
    selection::{PreparationCapacity, PreparationReadiness, Selection, WindowSelection},
    state::{
        FrozenRepair, FrozenTarget, InitialSource, Pending, Reconciliation, RepairSource,
        RepairState,
    },
};

/// B 的分项用于核验，total 只从这些所有者布局推导一次。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BatchReservation {
    pub(super) frozen: usize,
    pub(super) initial: usize,
    pub(super) repair: usize,
    pub(super) metadata: usize,
    pub(super) construction_peak: usize,
    pub(super) total: usize,
}

pub(crate) enum PreparationOutcome {
    Idle,
    NotReady,
    Waiting { needed: usize },
    Admitted(Delivery),
}

#[derive(Clone, Copy)]
pub(super) struct MemberFees {
    full_update: MemoryUsage,
    frozen: usize,
    initial_heap: usize,
    repair: usize,
    repair_metadata: usize,
    extra: usize,
}

impl MemberFees {
    pub(super) fn new(
        snapshot: &world_state::ChunkSnapshot,
        initial: InitialSource,
    ) -> Result<Self, DisconnectReason> {
        let full_update = ChunkUpdate::full_memory_usage(snapshot);
        let (frozen, initial_heap, repair, repair_metadata, extra) = match initial {
            InitialSource::Full => (
                ChunkTarget::snapshot_memory_usage(snapshot).total_bytes(),
                size_of::<ChunkResult>() + full_update.heap_bytes,
                0,
                0,
                0,
            ),
            InitialSource::Patch(base) => {
                let patch = ChunkUpdate::patch_memory_usage(snapshot, base)
                    .map_err(|_| DisconnectReason::DeliveryInvariant("冻结补丁基底跨运行"))?;
                let masks = snapshot.brick_changes().since(base.observed.seq());
                (
                    full_update.total_bytes(),
                    size_of::<ChunkResult>() + patch.heap_bytes,
                    size_of::<Delivery>() + size_of::<ChunkResult>() + full_update.heap_bytes,
                    size_of::<FrozenRepair>() - size_of::<ChunkUpdate>(),
                    voxel::ChunkPatch::from_chunk_construction_extra_bytes(masks)
                        .max(ChunkUpdate::planning_extra_bytes()),
                )
            }
            InitialSource::Cache => (
                full_update.total_bytes(),
                ChunkTarget::snapshot_memory_usage(snapshot).total_bytes(),
                size_of::<Delivery>() + size_of::<ChunkResult>() + full_update.heap_bytes,
                size_of::<FrozenRepair>() - size_of::<ChunkUpdate>(),
                0,
            ),
        };
        Ok(Self {
            full_update,
            frozen,
            initial_heap,
            repair,
            repair_metadata,
            extra,
        })
    }

    // 尚未计算内容身份时，逐字段取 Full 初发与缓存修复资格的保守上界。
    pub(super) fn unbound(snapshot: &world_state::ChunkSnapshot) -> Result<Self, DisconnectReason> {
        let full = Self::new(snapshot, InitialSource::Full)?;
        let cache = Self::new(snapshot, InitialSource::Cache)?;
        Ok(Self {
            full_update: full.full_update,
            frozen: full.frozen.max(cache.frozen),
            initial_heap: full.initial_heap.max(cache.initial_heap),
            repair: full.repair.max(cache.repair),
            repair_metadata: cache.repair_metadata,
            extra: 0,
        })
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct BatchFees {
    frozen: usize,
    initial_heap: usize,
    repair: usize,
    repair_metadata: usize,
    extra: usize,
    pub(super) required: usize,
}

impl BatchFees {
    pub(super) fn push(&mut self, member: MemberFees) -> Result<(), DisconnectReason> {
        self.frozen = checked_sum([self.frozen, member.frozen])?;
        self.initial_heap = checked_sum([self.initial_heap, member.initial_heap])?;
        self.repair = self.repair.max(member.repair);
        self.repair_metadata = checked_sum([self.repair_metadata, member.repair_metadata])?;
        self.extra = self.extra.max(member.extra);
        self.required = checked_sum([self.required, 1])?;
        Ok(())
    }
}

struct PlanEntry<'a> {
    key: ChunkKey,
    inspected: Inspected<'a>,
}

enum Inspected<'a> {
    Blocked,
    Unchanged,
    Update {
        plan: ChunkUpdatePlan<'a>,
        initial: InitialSource,
        fees: MemberFees,
    },
}

struct Workspace<'a> {
    plans: ExactVec<PlanEntry<'a>>,
    maintained: ExactVec<ChunkKey>,
    exits: ExactVec<ChunkKey>,
}

impl Workspace<'_> {
    fn bytes(dirty: usize, exits: usize, candidates: usize) -> Result<usize, DisconnectReason> {
        checked_sum([
            size_of::<Self>(),
            size_of::<Selection>() * 2,
            size_of::<BatchFees>() * 2,
            size_of::<MemberFees>() * 3,
            ExactVec::<PlanEntry<'_>>::bytes(dirty)?,
            ExactVec::<ChunkKey>::bytes(exits)?,
            ExactVec::<ChunkKey>::bytes(candidates)?,
        ])
    }
}

#[derive(Clone, Copy)]
pub(super) struct BatchShape {
    pub(super) approval: InterestApproval,
    pub(super) id: BatchId,
    pub(super) change: BatchChange,
    pub(super) required: usize,
    pub(super) exits: usize,
    pub(super) maintained: usize,
}

/// 此对象只持有最终容器的临时包装，堆容量已分别计入 F/I/metadata。
struct Materialization {
    targets: ExactVec<FrozenTarget>,
    initial: ExactVec<DeliveryItem>,
    maintained: ExactVec<ChunkKey>,
    required: ExactVec<ChunkKey>,
    exits: ExactVec<ChunkKey>,
    sent_required: ExactVec<ChunkKey>,
    sent_exits: ExactVec<ChunkKey>,
}

impl Materialization {
    fn new(shape: BatchShape) -> Result<Self, DisconnectReason> {
        let initial = shape
            .required
            .checked_add(1)
            .ok_or(DisconnectReason::DeliveryInvariant("初发目录长度溢出"))?;
        Ok(Self {
            targets: ExactVec::new(shape.required)?,
            initial: ExactVec::new(initial)?,
            maintained: ExactVec::new(shape.maintained)?,
            required: ExactVec::new(shape.required)?,
            exits: ExactVec::new(shape.exits)?,
            sent_required: ExactVec::new(shape.required)?,
            sent_exits: ExactVec::new(shape.exits)?,
        })
    }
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

    fn preview<'a, G: Generator + 'static>(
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
        super::state::compact_keys(&mut self.dirty);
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
        tests::owner_costs(pending, delivery, [count, count, 0])[5]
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

pub(super) fn quote_costs(
    fees: BatchFees,
    shape: BatchShape,
    workspace_bytes: usize,
    plans: usize,
) -> Result<BatchReservation, DisconnectReason> {
    let manifest = BatchManifest::heap_bytes_for_counts(shape.required, shape.exits)
        .ok_or(DisconnectReason::DeliveryInvariant("清单费用溢出"))?;
    let slots = shape
        .required
        .checked_add(1)
        .ok_or(DisconnectReason::DeliveryInvariant("初发槽位溢出"))?;
    let initial = checked_sum([
        size_of::<Delivery>(),
        ExactVec::<DeliveryItem>::bytes(slots)?,
        fees.initial_heap,
        manifest,
    ])?;
    let frozen_metadata = checked_sum([
        ExactVec::<FrozenTarget>::bytes(shape.required)?,
        fees.repair_metadata,
    ])?;
    let metadata = checked_sum([
        size_of::<Pending>(),
        frozen_metadata,
        ExactVec::<ChunkKey>::bytes(shape.maintained)?,
        manifest,
    ])?;
    // 身份扫描与重载荷材化顺序互斥；逐项 Patch 提取也只追加活动项的额外峰值。
    let materialization_extra = checked_sum([
        size_of::<Materialization>(),
        size_of::<FrozenTarget>(),
        size_of::<FrozenRepair>(),
        size_of::<DeliveryItem>(),
        size_of::<ChunkUpdate>(),
        size_of::<ChunkTarget>(),
        size_of::<ServerControl>(),
        size_of::<ChunkResult>(),
        size_of::<BatchShape>(),
        fees.extra,
    ])?;
    let construction_peak = checked_sum([
        workspace_bytes,
        planning_extra(plans).max(materialization_extra),
    ])?;
    let total = checked_sum([
        fees.frozen,
        initial.max(fees.repair),
        metadata,
        construction_peak,
    ])?;
    Ok(BatchReservation {
        frozen: fees.frozen,
        initial,
        repair: fees.repair,
        metadata,
        construction_peak,
        total,
    })
}

fn materialize(
    workspace: Workspace<'_>,
    shape: BatchShape,
    quote: BatchReservation,
    started: Instant,
) -> Result<(Pending, Delivery), DisconnectReason> {
    let mut output = Materialization::new(shape)?;
    for &key in workspace.maintained.iter() {
        output.maintained.push(key)?;
    }
    for entry in workspace.plans.iter() {
        if matches!(entry.inspected, Inspected::Update { .. }) {
            output.required.push(entry.key)?;
            output.sent_required.push(entry.key)?;
        }
    }
    for &key in workspace.exits.iter() {
        output.exits.push(key)?;
        output.sent_exits.push(key)?;
    }
    let manifest = BatchManifest::from_boxed(
        shape.id,
        shape.change,
        shape.approval,
        output.required.into_box()?,
        output.exits.into_box()?,
    )
    .map_err(|_| DisconnectReason::DeliveryInvariant("已预检的冻结清单无效"))?;
    let sent_manifest = BatchManifest::from_boxed(
        shape.id,
        shape.change,
        shape.approval,
        output.sent_required.into_box()?,
        output.sent_exits.into_box()?,
    )
    .map_err(|_| DisconnectReason::DeliveryInvariant("已预检的发送清单无效"))?;
    output.initial.push(DeliveryItem::manifest(sent_manifest))?;
    for entry in workspace.plans {
        let Inspected::Update {
            plan,
            initial,
            fees: member,
        } = entry.inspected
        else {
            continue;
        };
        let full = plan.into_full();
        if full.memory_usage() != member.full_update {
            return Err(DisconnectReason::DeliveryInvariant(
                "Full 报价与材化费用不一致",
            ));
        }
        let (item, frozen) = materialize_member(shape.id, full, initial)?;
        output.initial.push(item)?;
        output.targets.push(frozen)?;
    }
    let pending = Pending {
        manifest,
        maintained: output.maintained.into_box()?,
        targets: output.targets.into_box()?,
        reservation: quote,
        started,
    };
    let delivery = Delivery::initial(shape.id, output.initial, shape.approval.center())?;
    verify_materialized(&pending, &delivery)?;
    Ok((pending, delivery))
}

fn materialize_member(
    batch: BatchId,
    full: ChunkUpdate,
    initial: InitialSource,
) -> Result<(DeliveryItem, FrozenTarget), DisconnectReason> {
    match initial {
        InitialSource::Full => {
            let target = Box::new(full.target().clone());
            Ok((
                DeliveryItem::payload(ChunkResult {
                    batch,
                    update: full,
                }),
                FrozenTarget::InitialFull(target),
            ))
        }
        InitialSource::Patch(base) => {
            let update = full
                .as_patch(base)
                .map_err(|_| DisconnectReason::DeliveryInvariant("已预检的 Patch 无效"))?;
            Ok((
                DeliveryItem::payload(ChunkResult { batch, update }),
                FrozenTarget::Repairable(Box::new(FrozenRepair {
                    full,
                    initial: RepairSource::Patch(base),
                    repair: RepairState::Unrequested,
                })),
            ))
        }
        InitialSource::Cache => {
            let item = DeliveryItem::cached(full.target().clone());
            Ok((
                item,
                FrozenTarget::Repairable(Box::new(FrozenRepair {
                    full,
                    initial: RepairSource::Cache,
                    repair: RepairState::Unrequested,
                })),
            ))
        }
    }
}

fn verify_materialized(pending: &Pending, delivery: &Delivery) -> Result<(), DisconnectReason> {
    let actual_full = pending.targets.iter().try_fold(0_usize, |sum, target| {
        checked_sum([sum, target.memory_usage().total_bytes()])
    })?;
    let actual_metadata = checked_sum([
        size_of::<Pending>(),
        size_of_val(pending.targets.as_ref()),
        pending
            .targets
            .iter()
            .filter(|target| matches!(target, FrozenTarget::Repairable(_)))
            .count()
            * (size_of::<FrozenRepair>() - size_of::<ChunkUpdate>()),
        size_of_val(pending.maintained.as_ref()),
        pending.manifest.heap_bytes(),
    ])?;
    if actual_full != pending.reservation.frozen
        || delivery.owned_bytes() != pending.reservation.initial
        || actual_metadata != pending.reservation.metadata
    {
        return Err(DisconnectReason::DeliveryInvariant(
            "冻结批次真实所有者费用与接纳合同不一致",
        ));
    }
    Ok(())
}

fn checked_sum<const N: usize>(values: [usize; N]) -> Result<usize, DisconnectReason> {
    values.into_iter().try_fold(0_usize, |sum, value| {
        sum.checked_add(value)
            .ok_or(DisconnectReason::DeliveryInvariant("批次布局费用溢出"))
    })
}

pub(super) fn workspace_bytes(
    plans: usize,
    exits: usize,
    candidates: usize,
) -> Result<usize, DisconnectReason> {
    Workspace::bytes(plans, exits, candidates)
}

pub(super) fn planning_extra(dirty: usize) -> usize {
    if dirty == 0 {
        0
    } else {
        ChunkUpdate::planning_extra_bytes()
    }
}

fn key_order(key: &ChunkKey) -> (u32, [i64; 3]) {
    (key.space().0, key.coords())
}

#[cfg(test)]
mod tests {
    use std::{collections::HashSet, num::NonZeroUsize, sync::Arc, time::Duration};

    use content::{CompiledContent, ContentChunk, ContentRuleError, compile};
    use net::{SessionId, SubscriptionId};
    use space::{ChunkRange, RegionId, SpaceId, VoxelBox, WorldPos};
    use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
    use world::{InterestId, ResidencyLimits};
    use world_state::{ChunkSnapshot, GenerationId, RunEpoch, UpdateResolution, WorldId, WorldRun};
    use worldgen::DensityBounds;

    use super::*;
    use crate::session::InitialMessage;

    struct DenseGenerator {
        chunk: ContentChunk,
    }

    impl Generator for DenseGenerator {
        type Scratch = ();
        fn content(&self) -> &Arc<CompiledContent> {
            self.chunk.content()
        }
        fn input_id(&self, _space: SpaceId) -> GenerationId {
            GenerationId::from_hash(blake3::hash(b"host-preparation"))
        }
        fn point(&self, _position: WorldPos) -> VoxelSample {
            VoxelSample::AIR
        }
        fn bounds(&self, _region: RegionId) -> DensityBounds {
            DensityBounds { min: 0, max: 255 }
        }
        fn chunk(
            &self,
            _key: ChunkKey,
            _scratch: &mut (),
        ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
            Ok(self.chunk.clone())
        }
    }

    struct Fixture {
        world: Residency<DenseGenerator>,
        reconciliation: Reconciliation,
        now: Instant,
    }

    #[derive(Clone, Copy)]
    enum Case {
        Full,
        Patch,
        Cache,
    }

    fn key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
    }
    fn range(first: i64, last: i64) -> ChunkRange {
        ChunkRange::from_box(
            VoxelBox::new(
                key(first).origin(),
                RegionId::from(key(last)).max_inclusive(),
            )
            .unwrap(),
        )
    }
    fn id() -> SubscriptionId {
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(7)), NonZeroU64::MIN)
    }

    fn fixture(resident: usize, desired: usize) -> Fixture {
        let content = Arc::new(compile(&[]).unwrap());
        let data = ChunkData::from_fn(|index| VoxelSample {
            natural: NaturalSample::new(
                NaturalId(0),
                128 + u8::try_from(index.linear() % 127).unwrap(),
            )
            .unwrap(),
            ..VoxelSample::AIR
        });
        let generator = DenseGenerator {
            chunk: ContentChunk::new(content, data).unwrap(),
        };
        let count = |n| NonZeroUsize::new(n).unwrap();
        let mut world = Residency::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(6)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(generator),
            ResidencyLimits {
                max_interest_work: count(16),
                max_in_flight: count(16),
                max_resident_chunks: count(16),
                max_resident_bytes: count(16_000_000),
            },
        );
        let bounds = VoxelBox::new(
            key(0).origin(),
            RegionId::from(key(i64::try_from(resident - 1).unwrap())).max_inclusive(),
        )
        .unwrap();
        world
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                world::InterestOrder::RangeMidpoint,
            )
            .unwrap();
        for job in world.load_requests(resident).unwrap() {
            world.complete(job.run(&mut ())).unwrap();
        }
        let now = Instant::now();
        let mut reconciliation = Reconciliation::new();
        reconciliation.change_range(None, &range(0, i64::try_from(desired - 1).unwrap()));
        Fixture {
            world,
            reconciliation,
            now,
        }
    }

    fn snapshot(world: &Residency<DenseGenerator>, key: ChunkKey) -> ChunkSnapshot {
        let Lookup::Known(snapshot) = world.snapshot(key) else {
            panic!("已驻留测试区域");
        };
        snapshot
    }

    fn content_owners(world: &Residency<DenseGenerator>) -> usize {
        let Lookup::Known(snapshot) = world.snapshot_ref(key(0)) else {
            panic!("借用已驻留事实");
        };
        Arc::strong_count(snapshot.data().content())
    }

    fn acknowledge_initial(fixture: &mut Fixture) {
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                usize::MAX.into(),
                |_, _| false,
            )
            .unwrap()
            .unwrap();
        let batch = fixture
            .reconciliation
            .pending
            .as_ref()
            .unwrap()
            .manifest
            .id();
        drop(delivery);
        fixture
            .reconciliation
            .acknowledge_at(batch, false, &[], 16, fixture.now)
            .unwrap();
        fixture.reconciliation.full_builds = 0;
        fixture.reconciliation.take_snapshot_checks();
    }

    fn edit(world: &mut Residency<DenseGenerator>, key: ChunkKey, density: u8) {
        let snapshot = snapshot(world, key);
        let mut editor = snapshot.data().data().edit();
        editor.set_natural(
            ChunkIndex::new(0).unwrap(),
            NaturalSample::new(NaturalId(0), density).unwrap(),
        );
        world
            .publish(vec![world::ChunkUpdate {
                key,
                base: snapshot.changed_at(),
                data: ContentChunk::new(Arc::clone(snapshot.data().content()), editor.finish())
                    .unwrap(),
            }])
            .unwrap();
    }

    fn case_fixture(case: Case) -> Fixture {
        let mut fixture = fixture(2, 2);
        if matches!(case, Case::Patch) {
            acknowledge_initial(&mut fixture);
            for x in 0..2 {
                edit(&mut fixture.world, key(x), 200);
            }
            fixture
                .reconciliation
                .changes(HashSet::from([key(0), key(1)]));
        }
        fixture
    }

    fn cached(case: Case) -> impl FnMut(ChunkKey, ChunkContentId) -> bool {
        move |_, _| matches!(case, Case::Cache)
    }

    fn workspace_capacities(fixture: &mut Fixture, case: Case) -> [usize; 3] {
        let WindowSelection::Selected(selection) = fixture
            .reconciliation
            .select_window(
                crate::tests::support::approval(id()),
                &fixture.world,
                usize::MAX.into(),
            )
            .unwrap()
        else {
            panic!("无限额测试窗口");
        };
        let workspace = fixture
            .reconciliation
            .preview(&fixture.world, selection, cached(case))
            .unwrap();
        [
            workspace.plans.capacity(),
            workspace.maintained.capacity(),
            workspace.exits.capacity(),
        ]
    }

    fn full_snapshot(update: &ChunkUpdate) -> ChunkSnapshot {
        let UpdateResolution::Ready(snapshot) = update.resolve(None).unwrap() else {
            panic!("冻结 Full");
        };
        snapshot
    }

    fn frozen_snapshot(target: &FrozenTarget, delivery: &Delivery) -> ChunkSnapshot {
        match target {
            FrozenTarget::Repairable(repair) => full_snapshot(&repair.full),
            FrozenTarget::InitialFull(target) => {
                let update = delivery
                    .initial_items()
                    .find_map(|item| match &item.message {
                        InitialMessage::Payload(result) if result.update.key() == target.key() => {
                            Some(&result.update)
                        }
                        _ => None,
                    })
                    .unwrap();
                full_snapshot(update)
            }
        }
    }

    // 独立遍历真实 owner、实际容量及领域布局，不读取预存的费用合计作为 oracle。
    pub(super) fn owner_costs(
        pending: &Pending,
        delivery: &Delivery,
        capacities: [usize; 3],
    ) -> [usize; 6] {
        let frozen = pending
            .targets
            .iter()
            .map(|target| frozen_snapshot(target, delivery))
            .collect::<Vec<_>>();
        let heap = |snapshot: &ChunkSnapshot| {
            snapshot.data().data().memory_usage().heap_bytes
                + snapshot.brick_changes().memory_usage().heap_bytes
        };
        let full = pending
            .targets
            .iter()
            .zip(&frozen)
            .map(|(target, snapshot)| match target {
                FrozenTarget::InitialFull(_) => {
                    size_of::<ChunkTarget>() + snapshot.brick_changes().memory_usage().heap_bytes
                }
                FrozenTarget::Repairable(_) => size_of::<ChunkUpdate>() + heap(snapshot),
            })
            .sum::<usize>();
        let initial = initial_owner_bytes(delivery, &frozen);
        let mut repair = 0;
        let mut patch_extra = 0;
        for (target, snapshot) in pending.targets.iter().zip(&frozen) {
            if target.initial() != InitialSource::Full {
                repair =
                    repair.max(size_of::<Delivery>() + size_of::<ChunkResult>() + heap(snapshot));
            }
            if let InitialSource::Patch(base) = target.initial() {
                patch_extra = patch_extra.max(
                    voxel::ChunkPatch::from_chunk_construction_extra_bytes(
                        snapshot.brick_changes().since(base.observed.seq()),
                    )
                    .max(ChunkUpdate::planning_extra_bytes()),
                );
            }
        }
        let metadata = size_of::<Pending>()
            + size_of_val(pending.targets.as_ref())
            + pending
                .targets
                .iter()
                .filter(|target| matches!(target, FrozenTarget::Repairable(_)))
                .count()
                * (size_of::<FrozenRepair>() - size_of::<ChunkUpdate>())
            + size_of_val(pending.maintained.as_ref())
            + pending.manifest.heap_bytes();
        let work = workspace_owner_bytes(capacities);
        let frame = size_of::<Materialization>()
            + size_of::<FrozenTarget>()
            + size_of::<FrozenRepair>()
            + size_of::<DeliveryItem>()
            + size_of::<ChunkUpdate>()
            + size_of::<ChunkTarget>()
            + size_of::<ServerControl>()
            + size_of::<ChunkResult>()
            + size_of::<BatchShape>()
            + patch_extra;
        let planning = if capacities[0] == 0 {
            0
        } else {
            ChunkUpdate::planning_extra_bytes()
        };
        let construction = work + planning.max(frame);
        [
            full,
            initial,
            repair,
            metadata,
            construction,
            full + initial.max(repair) + metadata + construction,
        ]
    }

    fn initial_owner_bytes(delivery: &Delivery, frozen: &[ChunkSnapshot]) -> usize {
        let mut bytes =
            size_of::<Delivery>() + delivery.initial_capacity() * size_of::<DeliveryItem>();
        for item in delivery.initial_items() {
            bytes += match &item.message {
                InitialMessage::Manifest(manifest) => manifest.heap_bytes(),
                InitialMessage::Cached(target) => {
                    let snapshot = frozen
                        .iter()
                        .find(|snapshot| snapshot.key() == target.key())
                        .unwrap();
                    size_of::<ChunkTarget>() + snapshot.brick_changes().memory_usage().heap_bytes
                }
                InitialMessage::Payload(result) => {
                    let snapshot = frozen
                        .iter()
                        .find(|snapshot| snapshot.key() == result.update.key())
                        .unwrap();
                    let data = if result.update.base().is_some() {
                        voxel::ChunkPatch::from_chunk(snapshot.data().data(), result.update.masks())
                            .memory_usage()
                            .heap_bytes
                    } else {
                        snapshot.data().data().memory_usage().heap_bytes
                    };
                    size_of::<ChunkResult>()
                        + data
                        + snapshot.brick_changes().memory_usage().heap_bytes
                }
            };
        }
        bytes
    }

    fn workspace_owner_bytes(capacities: [usize; 3]) -> usize {
        size_of::<Workspace<'_>>()
            + 2 * size_of::<Selection>()
            + 2 * size_of::<BatchFees>()
            + 3 * size_of::<MemberFees>()
            + capacities[0] * size_of::<PlanEntry<'_>>()
            + (capacities[1] + capacities[2]) * size_of::<ChunkKey>()
    }

    fn reservation_parts(reservation: BatchReservation) -> [usize; 6] {
        [
            reservation.frozen,
            reservation.initial,
            reservation.repair,
            reservation.metadata,
            reservation.construction_peak,
            reservation.total,
        ]
    }

    fn fixture_costs(fixture: &mut Fixture, case: Case) -> [usize; 6] {
        let capacities = workspace_capacities(fixture, case);
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                usize::MAX.into(),
                cached(case),
            )
            .unwrap()
            .unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        let costs = owner_costs(pending, &delivery, capacities);
        assert_eq!(reservation_parts(pending.reservation), costs);
        assert_eq!(delivery.owned_bytes(), costs[1]);
        costs
    }

    fn case_costs(case: Case) -> [usize; 6] {
        fixture_costs(&mut case_fixture(case), case)
    }

    fn indivisible_fixture(case: Case) -> Fixture {
        match case {
            Case::Patch => case_fixture(case),
            Case::Full | Case::Cache => fixture(1, 1),
        }
    }

    // F、I/r、全部目录和构造阶段按真实布局重算，发送清单与 pending 清单分别持有列表。
    #[test]
    fn complete_batch_quote_matches_real_full_patch_and_cache_owners() {
        for case in [Case::Full, Case::Patch, Case::Cache] {
            let costs = case_costs(case);
            assert!(costs[0] > 0 && costs[1] > 0 && costs[3] > 0 && costs[4] > 0);
            if matches!(case, Case::Patch) {
                assert!(costs[2] > costs[1]);
            }
        }
        let mut fixture = case_fixture(Case::Full);
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                usize::MAX.into(),
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        let InitialMessage::Manifest(sent) = &delivery.initial_items().next().unwrap().message
        else {
            panic!("先决清单");
        };
        assert_eq!(pending.manifest, *sent);
        assert_ne!(
            pending.manifest.required().as_ptr(),
            sent.required().as_ptr()
        );
        assert_eq!(pending.targets.len(), 2);
        assert_eq!(delivery.initial_capacity(), 3);
    }

    // B 的精确字节可接纳，少一字节保留全部权威差额并且没有构造 Full 或克隆载荷 owner。
    #[test]
    fn batch_budget_exact_and_one_byte_short_are_checked_before_full_materialization() {
        for case in [Case::Full, Case::Patch, Case::Cache] {
            let exact = fixture_costs(&mut indivisible_fixture(case), case)[5];
            for short in [true, false] {
                let mut fixture = indivisible_fixture(case);
                let before_dirty = fixture.reconciliation.dirty.clone();
                let before_missing = fixture.reconciliation.missing.clone();
                let before_boundary = fixture.reconciliation.holding_boundary();
                let before_held = fixture.reconciliation.held_len();
                let strong = content_owners(&fixture.world);
                let delivery = fixture
                    .reconciliation
                    .prepare_at(
                        id(),
                        &fixture.world,
                        fixture.now,
                        (exact - usize::from(short)).into(),
                        cached(case),
                    )
                    .unwrap();
                if short {
                    assert!(delivery.is_none());
                    assert!(fixture.reconciliation.pending.is_none());
                    assert_eq!(fixture.reconciliation.full_builds, 0);
                    assert_eq!(fixture.reconciliation.dirty, before_dirty);
                    assert_eq!(fixture.reconciliation.missing, before_missing);
                    assert_eq!(fixture.reconciliation.holding_boundary(), before_boundary);
                    assert_eq!(fixture.reconciliation.held_len(), before_held);
                    assert_eq!(content_owners(&fixture.world), strong);
                } else {
                    assert!(delivery.is_some());
                    assert_eq!(fixture.reconciliation.full_builds, before_dirty.len());
                    assert_eq!(fixture.reconciliation.payload_bytes(), exact);
                    assert!(fixture.reconciliation.dirty.is_empty());
                }
            }
        }
    }

    // W 在内容扫描前接纳；额度等待保留工作，并在真实接纳批次前保持无批次期限。
    #[test]
    fn workspace_budget_precedes_scanning_without_starting_a_batch_deadline() {
        let mut measured = indivisible_fixture(Case::Full);
        let capacities = workspace_capacities(&mut measured, Case::Full);
        let exact = workspace_owner_bytes(capacities) + ChunkUpdate::planning_extra_bytes();
        for short in [true, false] {
            let mut fixture = indivisible_fixture(Case::Full);
            let dirty = fixture.reconciliation.dirty.clone();
            let missing = fixture.reconciliation.missing.clone();
            let now = fixture.now;
            assert!(
                fixture
                    .reconciliation
                    .prepare_at(
                        id(),
                        &fixture.world,
                        now,
                        (exact - usize::from(short)).into(),
                        cached(Case::Full)
                    )
                    .unwrap()
                    .is_none()
            );
            assert_eq!(
                fixture.reconciliation.take_snapshot_checks(),
                usize::from(!short)
            );
            assert_eq!(fixture.reconciliation.full_builds, 0);
            assert_eq!(fixture.reconciliation.dirty, dirty);
            assert_eq!(fixture.reconciliation.missing, missing);
            assert!(
                fixture
                    .reconciliation
                    .prepare_at(
                        id(),
                        &fixture.world,
                        now + Duration::from_secs(2),
                        (exact - 1).into(),
                        cached(Case::Full)
                    )
                    .unwrap()
                    .is_none()
            );
            assert!(
                !fixture
                    .reconciliation
                    .batch_timed_out(now + Duration::from_secs(50), Duration::from_secs(5))
            );
            let admitted = now + Duration::from_secs(50);
            let delivery = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    admitted,
                    usize::MAX.into(),
                    cached(Case::Full),
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                fixture.reconciliation.pending.as_ref().unwrap().started,
                admitted
            );
            assert!(
                !fixture
                    .reconciliation
                    .batch_timed_out(admitted + Duration::from_secs(4), Duration::from_secs(5))
            );
            assert!(
                fixture
                    .reconciliation
                    .batch_timed_out(admitted + Duration::from_secs(5), Duration::from_secs(5))
            );
            drop(delivery);
        }
    }

    fn exit_fixture() -> Fixture {
        let mut fixture = fixture(2, 2);
        acknowledge_initial(&mut fixture);
        fixture
            .reconciliation
            .change_range(Some(&range(0, 1)), &range(1, 1));
        fixture
    }

    // 纯退出没有 dirty，仍先接纳退出与候选维护工作区，并计两份退出 manifest 目录。
    #[test]
    fn exit_only_batches_reserve_workspace_and_both_manifest_directories() {
        let mut measured = exit_fixture();
        assert_eq!(measured.reconciliation.dirty.len(), 0);
        let capacities = workspace_capacities(&mut measured, Case::Full);
        assert_eq!(capacities, [0, 2, 1]);
        let work = workspace_owner_bytes(capacities);
        let delivery = measured
            .reconciliation
            .prepare_at(
                id(),
                &measured.world,
                measured.now,
                usize::MAX.into(),
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        let pending = measured.reconciliation.pending.as_ref().unwrap();
        let costs = owner_costs(pending, &delivery, capacities);
        assert_eq!(reservation_parts(pending.reservation), costs);
        assert_eq!(costs[0], 0);
        assert_eq!(costs[2], 0);
        assert_eq!(pending.manifest.required(), &[]);
        assert_eq!(pending.manifest.unmaintained(), &[key(0)]);
        let InitialMessage::Manifest(sent) = &delivery.initial_items().next().unwrap().message
        else {
            panic!("退出清单");
        };
        assert_ne!(
            pending.manifest.unmaintained().as_ptr(),
            sent.unmaintained().as_ptr()
        );
        for limit in [work - 1, work, costs[5] - 1] {
            let mut fixture = exit_fixture();
            let boundary = fixture.reconciliation.holding_boundary();
            assert!(
                fixture
                    .reconciliation
                    .prepare_at(
                        id(),
                        &fixture.world,
                        fixture.now,
                        limit.into(),
                        cached(Case::Full)
                    )
                    .unwrap()
                    .is_none()
            );
            assert_eq!(fixture.reconciliation.exits, HashSet::from([key(0)]));
            assert_eq!(fixture.reconciliation.holding_boundary(), boundary);
            assert_eq!(fixture.reconciliation.take_snapshot_checks(), 0);
            assert_eq!(fixture.reconciliation.full_builds, 0);
        }
        let mut fixture = exit_fixture();
        assert!(
            fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    fixture.now,
                    costs[5].into(),
                    cached(Case::Full)
                )
                .unwrap()
                .is_some()
        );
    }

    // Full、Patch 和 Cache 使用同一批准距离序列，manifest 的规范键序和冻结目标索引独立保持。
    #[test]
    fn full_patch_and_cache_members_share_the_frozen_distance_sequence() {
        let mut fixture = fixture(4, 2);
        acknowledge_initial(&mut fixture);
        edit(&mut fixture.world, key(0), 200);
        fixture.reconciliation.changes(HashSet::from([key(0)]));
        fixture
            .reconciliation
            .change_range(Some(&range(0, 1)), &range(0, 3));
        let approval = net::InterestApproval::from_request(
            id(),
            net::InterestRequest::new(
                net::InterestVersion::new(NonZeroU64::new(2).unwrap()),
                key(3),
                3,
                0,
                0,
                0,
                net::InterestCapacity::new(128, 128, 128),
            ),
            3,
            0,
        )
        .unwrap();
        let PreparationOutcome::Admitted(delivery) = fixture
            .reconciliation
            .prepare(
                approval,
                &fixture.world,
                usize::MAX.into(),
                Duration::from_secs(5),
                &mut || fixture.now,
                |key, _| key == self::key(2),
            )
            .unwrap()
        else {
            panic!("混合编码冻结批次");
        };
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        assert_eq!(pending.manifest.approval(), approval);
        assert_eq!(pending.manifest.required(), &[key(0), key(2), key(3)]);
        let messages = delivery
            .initial_items()
            .map(|item| &item.message)
            .collect::<Vec<_>>();
        assert!(matches!(messages[0], InitialMessage::Manifest(_)));
        assert!(
            matches!(messages[1], InitialMessage::Payload(result) if result.update.key() == key(3) && result.update.base().is_none())
        );
        assert!(matches!(messages[2], InitialMessage::Cached(target) if target.key() == key(2)));
        assert!(
            matches!(messages[3], InitialMessage::Payload(result) if result.update.key() == key(0) && result.update.base().is_some())
        );
    }

    // 新成员按有限窗口逐批进入 M，未选驻留成员和未驻留成员的责任分别保留。
    #[test]
    fn new_members_fill_in_bounded_windows_without_losing_unselected_work() {
        let single = fixture_costs(&mut fixture(1, 1), Case::Full)[5];
        let limit = single + 20 * size_of::<ChunkKey>();
        let mut fixture = fixture(8, 10);
        let mut adopted = HashSet::new();
        for _ in 0..8 {
            let previous = fixture.reconciliation.holding_boundary();
            let delivery = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    fixture.now,
                    PreparationCapacity {
                        available: limit,
                        total: limit,
                    },
                    cached(Case::Full),
                )
                .unwrap()
                .unwrap();
            let pending = fixture.reconciliation.pending.as_ref().unwrap();
            assert_eq!(pending.manifest.required().len(), 1);
            let selected = pending.manifest.required()[0];
            let batch = pending.manifest.id();
            assert!(!adopted.contains(&selected));
            assert!(selected.coords()[0] < 8);
            let capacities = [1, adopted.len() + 1, 0];
            let costs = owner_costs(pending, &delivery, capacities);
            assert_eq!(reservation_parts(pending.reservation), costs);
            assert!(costs[5] <= limit);
            assert_eq!(fixture.reconciliation.holding_boundary(), previous);
            assert_eq!(
                fixture.reconciliation.take_snapshot_checks(),
                1 + 2 * usize::from(adopted.is_empty())
            );
            adopted.insert(selected);
            let remaining = (0..8)
                .map(key)
                .filter(|key| !adopted.contains(key))
                .collect();
            assert_eq!(fixture.reconciliation.dirty, remaining);
            assert!(fixture.reconciliation.missing.contains(&key(8)));
            assert!(fixture.reconciliation.missing.contains(&key(9)));
            drop(delivery);
            fixture
                .reconciliation
                .acknowledge_at(batch, false, &[], 16, fixture.now)
                .unwrap();
            assert_eq!(fixture.reconciliation.missing.len(), 10 - adopted.len());
        }
        assert_eq!(adopted.len(), 8);
        assert!(fixture.reconciliation.dirty.is_empty());
        assert_eq!(
            fixture.reconciliation.missing,
            HashSet::from([key(8), key(9)])
        );
        let bounds =
            VoxelBox::new(key(0).origin(), RegionId::from(key(9)).max_inclusive()).unwrap();
        fixture
            .world
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                world::InterestOrder::RangeMidpoint,
            )
            .unwrap();
        for job in fixture.world.load_requests(2).unwrap() {
            fixture.world.complete(job.run(&mut ())).unwrap();
        }
        fixture
            .reconciliation
            .changes(HashSet::from([key(8), key(9)]));
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                PreparationCapacity {
                    available: limit,
                    total: limit,
                },
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        assert_eq!(pending.manifest.required().len(), 1);
        assert!(matches!(pending.manifest.required()[0].coords()[0], 8 | 9));
        assert_eq!(fixture.reconciliation.dirty.len(), 1);
        assert!(delivery.owned_bytes() > 0);
    }

    // 有限稳定需求的总填充时间可以超过批次时长，每批均有独立起点并最终收敛到完整 H/M。
    #[test]
    fn finite_window_fill_converges_even_when_total_loading_exceeds_batch_age() {
        let single = fixture_costs(&mut fixture(1, 1), Case::Full)[5];
        let limit = single + 16 * size_of::<ChunkKey>();
        let mut fixture = fixture(8, 8);
        for step in 0..8 {
            let at = fixture.now + Duration::from_secs(step);
            let delivery = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    at,
                    PreparationCapacity {
                        available: limit,
                        total: limit,
                    },
                    cached(Case::Full),
                )
                .unwrap()
                .unwrap();
            let pending = fixture.reconciliation.pending.as_ref().unwrap();
            assert_eq!(pending.started, at);
            assert_eq!(pending.manifest.required().len(), 1);
            let batch = pending.manifest.id();
            drop(delivery);
            fixture
                .reconciliation
                .acknowledge_at(batch, false, &[], 16, at + Duration::from_millis(500))
                .unwrap();
        }
        let confirmed = fixture.reconciliation.confirmed.as_ref().unwrap();
        assert_eq!(confirmed.maintained.len(), 8);
        assert_eq!(confirmed.at, fixture.world.published_at());
        assert_eq!(fixture.reconciliation.held_len(), 8);
        assert!(fixture.reconciliation.missing.is_empty());
        assert!(fixture.reconciliation.dirty.is_empty());
        for entry in fixture.reconciliation.holding_entries().unwrap() {
            let Lookup::Known(snapshot) = fixture.world.snapshot_ref(entry.key) else {
                panic!("完整驻留目标");
            };
            assert_eq!(entry.revision, snapshot.revision_id());
            assert_eq!(entry.observed, confirmed.at);
        }
    }

    // 材化使用 B 接纳后的单一起点，到界后丢弃未发布对象，原确认和工作责任保持完整。
    #[test]
    fn construction_time_is_charged_to_the_admitted_batch_before_publication() {
        let max_age = Duration::from_secs(5);
        for boundary in 0..3 {
            let mut fixture = fixture(1, 1);
            let dirty = fixture.reconciliation.dirty.clone();
            let owners = content_owners(&fixture.world);
            let started = fixture.now + max_age * 10;
            let elapsed = match boundary {
                0 => max_age.checked_sub(Duration::from_nanos(1)).unwrap(),
                1 => max_age,
                _ => max_age + Duration::from_nanos(1),
            };
            let mut samples = 0;
            let mut clock = || {
                samples += 1;
                if samples == 1 {
                    started
                } else {
                    started + elapsed
                }
            };
            let result = fixture.reconciliation.prepare(
                crate::tests::support::approval(id()),
                &fixture.world,
                usize::MAX.into(),
                max_age,
                &mut clock,
                cached(Case::Full),
            );
            assert_eq!(samples, 2);
            if boundary == 0 {
                assert!(matches!(result, Ok(PreparationOutcome::Admitted(_))));
                assert_eq!(
                    fixture.reconciliation.pending.as_ref().unwrap().started,
                    started
                );
            } else {
                assert!(matches!(result, Err(DisconnectReason::TimedOut)));
                assert!(fixture.reconciliation.pending.is_none());
                assert!(fixture.reconciliation.confirmed.is_none());
                assert_eq!(fixture.reconciliation.dirty, dirty);
                assert_eq!(content_owners(&fixture.world), owners);
            }
        }
    }

    // NotReady 和 W 不足各有明确结果，二者都在批次接纳前保持无时钟和无重载荷。
    #[test]
    fn readiness_and_workspace_waiting_do_not_sample_a_batch_start() {
        for not_ready in [false, true] {
            let mut fixture = fixture(1, 2);
            if not_ready {
                fixture
                    .reconciliation
                    .change_range(Some(&range(0, 1)), &range(1, 1));
            }
            let mut samples = 0;
            let mut clock = || {
                samples += 1;
                fixture.now
            };
            let result = fixture.reconciliation.prepare(
                crate::tests::support::approval(id()),
                &fixture.world,
                PreparationCapacity {
                    available: 0,
                    total: 1_000_000,
                },
                Duration::from_secs(5),
                &mut clock,
                |_, _| panic!("资格或 W 等待前没有内容指纹"),
            );
            if not_ready {
                assert!(matches!(result, Ok(PreparationOutcome::NotReady)));
            } else {
                assert!(matches!(result, Ok(PreparationOutcome::Waiting { needed }) if needed > 0));
            }
            assert_eq!(samples, 0);
            assert_eq!(fixture.reconciliation.full_builds, 0);
            assert!(fixture.reconciliation.pending.is_none());
            let bounds =
                VoxelBox::new(key(0).origin(), RegionId::from(key(1)).max_inclusive()).unwrap();
            fixture
                .world
                .set_interest(
                    InterestId(1),
                    bounds,
                    bounds,
                    0,
                    world::InterestOrder::RangeMidpoint,
                )
                .unwrap();
            for job in fixture.world.load_requests(2).unwrap() {
                fixture.world.complete(job.run(&mut ())).unwrap();
            }
            fixture.reconciliation.changes(HashSet::from([key(1)]));
            let later = fixture.now + Duration::from_secs(50);
            let delivery = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    later,
                    usize::MAX.into(),
                    cached(Case::Full),
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                fixture.reconciliation.pending.as_ref().unwrap().started,
                later
            );
            assert!(
                !fixture
                    .reconciliation
                    .batch_timed_out(later + Duration::from_secs(4), Duration::from_secs(5))
            );
            drop(delivery);
        }
    }

    // 未选成员不占 PlanEntry；只有窗口 W 被接纳后才扫描目标身份，B 拒绝保留全部工作。
    #[test]
    fn workspace_is_reserved_only_for_the_selected_window() {
        let work = workspace_owner_bytes([1, 1, 0]) + ChunkUpdate::planning_extra_bytes();
        assert!(work < workspace_owner_bytes([8, 8, 0]) + ChunkUpdate::planning_extra_bytes());
        for short in [true, false] {
            let mut fixture = fixture(8, 8);
            let dirty = fixture.reconciliation.dirty.clone();
            let missing = fixture.reconciliation.missing.clone();
            let owners = content_owners(&fixture.world);
            let mut scans = 0;
            let delivery = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    fixture.now,
                    PreparationCapacity {
                        available: work - usize::from(short),
                        total: usize::MAX,
                    },
                    |_, _| {
                        scans += 1;
                        false
                    },
                )
                .unwrap();
            assert!(delivery.is_none());
            assert_eq!(scans, usize::from(!short));
            assert_eq!(fixture.reconciliation.take_snapshot_checks(), scans);
            assert_eq!(fixture.reconciliation.full_builds, 0);
            assert_eq!(fixture.reconciliation.dirty, dirty);
            assert_eq!(fixture.reconciliation.missing, missing);
            assert_eq!(content_owners(&fixture.world), owners);
        }
    }

    // 已采用成员的必要变化共享一个切点；额度只够不可拆部分时，新成员继续等待。
    #[test]
    fn maintained_changes_remain_atomic_while_new_members_wait() {
        let exact = case_costs(Case::Patch)[5];
        for short in [true, false] {
            let mut fixture = fixture(3, 2);
            acknowledge_initial(&mut fixture);
            for x in 0..2 {
                edit(&mut fixture.world, key(x), 200);
            }
            fixture
                .reconciliation
                .changes(HashSet::from([key(0), key(1)]));
            fixture
                .reconciliation
                .change_range(Some(&range(0, 1)), &range(0, 2));
            let boundary = fixture.reconciliation.holding_boundary();
            let dirty = fixture.reconciliation.dirty.clone();
            let delivery = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    fixture.now,
                    PreparationCapacity {
                        available: exact - usize::from(short),
                        total: exact,
                    },
                    cached(Case::Patch),
                )
                .unwrap();
            assert_eq!(fixture.reconciliation.holding_boundary(), boundary);
            if short {
                assert!(delivery.is_none());
                assert_eq!(fixture.reconciliation.full_builds, 0);
                assert_eq!(fixture.reconciliation.dirty, dirty);
                continue;
            }
            let delivery = delivery.unwrap();
            let pending = fixture.reconciliation.pending.as_ref().unwrap();
            assert_eq!(pending.manifest.required(), &[key(0), key(1)]);
            assert_eq!(
                pending.manifest.change().target(),
                fixture.world.published_at()
            );
            assert_eq!(fixture.reconciliation.dirty, HashSet::from([key(2)]));
            let batch = pending.manifest.id();
            drop(delivery);
            fixture
                .reconciliation
                .acknowledge_at(batch, false, &[], 16, fixture.now)
                .unwrap();
            let refill = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    fixture.now,
                    PreparationCapacity {
                        available: exact,
                        total: exact,
                    },
                    cached(Case::Full),
                )
                .unwrap()
                .unwrap();
            let pending = fixture.reconciliation.pending.as_ref().unwrap();
            assert_eq!(pending.manifest.required(), &[key(2)]);
            assert!(
                matches!(pending.manifest.change(), BatchChange::Range { base, target } if base == target)
            );
            assert!(refill.owned_bytes() > 0);
        }
    }

    // 单目标或原 M 的不可拆变化超出总 L 时立即终结，临时空闲不足由既有边界测试验证。
    #[test]
    fn permanently_oversized_indivisible_targets_fail_before_full_construction() {
        for case in [Case::Full, Case::Patch, Case::Cache] {
            let exact = fixture_costs(&mut indivisible_fixture(case), case)[5];
            let mut fixture = indivisible_fixture(case);
            let dirty = fixture.reconciliation.dirty.clone();
            let missing = fixture.reconciliation.missing.clone();
            let boundary = fixture.reconciliation.holding_boundary();
            let owners = content_owners(&fixture.world);
            let result = fixture.reconciliation.prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                PreparationCapacity {
                    available: exact - 1,
                    total: exact - 1,
                },
                cached(case),
            );
            assert!(matches!(result, Err(DisconnectReason::Capacity)));
            assert!(fixture.reconciliation.pending.is_none());
            assert_eq!(fixture.reconciliation.full_builds, 0);
            assert_eq!(fixture.reconciliation.dirty, dirty);
            assert_eq!(fixture.reconciliation.missing, missing);
            assert_eq!(fixture.reconciliation.holding_boundary(), boundary);
            assert_eq!(content_owners(&fixture.world), owners);
        }
    }

    // Full 初发的冻结端只保留描述符，初发 owner 释放后仍可按原目标采用且拒绝 MissingBase。
    #[test]
    fn initial_full_retains_only_descriptors_until_acknowledgement() {
        let mut fixture = case_fixture(Case::Full);
        let owners = content_owners(&fixture.world);
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                usize::MAX.into(),
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        assert!(
            pending
                .targets
                .iter()
                .all(|target| matches!(target, FrozenTarget::InitialFull(_)))
        );
        assert_eq!(pending.reservation.repair, 0);
        let batch = pending.manifest.id();
        let target = pending.targets[0].target();
        let (key, revision) = (target.key(), target.revision());
        let bytes = pending.reservation.total;
        let descriptors = pending
            .targets
            .iter()
            .map(|target| match target {
                FrozenTarget::InitialFull(target) => target.memory_usage().total_bytes(),
                FrozenTarget::Repairable(_) => unreachable!(),
            })
            .sum::<usize>();
        assert_eq!(pending.reservation.frozen, descriptors);
        assert_eq!(content_owners(&fixture.world), owners + 4);
        drop(delivery);
        assert_eq!(content_owners(&fixture.world), owners + 2);
        assert_eq!(fixture.reconciliation.payload_bytes(), bytes);
        assert!(matches!(
            fixture.reconciliation.request_repair(
                batch,
                key,
                revision,
                Duration::from_secs(5),
                &mut || fixture.now
            ),
            Err(DisconnectReason::InvalidRequest)
        ));
        fixture
            .reconciliation
            .acknowledge_at(batch, false, &[], 16, fixture.now)
            .unwrap();
        let held = fixture
            .reconciliation
            .holding_entries()
            .unwrap()
            .find(|entry| entry.key == key)
            .unwrap();
        assert_eq!(held.revision, revision);
        assert_eq!(fixture.reconciliation.payload_bytes(), 0);
        assert_eq!(content_owners(&fixture.world), owners);
    }

    // Patch/Cache 的修复资格继续独占同目标 Full，释放初发 owner 也保留这份必要载荷。
    #[test]
    fn repairable_initial_sources_keep_the_frozen_full_owner() {
        for case in [Case::Patch, Case::Cache] {
            let mut fixture = case_fixture(case);
            let owners = content_owners(&fixture.world);
            let delivery = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    fixture.now,
                    usize::MAX.into(),
                    cached(case),
                )
                .unwrap()
                .unwrap();
            let pending = fixture.reconciliation.pending.as_ref().unwrap();
            assert!(
                pending
                    .targets
                    .iter()
                    .all(|target| matches!(target, FrozenTarget::Repairable(_)))
            );
            assert!(pending.reservation.repair > 0);
            drop(delivery);
            assert_eq!(content_owners(&fixture.world), owners + 2);
        }
    }

    fn check_box<T>(values: impl ExactSizeIterator<Item = T>) {
        let count = values.len();
        let mut exact = ExactVec::new(count).unwrap();
        for value in values {
            exact.push(value).unwrap();
        }
        assert_eq!(exact.capacity(), count);
        let pointer = exact.as_ptr();
        let boxed = exact.into_box().unwrap();
        assert_eq!(boxed.len(), count);
        assert_eq!(boxed.as_ptr(), pointer);
    }

    // 实际计划、冻结、交付与键类型覆盖 0/n 容量，所有 Box 与 Deque 转换都保持已核定容量。
    #[test]
    fn real_batch_types_obey_the_exact_allocation_contract_at_zero_and_nonzero_counts() {
        for count in [0_usize, 1, 3, 9] {
            check_box((0..count).map(|x| PlanEntry {
                key: key(i64::try_from(x).unwrap()),
                inspected: Inspected::Unchanged,
            }));
            check_box((0..count).map(|x| key(i64::try_from(x).unwrap())));
            let fixture = fixture(1, 1);
            let full = ChunkUpdate::full(snapshot(&fixture.world, key(0)));
            check_box(
                (0..count).map(|_| FrozenTarget::InitialFull(Box::new(full.target().clone()))),
            );
            let mut items = ExactVec::new(count).unwrap();
            for _ in 0..count {
                items
                    .push(DeliveryItem::payload(ChunkResult {
                        batch: BatchId::new(id(), NonZeroU64::MIN),
                        update: full.clone(),
                    }))
                    .unwrap();
            }
            let deque = items.into_deque().unwrap();
            assert_eq!(deque.capacity(), count);
        }
        assert!(Workspace::bytes(usize::MAX, 0, 0).is_err());
        assert!(Workspace::bytes(0, usize::MAX, 0).is_err());
        assert!(Workspace::bytes(0, 0, usize::MAX).is_err());
    }
}
