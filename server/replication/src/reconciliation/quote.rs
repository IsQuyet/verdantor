use net::{BatchChange, BatchId, BatchManifest, ChunkResult, InterestApproval, ServerControl};
use space::ChunkKey;
use voxel::MemoryUsage;
use world_state::{ChunkTarget, ChunkUpdate};

use crate::{
    DisconnectReason,
    allocation::ExactVec,
    session::{Delivery, DeliveryItem},
};

use super::{
    materialize::Materialization,
    pending::{FrozenRepair, FrozenTarget, InitialSource, Pending},
    prepare::PlanEntry,
    selection::Selection,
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

#[derive(Clone, Copy)]
pub(super) struct MemberFees {
    pub(super) full_update: MemoryUsage,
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

#[derive(Clone, Copy)]
pub(super) struct BatchShape {
    pub(super) approval: InterestApproval,
    pub(super) id: BatchId,
    pub(super) change: BatchChange,
    pub(super) required: usize,
    pub(super) exits: usize,
    pub(super) maintained: usize,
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

pub(super) fn checked_sum<const N: usize>(values: [usize; N]) -> Result<usize, DisconnectReason> {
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
    checked_sum([
        size_of::<super::prepare::Workspace<'_>>(),
        size_of::<Selection>() * 2,
        size_of::<BatchFees>() * 2,
        size_of::<MemberFees>() * 3,
        ExactVec::<PlanEntry<'_>>::bytes(plans)?,
        ExactVec::<ChunkKey>::bytes(exits)?,
        ExactVec::<ChunkKey>::bytes(candidates)?,
    ])
}

pub(super) fn planning_extra(dirty: usize) -> usize {
    if dirty == 0 {
        0
    } else {
        ChunkUpdate::planning_extra_bytes()
    }
}
