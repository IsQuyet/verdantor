use std::time::Instant;

use net::{BatchId, BatchManifest, ChunkResult};
use space::ChunkKey;
use world_state::ChunkUpdate;

use crate::{
    DisconnectReason,
    allocation::ExactVec,
    session::{Delivery, DeliveryItem},
};

use super::{
    pending::{FrozenRepair, FrozenTarget, InitialSource, Pending, RepairSource, RepairState},
    prepare::{Inspected, Workspace},
    quote::{BatchReservation, BatchShape, checked_sum},
};

/// 此对象只持有最终容器的临时包装，堆容量已分别计入 F/I/metadata。
pub(super) struct Materialization {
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

pub(super) fn materialize(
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
