use std::time::{Duration, Instant};

use net::{BatchId, BatchManifest};
use space::ChunkKey;
use world_state::{ChunkBase, ChunkRevisionId, ChunkUpdate};

use crate::DisconnectReason;

use super::{quote::BatchReservation, state::Reconciliation};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RepairState {
    Unrequested,
    Queued,
    Sent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InitialSource {
    Full,
    Patch(ChunkBase),
    Cache,
}

pub(super) enum FrozenTarget {
    InitialFull(Box<world_state::ChunkTarget>),
    Repairable(Box<FrozenRepair>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RepairSource {
    Patch(ChunkBase),
    Cache,
}

pub(super) struct FrozenRepair {
    pub(super) full: ChunkUpdate,
    pub(super) initial: RepairSource,
    pub(super) repair: RepairState,
}

impl FrozenTarget {
    pub(super) fn target(&self) -> &world_state::ChunkTarget {
        match self {
            Self::InitialFull(target) => target,
            Self::Repairable(repair) => repair.full.target(),
        }
    }

    pub(super) fn initial(&self) -> InitialSource {
        match self {
            Self::InitialFull(_) => InitialSource::Full,
            Self::Repairable(repair) => match repair.initial {
                RepairSource::Patch(base) => InitialSource::Patch(base),
                RepairSource::Cache => InitialSource::Cache,
            },
        }
    }

    pub(super) fn memory_usage(&self) -> voxel::MemoryUsage {
        match self {
            Self::InitialFull(target) => target.memory_usage(),
            Self::Repairable(repair) => repair.full.memory_usage(),
        }
    }

    pub(super) fn queued(&self) -> bool {
        matches!(self, Self::Repairable(repair) if repair.repair == RepairState::Queued)
    }

    #[cfg(test)]
    pub(super) fn repair_state(&self) -> RepairState {
        match self {
            Self::InitialFull(_) => RepairState::Unrequested,
            Self::Repairable(repair) => repair.repair,
        }
    }
}

pub(super) struct Pending {
    pub(super) manifest: BatchManifest,
    pub(super) maintained: Box<[ChunkKey]>,
    pub(super) targets: Box<[FrozenTarget]>,
    // 额度保守保留至 Installed 或退役，发送接纳不借出修复阶段资格。
    pub(super) reservation: BatchReservation,
    pub(super) started: Instant,
}

impl Pending {
    pub(super) fn timed_out(&self, now: Instant, max_age: Duration) -> bool {
        now.saturating_duration_since(self.started) >= max_age
    }

    fn target_index(&self, key: ChunkKey) -> Option<usize> {
        self.targets
            .binary_search_by_key(&(key.space().0, key.coords()), |target| {
                (
                    target.target().key().space().0,
                    target.target().key().coords(),
                )
            })
            .ok()
    }
}

impl Reconciliation {
    pub(crate) fn payload_bytes(&self) -> usize {
        self.pending
            .as_ref()
            .map_or(0, |pending| pending.reservation.total)
    }

    pub(crate) fn request_repair(
        &mut self,
        batch: BatchId,
        key: ChunkKey,
        revision: ChunkRevisionId,
        max_age: Duration,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        let pending = self
            .pending
            .as_mut()
            .filter(|pending| pending.manifest.id() == batch)
            .ok_or(DisconnectReason::InvalidRequest)?;
        let index = pending
            .target_index(key)
            .ok_or(DisconnectReason::InvalidRequest)?;
        let target = &pending.targets[index];
        if target.initial() == InitialSource::Full || target.target().revision() != revision {
            return Err(DisconnectReason::InvalidRequest);
        }
        if pending.timed_out(clock(), max_age) {
            return Err(DisconnectReason::TimedOut);
        }
        let FrozenTarget::Repairable(repair) = &mut pending.targets[index] else {
            return Err(DisconnectReason::DeliveryInvariant(
                "修复资格与冻结 owner 不一致",
            ));
        };
        if repair.repair == RepairState::Unrequested {
            repair.repair = RepairState::Queued;
        }
        Ok(())
    }

    // 调用方保证初发 owner 及其全部容量已释放，才可取得唯一的物化修复。
    pub(crate) fn next_repair(&self) -> Option<net::ChunkResult> {
        let pending = self.pending.as_ref()?;
        let repair = pending.targets.iter().find_map(|target| match target {
            FrozenTarget::Repairable(repair) if repair.repair == RepairState::Queued => {
                Some(repair)
            }
            _ => None,
        })?;
        Some(net::ChunkResult {
            batch: pending.manifest.id(),
            update: repair.full.clone(),
        })
    }

    pub(crate) fn check_repair_bytes(&self, bytes: usize) -> Result<(), DisconnectReason> {
        if self
            .pending
            .as_ref()
            .is_none_or(|pending| bytes > pending.reservation.repair)
        {
            return Err(DisconnectReason::DeliveryInvariant(
                "物化修复超出预留阶段费用",
            ));
        }
        Ok(())
    }

    pub(crate) fn repair_sent(&mut self, key: ChunkKey) -> Result<(), DisconnectReason> {
        let pending = self
            .pending
            .as_mut()
            .ok_or(DisconnectReason::DeliveryInvariant(
                "修复接纳时缺少冻结批次",
            ))?;
        let index = pending
            .target_index(key)
            .ok_or(DisconnectReason::DeliveryInvariant(
                "修复接纳时缺少冻结成员",
            ))?;
        let FrozenTarget::Repairable(repair) = &mut pending.targets[index] else {
            return Err(DisconnectReason::DeliveryInvariant("Full 初发不持有修复槽"));
        };
        if repair.repair != RepairState::Queued {
            return Err(DisconnectReason::DeliveryInvariant(
                "修复接纳时意图状态不匹配",
            ));
        }
        repair.repair = RepairState::Sent;
        Ok(())
    }
}
