use std::sync::Arc;

use net::{BatchChange, BatchId, InterestApproval};
use space::ChunkKey;
use voxel::Lookup;
use world::Residency;
use worldgen::Generator;

use crate::DisconnectReason;

use super::{
    pending::InitialSource,
    quote::{BatchFees, BatchShape, MemberFees, planning_extra, quote_costs, workspace_bytes},
    state::Reconciliation,
};

/// 总限额与当前空闲额度分开，区分永久无法构造与等待其他在途批次退还额度。
#[derive(Clone, Copy)]
pub(crate) struct PreparationCapacity {
    pub(crate) available: usize,
    pub(crate) total: usize,
}

#[cfg(test)]
impl From<usize> for PreparationCapacity {
    fn from(available: usize) -> Self {
        Self {
            available,
            total: usize::MAX,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreparationReadiness {
    Idle,
    NotReady,
    Ready,
}

/// 只标识工作事实的代际，不持有快照、计划或载荷。
#[derive(Clone)]
pub(crate) struct PreparationStamp(Arc<()>);

#[derive(Clone, Copy)]
pub(super) struct Selection {
    pub(super) atomic: usize,
    pub(super) optional: usize,
    pub(super) candidates: usize,
}

pub(super) enum WindowSelection {
    Selected(Selection),
    Waiting { needed: usize },
}

impl Selection {
    pub(super) fn plans(self) -> Result<usize, DisconnectReason> {
        self.atomic
            .checked_add(self.optional)
            .ok_or(DisconnectReason::DeliveryInvariant("窗口计划数溢出"))
    }
}

impl Reconciliation {
    /// 将未知新成员的检查责任交给 missing 与世界通知，资格检查不分配或计算指纹。
    pub(crate) fn preparation_readiness<G: Generator + 'static>(
        &mut self,
        residency: &Residency<G>,
    ) -> PreparationReadiness {
        if self.pending.is_some() {
            return PreparationReadiness::Idle;
        }
        if !self.blocked.is_empty() {
            return PreparationReadiness::NotReady;
        }
        let confirmed = self.confirmed.as_ref();
        let mut blocked = false;
        self.dirty.retain(|key| {
            if matches!(residency.snapshot_ref(*key), Lookup::Known(_)) {
                return true;
            }
            if confirmed.is_some_and(|previous| previous.maintained.contains(key)) {
                blocked = true;
                return true;
            }
            #[cfg(test)]
            {
                self.snapshot_checks += 1;
            }
            false
        });
        if self.dirty.is_empty() {
            self.dirty = std::collections::HashSet::new();
        }
        if blocked {
            return PreparationReadiness::NotReady;
        }
        if self
            .confirmed
            .as_ref()
            .is_some_and(|previous| previous.at != residency.published_at())
            || !self.dirty.is_empty()
            || !self.exits.is_empty()
            || (self.confirmed.is_none() && self.desired.is_empty())
        {
            PreparationReadiness::Ready
        } else if self.missing.is_empty() {
            PreparationReadiness::Idle
        } else {
            PreparationReadiness::NotReady
        }
    }

    pub(crate) fn preparation_stamp(&self) -> PreparationStamp {
        PreparationStamp(Arc::clone(&self.work_revision))
    }

    pub(crate) fn matches_preparation(&self, stamp: &PreparationStamp) -> bool {
        Arc::ptr_eq(&self.work_revision, &stamp.0)
    }

    pub(super) fn select_window<G: Generator + 'static>(
        &self,
        approval: InterestApproval,
        residency: &Residency<G>,
        capacity: PreparationCapacity,
    ) -> Result<WindowSelection, DisconnectReason> {
        if capacity.available > capacity.total {
            return Err(DisconnectReason::DeliveryInvariant(
                "空闲预留超过连接总限额",
            ));
        }
        let maintained = self
            .confirmed
            .as_ref()
            .map_or(0, |previous| previous.maintained.len());
        let mut selection = Selection {
            atomic: 0,
            optional: 0,
            candidates: maintained,
        };
        let mut fees = BatchFees::default();
        for &key in &self.dirty {
            if !self.was_maintained(key) {
                continue;
            }
            selection.atomic = selection
                .atomic
                .checked_add(1)
                .ok_or(DisconnectReason::DeliveryInvariant("不可拆计划数溢出"))?;
            let Lookup::Known(snapshot) = residency.snapshot_ref(key) else {
                return Err(DisconnectReason::DeliveryInvariant(
                    "可服务准备包含未知必要成员",
                ));
            };
            let base = self.effective_base(key);
            if base
                .is_some_and(|base| snapshot.brick_changes().since(base.observed.seq()) == [0; 3])
            {
                continue;
            }
            fees.push(match base {
                Some(base) => MemberFees::new(snapshot, InitialSource::Patch(base))?,
                None => MemberFees::unbound(snapshot)?,
            })?;
        }
        let work = self.window_workspace(selection)?;
        if work > capacity.available {
            return waiting(work, capacity.total);
        }
        if (selection.atomic > 0 || !self.exits.is_empty())
            && self.window_quote(approval, residency, selection, fees)? > capacity.available
        {
            // 实际身份报价可能小于保守 Full/Cache 上界，仍允许预览不可拆部分。
            return Ok(WindowSelection::Selected(selection));
        }
        for &key in &self.dirty {
            if self.was_maintained(key) {
                continue;
            }
            let Lookup::Known(snapshot) = residency.snapshot_ref(key) else {
                continue;
            };
            let mut candidate = selection;
            candidate.optional = candidate
                .optional
                .checked_add(1)
                .ok_or(DisconnectReason::DeliveryInvariant("可分成员数溢出"))?;
            candidate.candidates = maintained
                .checked_add(candidate.optional)
                .ok_or(DisconnectReason::DeliveryInvariant("窗口维护规模溢出"))?;
            let work = self.window_workspace(candidate)?;
            if work > capacity.available {
                if selection.optional == 0 && fees.required == 0 && self.exits.is_empty() {
                    return waiting(work, capacity.total);
                }
                break;
            }
            let mut candidate_fees = fees;
            let base = self.effective_base(key);
            candidate_fees.push(match base {
                Some(base) => MemberFees::new(snapshot, InitialSource::Patch(base))?,
                None => MemberFees::unbound(snapshot)?,
            })?;
            if self.window_quote(approval, residency, candidate, candidate_fees)?
                > capacity.available
            {
                if selection.optional == 0 && fees.required == 0 && self.exits.is_empty() {
                    // 单个目标保守上界过大时计算真实缓存身份，避免拒绝实际可容纳的描述符交付。
                    selection = candidate;
                }
                break;
            }
            selection = candidate;
            fees = candidate_fees;
        }
        Ok(WindowSelection::Selected(selection))
    }

    pub(super) fn was_maintained(&self, key: ChunkKey) -> bool {
        self.confirmed
            .as_ref()
            .is_some_and(|previous| previous.maintained.contains(&key))
    }

    fn window_workspace(&self, selection: Selection) -> Result<usize, DisconnectReason> {
        let plans = selection.plans()?;
        workspace_bytes(plans, self.exits.len(), selection.candidates)?
            .checked_add(planning_extra(plans))
            .ok_or(DisconnectReason::DeliveryInvariant("窗口工作区费用溢出"))
    }

    fn window_quote<G: Generator + 'static>(
        &self,
        approval: InterestApproval,
        residency: &Residency<G>,
        selection: Selection,
        fees: BatchFees,
    ) -> Result<usize, DisconnectReason> {
        let plans = selection.plans()?;
        let maintained = selection.candidates.checked_sub(self.exits.len()).ok_or(
            DisconnectReason::DeliveryInvariant("退出集合超出原维护集合"),
        )?;
        let shape = BatchShape {
            id: BatchId::new(approval.subscription(), std::num::NonZeroU64::MIN),
            approval,
            change: BatchChange::Snapshot {
                at: residency.published_at(),
            },
            required: fees.required,
            exits: self.exits.len(),
            maintained,
        };
        quote_costs(
            fees,
            shape,
            workspace_bytes(plans, self.exits.len(), selection.candidates)?,
            plans,
        )
        .map(|quote| quote.total)
    }
}

fn waiting(needed: usize, total: usize) -> Result<WindowSelection, DisconnectReason> {
    if needed > total {
        Err(DisconnectReason::Capacity)
    } else {
        Ok(WindowSelection::Waiting { needed })
    }
}
