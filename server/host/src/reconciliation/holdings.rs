use std::{collections::HashSet, sync::Arc};

use imbl::{HashMap as PersistentMap, HashSet as PersistentSet};
use net::{HoldingBoundary, HoldingEntry};
use space::ChunkKey;
use world_state::{ChunkRevisionId, CommitPoint};

use crate::DisconnectReason;

use super::state::Reconciliation;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HeldQualification {
    Acknowledged,
    ClaimOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Held {
    pub(super) revision: ChunkRevisionId,
    // 活跃项的观察点由 Confirmed 持有，此槽只在退出缓存后作为观察事实。
    pub(super) cached_observed: CommitPoint,
    pub(super) qualification: HeldQualification,
}

impl Held {
    pub(super) fn entry(
        &self,
        key: ChunkKey,
        maintained: &PersistentSet<ChunkKey>,
        at: CommitPoint,
    ) -> HoldingEntry {
        HoldingEntry {
            key,
            revision: self.revision,
            observed: if maintained.contains(&key) {
                at
            } else {
                self.cached_observed
            },
        }
    }
}

/// 固定同一确认边界的完整 H 和 M，只共享持久集合根，逐项投影观察事实。
pub(crate) struct HoldingEntries {
    held: <PersistentMap<ChunkKey, Held> as IntoIterator>::IntoIter,
    maintained: PersistentSet<ChunkKey>,
    at: CommitPoint,
    retirement: Option<<PersistentSet<ChunkKey> as IntoIterator>::IntoIter>,
}

impl HoldingEntries {
    pub(crate) fn retire_step(&mut self, work: usize) -> bool {
        for _ in 0..work {
            if self.held.next().is_some() {
                continue;
            }
            let maintained = self
                .retirement
                .get_or_insert_with(|| std::mem::take(&mut self.maintained).into_iter());
            if maintained.next().is_none() {
                break;
            }
        }
        self.held.len() == 0
            && self.retirement.as_ref().map_or_else(
                || self.maintained.is_empty(),
                |maintained| maintained.len() == 0,
            )
    }
}

impl Iterator for HoldingEntries {
    type Item = HoldingEntry;

    fn next(&mut self) -> Option<Self::Item> {
        self.held
            .next()
            .map(|(key, held)| held.entry(key, &self.maintained, self.at))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.held.size_hint()
    }
}

impl ExactSizeIterator for HoldingEntries {}

/// 分预算接收 H 并构造派生工作，安装前始终保留旧权威事实。
pub(crate) struct HoldingReplacement {
    boundary: HoldingBoundary,
    work_revision: Arc<()>,
    held_limit: usize,
    previous: Option<ChunkKey>,
    pub(super) original: PersistentMap<ChunkKey, Held>,
    pub(super) maintained: PersistentSet<ChunkKey>,
    pub(super) desired: <PersistentSet<ChunkKey> as IntoIterator>::IntoIter,
    held: PersistentMap<ChunkKey, Held>,
    dirty: HashSet<ChunkKey>,
    missing: HashSet<ChunkKey>,
    processing: bool,
    ready: bool,
    retirement: Option<HoldingRetirement>,
}

impl HoldingReplacement {
    pub(crate) fn push(&mut self, entry: HoldingEntry) -> Result<(), DisconnectReason> {
        if self.processing {
            return Err(DisconnectReason::InvalidRequest);
        }
        if self.held.len() >= self.held_limit {
            return Err(DisconnectReason::Capacity);
        }
        if self.previous.is_some_and(|key| {
            (key.space().0, key.coords()) >= (entry.key.space().0, entry.key.coords())
        }) || entry.observed.run() != self.boundary.at().run()
            || entry.observed.seq().value() > self.boundary.at().seq().value()
            || (self.maintained.contains(&entry.key) && entry.observed != self.boundary.at())
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        let acknowledged = self.original.get(&entry.key).is_some_and(|held| {
            held.qualification == HeldQualification::Acknowledged
                && held.entry(entry.key, &self.maintained, self.boundary.at()) == entry
        });
        self.held.insert(
            entry.key,
            Held {
                revision: entry.revision,
                cached_observed: entry.observed,
                qualification: if acknowledged {
                    HeldQualification::Acknowledged
                } else {
                    HeldQualification::ClaimOnly
                },
            },
        );
        self.previous = Some(entry.key);
        Ok(())
    }

    pub(crate) fn retire_step(&mut self, work: usize) -> bool {
        self.processing = true;
        if self.retirement.is_none() {
            let held = std::mem::take(&mut self.held);
            let dirty = std::mem::take(&mut self.dirty);
            let missing = std::mem::take(&mut self.missing);
            self.retirement = Some(HoldingRetirement {
                held: held.into_iter(),
                original: std::mem::take(&mut self.original).into_iter(),
                maintained: std::mem::take(&mut self.maintained).into_iter(),
                desired: std::mem::replace(&mut self.desired, PersistentSet::new().into_iter()),
                dirty: dirty.into_iter(),
                missing: missing.into_iter(),
            });
        }
        self.retirement
            .as_mut()
            .is_some_and(|retirement| retirement.advance(work))
    }
}

/// 持有被替换的旧集合，逐预算释放最后一个共享根下的节点与工作项。
pub(crate) struct HoldingRetirement {
    held: <PersistentMap<ChunkKey, Held> as IntoIterator>::IntoIter,
    original: <PersistentMap<ChunkKey, Held> as IntoIterator>::IntoIter,
    maintained: <PersistentSet<ChunkKey> as IntoIterator>::IntoIter,
    desired: <PersistentSet<ChunkKey> as IntoIterator>::IntoIter,
    dirty: std::collections::hash_set::IntoIter<ChunkKey>,
    missing: std::collections::hash_set::IntoIter<ChunkKey>,
}

impl HoldingRetirement {
    pub(crate) fn advance(&mut self, work: usize) -> bool {
        for _ in 0..work {
            if self.held.next().is_none()
                && self.original.next().is_none()
                && self.maintained.next().is_none()
                && self.desired.next().is_none()
                && self.dirty.next().is_none()
                && self.missing.next().is_none()
            {
                break;
            }
        }
        self.held.len() == 0
            && self.original.len() == 0
            && self.maintained.len() == 0
            && self.desired.len() == 0
            && self.dirty.len() == 0
            && self.missing.len() == 0
    }
}

/// 审计冻结、候选构造和旧集合退休的保守逻辑字节峰值。
///
/// H 按运行账、导出快照、原账凭据、候选或退休账四份 `(ChunkKey, Held)` 计费。
/// 工作键按运行 M/desired/dirty/missing 四份、导出快照 M 一份，以及候选
/// M/desired/dirty/missing 四份计费。退休结构接管旧集合，不新增逻辑条目。
/// 共享根仍按各逻辑持有方全额计费；树节点、容器空槽及分配器管理开销排除。
/// 外层排序表、消息及其暂存由审计所有者另行计费。
pub(crate) fn holding_audit_bytes(entries: usize) -> Option<usize> {
    let held_bytes = size_of::<(ChunkKey, Held)>().checked_mul(4)?;
    let work_bytes = size_of::<ChunkKey>().checked_mul(9)?;
    let fixed = size_of::<Reconciliation>()
        .checked_add(size_of::<HoldingEntries>())?
        .checked_add(size_of::<HoldingReplacement>())?
        .checked_add(size_of::<HoldingRetirement>())?;
    entries
        .checked_mul(held_bytes.checked_add(work_bytes)?)?
        .checked_add(fixed)
}

impl Reconciliation {
    pub(crate) fn held_len(&self) -> usize {
        self.held.len()
    }

    /// 本轮冻结与派生工作的最大键集基数，供审计在建立候选前接纳工作预算。
    pub(crate) fn holding_work_len(&self) -> usize {
        self.held
            .len()
            .max(
                self.confirmed
                    .as_ref()
                    .map_or(0, |confirmed| confirmed.maintained.len()),
            )
            .max(self.desired.len())
            .max(self.dirty.len())
            .max(self.missing.len())
    }

    pub(crate) fn holding_boundary(&self) -> Option<HoldingBoundary> {
        self.confirmed
            .as_ref()
            .map(|confirmed| HoldingBoundary::new(confirmed.batch, confirmed.at))
    }

    /// 冻结当前完整持有账，迭代顺序由持久 `HashMap` 决定，规范排序由审计工作负责。
    pub(crate) fn holding_entries(&self) -> Option<HoldingEntries> {
        let confirmed = self.confirmed.as_ref()?;
        let held = self.held.clone();
        let maintained = confirmed.maintained.clone();
        #[cfg(test)]
        {
            assert!(held.ptr_eq(&self.held));
            assert!(maintained.ptr_eq(&confirmed.maintained));
        }
        Some(HoldingEntries {
            held: held.into_iter(),
            maintained,
            at: confirmed.at,
            retirement: None,
        })
    }

    pub(crate) fn begin_holdings(
        &self,
        boundary: HoldingBoundary,
        held_limit: usize,
    ) -> Result<HoldingReplacement, DisconnectReason> {
        let confirmed = self
            .confirmed
            .as_ref()
            .filter(|confirmed| {
                self.pending.is_none()
                    && HoldingBoundary::new(confirmed.batch, confirmed.at) == boundary
            })
            .ok_or(DisconnectReason::InvalidRequest)?;
        Ok(HoldingReplacement {
            boundary,
            work_revision: Arc::clone(&self.work_revision),
            held_limit,
            previous: None,
            original: self.held.clone(),
            maintained: confirmed.maintained.clone(),
            desired: self.desired.clone().into_iter(),
            held: PersistentMap::new(),
            dirty: HashSet::new(),
            missing: HashSet::new(),
            processing: false,
            ready: false,
            retirement: None,
        })
    }

    fn validate_holdings(&self, replacement: &HoldingReplacement) -> Result<(), DisconnectReason> {
        if self.pending.is_some()
            || replacement.retirement.is_some()
            || self.holding_boundary() != Some(replacement.boundary)
            || !Arc::ptr_eq(&self.work_revision, &replacement.work_revision)
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        Ok(())
    }

    pub(crate) fn advance_holdings(
        &self,
        replacement: &mut HoldingReplacement,
        work: usize,
    ) -> Result<bool, DisconnectReason> {
        self.validate_holdings(replacement)?;
        replacement.processing = true;
        for _ in 0..work {
            let Some(key) = replacement.desired.next() else {
                break;
            };
            let missing = !acknowledged_member(&replacement.held, &replacement.maintained, key);
            if missing {
                replacement.missing.insert(key);
            }
            if missing || self.dirty.contains(&key) {
                replacement.dirty.insert(key);
            }
        }
        replacement.ready = replacement.desired.len() == 0;
        Ok(replacement.ready)
    }

    /// 候选 H 和派生工作就绪后原子发布，旧集合交回调用者按预算释放。
    pub(crate) fn install_holdings(
        &mut self,
        replacement: HoldingReplacement,
    ) -> Result<HoldingRetirement, DisconnectReason> {
        self.validate_holdings(&replacement)?;
        if !replacement.ready {
            return Err(DisconnectReason::InvalidRequest);
        }
        self.invalidate_holdings();
        let held = std::mem::replace(&mut self.held, replacement.held);
        let dirty = std::mem::replace(&mut self.dirty, replacement.dirty);
        let missing = std::mem::replace(&mut self.missing, replacement.missing);
        Ok(HoldingRetirement {
            held: held.into_iter(),
            original: replacement.original.into_iter(),
            maintained: replacement.maintained.into_iter(),
            desired: replacement.desired,
            dirty: dirty.into_iter(),
            missing: missing.into_iter(),
        })
    }

    #[cfg(test)]
    pub(super) fn replace_holdings(
        &mut self,
        boundary: HoldingBoundary,
        entries: &[HoldingEntry],
        held_limit: usize,
    ) -> Result<(), DisconnectReason> {
        let mut replacement = self.begin_holdings(boundary, held_limit)?;
        if entries.len() > held_limit {
            return Err(DisconnectReason::Capacity);
        }
        for &entry in entries {
            replacement.push(entry)?;
        }
        self.advance_holdings(&mut replacement, usize::MAX)?;
        let mut retirement = self.install_holdings(replacement)?;
        retirement.advance(usize::MAX);
        Ok(())
    }
}

pub(super) fn acknowledged_member(
    held: &PersistentMap<ChunkKey, Held>,
    maintained: &PersistentSet<ChunkKey>,
    key: ChunkKey,
) -> bool {
    maintained.contains(&key)
        && held
            .get(&key)
            .is_some_and(|held| held.qualification == HeldQualification::Acknowledged)
}
