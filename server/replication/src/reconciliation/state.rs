use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};

use imbl::{HashMap as PersistentMap, HashSet as PersistentSet};
use net::BatchId;
use space::{ChunkKey, ChunkRange};
use world_state::{ChunkBase, CommitPoint};

use crate::DisconnectReason;

use super::{
    holdings::{Held, HeldQualification, acknowledged_member},
    pending::{FrozenTarget, Pending},
};

pub(super) struct Confirmed {
    pub(super) batch: BatchId,
    pub(super) at: CommitPoint,
    pub(super) maintained: PersistentSet<ChunkKey>,
}

/// 仅由采用回执推进维护集合和切点，范围更新不追溯改写在途批次。
pub(crate) struct Reconciliation {
    pub(super) confirmed: Option<Confirmed>,
    pub(super) pending: Option<Pending>,
    // 以下键集均由成员事件维护。desired、dirty、missing、blocked 均不超过当前 load；
    // exits 不超过下一次确认将安装的 maintained。移动时立即清理退出的本地检查工作。
    pub(super) desired: PersistentSet<ChunkKey>,
    pub(super) dirty: HashSet<ChunkKey>,
    pub(super) missing: HashSet<ChunkKey>,
    pub(super) blocked: HashSet<ChunkKey>,
    pub(super) exits: HashSet<ChunkKey>,
    pub(super) held: PersistentMap<ChunkKey, Held>,
    // 独占工作阶段的代际身份，用于拒绝冻结后发生变动的候选安装。
    pub(super) work_revision: Arc<()>,
    #[cfg(test)]
    pub(super) snapshot_checks: usize,
    #[cfg(test)]
    pub(super) range_changes: usize,
    #[cfg(test)]
    pub(super) full_builds: usize,
}

impl Reconciliation {
    pub(crate) fn new() -> Self {
        Self {
            confirmed: None,
            pending: None,
            desired: PersistentSet::new(),
            dirty: HashSet::new(),
            missing: HashSet::new(),
            blocked: HashSet::new(),
            exits: HashSet::new(),
            held: PersistentMap::new(),
            work_revision: Arc::new(()),
            #[cfg(test)]
            snapshot_checks: 0,
            #[cfg(test)]
            range_changes: 0,
            #[cfg(test)]
            full_builds: 0,
        }
    }

    pub(crate) fn change_range(&mut self, previous: Option<&ChunkRange>, next: &ChunkRange) {
        if previous == Some(next) {
            return;
        }
        self.invalidate_holdings();
        if let Some(previous) = previous {
            for key in previous
                .difference(Some(next))
                .iter()
                .flatten()
                .flat_map(ChunkRange::keys)
            {
                #[cfg(test)]
                {
                    self.range_changes += 1;
                }
                self.desired.remove(&key);
                self.dirty.remove(&key);
                self.missing.remove(&key);
                self.blocked.remove(&key);
                if self.next_maintains(key) {
                    self.exits.insert(key);
                }
            }
        }
        for key in next
            .difference(previous)
            .iter()
            .flatten()
            .flat_map(ChunkRange::keys)
        {
            #[cfg(test)]
            {
                self.range_changes += 1;
            }
            self.desired.insert(key);
            self.dirty.insert(key);
            self.exits.remove(&key);
            self.refresh_missing(key);
        }
        // 收缩费用由实际成员删除摊销，稳定 tick 仅访问当前工作表。
        for set in [
            &mut self.dirty,
            &mut self.missing,
            &mut self.blocked,
            &mut self.exits,
        ] {
            compact_keys(set);
        }
    }

    pub(super) fn invalidate_holdings(&mut self) {
        if Arc::strong_count(&self.work_revision) > 1 {
            self.work_revision = Arc::new(());
        }
    }

    fn next_maintains(&self, key: ChunkKey) -> bool {
        self.pending.as_ref().map_or_else(
            || {
                self.confirmed
                    .as_ref()
                    .is_some_and(|confirmed| confirmed.maintained.contains(&key))
            },
            |pending| {
                pending
                    .maintained
                    .binary_search_by_key(&(key.space().0, key.coords()), |key| {
                        (key.space().0, key.coords())
                    })
                    .is_ok()
            },
        )
    }

    pub(super) fn refresh_missing(&mut self, key: ChunkKey) {
        if self.desired.contains(&key)
            && !self.confirmed.as_ref().is_some_and(|confirmed| {
                acknowledged_member(&self.held, &confirmed.maintained, key)
            })
        {
            self.missing.insert(key);
        } else {
            self.missing.remove(&key);
        }
    }

    /// 当前已确认/已冻结的 M 与唯一在途批的必要项承诺，范围变更保持这些事实。
    pub(crate) fn input_commitments(&self) -> (usize, usize) {
        let maintained = self
            .confirmed
            .as_ref()
            .map_or(0, |confirmed| confirmed.maintained.len());
        self.pending.as_ref().map_or((maintained, 0), |pending| {
            (
                maintained.max(pending.maintained.len()),
                pending.manifest.required().len(),
            )
        })
    }

    pub(crate) fn desired_len(&self) -> usize {
        self.desired.len()
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn changes(&mut self, keys: HashSet<ChunkKey>) {
        for key in keys {
            if self.desired.contains(&key) {
                self.invalidate_holdings();
                self.blocked.remove(&key);
                self.dirty.insert(key);
            }
        }
        compact_keys(&mut self.blocked);
    }

    #[cfg(test)]
    pub(crate) fn confirmed_position(&self) -> Option<(BatchId, CommitPoint)> {
        self.confirmed
            .as_ref()
            .map(|confirmed| (confirmed.batch, confirmed.at))
    }

    #[cfg(test)]
    pub(crate) fn take_snapshot_checks(&mut self) -> usize {
        std::mem::take(&mut self.snapshot_checks)
    }

    #[cfg(test)]
    pub(crate) fn take_range_changes(&mut self) -> usize {
        std::mem::take(&mut self.range_changes)
    }

    #[cfg(test)]
    pub(crate) fn key_capacities(&self) -> [usize; 5] {
        [
            self.desired.len(),
            self.dirty.capacity(),
            self.missing.capacity(),
            self.blocked.capacity(),
            self.exits.capacity(),
        ]
    }

    #[cfg(test)]
    pub(crate) fn work_sizes(&self) -> [usize; 7] {
        [
            self.dirty.len(),
            self.dirty.capacity(),
            self.missing.len(),
            self.blocked.len(),
            self.exits.len(),
            self.exits.capacity(),
            self.desired.len(),
        ]
    }

    pub(crate) fn timed_out_batch(&self, now: Instant, max_age: Duration) -> Option<BatchId> {
        let pending = self.pending.as_ref()?;
        pending
            .timed_out(now, max_age)
            .then(|| pending.manifest.id())
    }

    #[cfg(test)]
    pub(crate) fn batch_timed_out(&self, now: Instant, max_age: Duration) -> bool {
        self.timed_out_batch(now, max_age).is_some()
    }

    pub(crate) fn acknowledge(
        &mut self,
        batch: BatchId,
        sending: bool,
        discarded: &[ChunkKey],
        held_limit: usize,
        max_age: Duration,
        clock: &mut impl FnMut() -> Instant,
    ) -> Result<(), DisconnectReason> {
        let Some(pending) = &self.pending else {
            return Err(DisconnectReason::InvalidRequest);
        };
        if pending.manifest.id() != batch
            || sending
            || pending.targets.iter().any(FrozenTarget::queued)
        {
            return Err(DisconnectReason::InvalidRequest);
        }
        if discarded.iter().any(|key| {
            pending
                .manifest
                .unmaintained()
                .binary_search_by_key(&(key.space().0, key.coords()), |key| {
                    (key.space().0, key.coords())
                })
                .is_err()
        }) {
            return Err(DisconnectReason::InvalidRequest);
        }
        let added = pending
            .manifest
            .required()
            .iter()
            .filter(|key| !self.held.contains_key(*key))
            .count();
        let removed = discarded
            .iter()
            .filter(|key| self.held.contains_key(*key))
            .count();
        if self
            .held
            .len()
            .checked_sub(removed)
            .and_then(|len| len.checked_add(added))
            .is_none_or(|len| len > held_limit)
        {
            return Err(DisconnectReason::Capacity);
        }
        if pending.timed_out(clock(), max_age) {
            return Err(DisconnectReason::TimedOut);
        }
        self.invalidate_holdings();
        let pending = self
            .pending
            .take()
            .ok_or(DisconnectReason::InvalidRequest)?;
        let observed = pending.manifest.change().target();
        for target in pending.targets {
            self.held.insert(
                target.target().key(),
                Held {
                    revision: target.target().revision(),
                    cached_observed: observed,
                    qualification: HeldQualification::Acknowledged,
                },
            );
        }
        if let Some(previous) = &self.confirmed {
            for key in pending.manifest.unmaintained() {
                if let Some(held) = self.held.get_mut(key) {
                    held.cached_observed = previous.at;
                }
            }
        }
        self.confirmed = Some(Confirmed {
            batch,
            at: observed,
            maintained: pending.maintained.iter().copied().collect(),
        });
        for &key in pending.manifest.required() {
            self.refresh_missing(key);
            // 旧冻结批仍会安装离开最新范围的 required，退出责任留给下一批。
            if !self.desired.contains(&key) {
                self.exits.insert(key);
            }
        }
        for &key in pending.manifest.unmaintained() {
            self.refresh_missing(key);
        }
        self.discard(discarded);
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn acknowledge_at(
        &mut self,
        batch: BatchId,
        sending: bool,
        discarded: &[ChunkKey],
        held_limit: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        self.acknowledge(
            batch,
            sending,
            discarded,
            held_limit,
            Duration::from_secs(5),
            &mut || now,
        )
    }

    pub(crate) fn discard(&mut self, keys: &[ChunkKey]) {
        self.invalidate_holdings();
        for &key in keys {
            self.held.remove(&key);
            if self.desired.contains(&key) {
                self.dirty.insert(key);
            }
            self.refresh_missing(key);
        }
        compact_keys(&mut self.missing);
    }

    pub(super) fn effective_base(&self, key: ChunkKey) -> Option<ChunkBase> {
        // 首次 Snapshot 是新的生命周期边界，不能借用其他生命周期的持有账。
        let confirmed = self.confirmed.as_ref()?;
        let held = self
            .held
            .get(&key)
            .filter(|held| held.qualification == HeldQualification::Acknowledged)?;
        let entry = held.entry(key, &confirmed.maintained, confirmed.at);
        Some(ChunkBase {
            observed: entry.observed,
            revision: entry.revision,
        })
    }
}

pub(super) fn compact_keys(keys: &mut HashSet<ChunkKey>) {
    if keys.capacity() > keys.len().saturating_mul(4) {
        keys.shrink_to_fit();
    }
}
