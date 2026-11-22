use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};

use imbl::{HashMap as PersistentMap, HashSet as PersistentSet};
use net::{BatchId, BatchManifest, HoldingBoundary, HoldingEntry};
use space::{ChunkKey, ChunkRange};
use world_state::{ChunkBase, ChunkRevisionId, ChunkUpdate, CommitPoint};

use crate::DisconnectReason;

use super::prepare::BatchReservation;

pub(super) struct Confirmed {
    pub(super) batch: BatchId,
    pub(super) at: CommitPoint,
    pub(super) maintained: PersistentSet<ChunkKey>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeldQualification {
    Acknowledged,
    ClaimOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    revision: ChunkRevisionId,
    // 活跃项的观察点由 Confirmed 持有，此槽只在退出缓存后作为观察事实。
    cached_observed: CommitPoint,
    qualification: HeldQualification,
}

impl Held {
    fn entry(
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
    original: PersistentMap<ChunkKey, Held>,
    maintained: PersistentSet<ChunkKey>,
    desired: <PersistentSet<ChunkKey> as IntoIterator>::IntoIter,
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

    fn queued(&self) -> bool {
        matches!(self, Self::Repairable(repair) if repair.repair == RepairState::Queued)
    }

    #[cfg(test)]
    fn repair_state(&self) -> RepairState {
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
    held: PersistentMap<ChunkKey, Held>,
    // 独占工作阶段的代际身份，用于拒绝冻结后发生变动的候选安装。
    pub(super) work_revision: Arc<()>,
    #[cfg(test)]
    pub(super) snapshot_checks: usize,
    #[cfg(test)]
    range_changes: usize,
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

    fn refresh_missing(&mut self, key: ChunkKey) {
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
    fn replace_holdings(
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

fn acknowledged_member(
    held: &PersistentMap<ChunkKey, Held>,
    maintained: &PersistentSet<ChunkKey>,
    key: ChunkKey,
) -> bool {
    maintained.contains(&key)
        && held
            .get(&key)
            .is_some_and(|held| held.qualification == HeldQualification::Acknowledged)
}

pub(super) fn compact_keys(keys: &mut HashSet<ChunkKey>) {
    if keys.capacity() > keys.len().saturating_mul(4) {
        keys.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests {
    use std::{
        num::{NonZeroU64, NonZeroUsize},
        sync::Arc,
    };

    use content::{CompiledContent, ContentChunk, ContentRuleError, compile};
    use net::{BatchChange, SessionId, SubscriptionId};
    use space::{RegionId, SpaceId, VoxelBox, WorldPos};
    use voxel::Lookup;
    use voxel::{ChunkData, ChunkIndex, VoxelSample};
    use world::Residency;
    use world::{InstallOutcome, InterestId, ResidencyLimits};
    use world_state::{
        ChunkSnapshot, ChunkUpdateKind, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
    };
    use worldgen::DensityBounds;
    use worldgen::Generator;

    use super::*;

    impl Reconciliation {
        fn prepare_parts<G: Generator + 'static>(
            &mut self,
            id: SubscriptionId,
            residency: &Residency<G>,
            now: Instant,
            cached: impl FnMut(ChunkKey, world_state::ChunkContentId) -> bool,
        ) -> Result<Option<(BatchManifest, Vec<ChunkUpdate>)>, DisconnectReason> {
            let Some(delivery) = self.prepare_at(id, residency, now, usize::MAX.into(), cached)?
            else {
                return Ok(None);
            };
            let manifest = self.pending.as_ref().unwrap().manifest.clone();
            let updates = delivery
                .initial_items()
                .filter_map(|item| match &item.message {
                    crate::session::InitialMessage::Payload(result) => Some(result.update.clone()),
                    crate::session::InitialMessage::Manifest(_) => None,
                    crate::session::InitialMessage::Cached(_) => panic!("此夹具未报价缓存"),
                })
                .collect();
            Ok(Some((manifest, updates)))
        }
    }

    fn key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
    }

    fn range(last: i64) -> ChunkRange {
        span(0, last)
    }

    fn span(first: i64, last: i64) -> ChunkRange {
        ChunkRange::from_box(
            space::VoxelBox::new(
                key(first).origin(),
                space::RegionId::from(key(last)).max_inclusive(),
            )
            .unwrap(),
        )
    }

    fn demanded(last: i64) -> Reconciliation {
        let mut reconciliation = Reconciliation::new();
        reconciliation.change_range(None, &range(last));
        reconciliation
    }

    fn pending(serial: u64, keys: &[ChunkKey], started: Instant) -> Pending {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let targets: Vec<_> = keys
            .iter()
            .map(|&key| {
                let full = ChunkUpdate::full(ChunkSnapshot::baseline(
                    run,
                    key,
                    GenerationId::from_hash(blake3::hash(b"reconciliation-test")),
                    ContentChunk::new(
                        Arc::new(compile(&[]).unwrap()),
                        ChunkData::uniform(VoxelSample::AIR),
                    )
                    .unwrap(),
                ));
                FrozenTarget::InitialFull(Box::new(full.target().clone()))
            })
            .collect();
        Pending {
            manifest: BatchManifest::new(
                BatchId::new(
                    SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
                    NonZeroU64::new(serial).unwrap(),
                ),
                BatchChange::Snapshot {
                    at: CommitPoint::baseline(run),
                },
                crate::tests::support::approval(
                    (BatchId::new(
                        SubscriptionId::new(
                            SessionId::new(uuid::Uuid::from_u128(2)),
                            NonZeroU64::MIN,
                        ),
                        NonZeroU64::new(serial).unwrap(),
                    ))
                    .subscription(),
                ),
                keys.to_vec(),
            )
            .unwrap(),
            maintained: keys.iter().copied().collect(),
            reservation: BatchReservation {
                frozen: targets
                    .iter()
                    .map(|target| target.memory_usage().total_bytes())
                    .sum(),
                total: targets
                    .iter()
                    .map(|target| target.memory_usage().total_bytes())
                    .sum(),
                ..BatchReservation::default()
            },
            targets: targets.into_boxed_slice(),
            started,
        }
    }

    fn confirmed(last: i64, now: Instant) -> Reconciliation {
        let mut reconciliation = demanded(last);
        let first = pending(1, &range(last).keys().collect::<Vec<_>>(), now);
        let batch = first.manifest.id();
        reconciliation.dirty.clear();
        reconciliation.exits.clear();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge_at(batch, false, &[], usize::MAX, now)
            .unwrap();
        reconciliation
    }

    fn entries(reconciliation: &Reconciliation) -> Vec<HoldingEntry> {
        let mut entries: Vec<_> = reconciliation.holding_entries().unwrap().collect();
        entries.sort_unstable_by_key(|entry| (entry.key.space().0, entry.key.coords()));
        entries
    }

    struct UniformGenerator {
        chunk: ContentChunk,
    }

    impl Generator for UniformGenerator {
        type Scratch = ();

        fn content(&self) -> &Arc<CompiledContent> {
            self.chunk.content()
        }

        fn input_id(&self, _space: SpaceId) -> GenerationId {
            GenerationId::from_hash(blake3::hash(b"reconciliation-test"))
        }

        fn point(&self, _pos: WorldPos) -> VoxelSample {
            VoxelSample::AIR
        }

        fn bounds(&self, _region: RegionId) -> DensityBounds {
            DensityBounds { min: 255, max: 255 }
        }

        fn chunk(
            &self,
            _key: ChunkKey,
            _scratch: &mut (),
        ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
            Ok(self.chunk.clone())
        }
    }

    fn residency(last: i64) -> Residency<UniformGenerator> {
        let run = pending(1, &[], Instant::now())
            .manifest
            .change()
            .target()
            .run();
        let count = |n| NonZeroUsize::new(n).unwrap();
        let mut residency = Residency::new(
            run,
            Arc::new(UniformGenerator {
                chunk: ContentChunk::new(
                    Arc::new(compile(&[]).unwrap()),
                    ChunkData::uniform(VoxelSample::AIR),
                )
                .unwrap(),
            }),
            ResidencyLimits {
                max_interest_work: count(32),
                max_in_flight: count(32),
                max_resident_chunks: count(32),
                max_resident_bytes: count(1_000_000),
            },
        );
        let bounds =
            VoxelBox::new(key(0).origin(), RegionId::from(key(last)).max_inclusive()).unwrap();
        residency
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                world::InterestOrder::RangeMidpoint,
            )
            .unwrap();
        for job in residency.load_requests(32).unwrap() {
            assert_eq!(
                residency.complete(job.run(&mut ())).unwrap(),
                InstallOutcome::Installed
            );
        }
        residency
    }

    #[derive(Debug, PartialEq, Eq)]
    struct PendingTargetState {
        key: ChunkKey,
        revision: ChunkRevisionId,
        initial: InitialSource,
        repair: RepairState,
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ReconciliationState {
        boundary: Option<HoldingBoundary>,
        held: PersistentMap<ChunkKey, Held>,
        maintained: Option<PersistentSet<ChunkKey>>,
        pending: Option<(BatchManifest, Box<[ChunkKey]>, usize, Instant)>,
        targets: Vec<PendingTargetState>,
        work: [HashSet<ChunkKey>; 5],
        capacities: [usize; 5],
        snapshot_checks: usize,
        range_changes: usize,
    }

    fn state(reconciliation: &Reconciliation) -> ReconciliationState {
        let mut targets: Vec<_> = reconciliation
            .pending
            .iter()
            .flat_map(|pending| &pending.targets)
            .map(|target| PendingTargetState {
                key: target.target().key(),
                revision: target.target().revision(),
                initial: target.initial(),
                repair: target.repair_state(),
            })
            .collect();
        targets.sort_unstable_by_key(|target| (target.key.space().0, target.key.coords()));
        ReconciliationState {
            boundary: reconciliation.holding_boundary(),
            held: reconciliation.held.clone(),
            maintained: reconciliation
                .confirmed
                .as_ref()
                .map(|confirmed| confirmed.maintained.clone()),
            pending: reconciliation.pending.as_ref().map(|pending| {
                (
                    pending.manifest.clone(),
                    pending.maintained.clone(),
                    pending.reservation.total,
                    pending.started,
                )
            }),
            targets,
            work: [
                reconciliation.desired.iter().copied().collect(),
                reconciliation.dirty.clone(),
                reconciliation.missing.clone(),
                reconciliation.blocked.clone(),
                reconciliation.exits.clone(),
            ],
            capacities: reconciliation.key_capacities(),
            snapshot_checks: reconciliation.snapshot_checks,
            range_changes: reconciliation.range_changes,
        }
    }

    // 空 Delta 只替换确认切点，不改写任何 H 槽，活跃观察点仍随确认切点推进。
    #[test]
    fn empty_delta_acknowledgement_advances_effective_observation_without_rewriting_held() {
        let now = Instant::now();
        let keys = [key(0), key(1)];
        let mut reconciliation = demanded(1);
        let first = pending(1, &keys, now);
        let initial = first.manifest.id();
        let base = first.manifest.change().target();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge_at(initial, false, &[], 2, now)
            .unwrap();
        let held = reconciliation.held.clone();
        let at = CommitPoint::new(base.run(), CommitSeq::new(1));
        let mut next = pending(2, &[], now);
        let batch = next.manifest.id();
        next.manifest = BatchManifest::new(
            batch,
            BatchChange::Delta { base, target: at },
            crate::tests::support::approval((batch).subscription()),
            Vec::new(),
        )
        .unwrap();
        next.maintained = keys.into_iter().collect();
        assert!(next.targets.is_empty());
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(next);
        reconciliation
            .acknowledge_at(batch, false, &[], 2, now)
            .unwrap();
        assert_eq!(reconciliation.held, held);
        for key in keys {
            let effective = reconciliation.effective_base(key).unwrap();
            assert_eq!(effective.observed, at);
            assert_eq!(effective.revision, held[&key].revision);
            assert_eq!(reconciliation.held[&key].cached_observed, base);
        }
    }

    // 空 Delta 推进后退出时冻结退出前的确认切点，不使用陈旧缓存槽或退出批目标。
    #[test]
    fn cache_exit_freezes_previous_cut_and_later_empty_delta_preserves_it() {
        let now = Instant::now();
        let keys = [key(0), key(1)];
        let mut reconciliation = demanded(1);
        let first = pending(1, &keys, now);
        let initial = first.manifest.id();
        let base = first.manifest.change().target();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge_at(initial, false, &[], 2, now)
            .unwrap();
        let revision = reconciliation.held[&key(0)].revision;
        let previous = CommitPoint::new(base.run(), CommitSeq::new(1));
        let mut advance = pending(2, &[], now);
        let batch = advance.manifest.id();
        advance.manifest = BatchManifest::new(
            batch,
            BatchChange::Delta {
                base,
                target: previous,
            },
            crate::tests::support::approval((batch).subscription()),
            Vec::new(),
        )
        .unwrap();
        advance.maintained = keys.into_iter().collect();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(advance);
        reconciliation
            .acknowledge_at(batch, false, &[], 2, now)
            .unwrap();
        assert_eq!(reconciliation.held[&key(0)].cached_observed, base);
        reconciliation.change_range(Some(&range(1)), &span(1, 1));
        let exited = CommitPoint::new(base.run(), CommitSeq::new(2));
        let mut exit = pending(3, &[], now);
        let batch = exit.manifest.id();
        exit.manifest = BatchManifest::range(
            batch,
            previous,
            exited,
            crate::tests::support::approval((batch).subscription()),
            Vec::new(),
            vec![key(0)],
        )
        .unwrap();
        exit.maintained = vec![key(1)].into_boxed_slice();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(exit);
        reconciliation
            .acknowledge_at(batch, false, &[], 2, now)
            .unwrap();
        let cached = ChunkBase {
            observed: previous,
            revision,
        };
        assert_eq!(reconciliation.held[&key(0)].cached_observed, previous);
        assert_eq!(reconciliation.effective_base(key(0)), Some(cached));
        let held = reconciliation.held.clone();
        let later = CommitPoint::new(base.run(), CommitSeq::new(3));
        let mut advance = pending(4, &[], now);
        let batch = advance.manifest.id();
        advance.manifest = BatchManifest::new(
            batch,
            BatchChange::Delta {
                base: exited,
                target: later,
            },
            crate::tests::support::approval((batch).subscription()),
            Vec::new(),
        )
        .unwrap();
        advance.maintained = vec![key(1)].into_boxed_slice();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(advance);
        reconciliation
            .acknowledge_at(batch, false, &[], 2, now)
            .unwrap();
        assert_eq!(reconciliation.held, held);
        assert_eq!(reconciliation.effective_base(key(0)), Some(cached));
        assert_eq!(
            reconciliation.effective_base(key(1)).unwrap().observed,
            later
        );
    }

    // 缓存重入的 required 采用冻结 revision，新的活跃观察点由新确认切点统一决定。
    #[test]
    fn required_cache_reentry_uses_frozen_revision_and_new_confirmed_observation() {
        let now = Instant::now();
        let mut reconciliation = demanded(0);
        let first = pending(1, &[key(0)], now);
        let initial = first.manifest.id();
        let base = first.manifest.change().target();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge_at(initial, false, &[], 1, now)
            .unwrap();
        reconciliation.change_range(Some(&range(0)), &span(1, 1));
        let exited = CommitPoint::new(base.run(), CommitSeq::new(1));
        let mut exit = pending(2, &[], now);
        let batch = exit.manifest.id();
        exit.manifest = BatchManifest::range(
            batch,
            base,
            exited,
            crate::tests::support::approval((batch).subscription()),
            Vec::new(),
            vec![key(0)],
        )
        .unwrap();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(exit);
        reconciliation
            .acknowledge_at(batch, false, &[], 1, now)
            .unwrap();
        assert_eq!(
            reconciliation.effective_base(key(0)).unwrap().observed,
            base
        );
        reconciliation.change_range(Some(&span(1, 1)), &range(0));
        let at = CommitPoint::new(base.run(), CommitSeq::new(2));
        let mut enter = pending(3, &[key(0)], now);
        let batch = enter.manifest.id();
        let revision = enter.targets[0].target().revision();
        enter.manifest = BatchManifest::range(
            batch,
            exited,
            at,
            crate::tests::support::approval((batch).subscription()),
            vec![key(0)],
            Vec::new(),
        )
        .unwrap();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(enter);
        reconciliation
            .acknowledge_at(batch, false, &[], 1, now)
            .unwrap();
        assert_eq!(
            reconciliation.effective_base(key(0)),
            Some(ChunkBase {
                observed: at,
                revision,
            })
        );
    }

    // 在途时丢弃的非 required 项既不被空 ACK 恢复，也不被后续退出缓存复活。
    #[test]
    fn empty_delta_and_cache_exit_acknowledgements_do_not_resurrect_discarded_held() {
        let now = Instant::now();
        let keys = [key(0), key(1)];
        let mut reconciliation = demanded(1);
        let first = pending(1, &keys, now);
        let initial = first.manifest.id();
        let base = first.manifest.change().target();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge_at(initial, false, &[], 2, now)
            .unwrap();
        let at = CommitPoint::new(base.run(), CommitSeq::new(1));
        let mut advance = pending(2, &[], now);
        let batch = advance.manifest.id();
        advance.manifest = BatchManifest::new(
            batch,
            BatchChange::Delta { base, target: at },
            crate::tests::support::approval((batch).subscription()),
            Vec::new(),
        )
        .unwrap();
        advance.maintained = keys.into_iter().collect();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(advance);
        reconciliation.discard(&[key(0)]);
        reconciliation
            .acknowledge_at(batch, false, &[], 2, now)
            .unwrap();
        assert!(!reconciliation.held.contains_key(&key(0)));
        assert!(reconciliation.effective_base(key(0)).is_none());
        reconciliation.change_range(Some(&range(1)), &span(1, 1));
        let mut exit = pending(3, &[], now);
        let batch = exit.manifest.id();
        exit.manifest = BatchManifest::range(
            batch,
            at,
            at,
            crate::tests::support::approval((batch).subscription()),
            Vec::new(),
            vec![key(0)],
        )
        .unwrap();
        exit.maintained = vec![key(1)].into_boxed_slice();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(exit);
        reconciliation
            .acknowledge_at(batch, false, &[], 2, now)
            .unwrap();
        assert!(!reconciliation.held.contains_key(&key(0)));
        assert!(reconciliation.effective_base(key(0)).is_none());
        assert_eq!(reconciliation.held.len(), 1);
    }

    // 部分采用保留最新缺失工作，持续差额不建立覆盖整个加载过程的期限。
    #[test]
    fn partial_adoption_keeps_missing_work_without_a_loading_deadline() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = demanded(0);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation.change_range(Some(&range(0)), &range(1));
        reconciliation
            .acknowledge_at(batch, false, &[], 16, now + wait / 2)
            .unwrap();
        assert!(
            reconciliation
                .timed_out_batch(now + wait * 10, wait)
                .is_none()
        );
    }

    // 已满足需求后的新移动保留缺失与检查工作，只有冻结批次持有绝对期限。
    #[test]
    fn movement_after_satisfied_demand_keeps_work_without_a_loading_deadline() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = demanded(0);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge_at(batch, false, &[], 16, now)
            .unwrap();
        let later = now + wait * 10;
        assert!(reconciliation.timed_out_batch(later, wait).is_none());
        reconciliation.change_range(Some(&range(0)), &range(1));
        assert!(reconciliation.missing.contains(&key(1)));
        assert!(reconciliation.dirty.contains(&key(1)));
        assert!(
            reconciliation
                .timed_out_batch(later + wait * 10, wait)
                .is_none()
        );
    }

    // 缓存累积超过持有账容量时，拒绝整次回执且不截断旧事实或吞掉待确认批。
    #[test]
    fn held_capacity_failure_preserves_confirmed_facts_and_pending_batch() {
        let now = Instant::now();
        let mut reconciliation = demanded(0);
        let first = pending(1, &[key(0)], now);
        let initial = first.manifest.id();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge_at(initial, false, &[], 1, now)
            .unwrap();
        reconciliation.change_range(Some(&range(0)), &span(1, 1));
        let mut next = pending(2, &[key(1)], now);
        let batch = next.manifest.id();
        let at = next.manifest.change().target();
        next.manifest = BatchManifest::range(
            batch,
            at,
            at,
            crate::tests::support::approval((batch).subscription()),
            vec![key(1)],
            vec![key(0)],
        )
        .unwrap();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(next);
        assert!(matches!(
            reconciliation.acknowledge_at(batch, false, &[], 1, now),
            Err(DisconnectReason::Capacity)
        ));
        assert_eq!(reconciliation.held.len(), 1);
        assert!(reconciliation.held.contains_key(&key(0)));
        assert_eq!(reconciliation.confirmed.as_ref().unwrap().batch, initial);
        assert_eq!(
            reconciliation.pending.as_ref().unwrap().manifest.id(),
            batch
        );
        reconciliation
            .acknowledge_at(batch, false, &[key(0)], 1, now)
            .unwrap();
        assert_eq!(reconciliation.held.len(), 1);
        assert!(reconciliation.held.contains_key(&key(1)));
    }

    // ClaimOnly 即使版本和零变化历史吻合，也必须通过 Full 采用才取得基底资格。
    #[test]
    fn claim_only_maintained_entry_requires_full_even_without_brick_changes() {
        let now = Instant::now();
        let residency = residency(0);
        let mut reconciliation = confirmed(0, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let uploaded = entries(&reconciliation);
        reconciliation.discard(&[key(0)]);
        reconciliation
            .replace_holdings(boundary, &uploaded, 1)
            .unwrap();
        assert_eq!(
            reconciliation.held[&key(0)].qualification,
            HeldQualification::ClaimOnly
        );
        assert_eq!(reconciliation.effective_base(key(0)), None);
        assert!(reconciliation.missing.contains(&key(0)));
        assert!(reconciliation.dirty.contains(&key(0)));
        let Lookup::Known(snapshot) = residency.snapshot(key(0)) else {
            panic!("已驻留测试区域");
        };
        assert_eq!(snapshot.revision_id(), uploaded[0].revision);
        assert_eq!(snapshot.brick_changes().since(boundary.at().seq()), [0; 3]);
        let (manifest, updates) = reconciliation
            .prepare_parts(boundary.batch().subscription(), &residency, now, |_, _| {
                false
            })
            .unwrap()
            .unwrap();
        assert_eq!(manifest.required(), &[key(0)]);
        assert_eq!(updates.len(), 1);
        let update = &updates[0];
        assert_eq!(update.kind(), ChunkUpdateKind::Full);
        assert_eq!(update.base(), None);
        assert!(reconciliation.missing.contains(&key(0)));
        reconciliation
            .acknowledge_at(manifest.id(), false, &[], 1, now)
            .unwrap();
        assert_eq!(
            reconciliation.held[&key(0)].qualification,
            HeldQualification::Acknowledged
        );
        assert!(reconciliation.effective_base(key(0)).is_some());
        assert!(reconciliation.missing.is_empty());
    }

    // 未维护缓存可携带原观察槽；重入时未知声明仍需 Full，不能借其 revision 生成 Patch。
    #[test]
    fn claim_only_cached_entry_reenters_with_full_and_preserves_uploaded_observation() {
        let now = Instant::now();
        let residency = residency(1);
        let mut reconciliation = confirmed(0, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let Lookup::Known(snapshot) = residency.snapshot(key(1)) else {
            panic!("已驻留测试区域");
        };
        let mut uploaded = entries(&reconciliation);
        let cached = HoldingEntry {
            key: key(1),
            revision: snapshot.revision_id(),
            observed: boundary.at(),
        };
        uploaded.push(cached);
        reconciliation
            .replace_holdings(boundary, &uploaded, 2)
            .unwrap();
        assert_eq!(
            reconciliation.held[&key(1)].cached_observed,
            cached.observed
        );
        assert_eq!(entries(&reconciliation), uploaded);
        assert_eq!(reconciliation.effective_base(key(1)), None);
        reconciliation.change_range(Some(&range(0)), &range(1));
        let (manifest, updates) = reconciliation
            .prepare_parts(boundary.batch().subscription(), &residency, now, |_, _| {
                false
            })
            .unwrap()
            .unwrap();
        assert_eq!(manifest.required(), &[key(1)]);
        assert_eq!(updates.len(), 1);
        let update = &updates[0];
        assert_eq!(update.kind(), ChunkUpdateKind::Full);
        assert_eq!(update.base(), None);
    }

    // 空 Delta 只推进 M 的观察事实，保留 ClaimOnly 资格与补全工作，持续缺失保持无加载总钟。
    #[test]
    fn empty_delta_preserves_claim_only_and_missing_work_without_a_loading_deadline() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = confirmed(0, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let uploaded = entries(&reconciliation);
        reconciliation.discard(&[key(0)]);
        reconciliation
            .replace_holdings(boundary, &uploaded, 1)
            .unwrap();
        let later = CommitPoint::new(boundary.at().run(), CommitSeq::new(1));
        let mut advance = pending(2, &[], now + wait / 2);
        let batch = advance.manifest.id();
        advance.manifest = BatchManifest::new(
            batch,
            BatchChange::Delta {
                base: boundary.at(),
                target: later,
            },
            crate::tests::support::approval((batch).subscription()),
            Vec::new(),
        )
        .unwrap();
        advance.maintained = vec![key(0)].into_boxed_slice();
        reconciliation.pending = Some(advance);
        reconciliation
            .acknowledge_at(batch, false, &[], 1, now + wait / 2)
            .unwrap();
        assert_eq!(
            reconciliation.held[&key(0)].qualification,
            HeldQualification::ClaimOnly
        );
        assert_eq!(reconciliation.effective_base(key(0)), None);
        assert_eq!(entries(&reconciliation)[0].observed, later);
        assert_eq!(reconciliation.held[&key(0)].cached_observed, boundary.at());
        assert!(reconciliation.dirty.contains(&key(0)));
        assert!(reconciliation.missing.contains(&key(0)));
        assert!(
            reconciliation
                .timed_out_batch(now + wait * 10, wait)
                .is_none()
        );
        let uploaded = entries(&reconciliation);
        reconciliation
            .replace_holdings(HoldingBoundary::new(batch, later), &uploaded, 1)
            .unwrap();
        assert_eq!(reconciliation.effective_base(key(0)), None);
        assert!(
            reconciliation
                .timed_out_batch(now + wait * 10, wait)
                .is_none()
        );
    }

    // 精确凭据比较采用有效观察点，活跃项的陈旧缓存槽不会使已确认资格丢失。
    #[test]
    fn exact_acknowledged_entries_keep_qualification_at_effective_observation() {
        let now = Instant::now();
        let mut reconciliation = confirmed(1, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let at = CommitPoint::new(boundary.at().run(), CommitSeq::new(2));
        reconciliation.confirmed.as_mut().unwrap().at = at;
        reconciliation
            .confirmed
            .as_mut()
            .unwrap()
            .maintained
            .remove(&key(1));
        let uploaded = entries(&reconciliation);
        assert_eq!(uploaded[0].observed, at);
        assert_eq!(uploaded[1].observed, boundary.at());
        assert_eq!(reconciliation.held[&key(0)].cached_observed, boundary.at());
        let boundary = HoldingBoundary::new(boundary.batch(), at);
        reconciliation
            .replace_holdings(boundary, &uploaded, 2)
            .unwrap();
        for entry in uploaded {
            assert_eq!(
                reconciliation.held[&entry.key].qualification,
                HeldQualification::Acknowledged
            );
            assert_eq!(
                reconciliation.effective_base(entry.key),
                Some(ChunkBase {
                    observed: entry.observed,
                    revision: entry.revision,
                })
            );
        }
    }

    // 改变版本、缓存观察点及新增键均只留下声明资格，精确凭据也不会自发授信旧声明。
    #[test]
    fn changed_or_unknown_holdings_remain_claim_only_across_replacement() {
        let now = Instant::now();
        let mut reconciliation = confirmed(2, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let at = CommitPoint::new(boundary.at().run(), CommitSeq::new(3));
        let confirmed = reconciliation.confirmed.as_mut().unwrap();
        confirmed.at = at;
        confirmed.maintained.remove(&key(1));
        confirmed.maintained.remove(&key(2));
        let mut uploaded = entries(&reconciliation);
        uploaded[0].revision = ChunkRevisionId::from_hash(blake3::hash(b"unknown-revision"));
        uploaded[1].observed = CommitPoint::new(at.run(), CommitSeq::new(1));
        uploaded[2].key = key(3);
        let boundary = HoldingBoundary::new(boundary.batch(), at);
        for _ in 0..2 {
            reconciliation
                .replace_holdings(boundary, &uploaded, 3)
                .unwrap();
            for entry in &uploaded {
                assert_eq!(
                    reconciliation.held[&entry.key].qualification,
                    HeldQualification::ClaimOnly
                );
                assert_eq!(reconciliation.effective_base(entry.key), None);
            }
            assert_eq!(entries(&reconciliation), uploaded);
        }
        assert!(!reconciliation.held.contains_key(&key(2)));
        assert_eq!(
            reconciliation.missing,
            HashSet::from([key(0), key(1), key(2)])
        );
        assert_eq!(reconciliation.dirty, reconciliation.missing);
    }

    // 替换只发布 H 和派生检查，保持 M 根、批次与切点及已有阻塞和退出责任。
    #[test]
    fn replacing_holdings_preserves_confirmed_boundary_membership_and_existing_work() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = confirmed(2, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        reconciliation.change_range(Some(&range(2)), &range(1));
        reconciliation.discard(&[key(1)]);
        reconciliation.blocked.insert(key(0));
        reconciliation.dirty.insert(key(0));
        let previous = state(&reconciliation);
        let uploaded = entries(&reconciliation);
        reconciliation
            .replace_holdings(boundary, &uploaded, 3)
            .unwrap();
        assert_eq!(reconciliation.holding_boundary(), previous.boundary);
        let maintained = &reconciliation.confirmed.as_ref().unwrap().maintained;
        assert!(maintained.ptr_eq(previous.maintained.as_ref().unwrap()));
        assert!(reconciliation.pending.is_none());
        assert_eq!(
            reconciliation.desired,
            previous.work[0]
                .iter()
                .copied()
                .collect::<PersistentSet<_>>()
        );
        assert_eq!(reconciliation.dirty, previous.work[1]);
        assert_eq!(reconciliation.missing, previous.work[2]);
        assert_eq!(reconciliation.blocked, previous.work[3]);
        assert_eq!(reconciliation.exits, previous.work[4]);
        assert!(reconciliation.timed_out_batch(now + wait, wait).is_none());
    }

    // 空 H 替换保留维护责任，遗漏的仍需成员重新进入检查并发送完整载荷。
    #[test]
    fn empty_replacement_keeps_maintenance_and_schedules_full_for_every_missing_member() {
        let now = Instant::now();
        let residency = residency(1);
        let mut reconciliation = confirmed(1, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let maintained = reconciliation
            .confirmed
            .as_ref()
            .unwrap()
            .maintained
            .clone();
        reconciliation.replace_holdings(boundary, &[], 0).unwrap();
        assert!(reconciliation.held.is_empty());
        assert_eq!(reconciliation.holding_boundary(), Some(boundary));
        assert!(
            reconciliation
                .confirmed
                .as_ref()
                .unwrap()
                .maintained
                .ptr_eq(&maintained)
        );
        assert_eq!(reconciliation.missing, HashSet::from([key(0), key(1)]));
        assert_eq!(reconciliation.dirty, reconciliation.missing);
        let (manifest, updates) = reconciliation
            .prepare_parts(boundary.batch().subscription(), &residency, now, |_, _| {
                false
            })
            .unwrap()
            .unwrap();
        assert_eq!(manifest.required(), &[key(0), key(1)]);
        assert!(
            updates
                .iter()
                .all(|update| update.kind() == ChunkUpdateKind::Full)
        );
    }

    // 多帧候选构造不会提前发布任何 H 或工作，安装才交换且旧集合按预算退休。
    #[test]
    fn staged_replacement_advances_under_budget_and_installs_atomically() {
        let now = Instant::now();
        let mut reconciliation = confirmed(2, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let mut uploaded = entries(&reconciliation);
        uploaded[1].revision = ChunkRevisionId::from_hash(blake3::hash(b"untrusted"));
        let previous = state(&reconciliation);
        let mut replacement = reconciliation.begin_holdings(boundary, 3).unwrap();
        assert!(replacement.original.ptr_eq(&reconciliation.held));
        assert!(
            replacement
                .maintained
                .ptr_eq(&reconciliation.confirmed.as_ref().unwrap().maintained)
        );
        for entry in uploaded {
            replacement.push(entry).unwrap();
        }
        assert_eq!(state(&reconciliation), previous);
        assert!(
            !reconciliation
                .advance_holdings(&mut replacement, 0)
                .unwrap()
        );
        assert_eq!(replacement.desired.len(), 3);
        assert!(
            !reconciliation
                .advance_holdings(&mut replacement, 1)
                .unwrap()
        );
        assert_eq!(replacement.desired.len(), 2);
        assert!(
            !reconciliation
                .advance_holdings(&mut replacement, 1)
                .unwrap()
        );
        assert_eq!(replacement.desired.len(), 1);
        assert!(
            reconciliation
                .advance_holdings(&mut replacement, 1)
                .unwrap()
        );
        assert_eq!(state(&reconciliation), previous);
        assert!(matches!(
            replacement.push(entries(&reconciliation)[0]),
            Err(DisconnectReason::InvalidRequest)
        ));
        let mut retirement = reconciliation.install_holdings(replacement).unwrap();
        assert_eq!(reconciliation.holding_boundary(), Some(boundary));
        assert_eq!(reconciliation.missing, HashSet::from([key(1)]));
        assert_eq!(reconciliation.dirty, reconciliation.missing);
        assert_eq!(reconciliation.effective_base(key(1)), None);
        assert!(!retirement.advance(0));
        assert!(!retirement.advance(1));
        assert!(retirement.advance(32));
        assert!(retirement.advance(0));
    }

    // 冻结后的需求或检查变化会使候选失效，同边界也无法覆盖新工作。
    #[test]
    fn stale_staging_cannot_overwrite_work_added_after_freezing() {
        let now = Instant::now();
        let mut reconciliation = confirmed(1, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let mut replacement = reconciliation.begin_holdings(boundary, 2).unwrap();
        for entry in entries(&reconciliation) {
            replacement.push(entry).unwrap();
        }
        reconciliation
            .advance_holdings(&mut replacement, usize::MAX)
            .unwrap();
        reconciliation.changes(HashSet::from([key(0)]));
        let previous = state(&reconciliation);
        assert!(matches!(
            reconciliation.advance_holdings(&mut replacement, 1),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert!(matches!(
            reconciliation.install_holdings(replacement),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(state(&reconciliation), previous);
    }

    // 未就绪的候选不发布半份派生工作，取消同样逐项回收且保持旧权威状态。
    #[test]
    fn incomplete_and_cancelled_staging_preserve_authoritative_state() {
        let now = Instant::now();
        let mut reconciliation = confirmed(1, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let previous = state(&reconciliation);
        let replacement = reconciliation.begin_holdings(boundary, 2).unwrap();
        assert!(matches!(
            reconciliation.install_holdings(replacement),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(state(&reconciliation), previous);
        let mut replacement = reconciliation.begin_holdings(boundary, 2).unwrap();
        for entry in entries(&reconciliation) {
            replacement.push(entry).unwrap();
        }
        reconciliation
            .advance_holdings(&mut replacement, 1)
            .unwrap();
        assert!(!replacement.retire_step(0));
        assert!(!replacement.retire_step(1));
        assert!(replacement.retire_step(32));
        assert!(matches!(
            reconciliation.advance_holdings(&mut replacement, 1),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(state(&reconciliation), previous);
    }

    // 正常精确缓存重入仍采用 Patch，Installed 保持已确认资格并消除缺失责任。
    #[test]
    fn acknowledged_cache_reentry_keeps_patch_and_installed_qualification() {
        let now = Instant::now();
        let residency = residency(0);
        let mut reconciliation = confirmed(0, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        reconciliation
            .confirmed
            .as_mut()
            .unwrap()
            .maintained
            .remove(&key(0));
        reconciliation.dirty.insert(key(0));
        reconciliation.refresh_missing(key(0));
        let (manifest, updates) = reconciliation
            .prepare_parts(boundary.batch().subscription(), &residency, now, |_, _| {
                false
            })
            .unwrap()
            .unwrap();
        assert_eq!(updates.len(), 1);
        let update = &updates[0];
        assert_eq!(update.kind(), ChunkUpdateKind::Patch);
        reconciliation
            .acknowledge_at(manifest.id(), false, &[], 1, now)
            .unwrap();
        assert_eq!(
            reconciliation.held[&key(0)].qualification,
            HeldQualification::Acknowledged
        );
        assert!(reconciliation.effective_base(key(0)).is_some());
        assert!(reconciliation.missing.is_empty());
    }

    // 无确认边界不开放持有账替换，H、M、切点、批次与工作均保持原状。
    #[test]
    fn replacement_requires_an_existing_confirmed_boundary() {
        let now = Instant::now();
        let mut reconciliation = demanded(0);
        let first = pending(1, &[], now);
        let boundary = HoldingBoundary::new(first.manifest.id(), first.manifest.change().target());
        let previous = state(&reconciliation);
        assert!(reconciliation.holding_boundary().is_none());
        assert!(reconciliation.holding_entries().is_none());
        assert!(matches!(
            reconciliation.replace_holdings(boundary, &[], 1),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(state(&reconciliation), previous);
    }

    // 边界逐字段严格匹配且必须无在途批次，拒绝时不消费任何权威事实或本地工作。
    #[test]
    fn mismatched_boundaries_and_pending_batch_reject_replacement_atomically() {
        let now = Instant::now();
        let mut reconciliation = confirmed(0, now);
        let boundary = reconciliation.holding_boundary().unwrap();
        let uploaded = entries(&reconciliation);
        let subscription = boundary.batch().subscription();
        let different_subscription =
            SubscriptionId::new(subscription.session(), NonZeroU64::new(2).unwrap());
        let another_run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(99)),
            epoch: RunEpoch::FIRST,
        };
        for boundary in [
            HoldingBoundary::new(
                BatchId::new(subscription, NonZeroU64::new(2).unwrap()),
                boundary.at(),
            ),
            HoldingBoundary::new(
                BatchId::new(different_subscription, NonZeroU64::MIN),
                boundary.at(),
            ),
            HoldingBoundary::new(
                boundary.batch(),
                CommitPoint::new(boundary.at().run(), CommitSeq::new(1)),
            ),
            HoldingBoundary::new(boundary.batch(), CommitPoint::baseline(another_run)),
        ] {
            let previous = state(&reconciliation);
            assert!(matches!(
                reconciliation.replace_holdings(boundary, &uploaded, 1),
                Err(DisconnectReason::InvalidRequest)
            ));
            assert_eq!(state(&reconciliation), previous);
        }
        reconciliation.pending = Some(pending(2, &[key(0)], now));
        let previous = state(&reconciliation);
        assert!(matches!(
            reconciliation.replace_holdings(boundary, &uploaded, 1),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(state(&reconciliation), previous);
    }

    // 数量、严格键序、运行与观察约束全部校验后才发布，拒绝不留下部分新 H。
    #[test]
    fn malformed_entries_and_capacity_reject_replacement_atomically() {
        let now = Instant::now();
        let mut reconciliation = confirmed(1, now);
        let at = reconciliation.holding_boundary().unwrap().at();
        reconciliation.confirmed.as_mut().unwrap().at =
            CommitPoint::new(at.run(), CommitSeq::new(2));
        let boundary = reconciliation.holding_boundary().unwrap();
        reconciliation.dirty.insert(key(0));
        reconciliation.blocked.insert(key(0));
        let uploaded = entries(&reconciliation);
        let mut old_observed = uploaded.clone();
        old_observed[1].observed = at;
        let mut future = uploaded.clone();
        future[1].observed = CommitPoint::new(at.run(), CommitSeq::new(3));
        let mut different_run = uploaded.clone();
        different_run[1].observed = CommitPoint::baseline(WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(100)),
            epoch: RunEpoch::FIRST,
        });
        for entries in [
            vec![uploaded[0], uploaded[0]],
            vec![uploaded[1], uploaded[0]],
            old_observed,
            future,
            different_run,
        ] {
            let previous = state(&reconciliation);
            assert!(matches!(
                reconciliation.replace_holdings(boundary, &entries, 2),
                Err(DisconnectReason::InvalidRequest)
            ));
            assert_eq!(state(&reconciliation), previous);
        }
        let previous = state(&reconciliation);
        assert!(matches!(
            reconciliation.replace_holdings(boundary, &uploaded, 1),
            Err(DisconnectReason::Capacity)
        ));
        assert_eq!(state(&reconciliation), previous);
    }

    // O(1) 冻结共享 H/M 根；跨线程与后续丢弃、切点和维护变化不影响旧迭代快照。
    #[test]
    fn owned_holding_snapshot_shares_roots_and_survives_later_mutations() {
        fn assert_send_static<T: Send + 'static>(_: &T) {}

        let now = Instant::now();
        let mut reconciliation = confirmed(127, now);
        let base = reconciliation.holding_boundary().unwrap().at();
        let at = CommitPoint::new(base.run(), CommitSeq::new(2));
        let confirmed = reconciliation.confirmed.as_mut().unwrap();
        confirmed.at = at;
        confirmed.maintained.remove(&key(127));
        let held = reconciliation.held.clone();
        let maintained = reconciliation
            .confirmed
            .as_ref()
            .unwrap()
            .maintained
            .clone();
        assert!(held.ptr_eq(&reconciliation.held));
        assert!(maintained.ptr_eq(&reconciliation.confirmed.as_ref().unwrap().maintained));
        let expected = entries(&reconciliation);
        assert_eq!(expected[0].observed, at);
        assert_eq!(expected[127].observed, base);
        let snapshot = reconciliation.holding_entries().unwrap();
        assert_send_static(&snapshot);
        assert_eq!(snapshot.len(), 128);
        assert!(held.ptr_eq(&reconciliation.held));
        reconciliation.discard(&[key(0), key(127)]);
        let confirmed = reconciliation.confirmed.as_mut().unwrap();
        confirmed.at = CommitPoint::new(base.run(), CommitSeq::new(4));
        confirmed.maintained.remove(&key(1));
        drop(reconciliation);
        let actual = std::thread::spawn(move || {
            let mut actual: Vec<_> = snapshot.collect();
            actual.sort_unstable_by_key(|entry| (entry.key.space().0, entry.key.coords()));
            actual
        })
        .join()
        .unwrap();
        assert_eq!(actual, expected);
    }

    // 快照取消时也按预算回收 H/M，旧 owner 已释放时不会将整棵根留给一次 drop。
    #[test]
    fn frozen_holding_snapshot_retires_both_owned_roots_under_budget() {
        let now = Instant::now();
        let reconciliation = confirmed(2, now);
        let mut snapshot = reconciliation.holding_entries().unwrap();
        drop(reconciliation);
        assert!(!snapshot.retire_step(0));
        assert!(!snapshot.retire_step(1));
        assert_eq!(snapshot.len(), 2);
        assert!(!snapshot.retire_step(2));
        assert_eq!(snapshot.len(), 0);
        assert!(!snapshot.retire_step(1));
        assert!(snapshot.retire_step(2));
        assert!(snapshot.retire_step(0));
    }

    // 审计预算覆盖 H 之外仍存在的维护与需求工作，丢弃或新加载需求均不会被低估。
    #[test]
    fn holding_work_budget_includes_maintenance_and_demand_without_held_entries() {
        let now = Instant::now();
        let mut reconciliation = confirmed(2, now);
        reconciliation.discard(&[key(0), key(1), key(2)]);
        assert_eq!(reconciliation.held_len(), 0);
        assert_eq!(reconciliation.holding_work_len(), 3);
        reconciliation.change_range(Some(&range(2)), &range(0));
        assert_eq!(reconciliation.desired_len(), 1);
        assert_eq!(reconciliation.holding_work_len(), 3);
        reconciliation.change_range(Some(&range(0)), &range(4));
        assert_eq!(reconciliation.holding_work_len(), 5);
        assert_eq!(reconciliation.missing.len(), 5);
    }

    // 逻辑计费跟随真实领域类型布局，空集合仍覆盖固定对象并拒绝乘加溢出。
    #[test]
    fn holding_audit_bytes_uses_owned_layout_and_checked_arithmetic() {
        let fixed = size_of::<Reconciliation>()
            + size_of::<HoldingEntries>()
            + size_of::<HoldingReplacement>()
            + size_of::<HoldingRetirement>();
        let per_entry = size_of::<(ChunkKey, Held)>() * 4 + size_of::<ChunkKey>() * 9;
        assert_eq!(holding_audit_bytes(0), Some(fixed));
        assert_eq!(holding_audit_bytes(3), Some(fixed + per_entry * 3));
        assert_eq!(holding_audit_bytes(usize::MAX), None);
        let last = (usize::MAX - fixed) / per_entry;
        assert!(holding_audit_bytes(last).is_some());
        assert_eq!(holding_audit_bytes(last + 1), None);
    }

    // 最新需求已满足也不能取消旧冻结批次的回执期限。
    #[test]
    fn satisfied_demand_does_not_cancel_pending_batch_deadline() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = demanded(0);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge_at(batch, false, &[], 16, now)
            .unwrap();
        let later = now + wait * 10;
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(pending(2, &[key(0)], later));
        reconciliation.change_range(Some(&range(0)), &range(0));
        assert!(
            reconciliation
                .timed_out_batch(later + wait / 2, wait)
                .is_none()
        );
        assert!(reconciliation.timed_out_batch(later + wait, wait).is_some());
    }
}
