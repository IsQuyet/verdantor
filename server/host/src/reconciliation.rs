use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU64,
    time::{Duration, Instant},
};

use imbl::HashSet as PersistentSet;
use net::{BatchChange, BatchId, BatchManifest, SubscriptionId};
use space::{ChunkKey, ChunkRange};
use voxel::Lookup;
use world::Residency;
use world_state::{ChunkBase, ChunkRevisionId, ChunkUpdate, CommitPoint};
use worldgen::Generator;

use crate::DisconnectReason;

struct Confirmed {
    batch: BatchId,
    at: CommitPoint,
    maintained: PersistentSet<ChunkKey>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    revision: ChunkRevisionId,
    // 活跃项的观察点由 Confirmed 持有，此槽只在退出缓存后作为观察事实。
    cached_observed: CommitPoint,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RepairState {
    Unrequested,
    Queued,
    Sent,
}

struct FrozenTarget {
    full: ChunkUpdate,
    // 有基底表示原初发的是 Patch，Full 初发不接受 MissingBase。
    base: Option<ChunkBase>,
    repair: RepairState,
}

struct Pending {
    manifest: BatchManifest,
    maintained: PersistentSet<ChunkKey>,
    targets: HashMap<ChunkKey, FrozenTarget>,
    // 只在冻结目标集合构造时累加，传输接纳不能释放修复所需的完整目标。
    payload_bytes: usize,
    started: Instant,
}

/// 仅由采用回执推进维护集合和切点，范围更新不追溯改写在途批次。
pub(crate) struct Reconciliation {
    confirmed: Option<Confirmed>,
    pending: Option<Pending>,
    // 以下键集均由成员事件维护。desired、dirty、missing、blocked 均不超过当前 load；
    // exits 不超过下一次确认将安装的 maintained。移动时立即清理退出的本地检查工作。
    desired: HashSet<ChunkKey>,
    dirty: HashSet<ChunkKey>,
    missing: HashSet<ChunkKey>,
    blocked: HashSet<ChunkKey>,
    exits: HashSet<ChunkKey>,
    // 连续未满足需求的起点独立于批次，空增量和部分采用不能续期。
    missing_since: Option<Instant>,
    held: HashMap<ChunkKey, Held>,
    #[cfg(test)]
    snapshot_checks: usize,
    #[cfg(test)]
    range_changes: usize,
}

impl Reconciliation {
    pub(crate) fn new() -> Self {
        Self {
            confirmed: None,
            pending: None,
            desired: HashSet::new(),
            dirty: HashSet::new(),
            missing: HashSet::new(),
            blocked: HashSet::new(),
            exits: HashSet::new(),
            missing_since: None,
            held: HashMap::new(),
            #[cfg(test)]
            snapshot_checks: 0,
            #[cfg(test)]
            range_changes: 0,
        }
    }

    pub(crate) fn change_range(
        &mut self,
        previous: Option<&ChunkRange>,
        next: &ChunkRange,
        now: Instant,
    ) {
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
            &mut self.desired,
            &mut self.dirty,
            &mut self.missing,
            &mut self.blocked,
            &mut self.exits,
        ] {
            compact_keys(set);
        }
        self.refresh_deadline(now);
    }

    fn next_maintains(&self, key: ChunkKey) -> bool {
        self.pending.as_ref().map_or_else(
            || {
                self.confirmed
                    .as_ref()
                    .is_some_and(|confirmed| confirmed.maintained.contains(&key))
            },
            |pending| pending.maintained.contains(&key),
        )
    }

    fn refresh_missing(&mut self, key: ChunkKey) {
        if self.desired.contains(&key)
            && !(self.held.contains_key(&key)
                && self
                    .confirmed
                    .as_ref()
                    .is_some_and(|confirmed| confirmed.maintained.contains(&key)))
        {
            self.missing.insert(key);
        } else {
            self.missing.remove(&key);
        }
    }

    fn refresh_deadline(&mut self, now: Instant) {
        if self.missing.is_empty() {
            self.missing_since = None;
        } else {
            self.missing_since.get_or_insert(now);
        }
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
            self.desired.capacity(),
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

    pub(crate) fn timed_out(&self, now: Instant, max_wait: Duration) -> bool {
        self.missing_since
            .is_some_and(|started| now.saturating_duration_since(started) >= max_wait)
            || self
                .pending
                .as_ref()
                .is_some_and(|pending| now.saturating_duration_since(pending.started) >= max_wait)
    }

    pub(crate) fn acknowledge(
        &mut self,
        batch: BatchId,
        sending: bool,
        discarded: &[ChunkKey],
        held_limit: usize,
        now: Instant,
    ) -> Result<(), DisconnectReason> {
        let Some(pending) = &self.pending else {
            return Err(DisconnectReason::InvalidRequest);
        };
        if pending.manifest.id() != batch
            || sending
            || pending
                .targets
                .values()
                .any(|target| target.repair == RepairState::Queued)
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
            .filter(|key| !self.held.contains_key(key))
            .count();
        let removed = discarded
            .iter()
            .filter(|key| self.held.contains_key(key))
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
        let pending = self
            .pending
            .take()
            .ok_or(DisconnectReason::InvalidRequest)?;
        let observed = pending.manifest.change().target();
        for (key, target) in pending.targets {
            self.held.insert(
                key,
                Held {
                    revision: target.full.revision(),
                    cached_observed: observed,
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
            maintained: pending.maintained,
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
        self.discard(discarded, now);
        Ok(())
    }

    pub(crate) fn held_len(&self) -> usize {
        self.held.len()
    }

    pub(crate) fn discard(&mut self, keys: &[ChunkKey], now: Instant) {
        for &key in keys {
            self.held.remove(&key);
            if self.desired.contains(&key) {
                self.dirty.insert(key);
            }
            self.refresh_missing(key);
        }
        compact_keys(&mut self.missing);
        self.refresh_deadline(now);
    }

    fn effective_base(&self, key: ChunkKey) -> Option<ChunkBase> {
        // 首次 Snapshot 是新的生命周期边界，不能借用其他生命周期的持有账。
        let confirmed = self.confirmed.as_ref()?;
        let held = self.held.get(&key)?;
        let observed = if confirmed.maintained.contains(&key) {
            confirmed.at
        } else {
            held.cached_observed
        };
        Some(ChunkBase {
            observed,
            revision: held.revision,
        })
    }

    pub(crate) fn payload_bytes(&self) -> usize {
        self.pending
            .as_ref()
            .map_or(0, |pending| pending.payload_bytes)
    }

    pub(crate) fn repair_target(
        &self,
        batch: BatchId,
        key: ChunkKey,
        revision: ChunkRevisionId,
    ) -> Result<Option<&ChunkUpdate>, DisconnectReason> {
        let pending = self
            .pending
            .as_ref()
            .filter(|pending| pending.manifest.id() == batch)
            .ok_or(DisconnectReason::InvalidRequest)?;
        let target = pending
            .targets
            .get(&key)
            .filter(|target| target.base.is_some() && target.full.revision() == revision)
            .ok_or(DisconnectReason::InvalidRequest)?;
        Ok((target.repair == RepairState::Unrequested).then_some(&target.full))
    }

    pub(crate) fn queue_repair(&mut self, key: ChunkKey) -> Result<(), DisconnectReason> {
        let target = self
            .pending
            .as_mut()
            .and_then(|pending| pending.targets.get_mut(&key))
            .filter(|target| target.base.is_some() && target.repair == RepairState::Unrequested)
            .ok_or(DisconnectReason::InvalidRequest)?;
        target.repair = RepairState::Queued;
        Ok(())
    }

    pub(crate) fn repair_sent(&mut self, key: ChunkKey) -> Result<(), DisconnectReason> {
        let target = self
            .pending
            .as_mut()
            .and_then(|pending| pending.targets.get_mut(&key))
            .filter(|target| target.repair == RepairState::Queued)
            .ok_or(DisconnectReason::InvalidRequest)?;
        target.repair = RepairState::Sent;
        Ok(())
    }

    pub(crate) fn prepare<G: Generator + 'static>(
        &mut self,
        id: SubscriptionId,
        residency: &Residency<G>,
        now: Instant,
    ) -> Result<Option<(BatchManifest, Vec<ChunkUpdate>)>, DisconnectReason> {
        if self.pending.is_some() || !self.blocked.is_empty() {
            return Ok(None);
        }
        let target = residency.published_at();
        let mut maintained = self
            .confirmed
            .as_ref()
            .map_or_else(PersistentSet::new, |confirmed| confirmed.maintained.clone());
        for key in &self.exits {
            maintained.remove(key);
        }
        let mut membership_changed = !self.exits.is_empty();
        let mut updates = Vec::new();
        let mut targets = HashMap::new();
        let mut payload_bytes = 0_usize;
        let mut awaiting = Vec::new();
        for &key in &self.dirty {
            let maintained_before = self
                .confirmed
                .as_ref()
                .is_some_and(|confirmed| confirmed.maintained.contains(&key));
            let base = self.effective_base(key);
            #[cfg(test)]
            {
                self.snapshot_checks += 1;
            }
            let Lookup::Known(snapshot) = residency.snapshot(key) else {
                if maintained_before {
                    self.blocked.insert(key);
                } else {
                    awaiting.push(key);
                }
                continue;
            };
            if !maintained_before {
                maintained.insert(key);
                membership_changed = true;
            }
            if maintained_before
                && base.is_some_and(|base| {
                    snapshot.brick_changes().since(base.observed.seq()) == [0; 3]
                })
            {
                continue;
            }
            let full = ChunkUpdate::full(snapshot);
            let update = match base {
                Some(base) => full
                    .as_patch(base)
                    .map_err(|_| DisconnectReason::InvalidRequest)?,
                None => full.clone(),
            };
            payload_bytes = payload_bytes
                .checked_add(full.memory_usage().total_bytes())
                .ok_or(DisconnectReason::Capacity)?;
            targets.insert(
                key,
                FrozenTarget {
                    full,
                    base,
                    repair: RepairState::Unrequested,
                },
            );
            updates.push(update);
        }
        // 首次进入的未知项由后续 Installed 通知重新唤醒；已有维护责任的缺口阻塞切点。
        for key in awaiting {
            self.dirty.remove(&key);
        }
        compact_keys(&mut self.dirty);
        if !self.blocked.is_empty() {
            return Ok(None);
        }
        updates.sort_unstable_by_key(|update| (update.key().space().0, update.key().coords()));
        let required = updates.iter().map(ChunkUpdate::key).collect();
        let manifest = self.manifest(id, &maintained, membership_changed, target, required)?;
        // 到这里已完整检查目标切点；成功冻结或确证无需新批时才消费本地检查工作。
        self.dirty = HashSet::new();
        let Some(manifest) = manifest else {
            return Ok(None);
        };
        self.exits = HashSet::new();
        self.pending = Some(Pending {
            manifest: manifest.clone(),
            maintained,
            targets,
            payload_bytes,
            started: now,
        });
        Ok(Some((manifest, updates)))
    }

    fn manifest(
        &self,
        id: SubscriptionId,
        maintained: &PersistentSet<ChunkKey>,
        membership_changed: bool,
        target: CommitPoint,
        required: Vec<ChunkKey>,
    ) -> Result<Option<BatchManifest>, DisconnectReason> {
        let manifest = match &self.confirmed {
            None => {
                if maintained.is_empty() && !self.desired.is_empty() {
                    return Ok(None);
                }
                BatchManifest::new(
                    BatchId::new(id, NonZeroU64::MIN),
                    BatchChange::Snapshot { at: target },
                    required,
                )
            }
            Some(previous) => {
                if !membership_changed && previous.at == target && required.is_empty() {
                    return Ok(None);
                }
                let serial = previous
                    .batch
                    .serial()
                    .get()
                    .checked_add(1)
                    .and_then(NonZeroU64::new)
                    .ok_or(DisconnectReason::InvalidRequest)?;
                let batch = BatchId::new(id, serial);
                if membership_changed || previous.at == target {
                    BatchManifest::range(
                        batch,
                        previous.at,
                        target,
                        required,
                        self.exits.iter().copied().collect(),
                    )
                } else {
                    BatchManifest::new(
                        batch,
                        BatchChange::Delta {
                            base: previous.at,
                            target,
                        },
                        required,
                    )
                }
            }
        }
        .map_err(|_| DisconnectReason::InvalidRequest)?;
        Ok(Some(manifest))
    }
}

fn compact_keys(keys: &mut HashSet<ChunkKey>) {
    if keys.capacity() > keys.len().saturating_mul(4) {
        keys.shrink_to_fit();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use content::{ContentChunk, compile};
    use net::SessionId;
    use space::SpaceId;
    use voxel::{ChunkData, VoxelSample};
    use world_state::{ChunkSnapshot, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun};

    use super::*;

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

    fn demanded(last: i64, now: Instant) -> Reconciliation {
        let mut reconciliation = Reconciliation::new();
        reconciliation.change_range(None, &range(last), now);
        reconciliation
    }

    fn pending(serial: u64, keys: &[ChunkKey], started: Instant) -> Pending {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        let targets: HashMap<_, _> = keys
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
                (
                    key,
                    FrozenTarget {
                        full,
                        base: None,
                        repair: RepairState::Unrequested,
                    },
                )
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
                keys.to_vec(),
            )
            .unwrap(),
            maintained: keys.iter().copied().collect(),
            payload_bytes: targets
                .values()
                .map(|target| target.full.memory_usage().total_bytes())
                .sum(),
            targets,
            started,
        }
    }

    // 空 Delta 只替换确认切点，不改写任何 H 槽，活跃观察点仍随确认切点推进。
    #[test]
    fn empty_delta_acknowledgement_advances_effective_observation_without_rewriting_held() {
        let now = Instant::now();
        let keys = [key(0), key(1)];
        let mut reconciliation = demanded(1, now);
        let first = pending(1, &keys, now);
        let initial = first.manifest.id();
        let base = first.manifest.change().target();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge(initial, false, &[], 2, now)
            .unwrap();
        let held = reconciliation.held.clone();
        let at = CommitPoint::new(base.run(), CommitSeq::new(1));
        let mut next = pending(2, &[], now);
        let batch = next.manifest.id();
        next.manifest =
            BatchManifest::new(batch, BatchChange::Delta { base, target: at }, Vec::new()).unwrap();
        next.maintained = keys.into_iter().collect();
        assert!(next.targets.is_empty());
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(next);
        reconciliation
            .acknowledge(batch, false, &[], 2, now)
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
        let mut reconciliation = demanded(1, now);
        let first = pending(1, &keys, now);
        let initial = first.manifest.id();
        let base = first.manifest.change().target();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge(initial, false, &[], 2, now)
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
            Vec::new(),
        )
        .unwrap();
        advance.maintained = keys.into_iter().collect();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(advance);
        reconciliation
            .acknowledge(batch, false, &[], 2, now)
            .unwrap();
        assert_eq!(reconciliation.held[&key(0)].cached_observed, base);
        reconciliation.change_range(Some(&range(1)), &span(1, 1), now);
        let exited = CommitPoint::new(base.run(), CommitSeq::new(2));
        let mut exit = pending(3, &[], now);
        let batch = exit.manifest.id();
        exit.manifest =
            BatchManifest::range(batch, previous, exited, Vec::new(), vec![key(0)]).unwrap();
        exit.maintained.insert(key(1));
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(exit);
        reconciliation
            .acknowledge(batch, false, &[], 2, now)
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
            Vec::new(),
        )
        .unwrap();
        advance.maintained.insert(key(1));
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(advance);
        reconciliation
            .acknowledge(batch, false, &[], 2, now)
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
        let mut reconciliation = demanded(0, now);
        let first = pending(1, &[key(0)], now);
        let initial = first.manifest.id();
        let base = first.manifest.change().target();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge(initial, false, &[], 1, now)
            .unwrap();
        reconciliation.change_range(Some(&range(0)), &span(1, 1), now);
        let exited = CommitPoint::new(base.run(), CommitSeq::new(1));
        let mut exit = pending(2, &[], now);
        let batch = exit.manifest.id();
        exit.manifest =
            BatchManifest::range(batch, base, exited, Vec::new(), vec![key(0)]).unwrap();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(exit);
        reconciliation
            .acknowledge(batch, false, &[], 1, now)
            .unwrap();
        assert_eq!(
            reconciliation.effective_base(key(0)).unwrap().observed,
            base
        );
        reconciliation.change_range(Some(&span(1, 1)), &range(0), now);
        let at = CommitPoint::new(base.run(), CommitSeq::new(2));
        let mut enter = pending(3, &[key(0)], now);
        let batch = enter.manifest.id();
        let revision = enter.targets[&key(0)].full.revision();
        enter.manifest = BatchManifest::range(batch, exited, at, vec![key(0)], Vec::new()).unwrap();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(enter);
        reconciliation
            .acknowledge(batch, false, &[], 1, now)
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
        let mut reconciliation = demanded(1, now);
        let first = pending(1, &keys, now);
        let initial = first.manifest.id();
        let base = first.manifest.change().target();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge(initial, false, &[], 2, now)
            .unwrap();
        let at = CommitPoint::new(base.run(), CommitSeq::new(1));
        let mut advance = pending(2, &[], now);
        let batch = advance.manifest.id();
        advance.manifest =
            BatchManifest::new(batch, BatchChange::Delta { base, target: at }, Vec::new()).unwrap();
        advance.maintained = keys.into_iter().collect();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(advance);
        reconciliation.discard(&[key(0)], now);
        reconciliation
            .acknowledge(batch, false, &[], 2, now)
            .unwrap();
        assert!(!reconciliation.held.contains_key(&key(0)));
        assert!(reconciliation.effective_base(key(0)).is_none());
        reconciliation.change_range(Some(&range(1)), &span(1, 1), now);
        let mut exit = pending(3, &[], now);
        let batch = exit.manifest.id();
        exit.manifest = BatchManifest::range(batch, at, at, Vec::new(), vec![key(0)]).unwrap();
        exit.maintained.insert(key(1));
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(exit);
        reconciliation
            .acknowledge(batch, false, &[], 2, now)
            .unwrap();
        assert!(!reconciliation.held.contains_key(&key(0)));
        assert!(reconciliation.effective_base(key(0)).is_none());
        assert_eq!(reconciliation.held.len(), 1);
    }

    // 初始部分采用保留原需求期限，旧在途回执也不能把最新缺失需求视为完成。
    #[test]
    fn partial_adoption_preserves_missing_deadline_across_inflight_demand_updates() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = demanded(0, now);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation.change_range(Some(&range(0)), &range(1), now + wait / 2);
        reconciliation
            .acknowledge(batch, false, &[], 16, now + wait / 2)
            .unwrap();
        assert!(reconciliation.timed_out(now + wait, wait));
    }

    // 需求全部确认后停止就绪计时，后续移动从新缺失开始而不继承旧期限。
    #[test]
    fn satisfied_demand_ends_wait_and_later_movement_starts_a_fresh_deadline() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = demanded(0, now);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge(batch, false, &[], 16, now)
            .unwrap();
        let later = now + wait * 10;
        assert!(!reconciliation.timed_out(later, wait));
        reconciliation.change_range(Some(&range(0)), &range(1), later);
        assert!(!reconciliation.timed_out(later + wait / 2, wait));
        assert!(reconciliation.timed_out(later + wait, wait));
    }

    // 缓存累积超过持有账容量时，拒绝整次回执且不截断旧事实或吞掉待确认批。
    #[test]
    fn held_capacity_failure_preserves_confirmed_facts_and_pending_batch() {
        let now = Instant::now();
        let mut reconciliation = demanded(0, now);
        let first = pending(1, &[key(0)], now);
        let initial = first.manifest.id();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge(initial, false, &[], 1, now)
            .unwrap();
        reconciliation.change_range(Some(&range(0)), &span(1, 1), now);
        let mut next = pending(2, &[key(1)], now);
        let batch = next.manifest.id();
        let at = next.manifest.change().target();
        next.manifest = BatchManifest::range(batch, at, at, vec![key(1)], vec![key(0)]).unwrap();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(next);
        assert!(matches!(
            reconciliation.acknowledge(batch, false, &[], 1, now),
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
            .acknowledge(batch, false, &[key(0)], 1, now)
            .unwrap();
        assert_eq!(reconciliation.held.len(), 1);
        assert!(reconciliation.held.contains_key(&key(1)));
    }

    // 最新需求已满足也不能取消旧冻结批次的回执期限。
    #[test]
    fn satisfied_demand_does_not_cancel_pending_batch_deadline() {
        let now = Instant::now();
        let wait = Duration::from_secs(5);
        let mut reconciliation = demanded(0, now);
        let first = pending(1, &[key(0)], now);
        let batch = first.manifest.id();
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(first);
        reconciliation
            .acknowledge(batch, false, &[], 16, now)
            .unwrap();
        let later = now + wait * 10;
        reconciliation.dirty = HashSet::new();
        reconciliation.exits = HashSet::new();
        reconciliation.pending = Some(pending(2, &[key(0)], later));
        reconciliation.change_range(Some(&range(0)), &range(0), later + wait / 2);
        assert!(!reconciliation.timed_out(later + wait / 2, wait));
        assert!(reconciliation.timed_out(later + wait, wait));
    }
}
