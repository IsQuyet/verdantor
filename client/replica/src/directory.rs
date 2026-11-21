use imbl::{HashMap, HashSet};
use net::{BatchChange, BatchManifest, HoldingEntry};
use space::ChunkKey;
use world_state::{ChunkRevisionId, ChunkSnapshot, CommitPoint};

use crate::{ExitPolicy, ReplicaError, ReplicaLimits};

/// 同时持有 H、M 及其派生账目，所有修改只经过领域操作。
#[derive(Debug, Clone, Default)]
pub(crate) struct ConfirmedDirectory {
    chunks: HashMap<ChunkKey, HeldChunk>,
    maintained: HashSet<ChunkKey>,
    held_bytes: usize,
    visible_count: usize,
}

#[derive(Debug)]
#[cfg_attr(not(test), derive(Clone))]
pub(crate) struct HeldChunk {
    pub(crate) snapshot: ChunkSnapshot,
    // 安装时已验证的版本凭据，不以失配载荷重新计算的值覆盖。
    pub(crate) revision: ChunkRevisionId,
    // 仅缓存状态读取，活 M 的观察切点由 ConfirmedView.at 唯一表达。
    frozen_observed: CommitPoint,
    #[cfg(test)]
    clone_count: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
}

pub(crate) struct HoldingEntries {
    chunks: <HashMap<ChunkKey, HeldChunk> as IntoIterator>::IntoIter,
    maintained: HashSet<ChunkKey>,
    at: CommitPoint,
}

impl Iterator for HoldingEntries {
    type Item = HoldingEntry;

    fn next(&mut self) -> Option<Self::Item> {
        let (key, held) = self.chunks.next()?;
        Some(HoldingEntry {
            key,
            revision: held.revision,
            observed: if self.maintained.contains(&key) {
                self.at
            } else {
                held.frozen_observed
            },
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.chunks.size_hint()
    }
}

impl ExactSizeIterator for HoldingEntries {}

impl ConfirmedDirectory {
    pub(crate) fn holding_entries(&self, at: CommitPoint) -> HoldingEntries {
        HoldingEntries {
            chunks: self.chunks.clone().into_iter(),
            maintained: self.maintained.clone(),
            at,
        }
    }

    pub(crate) fn retained_metadata_bytes(chunks: usize, maintained: usize) -> Option<usize> {
        size_of::<HoldingEntries>()
            .checked_add(chunks.checked_mul(size_of::<(ChunkKey, HeldChunk)>())?)?
            .checked_add(maintained.checked_mul(size_of::<ChunkKey>())?)
    }

    pub(crate) fn held(&self, key: ChunkKey) -> Option<&HeldChunk> {
        self.chunks.get(&key)
    }

    pub(crate) fn maintains(&self, key: ChunkKey) -> bool {
        self.maintained.contains(&key)
    }

    pub(crate) fn observed_at(&self, key: ChunkKey, at: CommitPoint) -> Option<CommitPoint> {
        self.held(key)
            .map(|held| self.effective_observed(key, held, at))
    }

    fn effective_observed(&self, key: ChunkKey, held: &HeldChunk, at: CommitPoint) -> CommitPoint {
        if self.maintains(key) {
            at
        } else {
            held.frozen_observed
        }
    }

    pub(crate) fn holdings(&self, at: CommitPoint) -> impl Iterator<Item = HoldingEntry> + '_ {
        self.chunks.iter().map(move |(&key, held)| HoldingEntry {
            key,
            revision: held.revision,
            observed: self.effective_observed(key, held, at),
        })
    }

    pub(crate) fn visible(&self) -> impl Iterator<Item = &ChunkSnapshot> {
        self.chunks
            .iter()
            .filter(|(key, _)| self.maintained.contains(*key))
            .map(|(_, held)| &held.snapshot)
    }

    pub(crate) const fn len(&self) -> usize {
        self.visible_count
    }

    pub(crate) fn held_len(&self) -> usize {
        self.chunks.len()
    }

    pub(crate) fn check_capacity(&self, limits: ReplicaLimits) -> Result<(), ReplicaError> {
        validate_directory_capacity(
            self.chunks.len(),
            self.maintained.len(),
            self.held_bytes,
            limits,
        )
    }

    /// 完整清单和已就绪结果来自同一批；先收缩再增长，无分配核准最终候选。
    pub(crate) fn check_candidate_capacity<'a>(
        &self,
        manifest: &BatchManifest,
        replacements: impl Iterator<Item = &'a ChunkSnapshot> + Clone,
        policy: ExitPolicy,
        limits: ReplicaLimits,
    ) -> Result<(), ReplicaError> {
        let uses_confirmed = !matches!(manifest.change(), BatchChange::Snapshot { .. });
        let (mut held, mut maintained, mut bytes) = if uses_confirmed {
            (self.chunks.len(), self.maintained.len(), self.held_bytes)
        } else {
            (0, 0, 0)
        };
        for &key in manifest.unmaintained() {
            if !uses_confirmed || !self.maintains(key) {
                return Err(ReplicaError::BaseMismatch);
            }
            maintained = maintained.checked_sub(1).ok_or(ReplicaError::Capacity)?;
            if policy == ExitPolicy::Discard
                && let Some(previous) = self.held(key)
            {
                held = held.checked_sub(1).ok_or(ReplicaError::Capacity)?;
                bytes = held_charge(&previous.snapshot)
                    .and_then(|charge| bytes.checked_sub(charge))
                    .ok_or(ReplicaError::Capacity)?;
            }
        }
        // 清单保证 required 与退出集合不相交；先扣完所有旧 H，避免顺序影响峰值。
        if uses_confirmed {
            for snapshot in replacements.clone() {
                if let Some(previous) = self.held(snapshot.key()) {
                    held = held.checked_sub(1).ok_or(ReplicaError::Capacity)?;
                    bytes = held_charge(&previous.snapshot)
                        .and_then(|charge| bytes.checked_sub(charge))
                        .ok_or(ReplicaError::Capacity)?;
                }
            }
        }
        for snapshot in replacements {
            held = held.checked_add(1).ok_or(ReplicaError::Capacity)?;
            maintained = maintained
                .checked_add(usize::from(
                    !uses_confirmed || !self.maintains(snapshot.key()),
                ))
                .ok_or(ReplicaError::Capacity)?;
            bytes = held_charge(snapshot)
                .and_then(|charge| bytes.checked_add(charge))
                .ok_or(ReplicaError::Capacity)?;
        }
        validate_directory_capacity(held, maintained, bytes, limits)
    }

    pub(crate) fn install(
        &mut self,
        snapshot: ChunkSnapshot,
        revision: ChunkRevisionId,
        at: CommitPoint,
    ) -> Result<(), ReplicaError> {
        let key = snapshot.key();
        let previous = self.held(key);
        let previous_bytes = previous.map_or(Some(0), |held| held_charge(&held.snapshot));
        let held_bytes = previous_bytes
            .and_then(|bytes| self.held_bytes.checked_sub(bytes))
            .and_then(|bytes| bytes.checked_add(held_charge(&snapshot)?))
            .ok_or(ReplicaError::Capacity)?;
        let maintained = self.maintains(key);
        let visible_count = self
            .visible_count
            .checked_add(usize::from(previous.is_none() || !maintained))
            .ok_or(ReplicaError::Capacity)?;
        self.chunks.insert(
            key,
            HeldChunk {
                snapshot,
                revision,
                frozen_observed: at,
                #[cfg(test)]
                clone_count: None,
            },
        );
        if !maintained {
            self.maintained.insert(key);
        }
        self.held_bytes = held_bytes;
        self.visible_count = visible_count;
        Ok(())
    }

    /// 退出只冻结对应缓存，其他活 M 条目不随组切点逐项改写。
    pub(crate) fn exit(
        &mut self,
        key: ChunkKey,
        base: CommitPoint,
        policy: ExitPolicy,
    ) -> Result<bool, ReplicaError> {
        if !self.maintains(key) {
            return Err(ReplicaError::BaseMismatch);
        }
        let present = self.held(key).is_some();
        let visible_count = self
            .visible_count
            .checked_sub(usize::from(present))
            .ok_or(ReplicaError::Capacity)?;
        let discarded = if policy == ExitPolicy::Discard {
            self.discard(key)?
        } else {
            if let Some(held) = self.chunks.get_mut(&key) {
                held.frozen_observed = base;
            }
            false
        };
        self.maintained.remove(&key);
        self.visible_count = visible_count;
        Ok(discarded)
    }

    /// 实际丢弃只删除 H，不改变 M 与当前组切点。
    pub(crate) fn discard(&mut self, key: ChunkKey) -> Result<bool, ReplicaError> {
        let Some(held) = self.held(key) else {
            return Ok(false);
        };
        let held_bytes = held_charge(&held.snapshot)
            .and_then(|bytes| self.held_bytes.checked_sub(bytes))
            .ok_or(ReplicaError::Capacity)?;
        let visible_count = self
            .visible_count
            .checked_sub(usize::from(self.maintains(key)))
            .ok_or(ReplicaError::Capacity)?;
        self.chunks.remove(&key);
        self.held_bytes = held_bytes;
        self.visible_count = visible_count;
        Ok(true)
    }

    #[cfg(test)]
    pub(crate) fn shares_held_root(&self, other: &Self) -> bool {
        self.chunks.ptr_eq(&other.chunks)
    }

    #[cfg(test)]
    pub(crate) fn shares_maintained_root(&self, other: &Self) -> bool {
        self.maintained.ptr_eq(&other.maintained)
    }

    #[cfg(test)]
    pub(crate) fn corrupt_payload(&mut self, snapshot: ChunkSnapshot) {
        let held = self.chunks.get_mut(&snapshot.key()).unwrap();
        self.held_bytes = self.held_bytes - held_charge(&held.snapshot).unwrap()
            + held_charge(&snapshot).unwrap();
        held.snapshot = snapshot;
    }
}

fn validate_directory_capacity(
    held: usize,
    maintained: usize,
    bytes: usize,
    limits: ReplicaLimits,
) -> Result<(), ReplicaError> {
    if held > limits.confirmed_chunks.get()
        || maintained > limits.confirmed_chunks.get()
        || bytes > limits.confirmed_bytes.get()
    {
        return Err(ReplicaError::Capacity);
    }
    Ok(())
}

fn held_charge(snapshot: &ChunkSnapshot) -> Option<usize> {
    snapshot
        .payload_bytes()
        .checked_add(size_of::<ChunkRevisionId>())
}

#[cfg(test)]
impl Clone for HeldChunk {
    fn clone(&self) -> Self {
        if let Some(counter) = &self.clone_count {
            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Self {
            snapshot: self.snapshot.clone(),
            revision: self.revision,
            frozen_observed: self.frozen_observed,
            clone_count: self.clone_count.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap as ModelMap, HashSet as ModelSet},
        num::NonZeroUsize,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use content::{ContentChunk, compile};
    use net::{InterestApproval, InterestCapacity, InterestRequest, InterestVersion};
    use proptest::prelude::*;
    use space::SpaceId;
    use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
    use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};

    use super::*;

    fn at(sequence: u64) -> CommitPoint {
        CommitPoint::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            world_state::CommitSeq::new(sequence),
        )
    }

    fn key(x: i64) -> ChunkKey {
        ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
    }

    fn snapshots(count: i64) -> Vec<ChunkSnapshot> {
        let content = Arc::new(compile(&[]).unwrap());
        let data = ChunkData::from_fn(|index| {
            if index == ChunkIndex::new(0).unwrap() {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        let mixed = ContentChunk::new(Arc::clone(&content), data).unwrap();
        let uniform = ContentChunk::new(content, ChunkData::uniform(VoxelSample::AIR)).unwrap();
        (0..count)
            .map(|x| {
                ChunkSnapshot::baseline(
                    at(0).run(),
                    key(x),
                    GenerationId::from_hash(blake3::hash(b"directory-accounting")),
                    if x % 2 == 0 {
                        mixed.clone()
                    } else {
                        uniform.clone()
                    },
                )
            })
            .collect()
    }

    fn limits(chunks: usize, bytes: usize) -> ReplicaLimits {
        ReplicaLimits {
            pending_batches: NonZeroUsize::MIN,
            chunks_per_batch: NonZeroUsize::new(chunks).unwrap(),
            staged_chunks: NonZeroUsize::new(chunks).unwrap(),
            staged_bytes: NonZeroUsize::new(bytes).unwrap(),
            rebuild_bytes: NonZeroUsize::new(1_000_000).unwrap(),
            confirmed_chunks: NonZeroUsize::new(chunks).unwrap(),
            confirmed_bytes: NonZeroUsize::new(bytes).unwrap(),
            max_wait: Duration::from_secs(5),
        }
    }

    #[derive(Clone)]
    struct ModelHeld {
        snapshot: ChunkSnapshot,
        revision: ChunkRevisionId,
        observed: CommitPoint,
    }

    // oracle 独立遍历事实，不调用生产计费函数，也不复用冻结切点的派生算法。
    fn check_model(
        directory: &ConfirmedDirectory,
        held: &ModelMap<ChunkKey, ModelHeld>,
        maintained: &ModelSet<ChunkKey>,
        cut: CommitPoint,
    ) {
        let bytes = held
            .values()
            .map(|held| held.snapshot.payload_bytes() + size_of::<ChunkRevisionId>())
            .sum::<usize>();
        let visible = held.keys().filter(|key| maintained.contains(key)).count();
        assert_eq!(directory.held_bytes, bytes);
        assert_eq!(directory.len(), visible);
        assert_eq!(directory.held_len(), held.len());
        assert_eq!(directory.visible().count(), visible);
        assert_eq!(directory.maintained.len(), maintained.len());
        for x in 0..12 {
            let key = key(x);
            assert_eq!(directory.maintains(key), maintained.contains(&key));
            assert_eq!(
                directory.observed_at(key, cut),
                held.get(&key).map(|held| held.observed)
            );
            assert_eq!(
                directory.held(key).map(|held| held.revision),
                held.get(&key).map(|held| held.revision),
            );
            if let Some(expected) = held.get(&key) {
                let actual = &directory.held(key).unwrap().snapshot;
                assert_eq!(actual.key(), expected.snapshot.key());
                assert_eq!(actual.generation(), expected.snapshot.generation());
                assert_eq!(actual.changed_at(), expected.snapshot.changed_at());
                assert_eq!(
                    actual.column_versions(),
                    expected.snapshot.column_versions()
                );
                assert_eq!(actual.brick_changes(), expected.snapshot.brick_changes());
                assert_eq!(
                    actual.data().content().id(),
                    expected.snapshot.data().content().id()
                );
                for column in [
                    voxel::ColumnKind::Natural,
                    voxel::ColumnKind::Block,
                    voxel::ColumnKind::Liquid,
                ] {
                    assert!(
                        actual
                            .data()
                            .data()
                            .shares_column(expected.snapshot.data().data(), column)
                    );
                }
            }
        }
    }

    fn check_sequences(operations: &[(u8, u8, bool)]) {
        // 每个键、每种载荷只在构造时计算一次身份，序列检查不重复验证域哈希。
        let sources = snapshots(2);
        let snapshots = (0..12)
            .map(|x| {
                std::array::from_fn::<_, 2, _>(|variant| {
                    let source = &sources[variant];
                    let snapshot = ChunkSnapshot::baseline(
                        at(0).run(),
                        key(x),
                        source.generation(),
                        source.data().clone(),
                    );
                    let revision = snapshot.revision_id();
                    (snapshot, revision)
                })
            })
            .collect::<Vec<_>>();
        let mut directory = ConfirmedDirectory::default();
        let mut held = ModelMap::new();
        let mut maintained = ModelSet::new();
        let mut sequence = 0;
        for &(operation, x, mixed) in operations {
            let previous = directory.clone();
            let previous_held = held.clone();
            let previous_maintained = maintained.clone();
            let previous_cut = at(sequence);
            let key = key(i64::from(x));
            match operation {
                0 => {
                    let (snapshot, revision) = &snapshots[usize::from(x)][usize::from(mixed)];
                    directory
                        .install(snapshot.clone(), *revision, at(sequence))
                        .unwrap();
                    held.insert(
                        key,
                        ModelHeld {
                            snapshot: snapshot.clone(),
                            revision: *revision,
                            observed: at(sequence),
                        },
                    );
                    maintained.insert(key);
                }
                1 | 2 => {
                    let policy = if operation == 1 {
                        ExitPolicy::Cache
                    } else {
                        ExitPolicy::Discard
                    };
                    let result = directory.exit(key, at(sequence), policy);
                    if maintained.remove(&key) {
                        let discarded = operation == 2 && held.remove(&key).is_some();
                        assert_eq!(result, Ok(discarded));
                    } else {
                        assert_eq!(result, Err(ReplicaError::BaseMismatch));
                        assert!(directory.shares_held_root(&previous));
                        assert!(directory.shares_maintained_root(&previous));
                    }
                }
                3 => {
                    let expected = held.remove(&key).is_some();
                    assert_eq!(directory.discard(key), Ok(expected));
                    assert!(directory.shares_maintained_root(&previous));
                }
                _ => {
                    sequence += 1;
                    for (key, held) in &mut held {
                        if maintained.contains(key) {
                            held.observed = at(sequence);
                        }
                    }
                    assert!(directory.shares_held_root(&previous));
                    assert!(directory.shares_maintained_root(&previous));
                }
            }
            check_model(&directory, &held, &maintained, at(sequence));
            check_model(
                &previous,
                &previous_held,
                &previous_maintained,
                previous_cut,
            );
        }
    }

    proptest! {
        // 安装、替换、缓存退出、实际丢弃和组切点前进始终符合独立全重算模型。
        #[test]
        fn directory_sequences_match_full_recomputation(
            operations in prop::collection::vec((0_u8..5, 0_u8..12, any::<bool>()), 1..160),
        ) {
            check_sequences(&operations);
        }
    }

    // 大目录克隆不克隆 HeldChunk，小写入仅触发共享路径上的值克隆。
    #[test]
    fn large_shared_directory_clones_only_changed_paths() {
        let snapshots = snapshots(4096);
        let counter = Arc::new(AtomicUsize::new(0));
        let mut directory = ConfirmedDirectory::default();
        for snapshot in &snapshots {
            directory
                .install(snapshot.clone(), snapshot.revision_id(), at(0))
                .unwrap();
            directory
                .chunks
                .get_mut(&snapshot.key())
                .unwrap()
                .clone_count = Some(Arc::clone(&counter));
        }
        counter.store(0, Ordering::Relaxed);
        let mut updated = directory.clone();
        assert_eq!(counter.load(Ordering::Relaxed), 0);
        assert!(updated.shares_held_root(&directory));
        assert!(updated.shares_maintained_root(&directory));
        updated
            .install(snapshots[0].clone(), snapshots[0].revision_id(), at(1))
            .unwrap();
        let cloned = counter.load(Ordering::Relaxed);
        assert!(
            cloned > 0 && cloned < snapshots.len() / 8,
            "克隆值数 {cloned}"
        );
        assert!(!updated.shares_held_root(&directory));
        assert!(updated.shares_maintained_root(&directory));
        assert_eq!(directory.observed_at(key(0), at(0)), Some(at(0)));
        counter.store(0, Ordering::Relaxed);
        let mut discarded = directory.clone();
        assert_eq!(discarded.discard(key(1)), Ok(true));
        let cloned = counter.load(Ordering::Relaxed);
        assert!(
            cloned > 0 && cloned < snapshots.len() / 8,
            "克隆值数 {cloned}"
        );
        assert!(!discarded.shares_held_root(&directory));
        assert!(discarded.shares_maintained_root(&directory));
        assert_eq!(discarded.held_len(), snapshots.len() - 1);
        assert_eq!(discarded.len(), snapshots.len() - 1);
        assert!(discarded.maintains(key(1)));
        assert!(directory.held(key(1)).is_some());
        assert_eq!(discarded.discard(key(1)), Ok(false));
        assert_eq!(discarded.len(), snapshots.len() - 1);
    }

    // 替换费用按减旧加新增量更新，checked 失败前目录事实与共享根均不变。
    #[test]
    fn checked_accounting_failure_preserves_directory_and_roots() {
        let snapshots = snapshots(2);
        let mut directory = ConfirmedDirectory::default();
        directory
            .install(snapshots[0].clone(), snapshots[0].revision_id(), at(0))
            .unwrap();
        directory.held_bytes = usize::MAX;
        let previous = directory.clone();
        assert_eq!(
            directory.install(snapshots[1].clone(), snapshots[1].revision_id(), at(1)),
            Err(ReplicaError::Capacity),
        );
        assert_eq!(directory.held_bytes, usize::MAX);
        assert_eq!(directory.len(), 1);
        assert!(directory.shares_held_root(&previous));
        assert!(directory.shares_maintained_root(&previous));
        directory.held_bytes = 0;
        let previous = directory.clone();
        assert_eq!(directory.discard(key(0)), Err(ReplicaError::Capacity));
        assert_eq!(
            directory.exit(key(0), at(1), ExitPolicy::Discard),
            Err(ReplicaError::Capacity)
        );
        assert!(directory.shares_held_root(&previous));
        assert!(directory.shares_maintained_root(&previous));
        assert_eq!(directory.len(), 1);
    }

    // 拥有迭代器创建只共享H/M根，预算逐项消费时才克隆叶，原确认目录继续持有M。
    #[test]
    fn owned_holding_iterator_shares_roots_before_incremental_projection() {
        let snapshots = snapshots(3);
        let mut directory = ConfirmedDirectory::default();
        for snapshot in snapshots {
            let revision = snapshot.revision_id();
            directory.install(snapshot, revision, at(0)).unwrap();
        }
        let counter = Arc::new(AtomicUsize::new(0));
        for (_, held) in directory.chunks.iter_mut() {
            held.clone_count = Some(Arc::clone(&counter));
        }
        let mut entries = directory.holding_entries(at(4));
        assert!(entries.maintained.ptr_eq(&directory.maintained));
        assert_eq!(counter.load(Ordering::Relaxed), 0);
        assert_eq!(entries.len(), 3);
        assert_eq!(entries.next().unwrap().observed, at(4));
        assert!(counter.load(Ordering::Relaxed) > 0);
        assert_eq!(entries.len(), 2);
        assert_eq!(directory.held_len(), 3);
        drop(entries);
        assert_eq!(directory.len(), 3);
    }

    // 持有元数据沿用安装时凭据，载荷故障不会把重新计算的版本写回事实账。
    #[test]
    fn holding_metadata_uses_the_installed_revision_after_payload_corruption() {
        let original = snapshots(1).pop().unwrap();
        let revision = original.revision_id();
        let mut directory = ConfirmedDirectory::default();
        directory
            .install(original.clone(), revision, at(0))
            .unwrap();
        let corrupted = ChunkSnapshot::baseline(
            at(0).run(),
            key(0),
            original.generation(),
            ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        );
        assert_ne!(corrupted.revision_id(), revision);
        directory.corrupt_payload(corrupted);
        assert_eq!(
            directory.holdings(at(3)).collect::<Vec<_>>(),
            vec![HoldingEntry {
                key: key(0),
                revision,
                observed: at(3)
            }]
        );
        directory.exit(key(0), at(3), ExitPolicy::Cache).unwrap();
        assert_eq!(directory.holdings(at(9)).next().unwrap().observed, at(3));
    }

    fn candidate_batch() -> net::BatchId {
        let id = net::SubscriptionId::new(
            net::SessionId::new(uuid::Uuid::from_u128(2)),
            std::num::NonZeroU64::MIN,
        );
        net::BatchId::new(id, std::num::NonZeroU64::MIN)
    }

    fn approval() -> InterestApproval {
        let request = InterestRequest::new(
            InterestVersion::new(std::num::NonZeroU64::MIN),
            key(0),
            0,
            0,
            0,
            0,
            InterestCapacity::new(8, 8, 16),
        );
        InterestApproval::from_request(candidate_batch().subscription(), request, 0, 0).unwrap()
    }

    // 投影在 COW 前拒绝，扩大和缩小项的迭代顺序不影响整批精确容量接纳。
    #[test]
    fn candidate_projection_is_read_only_and_order_independent_at_exact_capacity() {
        let originals = snapshots(2);
        let replacements: [_; 2] = std::array::from_fn(|index| {
            ChunkSnapshot::baseline(
                at(0).run(),
                key(i64::try_from(index).unwrap()),
                originals[index].generation(),
                originals[1 - index].data().clone(),
            )
        });
        let mut directory = ConfirmedDirectory::default();
        for snapshot in &originals {
            directory
                .install(snapshot.clone(), snapshot.revision_id(), at(0))
                .unwrap();
        }
        let counter = Arc::new(AtomicUsize::new(0));
        for (_, held) in directory.chunks.iter_mut() {
            held.clone_count = Some(Arc::clone(&counter));
        }
        let before = directory.clone();
        let exact = originals
            .iter()
            .map(|snapshot| snapshot.payload_bytes() + size_of::<ChunkRevisionId>())
            .sum::<usize>();
        let manifest = BatchManifest::new(
            candidate_batch(),
            BatchChange::Delta {
                base: at(0),
                target: at(1),
            },
            approval(),
            vec![key(0), key(1)],
        )
        .unwrap();
        for order in [
            [&replacements[0], &replacements[1]],
            [&replacements[1], &replacements[0]],
        ] {
            counter.store(0, Ordering::Relaxed);
            assert_eq!(
                directory.check_candidate_capacity(
                    &manifest,
                    order.into_iter(),
                    ExitPolicy::Cache,
                    limits(2, exact),
                ),
                Ok(())
            );
            assert_eq!(
                directory.check_candidate_capacity(
                    &manifest,
                    order.into_iter(),
                    ExitPolicy::Cache,
                    limits(2, exact - 1),
                ),
                Err(ReplicaError::Capacity)
            );
            assert_eq!(counter.load(Ordering::Relaxed), 0);
            assert!(directory.shares_held_root(&before));
            assert!(directory.shares_maintained_root(&before));
            let mut candidate = directory.clone();
            for &key in manifest.required() {
                candidate.discard(key).unwrap();
                assert_eq!(candidate.check_capacity(limits(2, exact)), Ok(()));
            }
            for snapshot in order {
                candidate
                    .install(snapshot.clone(), snapshot.revision_id(), at(1))
                    .unwrap();
                assert_eq!(candidate.check_capacity(limits(2, exact)), Ok(()));
            }
            assert!(counter.load(Ordering::Relaxed) > 0);
            assert_eq!(candidate.held_bytes, exact);
            assert_eq!(candidate.held_len(), 2);
            assert_eq!(candidate.len(), 2);
            for snapshot in &replacements {
                assert_eq!(
                    candidate.held(snapshot.key()).unwrap().revision,
                    snapshot.revision_id()
                );
            }
        }
        assert_eq!(directory.observed_at(key(0), at(0)), Some(at(0)));
    }

    // 退出缓存、真实丢弃、缺失 H 的 M 与缓存重入共用同一最终投影。
    #[test]
    fn candidate_projection_preserves_exit_policy_reentry_and_missing_held_members() {
        let snapshots = snapshots(3);
        let mut directory = ConfirmedDirectory::default();
        for snapshot in &snapshots {
            directory
                .install(snapshot.clone(), snapshot.revision_id(), at(0))
                .unwrap();
        }
        directory.exit(key(0), at(1), ExitPolicy::Cache).unwrap();
        directory.discard(key(1)).unwrap();
        let manifest = BatchManifest::range(
            candidate_batch(),
            at(1),
            at(2),
            approval(),
            vec![key(0), key(1)],
            vec![key(2)],
        )
        .unwrap();
        for policy in [ExitPolicy::Cache, ExitPolicy::Discard] {
            let count = if policy == ExitPolicy::Cache { 3 } else { 2 };
            let exact = snapshots[..count]
                .iter()
                .map(|snapshot| snapshot.payload_bytes() + size_of::<ChunkRevisionId>())
                .sum::<usize>();
            assert_eq!(
                directory.check_candidate_capacity(
                    &manifest,
                    snapshots[..2].iter(),
                    policy,
                    limits(count, exact),
                ),
                Ok(())
            );
            assert_eq!(
                directory.check_candidate_capacity(
                    &manifest,
                    snapshots[..2].iter(),
                    policy,
                    limits(count, exact - 1),
                ),
                Err(ReplicaError::Capacity)
            );
            assert_eq!(
                directory.check_candidate_capacity(
                    &manifest,
                    snapshots[..2].iter(),
                    policy,
                    limits(1, exact),
                ),
                Err(ReplicaError::Capacity)
            );
            let mut candidate = directory.clone();
            let actual_exit = candidate.exit(key(2), at(1), policy).unwrap();
            assert_eq!(actual_exit, policy == ExitPolicy::Discard);
            for &key in manifest.required() {
                candidate.discard(key).unwrap();
            }
            for snapshot in &snapshots[..2] {
                candidate
                    .install(snapshot.clone(), snapshot.revision_id(), at(2))
                    .unwrap();
            }
            assert_eq!(candidate.check_capacity(limits(count, exact)), Ok(()));
            assert_eq!(candidate.held_len(), count);
            assert_eq!(candidate.maintained.len(), 2);
            assert_eq!(candidate.len(), 2);
            assert_eq!(candidate.held_bytes, exact);
            for x in [0, 1] {
                assert_eq!(candidate.observed_at(key(x), at(2)), Some(at(2)));
            }
            assert_eq!(
                candidate.observed_at(key(2), at(2)),
                if policy == ExitPolicy::Cache {
                    Some(at(1))
                } else {
                    None
                }
            );
        }
        assert_eq!(directory.observed_at(key(0), at(9)), Some(at(1)));
        assert_eq!(directory.held_len(), 2);
        assert_eq!(directory.len(), 1);
    }

    // 退出缺少维护资格的缓存仍在任何候选复制之前报告原有基底错误。
    #[test]
    fn candidate_projection_rejects_exits_without_maintained_membership() {
        let snapshot = snapshots(1).pop().unwrap();
        let mut directory = ConfirmedDirectory::default();
        directory
            .install(snapshot.clone(), snapshot.revision_id(), at(0))
            .unwrap();
        directory.exit(key(0), at(1), ExitPolicy::Cache).unwrap();
        let manifest = BatchManifest::range(
            candidate_batch(),
            at(1),
            at(2),
            approval(),
            vec![],
            vec![key(0)],
        )
        .unwrap();
        assert_eq!(
            directory.check_candidate_capacity(
                &manifest,
                std::iter::empty(),
                ExitPolicy::Cache,
                limits(1, 1_000_000),
            ),
            Err(ReplicaError::BaseMismatch)
        );
        assert_eq!(directory.held_len(), 1);
        assert_eq!(directory.len(), 0);
    }

    // 缓存消耗 H 的字节预算，丢弃载荷后仍保留 M 的数量预算。
    #[test]
    fn capacity_bounds_held_payloads_and_maintained_membership_independently() {
        let snapshots = snapshots(2);
        let mut directory = ConfirmedDirectory::default();
        for snapshot in &snapshots {
            directory
                .install(snapshot.clone(), snapshot.revision_id(), at(0))
                .unwrap();
        }
        let bytes = snapshots
            .iter()
            .map(|snapshot| snapshot.payload_bytes() + size_of::<ChunkRevisionId>())
            .sum::<usize>();
        assert_eq!(directory.check_capacity(limits(2, bytes)), Ok(()));
        directory.exit(key(0), at(3), ExitPolicy::Cache).unwrap();
        assert_eq!(
            directory.check_capacity(limits(2, bytes - 1)),
            Err(ReplicaError::Capacity)
        );
        directory.discard(key(1)).unwrap();
        assert_eq!(directory.len(), 0);
        assert_eq!(directory.held_len(), 1);
        assert_eq!(directory.observed_at(key(0), at(9)), Some(at(3)));
        directory
            .install(snapshots[0].clone(), snapshots[0].revision_id(), at(9))
            .unwrap();
        assert_eq!(
            directory.check_capacity(limits(1, bytes)),
            Err(ReplicaError::Capacity)
        );
    }
}
