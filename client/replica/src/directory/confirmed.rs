use imbl::{HashMap, HashSet};
use net::{BatchChange, BatchManifest, HoldingEntry};
use space::ChunkKey;
use world_state::{ChunkRevisionId, ChunkSnapshot, CommitPoint};

use crate::{ExitPolicy, ReplicaError, ReplicaLimits};

/// 同时持有 H、M 及其派生账目，所有修改只经过领域操作。
#[derive(Debug, Clone, Default)]
pub(crate) struct ConfirmedDirectory {
    pub(super) chunks: HashMap<ChunkKey, HeldChunk>,
    pub(super) maintained: HashSet<ChunkKey>,
    pub(super) held_bytes: usize,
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
    pub(super) clone_count: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
}

pub(crate) struct HoldingEntries {
    chunks: <HashMap<ChunkKey, HeldChunk> as IntoIterator>::IntoIter,
    pub(super) maintained: HashSet<ChunkKey>,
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
