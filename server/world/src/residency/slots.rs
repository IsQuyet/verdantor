use std::collections::{HashMap, HashSet, hash_map::Entry};

use space::ChunkKey;
use world_state::ChunkSnapshot;

use crate::ResidencyError;

use super::types::ResidencyLimits;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WorkState {
    Queued,
    Loading(u64),
    Failed,
    Blocked,
    Deferred,
}

#[derive(Debug)]
pub(super) struct ResidentSlot {
    pub(super) snapshot: ChunkSnapshot,
    // 由不可变 ChunkData 一次派生，随该驻留事实替换或移除，不跨区域扣除共享。
    pub(super) payload_bytes: usize,
}

#[derive(Debug)]
pub(super) enum Slot {
    Pending(WorkState),
    Resident(ResidentSlot),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ResidentUsage {
    pub(super) chunks: usize,
    pub(super) bytes: usize,
}

#[derive(Default)]
pub(super) struct SlotTable {
    pub(super) entries: HashMap<ChunkKey, Slot>,
    // entries 是唯一事实来源，只有 install/evict 可以改变 Resident 及此派生合计。
    pub(super) resident: ResidentUsage,
    // 仅索引 entries 中的 Queued，状态转换在本所有者内同步维护。
    pub(super) queued: HashSet<ChunkKey>,
    // 仅索引 entries 中的 Deferred，状态转换与移除在本所有者内同步维护。
    pub(super) deferred: HashSet<ChunkKey>,
}

#[derive(Debug)]
pub(super) struct PlannedReplaceBatch {
    replacements: Vec<ResidentSlot>,
    keys: HashSet<ChunkKey>,
    bytes: usize,
}

impl PlannedReplaceBatch {
    pub(super) fn snapshots(&self) -> Vec<ChunkSnapshot> {
        self.replacements
            .iter()
            .map(|slot| slot.snapshot.clone())
            .collect()
    }
}

impl SlotTable {
    pub(super) fn pending(&self, key: &ChunkKey) -> Option<WorkState> {
        match self.entries.get(key) {
            Some(Slot::Pending(state)) => Some(*state),
            _ => None,
        }
    }

    // 不暴露可变状态引用，所有非驻留转换都同步更新派发与暂缓索引。
    pub(super) fn set_pending(&mut self, key: ChunkKey, state: WorkState) -> bool {
        let Some(Slot::Pending(previous)) = self.entries.get_mut(&key) else {
            return false;
        };
        *previous = state;
        if state == WorkState::Queued {
            self.queued.insert(key);
        } else {
            self.queued.remove(&key);
        }
        if state == WorkState::Deferred {
            self.deferred.insert(key);
        } else {
            self.deferred.remove(&key);
        }
        true
    }

    pub(super) fn add_desired(&mut self, key: ChunkKey) {
        if let Entry::Vacant(entry) = self.entries.entry(key) {
            entry.insert(Slot::Pending(WorkState::Queued));
            self.queued.insert(key);
        }
    }

    pub(super) fn remove_desired(&mut self, key: ChunkKey) {
        if matches!(self.entries.get(&key), Some(Slot::Pending(_))) {
            self.entries.remove(&key);
            self.queued.remove(&key);
            self.deferred.remove(&key);
        }
    }

    pub(super) fn install(
        &mut self,
        snapshot: ChunkSnapshot,
        limits: ResidencyLimits,
    ) -> Result<(), ResidencyError> {
        let key = snapshot.key();
        let (resident, payload_bytes) = match self.plan_install(&snapshot, limits) {
            Ok(plan) => plan,
            Err(error) => {
                self.set_pending(key, WorkState::Blocked);
                return Err(error);
            }
        };
        self.entries.insert(
            key,
            Slot::Resident(ResidentSlot {
                snapshot,
                payload_bytes,
            }),
        );
        self.queued.remove(&key);
        self.deferred.remove(&key);
        self.resident = resident;
        Ok(())
    }

    fn plan_install(
        &self,
        snapshot: &ChunkSnapshot,
        limits: ResidencyLimits,
    ) -> Result<(ResidentUsage, usize), ResidencyError> {
        let key = snapshot.key();
        let previous = match self.entries.get(&key) {
            Some(Slot::Resident(previous)) => Some(previous.payload_bytes),
            _ => None,
        };
        let chunks = self
            .resident
            .chunks
            .checked_sub(usize::from(previous.is_some()))
            .and_then(|chunks| chunks.checked_add(1))
            .filter(|&chunks| chunks <= limits.max_resident_chunks.get())
            .ok_or(ResidencyError::ResidentLimit { key })?;
        let required = snapshot.data().data().memory_usage().total_bytes();
        let used = self
            .resident
            .bytes
            .checked_sub(previous.unwrap_or(0))
            .ok_or(ResidencyError::PayloadLimit {
                key,
                required,
                remaining: 0,
            })?;
        let remaining = limits.max_resident_bytes.get().checked_sub(used).ok_or(
            ResidencyError::PayloadLimit {
                key,
                required,
                remaining: 0,
            },
        )?;
        let bytes = used
            .checked_add(required)
            .filter(|&bytes| bytes <= limits.max_resident_bytes.get())
            .ok_or(ResidencyError::PayloadLimit {
                key,
                required,
                remaining,
            })?;
        Ok((ResidentUsage { chunks, bytes }, required))
    }

    // 先完成全部可能失败的容量检查，返回无失败安装计划供外部预留屏障使用。
    pub(super) fn plan_replace_batch(
        &self,
        snapshots: Vec<ChunkSnapshot>,
        limits: ResidencyLimits,
    ) -> Result<PlannedReplaceBatch, ResidencyError> {
        let mut bytes = self.resident.bytes;
        let mut replacements = Vec::with_capacity(snapshots.len());
        let mut keys = HashSet::with_capacity(snapshots.len());
        for snapshot in snapshots {
            let key = snapshot.key();
            if !keys.insert(key) {
                return Err(ResidencyError::DuplicateUpdate { key });
            }
            let Some(Slot::Resident(previous)) = self.entries.get(&key) else {
                return Err(ResidencyError::NotResident { key });
            };
            bytes =
                bytes
                    .checked_sub(previous.payload_bytes)
                    .ok_or(ResidencyError::PayloadLimit {
                        key,
                        required: 0,
                        remaining: 0,
                    })?;
            let payload_bytes = snapshot.data().data().memory_usage().total_bytes();
            replacements.push(ResidentSlot {
                snapshot,
                payload_bytes,
            });
        }
        for replacement in &replacements {
            let key = replacement.snapshot.key();
            let remaining = limits.max_resident_bytes.get().saturating_sub(bytes);
            bytes = bytes
                .checked_add(replacement.payload_bytes)
                .filter(|&total| total <= limits.max_resident_bytes.get())
                .ok_or(ResidencyError::PayloadLimit {
                    key,
                    required: replacement.payload_bytes,
                    remaining,
                })?;
        }
        Ok(PlannedReplaceBatch {
            replacements,
            keys,
            bytes,
        })
    }

    // 安装计划已经通过全部校验，本步只做无失败写入。
    pub(super) fn apply_planned_batch(
        &mut self,
        planned: PlannedReplaceBatch,
    ) -> HashSet<ChunkKey> {
        for replacement in planned.replacements {
            self.entries
                .insert(replacement.snapshot.key(), Slot::Resident(replacement));
        }
        self.resident.bytes = planned.bytes;
        planned.keys
    }

    pub(super) fn evict(&mut self, keys: &[ChunkKey]) -> Result<(), ResidencyError> {
        let Some(&first) = keys.first() else {
            return Ok(());
        };
        // keys 来自本表一次只读收集的唯一候选，全部 checked 预检后才移除任何驻留事实。
        let mut removed_bytes = 0_usize;
        for key in keys {
            let Some(Slot::Resident(resident)) = self.entries.get(key) else {
                return Err(ResidencyError::SourceMismatch { key: *key });
            };
            removed_bytes = removed_bytes.checked_add(resident.payload_bytes).ok_or(
                ResidencyError::PayloadLimit {
                    key: *key,
                    required: resident.payload_bytes,
                    remaining: 0,
                },
            )?;
        }
        let chunks = self
            .resident
            .chunks
            .checked_sub(keys.len())
            .ok_or(ResidencyError::ResidentLimit { key: first })?;
        let bytes =
            self.resident
                .bytes
                .checked_sub(removed_bytes)
                .ok_or(ResidencyError::PayloadLimit {
                    key: first,
                    required: removed_bytes,
                    remaining: self.resident.bytes,
                })?;
        for key in keys {
            self.entries.remove(key);
        }
        self.resident = ResidentUsage { chunks, bytes };
        for (&key, slot) in &mut self.entries {
            if let Slot::Pending(state @ WorkState::Blocked) = slot {
                *state = WorkState::Queued;
                self.queued.insert(key);
            }
        }
        Ok(())
    }
}
