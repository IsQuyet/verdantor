use std::{collections::HashMap, sync::Arc, time::Instant};

use net::{BatchManifest, ChunkResult, ServerControl};
use space::ChunkKey;
use world_state::{ChunkSnapshot, ChunkTarget, ChunkUpdate, ChunkUpdateKind};

use super::{
    chunk::{PendingChunk, PendingPayload},
    types::ReceiveOutcome,
    validation::{
        ensure_planning_budget, ensure_staged_input, same_result, staged_rebuild_headroom,
        update_error, validate_base, validate_result, validate_target,
    },
};
use crate::{ConfirmedView, ReplicaError, ReplicaLimits};

pub(super) struct Pending {
    pub(super) manifest: Option<BatchManifest>,
    pub(super) chunks: HashMap<ChunkKey, PendingChunk>,
    pub(super) started: Instant,
    // 仅由本所有者的接纳方法维护，完整重算模型见测试，不参与事实或身份判断。
    pub(super) charged_bytes: usize,
}

impl Pending {
    pub(super) fn new(started: Instant) -> Self {
        Self {
            manifest: None,
            chunks: HashMap::new(),
            started,
            charged_bytes: size_of::<Self>(),
        }
    }

    pub(super) fn install_manifest(
        &mut self,
        manifest: BatchManifest,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        if let Some(previous) = &self.manifest {
            return if *previous == manifest {
                Ok(ReceiveOutcome::Duplicate)
            } else {
                Err(ReplicaError::InvalidManifest)
            };
        }
        for chunk in self.chunks.values() {
            validate_target(&manifest, chunk.target().ok_or(ReplicaError::Capacity)?)?;
            if let PendingPayload::Patch {
                update: Some(update),
                ..
            } = &chunk.payload
            {
                validate_base(&manifest, update)?;
            }
        }
        let charged_bytes = self
            .charged_bytes
            .checked_add(manifest.heap_bytes())
            .ok_or(ReplicaError::Capacity)?;
        self.manifest = Some(manifest);
        self.charged_bytes = charged_bytes;
        Ok(ReceiveOutcome::Staged)
    }

    pub(super) fn insert_chunk_limited(
        &mut self,
        update: ChunkUpdate,
        limits: ReplicaLimits,
        staged_bytes: usize,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        if let Some(manifest) = &self.manifest {
            validate_result(manifest, &update)?;
        }
        let key = update.key();
        if let Some(previous) = self.chunks.get(&key) {
            if previous.target() != Some(update.target()) {
                return Err(ReplicaError::ConflictingResult { key });
            }
            match (&previous.payload, update.kind()) {
                (
                    PendingPayload::Full { .. } | PendingPayload::Cached { .. },
                    ChunkUpdateKind::Patch,
                ) => {
                    // 仅验证目标描述，不声称验证了不再需要的补丁载荷。
                    return Ok(ReceiveOutcome::Stale);
                }
                (
                    PendingPayload::Patch {
                        update: Some(stored),
                        ..
                    },
                    ChunkUpdateKind::Patch,
                ) => {
                    return if *stored == update {
                        Ok(ReceiveOutcome::Duplicate)
                    } else {
                        Err(ReplicaError::ConflictingResult { key })
                    };
                }
                (
                    PendingPayload::Patch {
                        update: None, base, ..
                    },
                    ChunkUpdateKind::Patch,
                ) => {
                    // ChunkUpdate::patch 与 ChunkUpdate::as_patch 均按目标历史及精确基底确定性提取载荷，消费后仍可据此识别重复。
                    return if *base == update.base() {
                        Ok(ReceiveOutcome::Duplicate)
                    } else {
                        Err(ReplicaError::ConflictingResult { key })
                    };
                }
                (_, ChunkUpdateKind::Full) => {}
            }
        }
        let previous_heap = match self.chunks.get(&key) {
            Some(previous) => Some(previous.heap_bytes().ok_or(ReplicaError::Capacity)?),
            None => None,
        };
        let map_slot_bytes = if previous_heap.is_some() {
            0
        } else {
            size_of::<(ChunkKey, PendingChunk)>()
        };
        let input_bytes = size_of::<ChunkResult>()
            .checked_add(update.memory_usage().heap_bytes)
            .and_then(|bytes| bytes.checked_add(map_slot_bytes))
            .ok_or(ReplicaError::Capacity)?;
        ensure_staged_input(staged_bytes, input_bytes, limits)?;
        let available =
            staged_rebuild_headroom(staged_bytes, previous_heap, previous_heap.is_some(), limits)?;
        let next = if update.kind() == ChunkUpdateKind::Full {
            PendingChunk::rebuild_full(update, limits, available)?
        } else {
            PendingChunk::patch(update)
        };
        self.insert_pending(key, next)
    }

    #[cfg(test)]
    pub(super) fn insert_chunk(
        &mut self,
        update: ChunkUpdate,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        let staged_bytes = self.charged_bytes;
        self.insert_chunk_limited(update, super::tests::limits(), staged_bytes)
    }

    pub(super) fn insert_cached_limited(
        &mut self,
        target: ChunkTarget,
        cached: Option<&ChunkSnapshot>,
        limits: ReplicaLimits,
        staged_bytes: usize,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        if let Some(manifest) = &self.manifest {
            validate_target(manifest, &target)?;
        }
        let key = target.key();
        let previous_heap = match self.chunks.get(&key) {
            Some(previous) => Some(previous.heap_bytes().ok_or(ReplicaError::Capacity)?),
            None => None,
        };
        let map_slot_bytes = if previous_heap.is_some() {
            0
        } else {
            size_of::<(ChunkKey, PendingChunk)>()
        };
        let input_bytes = size_of::<ServerControl>()
            .checked_add(target.memory_usage().total_bytes())
            .and_then(|bytes| bytes.checked_add(map_slot_bytes))
            .ok_or(ReplicaError::Capacity)?;
        ensure_staged_input(staged_bytes, input_bytes, limits)?;
        ensure_planning_budget(limits)?;
        target
            .validate()
            .map_err(|error| update_error(key, error))?;
        if let Some(previous) = self.chunks.get(&key) {
            return if previous.target() == Some(&target) {
                Ok(ReceiveOutcome::Duplicate)
            } else {
                Err(ReplicaError::ConflictingResult { key })
            };
        }
        let available =
            staged_rebuild_headroom(staged_bytes, previous_heap, previous_heap.is_some(), limits)?;
        let next = PendingChunk::rebuild_cached(target, cached, limits, available)?;
        self.insert_pending(key, next)
    }

    #[cfg(test)]
    pub(super) fn insert_cached(
        &mut self,
        target: ChunkTarget,
        cached: Option<&ChunkSnapshot>,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        let staged_bytes = self.charged_bytes;
        self.insert_cached_limited(target, cached, super::tests::limits(), staged_bytes)
    }

    fn insert_pending(
        &mut self,
        key: ChunkKey,
        next: PendingChunk,
    ) -> Result<ReceiveOutcome, ReplicaError> {
        let mut charged_bytes = self.charged_bytes;
        if let Some(previous) = self.chunks.get(&key) {
            if let (Some(previous), Some(next)) = (previous.ready(), next.ready())
                && !same_result(previous, next)
            {
                return Err(ReplicaError::ConflictingResult { key });
            }
            if matches!(previous.payload, PendingPayload::Full { .. }) {
                return Ok(ReceiveOutcome::Duplicate);
            }
            charged_bytes = charged_bytes
                .checked_sub(previous.heap_bytes().ok_or(ReplicaError::Capacity)?)
                .ok_or(ReplicaError::Capacity)?;
        } else {
            charged_bytes = charged_bytes
                .checked_add(size_of::<(ChunkKey, PendingChunk)>())
                .ok_or(ReplicaError::Capacity)?;
        }
        charged_bytes = charged_bytes
            .checked_add(next.heap_bytes().ok_or(ReplicaError::Capacity)?)
            .ok_or(ReplicaError::Capacity)?;
        self.chunks.insert(key, next);
        self.charged_bytes = charged_bytes;
        Ok(ReceiveOutcome::Staged)
    }

    pub(super) fn resolve_chunks(
        &mut self,
        confirmed: &Arc<ConfirmedView>,
        limits: ReplicaLimits,
        staged_bytes: usize,
    ) -> Result<bool, ReplicaError> {
        let mut complete = true;
        let mut staged_bytes = staged_bytes;
        for chunk in self.chunks.values_mut() {
            let old_heap = chunk.heap_bytes().ok_or(ReplicaError::Capacity)?;
            chunk.resolve(confirmed, limits, staged_bytes)?;
            let new_heap = chunk.heap_bytes().ok_or(ReplicaError::Capacity)?;
            self.charged_bytes = self
                .charged_bytes
                .checked_sub(old_heap)
                .and_then(|bytes| bytes.checked_add(new_heap))
                .ok_or(ReplicaError::Capacity)?;
            staged_bytes = staged_bytes
                .checked_sub(old_heap)
                .and_then(|bytes| bytes.checked_add(new_heap))
                .ok_or(ReplicaError::Capacity)?;
            complete &= chunk.ready().is_some();
        }
        Ok(complete)
    }

    pub(super) const fn charged_bytes(&self) -> usize {
        self.charged_bytes
    }
}
