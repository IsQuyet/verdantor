use std::sync::{Arc, Weak};

use world_state::{ChunkBase, ChunkSnapshot, ChunkTarget, ChunkUpdate, UpdateError};

use super::validation::{
    check_staged_output, ensure_planning_budget, prepare_rebuild, snapshot_heap_bytes,
    staged_rebuild_headroom, update_error, validate_replacement,
};
use crate::{ConfirmedView, ReplicaError, ReplicaLimits};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RepairStatus {
    None,
    Queued,
    Sent,
}

pub(super) enum PendingPayload {
    Full {
        target: ChunkTarget,
        snapshot: ChunkSnapshot,
    },
    Patch {
        update: Option<ChunkUpdate>,
        base: Option<ChunkBase>,
        ready: Option<ChunkSnapshot>,
    },
    Cached {
        target: ChunkTarget,
    },
}

pub(super) struct PendingChunk {
    pub(super) payload: PendingPayload,
    pub(super) target: Option<ChunkTarget>,
    pub(super) repair: RepairStatus,
    checked_against: Weak<ConfirmedView>,
}

impl PendingChunk {
    pub(super) fn patch(update: ChunkUpdate) -> Self {
        let base = update.base();
        Self {
            payload: PendingPayload::Patch {
                update: Some(update),
                base,
                ready: None,
            },
            target: None,
            repair: RepairStatus::None,
            checked_against: Weak::new(),
        }
    }

    pub(super) fn full(target: ChunkTarget, snapshot: ChunkSnapshot) -> Self {
        Self {
            payload: PendingPayload::Full { target, snapshot },
            target: None,
            repair: RepairStatus::None,
            checked_against: Weak::new(),
        }
    }

    pub(super) fn cached(target: ChunkTarget, ready: Option<ChunkSnapshot>) -> Self {
        let payload = match ready {
            Some(snapshot) => PendingPayload::Full { target, snapshot },
            None => PendingPayload::Cached { target },
        };
        Self {
            payload,
            target: None,
            repair: RepairStatus::None,
            checked_against: Weak::new(),
        }
    }

    pub(super) fn rebuild_full(
        update: ChunkUpdate,
        limits: ReplicaLimits,
        available_staged_bytes: usize,
    ) -> Result<Self, ReplicaError> {
        let key = update.key();
        #[cfg(feature = "profiling-detailed")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "replica.receive.rebuild_full", ?key).entered();
        ensure_planning_budget(limits)?;
        let plan = update
            .plan_resolve(None)
            .map_err(|error| update_error(key, error))?
            .ok_or(ReplicaError::SourceMismatch)?;
        let target_heap = update.target().memory_usage().heap_bytes;
        let prepared = prepare_rebuild(plan, limits, key)?;
        check_staged_output(
            target_heap,
            prepared.memory_usage().heap_bytes,
            available_staged_bytes,
        )?;
        let snapshot = {
            #[cfg(feature = "profiling-detailed")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "replica.receive.finish_full", ?key).entered();
            prepared
                .finish(limits.rebuild_bytes.get())
                .map_err(|error| update_error(key, error))?
        };
        Ok(Self::full(update.into_target(), snapshot))
    }

    pub(super) fn rebuild_cached(
        target: ChunkTarget,
        cached: Option<&ChunkSnapshot>,
        limits: ReplicaLimits,
        available_staged_bytes: usize,
    ) -> Result<Self, ReplicaError> {
        let target_heap = target.memory_usage().heap_bytes;
        let Some(cached) = cached else {
            if target_heap > available_staged_bytes {
                return Err(ReplicaError::Capacity);
            }
            return Ok(Self::cached(target, None));
        };
        ensure_planning_budget(limits)?;
        let plan = match target.plan_rebind_cached(cached) {
            Ok(plan) => plan,
            Err(UpdateError::SourceMismatch) => return Ok(Self::cached(target, None)),
            Err(error) => return Err(update_error(target.key(), error)),
        };
        let prepared = prepare_rebuild(plan, limits, target.key())?;
        check_staged_output(
            target_heap,
            prepared.memory_usage().heap_bytes,
            available_staged_bytes,
        )?;
        let snapshot = match prepared.finish(limits.rebuild_bytes.get()) {
            Ok(snapshot) => Some(snapshot),
            Err(
                UpdateError::SourceMismatch
                | UpdateError::ContentMismatch
                | UpdateError::InvalidContent { .. },
            ) => None,
            Err(error) => return Err(update_error(target.key(), error)),
        };
        Ok(Self::cached(target, snapshot))
    }

    pub(super) fn target(&self) -> Option<&ChunkTarget> {
        match &self.payload {
            PendingPayload::Full { target, .. } | PendingPayload::Cached { target } => Some(target),
            PendingPayload::Patch { update, .. } => update.as_ref().map(ChunkUpdate::target),
        }
        .or(self.target.as_ref())
    }

    pub(super) fn ready(&self) -> Option<&ChunkSnapshot> {
        match &self.payload {
            PendingPayload::Full { snapshot, .. } => Some(snapshot),
            PendingPayload::Patch { ready, .. } => ready.as_ref(),
            PendingPayload::Cached { .. } => None,
        }
    }

    pub(super) fn heap_bytes(&self) -> Option<usize> {
        match &self.payload {
            PendingPayload::Full { target, snapshot } => target
                .memory_usage()
                .heap_bytes
                .checked_add(snapshot_heap_bytes(snapshot)),
            PendingPayload::Patch { update, ready, .. } => {
                let input_heap_bytes = match update {
                    Some(update) => update.memory_usage().heap_bytes,
                    None => self.target.as_ref()?.memory_usage().heap_bytes,
                };
                input_heap_bytes.checked_add(ready.as_ref().map_or(0, snapshot_heap_bytes))
            }
            PendingPayload::Cached { target } => Some(target.memory_usage().heap_bytes),
        }
    }

    pub(super) fn resolve(
        &mut self,
        confirmed: &Arc<ConfirmedView>,
        limits: ReplicaLimits,
        staged_bytes: usize,
    ) -> Result<(), ReplicaError> {
        if Weak::ptr_eq(&self.checked_against, &Arc::downgrade(confirmed)) {
            return Ok(());
        }
        let key = self.target().ok_or(ReplicaError::Capacity)?.key();
        let intact = confirmed
            .directory
            .held(key)
            .filter(|held| held.snapshot.revision_id() == held.revision)
            .zip(confirmed.observed_at(key));
        let should_resolve = matches!(
            &self.payload,
            PendingPayload::Patch {
                update: Some(_),
                ready: None,
                ..
            }
        ) && self.repair == RepairStatus::None;
        if should_resolve {
            ensure_planning_budget(limits)?;
            let snapshot = {
                let PendingPayload::Patch {
                    update: Some(update),
                    ready: None,
                    ..
                } = &self.payload
                else {
                    return Err(ReplicaError::Capacity);
                };
                let plan = update
                    .plan_resolve(intact.map(|(held, observed)| (&held.snapshot, observed)))
                    .map_err(|error| update_error(key, error))?;
                let Some(plan) = plan else {
                    self.repair = RepairStatus::Queued;
                    self.checked_against = Arc::downgrade(confirmed);
                    return Ok(());
                };
                let input_heap = update.memory_usage().heap_bytes;
                let target_heap = update.target().memory_usage().heap_bytes;
                let available =
                    staged_rebuild_headroom(staged_bytes, Some(input_heap), true, limits)?;
                let prepared = prepare_rebuild(plan, limits, key)?;
                check_staged_output(target_heap, prepared.memory_usage().heap_bytes, available)?;
                prepared
                    .finish(limits.rebuild_bytes.get())
                    .map_err(|error| update_error(key, error))?
            };
            let PendingPayload::Patch { update, ready, .. } = &mut self.payload else {
                return Err(ReplicaError::Capacity);
            };
            let Some(update) = update.take() else {
                return Err(ReplicaError::Capacity);
            };
            self.target = Some(update.into_target());
            *ready = Some(snapshot);
        }
        if matches!(self.payload, PendingPayload::Cached { .. })
            && self.repair == RepairStatus::None
        {
            self.repair = RepairStatus::Queued;
        }
        if let (Some((previous, observed)), Some(snapshot)) = (intact, self.ready()) {
            // 只有旧安装凭据失效才失去继承证明，发送过修复请求本身不放宽历史。
            validate_replacement(&previous.snapshot, snapshot, observed)?;
        }
        self.checked_against = Arc::downgrade(confirmed);
        Ok(())
    }
}
