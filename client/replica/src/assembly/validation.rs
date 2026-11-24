use std::cmp::Ordering;

use net::BatchManifest;
use space::ChunkKey;
use voxel::{BrickPosition, ChunkIndex, ColumnKind};
use world_state::{
    ChunkResolvePlan, ChunkSnapshot, ChunkTarget, ChunkUpdate, PreparedChunkResolve, UpdateError,
};

use super::chunk::PendingChunk;
use crate::{ReplicaError, ReplicaLimits};

pub(super) fn ensure_planning_budget(limits: ReplicaLimits) -> Result<(), ReplicaError> {
    if ChunkUpdate::planning_extra_bytes() > limits.rebuild_bytes.get() {
        Err(ReplicaError::Capacity)
    } else {
        Ok(())
    }
}

pub(super) fn prepare_rebuild(
    plan: ChunkResolvePlan<'_>,
    limits: ReplicaLimits,
    key: ChunkKey,
) -> Result<PreparedChunkResolve<'_>, ReplicaError> {
    let rebuild_bytes = limits.rebuild_bytes.get();
    if plan.layout_peak_bytes() > rebuild_bytes {
        return Err(ReplicaError::Capacity);
    }
    let prepared = plan
        .prepare(rebuild_bytes)
        .map_err(|error| update_error(key, error))?;
    if prepared.peak_bytes() > rebuild_bytes {
        return Err(ReplicaError::Capacity);
    }
    Ok(prepared)
}

pub(super) fn update_error(key: ChunkKey, error: UpdateError) -> ReplicaError {
    if matches!(error, UpdateError::Rebuild(_)) {
        ReplicaError::Capacity
    } else {
        ReplicaError::InvalidUpdate { key, error }
    }
}

pub(super) fn ensure_staged_input(
    staged_bytes: usize,
    input_bytes: usize,
    limits: ReplicaLimits,
) -> Result<(), ReplicaError> {
    if staged_bytes
        .checked_add(input_bytes)
        .is_none_or(|total| total > limits.staged_bytes.get())
    {
        Err(ReplicaError::Capacity)
    } else {
        Ok(())
    }
}

pub(super) fn staged_rebuild_headroom(
    staged_bytes: usize,
    replaced_heap_bytes: Option<usize>,
    already_has_slot: bool,
    limits: ReplicaLimits,
) -> Result<usize, ReplicaError> {
    let mut retained = staged_bytes;
    if let Some(bytes) = replaced_heap_bytes {
        retained = retained.checked_sub(bytes).ok_or(ReplicaError::Capacity)?;
    }
    if !already_has_slot {
        retained = retained
            .checked_add(size_of::<(ChunkKey, PendingChunk)>())
            .ok_or(ReplicaError::Capacity)?;
    }
    limits
        .staged_bytes
        .get()
        .checked_sub(retained)
        .ok_or(ReplicaError::Capacity)
}

pub(super) fn snapshot_heap_bytes(snapshot: &ChunkSnapshot) -> usize {
    snapshot.memory_usage().heap_bytes
}

pub(super) fn check_staged_output(
    target_heap_bytes: usize,
    snapshot_heap_bytes: usize,
    available_staged_bytes: usize,
) -> Result<(), ReplicaError> {
    if target_heap_bytes
        .checked_add(snapshot_heap_bytes)
        .is_none_or(|bytes| bytes > available_staged_bytes)
    {
        Err(ReplicaError::Capacity)
    } else {
        Ok(())
    }
}

pub(super) fn validate_result(
    manifest: &BatchManifest,
    update: &ChunkUpdate,
) -> Result<(), ReplicaError> {
    validate_target(manifest, update.target())?;
    validate_base(manifest, update)
}

pub(super) fn validate_target(
    manifest: &BatchManifest,
    target: &ChunkTarget,
) -> Result<(), ReplicaError> {
    if !manifest.contains(target.key()) {
        return Err(ReplicaError::UnexpectedChunk { key: target.key() });
    }
    if !matches!(
        target.changed_at().compare(manifest.change().target()),
        Ok(Ordering::Less | Ordering::Equal)
    ) {
        return Err(ReplicaError::SourceMismatch);
    }
    Ok(())
}

pub(super) fn validate_base(
    manifest: &BatchManifest,
    update: &ChunkUpdate,
) -> Result<(), ReplicaError> {
    if update.base().is_some_and(|base| {
        !matches!(
            base.observed.compare(manifest.change().target()),
            Ok(Ordering::Less | Ordering::Equal)
        )
    }) {
        return Err(ReplicaError::SourceMismatch);
    }
    Ok(())
}

pub(super) fn validate_replacement(
    previous: &ChunkSnapshot,
    next: &ChunkSnapshot,
    observed: world_state::CommitPoint,
) -> Result<(), ReplicaError> {
    let conflict = ReplicaError::ConflictingResult { key: next.key() };
    if previous.changed_at().run() != observed.run()
        || next.changed_at().run() != observed.run()
        || previous.generation() != next.generation()
    {
        return Err(conflict);
    }
    match next.changed_at().compare(previous.changed_at()) {
        Ok(Ordering::Greater) => {}
        Ok(Ordering::Equal) if same_result(previous, next) => return Ok(()),
        _ => return Err(conflict),
    }
    let differences = previous.data().data().differing_bricks(next.data().data());
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        for position in BrickPosition::all() {
            let before = previous.brick_changes().at(column, position).value();
            let after = next.brick_changes().at(column, position).value();
            let differs = differences[column.index()] & (1 << position.linear()) != 0;
            // 已确认区间中的事实不可追改，只有切点之后的新变化才能替换槽位历史。
            let unchanged = after == before && !differs;
            let advanced = after > observed.seq().value();
            if !unchanged && !advanced {
                return Err(conflict);
            }
        }
    }
    if [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
        .into_iter()
        .any(|column| previous.same_column(next, column) && differences[column.index()] != 0)
    {
        return Err(conflict);
    }
    Ok(())
}

pub(super) fn same_result(left: &ChunkSnapshot, right: &ChunkSnapshot) -> bool {
    if left.key() != right.key()
        || left.generation() != right.generation()
        || left.changed_at() != right.changed_at()
        || left.column_versions() != right.column_versions()
        || left.brick_changes() != right.brick_changes()
        || left.data().content().id() != right.data().content().id()
    {
        return false;
    }
    let left = left.data().data();
    let right = right.data().data();
    [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid]
        .into_iter()
        .all(|column| left.shares_column(right, column))
        || ChunkIndex::all().all(|index| left.get(index) == right.get(index))
}
