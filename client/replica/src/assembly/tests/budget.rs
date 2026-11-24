use std::{num::NonZeroUsize, sync::Arc, time::Instant};

use content::compile;
use net::{BatchChange, BatchManifest, ChunkResult, ServerControl};
use space::ChunkKey;
use world_state::{ChunkBase, ChunkSnapshot, ChunkUpdate, UpdateError};

use super::super::{
    chunk::PendingChunk, pending::Pending, replica::Replica, types::ReceiveOutcome,
    types::SyncState, validation::prepare_rebuild,
};
use super::fixtures::{
    CANDIDATE_BUILDS, approval, assert_accounting, at, batch, changed, confirmed_replica, key,
    limits, manifest, rebuild_peak_bytes, recomputed_bytes, run, snapshot, subscription,
};
use crate::ReplicaError;

// Full、Cached 与 Patch 共用包含布局和完成阶段的峰值额度，边界值按同一报价判定。
#[test]
fn rebuild_budget_accepts_exact_peak_and_rejects_one_byte_less() {
    let base = snapshot(0, false);
    let target = changed(&base, 1, 0, 200);
    let full_update = ChunkUpdate::full(target.clone());
    let full_peak = rebuild_peak_bytes(full_update.plan_resolve(None).unwrap().unwrap());
    let mut exact_limits = limits();
    exact_limits.rebuild_bytes = NonZeroUsize::new(full_peak).unwrap();
    assert!(
        PendingChunk::rebuild_full(
            ChunkUpdate::full(target.clone()),
            exact_limits,
            exact_limits.staged_bytes.get(),
        )
        .is_ok()
    );
    let mut short_limits = exact_limits;
    short_limits.rebuild_bytes = NonZeroUsize::new(full_peak - 1).unwrap();
    assert!(matches!(
        PendingChunk::rebuild_full(
            ChunkUpdate::full(target.clone()),
            short_limits,
            short_limits.staged_bytes.get(),
        ),
        Err(ReplicaError::Capacity)
    ));

    let cached_target = ChunkUpdate::full(target.clone()).into_target();
    let cached_peak = rebuild_peak_bytes(cached_target.plan_rebind_cached(&target).unwrap());
    let mut exact_limits = limits();
    exact_limits.rebuild_bytes = NonZeroUsize::new(cached_peak).unwrap();
    assert!(
        PendingChunk::rebuild_cached(
            cached_target.clone(),
            Some(&target),
            exact_limits,
            exact_limits.staged_bytes.get(),
        )
        .is_ok()
    );
    let mut short_limits = exact_limits;
    short_limits.rebuild_bytes = NonZeroUsize::new(cached_peak - 1).unwrap();
    assert!(matches!(
        PendingChunk::rebuild_cached(
            cached_target,
            Some(&target),
            short_limits,
            short_limits.staged_bytes.get(),
        ),
        Err(ReplicaError::Capacity)
    ));

    let patch = ChunkUpdate::patch(&target, ChunkBase::new(&base, at(0)).unwrap()).unwrap();
    let patch_peak = rebuild_peak_bytes(patch.plan_resolve(Some((&base, at(0)))).unwrap().unwrap());
    let mut exact_limits = limits();
    exact_limits.rebuild_bytes = NonZeroUsize::new(patch_peak).unwrap();
    let plan = patch.plan_resolve(Some((&base, at(0)))).unwrap().unwrap();
    assert!(
        prepare_rebuild(plan, exact_limits, key(0))
            .unwrap()
            .finish(patch_peak)
            .is_ok()
    );
    let mut short_limits = exact_limits;
    short_limits.rebuild_bytes = NonZeroUsize::new(patch_peak - 1).unwrap();
    let plan = patch.plan_resolve(Some((&base, at(0)))).unwrap().unwrap();
    assert!(matches!(
        prepare_rebuild(plan, short_limits, key(0)),
        Err(ReplicaError::Capacity)
    ));
}

// staged 可容纳的快照仍须先取得独立确认容量，拒绝发生于候选根构造前。
#[test]
fn snapshot_capacity_is_rejected_before_candidate_construction() {
    let now = Instant::now();
    for (chunks, bytes) in [(1, 1_000_000), (8, 1)] {
        let mut configured = limits();
        configured.confirmed_chunks = NonZeroUsize::new(chunks).unwrap();
        configured.confirmed_bytes = NonZeroUsize::new(bytes).unwrap();
        let mut replica = Replica::new(
            run(),
            Arc::new(compile(&[]).unwrap()),
            subscription(1),
            configured,
        );
        let previous = Arc::clone(replica.confirmed());
        replica
            .receive_control(
                ServerControl::Manifest(manifest(subscription(1), 1, &[0, 1])),
                now,
            )
            .unwrap();
        for x in [0, 1] {
            replica
                .receive_chunk(
                    ChunkResult {
                        batch: batch(subscription(1), 1),
                        update: ChunkUpdate::full(snapshot(x, true)),
                    },
                    now,
                )
                .unwrap();
        }
        assert!(replica.stats().staged_bytes <= configured.staged_bytes.get());
        CANDIDATE_BUILDS.set(0);
        assert!(matches!(replica.prepare(now), Err(ReplicaError::Capacity)));
        assert_eq!(CANDIDATE_BUILDS.get(), 0);
        assert!(Arc::ptr_eq(replica.confirmed(), &previous));
        assert_eq!(replica.state(), SyncState::NeedsResync);
    }
}

// Delta 与 Range 扩大载荷超限时保留原确认事实，并且没有开始复制候选根。
#[test]
fn replacement_capacity_is_rejected_before_candidate_construction() {
    let now = Instant::now();
    for change in [
        BatchChange::Delta {
            base: at(0),
            target: at(1),
        },
        BatchChange::Range {
            base: at(0),
            target: at(1),
        },
    ] {
        let original = snapshot(0, false);
        let replacement = changed(&original, 1, 0, 200);
        let capacity = original.payload_bytes() + size_of::<world_state::ChunkRevisionId>();
        assert!(replacement.payload_bytes() > original.payload_bytes());
        let mut replica = confirmed_replica(now, original);
        replica.limits.confirmed_bytes = NonZeroUsize::new(capacity).unwrap();
        let previous = Arc::clone(replica.confirmed());
        let manifest = BatchManifest::new(
            batch(subscription(1), 2),
            change,
            approval(subscription(1)),
            vec![key(0)],
        )
        .unwrap();
        replica
            .receive_control(ServerControl::Manifest(manifest), now)
            .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 2),
                    update: ChunkUpdate::full(replacement),
                },
                now,
            )
            .unwrap();
        CANDIDATE_BUILDS.set(0);
        assert!(matches!(replica.prepare(now), Err(ReplicaError::Capacity)));
        assert_eq!(CANDIDATE_BUILDS.get(), 0);
        assert!(Arc::ptr_eq(replica.confirmed(), &previous));
        assert_eq!(replica.confirmed().at(), Some(at(0)));
    }
}

// 首次缓存重建的预核计入新map槽位；S不足时在finish前拒绝且不改确认视图。
#[test]
fn cached_rebuild_charges_new_slot_before_finishing_snapshot() {
    let now = Instant::now();
    let base = snapshot(0, true);
    let target_snapshot = changed(&base, 1, 0, 201);
    let target = ChunkUpdate::full(target_snapshot.clone()).into_target();
    let control = BatchManifest::new(
        batch(subscription(1), 2),
        BatchChange::Delta {
            base: at(0),
            target: at(1),
        },
        approval(subscription(1)),
        vec![key(0)],
    )
    .unwrap();
    let pending_bytes = size_of::<Pending>() + control.heap_bytes();
    let slot_bytes = size_of::<(ChunkKey, PendingChunk)>();
    let target_heap = target.memory_usage().heap_bytes;
    let output_heap = |cached: &ChunkSnapshot| {
        target
            .plan_rebind_cached(cached)
            .unwrap()
            .prepare(usize::MAX)
            .unwrap()
            .memory_usage()
            .heap_bytes
    };
    let exact = pending_bytes + slot_bytes + target_heap + output_heap(&target_snapshot);

    let mut exact_replica = confirmed_replica(now, base.clone());
    exact_replica.limits.staged_bytes = NonZeroUsize::new(exact).unwrap();
    exact_replica
        .receive_control(ServerControl::Manifest(control.clone()), now)
        .unwrap();
    let old_view = Arc::clone(exact_replica.confirmed());
    assert_eq!(
        exact_replica.receive_cached(control.id(), target.clone(), Some(&target_snapshot), now),
        Ok(ReceiveOutcome::Staged)
    );
    assert_eq!(exact_replica.stats().staged_bytes, exact);
    assert!(Arc::ptr_eq(exact_replica.confirmed(), &old_view));

    let mismatched_output_heap = output_heap(&base);
    let one_byte_short = pending_bytes + slot_bytes + target_heap + mismatched_output_heap - 1;
    let input_bytes = size_of::<ServerControl>() + target.memory_usage().total_bytes() + slot_bytes;
    assert!(pending_bytes + input_bytes <= one_byte_short);
    assert!(matches!(
        target
            .plan_rebind_cached(&base)
            .unwrap()
            .prepare(usize::MAX)
            .unwrap()
            .finish(usize::MAX),
        Err(UpdateError::ContentMismatch)
    ));

    let mut short_replica = confirmed_replica(now, base.clone());
    short_replica.limits.staged_bytes = NonZeroUsize::new(one_byte_short).unwrap();
    short_replica
        .receive_control(ServerControl::Manifest(control.clone()), now)
        .unwrap();
    let old_view = Arc::clone(short_replica.confirmed());
    assert_eq!(
        short_replica.receive_cached(control.id(), target, Some(&base), now),
        Err(ReplicaError::Capacity)
    );
    assert!(Arc::ptr_eq(short_replica.confirmed(), &old_view));
    assert_eq!(short_replica.stats().staged_bytes, 0);
    assert_eq!(short_replica.state(), SyncState::NeedsResync);
}

// 真实容器大小计入精确容量且共享载荷不跨结果扣减。
#[test]
fn exact_capacity_includes_real_container_sizes_without_deducting_shared_payloads() {
    let now = Instant::now();
    let first = snapshot(0, true);
    let second = ChunkSnapshot::baseline(run(), key(1), first.generation(), first.data().clone());
    let control = manifest(subscription(1), 1, &[0, 1]);
    let mut pending = Pending::new(now);
    pending.install_manifest(control.clone()).unwrap();
    pending
        .insert_chunk(ChunkUpdate::full(first.clone()))
        .unwrap();
    let before_second = recomputed_bytes(&pending);
    pending
        .insert_chunk(ChunkUpdate::full(second.clone()))
        .unwrap();
    let exact = recomputed_bytes(&pending);
    let admission_peak = before_second
        + size_of::<ChunkResult>()
        + ChunkUpdate::full(second.clone()).memory_usage().heap_bytes
        + size_of::<(ChunkKey, PendingChunk)>();
    assert_eq!(
        exact,
        size_of::<Pending>()
            + control.heap_bytes()
            + 2 * (size_of::<(ChunkKey, PendingChunk)>()
                + ChunkUpdate::full(first.clone())
                    .target()
                    .memory_usage()
                    .heap_bytes
                + first.data().data().memory_usage().heap_bytes
                + first.brick_changes().memory_usage().heap_bytes)
    );
    for capacity in [admission_peak, admission_peak - 1] {
        let mut limits = limits();
        limits.staged_bytes = NonZeroUsize::new(capacity).unwrap();
        let mut replica = Replica::new(
            run(),
            Arc::new(compile(&[]).unwrap()),
            subscription(1),
            limits,
        );
        replica
            .receive_control(ServerControl::Manifest(control.clone()), now)
            .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: control.id(),
                    update: world_state::ChunkUpdate::full(first.clone()),
                },
                now,
            )
            .unwrap();
        let result = replica.receive_chunk(
            ChunkResult {
                batch: control.id(),
                update: world_state::ChunkUpdate::full(second.clone()),
            },
            now,
        );
        if capacity == admission_peak {
            assert_eq!(result, Ok(ReceiveOutcome::Staged));
            assert_eq!(replica.stats().staged_bytes, exact);
        } else {
            assert_eq!(result, Err(ReplicaError::Capacity));
            assert_eq!(replica.stats().staged_bytes, 0);
        }
        assert_accounting(&replica);
    }
}
