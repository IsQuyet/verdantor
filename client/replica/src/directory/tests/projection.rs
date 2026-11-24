use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use net::{BatchChange, BatchManifest};
use world_state::{ChunkRevisionId, ChunkSnapshot};

use super::super::confirmed::ConfirmedDirectory;
use super::fixtures::{approval, at, candidate_batch, key, limits, snapshots};
use crate::{ExitPolicy, ReplicaError};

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
