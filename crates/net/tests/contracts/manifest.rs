//! 清单结构与增量提交点的协议合同。

use net::{BatchChange, BatchManifest, ManifestError};
use world_state::{CommitPoint, CommitSeq, StateError, WorldRun};

use super::fixtures::{batch, key, run};

// 清单拒绝重复区域并规范必要集合顺序
#[test]
fn manifest_rejects_duplicate_chunks_and_sorts_required_chunks() {
    let change = BatchChange::Snapshot {
        at: CommitPoint::baseline(run()),
    };
    assert_eq!(
        BatchManifest::new(
            batch(1),
            change,
            super::fixtures::approval(1),
            vec![key(0), key(0)]
        ),
        Err(ManifestError::DuplicateChunk)
    );
    let manifest = BatchManifest::new(
        batch(1),
        change,
        super::fixtures::approval(1),
        vec![key(1), key(-1), key(0)],
    )
    .unwrap();
    assert_eq!(manifest.required(), [key(-1), key(0), key(1)]);
}

// 范围交接允许相同世界切点，退出集合唯一且不能与必要结果冲突。
#[test]
fn range_handoffs_preserve_equal_cuts_and_reject_conflicting_membership() {
    let at = CommitPoint::new(run(), CommitSeq::new(2));
    let manifest = BatchManifest::range(
        batch(2),
        at,
        at,
        super::fixtures::approval(1),
        vec![key(2)],
        vec![key(1), key(0)],
    )
    .unwrap();
    assert_eq!(manifest.unmaintained(), [key(0), key(1)]);
    assert_eq!(manifest.required(), [key(2)]);
    assert_eq!(
        BatchManifest::range(
            batch(2),
            at,
            at,
            super::fixtures::approval(1),
            vec![key(0)],
            vec![key(0)],
        ),
        Err(ManifestError::ConflictingMembership)
    );
    assert_eq!(
        BatchManifest::range(
            batch(2),
            at,
            at,
            super::fixtures::approval(1),
            vec![],
            vec![key(0), key(0)],
        ),
        Err(ManifestError::DuplicateChunk)
    );
    assert_eq!(
        BatchManifest::range(
            batch(2),
            at,
            CommitPoint::baseline(run()),
            super::fixtures::approval(1),
            vec![],
            vec![],
        ),
        Err(ManifestError::InvalidProgress)
    );
}

// 预建目录原样移交且共用规范校验，费用预测跟随真实目录布局。
#[test]
fn boxed_manifest_reuses_allocations_and_shares_membership_validation() {
    let at = CommitPoint::baseline(run());
    let required = vec![key(2), key(1)].into_boxed_slice();
    let unmaintained = vec![key(0)].into_boxed_slice();
    let required_ptr = required.as_ptr();
    let exits_ptr = unmaintained.as_ptr();
    let manifest = BatchManifest::from_boxed(
        batch(1),
        BatchChange::Range {
            base: at,
            target: at,
        },
        super::fixtures::approval(1),
        required,
        unmaintained,
    )
    .unwrap();
    assert_eq!(manifest.required(), &[key(1), key(2)]);
    assert_eq!(manifest.required().as_ptr(), required_ptr);
    assert_eq!(manifest.unmaintained().as_ptr(), exits_ptr);
    assert_eq!(
        BatchManifest::heap_bytes_for_counts(2, 1),
        Some(manifest.heap_bytes())
    );
    let duplicate = BatchManifest::from_boxed(
        batch(1),
        BatchChange::Snapshot { at },
        super::fixtures::approval(1),
        vec![key(0), key(0)].into_boxed_slice(),
        Box::new([]),
    );
    assert_eq!(duplicate, Err(ManifestError::DuplicateChunk));
    let conflicting = BatchManifest::from_boxed(
        batch(1),
        BatchChange::Range {
            base: at,
            target: at,
        },
        super::fixtures::approval(1),
        vec![key(0)].into_boxed_slice(),
        vec![key(0)].into_boxed_slice(),
    );
    assert_eq!(conflicting, Err(ManifestError::ConflictingMembership));
    assert_eq!(BatchManifest::heap_bytes_for_counts(usize::MAX, 1), None);
}

// 每个冻结清单保留同订阅的有效批准快照，不能借用其他订阅的批准。
#[test]
fn manifest_freezes_approval_and_rejects_another_subscription() {
    let at = CommitPoint::baseline(run());
    let approval = super::fixtures::approval(3);
    let manifest =
        BatchManifest::new(batch(1), BatchChange::Snapshot { at }, approval, vec![]).unwrap();
    assert_eq!(manifest.approval(), approval);

    let other = net::SubscriptionId::new(
        net::SessionId::new(uuid::Uuid::from_u128(99)),
        std::num::NonZeroU64::MIN,
    );
    assert_eq!(
        BatchManifest::new(
            batch(2),
            BatchChange::Snapshot { at },
            super::fixtures::approval_for(other, 3),
            vec![],
        ),
        Err(ManifestError::ApprovalSubscriptionMismatch)
    );
}

// 增量只允许同运行且严格前进
#[test]
fn delta_requires_same_run_and_strict_forward_progress() {
    let base = CommitPoint::baseline(run());
    for target in [base, CommitPoint::new(run(), CommitSeq::new(1))] {
        let result = BatchManifest::new(
            batch(1),
            BatchChange::Delta { base, target },
            super::fixtures::approval(1),
            vec![],
        );
        assert_eq!(result.is_ok(), target != base);
    }
    let target = CommitPoint::baseline(WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    });
    assert_eq!(
        BatchManifest::new(
            batch(1),
            BatchChange::Delta { base, target },
            super::fixtures::approval(1),
            vec![],
        ),
        Err(ManifestError::State(StateError::RunMismatch)),
    );
}
