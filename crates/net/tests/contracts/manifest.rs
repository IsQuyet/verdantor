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
        BatchManifest::new(batch(1), change, vec![key(0), key(0)]),
        Err(ManifestError::DuplicateChunk)
    );
    let manifest = BatchManifest::new(batch(1), change, vec![key(1), key(-1), key(0)]).unwrap();
    assert_eq!(manifest.required(), [key(-1), key(0), key(1)]);
}

// 范围交接允许相同世界切点，退出集合唯一且不能与必要结果冲突。
#[test]
fn range_handoffs_preserve_equal_cuts_and_reject_conflicting_membership() {
    let at = CommitPoint::new(run(), CommitSeq::new(2));
    let manifest =
        BatchManifest::range(batch(2), at, at, vec![key(2)], vec![key(1), key(0)]).unwrap();
    assert_eq!(manifest.unmaintained(), [key(0), key(1)]);
    assert_eq!(manifest.required(), [key(2)]);
    assert_eq!(
        BatchManifest::range(batch(2), at, at, vec![key(0)], vec![key(0)]),
        Err(ManifestError::ConflictingMembership)
    );
    assert_eq!(
        BatchManifest::range(batch(2), at, at, vec![], vec![key(0), key(0)]),
        Err(ManifestError::DuplicateChunk)
    );
    assert_eq!(
        BatchManifest::range(batch(2), at, CommitPoint::baseline(run()), vec![], vec![]),
        Err(ManifestError::InvalidProgress)
    );
}

// 增量只允许同运行且严格前进
#[test]
fn delta_requires_same_run_and_strict_forward_progress() {
    let base = CommitPoint::baseline(run());
    for target in [base, CommitPoint::new(run(), CommitSeq::new(1))] {
        let result = BatchManifest::new(batch(1), BatchChange::Delta { base, target }, vec![]);
        assert_eq!(result.is_ok(), target != base);
    }
    let target = CommitPoint::baseline(WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    });
    assert_eq!(
        BatchManifest::new(batch(1), BatchChange::Delta { base, target }, vec![]),
        Err(ManifestError::State(StateError::RunMismatch)),
    );
}
