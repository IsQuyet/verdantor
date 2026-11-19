//! Brick 最后变化与内容来源、世界观察切点的分离。

use voxel::{BrickPosition, ColumnKind};
use world_state::{BrickChanges, CommitSeq, StateError};

// 部分变化只推进对应列槽位，旧快照不变且任意基底可筛选补差。
#[test]
fn brick_changes_preserve_untouched_slots_and_filter_any_confirmed_base() {
    let baseline = BrickChanges::BASELINE;
    let first = baseline
        .advanced(CommitSeq::new(2), [1, 0, 1 << 63])
        .unwrap();
    let second = first.advanced(CommitSeq::new(7), [0, 1 << 17, 0]).unwrap();
    assert_eq!(baseline.since(CommitSeq::BASELINE), [0; 3]);
    assert_eq!(first.since(CommitSeq::BASELINE), [1, 0, 1 << 63]);
    assert_eq!(second.since(CommitSeq::new(2)), [0, 1 << 17, 0]);
    assert_eq!(second.since(CommitSeq::new(7)), [0; 3]);
    assert_eq!(
        second.at(ColumnKind::Natural, BrickPosition::new(0).unwrap()),
        CommitSeq::new(2)
    );
    assert_eq!(
        second.at(ColumnKind::Block, BrickPosition::new(17).unwrap()),
        CommitSeq::new(7)
    );
    assert_eq!(
        second.at(ColumnKind::Liquid, BrickPosition::new(63).unwrap()),
        CommitSeq::new(2)
    );
    assert_eq!(second.latest(), CommitSeq::new(7));
}

// 均匀历史内联，详细历史按真实数组和 Arc 计数器计费，克隆不扣除共享。
#[test]
fn memory_usage_counts_detailed_storage_and_preserves_per_snapshot_charge() {
    let baseline = BrickChanges::BASELINE;
    assert_eq!(baseline.memory_usage().heap_bytes, 0);
    assert_eq!(
        baseline.memory_usage().inline_bytes,
        size_of::<BrickChanges>()
    );
    let detailed = baseline.advanced(CommitSeq::new(1), [1, 0, 0]).unwrap();
    assert_eq!(
        detailed.memory_usage().heap_bytes,
        size_of::<[[CommitSeq; voxel::BRICKS_PER_CHUNK]; 3]>() + 2 * size_of::<usize>()
    );
    assert_eq!(detailed.clone().memory_usage(), detailed.memory_usage());
}

// 恢复相同内容仍可记录新变化，空净差异不重写版本，相同或旧提交被拒绝。
#[test]
fn later_restoration_advances_changes_but_noop_and_regression_do_not() {
    let changed = BrickChanges::BASELINE
        .advanced(CommitSeq::new(3), [1, 0, 0])
        .unwrap();
    let restored = changed.advanced(CommitSeq::new(5), [1, 0, 0]).unwrap();
    assert_eq!(restored.since(CommitSeq::new(3)), [1, 0, 0]);
    assert_eq!(
        restored.advanced(CommitSeq::new(8), [0; 3]).unwrap(),
        restored
    );
    for sequence in [CommitSeq::BASELINE, CommitSeq::new(3), CommitSeq::new(5)] {
        assert_eq!(
            restored.advanced(sequence, [1, 0, 0]),
            Err(StateError::BrickChangeRegression)
        );
    }
    let all = restored.advanced(CommitSeq::new(9), [u64::MAX; 3]).unwrap();
    assert_eq!(all, BrickChanges::uniform(CommitSeq::new(9)));
}
