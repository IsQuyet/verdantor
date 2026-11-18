//! 提交比较、计数边界与耐久前缀的公共合同。

use std::{cmp::Ordering, num::NonZeroU64};

use world_state::{CommitPoint, CommitSeq, RunEpoch, SavedWatermark, StateError};

use super::support::run;

// 提交只能在同一世界运行内比较且所有计数都不回绕
#[test]
fn commits_compare_only_within_the_same_run_and_counters_never_wrap() {
    let first = CommitPoint::baseline(run(1));
    let next = first.next().unwrap();
    assert_eq!(next.seq(), CommitSeq::new(1));
    assert_eq!(first.compare(next), Ok(Ordering::Less));
    assert_eq!(next.compare(first), Ok(Ordering::Greater));
    assert_eq!(next.compare(next), Ok(Ordering::Equal));
    assert_eq!(
        first.compare(CommitPoint::baseline(run(2))),
        Err(StateError::RunMismatch)
    );
    let mut restarted = run(1);
    restarted.epoch = restarted.epoch.next().unwrap();
    assert_eq!(
        first.compare(CommitPoint::baseline(restarted)),
        Err(StateError::RunMismatch)
    );
    assert_eq!(
        CommitSeq::new(u64::MAX).next(),
        Err(StateError::CounterExhausted)
    );
    assert_eq!(
        RunEpoch::new(NonZeroU64::MAX).next(),
        Err(StateError::CounterExhausted)
    );
}

// 耐久前缀拒绝回退与旧运行确认并按完整前缀覆盖
#[test]
fn saved_watermark_covers_complete_prefix_and_rejects_regression_or_foreign_runs() {
    let baseline = SavedWatermark::baseline(run(1));
    let saved = baseline
        .advance(CommitPoint::new(run(1), CommitSeq::new(3)))
        .unwrap();
    assert!(
        saved
            .covers(CommitPoint::new(run(1), CommitSeq::new(2)))
            .unwrap()
    );
    assert!(
        !saved
            .covers(CommitPoint::new(run(1), CommitSeq::new(4)))
            .unwrap()
    );
    assert_eq!(
        saved.advance(CommitPoint::new(run(1), CommitSeq::new(2))),
        Err(StateError::WatermarkRegression)
    );
    assert_eq!(
        saved.covers(CommitPoint::baseline(run(2))),
        Err(StateError::RunMismatch)
    );
    assert_eq!(
        saved.advance(CommitPoint::baseline(run(2))),
        Err(StateError::RunMismatch)
    );
    assert_eq!(saved.point().seq(), CommitSeq::new(3));
}
