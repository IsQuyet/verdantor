use std::collections::HashSet;

use space::{SpaceId, VoxelBox, WorldPos};
use voxel::Lookup;
use world::{InstallOutcome, InterestId, InterestOrder, Residency, ResidencyError};
use world_state::SavedWatermark;
use worldgen::Scratch;

use crate::fixtures::{
    accounting_bounds as bounds, accounting_key as key, drain, generator, limits, run,
};

fn saved() -> SavedWatermark {
    SavedWatermark::baseline(run())
}

// 中心移动后交集中的排队项使用新距离，不能沿用原缓存次序。
#[test]
fn moving_interest_reorders_overlapping_queued_keys_from_latest_center() {
    let mut residency = Residency::new(run(), generator(), limits(16, 1, 8, 4096));
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 4),
            bounds(0, 6),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let first = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(first.key(), key(2));
    assert_eq!(
        residency.complete(first.cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
    residency
        .set_interest(
            InterestId(1),
            bounds(2, 6),
            bounds(0, 6),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let next = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(next.key(), key(4));
    assert_eq!(
        residency.complete(next.cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
}

// 不改变成员的优先级更新和赢家退出都立即反映在下一批派发中。
#[test]
fn priority_changes_and_winning_source_removal_reorder_current_queue() {
    let mut residency = Residency::new(run(), generator(), limits(16, 1, 8, 4096));
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 2),
            bounds(0, 4),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    residency
        .set_interest(
            InterestId(2),
            bounds(2, 4),
            bounds(0, 4),
            1,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let first = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(first.key(), key(1));
    residency.complete(first.cancel()).unwrap();
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 2),
            bounds(0, 4),
            2,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let next = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(next.key(), key(3));
    residency.complete(next.cancel()).unwrap();
    assert!(residency.remove_interest(InterestId(2)));
    assert_eq!(residency.stats().desired, 3);
    let remaining = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(remaining.key(), key(1));
    residency.complete(remaining.cancel()).unwrap();
}

// 重叠来源中任意一个退出或移走，仍被另一来源需要的 Loading 保留原凭证。
#[test]
fn overlapping_source_exit_and_motion_preserve_loading_job() {
    let mut residency = Residency::new(run(), generator(), limits(16, 2, 8, 4096));
    for id in [InterestId(1), InterestId(2), InterestId(3)] {
        residency
            .set_interest(
                id,
                bounds(0, 0),
                bounds(0, 1),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
    }
    let loading = residency.load_requests(1).unwrap().pop().unwrap();
    assert!(residency.remove_interest(InterestId(1)));
    residency
        .set_interest(
            InterestId(2),
            bounds(1, 1),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(residency.stats().in_flight, 1);
    assert_eq!(residency.stats().desired, 2);
    assert_eq!(
        residency
            .complete(loading.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Installed
    );
    assert!(matches!(residency.snapshot(key(0)), Lookup::Known(_)));
    let newly_entered = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(newly_entered.key(), key(1));
    residency.complete(newly_entered.cancel()).unwrap();
}

// 世界体积的滞回范围不创建成员，移动时也只按加载范围维护需求。
#[test]
fn enormous_retention_is_not_enumerated_or_charged_as_load_work() {
    let mut residency = Residency::new(run(), generator(), limits(1, 1, 2, 4096));
    let whole = VoxelBox::new(
        WorldPos::new(SpaceId(1), [i64::MIN; 3]),
        WorldPos::new(SpaceId(1), [i64::MAX; 3]),
    )
    .unwrap();
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            whole,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    drain(&mut residency);
    residency
        .set_interest(
            InterestId(1),
            bounds(1, 1),
            whole,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(residency.stats().desired, 1);
    assert_eq!(residency.stats().queued, 1);
    assert_eq!(residency.stats().resident, 1);
    assert!(residency.evict_saved(1, saved()).unwrap().is_empty());
    assert!(residency.remove_interest(InterestId(1)));
    assert_eq!(residency.evict_saved(1, saved()).unwrap(), [key(0)]);
}

// 无效兴趣与超预算请求不改变原有需求。
#[test]
fn invalid_and_over_budget_interests_preserve_existing_demand() {
    let mut residency = Residency::new(run(), generator(), limits(4, 2, 4, 4096));
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let before = residency.stats();
    assert_eq!(
        residency.set_interest(
            InterestId(1),
            bounds(0, 2),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint
        ),
        Err(ResidencyError::InvalidRetention)
    );
    assert_eq!(residency.stats(), before);
    let whole = VoxelBox::new(
        WorldPos::new(SpaceId(1), [i64::MIN; 3]),
        WorldPos::new(SpaceId(1), [i64::MAX; 3]),
    )
    .unwrap();
    assert_eq!(
        residency.set_interest(InterestId(2), whole, whole, 0, InterestOrder::RangeMidpoint),
        Err(ResidencyError::InterestBudget { limit: 4 })
    );
    assert_eq!(residency.stats(), before);
    assert_eq!(
        residency.set_interest(
            InterestId(2),
            bounds(0, 3),
            bounds(0, 3),
            0,
            InterestOrder::RangeMidpoint
        ),
        Err(ResidencyError::InterestBudget { limit: 4 })
    );
    assert_eq!(residency.stats(), before);
    assert_eq!(
        residency.take_interest_changes(InterestId(1)),
        Some(HashSet::from([key(0)]))
    );
    assert_eq!(residency.take_interest_changes(InterestId(2)), None);
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 3),
            bounds(0, 3),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(residency.stats().desired, 4);
}
