use std::{
    collections::{HashMap, HashSet},
    num::NonZeroUsize,
};

use space::{ChunkKey, SpaceId, VoxelBox, WorldPos};

use crate::{GenerationJob, InstallOutcome, InterestId, InterestOrder, ResidencyError};

use super::{
    super::slots::WorkState,
    fixtures::{accounting_bounds, accounting_key, assert_resident_accounting, shared_directory},
};

// 量化范围不变时保留全部状态，加载表面退出也不能重置交集内的失败或阻塞项。
#[test]
fn quantized_motion_and_overlap_preserve_pending_states() {
    let mut directory = shared_directory(4, 1_000_000, false);
    let initial = accounting_bounds(0, 2);
    directory
        .set_interest(
            InterestId(1),
            initial,
            initial,
            2,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory
        .slots
        .set_pending(accounting_key(0), WorkState::Failed);
    directory
        .slots
        .set_pending(accounting_key(1), WorkState::Blocked);
    let loading = directory.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(loading.key(), accounting_key(2));
    let same_chunks = VoxelBox::new(
        initial.min().checked_offset([1, 1, 1]).unwrap(),
        initial
            .max_inclusive()
            .checked_offset([-1, -1, -1])
            .unwrap(),
    )
    .unwrap();
    let before = directory.stats();
    directory
        .set_interest(
            InterestId(1),
            same_chunks,
            initial,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(directory.stats(), before);
    assert_eq!(
        directory.slots.pending(&accounting_key(0)),
        Some(WorkState::Failed)
    );
    assert_eq!(
        directory.slots.pending(&accounting_key(1)),
        Some(WorkState::Blocked)
    );
    assert_eq!(
        directory.slots.pending(&accounting_key(2)),
        Some(WorkState::Loading(loading.serial))
    );
    let shifted = accounting_bounds(1, 3);
    directory
        .set_interest(
            InterestId(1),
            shifted,
            shifted,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(directory.slots.pending(&accounting_key(0)), None);
    assert_eq!(
        directory.slots.pending(&accounting_key(1)),
        Some(WorkState::Blocked)
    );
    assert_eq!(
        directory.slots.pending(&accounting_key(2)),
        Some(WorkState::Loading(loading.serial))
    );
    assert_eq!(
        directory.slots.pending(&accounting_key(3)),
        Some(WorkState::Queued)
    );
    assert_eq!(
        directory.complete(loading.cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
    assert_resident_accounting(&directory);
}

// 最后退出后重入的排队或加载状态不会被旧 serial 完成覆盖，物理容量只归还一次。
#[test]
fn stale_serial_after_reentry_preserves_queued_or_loading_replacement() {
    for dispatch_new in [false, true] {
        let mut directory = shared_directory(4, 1_000_000, false);
        let bounds = accounting_bounds(0, 0);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let old = directory.load_requests(1).unwrap().pop().unwrap();
        assert!(directory.remove_interest(InterestId(1)));
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let new = dispatch_new.then(|| directory.load_requests(1).unwrap().pop().unwrap());
        let expected = new
            .as_ref()
            .map_or(WorkState::Queued, |job| WorkState::Loading(job.serial));
        let stale = old.cancel();
        assert_eq!(
            directory.complete(stale.clone()).unwrap(),
            InstallOutcome::Stale
        );
        assert_eq!(directory.slots.pending(&accounting_key(0)), Some(expected));
        assert_eq!(directory.stats().in_flight, usize::from(dispatch_new));
        let before = directory.stats();
        assert_eq!(directory.complete(stale).unwrap(), InstallOutcome::Stale);
        assert_eq!(directory.stats(), before);
        if let Some(new) = new {
            assert_eq!(
                directory.complete(new.cancel()).unwrap(),
                InstallOutcome::Cancelled
            );
        }
        assert_resident_accounting(&directory);
    }
}

// 实际成员更新支持世界两端、负坐标和跨空间，旧成员每次都完整退出。
#[test]
fn singleton_interest_motion_handles_world_edges_and_space_changes() {
    let mut directory = shared_directory(4, 1_000_000, false);
    for pos in [
        WorldPos::new(SpaceId(1), [i64::MIN; 3]),
        WorldPos::new(SpaceId(1), [i64::MAX; 3]),
        WorldPos::new(SpaceId(2), [i64::MAX; 3]),
        WorldPos::new(SpaceId(2), [-1; 3]),
    ] {
        let bounds = VoxelBox::new(pos, pos).unwrap();
        let key = ChunkKey::containing(pos);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        assert_eq!(directory.desired, HashMap::from([(key, 1)]));
        assert_eq!(directory.slots.queued, HashSet::from([key]));
        assert_eq!(directory.slots.entries.len(), 1);
        let job = directory.load_requests(1).unwrap().pop().unwrap();
        assert_eq!(job.key(), key);
        directory.complete(job.cancel()).unwrap();
    }
    assert!(directory.remove_interest(InterestId(1)));
    assert!(directory.desired.is_empty());
    assert!(directory.slots.entries.is_empty());
    assert_resident_accounting(&directory);
}

// 超预算替换在改变成员、来源排序、工作量和在途凭证之前整体拒绝。
#[test]
fn rejected_replacement_preserves_membership_priority_and_loading_ticket() {
    let mut directory = shared_directory(8, 1_000_000, false);
    directory.limits.max_interest_work = NonZeroUsize::new(4).unwrap();
    directory
        .set_interest(
            InterestId(1),
            accounting_bounds(0, 1),
            accounting_bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory
        .set_interest(
            InterestId(2),
            accounting_bounds(1, 2),
            accounting_bounds(1, 2),
            2,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let loading = directory.load_requests(1).unwrap().pop().unwrap();
    let before = directory.stats();
    let desired = directory.desired.clone();
    assert_eq!(
        directory.set_interest(
            InterestId(1),
            accounting_bounds(0, 2),
            accounting_bounds(0, 2),
            3,
            InterestOrder::RangeMidpoint
        ),
        Err(ResidencyError::InterestBudget { limit: 4 })
    );
    assert_eq!(directory.stats(), before);
    assert_eq!(directory.desired, desired);
    assert_eq!(directory.interest_work, 4);
    assert_eq!(directory.interests[&InterestId(1)].priority, 0);
    assert_eq!(
        directory.complete(loading.cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
    let jobs = directory.load_requests(4).unwrap();
    assert_eq!(
        jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
        [accounting_key(0), accounting_key(1), accounting_key(2)]
    );
    for job in jobs {
        directory.complete(job.cancel()).unwrap();
    }
    assert_resident_accounting(&directory);
}
