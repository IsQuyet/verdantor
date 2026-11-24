use std::collections::HashSet;

use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use world::{GenerationJob, InstallOutcome, InterestId, InterestOrder, ResidencyError};

use crate::fixtures::{accounting_bounds as bounds, accounting_key as key, shared_directory};

// 世界边界的合法范围被截成单侧后，显式观察中心仍先于盒中点附近的区域生成。
#[test]
fn explicit_center_survives_world_boundary_clipping_and_preserves_generic_range_order() {
    for edge in [i64::MIN, i64::MAX] {
        let mut directory = shared_directory(3, 1_000_000, false);
        let center = ChunkKey::containing(WorldPos::new(SpaceId(1), [edge, 0, 0]));
        let step = if edge == i64::MIN { 1 } else { -1 };
        let middle = center.checked_offset([step, 0, 0]).unwrap();
        let end = center.checked_offset([2 * step, 0, 0]).unwrap();
        let (min, max) = if step == 1 {
            (center, end)
        } else {
            (end, center)
        };
        let clipped = VoxelBox::new(min.origin(), RegionId::from(max).max_inclusive()).unwrap();
        let id = InterestId(1);
        directory
            .set_interest(id, clipped, clipped, 0, InterestOrder::RangeMidpoint)
            .unwrap();
        let generic = directory.load_requests(3).unwrap();
        assert_eq!(generic[0].key(), middle);
        for job in generic {
            directory.complete(job.cancel()).unwrap();
        }
        directory.take_interest_changes(id).unwrap();
        directory
            .set_interest(id, clipped, clipped, 0, InterestOrder::DistanceFrom(center))
            .unwrap();
        assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
        let observed = directory.load_requests(3).unwrap();
        assert_eq!(
            observed.iter().map(GenerationJob::key).collect::<Vec<_>>(),
            [center, middle, end]
        );
        for job in observed {
            directory.complete(job.cancel()).unwrap();
        }
    }
}

// 范围保持不动时更新独立中心立即重排，中心可在同空间加载范围外。
#[test]
fn changing_only_explicit_center_reorders_current_queue_without_new_checks() {
    let mut directory = shared_directory(3, 1_000_000, false);
    let id = InterestId(1);
    for (center, expected) in [
        (key(-1), [key(0), key(1), key(2)]),
        (key(3), [key(2), key(1), key(0)]),
    ] {
        directory
            .set_interest(
                id,
                bounds(0, 2),
                bounds(0, 2),
                0,
                InterestOrder::DistanceFrom(center),
            )
            .unwrap();
        let jobs = directory.load_requests(3).unwrap();
        assert_eq!(
            jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
            expected
        );
        for job in jobs {
            directory.complete(job.cancel()).unwrap();
        }
        directory.take_interest_changes(id).unwrap();
    }
    directory
        .set_interest(
            id,
            bounds(0, 2),
            bounds(0, 2),
            0,
            InterestOrder::DistanceFrom(key(-1)),
        )
        .unwrap();
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
}

// 跨空间中心在任何兴趣或任务变更之前拒绝，旧生成凭证保持有效。
#[test]
fn foreign_space_center_rejection_preserves_registered_interest_and_job() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let id = InterestId(1);
    directory
        .set_interest(
            id,
            bounds(0, 1),
            bounds(0, 1),
            0,
            InterestOrder::DistanceFrom(key(0)),
        )
        .unwrap();
    let loading = directory.load_requests(1).unwrap().pop().unwrap();
    let before = directory.stats();
    let foreign = ChunkKey::new(SpaceId(2), key(0).coords()).unwrap();
    assert_eq!(
        directory.set_interest(
            id,
            bounds(1, 1),
            bounds(1, 1),
            4,
            InterestOrder::DistanceFrom(foreign)
        ),
        Err(ResidencyError::Space(space::SpaceError::SpaceMismatch))
    );
    assert_eq!(directory.stats(), before);
    assert_eq!(
        directory.complete(loading.run(&mut ())).unwrap(),
        InstallOutcome::Installed
    );
    assert_eq!(
        directory.take_interest_changes(id),
        Some(HashSet::from([key(0), key(1)]))
    );
}
