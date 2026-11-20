//! 仅通过公共接口验证兴趣、物理任务容量、失效结果与驻留预算。

use std::{collections::HashSet, sync::Arc};

use bevy_ecs::world::World as EcsWorld;
use content::{CompiledContent, ContentChunk, ContentRuleError, compile};
use proptest::prelude::*;
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, VoxelSample};
use world::{
    GenerationCompletion, GenerationJob, InstallOutcome, InterestId, InterestOrder, Residency,
    ResidencyError,
};
use world_state::{GenerationId, SavedWatermark, StateError, WorldRun};
use worldgen::{DensityBounds, Generator, Scratch, TerrainGenerator};

use super::fixtures::{
    accounting_bounds as bounds, accounting_key as key, drain, generator, limits, run,
    shared_directory,
};

fn saved() -> SavedWatermark {
    SavedWatermark::baseline(run())
}

// 内容解释身份由生成器提供，空驻留和实际载入使用同一上下文。
#[test]
fn content_identity_is_available_before_any_chunk_becomes_resident() {
    let generator = generator();
    let expected = generator.content().id();
    let mut residency = Residency::new(run(), generator, limits(16, 4, 8, 4096));
    assert_eq!(residency.stats().resident, 0);
    assert_eq!(residency.content_id(), expected);
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    drain(&mut residency);
    assert_eq!(residency.stats().resident, 1);
    assert_eq!(residency.content_id(), expected);
}

// 借用与拥有查询复用驻留判定，借用稳定指向事实且拥有值保留相同身份。
#[test]
fn borrowed_snapshot_refers_to_the_owned_snapshot_fact() {
    let mut residency = Residency::new(run(), generator(), limits(16, 4, 8, 4096));
    for chunk in [key(0), key(1)] {
        assert!(matches!(residency.snapshot_ref(chunk), Lookup::NotResident));
        assert!(matches!(residency.snapshot(chunk), Lookup::NotResident));
    }

    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    drain(&mut residency);

    let Lookup::Known(borrowed) = residency.snapshot_ref(key(0)) else {
        panic!("已驻留快照借用");
    };
    let Lookup::Known(borrowed_again) = residency.snapshot_ref(key(0)) else {
        panic!("重复借用同一驻留快照");
    };
    let Lookup::Known(owned) = residency.snapshot(key(0)) else {
        panic!("已驻留快照拥有值");
    };
    assert!(std::ptr::eq(borrowed, borrowed_again));
    assert_eq!(borrowed.key(), owned.key());
    assert_eq!(borrowed.generation(), owned.generation());
    assert_eq!(borrowed.column_versions(), owned.column_versions());
    assert_eq!(borrowed.brick_changes(), owned.brick_changes());
    assert_eq!(borrowed.changed_at(), owned.changed_at());
    assert_eq!(borrowed.content_id(), owned.content_id());
    assert_eq!(borrowed.revision_id(), owned.revision_id());
    assert!(Arc::ptr_eq(
        borrowed.data().content(),
        owned.data().content()
    ));
    assert_eq!(
        borrowed.data().data().differing_bricks(owned.data().data()),
        [0; 3],
    );
    assert!(matches!(
        residency.snapshot_ref(key(1)),
        Lookup::NotResident
    ));
    assert!(matches!(residency.snapshot(key(1)), Lookup::NotResident));
}

// 真实 ECS Resource 合并兴趣，并按优先级和距离派发。
#[test]
fn ecs_resource_merges_interests_and_dispatches_by_priority_and_distance() {
    let generator = generator();
    let mut ecs = EcsWorld::new();
    ecs.insert_resource(Residency::new(
        run(),
        Arc::clone(&generator),
        limits(16, 4, 8, 4096),
    ));
    let mut residency = ecs.resource_mut::<Residency<TerrainGenerator>>();
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 2),
            bounds(-1, 3),
            1,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    residency
        .set_interest(
            InterestId(2),
            bounds(1, 3),
            bounds(1, 3),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(residency.stats().desired, 4);
    let jobs = residency.load_requests(10).unwrap();
    assert_eq!(
        jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
        [key(2), key(1), key(3), key(0)]
    );
    assert!(residency.load_requests(10).unwrap().is_empty());
    for job in jobs {
        assert_eq!(job.input_id(), generator.input_id(SpaceId(1)));
        assert_eq!(
            residency
                .complete(job.run(&mut Scratch::default()))
                .unwrap(),
            InstallOutcome::Installed
        );
    }
    assert_eq!(residency.stats().resident, 4);
    let Lookup::Known(sample) = residency.sample(key(0).origin()) else {
        panic!("已驻留采样");
    };
    assert_eq!(sample.sample(), VoxelSample::AIR);
    assert!(Arc::ptr_eq(sample.content(), generator.content()));
    assert_eq!(sample.source().changed_at().run(), run());
    assert_eq!(sample.source().generation(), generator.input_id(SpaceId(1)));
    assert!(matches!(
        residency.sample(WorldPos::new(SpaceId(9), [0; 3])),
        Lookup::NotResident
    ));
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

// 取消需求不提前释放尚未完成的物理任务容量。
#[test]
fn cancelling_demand_preserves_capacity_until_physical_jobs_complete() {
    let mut residency = Residency::new(run(), generator(), limits(8, 1, 4, 4096));
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let old = residency.load_requests(1).unwrap().pop().unwrap();
    residency
        .set_interest(
            InterestId(1),
            bounds(1, 1),
            bounds(1, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(residency.stats().in_flight, 1);
    assert!(residency.load_requests(1).unwrap().is_empty());
    assert_eq!(
        residency
            .complete(old.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Stale
    );
    let new = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(new.key(), key(1));
    assert_eq!(
        residency
            .complete(new.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Installed
    );
    assert!(matches!(residency.snapshot(key(0)), Lookup::NotResident));
}

// 重新订阅同一区域与重复完成都不能覆盖新结果或归还其他任务容量。
#[test]
fn resubscription_and_duplicate_completions_preserve_current_results_and_capacity() {
    let mut residency = Residency::new(run(), generator(), limits(8, 2, 4, 4096));
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let old = residency.load_requests(1).unwrap().pop().unwrap();
    assert!(residency.remove_interest(InterestId(1)));
    residency
        .set_interest(
            InterestId(2),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let new = residency.load_requests(1).unwrap().pop().unwrap();
    let completion = new.run(&mut Scratch::default());
    assert_eq!(
        residency.complete(completion.clone()).unwrap(),
        InstallOutcome::Installed
    );
    assert_eq!(
        residency.complete(completion).unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(residency.stats().in_flight, 1);
    assert_eq!(
        residency
            .complete(old.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(residency.stats().in_flight, 0);
    assert_eq!(residency.stats().resident, 1);
}

// 旧驻留实例即使编号区域与内容相同也不能安装到新实例。
#[test]
fn old_owner_completions_cannot_install_into_a_new_residency() {
    let generator = generator();
    let completion = {
        let mut old = Residency::new(run(), Arc::clone(&generator), limits(8, 1, 4, 4096));
        old.set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
        old.load_requests(1)
            .unwrap()
            .pop()
            .unwrap()
            .run(&mut Scratch::default())
    };
    let mut current = Residency::new(run(), generator, limits(8, 1, 4, 4096));
    current
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let job = current.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(current.complete(completion).unwrap(), InstallOutcome::Stale);
    assert_eq!(current.stats().in_flight, 1);
    assert_eq!(
        current.complete(job.run(&mut Scratch::default())).unwrap(),
        InstallOutcome::Installed
    );
}

// 卸载需要离开滞回范围及同运行耐久前缀且旧快照继续可读。
#[test]
fn eviction_requires_retention_exit_and_matching_run_and_preserves_held_snapshots() {
    let mut residency = Residency::new(run(), generator(), limits(16, 4, 8, 4096));
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 2),
            bounds(0, 3),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    drain(&mut residency);
    let Lookup::Known(held) = residency.snapshot(key(0)) else {
        panic!("已驻留快照");
    };
    let retain = VoxelBox::new(
        WorldPos::new(SpaceId(1), [63, 1024, 0]),
        RegionId::from(key(2)).max_inclusive(),
    )
    .unwrap();
    residency
        .set_interest(
            InterestId(1),
            bounds(2, 2),
            retain,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let other_run = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    assert_eq!(
        residency.evict_saved(8, SavedWatermark::baseline(other_run)),
        Err(ResidencyError::State(StateError::RunMismatch))
    );
    assert_eq!(residency.stats().resident, 3);
    assert_eq!(residency.evict_saved(1, saved()).unwrap(), [key(0)]);
    assert!(matches!(residency.snapshot(key(1)), Lookup::Known(_)));
    assert!(matches!(residency.snapshot(key(0)), Lookup::NotResident));
    assert_eq!(held.data().data().uniform_value(), Some(VoxelSample::AIR));
    residency.remove_interest(InterestId(1));
    assert_eq!(residency.evict_saved(1, saved()).unwrap(), [key(1)]);
    assert!(matches!(residency.snapshot(key(2)), Lookup::Known(_)));
    assert!(residency.evict_saved(0, saved()).unwrap().is_empty());
    assert_eq!(residency.evict_saved(8, saved()).unwrap(), [key(2)]);
    assert_eq!(residency.stats().resident, 0);
}

// 内存接纳失败不发布半份数据也不会无限重试。
#[test]
fn capacity_rejection_preserves_complete_snapshots_and_supports_explicit_retry() {
    let charge = ChunkData::uniform(VoxelSample::AIR)
        .memory_usage()
        .total_bytes();
    let mut residency = Residency::new(run(), generator(), limits(8, 2, 4, charge));
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 1),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let mut jobs = residency.load_requests(2).unwrap().into_iter();
    residency.take_interest_changes(InterestId(1)).unwrap();
    assert_eq!(
        residency
            .complete(jobs.next().unwrap().run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Installed
    );
    assert_eq!(
        residency.take_interest_changes(InterestId(1)),
        Some(HashSet::from([key(0)]))
    );
    assert_eq!(
        residency.complete(jobs.next().unwrap().run(&mut Scratch::default())),
        Err(ResidencyError::PayloadLimit {
            key: key(1),
            required: charge,
            remaining: 0
        })
    );
    assert!(
        residency
            .take_interest_changes(InterestId(1))
            .unwrap()
            .is_empty()
    );
    assert_eq!(residency.stats().resident, 1);
    assert_eq!(residency.stats().blocked, 1);
    assert!(residency.load_requests(2).unwrap().is_empty());
    assert!(matches!(residency.snapshot(key(1)), Lookup::NotResident));
    residency
        .set_interest(
            InterestId(1),
            bounds(1, 1),
            bounds(1, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(residency.evict_saved(1, saved()).unwrap(), [key(0)]);
    drain(&mut residency);
    assert_eq!(residency.stats().resident_bytes, charge);
    assert_eq!(residency.stats().blocked, 0);
    assert!(matches!(residency.snapshot(key(1)), Lookup::Known(_)));
}

// 任务队列未接纳时显式取消归还容量并保留加载需求。
#[test]
fn cancelled_undispatched_jobs_return_capacity_and_preserve_demand() {
    let mut residency = Residency::new(run(), generator(), limits(8, 1, 4, 4096));
    residency
        .set_interest(
            InterestId(1),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let cancellation = residency.load_requests(1).unwrap().pop().unwrap().cancel();
    assert_eq!(
        residency.complete(cancellation.clone()).unwrap(),
        InstallOutcome::Cancelled
    );
    assert_eq!(residency.stats().queued, 1);
    let next = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(
        residency.complete(cancellation).unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(residency.stats().in_flight, 1);
    assert_eq!(
        residency
            .complete(next.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Installed
    );
}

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

struct InvalidGenerator {
    base: Arc<TerrainGenerator>,
    other: Option<Arc<CompiledContent>>,
}

impl Generator for InvalidGenerator {
    type Scratch = Scratch;
    fn content(&self) -> &Arc<CompiledContent> {
        self.base.content()
    }
    fn input_id(&self, space: SpaceId) -> GenerationId {
        self.base.input_id(space)
    }
    fn point(&self, pos: WorldPos) -> VoxelSample {
        self.base.point(pos)
    }
    fn bounds(&self, region: RegionId) -> DensityBounds {
        self.base.bounds(region)
    }
    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut Scratch,
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        if let Some(other) = &self.other {
            ContentChunk::new(Arc::clone(other), ChunkData::uniform(VoxelSample::AIR))
        } else {
            Err((
                ChunkIndex::new(0).unwrap(),
                ContentRuleError::UnknownBlock(voxel::BlockId(1)),
            ))
        }
    }
}

// 生成错误与其他内容来源均明确失败且不伪装成空气。
#[test]
fn generation_and_content_failures_remain_explicit_and_retryable() {
    let other = Arc::new(compile(&[]).unwrap());
    for alternate in [None, Some(other)] {
        let source_mismatch = alternate.is_some();
        let generator = Arc::new(InvalidGenerator {
            base: generator(),
            other: alternate,
        });
        let mut residency = Residency::new(run(), generator, limits(8, 1, 4, 4096));
        residency
            .set_interest(
                InterestId(1),
                bounds(0, 0),
                bounds(0, 0),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let result = residency
            .load_requests(1)
            .unwrap()
            .pop()
            .unwrap()
            .run(&mut Scratch::default());
        residency.take_interest_changes(InterestId(1)).unwrap();
        let error = residency.complete(result).unwrap_err();
        assert!(
            residency
                .take_interest_changes(InterestId(1))
                .unwrap()
                .is_empty()
        );
        if source_mismatch {
            assert!(matches!(error, ResidencyError::SourceMismatch { .. }));
        } else {
            assert!(matches!(error, ResidencyError::Generation { .. }));
        }
        assert_eq!(residency.stats().failed, 1);
        assert!(residency.load_requests(1).unwrap().is_empty());
        assert!(matches!(
            residency.sample(key(0).origin()),
            Lookup::NotResident
        ));
        assert!(residency.retry(key(0)));
        assert_eq!(residency.stats().queued, 1);
    }
}

proptest! {
    // 随机兴趣切换与乱序完成始终有界，结束后释放所有快照。
    #[test]
    fn random_interest_changes_and_completions_remain_bounded_and_release_snapshots(
        operations in prop::collection::vec((0_u8..7, -8_i64..=8, any::<usize>()), 0..300),
    ) {
        check_random_trajectory(operations)?;
    }
}

fn check_random_trajectory(
    operations: Vec<(u8, i64, usize)>,
) -> proptest::test_runner::TestCaseResult {
    let generator = generator();
    let charge = ChunkData::uniform(VoxelSample::AIR)
        .memory_usage()
        .total_bytes();
    let mut residency = Residency::new(run(), Arc::clone(&generator), limits(8, 2, 4, charge * 4));
    let mut jobs: Vec<GenerationJob<TerrainGenerator>> = Vec::new();
    let mut previous: Option<GenerationCompletion> = None;
    for (operation, x, selector) in operations {
        match operation {
            0 => residency
                .set_interest(
                    InterestId(0),
                    bounds(x, x),
                    bounds(x - 1, x + 1),
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap(),
            1 => jobs.extend(residency.load_requests(2).unwrap()),
            2 | 3 if !jobs.is_empty() => {
                let index = selector % jobs.len();
                let job = jobs.swap_remove(index);
                let completion = if operation == 2 {
                    job.run(&mut Scratch::default())
                } else {
                    job.cancel()
                };
                previous = Some(completion.clone());
                residency.complete(completion).unwrap();
            }
            4 => {
                residency.remove_interest(InterestId(0));
            }
            5 => {
                residency.evict_saved(1, saved()).unwrap();
            }
            6 => {
                if let Some(previous) = &previous {
                    let before = residency.stats();
                    prop_assert_eq!(
                        residency.complete(previous.clone()).unwrap(),
                        InstallOutcome::Stale
                    );
                    prop_assert_eq!(residency.stats(), before);
                }
            }
            _ => {}
        }
        let stats = residency.stats();
        prop_assert_eq!(stats.in_flight, jobs.len());
        prop_assert!(stats.in_flight <= 2 && stats.resident <= 4);
        prop_assert!(stats.resident_bytes <= charge * 4 && stats.desired <= 1);
        let mut observed = 0;
        for x in -8..=8 {
            if let Lookup::Known(snapshot) = residency.snapshot(key(x)) {
                prop_assert_eq!(
                    snapshot.data().data().uniform_value(),
                    Some(VoxelSample::AIR)
                );
                observed += 1;
            }
        }
        prop_assert_eq!(stats.resident, observed);
    }
    for job in jobs {
        residency
            .complete(job.run(&mut Scratch::default()))
            .unwrap();
    }
    residency.remove_interest(InterestId(0));
    residency.evict_saved(usize::MAX, saved()).unwrap();
    drop(previous);
    prop_assert_eq!(residency.stats().in_flight, 0);
    prop_assert_eq!(residency.stats().resident, 0);
    prop_assert_eq!(Arc::strong_count(generator.content()), 1);
    prop_assert_eq!(Arc::strong_count(&generator), 2);
    drop(residency);
    prop_assert_eq!(Arc::strong_count(&generator), 1);
    Ok(())
}
