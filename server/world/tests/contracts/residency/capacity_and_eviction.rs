use std::{collections::HashSet, sync::Arc};

use space::{RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, Lookup, VoxelSample};
use world::{InstallOutcome, InterestId, InterestOrder, Residency, ResidencyError};
use world_state::{SavedWatermark, StateError, WorldRun};
use worldgen::Scratch;

use crate::fixtures::{
    accounting_bounds as bounds, accounting_key as key, drain, generator, limits, run,
};

fn saved() -> SavedWatermark {
    SavedWatermark::baseline(run())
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
