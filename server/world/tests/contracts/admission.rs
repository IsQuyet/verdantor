//! 加载、滞回与可恢复性共同定义的驻留接纳及其失败原子性。

use std::collections::HashSet;

use space::{SpaceId, VoxelBox, WorldPos};
use voxel::Lookup;
use world::{
    ChunkReplacement, GenerationJob, InstallOutcome, InterestId, InterestOrder, ResidencyError,
};
use world_state::SavedWatermark;

use super::fixtures::{
    accounting_bounds as bounds, accounting_key as key, fill_residents, payload, shared_directory,
};

// 加载重叠、多个滞回保护和不可恢复历史指向同一键时，只占一个驻留承诺。
#[test]
fn overlapping_load_retention_and_history_share_one_residency_commitment() {
    let mut directory = shared_directory(3, 1_000_000, false);
    let a = InterestId(1);
    directory
        .set_interest(
            a,
            bounds(0, 2),
            bounds(0, 2),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    let changed = payload(&directory, true);
    directory
        .publish(vec![ChunkReplacement {
            key: key(0),
            base: directory.published_at(),
            data: changed,
        }])
        .unwrap()
        .unwrap();
    for id in [a, InterestId(2), InterestId(3)] {
        directory
            .set_interest(
                id,
                bounds(0, 0),
                bounds(0, 2),
                0,
                InterestOrder::DistanceFrom(key(0)),
            )
            .unwrap();
    }
    directory
        .set_interest(
            InterestId(4),
            bounds(2, 2),
            bounds(2, 2),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(directory.stats().desired, 2);
    assert!(directory.load_requests(4).unwrap().is_empty());
    let before = directory.stats();
    assert_eq!(
        directory.set_interest(
            InterestId(5),
            bounds(3, 3),
            bounds(3, 3),
            0,
            InterestOrder::RangeMidpoint
        ),
        Err(ResidencyError::ResidencyBudget { limit: 3 })
    );
    assert_eq!(directory.take_interest_changes(InterestId(5)), None);
    assert_eq!(directory.stats(), before);
}

// 世界级滞回仅检查现有有界驻留；未加载的旧排队成员退出后不继续占承诺。
#[test]
fn world_sized_retention_counts_only_actual_residents_and_current_load() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let id = InterestId(1);
    let whole = VoxelBox::new(
        WorldPos::new(SpaceId(1), [i64::MIN; 3]),
        WorldPos::new(SpaceId(1), [i64::MAX; 3]),
    )
    .unwrap();
    directory
        .set_interest(id, bounds(0, 0), whole, 0, InterestOrder::RangeMidpoint)
        .unwrap();
    fill_residents(&mut directory);
    for x in [1, 2] {
        directory
            .set_interest(id, bounds(x, x), whole, 0, InterestOrder::RangeMidpoint)
            .unwrap();
    }
    assert_eq!(directory.stats().desired, 1);
    assert_eq!(directory.stats().resident, 1);
    assert_eq!(directory.stats().queued, 1);
    fill_residents(&mut directory);
    assert_eq!(directory.stats().resident, 2);
    assert!(matches!(directory.snapshot(key(1)), Lookup::NotResident));
    directory.take_interest_changes(id).unwrap();
    let before = directory.stats();
    assert_eq!(
        directory.set_interest(id, bounds(3, 3), whole, 0, InterestOrder::RangeMidpoint),
        Err(ResidencyError::ResidencyBudget { limit: 2 })
    );
    assert_eq!(directory.stats(), before);
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    assert!(
        directory
            .evict_saved(2, SavedWatermark::baseline(directory.run_id()))
            .unwrap()
            .is_empty()
    );
    directory.remove_interest(id);
    assert_eq!(
        directory
            .evict_saved(2, SavedWatermark::baseline(directory.run_id()))
            .unwrap(),
        [key(0), key(2)]
    );
}

// 候选并集拒绝发生在注册、引用计数、待检查集合、排序和任务凭证变化之前。
#[test]
fn rejected_replacement_preserves_checks_order_snapshots_and_real_loading_ticket() {
    let mut directory = shared_directory(3, 1_000_000, false);
    let id = InterestId(1);
    directory
        .set_interest(
            id,
            bounds(0, 2),
            bounds(0, 2),
            0,
            InterestOrder::DistanceFrom(key(0)),
        )
        .unwrap();
    let first = directory.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(first.key(), key(0));
    assert_eq!(
        directory.complete(first.run(&mut ())).unwrap(),
        InstallOutcome::Installed
    );
    let loading = directory.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(loading.key(), key(1));
    let Lookup::Known(original) = directory.snapshot(key(0)) else {
        panic!("已加载基线");
    };
    let before = directory.stats();
    let at = directory.published_at();
    assert_eq!(
        directory.set_interest(
            id,
            bounds(1, 3),
            bounds(0, 3),
            9,
            InterestOrder::DistanceFrom(key(3))
        ),
        Err(ResidencyError::ResidencyBudget { limit: 3 })
    );
    assert_eq!(directory.stats(), before);
    assert_eq!(directory.published_at(), at);
    assert_eq!(
        directory.take_interest_changes(id),
        Some(HashSet::from([key(0), key(1), key(2)]))
    );
    let Lookup::Known(current) = directory.snapshot(key(0)) else {
        panic!("拒绝后保留基线");
    };
    assert_eq!(current.revision_id(), original.revision_id());
    assert_eq!(
        directory.complete(loading.cancel()).unwrap(),
        InstallOutcome::Cancelled
    );
    let jobs = directory.load_requests(4).unwrap();
    assert_eq!(
        jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
        [key(1), key(2)]
    );
    for job in jobs {
        assert_eq!(
            directory.complete(job.run(&mut ())).unwrap(),
            InstallOutcome::Installed
        );
    }
    assert_eq!(
        directory.take_interest_changes(id),
        Some(HashSet::from([key(1), key(2)]))
    );
    assert!(matches!(directory.snapshot(key(3)), Lookup::NotResident));
}

// 候选使用替换后的滞回；实际退休前基线仍占槽，取消需求的物理任务须交回真实完成。
#[test]
fn admitted_motion_waits_for_retirement_and_physical_completion_before_dispatch() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let id = InterestId(1);
    directory
        .set_interest(
            id,
            bounds(0, 1),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    let saved = SavedWatermark::baseline(directory.run_id());
    directory
        .set_interest(
            id,
            bounds(2, 2),
            bounds(2, 2),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(directory.stats().resident, 2);
    assert!(directory.load_requests(4).unwrap().is_empty());
    assert!(directory.evict_saved(0, saved).unwrap().is_empty());
    assert_eq!(directory.evict_saved(1, saved).unwrap(), [key(0)]);
    let old = directory.load_requests(4).unwrap().pop().unwrap();
    assert_eq!(old.key(), key(2));
    directory
        .set_interest(
            id,
            bounds(3, 3),
            bounds(3, 3),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert!(directory.load_requests(4).unwrap().is_empty());
    assert_eq!(directory.stats().in_flight, 1);
    assert_eq!(directory.evict_saved(1, saved).unwrap(), [key(1)]);
    let current = directory.load_requests(4).unwrap().pop().unwrap();
    assert_eq!(current.key(), key(3));
    assert_eq!(directory.stats().in_flight, 2);
    let stale = old.run(&mut ());
    assert_eq!(
        directory.complete(stale.clone()).unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(directory.stats().in_flight, 1);
    assert_eq!(directory.complete(stale).unwrap(), InstallOutcome::Stale);
    assert_eq!(directory.stats().in_flight, 1);
    assert_eq!(
        directory.complete(current.run(&mut ())).unwrap(),
        InstallOutcome::Installed
    );
    assert_eq!(directory.stats().resident, 1);
    assert_eq!(directory.stats().in_flight, 0);
    assert!(matches!(directory.snapshot(key(2)), Lookup::NotResident));
}

// 滞回外基线变成历史会扩大承诺；拒绝单目标或混合批时保留全部快照、切点与检查义务。
#[test]
fn publication_rechecks_new_history_and_atomically_preserves_old_facts_when_full() {
    for targets in [&[0][..], &[1, 0][..]] {
        let mut directory = shared_directory(2, 1_000_000, false);
        let id = InterestId(1);
        directory
            .set_interest(
                id,
                bounds(0, 1),
                bounds(0, 1),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        fill_residents(&mut directory);
        let originals: Vec<_> = [0, 1]
            .into_iter()
            .map(|x| {
                let Lookup::Known(snapshot) = directory.snapshot(key(x)) else {
                    panic!("已驻留基线");
                };
                snapshot
            })
            .collect();
        directory
            .set_interest(
                id,
                bounds(1, 2),
                bounds(1, 2),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        directory.take_interest_changes(id).unwrap();
        let changed = payload(&directory, true);
        let at = directory.published_at();
        let before = directory.stats();
        let updates = targets
            .iter()
            .map(|&x| ChunkReplacement {
                key: key(x),
                base: at,
                data: changed.clone(),
            })
            .collect();
        assert_eq!(
            directory.publish(updates),
            Err(ResidencyError::ResidencyBudget { limit: 2 })
        );
        assert_eq!(directory.stats(), before);
        assert_eq!(directory.published_at(), at);
        assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
        for original in &originals {
            let Lookup::Known(current) = directory.snapshot(original.key()) else {
                panic!("拒绝保留原快照");
            };
            assert_eq!(current.revision_id(), original.revision_id());
        }
        directory
            .set_interest(
                id,
                bounds(1, 1),
                bounds(1, 1),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let updates = targets
            .iter()
            .map(|&x| ChunkReplacement {
                key: key(x),
                base: at,
                data: changed.clone(),
            })
            .collect();
        let committed = directory.publish(updates).unwrap().unwrap();
        assert_eq!(committed, at.next().unwrap());
        assert_eq!(
            directory.take_interest_changes(id),
            Some(if targets.contains(&1) {
                HashSet::from([key(1)])
            } else {
                HashSet::new()
            })
        );
        assert!(
            matches!(directory.snapshot(key(0)), Lookup::Known(snapshot) if snapshot.changed_at() == committed)
        );
    }
}

// 批中每个目标单独都能放入剩余一槽，整批产生两个历史时须按最终并集共同拒绝。
#[test]
fn publication_admits_the_final_multi_chunk_history_union_as_one_batch() {
    let mut directory = shared_directory(3, 1_000_000, false);
    let id = InterestId(1);
    directory
        .set_interest(
            id,
            bounds(0, 2),
            bounds(0, 2),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    directory
        .set_interest(
            id,
            bounds(3, 4),
            bounds(3, 4),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory.take_interest_changes(id).unwrap();
    let changed = payload(&directory, true);
    let at = directory.published_at();
    let before = directory.stats();
    let updates = || {
        [0, 1]
            .into_iter()
            .map(|x| ChunkReplacement {
                key: key(x),
                base: at,
                data: changed.clone(),
            })
            .collect()
    };
    assert_eq!(
        directory.publish(updates()),
        Err(ResidencyError::ResidencyBudget { limit: 3 })
    );
    assert_eq!(directory.stats(), before);
    assert_eq!(directory.published_at(), at);
    for x in 0..=2 {
        assert!(
            matches!(directory.snapshot(key(x)), Lookup::Known(snapshot) if snapshot.changed_at() == at)
        );
    }
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    directory
        .set_interest(
            id,
            bounds(4, 4),
            bounds(4, 4),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let committed = directory.publish(updates()).unwrap().unwrap();
    assert_eq!(committed, at.next().unwrap());
    assert_eq!(
        directory
            .evict_saved(3, SavedWatermark::from_confirmed(committed))
            .unwrap(),
        [key(2)]
    );
    let before = directory.stats();
    assert_eq!(
        directory.set_interest(
            id,
            bounds(4, 5),
            bounds(4, 5),
            0,
            InterestOrder::RangeMidpoint
        ),
        Err(ResidencyError::ResidencyBudget { limit: 3 })
    );
    assert_eq!(directory.stats(), before);
    for x in [0, 1] {
        assert!(
            matches!(directory.snapshot(key(x)), Lookup::Known(snapshot) if snapshot.changed_at() == committed)
        );
    }
}
