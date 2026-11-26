//! 兴趣范围内当前事实的合并检查义务与单消费者所有权移交。

use std::collections::HashSet;

use voxel::Lookup;
use world::{ChunkReplacement, InstallOutcome, InterestId, InterestOrder};
use world_state::SavedWatermark;

use super::fixtures::{
    accounting_bounds as bounds, accounting_key as key, fill_residents, payload, shared_directory,
};

// 初始成员、同观察切点的生成安装以及已驻留成员的新注册都独立产生检查义务。
#[test]
fn initial_and_installed_checks_are_independent_for_each_interest() {
    let mut directory = shared_directory(3, 1_000_000, false);
    let a = InterestId(1);
    let b = InterestId(2);
    assert_eq!(directory.take_interest_changes(a), None);
    directory
        .set_interest(
            a,
            bounds(0, 1),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory
        .set_interest(
            b,
            bounds(1, 2),
            bounds(1, 2),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(
        directory.take_interest_changes(a),
        Some(HashSet::from([key(0), key(1)]))
    );
    assert_eq!(directory.take_interest_changes(a), Some(HashSet::new()));
    assert_eq!(
        directory.take_interest_changes(b),
        Some(HashSet::from([key(1), key(2)]))
    );
    let at = directory.published_at();
    fill_residents(&mut directory);
    assert_eq!(directory.published_at(), at);
    let owned = directory.take_interest_changes(a).unwrap();
    assert_eq!(owned, HashSet::from([key(0), key(1)]));
    assert_eq!(directory.take_interest_changes(a), Some(HashSet::new()));
    assert_eq!(
        directory.take_interest_changes(b),
        Some(HashSet::from([key(1), key(2)]))
    );
    directory
        .set_interest(
            InterestId(3),
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert!(directory.load_requests(1).unwrap().is_empty());
    assert_eq!(
        directory.take_interest_changes(InterestId(3)),
        Some(HashSet::from([key(0)]))
    );
    assert_eq!(directory.take_interest_changes(a), Some(HashSet::new()));
    for key in owned {
        assert!(matches!(directory.snapshot(key), Lookup::Known(_)));
    }
}

// 进入其他来源已保持驻留的成员仍需检查，滞回内但加载范围外的发布只通知实际加载来源。
#[test]
fn entering_resident_members_and_publishing_outside_load_follow_current_membership() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let a = InterestId(1);
    let b = InterestId(2);
    directory
        .set_interest(
            a,
            bounds(0, 1),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    directory
        .set_interest(
            b,
            bounds(0, 0),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory.take_interest_changes(a).unwrap();
    directory.take_interest_changes(b).unwrap();
    directory
        .set_interest(
            b,
            bounds(1, 1),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(
        directory.take_interest_changes(b),
        Some(HashSet::from([key(1)]))
    );
    assert!(directory.load_requests(1).unwrap().is_empty());
    let data = payload(&directory, true);
    directory
        .publish(vec![ChunkReplacement {
            key: key(0),
            base: directory.published_at(),
            data,
        }])
        .unwrap()
        .unwrap();
    assert_eq!(
        directory.take_interest_changes(a),
        Some(HashSet::from([key(0)]))
    );
    assert_eq!(directory.take_interest_changes(b), Some(HashSet::new()));
}

// 多次发布合并同一键，混合批次只登记净变化目标，消费后后续发布重新建立义务。
#[test]
fn publication_merges_actual_changes_and_registers_again_after_consumption() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let a = InterestId(1);
    let b = InterestId(2);
    directory
        .set_interest(
            a,
            bounds(0, 1),
            bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory
        .set_interest(
            b,
            bounds(1, 1),
            bounds(1, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    directory.take_interest_changes(a).unwrap();
    directory.take_interest_changes(b).unwrap();
    let original = payload(&directory, false);
    let changed = payload(&directory, true);
    let baseline = directory.published_at();
    let first = directory
        .publish(vec![
            ChunkReplacement {
                key: key(0),
                base: baseline,
                data: original.clone(),
            },
            ChunkReplacement {
                key: key(1),
                base: baseline,
                data: changed.clone(),
            },
        ])
        .unwrap()
        .unwrap();
    let second = directory
        .publish(vec![ChunkReplacement {
            key: key(1),
            base: first,
            data: original.clone(),
        }])
        .unwrap()
        .unwrap();
    let third = directory
        .publish(vec![ChunkReplacement {
            key: key(1),
            base: second,
            data: changed.clone(),
        }])
        .unwrap()
        .unwrap();
    assert_eq!(
        directory.take_interest_changes(a),
        Some(HashSet::from([key(1)]))
    );
    assert_eq!(
        directory.take_interest_changes(b),
        Some(HashSet::from([key(1)]))
    );
    assert_eq!(
        directory
            .publish(vec![ChunkReplacement {
                key: key(1),
                base: third,
                data: changed,
            }])
            .unwrap(),
        None
    );
    assert_eq!(directory.publish(Vec::new()).unwrap(), None);
    assert_eq!(directory.take_interest_changes(a), Some(HashSet::new()));
    assert_eq!(directory.take_interest_changes(b), Some(HashSet::new()));
    directory
        .publish(vec![ChunkReplacement {
            key: key(1),
            base: third,
            data: original,
        }])
        .unwrap()
        .unwrap();
    assert_eq!(
        directory.take_interest_changes(a),
        Some(HashSet::from([key(1)]))
    );
    assert_eq!(
        directory.take_interest_changes(b),
        Some(HashSet::from([key(1)]))
    );
}

// 删除注册释放旧义务，同身份重建仅登记当前成员，旧凭证、取消与重复完成都不新增检查。
#[test]
fn registration_recreation_and_stale_completions_do_not_inherit_old_checks() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let id = InterestId(1);
    directory
        .set_interest(
            id,
            bounds(0, 0),
            bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let old = directory.load_requests(1).unwrap().pop().unwrap();
    assert!(directory.remove_interest(id));
    assert_eq!(directory.take_interest_changes(id), None);
    directory
        .set_interest(
            id,
            bounds(1, 1),
            bounds(1, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(
        directory.take_interest_changes(id),
        Some(HashSet::from([key(1)]))
    );
    assert_eq!(
        directory.complete(old.run(&mut ())).unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    let cancelled = directory.load_requests(1).unwrap().pop().unwrap().cancel();
    assert_eq!(
        directory.complete(cancelled).unwrap(),
        InstallOutcome::Cancelled
    );
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    let completion = directory
        .load_requests(1)
        .unwrap()
        .pop()
        .unwrap()
        .run(&mut ());
    assert_eq!(
        directory.complete(completion.clone()).unwrap(),
        InstallOutcome::Installed
    );
    assert_eq!(
        directory.take_interest_changes(id),
        Some(HashSet::from([key(1)]))
    );
    assert_eq!(
        directory.complete(completion).unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
}

// 未消费时连续 A→B→C 移动只保留当前加载键，交集原有义务保留，已消费交集不重新登记。
#[test]
fn consecutive_moves_bound_checks_to_current_load_and_preserve_intersection_state() {
    let mut directory = shared_directory(4, 1_000_000, false);
    let id = InterestId(1);
    for (min, max) in [(0, 2), (1, 3), (2, 4)] {
        directory
            .set_interest(
                id,
                bounds(min, max),
                bounds(0, 8),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
    }
    assert_eq!(
        directory.take_interest_changes(id),
        Some(HashSet::from([key(2), key(3), key(4)]))
    );
    directory
        .set_interest(
            id,
            bounds(3, 5),
            bounds(0, 8),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory
        .set_interest(
            id,
            bounds(4, 6),
            bounds(0, 8),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(
        directory.take_interest_changes(id),
        Some(HashSet::from([key(5), key(6)]))
    );
    assert_eq!(directory.stats().desired, 3);
}

// 优先级、滞回及量化内移动只更新政策，消费后的相同成员保持空集合。
#[test]
fn priority_retention_and_subchunk_motion_do_not_add_checks() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let id = InterestId(1);
    let load = bounds(0, 1);
    directory
        .set_interest(id, load, load, 0, InterestOrder::RangeMidpoint)
        .unwrap();
    directory.take_interest_changes(id).unwrap();
    directory
        .set_interest(id, load, load, 3, InterestOrder::RangeMidpoint)
        .unwrap();
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    directory
        .set_interest(id, load, bounds(-10, 10), 3, InterestOrder::RangeMidpoint)
        .unwrap();
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    let inner = space::VoxelBox::new(
        load.min().checked_offset([1; 3]).unwrap(),
        load.max_inclusive().checked_offset([-1; 3]).unwrap(),
    )
    .unwrap();
    directory
        .set_interest(id, inner, bounds(-10, 10), 3, InterestOrder::RangeMidpoint)
        .unwrap();
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
}

// 实际卸载范围位于所有加载范围之外，成功、空批和运行失配都不注入当前范围外的检查键。
#[test]
fn eviction_registers_only_actual_changes_inside_current_load() {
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
    directory.take_interest_changes(id).unwrap();
    directory
        .set_interest(
            id,
            bounds(1, 1),
            bounds(1, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let other_run = world_state::WorldRun {
        epoch: directory.run_id().epoch.next().unwrap(),
        ..directory.run_id()
    };
    assert!(
        directory
            .evict_saved(2, SavedWatermark::baseline(other_run))
            .is_err()
    );
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    assert!(
        directory
            .evict_saved(0, SavedWatermark::baseline(directory.run_id()))
            .unwrap()
            .is_empty()
    );
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    assert_eq!(
        directory
            .evict_saved(2, SavedWatermark::baseline(directory.run_id()))
            .unwrap(),
        [key(0)]
    );
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
}
