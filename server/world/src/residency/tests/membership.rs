use std::{collections::HashSet, num::NonZeroUsize, sync::Arc};

use content::ContentChunk;
use voxel::{ChunkIndex, NaturalId, NaturalSample};
use world_state::SavedWatermark;

use crate::{ChunkReplacement, InstallOutcome, InterestId, InterestOrder};

use super::fixtures::{accounting_bounds, accounting_key, fill_residents, shared_directory};

// 生产路径的成员登记工作量只等于进出差量，未消费集合连续移动后仍受当前加载体积约束。
#[test]
fn pending_membership_work_visits_only_entering_and_leaving_keys() {
    let mut directory = shared_directory(1024, 1_000_000, false);
    directory.limits.max_interest_work = NonZeroUsize::new(2048).unwrap();
    let id = InterestId(1);
    directory
        .set_interest(
            id,
            accounting_bounds(0, 1023),
            accounting_bounds(0, 1025),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(directory.check_work.membership_keys, 1024);
    for min in [1, 2] {
        directory
            .set_interest(
                id,
                accounting_bounds(min, min + 1023),
                accounting_bounds(0, 1025),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let interest = &directory.interests[&id];
        assert_eq!(interest.pending_checks.len(), interest.count);
        assert!(
            interest
                .pending_checks
                .iter()
                .all(|key| interest.load.contains(*key))
        );
    }
    assert_eq!(directory.check_work.membership_keys, 1028);
    let checks = directory.take_interest_changes(id).unwrap();
    assert_eq!(
        checks,
        (2..=1025).map(accounting_key).collect::<HashSet<_>>()
    );
    directory
        .set_interest(
            id,
            accounting_bounds(2, 1025),
            accounting_bounds(-5, 1030),
            3,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(directory.check_work.membership_keys, 1028);
    assert_eq!(directory.check_work.changed_interest_pairs, 0);
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    assert_eq!(directory.desired_len(), 1024);
    assert_eq!(directory.interest_work, 1024);
}

// 未消费集合从大范围缩成单成员时回收历史容量，交集义务和新进入义务均完整保留。
#[test]
fn shrinking_load_reclaims_pending_capacity_without_losing_checks() {
    for target in [512, 2048] {
        let mut directory = shared_directory(1024, 1_000_000, false);
        directory.limits.max_interest_work = NonZeroUsize::new(1024).unwrap();
        let id = InterestId(1);
        directory
            .set_interest(
                id,
                accounting_bounds(0, 1023),
                accounting_bounds(0, 1023),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let original_capacity = directory.interests[&id].pending_checks.capacity();
        assert!(original_capacity >= 1024);
        directory
            .set_interest(
                id,
                accounting_bounds(target, target),
                accounting_bounds(target, target),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let interest = &directory.interests[&id];
        assert_eq!(
            interest.pending_checks,
            HashSet::from([accounting_key(target)])
        );
        assert!(interest.pending_checks.capacity() <= 4 * interest.pending_checks.len());
        assert!(interest.pending_checks.capacity() < original_capacity);
        let delta_work = if target < 1024 { 1023 } else { 1025 };
        assert_eq!(directory.check_work.membership_keys, 1024 + delta_work);
        assert_eq!(directory.interest_work, 1);
        assert_eq!(
            directory.take_interest_changes(id),
            Some(HashSet::from([accounting_key(target)]))
        );
    }
}

// 离开全部未消费键且没有新进入键时，空集合也释放旧分配。
#[test]
fn shrinking_load_releases_empty_pending_capacity() {
    let mut directory = shared_directory(1024, 1_000_000, false);
    directory.limits.max_interest_work = NonZeroUsize::new(1024).unwrap();
    let id = InterestId(1);
    directory
        .set_interest(
            id,
            accounting_bounds(0, 0),
            accounting_bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory.take_interest_changes(id).unwrap();
    directory
        .set_interest(
            id,
            accounting_bounds(0, 1023),
            accounting_bounds(0, 1023),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(directory.interests[&id].pending_checks.len(), 1023);
    directory
        .set_interest(
            id,
            accounting_bounds(0, 0),
            accounting_bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_eq!(directory.interests[&id].pending_checks.capacity(), 0);
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    assert_eq!(directory.check_work.membership_keys, 1 + 1023 + 1023);
}

// 生产登记按变化键与来源的笛卡尔积检查包含关系，无净变化和失败发布均不登记。
#[test]
fn changed_fact_registration_visits_interests_without_enumerating_load_members() {
    let mut directory = shared_directory(1024, 1_000_000, false);
    directory.limits.max_interest_work = NonZeroUsize::new(2048).unwrap();
    directory
        .set_interest(
            InterestId(1),
            accounting_bounds(0, 1023),
            accounting_bounds(0, 1023),
            2,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    directory
        .set_interest(
            InterestId(2),
            accounting_bounds(0, 0),
            accounting_bounds(0, 0),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let job = directory.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(job.key(), accounting_key(0));
    assert_eq!(
        directory.complete(job.run(&mut ())).unwrap(),
        InstallOutcome::Installed
    );
    assert_eq!(directory.check_work.changed_interest_pairs, 2);
    let base = directory.published_at();
    let original = directory.generator.data.clone();
    assert_eq!(
        directory.publish(vec![ChunkReplacement {
            key: accounting_key(0),
            base,
            data: original.clone(),
        }]),
        Ok(None)
    );
    assert_eq!(directory.check_work.changed_interest_pairs, 2);
    let mut edit = original.data().edit();
    edit.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::new(NaturalId(0), 200).unwrap(),
    );
    let changed = ContentChunk::new(Arc::clone(original.content()), edit.finish()).unwrap();
    let at = directory
        .publish(vec![ChunkReplacement {
            key: accounting_key(0),
            base,
            data: changed,
        }])
        .unwrap()
        .unwrap();
    assert_eq!(directory.check_work.changed_interest_pairs, 4);
    for id in [InterestId(1), InterestId(2)] {
        directory.take_interest_changes(id).unwrap();
    }
    assert!(
        directory
            .publish(vec![ChunkReplacement {
                key: accounting_key(0),
                base,
                data: original.clone(),
            }])
            .is_err()
    );
    assert_eq!(directory.check_work.changed_interest_pairs, 4);
    directory
        .publish(vec![ChunkReplacement {
            key: accounting_key(0),
            base: at,
            data: original,
        }])
        .unwrap()
        .unwrap();
    assert_eq!(directory.check_work.changed_interest_pairs, 6);
    for id in [InterestId(1), InterestId(2)] {
        assert_eq!(
            directory.take_interest_changes(id),
            Some(HashSet::from([accounting_key(0)]))
        );
    }
    assert_eq!(directory.check_work.membership_keys, 1025);
}

// 卸载只在成功后按实际键检查当前来源，范围外键不会进入待检查集合。
#[test]
fn eviction_registration_counts_only_successful_actual_keys() {
    let mut directory = shared_directory(2, 1_000_000, false);
    let id = InterestId(1);
    directory
        .set_interest(
            id,
            accounting_bounds(0, 1),
            accounting_bounds(0, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    directory.take_interest_changes(id).unwrap();
    directory
        .set_interest(
            id,
            accounting_bounds(1, 1),
            accounting_bounds(1, 1),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    let before = directory.check_work.changed_interest_pairs;
    let saved = SavedWatermark::baseline(directory.run_id());
    assert!(directory.evict_saved(0, saved).unwrap().is_empty());
    assert_eq!(directory.check_work.changed_interest_pairs, before);
    assert_eq!(
        directory.evict_saved(2, saved).unwrap(),
        [accounting_key(0)]
    );
    assert_eq!(directory.check_work.changed_interest_pairs, before + 1);
    assert_eq!(directory.take_interest_changes(id), Some(HashSet::new()));
    assert!(directory.evict_saved(2, saved).unwrap().is_empty());
    assert_eq!(directory.check_work.changed_interest_pairs, before + 1);
}
