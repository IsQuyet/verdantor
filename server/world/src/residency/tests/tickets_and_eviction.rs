use std::{collections::HashSet, sync::Arc};

use space::{ChunkKey, SpaceId};
use voxel::Lookup;
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, SavedWatermark, StateError, WorldRun,
};
use worldgen::{Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters};

use crate::{ChunkReplacement, InterestId, InterestOrder, ResidencyError};

use super::fixtures::{
    accounting_bounds, accounting_key, assert_resident_accounting, directory, fill_residents,
    request_two, shared_directory,
};

// 列来源归零与水位推进均不代表当前加载器能恢复非零变化历史。
#[test]
fn restored_columns_and_saved_watermarks_do_not_make_history_regenerable() {
    let mut directory = directory();
    request_two(&mut directory);
    for job in directory.load_requests(2).unwrap() {
        directory
            .complete(job.run(&mut Scratch::default()))
            .unwrap();
    }
    let key = ChunkKey::new(SpaceId(1), [0, 32, 0]).unwrap();
    let Lookup::Known(baseline) = directory.snapshot(key) else {
        panic!("已驻留基线");
    };
    let changed = CommitPoint::new(directory.run_id(), CommitSeq::new(5));
    let restored = ChunkSnapshot::new(
        key,
        baseline.generation(),
        baseline.data().clone(),
        [ColumnVersion::BASELINE; 3],
        changed,
        world_state::BrickChanges::uniform(changed.seq()),
    )
    .unwrap();
    directory.slots.install(restored, directory.limits).unwrap();
    directory.published = changed;
    directory.remove_interest(InterestId(1));
    let saved =
        SavedWatermark::from_confirmed(CommitPoint::new(directory.run_id(), CommitSeq::new(4)));
    let evicted = directory.evict_saved(2, saved).unwrap();
    assert_eq!(evicted, [ChunkKey::new(SpaceId(1), [1, 32, 0]).unwrap()]);
    assert!(matches!(directory.snapshot(key), Lookup::Known(_)));
    assert!(
        directory
            .evict_saved(2, saved.advance(changed).unwrap())
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        directory.set_interest(
            InterestId(2),
            accounting_bounds(1, 2),
            accounting_bounds(1, 2),
            0,
            InterestOrder::RangeMidpoint,
        ),
        Err(ResidencyError::ResidencyBudget { limit: 2 })
    );
    assert_eq!(directory.take_interest_changes(InterestId(2)), None);
}

// 请求编号必须足以容纳整批，否则保持排队状态与容量。
#[test]
fn insufficient_serials_reject_the_whole_batch_without_wrapping() {
    let mut directory = directory();
    request_two(&mut directory);
    directory.next_serial = u64::MAX - 1;
    assert!(matches!(
        directory.load_requests(2),
        Err(ResidencyError::TicketExhausted)
    ));
    assert_eq!(directory.stats().queued, 2);
    assert_eq!(directory.stats().in_flight, 0);
    let job = directory.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(job.serial, u64::MAX);
    directory.complete(job.cancel()).unwrap();
    assert!(matches!(
        directory.load_requests(1),
        Err(ResidencyError::TicketExhausted)
    ));
    assert_eq!(directory.stats().queued, 2);
    assert_eq!(directory.stats().in_flight, 0);
}

// 相同任务凭证不能绕过生成输入来源校验。
#[test]
fn matching_ticket_with_wrong_generation_input_cannot_install() {
    let mut directory = directory();
    request_two(&mut directory);
    let job = directory.load_requests(1).unwrap().pop().unwrap();
    let key = job.key();
    let alternate = TerrainGenerator::new(
        Arc::clone(directory.generator.content()),
        TerrainParameters {
            seed: 1,
            ..TerrainParameters::default()
        },
        &TerrainBindings::default(),
    )
    .unwrap();
    let mut completion = job.run(&mut Scratch::default());
    completion.input = alternate.input_id(key.space());
    assert_eq!(
        directory.complete(completion),
        Err(ResidencyError::SourceMismatch { key })
    );
    assert_eq!(directory.stats().resident, 0);
    assert_eq!(directory.stats().failed, 1);
    assert!(matches!(directory.snapshot(key), Lookup::NotResident));
    assert_resident_accounting(&directory);
}

// 计数耗尽不影响无净变化提交，也不能让失败发布留下新快照。
#[test]
fn publication_exhaustion_preserves_state_and_accepts_noops() {
    let mut directory = shared_directory(1, 1_000_000, false);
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
    fill_residents(&mut directory);
    let base = directory.published_at();
    directory.take_interest_changes(InterestId(1)).unwrap();
    let check_work = directory.check_work.changed_interest_pairs;
    directory.published = CommitPoint::new(directory.run_id(), CommitSeq::new(u64::MAX));
    let before = directory.stats();
    assert_eq!(
        directory.publish(vec![ChunkReplacement {
            key: accounting_key(0),
            base,
            data: directory.generator.data.clone(),
        }]),
        Ok(None)
    );
    let data = shared_directory(1, 1_000_000, true).generator.data.clone();
    assert_eq!(
        directory.publish(vec![ChunkReplacement {
            key: accounting_key(0),
            base,
            data
        }]),
        Err(ResidencyError::State(StateError::CounterExhausted))
    );
    assert_eq!(directory.stats(), before);
    assert_eq!(directory.check_work.changed_interest_pairs, check_work);
    assert_eq!(
        directory.take_interest_changes(InterestId(1)),
        Some(HashSet::new())
    );
    assert_eq!(directory.published_at().seq(), CommitSeq::new(u64::MAX));
    let Lookup::Known(snapshot) = directory.snapshot(accounting_key(0)) else {
        panic!("已驻留事实")
    };
    assert_eq!(snapshot.changed_at(), base);
}

// 手工恢复“列版本归零但最近持久变化未保存”的事实，也必须经过同一安装计费边界。
#[test]
fn eviction_respects_retention_saved_watermarks_and_external_snapshots() {
    let mut directory = shared_directory(4, 1_000_000, true);
    let bounds = accounting_bounds(0, 2);
    directory
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    fill_residents(&mut directory);
    let Lookup::Known(held) = directory.snapshot(accounting_key(0)) else {
        panic!("已驻留事实");
    };
    let changed = CommitPoint::new(directory.run_id(), CommitSeq::new(5));
    let restored = ChunkSnapshot::new(
        held.key(),
        held.generation(),
        held.data().clone(),
        [ColumnVersion::BASELINE; 3],
        changed,
        world_state::BrickChanges::uniform(changed.seq()),
    )
    .unwrap();
    directory.slots.install(restored, directory.limits).unwrap();
    directory.published = changed;
    assert_resident_accounting(&directory);
    let load = accounting_bounds(2, 2);
    directory
        .set_interest(
            InterestId(1),
            load,
            accounting_bounds(1, 2),
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    assert_resident_accounting(&directory);
    let saved =
        SavedWatermark::from_confirmed(CommitPoint::new(directory.run_id(), CommitSeq::new(4)));
    assert!(directory.evict_saved(4, saved).unwrap().is_empty());
    assert_resident_accounting(&directory);
    let other_run = WorldRun {
        epoch: directory.run_id().epoch.next().unwrap(),
        ..directory.run_id()
    };
    let before = directory.stats();
    assert_eq!(
        directory.evict_saved(4, SavedWatermark::baseline(other_run)),
        Err(StateError::RunMismatch.into())
    );
    assert_eq!(directory.stats(), before);
    directory.remove_interest(InterestId(1));
    assert_resident_accounting(&directory);
    assert_eq!(
        directory.evict_saved(1, saved).unwrap(),
        [accounting_key(1)]
    );
    assert_resident_accounting(&directory);
    assert_eq!(
        directory
            .evict_saved(1, saved.advance(changed).unwrap())
            .unwrap(),
        [accounting_key(2)]
    );
    assert_resident_accounting(&directory);
    assert!(directory.evict_saved(0, saved).unwrap().is_empty());
    assert!(directory.evict_saved(4, saved).unwrap().is_empty());
    assert_resident_accounting(&directory);
    assert_eq!(directory.stats().resident, 1);
    assert!(held.data().data().memory_usage().total_bytes() > 0);
}
