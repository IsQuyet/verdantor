use std::num::NonZeroUsize;

use voxel::Lookup;
use world_state::{ChunkSnapshot, SavedWatermark};

use crate::{InstallOutcome, InterestId, InterestOrder, ResidencyError};

use super::{
    super::slots::{ResidentUsage, WorkState},
    fixtures::{
        accounting_bounds, accounting_key, assert_resident_accounting, fill_residents,
        shared_directory,
    },
};

// 同一非均匀底层载荷由多个区域共享时仍逐区计费，新增目录缓存元数据不能进入载荷预算。
#[test]
fn exact_payload_capacity_counts_shared_chunks_without_metadata() {
    let source = shared_directory(2, 1_000_000, true);
    let charge = source.generator.data.data().memory_usage().total_bytes();
    let exact = charge.checked_mul(2).unwrap();
    for capacity in [exact, exact - 1] {
        let mut directory = shared_directory(2, capacity, true);
        let bounds = accounting_bounds(0, 1);
        directory
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let mut jobs = directory.load_requests(2).unwrap().into_iter();
        assert_eq!(
            directory
                .complete(jobs.next().unwrap().run(&mut ()))
                .unwrap(),
            InstallOutcome::Installed
        );
        assert_resident_accounting(&directory);
        let second = jobs.next().unwrap();
        let key = second.key();
        let result = directory.complete(second.run(&mut ()));
        if capacity == exact {
            assert_eq!(result, Ok(InstallOutcome::Installed));
            assert_eq!(directory.stats().resident_bytes, exact);
            assert!(directory.load_requests(1).unwrap().is_empty());
        } else {
            assert_eq!(
                result,
                Err(ResidencyError::PayloadLimit {
                    key,
                    required: charge,
                    remaining: charge - 1
                })
            );
            assert_eq!(directory.stats().resident, 1);
            assert_eq!(directory.stats().blocked, 1);
            assert!(directory.retry(key));
            assert_resident_accounting(&directory);
            let retried = directory.load_requests(1).unwrap().pop().unwrap();
            assert!(matches!(
                directory.complete(retried.run(&mut ())),
                Err(ResidencyError::PayloadLimit { .. })
            ));
            assert_resident_accounting(&directory);
            directory
                .set_interest(
                    InterestId(1),
                    accounting_bounds(1, 1),
                    accounting_bounds(1, 1),
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap();
            assert_eq!(
                directory
                    .evict_saved(1, SavedWatermark::baseline(directory.run_id()))
                    .unwrap(),
                [accounting_key(0)]
            );
            assert_eq!(directory.slots.pending(&key), Some(WorkState::Queued));
            assert_resident_accounting(&directory);
            fill_residents(&mut directory);
            assert_eq!(directory.stats().resident_bytes, charge);
        }
        assert_resident_accounting(&directory);
    }
}

// 满计数下替换同一个驻留项不应额外占一项，失败替换保持原事实和计费。
#[test]
fn count_limit_and_resident_replacement_preflight_usage() {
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
    let Lookup::Known(first) = directory.snapshot(accounting_key(0)) else {
        panic!("已驻留事实");
    };
    let second = ChunkSnapshot::baseline(
        directory.run_id(),
        accounting_key(1),
        first.generation(),
        first.data().clone(),
    );
    directory.slots.add_desired(accounting_key(1));
    let before = directory.stats();
    assert_eq!(
        directory.slots.install(second, directory.limits),
        Err(ResidencyError::ResidentLimit {
            key: accounting_key(1)
        })
    );
    assert_eq!(directory.stats().resident, before.resident);
    assert_eq!(directory.stats().resident_bytes, before.resident_bytes);
    assert_eq!(directory.stats().blocked, 1);
    assert_resident_accounting(&directory);
    let mixed = shared_directory(1, 1_000_000, true);
    let larger = ChunkSnapshot::baseline(
        directory.run_id(),
        first.key(),
        first.generation(),
        mixed.generator.data.clone(),
    );
    directory.limits.max_resident_bytes = NonZeroUsize::new(before.resident_bytes).unwrap();
    assert!(matches!(
        directory.slots.install(larger.clone(), directory.limits),
        Err(ResidencyError::PayloadLimit { .. })
    ));
    assert_resident_accounting(&directory);
    assert_eq!(directory.stats().resident_bytes, before.resident_bytes);
    directory.limits.max_resident_bytes = NonZeroUsize::new(1_000_000).unwrap();
    directory.slots.install(larger, directory.limits).unwrap();
    assert_resident_accounting(&directory);
    assert_eq!(directory.stats().resident, 1);
    assert!(directory.stats().resident_bytes > before.resident_bytes);
    directory.slots.install(first, directory.limits).unwrap();
    assert_resident_accounting(&directory);
    assert_eq!(directory.stats().resident_bytes, before.resident_bytes);
}

// 用私有计数字段注入实际分配无法达到的边界，只核对算术失败不造成半次增删。
#[test]
fn checked_usage_failures_precede_resident_mutation() {
    let mut directory = shared_directory(2, usize::MAX, false);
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
    let original = directory.slots.resident;
    let Lookup::Known(snapshot) = directory.snapshot(accounting_key(0)) else {
        panic!("已驻留事实");
    };
    let next = ChunkSnapshot::baseline(
        directory.run_id(),
        accounting_key(1),
        snapshot.generation(),
        snapshot.data().clone(),
    );
    directory.slots.resident.chunks = usize::MAX;
    assert!(matches!(
        directory.slots.install(next.clone(), directory.limits),
        Err(ResidencyError::ResidentLimit { .. })
    ));
    assert!(!directory.slots.entries.contains_key(&accounting_key(1)));
    directory.slots.resident = ResidentUsage {
        bytes: usize::MAX,
        ..original
    };
    assert!(matches!(
        directory.slots.install(next, directory.limits),
        Err(ResidencyError::PayloadLimit { .. })
    ));
    assert!(!directory.slots.entries.contains_key(&accounting_key(1)));
    directory.slots.resident = ResidentUsage {
        chunks: 0,
        ..original
    };
    assert!(matches!(
        directory.slots.evict(&[snapshot.key()]),
        Err(ResidencyError::ResidentLimit { .. })
    ));
    assert!(directory.slots.entries.contains_key(&snapshot.key()));
    directory.slots.resident = ResidentUsage {
        bytes: original.bytes - 1,
        ..original
    };
    assert!(matches!(
        directory.slots.evict(&[snapshot.key()]),
        Err(ResidencyError::PayloadLimit { .. })
    ));
    assert!(directory.slots.entries.contains_key(&snapshot.key()));
    directory.slots.resident = original;
    assert_resident_accounting(&directory);
}
