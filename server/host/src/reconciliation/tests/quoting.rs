use std::{collections::HashSet, num::NonZeroU64, time::Duration};

use net::{BatchId, ChunkResult};
use world_state::ChunkUpdate;

use super::super::{
    pending::FrozenTarget,
    prepare::{Inspected, PlanEntry},
};
use super::prepare_fixtures::{
    Case, cached, case_costs, case_fixture, fixture, fixture_costs, id, indivisible_fixture, key,
    owner_costs, range, reservation_parts, snapshot, workspace_capacities, workspace_owner_bytes,
};
use crate::{
    allocation::ExactVec,
    session::{DeliveryItem, InitialMessage},
};

// F、I/r、全部目录和构造阶段按真实布局重算，发送清单与 pending 清单分别持有列表。
#[test]
fn complete_batch_quote_matches_real_full_patch_and_cache_owners() {
    for case in [Case::Full, Case::Patch, Case::Cache] {
        let costs = case_costs(case);
        assert!(costs[0] > 0 && costs[1] > 0 && costs[3] > 0 && costs[4] > 0);
        if matches!(case, Case::Patch) {
            assert!(costs[2] > costs[1]);
        }
    }
    let mut fixture = case_fixture(Case::Full);
    let delivery = fixture
        .reconciliation
        .prepare_at(
            id(),
            &fixture.world,
            fixture.now,
            usize::MAX.into(),
            cached(Case::Full),
        )
        .unwrap()
        .unwrap();
    let pending = fixture.reconciliation.pending.as_ref().unwrap();
    let InitialMessage::Manifest(sent) = &delivery.initial_items().next().unwrap().message else {
        panic!("先决清单");
    };
    assert_eq!(pending.manifest, *sent);
    assert_ne!(
        pending.manifest.required().as_ptr(),
        sent.required().as_ptr()
    );
    assert_eq!(pending.targets.len(), 2);
    assert_eq!(delivery.initial_capacity(), 3);
}

// B 的精确字节可接纳，少一字节保留全部权威差额并且没有构造 Full 或克隆载荷 owner。
#[test]
fn batch_budget_exact_and_one_byte_short_are_checked_before_full_materialization() {
    for case in [Case::Full, Case::Patch, Case::Cache] {
        let exact = fixture_costs(&mut indivisible_fixture(case), case)[5];
        for short in [true, false] {
            let mut fixture = indivisible_fixture(case);
            let before_dirty = fixture.reconciliation.dirty.clone();
            let before_missing = fixture.reconciliation.missing.clone();
            let before_boundary = fixture.reconciliation.holding_boundary();
            let before_held = fixture.reconciliation.held_len();
            let strong = super::prepare_fixtures::content_owners(&fixture.world);
            let delivery = fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    fixture.now,
                    (exact - usize::from(short)).into(),
                    cached(case),
                )
                .unwrap();
            if short {
                assert!(delivery.is_none());
                assert!(fixture.reconciliation.pending.is_none());
                assert_eq!(fixture.reconciliation.full_builds, 0);
                assert_eq!(fixture.reconciliation.dirty, before_dirty);
                assert_eq!(fixture.reconciliation.missing, before_missing);
                assert_eq!(fixture.reconciliation.holding_boundary(), before_boundary);
                assert_eq!(fixture.reconciliation.held_len(), before_held);
                assert_eq!(
                    super::prepare_fixtures::content_owners(&fixture.world),
                    strong
                );
            } else {
                assert!(delivery.is_some());
                assert_eq!(fixture.reconciliation.full_builds, before_dirty.len());
                assert_eq!(fixture.reconciliation.payload_bytes(), exact);
                assert!(fixture.reconciliation.dirty.is_empty());
            }
        }
    }
}

// W 在内容扫描前接纳；额度等待保留工作，并在真实接纳批次前保持无批次期限。
#[test]
fn workspace_budget_precedes_scanning_without_starting_a_batch_deadline() {
    let mut measured = indivisible_fixture(Case::Full);
    let capacities = workspace_capacities(&mut measured, Case::Full);
    let exact = workspace_owner_bytes(capacities) + ChunkUpdate::planning_extra_bytes();
    for short in [true, false] {
        let mut fixture = indivisible_fixture(Case::Full);
        let dirty = fixture.reconciliation.dirty.clone();
        let missing = fixture.reconciliation.missing.clone();
        let now = fixture.now;
        assert!(
            fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    now,
                    (exact - usize::from(short)).into(),
                    cached(Case::Full)
                )
                .unwrap()
                .is_none()
        );
        assert_eq!(
            fixture.reconciliation.take_snapshot_checks(),
            usize::from(!short)
        );
        assert_eq!(fixture.reconciliation.full_builds, 0);
        assert_eq!(fixture.reconciliation.dirty, dirty);
        assert_eq!(fixture.reconciliation.missing, missing);
        assert!(
            fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    now + Duration::from_secs(2),
                    (exact - 1).into(),
                    cached(Case::Full)
                )
                .unwrap()
                .is_none()
        );
        assert!(
            !fixture
                .reconciliation
                .batch_timed_out(now + Duration::from_secs(50), Duration::from_secs(5))
        );
        let admitted = now + Duration::from_secs(50);
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                admitted,
                usize::MAX.into(),
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            fixture.reconciliation.pending.as_ref().unwrap().started,
            admitted
        );
        assert!(
            !fixture
                .reconciliation
                .batch_timed_out(admitted + Duration::from_secs(4), Duration::from_secs(5))
        );
        assert!(
            fixture
                .reconciliation
                .batch_timed_out(admitted + Duration::from_secs(5), Duration::from_secs(5))
        );
        drop(delivery);
    }
}

fn exit_fixture() -> super::prepare_fixtures::Fixture {
    let mut fixture = fixture(2, 2);
    super::prepare_fixtures::acknowledge_initial(&mut fixture);
    fixture
        .reconciliation
        .change_range(Some(&range(0, 1)), &range(1, 1));
    fixture
}

// 纯退出没有 dirty，仍先接纳退出与候选维护工作区，并计两份退出 manifest 目录。
#[test]
fn exit_only_batches_reserve_workspace_and_both_manifest_directories() {
    let mut measured = exit_fixture();
    assert_eq!(measured.reconciliation.dirty.len(), 0);
    let capacities = workspace_capacities(&mut measured, Case::Full);
    assert_eq!(capacities, [0, 2, 1]);
    let work = workspace_owner_bytes(capacities);
    let delivery = measured
        .reconciliation
        .prepare_at(
            id(),
            &measured.world,
            measured.now,
            usize::MAX.into(),
            cached(Case::Full),
        )
        .unwrap()
        .unwrap();
    let pending = measured.reconciliation.pending.as_ref().unwrap();
    let costs = owner_costs(pending, &delivery, capacities);
    assert_eq!(reservation_parts(pending.reservation), costs);
    assert_eq!(costs[0], 0);
    assert_eq!(costs[2], 0);
    assert_eq!(pending.manifest.required(), &[]);
    assert_eq!(pending.manifest.unmaintained(), &[key(0)]);
    let InitialMessage::Manifest(sent) = &delivery.initial_items().next().unwrap().message else {
        panic!("退出清单");
    };
    assert_ne!(
        pending.manifest.unmaintained().as_ptr(),
        sent.unmaintained().as_ptr()
    );
    for limit in [work - 1, work, costs[5] - 1] {
        let mut fixture = exit_fixture();
        let boundary = fixture.reconciliation.holding_boundary();
        assert!(
            fixture
                .reconciliation
                .prepare_at(
                    id(),
                    &fixture.world,
                    fixture.now,
                    limit.into(),
                    cached(Case::Full)
                )
                .unwrap()
                .is_none()
        );
        assert_eq!(fixture.reconciliation.exits, HashSet::from([key(0)]));
        assert_eq!(fixture.reconciliation.holding_boundary(), boundary);
        assert_eq!(fixture.reconciliation.take_snapshot_checks(), 0);
        assert_eq!(fixture.reconciliation.full_builds, 0);
    }
    let mut fixture = exit_fixture();
    assert!(
        fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                costs[5].into(),
                cached(Case::Full)
            )
            .unwrap()
            .is_some()
    );
}

// 未选成员不占 PlanEntry；只有窗口 W 被接纳后才扫描目标身份，B 拒绝保留全部工作。
#[test]
fn workspace_is_reserved_only_for_the_selected_window() {
    let work = workspace_owner_bytes([1, 1, 0]) + ChunkUpdate::planning_extra_bytes();
    assert!(work < workspace_owner_bytes([8, 8, 0]) + ChunkUpdate::planning_extra_bytes());
    for short in [true, false] {
        let mut fixture = fixture(8, 8);
        let dirty = fixture.reconciliation.dirty.clone();
        let missing = fixture.reconciliation.missing.clone();
        let owners = super::prepare_fixtures::content_owners(&fixture.world);
        let mut scans = 0;
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                super::super::PreparationCapacity {
                    available: work - usize::from(short),
                    total: usize::MAX,
                },
                |_, _| {
                    scans += 1;
                    false
                },
            )
            .unwrap();
        assert!(delivery.is_none());
        assert_eq!(scans, usize::from(!short));
        assert_eq!(fixture.reconciliation.take_snapshot_checks(), scans);
        assert_eq!(fixture.reconciliation.full_builds, 0);
        assert_eq!(fixture.reconciliation.dirty, dirty);
        assert_eq!(fixture.reconciliation.missing, missing);
        assert_eq!(
            super::prepare_fixtures::content_owners(&fixture.world),
            owners
        );
    }
}

fn check_box<T>(values: impl ExactSizeIterator<Item = T>) {
    let count = values.len();
    let mut exact = ExactVec::new(count).unwrap();
    for value in values {
        exact.push(value).unwrap();
    }
    assert_eq!(exact.capacity(), count);
    let pointer = exact.as_ptr();
    let boxed = exact.into_box().unwrap();
    assert_eq!(boxed.len(), count);
    assert_eq!(boxed.as_ptr(), pointer);
}

// 实际计划、冻结、交付与键类型覆盖 0/n 容量，所有 Box 与 Deque 转换都保持已核定容量。
#[test]
fn real_batch_types_obey_the_exact_allocation_contract_at_zero_and_nonzero_counts() {
    for count in [0_usize, 1, 3, 9] {
        check_box((0..count).map(|x| PlanEntry {
            key: key(i64::try_from(x).unwrap()),
            inspected: Inspected::Unchanged,
        }));
        check_box((0..count).map(|x| key(i64::try_from(x).unwrap())));
        let fixture = fixture(1, 1);
        let full = ChunkUpdate::full(snapshot(&fixture.world, key(0)));
        check_box((0..count).map(|_| FrozenTarget::InitialFull(Box::new(full.target().clone()))));
        let mut items = ExactVec::new(count).unwrap();
        for _ in 0..count {
            items
                .push(DeliveryItem::payload(ChunkResult {
                    batch: BatchId::new(id(), NonZeroU64::MIN),
                    update: full.clone(),
                }))
                .unwrap();
        }
        let deque = items.into_deque().unwrap();
        assert_eq!(deque.capacity(), count);
    }
    assert!(super::super::quote::workspace_bytes(usize::MAX, 0, 0).is_err());
    assert!(super::super::quote::workspace_bytes(0, usize::MAX, 0).is_err());
    assert!(super::super::quote::workspace_bytes(0, 0, usize::MAX).is_err());
}
