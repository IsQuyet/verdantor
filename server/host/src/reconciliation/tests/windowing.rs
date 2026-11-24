use std::{collections::HashSet, num::NonZeroU64, time::Duration};

use net::BatchChange;
use space::{ChunkKey, RegionId, VoxelBox};
use voxel::Lookup;
use world::InterestId;

use super::super::{PreparationCapacity, PreparationOutcome};
use super::prepare_fixtures::{
    Case, acknowledge_initial, cached, case_costs, content_owners, edit, fixture, fixture_costs,
    id, indivisible_fixture, key, owner_costs, range, reservation_parts,
};
use crate::{DisconnectReason, session::InitialMessage};

// Full、Patch 和 Cache 使用同一批准距离序列，manifest 的规范键序和冻结目标索引独立保持。
#[test]
fn full_patch_and_cache_members_share_the_frozen_distance_sequence() {
    let mut fixture = fixture(4, 2);
    acknowledge_initial(&mut fixture);
    edit(&mut fixture.world, key(0), 200);
    fixture.reconciliation.changes(HashSet::from([key(0)]));
    fixture
        .reconciliation
        .change_range(Some(&range(0, 1)), &range(0, 3));
    let approval = net::InterestApproval::from_request(
        id(),
        net::InterestRequest::new(
            net::InterestVersion::new(NonZeroU64::new(2).unwrap()),
            key(3),
            3,
            0,
            0,
            0,
            net::InterestCapacity::new(128, 128, 128),
        ),
        3,
        0,
    )
    .unwrap();
    let PreparationOutcome::Admitted(delivery) = fixture
        .reconciliation
        .prepare(
            approval,
            &fixture.world,
            usize::MAX.into(),
            Duration::from_secs(5),
            &mut || fixture.now,
            |key, _| key == self::key(2),
        )
        .unwrap()
    else {
        panic!("混合编码冻结批次");
    };
    let pending = fixture.reconciliation.pending.as_ref().unwrap();
    assert_eq!(pending.manifest.approval(), approval);
    assert_eq!(pending.manifest.required(), &[key(0), key(2), key(3)]);
    let messages = delivery
        .initial_items()
        .map(|item| &item.message)
        .collect::<Vec<_>>();
    assert!(matches!(messages[0], InitialMessage::Manifest(_)));
    assert!(
        matches!(messages[1], InitialMessage::Payload(result) if result.update.key() == key(3) && result.update.base().is_none())
    );
    assert!(matches!(messages[2], InitialMessage::Cached(target) if target.key() == key(2)));
    assert!(
        matches!(messages[3], InitialMessage::Payload(result) if result.update.key() == key(0) && result.update.base().is_some())
    );
}

// 新成员按有限窗口逐批进入 M，未选驻留成员和未驻留成员的责任分别保留。
#[test]
fn new_members_fill_in_bounded_windows_without_losing_unselected_work() {
    let single = fixture_costs(&mut fixture(1, 1), Case::Full)[5];
    let limit = single + 20 * size_of::<ChunkKey>();
    let mut fixture = fixture(8, 10);
    let mut adopted = HashSet::new();
    for _ in 0..8 {
        let previous = fixture.reconciliation.holding_boundary();
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                PreparationCapacity {
                    available: limit,
                    total: limit,
                },
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        assert_eq!(pending.manifest.required().len(), 1);
        let selected = pending.manifest.required()[0];
        let batch = pending.manifest.id();
        assert!(!adopted.contains(&selected));
        assert!(selected.coords()[0] < 8);
        let capacities = [1, adopted.len() + 1, 0];
        let costs = owner_costs(pending, &delivery, capacities);
        assert_eq!(reservation_parts(pending.reservation), costs);
        assert!(costs[5] <= limit);
        assert_eq!(fixture.reconciliation.holding_boundary(), previous);
        assert_eq!(
            fixture.reconciliation.take_snapshot_checks(),
            1 + 2 * usize::from(adopted.is_empty())
        );
        adopted.insert(selected);
        let remaining = (0..8)
            .map(key)
            .filter(|key| !adopted.contains(key))
            .collect();
        assert_eq!(fixture.reconciliation.dirty, remaining);
        assert!(fixture.reconciliation.missing.contains(&key(8)));
        assert!(fixture.reconciliation.missing.contains(&key(9)));
        drop(delivery);
        fixture
            .reconciliation
            .acknowledge_at(batch, false, &[], 16, fixture.now)
            .unwrap();
        assert_eq!(fixture.reconciliation.missing.len(), 10 - adopted.len());
    }
    assert_eq!(adopted.len(), 8);
    assert!(fixture.reconciliation.dirty.is_empty());
    assert_eq!(
        fixture.reconciliation.missing,
        HashSet::from([key(8), key(9)])
    );
    let bounds = VoxelBox::new(key(0).origin(), RegionId::from(key(9)).max_inclusive()).unwrap();
    fixture
        .world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            world::InterestOrder::RangeMidpoint,
        )
        .unwrap();
    for job in fixture.world.load_requests(2).unwrap() {
        fixture.world.complete(job.run(&mut ())).unwrap();
    }
    fixture
        .reconciliation
        .changes(HashSet::from([key(8), key(9)]));
    let delivery = fixture
        .reconciliation
        .prepare_at(
            id(),
            &fixture.world,
            fixture.now,
            PreparationCapacity {
                available: limit,
                total: limit,
            },
            cached(Case::Full),
        )
        .unwrap()
        .unwrap();
    let pending = fixture.reconciliation.pending.as_ref().unwrap();
    assert_eq!(pending.manifest.required().len(), 1);
    assert!(matches!(pending.manifest.required()[0].coords()[0], 8 | 9));
    assert_eq!(fixture.reconciliation.dirty.len(), 1);
    assert!(delivery.owned_bytes() > 0);
}

// 有限稳定需求的总填充时间可以超过批次时长，每批均有独立起点并最终收敛到完整 H/M。
#[test]
fn finite_window_fill_converges_even_when_total_loading_exceeds_batch_age() {
    let single = fixture_costs(&mut fixture(1, 1), Case::Full)[5];
    let limit = single + 16 * size_of::<ChunkKey>();
    let mut fixture = fixture(8, 8);
    for step in 0..8 {
        let at = fixture.now + Duration::from_secs(step);
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                at,
                PreparationCapacity {
                    available: limit,
                    total: limit,
                },
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        assert_eq!(pending.started, at);
        assert_eq!(pending.manifest.required().len(), 1);
        let batch = pending.manifest.id();
        drop(delivery);
        fixture
            .reconciliation
            .acknowledge_at(batch, false, &[], 16, at + Duration::from_millis(500))
            .unwrap();
    }
    let confirmed = fixture.reconciliation.confirmed.as_ref().unwrap();
    assert_eq!(confirmed.maintained.len(), 8);
    assert_eq!(confirmed.at, fixture.world.published_at());
    assert_eq!(fixture.reconciliation.held_len(), 8);
    assert!(fixture.reconciliation.missing.is_empty());
    assert!(fixture.reconciliation.dirty.is_empty());
    for entry in fixture.reconciliation.holding_entries().unwrap() {
        let Lookup::Known(snapshot) = fixture.world.snapshot_ref(entry.key) else {
            panic!("完整驻留目标");
        };
        assert_eq!(entry.revision, snapshot.revision_id());
        assert_eq!(entry.observed, confirmed.at);
    }
}

// 材化使用 B 接纳后的单一起点，到界后丢弃未发布对象，原确认和工作责任保持完整。
#[test]
fn construction_time_is_charged_to_the_admitted_batch_before_publication() {
    let max_age = Duration::from_secs(5);
    for boundary in 0..3 {
        let mut fixture = fixture(1, 1);
        let dirty = fixture.reconciliation.dirty.clone();
        let owners = content_owners(&fixture.world);
        let started = fixture.now + max_age * 10;
        let elapsed = match boundary {
            0 => max_age.checked_sub(Duration::from_nanos(1)).unwrap(),
            1 => max_age,
            _ => max_age + Duration::from_nanos(1),
        };
        let mut samples = 0;
        let mut clock = || {
            samples += 1;
            if samples == 1 {
                started
            } else {
                started + elapsed
            }
        };
        let result = fixture.reconciliation.prepare(
            crate::tests::support::approval(id()),
            &fixture.world,
            usize::MAX.into(),
            max_age,
            &mut clock,
            cached(Case::Full),
        );
        assert_eq!(samples, 2);
        if boundary == 0 {
            assert!(matches!(result, Ok(PreparationOutcome::Admitted(_))));
            assert_eq!(
                fixture.reconciliation.pending.as_ref().unwrap().started,
                started
            );
        } else {
            assert!(matches!(result, Err(DisconnectReason::TimedOut)));
            assert!(fixture.reconciliation.pending.is_none());
            assert!(fixture.reconciliation.confirmed.is_none());
            assert_eq!(fixture.reconciliation.dirty, dirty);
            assert_eq!(content_owners(&fixture.world), owners);
        }
    }
}

// NotReady 和 W 不足各有明确结果，二者都在批次接纳前保持无时钟和无重载荷。
#[test]
fn readiness_and_workspace_waiting_do_not_sample_a_batch_start() {
    for not_ready in [false, true] {
        let mut fixture = fixture(1, 2);
        if not_ready {
            fixture
                .reconciliation
                .change_range(Some(&range(0, 1)), &range(1, 1));
        }
        let mut samples = 0;
        let mut clock = || {
            samples += 1;
            fixture.now
        };
        let result = fixture.reconciliation.prepare(
            crate::tests::support::approval(id()),
            &fixture.world,
            PreparationCapacity {
                available: 0,
                total: 1_000_000,
            },
            Duration::from_secs(5),
            &mut clock,
            |_, _| panic!("资格或 W 等待前没有内容指纹"),
        );
        if not_ready {
            assert!(matches!(result, Ok(PreparationOutcome::NotReady)));
        } else {
            assert!(matches!(result, Ok(PreparationOutcome::Waiting { needed }) if needed > 0));
        }
        assert_eq!(samples, 0);
        assert_eq!(fixture.reconciliation.full_builds, 0);
        assert!(fixture.reconciliation.pending.is_none());
        let bounds =
            VoxelBox::new(key(0).origin(), RegionId::from(key(1)).max_inclusive()).unwrap();
        fixture
            .world
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                world::InterestOrder::RangeMidpoint,
            )
            .unwrap();
        for job in fixture.world.load_requests(2).unwrap() {
            fixture.world.complete(job.run(&mut ())).unwrap();
        }
        fixture.reconciliation.changes(HashSet::from([key(1)]));
        let later = fixture.now + Duration::from_secs(50);
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                later,
                usize::MAX.into(),
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            fixture.reconciliation.pending.as_ref().unwrap().started,
            later
        );
        assert!(
            !fixture
                .reconciliation
                .batch_timed_out(later + Duration::from_secs(4), Duration::from_secs(5))
        );
        drop(delivery);
    }
}

// 已采用成员的必要变化共享一个切点；额度只够不可拆部分时，新成员继续等待。
#[test]
fn maintained_changes_remain_atomic_while_new_members_wait() {
    let exact = case_costs(Case::Patch)[5];
    for short in [true, false] {
        let mut fixture = fixture(3, 2);
        acknowledge_initial(&mut fixture);
        for x in 0..2 {
            edit(&mut fixture.world, key(x), 200);
        }
        fixture
            .reconciliation
            .changes(HashSet::from([key(0), key(1)]));
        fixture
            .reconciliation
            .change_range(Some(&range(0, 1)), &range(0, 2));
        let boundary = fixture.reconciliation.holding_boundary();
        let dirty = fixture.reconciliation.dirty.clone();
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                PreparationCapacity {
                    available: exact - usize::from(short),
                    total: exact,
                },
                cached(Case::Patch),
            )
            .unwrap();
        assert_eq!(fixture.reconciliation.holding_boundary(), boundary);
        if short {
            assert!(delivery.is_none());
            assert_eq!(fixture.reconciliation.full_builds, 0);
            assert_eq!(fixture.reconciliation.dirty, dirty);
            continue;
        }
        let delivery = delivery.unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        assert_eq!(pending.manifest.required(), &[key(0), key(1)]);
        assert_eq!(
            pending.manifest.change().target(),
            fixture.world.published_at()
        );
        assert_eq!(fixture.reconciliation.dirty, HashSet::from([key(2)]));
        let batch = pending.manifest.id();
        drop(delivery);
        fixture
            .reconciliation
            .acknowledge_at(batch, false, &[], 16, fixture.now)
            .unwrap();
        let refill = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                PreparationCapacity {
                    available: exact,
                    total: exact,
                },
                cached(Case::Full),
            )
            .unwrap()
            .unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        assert_eq!(pending.manifest.required(), &[key(2)]);
        assert!(
            matches!(pending.manifest.change(), BatchChange::Range { base, target } if base == target)
        );
        assert!(refill.owned_bytes() > 0);
    }
}

// 单目标或原 M 的不可拆变化超出总 L 时立即终结，临时空闲不足由既有边界测试验证。
#[test]
fn permanently_oversized_indivisible_targets_fail_before_full_construction() {
    for case in [Case::Full, Case::Patch, Case::Cache] {
        let exact = fixture_costs(&mut indivisible_fixture(case), case)[5];
        let mut fixture = indivisible_fixture(case);
        let dirty = fixture.reconciliation.dirty.clone();
        let missing = fixture.reconciliation.missing.clone();
        let boundary = fixture.reconciliation.holding_boundary();
        let owners = content_owners(&fixture.world);
        let result = fixture.reconciliation.prepare_at(
            id(),
            &fixture.world,
            fixture.now,
            PreparationCapacity {
                available: exact - 1,
                total: exact - 1,
            },
            cached(case),
        );
        assert!(matches!(result, Err(DisconnectReason::Capacity)));
        assert!(fixture.reconciliation.pending.is_none());
        assert_eq!(fixture.reconciliation.full_builds, 0);
        assert_eq!(fixture.reconciliation.dirty, dirty);
        assert_eq!(fixture.reconciliation.missing, missing);
        assert_eq!(fixture.reconciliation.holding_boundary(), boundary);
        assert_eq!(content_owners(&fixture.world), owners);
    }
}
