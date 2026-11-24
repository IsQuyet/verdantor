use std::time::Duration;

use super::super::pending::FrozenTarget;
use super::prepare_fixtures::{Case, cached, case_fixture, content_owners, id};
use crate::DisconnectReason;

// Full 初发的冻结端只保留描述符，初发 owner 释放后仍可按原目标采用且拒绝 MissingBase。
#[test]
fn initial_full_retains_only_descriptors_until_acknowledgement() {
    let mut fixture = case_fixture(Case::Full);
    let owners = content_owners(&fixture.world);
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
    assert!(
        pending
            .targets
            .iter()
            .all(|target| matches!(target, FrozenTarget::InitialFull(_)))
    );
    assert_eq!(pending.reservation.repair, 0);
    let batch = pending.manifest.id();
    let target = pending.targets[0].target();
    let (key, revision) = (target.key(), target.revision());
    let bytes = pending.reservation.total;
    let descriptors = pending
        .targets
        .iter()
        .map(|target| match target {
            FrozenTarget::InitialFull(target) => target.memory_usage().total_bytes(),
            FrozenTarget::Repairable(_) => unreachable!(),
        })
        .sum::<usize>();
    assert_eq!(pending.reservation.frozen, descriptors);
    assert_eq!(content_owners(&fixture.world), owners + 4);
    drop(delivery);
    assert_eq!(content_owners(&fixture.world), owners + 2);
    assert_eq!(fixture.reconciliation.payload_bytes(), bytes);
    assert!(matches!(
        fixture.reconciliation.request_repair(
            batch,
            key,
            revision,
            Duration::from_secs(5),
            &mut || fixture.now
        ),
        Err(DisconnectReason::InvalidRequest)
    ));
    fixture
        .reconciliation
        .acknowledge_at(batch, false, &[], 16, fixture.now)
        .unwrap();
    let held = fixture
        .reconciliation
        .holding_entries()
        .unwrap()
        .find(|entry| entry.key == key)
        .unwrap();
    assert_eq!(held.revision, revision);
    assert_eq!(fixture.reconciliation.payload_bytes(), 0);
    assert_eq!(content_owners(&fixture.world), owners);
}

// Patch/Cache 的修复资格继续独占同目标 Full，释放初发 owner 也保留这份必要载荷。
#[test]
fn repairable_initial_sources_keep_the_frozen_full_owner() {
    for case in [Case::Patch, Case::Cache] {
        let mut fixture = case_fixture(case);
        let owners = content_owners(&fixture.world);
        let delivery = fixture
            .reconciliation
            .prepare_at(
                id(),
                &fixture.world,
                fixture.now,
                usize::MAX.into(),
                cached(case),
            )
            .unwrap()
            .unwrap();
        let pending = fixture.reconciliation.pending.as_ref().unwrap();
        assert!(
            pending
                .targets
                .iter()
                .all(|target| matches!(target, FrozenTarget::Repairable(_)))
        );
        assert!(pending.reservation.repair > 0);
        drop(delivery);
        assert_eq!(content_owners(&fixture.world), owners + 2);
    }
}
