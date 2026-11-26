use std::{
    collections::HashSet,
    time::{Duration, Instant},
};

use imbl::HashSet as PersistentSet;
use net::{BatchChange, BatchManifest, HoldingBoundary, HoldingEntry};
use voxel::Lookup;
use world_state::{ChunkBase, ChunkRevisionId, ChunkUpdateKind, CommitPoint, CommitSeq};

use super::super::holdings::HeldQualification;
use super::state_fixtures::{confirmed, entries, key, pending, range, residency, state};

// ClaimOnly 即使版本和零变化历史吻合，也必须通过 Full 采用才取得基底资格。
#[test]
fn claim_only_maintained_entry_requires_full_even_without_brick_changes() {
    let now = Instant::now();
    let residency = residency(0);
    let mut reconciliation = confirmed(0, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let uploaded = entries(&reconciliation);
    reconciliation.discard(&[key(0)]);
    reconciliation
        .replace_holdings(boundary, &uploaded, 1)
        .unwrap();
    assert_eq!(
        reconciliation.held[&key(0)].qualification,
        HeldQualification::ClaimOnly
    );
    assert_eq!(reconciliation.effective_base(key(0)), None);
    assert!(reconciliation.missing.contains(&key(0)));
    assert!(reconciliation.dirty.contains(&key(0)));
    let Lookup::Known(snapshot) = residency.snapshot(key(0)) else {
        panic!("已驻留测试区域");
    };
    assert_eq!(snapshot.revision_id(), uploaded[0].revision);
    assert_eq!(snapshot.brick_changes().since(boundary.at().seq()), [0; 3]);
    let (manifest, updates) = reconciliation
        .prepare_parts(boundary.batch().subscription(), &residency, now, |_, _| {
            false
        })
        .unwrap()
        .unwrap();
    assert_eq!(manifest.required(), &[key(0)]);
    assert_eq!(updates.len(), 1);
    let update = &updates[0];
    assert_eq!(update.kind(), ChunkUpdateKind::Full);
    assert_eq!(update.base(), None);
    assert!(reconciliation.missing.contains(&key(0)));
    reconciliation
        .acknowledge_at(manifest.id(), false, &[], 1, now)
        .unwrap();
    assert_eq!(
        reconciliation.held[&key(0)].qualification,
        HeldQualification::Acknowledged
    );
    assert!(reconciliation.effective_base(key(0)).is_some());
    assert!(reconciliation.missing.is_empty());
}

// 未维护缓存可携带原观察槽；重入时未知声明仍需 Full，不能借其 revision 生成 Patch。
#[test]
fn claim_only_cached_entry_reenters_with_full_and_preserves_uploaded_observation() {
    let now = Instant::now();
    let residency = residency(1);
    let mut reconciliation = confirmed(0, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let Lookup::Known(snapshot) = residency.snapshot(key(1)) else {
        panic!("已驻留测试区域");
    };
    let mut uploaded = entries(&reconciliation);
    let cached = HoldingEntry {
        key: key(1),
        revision: snapshot.revision_id(),
        observed: boundary.at(),
    };
    uploaded.push(cached);
    reconciliation
        .replace_holdings(boundary, &uploaded, 2)
        .unwrap();
    assert_eq!(
        reconciliation.held[&key(1)].cached_observed,
        cached.observed
    );
    assert_eq!(entries(&reconciliation), uploaded);
    assert_eq!(reconciliation.effective_base(key(1)), None);
    reconciliation.change_range(Some(&range(0)), &range(1));
    let (manifest, updates) = reconciliation
        .prepare_parts(boundary.batch().subscription(), &residency, now, |_, _| {
            false
        })
        .unwrap()
        .unwrap();
    assert_eq!(manifest.required(), &[key(1)]);
    assert_eq!(updates.len(), 1);
    let update = &updates[0];
    assert_eq!(update.kind(), ChunkUpdateKind::Full);
    assert_eq!(update.base(), None);
}

// 空 Delta 只推进 M 的观察事实，保留 ClaimOnly 资格与补全工作，持续缺失保持无加载总钟。
#[test]
fn empty_delta_preserves_claim_only_and_missing_work_without_a_loading_deadline() {
    let now = Instant::now();
    let wait = Duration::from_secs(5);
    let mut reconciliation = confirmed(0, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let uploaded = entries(&reconciliation);
    reconciliation.discard(&[key(0)]);
    reconciliation
        .replace_holdings(boundary, &uploaded, 1)
        .unwrap();
    let later = CommitPoint::new(boundary.at().run(), CommitSeq::new(1));
    let mut advance = pending(2, &[], now + wait / 2);
    let batch = advance.manifest.id();
    advance.manifest = BatchManifest::new(
        batch,
        BatchChange::Delta {
            base: boundary.at(),
            target: later,
        },
        crate::tests::support::approval((batch).subscription()),
        Vec::new(),
    )
    .unwrap();
    advance.maintained = vec![key(0)].into_boxed_slice();
    reconciliation.pending = Some(advance);
    reconciliation
        .acknowledge_at(batch, false, &[], 1, now + wait / 2)
        .unwrap();
    assert_eq!(
        reconciliation.held[&key(0)].qualification,
        HeldQualification::ClaimOnly
    );
    assert_eq!(reconciliation.effective_base(key(0)), None);
    assert_eq!(entries(&reconciliation)[0].observed, later);
    assert_eq!(reconciliation.held[&key(0)].cached_observed, boundary.at());
    assert!(reconciliation.dirty.contains(&key(0)));
    assert!(reconciliation.missing.contains(&key(0)));
    assert!(
        reconciliation
            .timed_out_batch(now + wait * 10, wait)
            .is_none()
    );
    let uploaded = entries(&reconciliation);
    reconciliation
        .replace_holdings(HoldingBoundary::new(batch, later), &uploaded, 1)
        .unwrap();
    assert_eq!(reconciliation.effective_base(key(0)), None);
    assert!(
        reconciliation
            .timed_out_batch(now + wait * 10, wait)
            .is_none()
    );
}

// 精确凭据比较采用有效观察点，活跃项的陈旧缓存槽不会使已确认资格丢失。
#[test]
fn exact_acknowledged_entries_keep_qualification_at_effective_observation() {
    let now = Instant::now();
    let mut reconciliation = confirmed(1, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let at = CommitPoint::new(boundary.at().run(), CommitSeq::new(2));
    reconciliation.confirmed.as_mut().unwrap().at = at;
    reconciliation
        .confirmed
        .as_mut()
        .unwrap()
        .maintained
        .remove(&key(1));
    let uploaded = entries(&reconciliation);
    assert_eq!(uploaded[0].observed, at);
    assert_eq!(uploaded[1].observed, boundary.at());
    assert_eq!(reconciliation.held[&key(0)].cached_observed, boundary.at());
    let boundary = HoldingBoundary::new(boundary.batch(), at);
    reconciliation
        .replace_holdings(boundary, &uploaded, 2)
        .unwrap();
    for entry in uploaded {
        assert_eq!(
            reconciliation.held[&entry.key].qualification,
            HeldQualification::Acknowledged
        );
        assert_eq!(
            reconciliation.effective_base(entry.key),
            Some(ChunkBase {
                observed: entry.observed,
                revision: entry.revision,
            })
        );
    }
}

// 改变版本、缓存观察点及新增键均只留下声明资格，精确凭据也不会自发授信旧声明。
#[test]
fn changed_or_unknown_holdings_remain_claim_only_across_replacement() {
    let now = Instant::now();
    let mut reconciliation = confirmed(2, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let at = CommitPoint::new(boundary.at().run(), CommitSeq::new(3));
    let confirmed = reconciliation.confirmed.as_mut().unwrap();
    confirmed.at = at;
    confirmed.maintained.remove(&key(1));
    confirmed.maintained.remove(&key(2));
    let mut uploaded = entries(&reconciliation);
    uploaded[0].revision = ChunkRevisionId::from_hash(blake3::hash(b"unknown-revision"));
    uploaded[1].observed = CommitPoint::new(at.run(), CommitSeq::new(1));
    uploaded[2].key = key(3);
    let boundary = HoldingBoundary::new(boundary.batch(), at);
    for _ in 0..2 {
        reconciliation
            .replace_holdings(boundary, &uploaded, 3)
            .unwrap();
        for entry in &uploaded {
            assert_eq!(
                reconciliation.held[&entry.key].qualification,
                HeldQualification::ClaimOnly
            );
            assert_eq!(reconciliation.effective_base(entry.key), None);
        }
        assert_eq!(entries(&reconciliation), uploaded);
    }
    assert!(!reconciliation.held.contains_key(&key(2)));
    assert_eq!(
        reconciliation.missing,
        HashSet::from([key(0), key(1), key(2)])
    );
    assert_eq!(reconciliation.dirty, reconciliation.missing);
}

// 替换只发布 H 和派生检查，保持 M 根、批次与切点及已有阻塞和退出责任。
#[test]
fn replacing_holdings_preserves_confirmed_boundary_membership_and_existing_work() {
    let now = Instant::now();
    let wait = Duration::from_secs(5);
    let mut reconciliation = confirmed(2, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    reconciliation.change_range(Some(&range(2)), &range(1));
    reconciliation.discard(&[key(1)]);
    reconciliation.blocked.insert(key(0));
    reconciliation.dirty.insert(key(0));
    let previous = state(&reconciliation);
    let uploaded = entries(&reconciliation);
    reconciliation
        .replace_holdings(boundary, &uploaded, 3)
        .unwrap();
    assert_eq!(reconciliation.holding_boundary(), previous.boundary);
    let maintained = &reconciliation.confirmed.as_ref().unwrap().maintained;
    assert!(maintained.ptr_eq(previous.maintained.as_ref().unwrap()));
    assert!(reconciliation.pending.is_none());
    assert_eq!(
        reconciliation.desired,
        previous.work[0]
            .iter()
            .copied()
            .collect::<PersistentSet<_>>()
    );
    assert_eq!(reconciliation.dirty, previous.work[1]);
    assert_eq!(reconciliation.missing, previous.work[2]);
    assert_eq!(reconciliation.blocked, previous.work[3]);
    assert_eq!(reconciliation.exits, previous.work[4]);
    assert!(reconciliation.timed_out_batch(now + wait, wait).is_none());
}

// 空 H 替换保留维护责任，遗漏的仍需成员重新进入检查并发送完整载荷。
#[test]
fn empty_replacement_keeps_maintenance_and_schedules_full_for_every_missing_member() {
    let now = Instant::now();
    let residency = residency(1);
    let mut reconciliation = confirmed(1, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let maintained = reconciliation
        .confirmed
        .as_ref()
        .unwrap()
        .maintained
        .clone();
    reconciliation.replace_holdings(boundary, &[], 0).unwrap();
    assert!(reconciliation.held.is_empty());
    assert_eq!(reconciliation.holding_boundary(), Some(boundary));
    assert!(
        reconciliation
            .confirmed
            .as_ref()
            .unwrap()
            .maintained
            .ptr_eq(&maintained)
    );
    assert_eq!(reconciliation.missing, HashSet::from([key(0), key(1)]));
    assert_eq!(reconciliation.dirty, reconciliation.missing);
    let (manifest, updates) = reconciliation
        .prepare_parts(boundary.batch().subscription(), &residency, now, |_, _| {
            false
        })
        .unwrap()
        .unwrap();
    assert_eq!(manifest.required(), &[key(0), key(1)]);
    assert!(
        updates
            .iter()
            .all(|update| update.kind() == ChunkUpdateKind::Full)
    );
}

// 正常精确缓存重入仍采用 Patch，Installed 保持已确认资格并消除缺失责任。
#[test]
fn acknowledged_cache_reentry_keeps_patch_and_installed_qualification() {
    let now = Instant::now();
    let residency = residency(0);
    let mut reconciliation = confirmed(0, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    reconciliation
        .confirmed
        .as_mut()
        .unwrap()
        .maintained
        .remove(&key(0));
    reconciliation.dirty.insert(key(0));
    reconciliation.refresh_missing(key(0));
    let (manifest, updates) = reconciliation
        .prepare_parts(boundary.batch().subscription(), &residency, now, |_, _| {
            false
        })
        .unwrap()
        .unwrap();
    assert_eq!(updates.len(), 1);
    let update = &updates[0];
    assert_eq!(update.kind(), ChunkUpdateKind::Patch);
    reconciliation
        .acknowledge_at(manifest.id(), false, &[], 1, now)
        .unwrap();
    assert_eq!(
        reconciliation.held[&key(0)].qualification,
        HeldQualification::Acknowledged
    );
    assert!(reconciliation.effective_base(key(0)).is_some());
    assert!(reconciliation.missing.is_empty());
}
