use std::{collections::HashSet, num::NonZeroU64, time::Instant};

use net::{BatchId, HoldingBoundary, SubscriptionId};
use space::ChunkKey;
use world_state::{ChunkRevisionId, CommitPoint, CommitSeq, RunEpoch, WorldId, WorldRun};

use super::super::{
    holdings::{Held, HoldingEntries, HoldingReplacement, HoldingRetirement, holding_audit_bytes},
    state::Reconciliation,
};
use super::state_fixtures::{confirmed, demanded, entries, key, pending, range, state};
use crate::DisconnectReason;

// 多帧候选构造不会提前发布任何 H 或工作，安装才交换且旧集合按预算退休。
#[test]
fn staged_replacement_advances_under_budget_and_installs_atomically() {
    let now = Instant::now();
    let mut reconciliation = confirmed(2, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let mut uploaded = entries(&reconciliation);
    uploaded[1].revision = ChunkRevisionId::from_hash(blake3::hash(b"untrusted"));
    let previous = state(&reconciliation);
    let mut replacement = reconciliation.begin_holdings(boundary, 3).unwrap();
    assert!(replacement.original.ptr_eq(&reconciliation.held));
    assert!(
        replacement
            .maintained
            .ptr_eq(&reconciliation.confirmed.as_ref().unwrap().maintained)
    );
    for entry in uploaded {
        replacement.push(entry).unwrap();
    }
    assert_eq!(state(&reconciliation), previous);
    assert!(
        !reconciliation
            .advance_holdings(&mut replacement, 0)
            .unwrap()
    );
    assert_eq!(replacement.desired.len(), 3);
    assert!(
        !reconciliation
            .advance_holdings(&mut replacement, 1)
            .unwrap()
    );
    assert_eq!(replacement.desired.len(), 2);
    assert!(
        !reconciliation
            .advance_holdings(&mut replacement, 1)
            .unwrap()
    );
    assert_eq!(replacement.desired.len(), 1);
    assert!(
        reconciliation
            .advance_holdings(&mut replacement, 1)
            .unwrap()
    );
    assert_eq!(state(&reconciliation), previous);
    assert!(matches!(
        replacement.push(entries(&reconciliation)[0]),
        Err(DisconnectReason::InvalidRequest)
    ));
    let mut retirement = reconciliation.install_holdings(replacement).unwrap();
    assert_eq!(reconciliation.holding_boundary(), Some(boundary));
    assert_eq!(reconciliation.missing, HashSet::from([key(1)]));
    assert_eq!(reconciliation.dirty, reconciliation.missing);
    assert_eq!(reconciliation.effective_base(key(1)), None);
    assert!(!retirement.advance(0));
    assert!(!retirement.advance(1));
    assert!(retirement.advance(32));
    assert!(retirement.advance(0));
}

// 冻结后的需求或检查变化会使候选失效，同边界也无法覆盖新工作。
#[test]
fn stale_staging_cannot_overwrite_work_added_after_freezing() {
    let now = Instant::now();
    let mut reconciliation = confirmed(1, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let mut replacement = reconciliation.begin_holdings(boundary, 2).unwrap();
    for entry in entries(&reconciliation) {
        replacement.push(entry).unwrap();
    }
    reconciliation
        .advance_holdings(&mut replacement, usize::MAX)
        .unwrap();
    reconciliation.changes(HashSet::from([key(0)]));
    let previous = state(&reconciliation);
    assert!(matches!(
        reconciliation.advance_holdings(&mut replacement, 1),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert!(matches!(
        reconciliation.install_holdings(replacement),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert_eq!(state(&reconciliation), previous);
}

// 未就绪的候选不发布半份派生工作，取消同样逐项回收且保持旧权威状态。
#[test]
fn incomplete_and_cancelled_staging_preserve_authoritative_state() {
    let now = Instant::now();
    let mut reconciliation = confirmed(1, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let previous = state(&reconciliation);
    let replacement = reconciliation.begin_holdings(boundary, 2).unwrap();
    assert!(matches!(
        reconciliation.install_holdings(replacement),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert_eq!(state(&reconciliation), previous);
    let mut replacement = reconciliation.begin_holdings(boundary, 2).unwrap();
    for entry in entries(&reconciliation) {
        replacement.push(entry).unwrap();
    }
    reconciliation
        .advance_holdings(&mut replacement, 1)
        .unwrap();
    assert!(!replacement.retire_step(0));
    assert!(!replacement.retire_step(1));
    assert!(replacement.retire_step(32));
    assert!(matches!(
        reconciliation.advance_holdings(&mut replacement, 1),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert_eq!(state(&reconciliation), previous);
}

// 无确认边界不开放持有账替换，H、M、切点、批次与工作均保持原状。
#[test]
fn replacement_requires_an_existing_confirmed_boundary() {
    let now = Instant::now();
    let mut reconciliation = demanded(0);
    let first = pending(1, &[], now);
    let boundary = HoldingBoundary::new(first.manifest.id(), first.manifest.change().target());
    let previous = state(&reconciliation);
    assert!(reconciliation.holding_boundary().is_none());
    assert!(reconciliation.holding_entries().is_none());
    assert!(matches!(
        reconciliation.replace_holdings(boundary, &[], 1),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert_eq!(state(&reconciliation), previous);
}

// 边界逐字段严格匹配且必须无在途批次，拒绝时不消费任何权威事实或本地工作。
#[test]
fn mismatched_boundaries_and_pending_batch_reject_replacement_atomically() {
    let now = Instant::now();
    let mut reconciliation = confirmed(0, now);
    let boundary = reconciliation.holding_boundary().unwrap();
    let uploaded = entries(&reconciliation);
    let subscription = boundary.batch().subscription();
    let different_subscription =
        SubscriptionId::new(subscription.session(), NonZeroU64::new(2).unwrap());
    let another_run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(99)),
        epoch: RunEpoch::FIRST,
    };
    for boundary in [
        HoldingBoundary::new(
            BatchId::new(subscription, NonZeroU64::new(2).unwrap()),
            boundary.at(),
        ),
        HoldingBoundary::new(
            BatchId::new(different_subscription, NonZeroU64::MIN),
            boundary.at(),
        ),
        HoldingBoundary::new(
            boundary.batch(),
            CommitPoint::new(boundary.at().run(), CommitSeq::new(1)),
        ),
        HoldingBoundary::new(boundary.batch(), CommitPoint::baseline(another_run)),
    ] {
        let previous = state(&reconciliation);
        assert!(matches!(
            reconciliation.replace_holdings(boundary, &uploaded, 1),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(state(&reconciliation), previous);
    }
    reconciliation.pending = Some(pending(2, &[key(0)], now));
    let previous = state(&reconciliation);
    assert!(matches!(
        reconciliation.replace_holdings(boundary, &uploaded, 1),
        Err(DisconnectReason::InvalidRequest)
    ));
    assert_eq!(state(&reconciliation), previous);
}

// 数量、严格键序、运行与观察约束全部校验后才发布，拒绝不留下部分新 H。
#[test]
fn malformed_entries_and_capacity_reject_replacement_atomically() {
    let now = Instant::now();
    let mut reconciliation = confirmed(1, now);
    let at = reconciliation.holding_boundary().unwrap().at();
    reconciliation.confirmed.as_mut().unwrap().at = CommitPoint::new(at.run(), CommitSeq::new(2));
    let boundary = reconciliation.holding_boundary().unwrap();
    reconciliation.dirty.insert(key(0));
    reconciliation.blocked.insert(key(0));
    let uploaded = entries(&reconciliation);
    let mut old_observed = uploaded.clone();
    old_observed[1].observed = at;
    let mut future = uploaded.clone();
    future[1].observed = CommitPoint::new(at.run(), CommitSeq::new(3));
    let mut different_run = uploaded.clone();
    different_run[1].observed = CommitPoint::baseline(WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(100)),
        epoch: RunEpoch::FIRST,
    });
    for entries in [
        vec![uploaded[0], uploaded[0]],
        vec![uploaded[1], uploaded[0]],
        old_observed,
        future,
        different_run,
    ] {
        let previous = state(&reconciliation);
        assert!(matches!(
            reconciliation.replace_holdings(boundary, &entries, 2),
            Err(DisconnectReason::InvalidRequest)
        ));
        assert_eq!(state(&reconciliation), previous);
    }
    let previous = state(&reconciliation);
    assert!(matches!(
        reconciliation.replace_holdings(boundary, &uploaded, 1),
        Err(DisconnectReason::Capacity)
    ));
    assert_eq!(state(&reconciliation), previous);
}

// O(1) 冻结共享 H/M 根；跨线程与后续丢弃、切点和维护变化不影响旧迭代快照。
#[test]
fn owned_holding_snapshot_shares_roots_and_survives_later_mutations() {
    fn assert_send_static<T: Send + 'static>(_: &T) {}

    let now = Instant::now();
    let mut reconciliation = confirmed(127, now);
    let base = reconciliation.holding_boundary().unwrap().at();
    let at = CommitPoint::new(base.run(), CommitSeq::new(2));
    let confirmed = reconciliation.confirmed.as_mut().unwrap();
    confirmed.at = at;
    confirmed.maintained.remove(&key(127));
    let held = reconciliation.held.clone();
    let maintained = reconciliation
        .confirmed
        .as_ref()
        .unwrap()
        .maintained
        .clone();
    assert!(held.ptr_eq(&reconciliation.held));
    assert!(maintained.ptr_eq(&reconciliation.confirmed.as_ref().unwrap().maintained));
    let expected = entries(&reconciliation);
    assert_eq!(expected[0].observed, at);
    assert_eq!(expected[127].observed, base);
    let snapshot = reconciliation.holding_entries().unwrap();
    assert_send_static(&snapshot);
    assert_eq!(snapshot.len(), 128);
    assert!(held.ptr_eq(&reconciliation.held));
    reconciliation.discard(&[key(0), key(127)]);
    let confirmed = reconciliation.confirmed.as_mut().unwrap();
    confirmed.at = CommitPoint::new(base.run(), CommitSeq::new(4));
    confirmed.maintained.remove(&key(1));
    drop(reconciliation);
    let actual = std::thread::spawn(move || {
        let mut actual: Vec<_> = snapshot.collect();
        actual.sort_unstable_by_key(|entry| (entry.key.space().0, entry.key.coords()));
        actual
    })
    .join()
    .unwrap();
    assert_eq!(actual, expected);
}

// 快照取消时也按预算回收 H/M，旧 owner 已释放时不会将整棵根留给一次 drop。
#[test]
fn frozen_holding_snapshot_retires_both_owned_roots_under_budget() {
    let now = Instant::now();
    let reconciliation = confirmed(2, now);
    let mut snapshot = reconciliation.holding_entries().unwrap();
    drop(reconciliation);
    assert!(!snapshot.retire_step(0));
    assert!(!snapshot.retire_step(1));
    assert_eq!(snapshot.len(), 2);
    assert!(!snapshot.retire_step(2));
    assert_eq!(snapshot.len(), 0);
    assert!(!snapshot.retire_step(1));
    assert!(snapshot.retire_step(2));
    assert!(snapshot.retire_step(0));
}

// 审计预算覆盖 H 之外仍存在的维护与需求工作，丢弃或新加载需求均不会被低估。
#[test]
fn holding_work_budget_includes_maintenance_and_demand_without_held_entries() {
    let now = Instant::now();
    let mut reconciliation = confirmed(2, now);
    reconciliation.discard(&[key(0), key(1), key(2)]);
    assert_eq!(reconciliation.held_len(), 0);
    assert_eq!(reconciliation.holding_work_len(), 3);
    reconciliation.change_range(Some(&range(2)), &range(0));
    assert_eq!(reconciliation.desired_len(), 1);
    assert_eq!(reconciliation.holding_work_len(), 3);
    reconciliation.change_range(Some(&range(0)), &range(4));
    assert_eq!(reconciliation.holding_work_len(), 5);
    assert_eq!(reconciliation.missing.len(), 5);
}

// 逻辑计费跟随真实领域类型布局，空集合仍覆盖固定对象并拒绝乘加溢出。
#[test]
fn holding_audit_bytes_uses_owned_layout_and_checked_arithmetic() {
    let fixed = size_of::<Reconciliation>()
        + size_of::<HoldingEntries>()
        + size_of::<HoldingReplacement>()
        + size_of::<HoldingRetirement>();
    let per_entry = size_of::<(ChunkKey, Held)>() * 4 + size_of::<ChunkKey>() * 9;
    assert_eq!(holding_audit_bytes(0), Some(fixed));
    assert_eq!(holding_audit_bytes(3), Some(fixed + per_entry * 3));
    assert_eq!(holding_audit_bytes(usize::MAX), None);
    let last = (usize::MAX - fixed) / per_entry;
    assert!(holding_audit_bytes(last).is_some());
    assert_eq!(holding_audit_bytes(last + 1), None);
}
