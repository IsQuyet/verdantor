use std::{
    collections::HashSet,
    time::{Duration, Instant},
};

use net::{BatchChange, BatchManifest};
use world_state::{ChunkBase, CommitPoint, CommitSeq};

use super::state_fixtures::{demanded, key, pending, range, span};
use crate::DisconnectReason;

// 空 Delta 只替换确认切点，不改写任何 H 槽，活跃观察点仍随确认切点推进。
#[test]
fn empty_delta_acknowledgement_advances_effective_observation_without_rewriting_held() {
    let now = Instant::now();
    let keys = [key(0), key(1)];
    let mut reconciliation = demanded(1);
    let first = pending(1, &keys, now);
    let initial = first.manifest.id();
    let base = first.manifest.change().target();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(first);
    reconciliation
        .acknowledge_at(initial, false, &[], 2, now)
        .unwrap();
    let held = reconciliation.held.clone();
    let at = CommitPoint::new(base.run(), CommitSeq::new(1));
    let mut next = pending(2, &[], now);
    let batch = next.manifest.id();
    next.manifest = BatchManifest::new(
        batch,
        BatchChange::Delta { base, target: at },
        crate::tests::support::approval((batch).subscription()),
        Vec::new(),
    )
    .unwrap();
    next.maintained = keys.into_iter().collect();
    assert!(next.targets.is_empty());
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(next);
    reconciliation
        .acknowledge_at(batch, false, &[], 2, now)
        .unwrap();
    assert_eq!(reconciliation.held, held);
    for key in keys {
        let effective = reconciliation.effective_base(key).unwrap();
        assert_eq!(effective.observed, at);
        assert_eq!(effective.revision, held[&key].revision);
        assert_eq!(reconciliation.held[&key].cached_observed, base);
    }
}

// 空 Delta 推进后退出时冻结退出前的确认切点，不使用陈旧缓存槽或退出批目标。
#[test]
fn cache_exit_freezes_previous_cut_and_later_empty_delta_preserves_it() {
    let now = Instant::now();
    let keys = [key(0), key(1)];
    let mut reconciliation = demanded(1);
    let first = pending(1, &keys, now);
    let initial = first.manifest.id();
    let base = first.manifest.change().target();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(first);
    reconciliation
        .acknowledge_at(initial, false, &[], 2, now)
        .unwrap();
    let revision = reconciliation.held[&key(0)].revision;
    let previous = CommitPoint::new(base.run(), CommitSeq::new(1));
    let mut advance = pending(2, &[], now);
    let batch = advance.manifest.id();
    advance.manifest = BatchManifest::new(
        batch,
        BatchChange::Delta {
            base,
            target: previous,
        },
        crate::tests::support::approval((batch).subscription()),
        Vec::new(),
    )
    .unwrap();
    advance.maintained = keys.into_iter().collect();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(advance);
    reconciliation
        .acknowledge_at(batch, false, &[], 2, now)
        .unwrap();
    assert_eq!(reconciliation.held[&key(0)].cached_observed, base);
    reconciliation.change_range(Some(&range(1)), &span(1, 1));
    let exited = CommitPoint::new(base.run(), CommitSeq::new(2));
    let mut exit = pending(3, &[], now);
    let batch = exit.manifest.id();
    exit.manifest = BatchManifest::range(
        batch,
        previous,
        exited,
        crate::tests::support::approval((batch).subscription()),
        Vec::new(),
        vec![key(0)],
    )
    .unwrap();
    exit.maintained = vec![key(1)].into_boxed_slice();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(exit);
    reconciliation
        .acknowledge_at(batch, false, &[], 2, now)
        .unwrap();
    let cached = ChunkBase {
        observed: previous,
        revision,
    };
    assert_eq!(reconciliation.held[&key(0)].cached_observed, previous);
    assert_eq!(reconciliation.effective_base(key(0)), Some(cached));
    let held = reconciliation.held.clone();
    let later = CommitPoint::new(base.run(), CommitSeq::new(3));
    let mut advance = pending(4, &[], now);
    let batch = advance.manifest.id();
    advance.manifest = BatchManifest::new(
        batch,
        BatchChange::Delta {
            base: exited,
            target: later,
        },
        crate::tests::support::approval((batch).subscription()),
        Vec::new(),
    )
    .unwrap();
    advance.maintained = vec![key(1)].into_boxed_slice();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(advance);
    reconciliation
        .acknowledge_at(batch, false, &[], 2, now)
        .unwrap();
    assert_eq!(reconciliation.held, held);
    assert_eq!(reconciliation.effective_base(key(0)), Some(cached));
    assert_eq!(
        reconciliation.effective_base(key(1)).unwrap().observed,
        later
    );
}

// 缓存重入的 required 采用冻结 revision，新的活跃观察点由新确认切点统一决定。
#[test]
fn required_cache_reentry_uses_frozen_revision_and_new_confirmed_observation() {
    let now = Instant::now();
    let mut reconciliation = demanded(0);
    let first = pending(1, &[key(0)], now);
    let initial = first.manifest.id();
    let base = first.manifest.change().target();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(first);
    reconciliation
        .acknowledge_at(initial, false, &[], 1, now)
        .unwrap();
    reconciliation.change_range(Some(&range(0)), &span(1, 1));
    let exited = CommitPoint::new(base.run(), CommitSeq::new(1));
    let mut exit = pending(2, &[], now);
    let batch = exit.manifest.id();
    exit.manifest = BatchManifest::range(
        batch,
        base,
        exited,
        crate::tests::support::approval((batch).subscription()),
        Vec::new(),
        vec![key(0)],
    )
    .unwrap();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(exit);
    reconciliation
        .acknowledge_at(batch, false, &[], 1, now)
        .unwrap();
    assert_eq!(
        reconciliation.effective_base(key(0)).unwrap().observed,
        base
    );
    reconciliation.change_range(Some(&span(1, 1)), &range(0));
    let at = CommitPoint::new(base.run(), CommitSeq::new(2));
    let mut enter = pending(3, &[key(0)], now);
    let batch = enter.manifest.id();
    let revision = enter.targets[0].target().revision();
    enter.manifest = BatchManifest::range(
        batch,
        exited,
        at,
        crate::tests::support::approval((batch).subscription()),
        vec![key(0)],
        Vec::new(),
    )
    .unwrap();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(enter);
    reconciliation
        .acknowledge_at(batch, false, &[], 1, now)
        .unwrap();
    assert_eq!(
        reconciliation.effective_base(key(0)),
        Some(ChunkBase {
            observed: at,
            revision,
        })
    );
}

// 在途时丢弃的非 required 项既不被空 ACK 恢复，也不被后续退出缓存复活。
#[test]
fn empty_delta_and_cache_exit_acknowledgements_do_not_resurrect_discarded_held() {
    let now = Instant::now();
    let keys = [key(0), key(1)];
    let mut reconciliation = demanded(1);
    let first = pending(1, &keys, now);
    let initial = first.manifest.id();
    let base = first.manifest.change().target();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(first);
    reconciliation
        .acknowledge_at(initial, false, &[], 2, now)
        .unwrap();
    let at = CommitPoint::new(base.run(), CommitSeq::new(1));
    let mut advance = pending(2, &[], now);
    let batch = advance.manifest.id();
    advance.manifest = BatchManifest::new(
        batch,
        BatchChange::Delta { base, target: at },
        crate::tests::support::approval((batch).subscription()),
        Vec::new(),
    )
    .unwrap();
    advance.maintained = keys.into_iter().collect();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(advance);
    reconciliation.discard(&[key(0)]);
    reconciliation
        .acknowledge_at(batch, false, &[], 2, now)
        .unwrap();
    assert!(!reconciliation.held.contains_key(&key(0)));
    assert!(reconciliation.effective_base(key(0)).is_none());
    reconciliation.change_range(Some(&range(1)), &span(1, 1));
    let mut exit = pending(3, &[], now);
    let batch = exit.manifest.id();
    exit.manifest = BatchManifest::range(
        batch,
        at,
        at,
        crate::tests::support::approval((batch).subscription()),
        Vec::new(),
        vec![key(0)],
    )
    .unwrap();
    exit.maintained = vec![key(1)].into_boxed_slice();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(exit);
    reconciliation
        .acknowledge_at(batch, false, &[], 2, now)
        .unwrap();
    assert!(!reconciliation.held.contains_key(&key(0)));
    assert!(reconciliation.effective_base(key(0)).is_none());
    assert_eq!(reconciliation.held.len(), 1);
}

// 部分采用保留最新缺失工作，持续差额不建立覆盖整个加载过程的期限。
#[test]
fn partial_adoption_keeps_missing_work_without_a_loading_deadline() {
    let now = Instant::now();
    let wait = Duration::from_secs(5);
    let mut reconciliation = demanded(0);
    let first = pending(1, &[key(0)], now);
    let batch = first.manifest.id();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(first);
    reconciliation.change_range(Some(&range(0)), &range(1));
    reconciliation
        .acknowledge_at(batch, false, &[], 16, now + wait / 2)
        .unwrap();
    assert!(
        reconciliation
            .timed_out_batch(now + wait * 10, wait)
            .is_none()
    );
}

// 已满足需求后的新移动保留缺失与检查工作，只有冻结批次持有绝对期限。
#[test]
fn movement_after_satisfied_demand_keeps_work_without_a_loading_deadline() {
    let now = Instant::now();
    let wait = Duration::from_secs(5);
    let mut reconciliation = demanded(0);
    let first = pending(1, &[key(0)], now);
    let batch = first.manifest.id();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(first);
    reconciliation
        .acknowledge_at(batch, false, &[], 16, now)
        .unwrap();
    let later = now + wait * 10;
    assert!(reconciliation.timed_out_batch(later, wait).is_none());
    reconciliation.change_range(Some(&range(0)), &range(1));
    assert!(reconciliation.missing.contains(&key(1)));
    assert!(reconciliation.dirty.contains(&key(1)));
    assert!(
        reconciliation
            .timed_out_batch(later + wait * 10, wait)
            .is_none()
    );
}

// 缓存累积超过持有账容量时，拒绝整次回执且不截断旧事实或吞掉待确认批。
#[test]
fn held_capacity_failure_preserves_confirmed_facts_and_pending_batch() {
    let now = Instant::now();
    let mut reconciliation = demanded(0);
    let first = pending(1, &[key(0)], now);
    let initial = first.manifest.id();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(first);
    reconciliation
        .acknowledge_at(initial, false, &[], 1, now)
        .unwrap();
    reconciliation.change_range(Some(&range(0)), &span(1, 1));
    let mut next = pending(2, &[key(1)], now);
    let batch = next.manifest.id();
    let at = next.manifest.change().target();
    next.manifest = BatchManifest::range(
        batch,
        at,
        at,
        crate::tests::support::approval((batch).subscription()),
        vec![key(1)],
        vec![key(0)],
    )
    .unwrap();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(next);
    assert!(matches!(
        reconciliation.acknowledge_at(batch, false, &[], 1, now),
        Err(DisconnectReason::Capacity)
    ));
    assert_eq!(reconciliation.held.len(), 1);
    assert!(reconciliation.held.contains_key(&key(0)));
    assert_eq!(reconciliation.confirmed.as_ref().unwrap().batch, initial);
    assert_eq!(
        reconciliation.pending.as_ref().unwrap().manifest.id(),
        batch
    );
    reconciliation
        .acknowledge_at(batch, false, &[key(0)], 1, now)
        .unwrap();
    assert_eq!(reconciliation.held.len(), 1);
    assert!(reconciliation.held.contains_key(&key(1)));
}

// 最新需求已满足也不能取消旧冻结批次的回执期限。
#[test]
fn satisfied_demand_does_not_cancel_pending_batch_deadline() {
    let now = Instant::now();
    let wait = Duration::from_secs(5);
    let mut reconciliation = demanded(0);
    let first = pending(1, &[key(0)], now);
    let batch = first.manifest.id();
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(first);
    reconciliation
        .acknowledge_at(batch, false, &[], 16, now)
        .unwrap();
    let later = now + wait * 10;
    reconciliation.dirty = HashSet::new();
    reconciliation.exits = HashSet::new();
    reconciliation.pending = Some(pending(2, &[key(0)], later));
    reconciliation.change_range(Some(&range(0)), &range(0));
    assert!(
        reconciliation
            .timed_out_batch(later + wait / 2, wait)
            .is_none()
    );
    assert!(reconciliation.timed_out_batch(later + wait, wait).is_some());
}
