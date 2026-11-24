use std::{sync::Arc, time::Instant};

use content::compile;
use net::{BatchManifest, ChunkResult, InterestApproval, ServerControl};
use space::ChunkKey;
use world_state::{ChunkUpdate, CommitPoint};

use super::super::{
    pending::Pending,
    replica::Replica,
    types::{AdoptOutcome, ExitPolicy, ReceiveOutcome},
};
use super::fixtures::{
    approval, assert_accounting, at, batch, changed, key, limits, manifest, recomputed_bytes, run,
    snapshot, subscription,
};
use crate::ReplicaError;

// 私有替换移除只服务构造顺序，Installed 的 discarded 仅包含真实退出。
#[test]
fn internal_replacement_removal_does_not_report_a_discarded_fact() {
    let now = Instant::now();
    let originals = [snapshot(0, false), snapshot(1, false)];
    let mut replica = Replica::new(
        run(),
        Arc::new(compile(&[]).unwrap()),
        subscription(1),
        limits(),
    );
    replica
        .receive_control(
            ServerControl::Manifest(manifest(subscription(1), 1, &[0, 1])),
            now,
        )
        .unwrap();
    for snapshot in &originals {
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(1), 1),
                    update: ChunkUpdate::full(snapshot.clone()),
                },
                now,
            )
            .unwrap();
    }
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert_eq!(
        replica.adopt(candidate, now),
        Ok(AdoptOutcome::Applied(batch(subscription(1), 1)))
    );
    let previous = Arc::clone(replica.confirmed());
    replica.set_exit_policy(ExitPolicy::Discard);
    let replacement = changed(&originals[0], 1, 0, 200);
    let manifest = BatchManifest::range(
        batch(subscription(1), 2),
        at(0),
        at(1),
        approval(subscription(1)),
        vec![key(0)],
        vec![key(1)],
    )
    .unwrap();
    replica
        .receive_control(ServerControl::Manifest(manifest), now)
        .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 2),
                update: ChunkUpdate::full(replacement),
            },
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert_eq!(candidate.discarded.as_ref(), &[key(1)]);
    assert_eq!(candidate.view.len(), 1);
    assert_eq!(previous.len(), 2);
    assert!(Arc::ptr_eq(replica.confirmed(), &previous));
    assert_eq!(
        replica.adopt(candidate, now),
        Ok(AdoptOutcome::Applied(batch(subscription(1), 2)))
    );
    assert_eq!(replica.confirmed().len(), 1);
    assert_eq!(replica.confirmed().at(), Some(at(1)));
    assert_eq!(previous.len(), 2);
}

// 缓存命中与缺载荷目标共用装配计费，重复不重复收费，同目标Full只替换缺失项。
#[test]
fn cached_targets_and_full_fallback_match_the_recomputed_staging_charge() {
    let now = Instant::now();
    let first = snapshot(0, true);
    let second = snapshot(1, true);
    let first_target = ChunkUpdate::full(first.clone()).target().clone();
    let second_target = ChunkUpdate::full(second.clone()).target().clone();
    let mut pending = Pending::new(now);
    pending
        .insert_cached(first_target.clone(), Some(&first))
        .unwrap();
    pending.insert_cached(second_target.clone(), None).unwrap();
    assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
    let before = pending.charged_bytes();
    assert_eq!(
        pending.insert_cached(first_target, Some(&first)),
        Ok(ReceiveOutcome::Duplicate)
    );
    assert_eq!(
        pending.insert_cached(second_target, None),
        Ok(ReceiveOutcome::Duplicate)
    );
    assert_eq!(pending.charged_bytes(), before);
    pending
        .install_manifest(manifest(subscription(1), 1, &[0, 1]))
        .unwrap();
    pending.insert_chunk(ChunkUpdate::full(second)).unwrap();
    assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
    assert_eq!(pending.chunks.len(), 2);
    assert!(pending.chunks.values().all(|chunk| chunk.ready().is_some()));
    assert_eq!(pending.started, now);
}

// 清单及唯一结果每次接纳都与完整重算一致而重复不重复收费。
#[test]
fn manifest_and_unique_results_match_recomputed_charges_without_double_counting_duplicates() {
    let now = Instant::now();
    let mut pending = Pending::new(now);
    assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
    let first = snapshot(0, true);
    pending
        .insert_chunk(ChunkUpdate::full(first.clone()))
        .unwrap();
    assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
    let before = pending.charged_bytes();
    assert_eq!(
        pending.insert_chunk(ChunkUpdate::full(first)),
        Ok(ReceiveOutcome::Duplicate)
    );
    assert_eq!(pending.charged_bytes(), before);
    let manifest = manifest(subscription(1), 1, &[0, 1]);
    pending.install_manifest(manifest.clone()).unwrap();
    assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
    let before = pending.charged_bytes();
    assert_eq!(
        pending.install_manifest(manifest),
        Ok(ReceiveOutcome::Duplicate)
    );
    assert_eq!(pending.charged_bytes(), before);
    pending
        .insert_chunk(ChunkUpdate::full(snapshot(1, false)))
        .unwrap();
    assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
    assert_eq!(pending.started, now);
}

// 拒绝冲突结果与错误清单不修改容器和缓存。
#[test]
fn conflicting_results_and_invalid_manifests_preserve_containers_and_charges() {
    let mut pending = Pending::new(Instant::now());
    pending
        .insert_chunk(ChunkUpdate::full(snapshot(0, false)))
        .unwrap();
    let before = pending.charged_bytes();
    assert_eq!(
        pending.insert_chunk(ChunkUpdate::full(snapshot(0, true))),
        Err(ReplicaError::ConflictingResult { key: key(0) })
    );
    assert_eq!(pending.chunks.len(), 1);
    assert_eq!(pending.charged_bytes(), before);
    assert_eq!(
        pending.install_manifest(manifest(subscription(1), 1, &[1])),
        Err(ReplicaError::UnexpectedChunk { key: key(0) })
    );
    assert!(pending.manifest.is_none());
    assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
    pending
        .install_manifest(manifest(subscription(1), 1, &[0]))
        .unwrap();
    let before = pending.charged_bytes();
    assert_eq!(
        pending.install_manifest(manifest(subscription(1), 1, &[0, 1])),
        Err(ReplicaError::InvalidManifest)
    );
    assert_eq!(
        pending.insert_chunk(ChunkUpdate::full(snapshot(1, true))),
        Err(ReplicaError::UnexpectedChunk { key: key(1) })
    );
    assert_eq!(pending.charged_bytes(), before);
    assert_eq!(pending.charged_bytes(), recomputed_bytes(&pending));
}

// 计费加法失败先于所有者事实修改。
#[test]
fn accounting_overflow_precedes_owner_state_changes() {
    let mut pending = Pending::new(Instant::now());
    // 无法靠实际分配逼近 usize 上限，故只向私有派生字段注入算术边界。
    pending.charged_bytes = usize::MAX;
    assert_eq!(
        pending.insert_chunk(ChunkUpdate::full(snapshot(0, false))),
        Err(ReplicaError::Capacity)
    );
    assert!(pending.chunks.is_empty());
    assert_eq!(pending.charged_bytes(), usize::MAX);
    assert_eq!(
        pending.install_manifest(manifest(subscription(1), 1, &[0])),
        Err(ReplicaError::Capacity)
    );
    assert!(pending.manifest.is_none());
    assert_eq!(pending.charged_bytes(), usize::MAX);
}

// 范围退出列表与目录对象都进入暂存计费，重复清单不重复计费。
#[test]
fn range_manifest_charges_membership_and_exit_list_once() {
    let now = Instant::now();
    let at = CommitPoint::baseline(run());
    let control = BatchManifest::range(
        batch(subscription(1), 2),
        at,
        at,
        approval(subscription(1)),
        vec![key(2)],
        vec![key(0), key(1)],
    )
    .unwrap();
    let mut pending = Pending::new(now);
    pending.install_manifest(control.clone()).unwrap();
    let exact = size_of::<Pending>()
        + size_of::<InterestApproval>()
        + 2 * size_of::<Box<[ChunkKey]>>()
        + 3 * size_of::<ChunkKey>();
    assert_eq!(pending.charged_bytes(), exact);
    assert_eq!(
        pending.install_manifest(control),
        Ok(ReceiveOutcome::Duplicate)
    );
    assert_eq!(pending.charged_bytes(), exact);
}

// 跳号清理原子采用取消重订阅与失效同步销毁派生账目。
#[test]
fn skipped_batches_adoption_cancellation_restart_and_invalidation_clear_derived_charges() {
    let now = Instant::now();
    let mut replica = Replica::new(
        run(),
        Arc::new(compile(&[]).unwrap()),
        subscription(1),
        limits(),
    );
    let receive = |replica: &mut Replica, serial, x| {
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(replica.subscription(), serial),
                    update: world_state::ChunkUpdate::full(snapshot(x, true)),
                },
                now,
            )
            .unwrap();
        assert_accounting(replica);
    };
    receive(&mut replica, 1, 0);
    receive(&mut replica, 3, 2);
    replica
        .receive_control(
            ServerControl::Manifest(manifest(subscription(1), 2, &[1])),
            now,
        )
        .unwrap();
    assert!(!replica.pending.contains_key(&1));
    assert_accounting(&replica);
    receive(&mut replica, 2, 1);
    let prepared = replica.prepare(now).unwrap().unwrap();
    assert_accounting(&replica);
    assert_eq!(
        replica.adopt(prepared, now),
        Ok(AdoptOutcome::Applied(batch(subscription(1), 2)))
    );
    assert_eq!(replica.pending.len(), 1);
    assert_accounting(&replica);
    replica
        .receive_control(ServerControl::Cancelled(batch(subscription(1), 3)), now)
        .unwrap();
    assert_accounting(&replica);
    assert_eq!(replica.stats().staged_bytes, 0);
    replica.restart(subscription(2)).unwrap();
    receive(&mut replica, 1, 0);
    replica.restart(subscription(3)).unwrap();
    assert_accounting(&replica);
    receive(&mut replica, 1, 0);
    replica.invalidate();
    assert_accounting(&replica);
}
