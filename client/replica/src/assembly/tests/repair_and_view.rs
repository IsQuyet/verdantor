use std::{sync::Arc, time::Instant};

use net::{BatchChange, BatchManifest, ChunkResult, ClientControl, ServerControl};
use world_state::{ChunkSnapshot, ChunkUpdate};

use super::super::types::AdoptOutcome;
use super::fixtures::{
    approval, assert_accounting, at, batch, changed, confirmed_replica, corrupted_unselected_brick,
    delta_manifest, key, snapshot, subscription,
};
use crate::ReplicaError;

// 安装凭据不随损坏载荷改写，缺失证明只修复该冻结目标而不是追认坏版本。
#[test]
fn corrupt_held_payload_requires_full_repair_against_installed_revision() {
    let now = Instant::now();
    let base = snapshot(0, false);
    let target = changed(&base, 1, 0, 200);
    let mut replica = confirmed_replica(now, base.clone());
    let installed = replica.confirmed.directory.held(key(0)).unwrap().revision;
    // 仅注入载荷失配，刻意保留原安装 revision 以核对恢复模型。
    Arc::get_mut(&mut replica.confirmed)
        .unwrap()
        .directory
        .corrupt_payload(corrupted_unselected_brick(&base));
    let old = Arc::clone(&replica.confirmed);
    replica.receive_control(delta_manifest(), now).unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 2),
                update: ChunkUpdate::patch(
                    &target,
                    world_state::ChunkBase::new(&base, at(0)).unwrap(),
                )
                .unwrap(),
            },
            now,
        )
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    assert!(Arc::ptr_eq(&replica.confirmed, &old));
    assert_eq!(
        replica.confirmed.directory.held(key(0)).unwrap().revision,
        installed
    );
    let repair = replica.next_repair().unwrap();
    assert_eq!(
        repair,
        ClientControl::MissingBase {
            batch: batch(subscription(1), 2),
            key: key(0),
            target: target.revision_id()
        }
    );
    replica.repair_sent(&repair);
    assert!(replica.next_repair().is_none());
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 2),
                update: ChunkUpdate::full(target.clone()),
            },
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert_eq!(
        candidate.view.directory.held(key(0)).unwrap().revision,
        target.revision_id()
    );
    replica.adopt(candidate, now).unwrap();
    assert_eq!(
        replica
            .confirmed
            .directory
            .held(key(0))
            .unwrap()
            .snapshot
            .revision_id(),
        target.revision_id()
    );
    assert_accounting(&replica);
}

// 旧 H 完整时错误 expected 不能授权追改已确认历史，即使先收到 MissingBase。
#[test]
fn wrong_server_base_does_not_authorize_rewriting_intact_confirmed_history() {
    let now = Instant::now();
    let base = snapshot(0, false);
    let mut replica = confirmed_replica(now, base.clone());
    let target = ChunkSnapshot::new(
        base.key(),
        base.generation(),
        snapshot(0, true).data().clone(),
        [
            world_state::ColumnVersion::from_commit(at(1).seq()),
            world_state::ColumnVersion::BASELINE,
            world_state::ColumnVersion::BASELINE,
        ],
        at(1),
        world_state::BrickChanges::BASELINE,
    )
    .unwrap();
    let wrong = world_state::ChunkBase {
        observed: at(0),
        revision: snapshot(0, true).revision_id(),
    };
    replica.receive_control(delta_manifest(), now).unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 2),
                update: ChunkUpdate::patch(&target, wrong).unwrap(),
            },
            now,
        )
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    let repair = replica.next_repair().unwrap();
    replica.repair_sent(&repair);
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 2),
                update: ChunkUpdate::full(target),
            },
            now,
        )
        .unwrap();
    assert_eq!(
        replica.prepare(now).unwrap_err(),
        ReplicaError::ConflictingResult { key: key(0) }
    );
    assert_eq!(
        replica.confirmed.directory.held(key(0)).unwrap().revision,
        base.revision_id()
    );
    assert_eq!(
        replica
            .confirmed
            .directory
            .held(key(0))
            .unwrap()
            .snapshot
            .revision_id(),
        base.revision_id()
    );
}

// 全量先到也须按旧安装凭据判断完整性，不要求先产生修复控制消息。
#[test]
fn independently_verified_full_can_replace_corrupt_payload_without_prior_feedback() {
    let now = Instant::now();
    let base = snapshot(0, false);
    let target = changed(&base, 1, 0, 200);
    let corrupt = corrupted_unselected_brick(&base);
    let mut replica = confirmed_replica(now, base);
    Arc::get_mut(&mut replica.confirmed)
        .unwrap()
        .directory
        .corrupt_payload(corrupt);
    replica.receive_control(delta_manifest(), now).unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 2),
                update: ChunkUpdate::full(target.clone()),
            },
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert!(replica.next_repair().is_none());
    replica.adopt(candidate, now).unwrap();
    assert_eq!(
        replica.confirmed.directory.held(key(0)).unwrap().revision,
        target.revision_id()
    );
}

// 修复状态跟随唯一 entry，不重复计费且失效与重订阅自然清理。
#[test]
fn repair_status_is_bounded_idempotent_and_cleared_with_pending_lifecycle() {
    let now = Instant::now();
    let base = snapshot(0, false);
    let target = changed(&base, 1, 0, 200);
    let mut replica = confirmed_replica(now, base.clone());
    replica.discard(&[key(0)]).unwrap();
    replica.receive_control(delta_manifest(), now).unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(1), 2),
                update: ChunkUpdate::patch(
                    &target,
                    world_state::ChunkBase::new(&base, at(0)).unwrap(),
                )
                .unwrap(),
            },
            now,
        )
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
    let queued = replica.next_repair().unwrap();
    let stats = replica.stats();
    assert_eq!(stats.staged_chunks, 1);
    for _ in 0..3 {
        assert!(replica.prepare(now).unwrap().is_none());
        assert_eq!(replica.next_repair(), Some(queued.clone()));
        assert_eq!(replica.stats(), stats);
        assert_accounting(&replica);
    }
    replica.repair_sent(&queued);
    for _ in 0..3 {
        assert!(replica.prepare(now).unwrap().is_none());
        assert!(replica.next_repair().is_none());
        assert_eq!(replica.stats(), stats);
    }
    replica.restart(subscription(2)).unwrap();
    assert!(replica.next_repair().is_none());
    replica.repair_sent(&queued);
    assert_eq!(replica.stats().staged_bytes, 0);
}

// 空增量只替换组切点，H/M 根及旧视图均保持共享且观察值由各自切点派生。
#[test]
fn empty_delta_advances_group_cut_without_copying_directory_roots() {
    let now = Instant::now();
    let mut replica = confirmed_replica(now, snapshot(0, false));
    let previous = Arc::clone(replica.confirmed());
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch(subscription(1), 2),
                    BatchChange::Delta {
                        base: at(0),
                        target: at(7),
                    },
                    approval(subscription(1)),
                    Vec::new(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert!(
        candidate
            .view
            .directory
            .shares_held_root(&previous.directory)
    );
    assert!(
        candidate
            .view
            .directory
            .shares_maintained_root(&previous.directory)
    );
    assert_eq!(candidate.view.observed_at(key(0)), Some(at(7)));
    assert_eq!(candidate.view.len(), 1);
    assert!(!candidate.view.is_empty());
    assert_eq!(previous.observed_at(key(0)), Some(at(0)));
    assert!(Arc::ptr_eq(replica.confirmed(), &previous));
    replica.adopt(candidate, now).unwrap();
    assert_eq!(replica.confirmed().at(), Some(at(7)));
    assert!(
        replica
            .confirmed
            .directory
            .shares_held_root(&previous.directory)
    );
    assert!(
        replica
            .confirmed
            .directory
            .shares_maintained_root(&previous.directory)
    );
}

// 小丢弃仅修改 H 路径，M、切点与旧视图保留，原候选仍被作废。
#[test]
fn discard_changes_only_held_root_and_invalidates_candidate() {
    let now = Instant::now();
    let mut replica = confirmed_replica(now, snapshot(0, false));
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch(subscription(1), 2),
                    BatchChange::Delta {
                        base: at(0),
                        target: at(1),
                    },
                    approval(subscription(1)),
                    Vec::new(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    let previous = Arc::clone(replica.confirmed());
    replica.discard(&[key(0), key(0), key(99)]).unwrap();
    assert!(
        !replica
            .confirmed
            .directory
            .shares_held_root(&previous.directory)
    );
    assert!(
        replica
            .confirmed
            .directory
            .shares_maintained_root(&previous.directory)
    );
    assert_eq!(replica.confirmed().at(), Some(at(0)));
    assert!(replica.confirmed().maintains(key(0)));
    assert!(replica.confirmed().is_empty());
    assert_eq!(replica.confirmed().held_len(), 0);
    assert_eq!(replica.confirmed().observed_at(key(0)), None);
    assert_eq!(previous.len(), 1);
    assert_eq!(previous.observed_at(key(0)), Some(at(0)));
    assert_eq!(replica.adopt(candidate, now), Ok(AdoptOutcome::Stale));
}

// scoped subscriber 在真实收包、装配和采用调用中观察到关联身份。
#[cfg(feature = "profiling")]
#[test]
fn scoped_subscriber_observes_replica_batch_lifecycle() {
    use content::compile;
    use tracing_subscriber::layer::SubscriberExt;

    use super::super::replica::Replica;
    use super::fixtures::{ProfilingCapture, limits, manifest, run};

    let _no_subscriber = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let records = Arc::new(std::sync::Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::registry().with(ProfilingCapture(Arc::clone(&records)));
    tracing::subscriber::with_default(subscriber, || {
        let now = Instant::now();
        let subscription = subscription(1);
        let snapshot = snapshot(0, false);
        let mut replica = Replica::new(
            run(),
            Arc::new(compile(&[]).unwrap()),
            subscription,
            limits(),
        );
        replica
            .receive_control(
                ServerControl::Manifest(manifest(subscription, 1, &[0])),
                now,
            )
            .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription, 1),
                    update: ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
        let candidate = replica.prepare(now).unwrap().unwrap();
        assert_eq!(
            replica.adopt(candidate, now),
            Ok(AdoptOutcome::Applied(batch(subscription, 1)))
        );
    });
    let records = records.lock().unwrap().join("\n");
    assert!(records.contains("verdantor::profiling:replica.receive.control"));
    assert!(records.contains("verdantor::profiling:replica.receive.chunk"));
    assert!(records.contains("verdantor::profiling:replica.batch.prepare"));
    assert!(records.contains("verdantor::profiling:replica.batch.adopt"));
    assert!(records.contains("subscription="));
    assert!(records.contains("batch="));
}
