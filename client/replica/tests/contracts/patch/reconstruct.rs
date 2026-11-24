use std::{sync::Arc, time::Instant};

use net::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, ReceiveError, ServerControl,
    ServerTransport,
};
use replica::{
    AdoptOutcome, ClientSession, GroupId, ReceiveOutcome, Replica, ReplicaError, ReplicaLimits,
};
use voxel::Lookup;
use world_state::{ChunkBase, ChunkUpdate};

use super::super::fixtures::{approval, at, batch, content, count, key, receive_limits, run};
use super::fixtures::{
    app, baseline, changed, control, delta, established, limits, snapshot, subscription,
};

// 真正只携带一个自然列 Brick 的补丁重建完整目标，但采用前旧视图不变。
#[test]
fn one_brick_patch_reconstructs_target_before_atomic_adoption() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 1, 200);
    let patch = ChunkUpdate::patch(&target, ChunkBase::new(&base, at(0)).unwrap()).unwrap();
    assert_eq!(patch.masks(), [1, 0, 0]);
    let mut replica = established(now, limits(), &[base]);
    let old = Arc::clone(replica.confirmed());
    replica
        .receive_control(delta(subscription(), 2, 0, 1, &[key(0)]), now)
        .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: patch.clone(),
            },
            now,
        )
        .unwrap();
    let before = replica.stats().staged_bytes;
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert!(replica.stats().staged_bytes > before);
    assert_eq!(
        snapshot(candidate.view(), key(0)).revision_id(),
        target.revision_id()
    );
    assert!(Arc::ptr_eq(replica.confirmed(), &old));
    assert_eq!(
        replica.receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: patch
            },
            now
        ),
        Ok(ReceiveOutcome::Duplicate)
    );
    assert_eq!(
        replica.adopt(candidate, now),
        Ok(AdoptOutcome::Applied(batch(subscription(), 2)))
    );
    assert_eq!(
        snapshot(replica.confirmed(), key(0)).revision_id(),
        target.revision_id()
    );
    assert_eq!(replica.confirmed().at(), Some(at(1)));
    assert_eq!(snapshot(&old, key(0)).changed_at(), at(0));
}

// 已验证全量不被同目标迟到补丁覆盖，冲突目标不能借全量优先绕过检查。
#[test]
fn full_first_ignores_late_same_target_patch_but_rejects_conflicting_full() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 1, 200);
    let patch = ChunkUpdate::patch(&target, ChunkBase::new(&base, at(0)).unwrap()).unwrap();
    let mut replica = established(now, limits(), std::slice::from_ref(&base));
    replica
        .receive_control(delta(subscription(), 2, 0, 1, &[key(0)]), now)
        .unwrap();
    let full = ChunkUpdate::full(target);
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: full.clone(),
            },
            now,
        )
        .unwrap();
    let before = replica.stats();
    assert_eq!(
        replica.receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: patch
            },
            now
        ),
        Ok(ReceiveOutcome::Stale)
    );
    assert_eq!(replica.stats(), before);
    assert_eq!(
        replica.receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: full
            },
            now
        ),
        Ok(ReceiveOutcome::Duplicate)
    );
    assert_eq!(
        replica.receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: ChunkUpdate::full(changed(&base, 1, 180))
            },
            now
        ),
        Err(ReplicaError::ConflictingResult { key: key(0) })
    );
    assert_eq!(replica.confirmed().at(), Some(at(0)));
}

// 丢弃候选或实际丢弃基底后，已重建目标仍是 Pending 实际持有的完整结果。
#[test]
fn reconstructed_patch_survives_candidate_drop_and_actual_base_discard() {
    let (mut app, mut server, sub, base) = app(16);
    let target = changed(&base, 1, 200);
    server
        .try_send_control(delta(sub, 2, 0, 1, &[key(0)]))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::patch(&target, ChunkBase::new(&base, at(0)).unwrap()).unwrap(),
        })
        .unwrap();
    app.update();
    let now = Instant::now();
    let before;
    let obsolete;
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        before = client.replica(GroupId(0)).unwrap().stats();
        drop(candidate);
        obsolete = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(client.replica(GroupId(0)).unwrap().stats(), before);
        assert_eq!(client.discard(GroupId(0), vec![key(0)]), Ok(1));
        assert!(matches!(
            client
                .replica(GroupId(0))
                .unwrap()
                .confirmed()
                .snapshot(key(0)),
            Lookup::NotResident
        ));
    }
    app.update();
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Discarded { .. }
    ));
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(
            client.adopt(GroupId(0), obsolete, now),
            Ok(AdoptOutcome::Stale)
        );
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        let after = client.replica(GroupId(0)).unwrap().stats();
        assert_eq!(after.pending_batches, before.pending_batches);
        assert_eq!(after.staged_chunks, before.staged_chunks);
        assert_eq!(after.staged_bytes, before.staged_bytes);
        assert_eq!(after.confirmed_chunks, 0);
        assert_eq!(
            snapshot(candidate.view(), key(0)).revision_id(),
            target.revision_id()
        );
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed { .. }
    ));
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 小补丁不能绕过重建完整目标的装配和确认预算，超限不发布半组。
#[test]
fn reconstructed_payload_counts_toward_staged_and_confirmed_budgets() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 1, 200);
    let update = ChunkUpdate::patch(&target, ChunkBase::new(&base, at(0)).unwrap()).unwrap();
    let mut probe = established(now, limits(), std::slice::from_ref(&base));
    let baseline_staged = {
        let mut replica = Replica::new(run(), content(), subscription(), limits());
        replica
            .receive_control(
                control(
                    subscription(),
                    1,
                    BatchChange::Snapshot { at: at(0) },
                    &[key(0)],
                ),
                now,
            )
            .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(), 1),
                    update: ChunkUpdate::full(base.clone()),
                },
                now,
            )
            .unwrap();
        replica.stats().staged_bytes
    };
    probe
        .receive_control(delta(subscription(), 2, 0, 1, &[key(0)]), now)
        .unwrap();
    probe
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: update.clone(),
            },
            now,
        )
        .unwrap();
    let unresolved = probe.stats().staged_bytes;
    let candidate = probe.prepare(now).unwrap().unwrap();
    let resolved = probe.stats().staged_bytes;
    let Lookup::Known(rebuilt) = candidate.view().snapshot(key(0)) else {
        panic!("完整候选包含补丁重建结果");
    };
    assert_eq!(rebuilt.content_id(), target.content_id());
    assert_eq!(rebuilt.revision_id(), target.revision_id());
    // 重建目录按最终槽位收紧，费用取实际产物，不继承源对象的备用 capacity。
    let reconstructed_heap = rebuilt.data().data().memory_usage().heap_bytes
        + rebuilt.brick_changes().memory_usage().heap_bytes;
    let reconstructed_delta = update
        .target()
        .memory_usage()
        .heap_bytes
        .checked_add(reconstructed_heap)
        .unwrap()
        - update.memory_usage().heap_bytes;
    let confirmed = rebuilt.payload_bytes() + size_of::<world_state::ChunkRevisionId>();
    drop(candidate);
    assert_eq!(resolved - unresolved, reconstructed_delta);
    assert!(resolved > baseline_staged);
    for (staged_bytes, confirmed_bytes) in [
        (resolved - 1, limits().confirmed_bytes.get()),
        (limits().staged_bytes.get(), confirmed - 1),
    ] {
        let mut replica = established(
            now,
            ReplicaLimits {
                staged_bytes: count(staged_bytes),
                rebuild_bytes: count(1_000_000),
                confirmed_bytes: count(confirmed_bytes),
                ..limits()
            },
            std::slice::from_ref(&base),
        );
        let old = Arc::clone(replica.confirmed());
        replica
            .receive_control(delta(subscription(), 2, 0, 1, &[key(0)]), now)
            .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(), 2),
                    update: update.clone(),
                },
                now,
            )
            .unwrap();
        assert_eq!(replica.prepare(now).unwrap_err(), ReplicaError::Capacity);
        assert!(Arc::ptr_eq(replica.confirmed(), &old));
        assert_eq!(replica.stats().staged_bytes, 0);
    }
}

// 基底观察切点不能晚于本批目标，数据先到也必须在清单到达时拒绝。
#[test]
fn patch_base_observation_must_fit_manifest_target_even_when_data_arrives_first() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 1, 200);
    let patch = ChunkUpdate::patch(&target, ChunkBase::new(&base, at(2)).unwrap()).unwrap();
    let mut replica = established(now, limits(), &[base]);
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: patch,
            },
            now,
        )
        .unwrap();
    assert_eq!(
        replica.receive_control(delta(subscription(), 2, 0, 1, &[key(0)]), now),
        Err(ReplicaError::SourceMismatch)
    );
    assert_eq!(replica.confirmed().at(), Some(at(0)));
}

// 活 M 经空增量前进后，空补丁必须使用组切点而非旧安装时刻解析。
#[test]
fn empty_patch_uses_derived_active_observation_after_empty_delta() {
    let now = Instant::now();
    let base = baseline(0);
    let mut replica = established(now, limits(), std::slice::from_ref(&base));
    replica
        .receive_control(delta(subscription(), 2, 0, 4, &[]), now)
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    let patch = ChunkUpdate::patch(&base, ChunkBase::new(&base, at(4)).unwrap()).unwrap();
    assert_eq!(patch.masks(), [0; 3]);
    replica
        .receive_control(delta(subscription(), 3, 4, 5, &[key(0)]), now)
        .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 3),
                update: patch,
            },
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert_eq!(candidate.view().observed_at(key(0)), Some(at(5)));
    assert_eq!(
        snapshot(candidate.view(), key(0)).revision_id(),
        base.revision_id()
    );
    replica.adopt(candidate, now).unwrap();
    assert_eq!(replica.confirmed().observed_at(key(0)), Some(at(5)));
}

// 退出缓存冻结空增量推进后的真实 base，空补丁重入仍按该冻结切点验证。
#[test]
fn cached_reentry_empty_patch_uses_frozen_derived_observation() {
    let now = Instant::now();
    let base = baseline(0);
    let mut replica = established(now, limits(), std::slice::from_ref(&base));
    replica
        .receive_control(delta(subscription(), 2, 0, 4, &[]), now)
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    replica.set_exit_policy(replica::ExitPolicy::Cache);
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::range(
                    batch(subscription(), 3),
                    at(4),
                    at(5),
                    approval(subscription()),
                    Vec::new(),
                    vec![key(0)],
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert_eq!(candidate.view().observed_at(key(0)), Some(at(4)));
    replica.adopt(candidate, now).unwrap();
    replica
        .receive_control(delta(subscription(), 4, 5, 8, &[]), now)
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    let cached = Arc::clone(replica.confirmed());
    assert_eq!(cached.observed_at(key(0)), Some(at(4)));
    assert!(cached.is_empty());
    assert_eq!(cached.held_len(), 1);
    let patch = ChunkUpdate::patch(&base, ChunkBase::new(&base, at(4)).unwrap()).unwrap();
    assert_eq!(patch.masks(), [0; 3]);
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::range(
                    batch(subscription(), 5),
                    at(8),
                    at(9),
                    approval(subscription()),
                    vec![key(0)],
                    Vec::new(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 5),
                update: patch,
            },
            now,
        )
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    assert_eq!(candidate.view().observed_at(key(0)), Some(at(9)));
    assert_eq!(candidate.view().len(), 1);
    assert!(Arc::ptr_eq(replica.confirmed(), &cached));
    replica.adopt(candidate, now).unwrap();
    assert_eq!(replica.confirmed().observed_at(key(0)), Some(at(9)));
    assert_eq!(cached.observed_at(key(0)), Some(at(4)));
    assert!(!cached.maintains(key(0)));
}

// 活 M 的历史不可追改边界随空增量前进，不能沿旧安装时刻放宽。
#[test]
fn full_replacement_validates_history_against_derived_active_observation() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 2, 200);
    let mut replica = established(now, limits(), &[base]);
    replica
        .receive_control(delta(subscription(), 2, 0, 4, &[]), now)
        .unwrap();
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    let previous = Arc::clone(replica.confirmed());
    replica
        .receive_control(delta(subscription(), 3, 4, 5, &[key(0)]), now)
        .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 3),
                update: ChunkUpdate::full(target),
            },
            now,
        )
        .unwrap();
    assert_eq!(
        replica.prepare(now).unwrap_err(),
        ReplicaError::ConflictingResult { key: key(0) }
    );
    assert!(Arc::ptr_eq(replica.confirmed(), &previous));
    assert_eq!(replica.confirmed().observed_at(key(0)), Some(at(4)));
}
