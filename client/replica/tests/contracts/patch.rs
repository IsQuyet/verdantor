//! 完整与 Brick 补丁共同经过原子确认屏障，缺基底只修复原批冻结目标。

use std::{
    num::NonZeroU64,
    sync::Arc,
    time::{Duration, Instant},
};

use bevy_app::App;
use content::ContentChunk;
use net::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, LocalLimits, LocalServer, QueueLimits,
    ReceiveError, ServerControl, ServerTransport, SessionId, SubscriptionId, local_connection,
};
use replica::{
    AdoptOutcome, ClientLimits, ClientSession, ConfirmedView, GroupId, ReceiveOutcome, Replica,
    ReplicaError, ReplicaLimits, SyncState, install_client,
};
use space::{ChunkKey, VoxelBox};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{ChunkBase, ChunkSnapshot, ChunkUpdate, ColumnVersion};

use super::fixtures::{at, batch, content, count, key, run};

fn subscription() -> SubscriptionId {
    SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN)
}

fn limits() -> ReplicaLimits {
    ReplicaLimits {
        pending_batches: count(8),
        chunks_per_batch: count(8),
        staged_chunks: count(16),
        staged_bytes: count(1_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(8),
        confirmed_bytes: count(1_000_000),
        max_wait: Duration::from_secs(5),
    }
}

fn baseline(x: i64) -> ChunkSnapshot {
    ChunkSnapshot::baseline(
        run(),
        key(x),
        world_state::GenerationId::from_hash(blake3::hash(b"patch-contract")),
        ContentChunk::new(content(), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
    )
}

fn changed(previous: &ChunkSnapshot, seq: u64, density: u8) -> ChunkSnapshot {
    let first = ChunkIndex::new(0).unwrap();
    let data = ChunkData::from_fn(|index| {
        if index == first {
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), density).unwrap(),
                ..VoxelSample::AIR
            }
        } else {
            previous.data().data().get(index)
        }
    });
    ChunkSnapshot::new(
        previous.key(),
        previous.generation(),
        ContentChunk::new(content(), data).unwrap(),
        [
            ColumnVersion::from_commit(at(seq).seq()),
            ColumnVersion::BASELINE,
            ColumnVersion::BASELINE,
        ],
        at(seq),
        previous
            .brick_changes()
            .advanced(at(seq).seq(), [1, 0, 0])
            .unwrap(),
    )
    .unwrap()
}

fn control(
    sub: SubscriptionId,
    serial: u64,
    change: BatchChange,
    keys: &[ChunkKey],
) -> ServerControl {
    ServerControl::Manifest(BatchManifest::new(batch(sub, serial), change, keys.to_vec()).unwrap())
}

fn delta(
    sub: SubscriptionId,
    serial: u64,
    base: u64,
    target: u64,
    keys: &[ChunkKey],
) -> ServerControl {
    control(
        sub,
        serial,
        BatchChange::Delta {
            base: at(base),
            target: at(target),
        },
        keys,
    )
}

fn established(now: Instant, cfg: ReplicaLimits, snapshots: &[ChunkSnapshot]) -> Replica {
    let mut replica = Replica::new(run(), content(), subscription(), cfg);
    replica
        .receive_control(
            control(
                subscription(),
                1,
                BatchChange::Snapshot { at: at(0) },
                &snapshots.iter().map(ChunkSnapshot::key).collect::<Vec<_>>(),
            ),
            now,
        )
        .unwrap();
    for snapshot in snapshots {
        replica
            .receive_chunk(
                ChunkResult {
                    batch: batch(subscription(), 1),
                    update: ChunkUpdate::full(snapshot.clone()),
                },
                now,
            )
            .unwrap();
    }
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    replica
}

fn snapshot(view: &ConfirmedView, key: ChunkKey) -> &ChunkSnapshot {
    let Lookup::Known(snapshot) = view.snapshot(key) else {
        panic!("确认区域应持有完整载荷");
    };
    snapshot
}

fn client_limits() -> ClientLimits {
    ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(limits()).unwrap(),
        groups: count(4),
        pending_facts: count(1),
        pending_fact_bytes: count(1_000_000),
        receive: net::ReceiveLimits {
            owned_bytes: count(128 * 1024 * 1024),
            construction_extra_bytes: 0,
        },
        receive_control: count(16),
        receive_chunks: count(16),
        send_control: count(16),
        resync_attempts: count(2),
        replica: limits(),
    }
}

fn app(requests: usize) -> (App, LocalServer, SubscriptionId, ChunkSnapshot) {
    let queue = QueueLimits {
        messages: count(16),
        bytes: count(1_000_000),
    };
    let (transport, mut server) = local_connection(LocalLimits {
        requests: QueueLimits {
            messages: count(requests),
            ..queue
        },
        control: queue,
        chunks: queue,
    });
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(
            run(),
            content(),
            subscription().session(),
            client_limits(),
            transport,
        )
        .unwrap(),
    )
    .unwrap();
    let bounds = VoxelBox::new(key(0).origin(), key(0).origin()).unwrap();
    let sub = app
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(GroupId(0), bounds, bounds, 0)
        .unwrap();
    app.update();
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
    let base = baseline(0);
    server
        .try_send_control(control(
            sub,
            1,
            BatchChange::Snapshot { at: at(0) },
            &[key(0)],
        ))
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 1),
            update: ChunkUpdate::full(base.clone()),
        })
        .unwrap();
    app.update();
    let now = Instant::now();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
    (app, server, sub, base)
}

fn view(app: &App) -> &Arc<ConfirmedView> {
    app.world()
        .resource::<ClientSession>()
        .replica(GroupId(0))
        .unwrap()
        .confirmed()
}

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

// 错误版本基底只挂起原批，修复全量到齐后与其他参与键一起采用。
#[test]
fn wrong_base_keeps_old_view_and_other_results_until_same_batch_full_repair() {
    let (mut app, mut server, sub, base) = app(16);
    let target = changed(&base, 1, 200);
    let wrong = changed(&base, 1, 180);
    let wrong = ChunkBase {
        observed: at(0),
        revision: wrong.revision_id(),
    };
    let patch = ChunkUpdate::patch(&target, wrong).unwrap();
    let other = baseline(1);
    let old = Arc::clone(view(&app));
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: patch,
        })
        .unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::full(other.clone()),
        })
        .unwrap();
    server
        .try_send_control(delta(sub, 2, 0, 1, &[key(0), key(1)]))
        .unwrap();
    app.update();
    let now = Instant::now();
    for _ in 0..3 {
        assert!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .prepare(GroupId(0), now)
                .unwrap()
                .is_none()
        );
    }
    assert!(Arc::ptr_eq(view(&app), &old));
    assert_eq!(view(&app).at(), Some(at(0)));
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .state(),
        SyncState::Following
    );
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::MissingBase {
            batch: batch(sub, 2),
            key: key(0),
            target: target.revision_id()
        }
    );
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::full(target.clone()),
        })
        .unwrap();
    app.update();
    assert!(Arc::ptr_eq(view(&app), &old));
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(candidate.view().len(), 2);
        assert_eq!(
            snapshot(candidate.view(), key(1)).revision_id(),
            other.revision_id()
        );
        assert_eq!(
            client.adopt(GroupId(0), candidate, now),
            Ok(AdoptOutcome::Applied(batch(sub, 2)))
        );
    }
    assert_eq!(view(&app).at(), Some(at(1)));
    assert_eq!(
        snapshot(view(&app), key(0)).revision_id(),
        target.revision_id()
    );
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(2).unwrap(),
            batch: batch(sub, 2),
            discarded: Box::new([])
        }
    );
}

// 后批数据先到不对尚未采用的基底误报缺失，清单前结果仍遵守同一链首规则。
#[test]
fn later_patch_waits_for_prior_adoption_without_spurious_repair() {
    let (mut app, mut server, sub, base) = app(16);
    let first = changed(&base, 1, 200);
    let second = changed(&first, 2, 180);
    let patch = ChunkUpdate::patch(&second, ChunkBase::new(&first, at(1)).unwrap()).unwrap();
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 3),
            update: patch,
        })
        .unwrap();
    app.update();
    let now = Instant::now();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), now)
            .unwrap()
            .is_none()
    );
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_control(delta(sub, 2, 0, 1, &[key(0)]))
        .unwrap();
    server
        .try_send_control(delta(sub, 3, 1, 2, &[key(0)]))
        .unwrap();
    app.update();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), now)
            .unwrap()
            .is_none()
    );
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::full(first),
        })
        .unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let first = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(first.id(), batch(sub, 2));
        assert!(client.prepare(GroupId(0), now).unwrap().is_none());
        client.adopt(GroupId(0), first, now).unwrap();
    }
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Installed { batch: id, .. } if id == batch(sub, 2))
    );
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let second = client.prepare(GroupId(0), now).unwrap().unwrap();
        assert_eq!(second.id(), batch(sub, 3));
        client.adopt(GroupId(0), second, now).unwrap();
    }
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Installed { batch: id, .. } if id == batch(sub, 3))
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    assert_eq!(
        snapshot(view(&app), key(0)).revision_id(),
        second.revision_id()
    );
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed { .. }
    ));
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 缺载荷产生的修复与真实丢弃事实分开，背压保留请求且连续事实号不跳号。
#[test]
fn repair_survives_backpressure_without_consuming_fact_capacity_or_sequence() {
    let (mut app, mut server, sub, base) = app(1);
    let target = changed(&base, 1, 200);
    let bounds = VoxelBox::new(key(1).origin(), key(1).origin()).unwrap();
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request(GroupId(1), bounds, bounds, 0)
        .unwrap();
    app.update();
    app.world_mut()
        .resource_mut::<ClientSession>()
        .discard(GroupId(0), vec![key(0)])
        .unwrap();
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
    for _ in 0..3 {
        assert!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .prepare(GroupId(0), now)
                .unwrap()
                .is_none()
        );
        app.update();
    }
    assert!(matches!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Subscribe { .. }
    ));
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Discarded {
            fact: NonZeroU64::new(2).unwrap(),
            subscription: sub,
            keys: vec![key(0)].into_boxed_slice()
        }
    );
    app.update();
    let repair = ClientControl::MissingBase {
        batch: batch(sub, 2),
        key: key(0),
        target: target.revision_id(),
    };
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        repair
    );
    for _ in 0..3 {
        assert!(
            app.world_mut()
                .resource_mut::<ClientSession>()
                .prepare(GroupId(0), now)
                .unwrap()
                .is_none()
        );
        app.update();
        assert_eq!(
            server.try_receive(super::fixtures::receive_limits()),
            Err(ReceiveError::Empty)
        );
    }
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 2),
            update: ChunkUpdate::full(target),
        })
        .unwrap();
    app.update();
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
        client.adopt(GroupId(0), candidate, now).unwrap();
    }
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Installed {
            fact: NonZeroU64::new(3).unwrap(),
            batch: batch(sub, 2),
            discarded: Box::new([])
        }
    );
}

// 修复全量不续期，超时仍使用原清单或首个数据的等待起点。
#[test]
fn full_repair_does_not_extend_original_batch_deadline() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 1, 200);
    let wrong = ChunkBase {
        observed: at(0),
        revision: changed(&base, 1, 180).revision_id(),
    };
    let mut replica = established(now, limits(), &[base]);
    let old = Arc::clone(replica.confirmed());
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: ChunkUpdate::patch(&target, wrong).unwrap(),
            },
            now,
        )
        .unwrap();
    replica
        .receive_control(
            delta(subscription(), 2, 0, 1, &[key(0)]),
            now + Duration::from_secs(1),
        )
        .unwrap();
    assert!(
        replica
            .prepare(now + Duration::from_secs(2))
            .unwrap()
            .is_none()
    );
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: ChunkUpdate::full(target),
            },
            now + Duration::from_secs(4),
        )
        .unwrap();
    let candidate = replica
        .prepare(now + Duration::from_secs(4))
        .unwrap()
        .unwrap();
    assert_eq!(
        replica.adopt(candidate, now + limits().max_wait),
        Err(ReplicaError::TimedOut)
    );
    assert!(Arc::ptr_eq(replica.confirmed(), &old));
    assert_eq!(replica.stats().staged_chunks, 0);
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

// 缺基底等待中的修复目标不能被另一个全量目标替换。
#[test]
fn missing_base_repair_rejects_full_for_a_different_frozen_target() {
    let now = Instant::now();
    let base = baseline(0);
    let target = changed(&base, 1, 200);
    let wrong = ChunkBase {
        observed: at(0),
        revision: changed(&base, 1, 180).revision_id(),
    };
    let mut replica = established(now, limits(), std::slice::from_ref(&base));
    replica
        .receive_control(delta(subscription(), 2, 0, 1, &[key(0)]), now)
        .unwrap();
    replica
        .receive_chunk(
            ChunkResult {
                batch: batch(subscription(), 2),
                update: ChunkUpdate::patch(&target, wrong).unwrap(),
            },
            now,
        )
        .unwrap();
    assert!(replica.prepare(now).unwrap().is_none());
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
