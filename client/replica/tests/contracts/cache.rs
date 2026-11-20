//! 连接候选缓存的有界报价、跨世代重绑定及逐项回退合同。

use std::{
    num::NonZeroU32,
    sync::Arc,
    time::{Duration, Instant},
};

use bevy_app::App;
use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use net::{
    BatchChange, BatchManifest, ChunkResult, ClientControl, LocalClient, LocalLimits, LocalServer,
    QueueLimits, ReceiveError, ServerControl, ServerTransport, SessionId, SubscriptionId,
    local_connection,
};
use replica::{
    AdoptOutcome, CacheError, CachedChunks, ClientCacheLimits, ClientLimits, ClientSession,
    ConnectionStatus, GroupId, ReplicaLimits, install_client,
};
use space::{RegionId, VoxelBox};
use voxel::{ChunkData, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    BrickChanges, ChunkSnapshot, ChunkUpdate, ColumnVersion, CommitPoint, CommitSeq, GenerationId,
    WorldRun,
};

use super::fixtures::{batch, count, key, run};

fn context() -> Arc<CompiledContent> {
    let source = PackSource::parse(
        &format!(r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"cache","dependencies":[]}}"#),
        r#"[
            {"operation":"define","id":"cache:rock","definition":{"kind":"natural"}},
            {"operation":"define","id":"cache:soil","definition":{"kind":"natural"}}
        ]"#,
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}

fn current_run() -> WorldRun {
    WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    }
}

fn limits() -> ClientLimits {
    let replica = ReplicaLimits {
        pending_batches: count(4),
        chunks_per_batch: count(8),
        staged_chunks: count(16),
        staged_bytes: count(2_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(8),
        confirmed_bytes: count(2_000_000),
        max_wait: Duration::from_secs(5),
    };
    ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: count(2),
        pending_facts: count(8),
        pending_fact_bytes: count(1_000_000),
        receive: net::ReceiveLimits {
            owned_bytes: count(128 * 1024 * 1024),
            construction_extra_bytes: 0,
        },
        receive_control: count(8),
        receive_chunks: count(8),
        send_control: count(8),
        resync_attempts: count(2),
        replica,
    }
}

fn snapshot(x: i64, material: u16) -> Arc<ChunkSnapshot> {
    Arc::new(ChunkSnapshot::baseline(
        run(),
        key(x),
        GenerationId::from_hash(blake3::hash(b"old generator")),
        ContentChunk::new(
            context(),
            ChunkData::uniform(VoxelSample {
                natural: NaturalSample::saturated(NaturalId(material)),
                ..VoxelSample::AIR
            }),
        )
        .unwrap(),
    ))
}

fn target(x: i64) -> ChunkSnapshot {
    ChunkSnapshot::new(
        key(x),
        GenerationId::from_hash(blake3::hash(b"current generator")),
        snapshot(x, 1).data().clone(),
        [ColumnVersion::from_commit(CommitSeq::new(3)); 3],
        CommitPoint::new(current_run(), CommitSeq::new(3)),
        BrickChanges::uniform(CommitSeq::new(3)),
    )
    .unwrap()
}

fn candidates(snapshots: &[Arc<ChunkSnapshot>]) -> CachedChunks {
    let mut budget = ClientCacheLimits::for_replica(limits().replica).unwrap();
    budget.entries_per_tick = count(1);
    budget.page_entries = NonZeroU32::new(2).unwrap();
    let mut cache = CachedChunks::new(run().world, context().id(), budget).unwrap();
    for snapshot in snapshots {
        cache.try_insert(Arc::clone(snapshot)).unwrap();
    }
    cache
}

fn connection() -> (LocalClient, LocalServer) {
    let queue = QueueLimits {
        messages: count(8),
        bytes: count(2_000_000),
    };
    local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    })
}

fn app(cache: CachedChunks) -> (App, LocalServer) {
    let (transport, server) = connection();
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(20)),
        limits(),
        transport,
    )
    .unwrap();
    client.import_cache(cache).unwrap();
    let mut app = App::new();
    install_client(&mut app, client).unwrap();
    (app, server)
}

fn request(app: &mut App) -> SubscriptionId {
    let bounds = VoxelBox::new(key(0).origin(), RegionId::from(key(1)).max_inclusive()).unwrap();
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request(GroupId(0), bounds, bounds, 0)
        .unwrap()
}

fn quoted_app(snapshots: &[Arc<ChunkSnapshot>]) -> (App, LocalServer, SubscriptionId) {
    let (mut app, mut server) = app(candidates(snapshots));
    let sub = request(&mut app);
    app.update();
    let ClientControl::CacheOffer { entries, .. } = server
        .try_receive(super::fixtures::receive_limits())
        .unwrap()
    else {
        panic!("报价");
    };
    let mut offset = 0;
    while offset < entries {
        server
            .try_send_control(ServerControl::CacheRead {
                offset,
                credit: NonZeroU32::new(2).unwrap(),
            })
            .unwrap();
        let mut page = None;
        for _ in 0..4 {
            app.update();
            if let Ok(message) = server.try_receive(super::fixtures::receive_limits()) {
                page = Some(message);
                break;
            }
        }
        let Some(ClientControl::CachePage { entries, .. }) = page else {
            panic!("报价页");
        };
        offset += u64::try_from(entries.len()).unwrap();
    }
    server
        .try_send_control(ServerControl::CacheReady { accepted: true })
        .unwrap();
    app.update();
    let ClientControl::Subscribe { subscription, .. } = server
        .try_receive(super::fixtures::receive_limits())
        .unwrap()
    else {
        panic!("订阅");
    };
    assert_eq!(subscription, sub);
    (app, server, sub)
}

fn manifest(sub: SubscriptionId) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(sub, 1),
            BatchChange::Snapshot {
                at: CommitPoint::new(current_run(), CommitSeq::new(3)),
            },
            vec![key(0), key(1)],
        )
        .unwrap(),
    )
}

// 首次订阅等待全部报价页确认，逐项工作预算和分页尾页都保持声明的完整清单。
#[test]
fn cache_quote_finishes_before_the_first_subscription_is_sent() {
    let (mut app, mut server) = app(candidates(&[
        snapshot(0, 1),
        snapshot(1, 1),
        snapshot(2, 1),
    ]));
    let sub = request(&mut app);
    app.update();
    let ClientControl::CacheOffer {
        world,
        content,
        entries,
        page_entries,
    } = server
        .try_receive(super::fixtures::receive_limits())
        .unwrap()
    else {
        panic!("缓存报价");
    };
    assert_eq!(
        (world, content, entries, page_entries.get()),
        (run().world, context().id(), 3, 2)
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_control(ServerControl::CacheRead {
            offset: 0,
            credit: NonZeroU32::new(2).unwrap(),
        })
        .unwrap();
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    app.update();
    let ClientControl::CachePage { offset, entries } = server
        .try_receive(super::fixtures::receive_limits())
        .unwrap()
    else {
        panic!("第一页");
    };
    assert_eq!(offset, 0);
    assert_eq!(
        entries.iter().map(|entry| entry.key).collect::<Vec<_>>(),
        [key(0), key(1)]
    );
    assert_eq!(entries[0].content, snapshot(0, 1).content_id());
    server
        .try_send_control(ServerControl::CacheRead {
            offset: 2,
            credit: NonZeroU32::new(2).unwrap(),
        })
        .unwrap();
    app.update();
    let ClientControl::CachePage { offset, entries } = server
        .try_receive(super::fixtures::receive_limits())
        .unwrap()
    else {
        panic!("尾页");
    };
    assert_eq!((offset, entries.len(), entries[0].key), (2, 1, key(2)));
    app.update();
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_control(ServerControl::CacheReady { accepted: true })
        .unwrap();
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .at(),
        None
    );
}

// 容量拒绝只放弃候选报价，既有需求继续建立正常订阅且不发送无人请求的报价页。
#[test]
fn declined_cache_quote_unblocks_the_original_subscription() {
    let (mut app, mut server) = app(candidates(&[snapshot(0, 1), snapshot(1, 1)]));
    let sub = request(&mut app);
    app.update();
    assert!(matches!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::CacheOffer { .. }
    ));
    server
        .try_send_control(ServerControl::CacheReady { accepted: false })
        .unwrap();
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    assert_eq!(
        app.world().resource::<ClientSession>().status(),
        ConnectionStatus::Online
    );
}

// 缓存目标可先于清单且重复到达，所有必要项到齐并实际采用前仍没有发布确认区域。
#[test]
fn cached_targets_remain_private_until_the_complete_batch_is_adopted() {
    let old = [snapshot(0, 1), snapshot(1, 1)];
    let (mut app, mut server, sub) = quoted_app(&old);
    let first = target(0);
    let second = target(1);
    let cached = ServerControl::CachedTarget {
        batch: batch(sub, 1),
        target: Box::new(ChunkUpdate::full(first.clone()).target().clone()),
    };
    server.try_send_control(cached.clone()).unwrap();
    server.try_send_control(cached).unwrap();
    app.update();
    server.try_send_control(manifest(sub)).unwrap();
    app.update();
    let now = Instant::now();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), now)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .at(),
        None
    );
    server
        .try_send_control(ServerControl::CachedTarget {
            batch: batch(sub, 1),
            target: Box::new(ChunkUpdate::full(second.clone()).target().clone()),
        })
        .unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    assert_eq!(client.replica(GroupId(0)).unwrap().confirmed().at(), None);
    let Lookup::Known(candidate_first) = candidate.view().held_snapshot(key(0)) else {
        panic!("缓存候选");
    };
    assert_eq!(candidate_first.revision_id(), first.revision_id());
    assert_eq!(candidate_first.changed_at(), first.changed_at());
    assert_eq!(candidate_first.generation(), first.generation());
    assert_eq!(candidate_first.brick_changes(), first.brick_changes());
    assert!(
        candidate_first
            .data()
            .data()
            .shares_column(old[0].data().data(), voxel::ColumnKind::Natural)
    );
    assert_eq!(
        client.adopt(GroupId(0), candidate, now),
        Ok(AdoptOutcome::Applied(batch(sub, 1)))
    );
    assert_eq!(client.replica(GroupId(0)).unwrap().confirmed().len(), 2);
    assert_eq!(old[0].changed_at().run(), run());
}

// 一项坏候选只请求该冻结目标的Full，已验证命中保留在同一完整候选中。
#[test]
fn one_wrong_cached_payload_falls_back_without_losing_other_verified_hits() {
    let good = snapshot(0, 1);
    let (mut app, mut server, sub) = quoted_app(&[Arc::clone(&good), snapshot(1, 2)]);
    let targets = [target(0), target(1)];
    server.try_send_control(manifest(sub)).unwrap();
    for target in &targets {
        server
            .try_send_control(ServerControl::CachedTarget {
                batch: batch(sub, 1),
                target: Box::new(ChunkUpdate::full(target.clone()).target().clone()),
            })
            .unwrap();
    }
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
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::MissingBase {
            batch: batch(sub, 1),
            key: key(1),
            target: targets[1].revision_id()
        }
    );
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .len(),
        0
    );
    server
        .try_send_chunk(ChunkResult {
            batch: batch(sub, 1),
            update: ChunkUpdate::full(targets[1].clone()),
        })
        .unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    let candidate = client.prepare(GroupId(0), now).unwrap().unwrap();
    let Lookup::Known(first) = candidate.view().held_snapshot(key(0)) else {
        panic!("保留命中");
    };
    assert!(
        first
            .data()
            .data()
            .shares_column(good.data().data(), voxel::ColumnKind::Natural)
    );
    let Lookup::Known(second) = candidate.view().held_snapshot(key(1)) else {
        panic!("补齐目标");
    };
    assert_eq!(second.revision_id(), targets[1].revision_id());
    assert_eq!(
        client.adopt(GroupId(0), candidate, now),
        Ok(AdoptOutcome::Applied(batch(sub, 1)))
    );
    assert_eq!(client.replica(GroupId(0)).unwrap().confirmed().len(), 2);
}

// 完全缺失的缓存也只形成该目标的修复义务，不将描述符当作空气或确认载荷。
#[test]
fn a_target_without_any_local_cache_waits_for_its_frozen_full() {
    let (transport, mut server) = connection();
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(21)),
        limits(),
        transport,
    )
    .unwrap();
    let bounds = VoxelBox::new(key(0).origin(), RegionId::from(key(0)).max_inclusive()).unwrap();
    let sub = client.request(GroupId(0), bounds, bounds, 0).unwrap();
    let mut app = App::new();
    install_client(&mut app, client).unwrap();
    app.update();
    server
        .try_receive(super::fixtures::receive_limits())
        .unwrap();
    let target = target(0);
    server
        .try_send_control(ServerControl::Manifest(
            BatchManifest::new(
                batch(sub, 1),
                BatchChange::Snapshot {
                    at: target.changed_at(),
                },
                vec![key(0)],
            )
            .unwrap(),
        ))
        .unwrap();
    server
        .try_send_control(ServerControl::CachedTarget {
            batch: batch(sub, 1),
            target: Box::new(ChunkUpdate::full(target.clone()).target().clone()),
        })
        .unwrap();
    app.update();
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .prepare(GroupId(0), Instant::now())
            .unwrap()
            .is_none()
    );
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::MissingBase {
            batch: batch(sub, 1),
            key: key(0),
            target: target.revision_id()
        }
    );
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .held_len(),
        0
    );
}

// 当前批次收到旧运行目标属于来源错误，不能降格成缺缓存修复。
#[test]
fn old_run_target_metadata_fails_instead_of_requesting_a_full_fallback() {
    let (mut app, mut server, sub) = quoted_app(&[snapshot(0, 1), snapshot(1, 1)]);
    let old_target = ChunkUpdate::full(snapshot(0, 1).as_ref().clone())
        .target()
        .clone();
    server
        .try_send_control(ServerControl::CachedTarget {
            batch: batch(sub, 1),
            target: Box::new(old_target),
        })
        .unwrap();
    app.update();
    assert!(matches!(
        app.world().resource::<ClientSession>().status(),
        ConnectionStatus::Failed(replica::ClientFault::Replica {
            error: replica::ReplicaError::SourceMismatch,
            ..
        })
    ));
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .replica(GroupId(0))
            .unwrap()
            .confirmed()
            .held_len(),
        0
    );
    assert!(matches!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty | ReceiveError::Disconnected)
    ));
}

// 首次请求之后导入的缓存会完整退还，不覆盖已经接纳的组或发送需求。
#[test]
fn rejected_cache_import_returns_the_complete_candidate_directory() {
    let (transport, _server) = connection();
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(22)),
        limits(),
        transport,
    )
    .unwrap();
    let bounds = VoxelBox::new(key(0).origin(), RegionId::from(key(0)).max_inclusive()).unwrap();
    let sub = client.request(GroupId(0), bounds, bounds, 0).unwrap();
    let cache = candidates(&[snapshot(0, 1), snapshot(1, 1)]);
    let bytes = cache.retained_bytes();
    let (error, returned) = client.import_cache(cache).unwrap_err();
    assert_eq!(error, CacheError::AlreadyActive);
    assert_eq!((returned.len(), returned.retained_bytes()), (2, bytes));
    assert_eq!(client.replica(GroupId(0)).unwrap().subscription(), sub);
    assert_eq!(client.status(), ConnectionStatus::Online);
}

// 其他世界的整个候选目录在请求前也会退还，单项内容解释错误不污染原缓存。
#[test]
fn cache_context_rejections_leave_the_original_candidates_owned_by_the_caller() {
    let payload = snapshot(0, 1);
    let budget = ClientCacheLimits::for_replica(limits().replica).unwrap();
    let mut foreign = CachedChunks::new(
        world_state::WorldId::new(uuid::Uuid::from_u128(99)),
        context().id(),
        budget,
    )
    .unwrap();
    let (error, returned) = foreign.try_insert(Arc::clone(&payload)).unwrap_err();
    assert_eq!(error, CacheError::SourceMismatch);
    assert!(Arc::ptr_eq(&returned, &payload));
    assert!(foreign.is_empty());
    let mut different_content =
        CachedChunks::new(run().world, compile(&[]).unwrap().id(), budget).unwrap();
    let (error, returned) = different_content
        .try_insert(Arc::clone(&payload))
        .unwrap_err();
    assert_eq!(error, CacheError::SourceMismatch);
    assert!(Arc::ptr_eq(&returned, &payload));
    assert!(different_content.is_empty());
    let (transport, _server) = connection();
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(24)),
        limits(),
        transport,
    )
    .unwrap();
    let bytes = foreign.retained_bytes();
    let (error, returned) = client.import_cache(foreign).unwrap_err();
    assert_eq!(error, CacheError::SourceMismatch);
    assert_eq!(returned.retained_bytes(), bytes);
    assert_eq!(client.group_count(), 0);
    assert_eq!(client.status(), ConnectionStatus::Online);
}

// 可靠控制队列背压不会丢失报价页，也不会提前发送订阅或重复推进页偏移。
#[test]
fn quote_page_survives_real_transport_backpressure() {
    let queue = QueueLimits {
        messages: count(1),
        bytes: count(2_000_000),
    };
    let (transport, mut server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let mut client = ClientSession::new(
        current_run(),
        context(),
        SessionId::new(uuid::Uuid::from_u128(23)),
        limits(),
        transport,
    )
    .unwrap();
    client
        .import_cache(candidates(&[snapshot(0, 1), snapshot(1, 1)]))
        .unwrap();
    let mut app = App::new();
    install_client(&mut app, client).unwrap();
    let sub = request(&mut app);
    app.update();
    server
        .try_send_control(ServerControl::CacheRead {
            offset: 0,
            credit: NonZeroU32::new(2).unwrap(),
        })
        .unwrap();
    for _ in 0..4 {
        app.update();
    }
    assert!(matches!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::CacheOffer { entries: 2, .. }
    ));
    app.update();
    let ClientControl::CachePage { offset, entries } = server
        .try_receive(super::fixtures::receive_limits())
        .unwrap()
    else {
        panic!("背压报价页");
    };
    assert_eq!((offset, entries.len()), (0, 2));
    assert_eq!(
        entries.iter().map(|entry| entry.key).collect::<Vec<_>>(),
        [key(0), key(1)]
    );
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(
        server.try_receive(super::fixtures::receive_limits()),
        Err(ReceiveError::Empty)
    );
    server
        .try_send_control(ServerControl::CacheReady { accepted: true })
        .unwrap();
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == sub)
    );
}

// 旧生命周期的缓存目标不能混入新订阅或重新激活已经取消的组。
#[test]
fn cached_targets_from_a_cancelled_subscription_are_stale() {
    let (mut app, mut server, old) = quoted_app(&[snapshot(0, 1), snapshot(1, 1)]);
    assert!(
        app.world_mut()
            .resource_mut::<ClientSession>()
            .cancel(GroupId(0))
    );
    app.update();
    assert_eq!(
        server
            .try_receive(super::fixtures::receive_limits())
            .unwrap(),
        ClientControl::Cancel(old)
    );
    let next = request(&mut app);
    assert!(next.serial() > old.serial());
    app.update();
    assert!(
        matches!(server.try_receive(super::fixtures::receive_limits()).unwrap(), ClientControl::Subscribe { subscription, .. } if subscription == next)
    );
    server
        .try_send_control(ServerControl::CachedTarget {
            batch: batch(old, 1),
            target: Box::new(ChunkUpdate::full(target(0)).target().clone()),
        })
        .unwrap();
    app.update();
    let mut client = app.world_mut().resource_mut::<ClientSession>();
    assert_eq!(client.status(), ConnectionStatus::Online);
    assert_eq!(client.replica(GroupId(0)).unwrap().subscription(), next);
    assert_eq!(client.replica(GroupId(0)).unwrap().stats().staged_chunks, 0);
    assert!(
        client
            .prepare(GroupId(0), Instant::now())
            .unwrap()
            .is_none()
    );
}
