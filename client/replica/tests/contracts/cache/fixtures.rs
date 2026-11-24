use std::{num::NonZeroU32, sync::Arc, time::Duration};

use bevy_app::App;
use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use net::{
    BatchChange, BatchManifest, ClientControl, LocalClient, LocalLimits, LocalServer, QueueLimits,
    ServerControl, ServerTransport, SessionId, SubscriptionId, local_connection,
};
use replica::{
    CachedChunks, ClientCacheLimits, ClientLimits, ClientSession, GroupId, ReplicaLimits,
    install_client,
};
use voxel::{ChunkData, NaturalId, NaturalSample, VoxelSample};
use world_state::{
    BrickChanges, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, WorldRun,
};

use super::super::fixtures::{approval, batch, count, key, receive_limits, run};

pub(super) fn context() -> Arc<CompiledContent> {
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

pub(super) fn current_run() -> WorldRun {
    WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    }
}

pub(super) fn limits() -> ClientLimits {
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

pub(super) fn snapshot(x: i64, material: u16) -> Arc<ChunkSnapshot> {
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

pub(super) fn target(x: i64) -> ChunkSnapshot {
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

pub(super) fn candidates(snapshots: &[Arc<ChunkSnapshot>]) -> CachedChunks {
    let mut budget = ClientCacheLimits::for_replica(limits().replica).unwrap();
    budget.entries_per_tick = count(1);
    budget.page_entries = NonZeroU32::new(2).unwrap();
    let mut cache = CachedChunks::new(run().world, context().id(), budget).unwrap();
    for snapshot in snapshots {
        cache.try_insert(Arc::clone(snapshot)).unwrap();
    }
    cache
}

pub(super) fn connection() -> (LocalClient, LocalServer) {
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

pub(super) fn app(cache: CachedChunks) -> (App, LocalServer) {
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

pub(super) fn request_single_chunk(app: &mut App, center: space::ChunkKey) -> SubscriptionId {
    app.world_mut()
        .resource_mut::<ClientSession>()
        .request(GroupId(0), center, 0, 0, 0, 0)
        .unwrap()
}

pub(super) fn quoted_app(snapshots: &[Arc<ChunkSnapshot>]) -> (App, LocalServer, SubscriptionId) {
    let (mut app, mut server) = app(candidates(snapshots));
    let sub = request_single_chunk(&mut app, key(0));
    app.update();
    let ClientControl::CacheOffer { entries, .. } = server.try_receive(receive_limits()).unwrap()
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
            if let Ok(message) = server.try_receive(receive_limits()) {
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
    let ClientControl::Subscribe { subscription, .. } =
        server.try_receive(receive_limits()).unwrap()
    else {
        panic!("订阅");
    };
    assert_eq!(subscription, sub);
    (app, server, sub)
}

pub(super) fn manifest(sub: SubscriptionId) -> ServerControl {
    ServerControl::Manifest(
        BatchManifest::new(
            batch(sub, 1),
            BatchChange::Snapshot {
                at: CommitPoint::new(current_run(), CommitSeq::new(3)),
            },
            approval(sub),
            vec![key(0), key(1)],
        )
        .unwrap(),
    )
}
