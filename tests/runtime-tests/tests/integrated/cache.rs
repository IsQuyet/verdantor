use std::{
    num::NonZeroU32,
    sync::{Arc, atomic::Ordering},
    thread,
    time::{Duration, Instant},
};

use bevy_app::App;
use content::ContentChunk;
use host::{ServerConfig, ServerExitReason, spawn_server};
use net::SubscriptionId;
use replica::{
    AdoptOutcome, CachedChunks, ClientCacheLimits, ClientSession, ConfirmedView, ConnectionStatus,
};
use replication::{ConnectionEnd, ConnectionReceipt};
use space::{ChunkKey, SpaceId};
use voxel::{ChunkIndex, Lookup, VoxelSample};
use world_state::{ChunkSnapshot, ChunkUpdate, WorldRun};
use worldgen::{Generator, TerrainBindings, TerrainGenerator, TerrainParameters};

use super::{
    fixtures::{
        ASYNC_WAIT, CountedTerrain, VIEW_GROUP, await_view, bare_client, client, client_limits,
        config, confirmed, connection, count, interest_keys, pool, run, source, subscription,
    },
    transports::{CacheEvidence, CacheTransport},
};

fn cache_center() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

fn cache_keys() -> Vec<ChunkKey> {
    interest_keys(cache_center(), 1)
}

fn cache_limits() -> ClientCacheLimits {
    let mut limits = ClientCacheLimits::for_replica(client_limits().replica).unwrap();
    limits.entries_per_tick = count(1);
    limits.page_entries = NonZeroU32::MIN;
    limits
}

fn cache_config(world_run: WorldRun) -> ServerConfig {
    let mut config = config();
    config.run = world_run;
    config.residency.max_resident_bytes = count(4_000_000);
    config.sessions.pending_payload_bytes = count(4_000_000);
    config.sessions.cache.entries_per_tick_per_connection = count(1);
    config.sessions.cache.page_entries = NonZeroU32::MIN;
    config
}

struct CachePair {
    generator: Arc<CountedTerrain>,
    previous: App,
    current: App,
    handle: host::ServerHandle,
    evidence: Arc<CacheEvidence>,
    receipts: [ConnectionReceipt; 2],
}

fn cache_pair() -> CachePair {
    let mut generator = source(false);
    let terrain = Arc::get_mut(&mut generator).unwrap();
    terrain.base = TerrainGenerator::new(
        Arc::clone(terrain.content()),
        TerrainParameters {
            base_height: 16,
            relief: 0,
            caves: false,
            ..TerrainParameters::default()
        },
        &TerrainBindings::default(),
    )
    .unwrap();
    let (old_transport, old_server) = connection(8);
    let (new_transport, new_server) = connection(8);
    let evidence = Arc::new(CacheEvidence::default());
    let handle = spawn_server(cache_config(run()), Arc::clone(&generator), pool()).unwrap();
    let previous_receipt = handle.acceptor().accept(old_server).unwrap();
    let mut previous = client(
        old_transport,
        Arc::clone(generator.content()),
        subscription(previous_receipt.session(), 1),
    );
    let current_receipt = handle
        .acceptor()
        .accept(CacheTransport {
            inner: new_server,
            evidence: Arc::clone(&evidence),
        })
        .unwrap();
    let current = bare_client(
        new_transport,
        Arc::clone(generator.content()),
        run(),
        current_receipt.session(),
    );
    let sub = previous
        .world_mut()
        .resource_mut::<ClientSession>()
        .request(VIEW_GROUP, cache_center(), 1, 0, 0, 0)
        .unwrap();
    await_view(&mut previous, VIEW_GROUP, sub, &cache_keys());
    CachePair {
        generator,
        previous,
        current,
        handle,
        evidence,
        receipts: [previous_receipt, current_receipt],
    }
}

fn previous_run_cache() -> (Arc<CountedTerrain>, Arc<ConfirmedView>) {
    let CachePair {
        generator,
        previous,
        current,
        handle,
        ..
    } = cache_pair();
    let view = Arc::clone(confirmed(&previous));
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    drop(current);
    drop(previous);
    (generator, view)
}

struct CacheConnection {
    app: App,
    handle: host::ServerHandle,
    evidence: Arc<CacheEvidence>,
    subscription: SubscriptionId,
    receipt: ConnectionReceipt,
}

fn cache_connection(generator: Arc<CountedTerrain>, world_run: WorldRun) -> CacheConnection {
    let (transport, server) = connection(8);
    let evidence = Arc::new(CacheEvidence::default());
    let content = Arc::clone(generator.content());
    let handle = spawn_server(cache_config(world_run), generator, pool()).unwrap();
    let receipt = handle
        .acceptor()
        .accept(CacheTransport {
            inner: server,
            evidence: Arc::clone(&evidence),
        })
        .unwrap();
    let subscription = subscription(receipt.session(), 1);
    let app = bare_client(transport, content, world_run, receipt.session());
    CacheConnection {
        app,
        handle,
        evidence,
        subscription,
        receipt,
    }
}

fn corrupted_cache(snapshot: &ChunkSnapshot) -> Arc<ChunkSnapshot> {
    let mut editor = snapshot.data().data().edit();
    editor.set_block(
        ChunkIndex::from_coords([0, 31, 0]).unwrap(),
        voxel::BlockId(1),
    );
    Arc::new(
        ChunkSnapshot::new(
            snapshot.key(),
            snapshot.generation(),
            ContentChunk::new(Arc::clone(snapshot.data().content()), editor.finish()).unwrap(),
            snapshot.column_versions(),
            snapshot.changed_at(),
            snapshot.brick_changes().clone(),
        )
        .unwrap(),
    )
}

#[track_caller]
fn await_cache_install(app: &mut App, evidence: &CacheEvidence, batch: net::BatchId) {
    let started = Instant::now();
    let deadline = started + ASYNC_WAIT;
    let installed = || evidence.installed.lock().unwrap().contains(&batch);
    while !installed() {
        app.update();
        assert_eq!(
            app.world().resource::<ClientSession>().status(),
            ConnectionStatus::Online
        );
        if installed() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "缓存采用回执护栏超限：site={} elapsed={:?} batch={batch:?} installed={:?}",
            std::panic::Location::caller(),
            started.elapsed(),
            evidence.installed.lock().unwrap(),
        );
        thread::sleep(Duration::from_millis(1));
    }
}

// 重启后仅用缓存载荷重建当前世代目标，每批候选在显式采用前保持原确认视图。
#[test]
fn restarted_server_rebinds_cached_payloads_before_atomic_adoption() {
    let (generator, previous) = previous_run_cache();
    let original = previous
        .chunks()
        .map(|chunk| (chunk.key(), chunk.revision_id()))
        .collect::<Vec<_>>();
    let world_run = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    let mut cache =
        CachedChunks::new(world_run.world, generator.content().id(), cache_limits()).unwrap();
    for snapshot in previous.chunks() {
        cache.try_insert(Arc::new(snapshot.clone())).unwrap();
    }
    let Lookup::Known(surface) = previous.snapshot(cache_center()) else {
        panic!("缓存中心的真实地表块");
    };
    let sample = surface.data().data().get(ChunkIndex::new(0).unwrap());
    assert_ne!(sample.natural.material(), voxel::NaturalId(0));
    let CacheConnection {
        mut app,
        handle,
        evidence,
        subscription: sub,
        receipt,
    } = cache_connection(generator, world_run);
    {
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        client.import_cache(cache).unwrap();
        assert_eq!(
            client
                .request(VIEW_GROUP, cache_center(), 1, 0, 0, 0)
                .unwrap(),
            sub
        );
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut batches = Vec::new();
    while confirmed(&app).len() != cache_keys().len() {
        let before = Arc::clone(confirmed(&app));
        app.update();
        assert!(Arc::ptr_eq(&before, confirmed(&app)));
        let mut client = app.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.status(), ConnectionStatus::Online);
        if let Some(candidate) = client.prepare(VIEW_GROUP, Instant::now()).unwrap() {
            let batch = candidate.id();
            assert!(Arc::ptr_eq(
                &before,
                client.replica(VIEW_GROUP).unwrap().confirmed()
            ));
            assert!(candidate.view().len() > before.len());
            assert!(candidate.view().len() <= cache_keys().len());
            assert!(!evidence.installed.lock().unwrap().contains(&batch));
            assert!(evidence.transfers.lock().unwrap().is_empty());
            assert_eq!(
                client.adopt(VIEW_GROUP, candidate, Instant::now()).unwrap(),
                AdoptOutcome::Applied(batch)
            );
            batches.push(batch);
        }
        assert!(Instant::now() < deadline, "缓存目标未形成完整候选");
        thread::sleep(Duration::from_millis(1));
    }
    await_cache_install(&mut app, &evidence, *batches.last().unwrap());
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(
        evidence.installed.lock().unwrap().as_slice(),
        batches.as_slice()
    );
    assert_eq!(evidence.pages.load(Ordering::Acquire), cache_keys().len());
    let targets = evidence.targets.lock().unwrap();
    assert_eq!(targets.len(), cache_keys().len());
    for (target_batch, target) in targets.iter() {
        assert!(batches.contains(target_batch));
        let Lookup::Known(snapshot) = confirmed(&app).snapshot(target.key()) else {
            panic!("缓存目标未采用")
        };
        assert_eq!(snapshot.changed_at().run(), world_run);
        assert_eq!(ChunkUpdate::full(snapshot.clone()).target(), target);
        let Lookup::Known(old) = previous.snapshot(target.key()) else {
            panic!("原缓存")
        };
        assert_eq!(old.changed_at().run(), run());
        assert_ne!(old.revision_id(), snapshot.revision_id());
        assert_eq!(old.content_id(), snapshot.content_id());
    }
    drop(targets);
    for (key, revision) in original {
        let Lookup::Known(snapshot) = previous.snapshot(key) else {
            panic!("原缓存")
        };
        assert_eq!(snapshot.revision_id(), revision);
    }
    assert!(evidence.transfers.lock().unwrap().is_empty());
    assert!(evidence.repairs.lock().unwrap().is_empty());
}

// 同宿主新会话保留已验证命中，坏缓存只为该冻结目标回退一次 Full，整批统一采用。
#[test]
fn a_new_session_repairs_only_the_corrupted_cache_entry_in_the_frozen_batch() {
    let CachePair {
        previous,
        mut current,
        handle,
        evidence,
        receipts,
        ..
    } = cache_pair();
    let old = Arc::clone(confirmed(&previous));
    let damaged = cache_center();
    let Lookup::Known(original) = old.snapshot(damaged) else {
        panic!("原缓存")
    };
    let corrupt = corrupted_cache(original);
    assert_ne!(corrupt.content_id(), original.content_id());
    *evidence.replace_claim.lock().unwrap() = Some((damaged, original.content_id()));
    let mut cache =
        CachedChunks::new(run().world, original.data().content().id(), cache_limits()).unwrap();
    for snapshot in old.chunks() {
        let cached = if snapshot.key() == damaged {
            Arc::clone(&corrupt)
        } else {
            Arc::new(snapshot.clone())
        };
        cache.try_insert(cached).unwrap();
    }
    let sub = subscription(receipts[1].session(), 1);
    {
        let mut client = current.world_mut().resource_mut::<ClientSession>();
        client.import_cache(cache).unwrap();
        assert_eq!(
            client
                .request(VIEW_GROUP, cache_center(), 1, 0, 0, 0)
                .unwrap(),
            sub
        );
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    let candidate = loop {
        current.update();
        let mut client = current.world_mut().resource_mut::<ClientSession>();
        assert_eq!(client.status(), ConnectionStatus::Online);
        assert_eq!(client.replica(VIEW_GROUP).unwrap().confirmed().at(), None);
        if let Some(candidate) = client.prepare(VIEW_GROUP, Instant::now()).unwrap() {
            break candidate;
        }
        assert!(Instant::now() < deadline, "单项缓存回退未形成完整候选");
        thread::sleep(Duration::from_millis(1));
    };
    let batch = candidate.id();
    assert_eq!(candidate.view().len(), cache_keys().len());
    assert!(evidence.installed.lock().unwrap().is_empty());
    assert_eq!(
        current
            .world_mut()
            .resource_mut::<ClientSession>()
            .adopt(VIEW_GROUP, candidate, Instant::now())
            .unwrap(),
        AdoptOutcome::Applied(batch)
    );
    await_cache_install(&mut current, &evidence, batch);
    let report = handle.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(
        receipts
            .iter()
            .all(|receipt| matches!(receipt.end(), Some(ConnectionEnd::HostEnded)))
    );
    let repaired = (batch, damaged, original.revision_id());
    assert_eq!(evidence.repairs.lock().unwrap().as_slice(), [repaired]);
    assert_eq!(evidence.transfers.lock().unwrap().as_slice(), [repaired]);
    assert_eq!(evidence.installed.lock().unwrap().as_slice(), [batch]);
    assert_eq!(evidence.pages.load(Ordering::Acquire), cache_keys().len());
    let targets = evidence.targets.lock().unwrap();
    assert_eq!(targets.len(), cache_keys().len());
    for (target_batch, target) in targets.iter() {
        assert_eq!(*target_batch, batch);
        assert_eq!(target_batch.subscription(), sub);
        let Lookup::Known(snapshot) = confirmed(&current).snapshot(target.key()) else {
            panic!("新确认区域")
        };
        assert_eq!(ChunkUpdate::full(snapshot.clone()).target(), target);
        let Lookup::Known(previous) = old.snapshot(target.key()) else {
            panic!("旧确认区域")
        };
        assert_eq!(snapshot.revision_id(), previous.revision_id());
    }
    drop(targets);
    let corrupted_index = ChunkIndex::from_coords([0, 31, 0]).unwrap();
    assert_eq!(
        original.data().data().get(corrupted_index),
        VoxelSample::AIR
    );
    assert_eq!(
        confirmed(&previous).subscription(),
        subscription(receipts[0].session(), 1)
    );
}
