//! 真实地形经服务端供给、确认副本和共享计算池成为客户端显示网格。

use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy_app::{App, Update};
use bevy_ecs::{prelude::ResMut, schedule::IntoScheduleConfigs};
use content::{PackSource, compile};
use host::{ServerConfig, ServerExitReason, ServerHandle, TickBudget, spawn_server};
use net::{LocalLimits, QueueLimits, local_connection};
use rayon::ThreadPoolBuilder;
use render::prepare_natural_mesh;
use replica::{
    ClientLimits, ClientSession, ClientSet, ConnectionStatus, GroupId, ReplicaLimits, SyncState,
    install_client,
};
use replication::{
    AuditLimits, CacheLimits, ConnectionEnd, ConnectionReceipt, InterestLimits, SessionLimits,
};
use space::{CHUNK_EDGE_U8, ChunkKey, ChunkRange, SpaceId};
use terrain_display::{DisplayBudget, DisplayGroupId, DisplayLimits, NaturalDisplay};
use voxel::Lookup;
use world::ResidencyLimits;
use world_state::{RunEpoch, WorldId, WorldRun};
use worldgen::{TerrainBindings, TerrainGenerator, TerrainParameters};

const GROUP: GroupId = GroupId(0);
const MOVEMENT_WAIT: Duration = Duration::from_secs(20);
fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}
fn adopt(mut session: ResMut<'_, ClientSession>) {
    let now = Instant::now();
    while let Some(candidate) = session.prepare(GROUP, now).unwrap() {
        session.adopt(GROUP, candidate, now).unwrap();
    }
}
fn display(mut display: ResMut<'_, NaturalDisplay>) {
    display
        .advance(DisplayBudget {
            results: 8,
            requests: 8,
        })
        .unwrap();
}
fn roots(x: i64) -> [ChunkKey; 2] {
    [-1, 0].map(|y| ChunkKey::new(SpaceId(1), [x, y, 0]).unwrap())
}
fn input_halo() -> u32 {
    u32::from(mesh::NATURAL_HALO).div_ceil(u32::from(CHUNK_EDGE_U8))
}
fn server_config(run: WorldRun) -> ServerConfig {
    ServerConfig {
        run,
        residency: ResidencyLimits {
            max_interest_work: count(256),
            max_in_flight: count(4),
            max_resident_chunks: count(256),
            max_resident_bytes: count(4_000_000),
        },
        generation_capacity: count(4),
        tick_interval: Duration::from_millis(1),
        tick: TickBudget {
            requests_per_connection: count(4),
            generation_results: count(4),
            generation_requests: count(4),
            sends_per_connection: count(16),
            evictions: count(32),
        },
        sessions: SessionLimits {
            interest: InterestLimits {
                max_display_radius: 1,
                max_retention_extra: 0,
                max_input_halo: input_halo(),
            },
            connections: count(1),
            subscriptions_per_connection: count(1),
            held_chunks_per_subscription: count(256),
            receive: net::ReceiveLimits {
                owned_bytes: count(4_000_000),
                construction_extra_bytes: 0,
            },
            audit: AuditLimits::for_capacity(count(256), Duration::from_secs(15)).unwrap(),
            cache: CacheLimits::for_capacity(count(256), Duration::from_secs(15)).unwrap(),
            pending_payload_bytes: count(4_000_000),
            batch_max_age: Duration::from_secs(15),
        },
    }
}
fn client_limits() -> ClientLimits {
    let replica = ReplicaLimits {
        pending_batches: count(4),
        chunks_per_batch: count(256),
        staged_chunks: count(256),
        staged_bytes: count(4_000_000),
        rebuild_bytes: count(4_000_000),
        confirmed_chunks: count(256),
        confirmed_bytes: count(4_000_000),
        max_wait: Duration::from_secs(15),
    };
    ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: count(1),
        pending_facts: count(64),
        pending_fact_bytes: count(1_000_000),
        receive: net::ReceiveLimits {
            owned_bytes: count(128 * 1024 * 1024),
            construction_extra_bytes: 0,
        },
        receive_control: count(8),
        receive_chunks: count(32),
        send_control: count(4),
        resync_attempts: count(2),
        replica,
    }
}
fn setup(run: WorldRun) -> (App, ServerHandle, Arc<TerrainGenerator>, ConnectionReceipt) {
    let pack = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let content = Arc::new(compile(&[pack]).unwrap());
    let generator = Arc::new(
        TerrainGenerator::new(
            Arc::clone(&content),
            TerrainParameters::default(),
            &TerrainBindings::default(),
        )
        .unwrap(),
    );
    let shared = Arc::new(ThreadPoolBuilder::new().num_threads(2).build().unwrap());
    let queue = QueueLimits {
        messages: count(32),
        bytes: count(4_000_000),
    };
    let (client, server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let host = spawn_server(
        server_config(run),
        Arc::clone(&generator),
        Arc::clone(&shared),
    )
    .unwrap();
    let receipt = host.acceptor().accept(server).unwrap();
    let session = receipt.session();
    let mut app = App::new();
    install_client(
        &mut app,
        ClientSession::new(run, content, session, client_limits(), client).unwrap(),
    )
    .unwrap();
    app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
    app.insert_resource(NaturalDisplay::new(
        run,
        Arc::clone(&shared),
        DisplayLimits {
            max_targets: count(8),
            max_in_flight: count(4),
            max_input_bytes: count(16_000_000),
            max_meshes: count(8),
            max_mesh_bytes: count(16_000_000),
            max_build_bytes: count(16_000_000),
        },
    ));
    app.add_systems(Update, display.after(ClientSet::Adopt));
    (app, host, generator, receipt)
}

fn confirmed(app: &App) -> &Arc<replica::ConfirmedView> {
    app.world()
        .resource::<ClientSession>()
        .replica(GROUP)
        .unwrap()
        .confirmed()
}

#[track_caller]
fn await_supply(
    app: &mut App,
    subscription: net::SubscriptionId,
    keys: &[ChunkKey],
    center: ChunkKey,
    cycle: usize,
    started: Instant,
) {
    loop {
        app.update();
        let session = app.world().resource::<ClientSession>();
        assert_eq!(session.status(), ConnectionStatus::Online);
        let replica = session.replica(GROUP).unwrap();
        if replica.state() == SyncState::Following
            && replica.confirmed().subscription() == subscription
            && replica.confirmed().len() == keys.len()
            && keys
                .iter()
                .all(|&key| matches!(replica.confirmed().snapshot(key), Lookup::Known(_)))
        {
            return;
        }
        assert!(
            started.elapsed() < MOVEMENT_WAIT,
            "真实区域供给护栏超限：cycle={cycle} center={center:?} elapsed={:?} expected={} confirmed={} state={:?} stats={:?}",
            started.elapsed(),
            keys.len(),
            replica.confirmed().len(),
            replica.state(),
            replica.stats(),
        );
        thread::sleep(Duration::from_millis(1));
    }
}

// 同一订阅移动后，完整确认邻域供给真实网格，生成与显示共用计算线程预算。
#[test]
fn moving_confirmed_neighborhoods_supply_real_meshes_on_shared_compute_pool() {
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(11)),
        epoch: RunEpoch::FIRST,
    };
    let (mut app, host, generator, receipt) = setup(run);
    let mut held = None;
    for (cycle, x) in [0, 2].into_iter().enumerate() {
        let center = roots(x)[1];
        let load = ChunkRange::around(center, u64::from(1 + input_halo()));
        let keys: Vec<_> = load.keys().collect();
        let subscription = app
            .world_mut()
            .resource_mut::<ClientSession>()
            .request(GROUP, center, 1, input_halo(), 0, 0)
            .unwrap();
        assert_eq!(subscription.serial(), NonZeroU64::MIN);
        // 同一次移动的供给与提取共用绝对护栏，阶段进展不续期。
        let started = Instant::now();
        let deadline = started + MOVEMENT_WAIT;
        await_supply(&mut app, subscription, &keys, center, cycle, started);
        let view = Arc::clone(confirmed(&app));
        assert_eq!(view.len(), keys.len());
        let session = app.world().resource::<ClientSession>();
        let approval = session.interest_approval(GROUP).unwrap();
        assert_eq!(approval.center(), center);
        assert_eq!(approval.required_input_halo(), input_halo());
        assert_eq!(approval.display_radius(), 1);
        let targets = roots(x);
        app.world_mut()
            .resource_mut::<NaturalDisplay>()
            .set_targets(DisplayGroupId(0), targets[0], &targets, Arc::clone(&view))
            .unwrap();
        loop {
            app.update();
            let display = app.world().resource::<NaturalDisplay>();
            assert!(
                display.fault().is_none(),
                "自然显示进入故障：cycle={cycle} center={center:?} fault={:?} stats={:?}",
                display.fault(),
                display.stats(),
            );
            if targets
                .iter()
                .all(|&target| matches!(display.displayed(target), Lookup::Known(_)))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "真实自然曲面护栏超限：cycle={cycle} center={center:?} elapsed={:?} stats={:?} targets={:?}",
                started.elapsed(),
                display.stats(),
                targets
                    .iter()
                    .map(|&key| (key, display.issue(key)))
                    .collect::<Vec<_>>(),
            );
            thread::sleep(Duration::from_millis(1));
        }
        let display = app.world().resource::<NaturalDisplay>();
        let mut triangles = 0;
        for root in roots(x) {
            let Lookup::Known(record) = display.displayed(root) else {
                panic!("已安装自然显示");
            };
            let geometry = record.mesh().surface().unwrap().geometry();
            assert!(record.mesh().sources().matches(|key| view.snapshot(key)));
            assert_eq!(record.mesh().sources().run_id(), run);
            assert_eq!(record.mesh().key(), root);
            triangles += geometry.indices().len() / 3;
            let asset = prepare_natural_mesh(geometry).unwrap();
            assert_eq!(asset.key(), root);
            assert_eq!(
                asset.mesh().indices().unwrap().len(),
                geometry.indices().len()
            );
        }
        assert!(triangles > 0);
        if cycle == 0 {
            let Lookup::Known(record) = display.displayed(roots(x)[0]) else {
                panic!("首个结果");
            };
            held = Some(record.clone());
        } else {
            assert!(matches!(
                display.displayed(roots(0)[0]),
                Lookup::NotResident
            ));
        }
    }
    let held = held.unwrap();
    let mesh = held.mesh().surface().unwrap();
    assert!(!mesh.geometry().indices().is_empty());
    let display = app.world_mut().remove_resource::<NaturalDisplay>().unwrap();
    assert!(display.shutdown().wait().unwrap().fault.is_none());
    let report = host.shutdown().wait().unwrap();
    assert!(matches!(report.reason, ServerExitReason::Stopped));
    assert!(matches!(receipt.end(), Some(ConnectionEnd::HostEnded)));
    assert_eq!(Arc::strong_count(&generator), 1);
}
