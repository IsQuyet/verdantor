use std::sync::Arc;

use bevy::prelude::*;
use net::{InterestApproval, ServerTransport};
use replica::{ClientSession, ClientSet};
use space::{ChunkKey, SpaceId};
use terrain_display::NaturalDisplay;

use crate::{
    config::{Options, ViewDistance},
    error::DemandError,
};

use super::super::{
    demand::update_targets,
    pipeline::adopt,
    state::{ClientRuntime, GROUP},
};

pub(super) fn empty_content() -> Arc<content::CompiledContent> {
    Arc::new(content::compile(&[]).unwrap())
}

pub(super) fn demand_state(max_targets: usize) -> (ClientSession, ClientRuntime, net::LocalServer) {
    demand_state_for_session(max_targets, net::SessionId::new(uuid::Uuid::from_u128(2)))
}

pub(super) fn demand_state_for_session(
    max_targets: usize,
    identity: net::SessionId,
) -> (ClientSession, ClientRuntime, net::LocalServer) {
    use replica::{ClientLimits, ReplicaLimits};
    use std::{num::NonZeroUsize, time::Duration};
    use world_state::{RunEpoch, WorldId, WorldRun};

    let count = |value| NonZeroUsize::new(value).unwrap();
    let threads = crate::config::ThreadBudget::from_parallelism(
        std::thread::available_parallelism().unwrap(),
    );
    bevy::app::TaskPoolOptions::with_num_threads(threads.bevy).create_default_pools();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let queues = net::QueueLimits {
        messages: count(16),
        bytes: count(1_000_000),
    };
    let (transport, server) = net::local_connection(net::LocalLimits {
        requests: queues,
        control: queues,
        chunks: queues,
    });
    let replica = ReplicaLimits {
        pending_batches: count(8),
        chunks_per_batch: count(128),
        staged_chunks: count(128),
        staged_bytes: count(1_000_000),
        rebuild_bytes: count(1_000_000),
        confirmed_chunks: count(128),
        confirmed_bytes: count(1_000_000),
        max_wait: Duration::from_secs(5),
    };
    let session = ClientSession::new(
        run,
        empty_content(),
        identity,
        ClientLimits {
            audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
            groups: count(1),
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
        },
        transport,
    )
    .unwrap();
    let display = NaturalDisplay::new(
        run,
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        ),
        terrain_display::DisplayLimits {
            max_targets: count(max_targets),
            max_in_flight: count(1),
            max_input_bytes: count(1_000_000),
            max_build_bytes: count(1_000_000),
            max_meshes: count(128),
            max_mesh_bytes: count(1_000_000),
        },
    );
    let mut options = Options::parse([]).unwrap().unwrap();
    options.view_distance = ViewDistance::new(16.0).unwrap();
    let (runtime, _completed) = ClientRuntime::new(display, &options);
    (session, runtime, server)
}

pub(super) fn demand_app(max_targets: usize) -> (App, net::LocalServer, space::Frame) {
    let (session, runtime, server) = demand_state(max_targets);
    let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let frame = space::Frame::from(center);
    let mut app = App::new();
    replica::install_client(&mut app, session).unwrap();
    app.insert_resource(runtime);
    app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
    (app, server, frame)
}

pub(super) fn run_demand(
    app: &mut App,
    frame: space::Frame,
    translation: Vec3,
) -> Result<(), DemandError> {
    use bevy::ecs::system::SystemState;

    let mut state =
        SystemState::<(ResMut<'_, ClientSession>, ResMut<'_, ClientRuntime>)>::new(app.world_mut());
    let (mut session, mut runtime) = state.get_mut(app.world_mut()).unwrap();
    let result = update_targets(&mut session, &mut runtime, frame, translation);
    state.apply(app.world_mut());
    result
}

pub(super) fn accepted_interest_result(
    subscription: net::SubscriptionId,
    request: net::InterestRequest,
    display_radius: u32,
) -> net::ServerControl {
    let approval = InterestApproval::from_request(
        subscription,
        request,
        display_radius,
        request.retention_extra(),
    )
    .unwrap();
    net::ServerControl::InterestResult(Box::new(
        net::InterestResponse::new(
            subscription,
            request,
            net::InterestOutcome::Accepted,
            Some(approval),
        )
        .unwrap(),
    ))
}

pub(super) fn receive_interest_request(
    server: &mut net::LocalServer,
) -> (net::SubscriptionId, net::InterestRequest) {
    match server.try_receive(receive_limits()).unwrap() {
        net::ClientControl::Subscribe {
            subscription,
            request,
        }
        | net::ClientControl::UpdateInterest {
            subscription,
            request,
        } => (subscription, request),
        other => panic!("观察需求控制消息无效：{other:?}"),
    }
}

pub(super) fn accept_interest(
    app: &mut App,
    server: &mut net::LocalServer,
    frame: space::Frame,
    translation: Vec3,
    subscription: net::SubscriptionId,
    request: net::InterestRequest,
    display_radius: u32,
) -> InterestApproval {
    let approval = InterestApproval::from_request(
        subscription,
        request,
        display_radius,
        request.retention_extra(),
    )
    .unwrap();
    server
        .try_send_control(accepted_interest_result(
            subscription,
            request,
            display_radius,
        ))
        .unwrap();
    app.update();
    run_demand(app, frame, translation).unwrap();
    assert_eq!(
        app.world()
            .resource::<ClientSession>()
            .interest_approval(GROUP),
        Some(approval)
    );
    approval
}

pub(super) fn send_empty_chunk_update(
    server: &mut net::LocalServer,
    batch: net::BatchId,
    run: world_state::WorldRun,
    key: ChunkKey,
) {
    use net::ServerTransport;
    use world_state::{ChunkSnapshot, GenerationId};

    server
        .try_send_chunk(net::ChunkResult {
            batch,
            update: world_state::ChunkUpdate::full(ChunkSnapshot::baseline(
                run,
                key,
                GenerationId::from_hash(blake3::hash(b"frozen client approval")),
                content::ContentChunk::new(
                    empty_content(),
                    voxel::ChunkData::uniform(voxel::VoxelSample::AIR),
                )
                .unwrap(),
            )),
        })
        .unwrap();
}

pub(super) fn receive_limits() -> net::ReceiveLimits {
    net::ReceiveLimits {
        owned_bytes: std::num::NonZeroUsize::new(128 * 1024 * 1024).unwrap(),
        construction_extra_bytes: 0,
    }
}

pub(super) fn confirmed_demand_state() -> (
    App,
    ClientRuntime,
    net::LocalServer,
    space::Frame,
    net::HoldingBoundary,
) {
    use net::{BatchChange, BatchId, BatchManifest, ClientControl, ServerControl};
    use std::num::NonZeroU64;

    let (mut session, mut runtime, mut server) = demand_state(128);
    let center = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let frame = space::Frame::from(center);
    update_targets(&mut session, &mut runtime, frame, Vec3::ZERO).unwrap();
    let at = world_state::CommitPoint::baseline(session.replica(GROUP).unwrap().run_id());
    let mut app = App::new();
    replica::install_client(&mut app, session).unwrap();
    app.insert_resource(runtime);
    app.add_systems(Update, adopt.in_set(ClientSet::Adopt));
    app.update();
    let (subscription, request) = receive_interest_request(&mut server);
    let approval = InterestApproval::from_request(
        subscription,
        request,
        request.display_radius(),
        request.retention_extra(),
    )
    .unwrap();
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    server
        .try_send_control(accepted_interest_result(
            subscription,
            request,
            request.display_radius(),
        ))
        .unwrap();
    server
        .try_send_control(ServerControl::Manifest(
            BatchManifest::new(batch, BatchChange::Snapshot { at }, approval, Vec::new()).unwrap(),
        ))
        .unwrap();
    app.update();
    run_demand(&mut app, frame, Vec3::ZERO).unwrap();
    app.update();
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::Installed { batch: installed, .. } if installed == batch
    ));
    let runtime = app.world_mut().remove_resource::<ClientRuntime>().unwrap();
    (
        app,
        runtime,
        server,
        frame,
        net::HoldingBoundary::new(batch, at),
    )
}
