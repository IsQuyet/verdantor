use std::{num::NonZeroUsize, sync::Arc, thread, time::Duration};

use host::{ServerConfig, TickBudget};
use net::{LocalLimits, QueueLimits, ReceiveLimits};
use replica::{ClientLimits, ReplicaLimits};
use replication::{AuditLimits, CacheLimits, ConnectionReceipt, InterestLimits, SessionLimits};
use world_state::{RunEpoch, WorldId, WorldRun};
use worldgen::{TerrainBindings, TerrainGenerator, TerrainParameters};

use crate::{
    config::{ContentInput, Options, ThreadBudget, required_input_halo_chunks},
    connection::{ClientConnector, ConnectAttempt},
    startup::Integrated,
};

const MIB: usize = 1024 * 1024;

/// 使用真实内容、生成、传输与恢复装配，只缩短宿主冻结批次的存活期限。
pub(super) fn short_batch_integrated(
    options: &Options,
    batch_age: Duration,
) -> (Integrated, ConnectionReceipt) {
    let ContentInput::Packs(paths) = &options.content else {
        panic!("真实超时夹具使用源内容包");
    };
    let content =
        Arc::new(content_io::load_packs(paths, content_io::LoadLimits::default()).unwrap());
    let generator = Arc::new(
        TerrainGenerator::new(
            Arc::clone(&content),
            TerrainParameters::default(),
            &TerrainBindings::default(),
        )
        .unwrap(),
    );
    let threads = ThreadBudget::from_parallelism(thread::available_parallelism().unwrap());
    bevy::app::TaskPoolOptions::with_num_threads(threads.bevy).create_default_pools();
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads.shared)
            .build()
            .unwrap(),
    );
    let tasks = NonZeroUsize::new(threads.shared).unwrap();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::new_v4()),
        epoch: RunEpoch::FIRST,
    };
    let host = host::spawn_server(
        short_batch_config(run, tasks, batch_age),
        generator,
        Arc::clone(&pool),
    )
    .unwrap();
    let queue = QueueLimits {
        messages: count(64),
        bytes: count(32 * MIB),
    };
    let connector = ClientConnector::new(
        run,
        content,
        host.acceptor(),
        LocalLimits {
            requests: queue,
            control: queue,
            chunks: queue,
        },
        client_limits(),
        None,
    );
    let ConnectAttempt::Accepted(connection) = connector.accept(connector.begin()).unwrap() else {
        panic!("首次连接应接纳");
    };
    let receipt = connection.receipt.clone();
    let mut display = terrain_display::NaturalDisplay::new(
        run,
        pool,
        terrain_display::DisplayLimits {
            max_targets: count(options.view_distance.display_chunks()),
            max_in_flight: tasks,
            max_input_bytes: count(64 * MIB),
            max_build_bytes: count(128 * MIB),
            max_meshes: count(options.view_distance.display_chunks()),
            max_mesh_bytes: count(512 * MIB),
        },
    );
    display.set_mode(options.mesher).unwrap();
    (
        Integrated {
            connection: *connection,
            connector,
            display,
            host,
            threads,
        },
        receipt,
    )
}

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn short_batch_config(run: WorldRun, tasks: NonZeroUsize, batch_age: Duration) -> ServerConfig {
    let wait = Duration::from_secs(10);
    ServerConfig {
        run,
        residency: world::ResidencyLimits {
            max_interest_work: count(512),
            max_in_flight: tasks,
            max_resident_chunks: count(1024),
            max_resident_bytes: count(128 * MIB),
        },
        generation_capacity: tasks,
        tick_interval: Duration::from_millis(10),
        tick: TickBudget {
            requests_per_connection: count(8),
            generation_results: tasks,
            generation_requests: tasks,
            sends_per_connection: count(32),
            evictions: count(64),
        },
        sessions: SessionLimits {
            connections: count(2),
            subscriptions_per_connection: count(1),
            interest: InterestLimits {
                max_display_radius: 1,
                max_retention_extra: 8,
                max_input_halo: u32::from(required_input_halo_chunks()),
            },
            held_chunks_per_subscription: count(512),
            receive: receive_limits(),
            pending_payload_bytes: count(128 * MIB),
            batch_max_age: batch_age,
            audit: AuditLimits::for_capacity(count(512), wait).unwrap(),
            cache: CacheLimits::for_capacity(count(512), wait).unwrap(),
        },
    }
}

fn receive_limits() -> ReceiveLimits {
    ReceiveLimits {
        owned_bytes: count(128 * MIB),
        construction_extra_bytes: 0,
    }
}

fn client_limits() -> ClientLimits {
    let replica = ReplicaLimits {
        pending_batches: count(8),
        chunks_per_batch: count(512),
        staged_chunks: count(1024),
        staged_bytes: count(128 * MIB),
        rebuild_bytes: count(128 * MIB),
        confirmed_chunks: count(512),
        confirmed_bytes: count(128 * MIB),
        max_wait: Duration::from_secs(10),
    };
    ClientLimits {
        audit: replica::ClientAuditLimits::for_replica(replica).unwrap(),
        groups: count(1),
        pending_facts: count(8),
        pending_fact_bytes: count(MIB),
        receive: receive_limits(),
        receive_control: count(32),
        receive_chunks: count(64),
        send_control: count(8),
        resync_attempts: count(2),
        replica,
    }
}
