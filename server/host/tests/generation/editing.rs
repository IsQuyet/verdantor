use std::{
    collections::HashSet,
    num::{NonZeroU64, NonZeroUsize},
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use edit::{EditCommand, EditMode, EditShape, OpId, Precondition, SphereBrush};
use host::{DrainStatus, ServerExitReason, spawn_persistent_server};
use net::{
    BatchManifest, ClientControl, ClientTransport, EditOutcome, InterestCapacity, InterestRequest,
    InterestVersion, LocalClient, ReceiveError, ServerControl, SubscriptionId,
};
use space::{ChunkKey, SpaceId, WorldPos};
use voxel::ChunkIndex;
use world_state::{CommitSeq, WorldId};
use worldgen::Generator;

use super::{
    persistence::{open_air_world, receive_limits},
    support::{Gate, Release, connection, pool, server_config, source},
};

fn wait_for<T>(mut f: impl FnMut() -> Option<T>) -> T {
    let start = Instant::now();
    loop {
        if let Some(value) = f() {
            return value;
        }
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "宿主编辑回归等待超时"
        );
        thread::yield_now();
    }
}

fn drain_controls(client: &mut LocalClient, mut read: impl FnMut(ServerControl)) {
    loop {
        match client.try_receive_control(receive_limits()) {
            Ok(control) => read(control),
            Err(ReceiveError::Empty) => break,
            Err(error) => panic!("编辑回归的控制流失败：{error}"),
        }
    }
}

fn install_initial_range(client: &mut LocalClient, expected: usize) {
    let mut installed = 0;
    let mut fact = 1;
    let mut manifest = None::<BatchManifest>;
    let mut keys = HashSet::new();
    wait_for(|| {
        drain_controls(client, |control| {
            if let ServerControl::Manifest(next) = control {
                assert!(manifest.replace(next).is_none());
            }
        });
        while let Ok(result) = client.try_receive_chunk(receive_limits()) {
            assert!(keys.insert((result.batch, result.update.key())));
        }
        let batch = manifest.as_ref()?;
        if !batch
            .required()
            .iter()
            .all(|&key| keys.contains(&(batch.id(), key)))
        {
            return None;
        }
        client
            .try_send(ClientControl::Installed {
                fact: NonZeroU64::new(fact).unwrap(),
                batch: batch.id(),
                discarded: Box::new([]),
            })
            .unwrap();
        installed += batch.required().len();
        keys.clear();
        manifest = None;
        fact += 1;
        (installed == expected).then_some(())
    });
}

fn block_pool(compute: &rayon::ThreadPool) -> Release {
    let gate = Arc::new(Gate::default());
    let release = Release(Arc::clone(&gate));
    let (sent, started) = mpsc::channel();
    compute.spawn(move || {
        sent.send(()).unwrap();
        gate.wait();
    });
    started.recv_timeout(Duration::from_secs(5)).unwrap();
    release
}

fn wait_for_interest_while_blocked(client: &mut LocalClient, version: InterestVersion) {
    wait_for(|| {
        let mut answered = false;
        drain_controls(client, |message| match message {
            ServerControl::InterestResult(result) if result.processed_version() == version => {
                assert_eq!(result.outcome(), net::InterestOutcome::Accepted);
                answered = true;
            }
            ServerControl::EditOutcome { .. } => panic!("后台尚未获得计算线程"),
            _ => {}
        });
        answered.then_some(())
    });
}

fn wait_for_applied(client: &mut LocalClient, expected: OpId) -> world_state::CommitPoint {
    wait_for(|| {
        let mut applied = None;
        drain_controls(client, |message| {
            if let ServerControl::EditOutcome { op_id, outcome } = message
                && op_id == expected
            {
                let EditOutcome::Applied { at } = outcome else {
                    panic!("笔刷失败：{outcome:?}")
                };
                applied = Some(at);
            }
        });
        applied
    })
}

// 计算池被门闩占用时，宿主仍处理兴趣请求；排空须等候跨区笔刷发布并确认，重开后两侧均有数据。
#[test]
fn cross_chunk_brush_yields_to_ticks_and_drain_waits_for_durable_results() {
    let dir = tempfile::tempdir().unwrap();
    let id = WorldId::new(uuid::Uuid::from_u128(80));
    let (generator, _) = source(None, false);
    let material = generator.content().natural_id("verdantor:rock").unwrap();
    let opened = open_air_world(dir.path(), id, &generator, true);
    let mut config = server_config();
    config.run = opened.run;
    config.sessions.interest.max_display_radius = 1;
    let hold = NonZeroUsize::new(8).unwrap();
    config.sessions.held_chunks_per_subscription = hold;
    config.sessions.audit =
        replication::AuditLimits::for_capacity(hold, config.sessions.batch_max_age).unwrap();
    let compute = pool(1);
    let host =
        spawn_persistent_server(config, Arc::clone(&generator), Arc::clone(&compute), opened)
            .unwrap();
    let center = WorldPos::new(SpaceId(1), [i64::MIN + 31, i64::MIN + 16, i64::MIN + 16]);
    let key = ChunkKey::containing(center);
    let (mut client, server) = connection();
    let receipt = host.acceptor().accept(server).unwrap();
    let subscription = SubscriptionId::new(receipt.session(), NonZeroU64::MIN);
    let request = |version| {
        InterestRequest::new(
            InterestVersion::new(NonZeroU64::new(version).unwrap()),
            key,
            1,
            0,
            0,
            0,
            InterestCapacity::new(8, 8, 8),
        )
    };
    client
        .try_send(ClientControl::Subscribe {
            subscription,
            request: request(1),
        })
        .unwrap();
    install_initial_range(&mut client, 8);

    let release = block_pool(&compute);
    client
        .try_send(ClientControl::SubmitEdit(EditCommand {
            op_id: OpId::FIRST,
            shape: EditShape::Sphere(SphereBrush::new(center, [0.5; 3], 5.0).unwrap()),
            mode: EditMode::FillSmooth(material),
            precondition: Precondition::None,
        }))
        .unwrap();
    client
        .try_send(ClientControl::UpdateInterest {
            subscription,
            request: request(2),
        })
        .unwrap();
    wait_for_interest_while_blocked(&mut client, request(2).version());
    host.begin_drain();
    wait_for(|| match host.drain_status() {
        DrainStatus::Draining => Some(()),
        DrainStatus::Drained => panic!("已接纳的编辑尚未准备"),
        _ => None,
    });
    drop(release);
    let published = wait_for_applied(&mut client, OpId::FIRST);
    assert_eq!(published.seq(), CommitSeq::new(1));
    wait_for(|| (host.drain_status() == DrainStatus::Drained).then_some(()));
    assert!(
        host.storage_status()
            .unwrap()
            .saved
            .covers(published)
            .unwrap()
    );
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));

    let mut reopened = open_air_world(dir.path(), id, &generator, false);
    assert_eq!(reopened.published.seq(), published.seq());
    for cell in [center, center.checked_offset([2, 0, 0]).unwrap()] {
        let key = ChunkKey::containing(cell);
        let data = reopened
            .load
            .load(
                key,
                generator.input_id(key.space()),
                generator.chunk(key, &mut Vec::new()).unwrap(),
            )
            .unwrap();
        assert_eq!(
            data.data()
                .data()
                .get(ChunkIndex::containing(cell))
                .natural
                .material(),
            material
        );
        assert_eq!(data.changed_at().seq(), published.seq());
    }
    reopened.store.shutdown().unwrap();
}
