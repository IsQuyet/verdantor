use std::{
    collections::HashSet,
    num::{NonZeroU64, NonZeroUsize},
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

use edit::{EditCommand, EditContent, EditMode, EditShape, OpId, Precondition, SphereBrush};
use host::{DrainStatus, ServerExitReason, ServerHandle, spawn_persistent_server, spawn_server};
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

fn wait_for_outcome(client: &mut LocalClient, expected: OpId) -> EditOutcome {
    wait_for(|| {
        let mut applied = None;
        drain_controls(client, |message| {
            if let ServerControl::EditOutcome { op_id, outcome } = message
                && op_id == expected
            {
                applied = Some(outcome);
            }
        });
        applied
    })
}

fn wait_for_applied(client: &mut LocalClient, op: OpId) -> world_state::CommitPoint {
    let result = wait_for_outcome(client, op);
    let EditOutcome::Applied { at } = result else {
        panic!("编辑未生效：{result:?}")
    };
    at
}

fn wait_ticks(host: &ServerHandle, count: u64) {
    let target = host.completed_ticks() + count;
    wait_for(|| (host.completed_ticks() >= target).then_some(()));
}

fn edit_request(key: ChunkKey, version: u64, radius: u32, capacity: u64) -> InterestRequest {
    InterestRequest::new(
        InterestVersion::new(NonZeroU64::new(version).unwrap()),
        key,
        radius,
        0,
        0,
        0,
        InterestCapacity::new(capacity, capacity, capacity),
    )
}

fn subscribe_single(host: &ServerHandle, key: ChunkKey) -> (LocalClient, SubscriptionId) {
    let (client, server) = connection();
    subscribe_single_with(host, key, client, server)
}

fn subscribe_single_with(
    host: &ServerHandle,
    key: ChunkKey,
    mut client: LocalClient,
    server: net::LocalServer,
) -> (LocalClient, SubscriptionId) {
    let accepted = host.acceptor().accept(server).unwrap();
    let subscription = SubscriptionId::new(accepted.session(), NonZeroU64::MIN);
    client
        .try_send(ClientControl::Subscribe {
            subscription,
            request: edit_request(key, 1, 0, 1),
        })
        .unwrap();
    install_initial_range(&mut client, 1);
    (client, subscription)
}

// 双会话交错：后台前置拒绝若仍成立则返回原原因，另一会话解除时须重试并发布。
#[test]
fn a_frozen_precondition_rejection_is_retried_only_after_current_state_changes() {
    for remove_occupant in [false, true] {
        let (generator, _) = source(None, false);
        let stone = generator
            .content()
            .block_id("verdantor:stone_cube")
            .unwrap();
        let material = generator.content().natural_id("verdantor:rock").unwrap();
        let compute = pool(1);
        let mut config = server_config();
        config.sessions.connections = NonZeroUsize::new(2).unwrap();
        let host = spawn_server(config, generator, Arc::clone(&compute)).unwrap();
        let target = WorldPos::new(SpaceId(1), [12; 3]);
        let key = ChunkKey::containing(target);
        let (mut a, subscription) = subscribe_single(&host, key);
        let (mut b, _) = subscribe_single(&host, key);
        b.try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
        assert_eq!(
            wait_for_applied(&mut b, OpId::FIRST).seq(),
            CommitSeq::new(1)
        );

        let release = block_pool(&compute);
        a.try_send(ClientControl::SubmitEdit(EditCommand {
            op_id: OpId::FIRST,
            shape: EditShape::Sphere(SphereBrush::new(target, [0.5; 3], 5.0).unwrap()),
            mode: EditMode::FillSmooth(material),
            precondition: Precondition::Expect {
                pos: target,
                content: EditContent::Block(voxel::BlockId(0)),
            },
        }))
        .unwrap();
        let request = edit_request(key, 2, 0, 1);
        a.try_send(ClientControl::UpdateInterest {
            subscription,
            request,
        })
        .unwrap();
        wait_for_interest_while_blocked(&mut a, request.version());
        if remove_occupant {
            let op = OpId::FIRST.next().unwrap();
            b.try_send(ClientControl::SubmitEdit(EditCommand::remove_voxel(
                op,
                target,
                voxel::ColumnKind::Block,
                Precondition::None,
            )))
            .unwrap();
            assert_eq!(wait_for_applied(&mut b, op).seq(), CommitSeq::new(2));
        }
        wait_ticks(&host, 2);
        drop(release);
        if remove_occupant {
            assert_eq!(
                wait_for_applied(&mut a, OpId::FIRST).seq(),
                CommitSeq::new(3)
            );
        } else {
            assert_eq!(
                wait_for_outcome(&mut a, OpId::FIRST),
                EditOutcome::Rejected(net::EditRejectReason::PreconditionFailed)
            );
        }
        drop((a, b));
        assert!(matches!(
            host.shutdown().wait().unwrap().reason,
            ServerExitReason::Stopped
        ));
    }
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
    wait_ticks(&host, 3);
    assert_eq!(host.drain_status(), DrainStatus::Draining);
    drain_controls(&mut client, |message| {
        assert!(!matches!(message, ServerControl::EditOutcome { .. }));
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

// 排空期间新编辑被拒；取消后，同一连接可继续提交并获得首个提交号。
#[test]
fn cancelling_drain_restores_edit_admission() {
    let (generator, _) = source(None, false);
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let host = spawn_server(server_config(), generator, pool(1)).unwrap();
    let target = WorldPos::new(SpaceId(1), [12; 3]);
    let (mut client, _) = subscribe_single(&host, ChunkKey::containing(target));
    let submit = |client: &mut LocalClient, op| {
        client
            .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
                op,
                target,
                EditContent::Block(stone),
                Precondition::None,
            )))
            .unwrap();
    };
    host.begin_drain();
    wait_ticks(&host, 2);
    assert_eq!(host.drain_status(), DrainStatus::Drained);
    submit(&mut client, OpId::FIRST);
    assert_eq!(
        wait_for_outcome(&mut client, OpId::FIRST),
        EditOutcome::Rejected(net::EditRejectReason::Backpressure)
    );
    host.cancel_drain();
    let next = OpId::FIRST.next().unwrap();
    submit(&mut client, next);
    assert_eq!(wait_for_applied(&mut client, next).seq(), CommitSeq::new(1));
    assert_eq!(host.drain_status(), DrainStatus::Idle);
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 后台编辑在控制通道满时已经发布并保存；腾出通道后，生效回执先于第一个覆盖清单。
#[test]
fn deferred_edit_receipt_precedes_covering_manifest_after_control_backpressure() {
    let dir = tempfile::tempdir().unwrap();
    let id = WorldId::new(uuid::Uuid::from_u128(81));
    let (generator, _) = source(None, false);
    let material = generator.content().natural_id("verdantor:rock").unwrap();
    let opened = open_air_world(dir.path(), id, &generator, true);
    let mut config = server_config();
    config.run = opened.run;
    let compute = pool(1);
    let host = spawn_persistent_server(config, generator, Arc::clone(&compute), opened).unwrap();
    let center = WorldPos::new(SpaceId(1), [12; 3]);
    let key = ChunkKey::containing(center);
    let queue = net::QueueLimits {
        messages: NonZeroUsize::new(8).unwrap(),
        bytes: NonZeroUsize::new(1_000_000).unwrap(),
    };
    let (client, server) = net::local_connection(net::LocalLimits {
        requests: queue,
        control: net::QueueLimits {
            messages: NonZeroUsize::MIN,
            ..queue
        },
        chunks: queue,
    });
    let (mut client, subscription) = subscribe_single_with(&host, key, client, server);
    let release = block_pool(&compute);
    client
        .try_send(ClientControl::SubmitEdit(EditCommand {
            op_id: OpId::FIRST,
            shape: EditShape::Sphere(SphereBrush::new(center, [0.5; 3], 5.0).unwrap()),
            mode: EditMode::FillSmooth(material),
            precondition: Precondition::None,
        }))
        .unwrap();
    let request = edit_request(key, 2, 0, 1);
    client
        .try_send(ClientControl::UpdateInterest {
            subscription,
            request,
        })
        .unwrap();
    // 兴趣回执占唯一控制槽；保持客户端不收，等保存水位证明后台编辑已发布。
    wait_ticks(&host, 3);
    drop(release);
    wait_for(|| {
        (host.storage_status().unwrap().saved.point().seq() == CommitSeq::new(1)).then_some(())
    });
    wait_ticks(&host, 2);
    assert!(
        matches!(client.try_receive_control(receive_limits()).unwrap(),
        ServerControl::InterestResult(result) if result.processed_version() == request.version())
    );
    let mut applied = None;
    wait_for(|| {
        let mut covered = false;
        drain_controls(&mut client, |control| match control {
            ServerControl::EditOutcome {
                op_id,
                outcome: EditOutcome::Applied { at },
            } => {
                assert_eq!(op_id, OpId::FIRST);
                assert_eq!(at.seq(), CommitSeq::new(1));
                assert!(applied.replace(at).is_none());
            }
            ServerControl::Manifest(manifest)
                if manifest.change().target().seq() == CommitSeq::new(1) =>
            {
                assert_eq!(applied, Some(manifest.change().target()));
                assert!(manifest.required().contains(&key));
                covered = true;
            }
            _ => {}
        });
        covered.then_some(())
    });
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
