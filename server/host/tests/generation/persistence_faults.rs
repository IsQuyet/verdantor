use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use edit::{EditCommand, EditContent, OpId, Precondition};
use host::{ServerExitReason, spawn_persistent_server};
use net::{
    ClientControl, ClientTransport, EditOutcome, EditRejectReason, InterestOutcome,
    InterestRejection, ReceiveError, ReceiveLimits, ServerControl, SubscriptionId,
};
use space::{ChunkKey, SpaceId, WorldPos};
use storage::{
    BaselineProvider, GeneratorSpec, NewWorld, SaveLimits, SaveProbe, SaveProbePoint, SavedSpace,
    StorageError, WorldStore,
};
use voxel::ChunkIndex;
use world_state::{CommitPoint, CommitSeq, GenerationId, UpdateResolution, WorldId};
use worldgen::Generator;

use super::support::{AirGenerator, connection, pool, request, server_config, source};

struct FaultAirProvider(Arc<AirGenerator>);

impl BaselineProvider for FaultAirProvider {
    fn generation(&self, space: SpaceId) -> Result<GenerationId, StorageError> {
        Ok(self.0.input_id(space))
    }

    fn baseline(&self, key: ChunkKey) -> Result<content::ContentChunk, StorageError> {
        let mut scratch = Vec::new();
        self.0
            .chunk(key, &mut scratch)
            .map_err(|(_, error)| StorageError::Baseline(error.to_string()))
    }
}

fn receive_limits() -> ReceiveLimits {
    ReceiveLimits {
        owned_bytes: NonZeroUsize::new(1_000_000).unwrap(),
        construction_extra_bytes: 0,
    }
}

fn open_with_probe(
    dir: &std::path::Path,
    world_id: WorldId,
    generator: &Arc<AirGenerator>,
    probe: Option<Arc<dyn SaveProbe>>,
) -> storage::OpenedWorld {
    let creation = probe.as_ref().map(|_| {
        let spec = GeneratorSpec::new("test-air-v1", b"air".to_vec()).unwrap();
        NewWorld {
            id: world_id,
            generator: spec.clone(),
            spaces: vec![SavedSpace {
                id: SpaceId(1),
                spec,
            }],
        }
    });
    let gen_clone = Arc::clone(generator);
    if let Some(probe) = probe {
        WorldStore::open_with_probe(
            dir,
            creation,
            Arc::clone(generator.content()),
            SaveLimits::default(),
            move |_, _, _| Ok(FaultAirProvider(gen_clone)),
            probe,
        )
        .unwrap()
    } else {
        WorldStore::open_or_create(
            dir,
            None,
            Arc::clone(generator.content()),
            SaveLimits::default(),
            move |_, _, _| Ok(FaultAirProvider(gen_clone)),
        )
        .unwrap()
    }
}

fn wait_for_snapshot(
    client: &mut net::LocalClient,
    target_key: ChunkKey,
) -> world_state::ChunkSnapshot {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match client.try_receive_chunk(receive_limits()) {
            Ok(chunk) => {
                if chunk.update.key() == target_key
                    && let UpdateResolution::Ready(snapshot) = chunk.update.resolve(None).unwrap()
                {
                    return snapshot;
                }
            }
            Err(ReceiveError::Empty) => {}
            Err(ReceiveError::Disconnected) => panic!("等待区域快照时服务端意外断开"),
            Err(error) => panic!("接收区域快照失败：{error:?}"),
        }
        loop {
            match client.try_receive_control(receive_limits()) {
                Ok(_) => {}
                Err(ReceiveError::Empty) => break,
                Err(ReceiveError::Disconnected) => panic!("等待区域快照时控制通道意外断开"),
                Err(error) => panic!("接收控制消息失败：{error:?}"),
            }
        }
        assert!(Instant::now() < deadline, "等待区域快照超时");
        thread::sleep(Duration::from_millis(2));
    }
}

fn connect_first_chunk(
    host: &host::ServerHandle,
    key: ChunkKey,
) -> (net::LocalClient, net::SessionId, world_state::ChunkSnapshot) {
    let (mut client, server) = connection();
    let receipt = host.acceptor().accept(server).unwrap();
    let session = receipt.session();
    let sub = SubscriptionId::new(session, NonZeroU64::MIN);
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub,
            request: request(key),
        })
        .unwrap();
    let snapshot = wait_for_snapshot(&mut client, key);
    (client, session, snapshot)
}

struct PauseConfirmation {
    entered: Mutex<bool>,
    released: Mutex<bool>,
    cv: Condvar,
    armed: AtomicBool,
}

impl SaveProbe for PauseConfirmation {
    fn at(&self, event: SaveProbePoint, _through: CommitPoint) -> Result<(), StorageError> {
        if event == SaveProbePoint::BeforeConfirmation && self.armed.swap(false, Ordering::AcqRel) {
            *self.entered.lock().unwrap() = true;
            self.cv.notify_all();
            let mut rel = self.released.lock().unwrap();
            while !*rel {
                rel = self.cv.wait(rel).unwrap();
            }
        }
        Ok(())
    }
}

struct FailOnceBeforeCommit(AtomicBool);

impl SaveProbe for FailOnceBeforeCommit {
    fn at(&self, event: SaveProbePoint, _through: CommitPoint) -> Result<(), StorageError> {
        if event == SaveProbePoint::BeforeCommit && self.0.swap(false, Ordering::AcqRel) {
            return Err(StorageError::Io(std::io::Error::other("模拟磁盘空间不足")));
        }
        Ok(())
    }
}

struct ReleaseOnDrop(Arc<PauseConfirmation>);

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        *self.0.released.lock().unwrap() = true;
        self.0.cv.notify_all();
    }
}

// BeforeConfirmation 暂停成功提交时加载另一区域，宿主保持在线并在确认后自动完成加载；
// 未登记空间的兴趣请求在接纳前被拒绝而不终止宿主。
#[test]
fn unconfirmed_read_defers_other_chunk_and_unregistered_space_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let world_id = WorldId::new(uuid::Uuid::from_u128(88));
    let (generator, _) = source(None, false);
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let probe = Arc::new(PauseConfirmation {
        entered: Mutex::new(false),
        released: Mutex::new(false),
        cv: Condvar::new(),
        armed: AtomicBool::new(true),
    });
    let opened = open_with_probe(
        dir.path(),
        world_id,
        &generator,
        Some(Arc::clone(&probe) as Arc<dyn SaveProbe>),
    );

    let mut config = server_config();
    config.run = opened.run;
    config.sessions.subscriptions_per_connection = NonZeroUsize::new(3).unwrap();
    let compute_pool = pool(1);
    let host = spawn_persistent_server(
        config,
        Arc::clone(&generator),
        Arc::clone(&compute_pool),
        opened,
    )
    .unwrap();

    let _release_guard = ReleaseOnDrop(Arc::clone(&probe));

    let target = WorldPos::new(SpaceId(1), [1, 1, 1]);
    let key1 = ChunkKey::containing(target);
    let key2 = ChunkKey::new(SpaceId(1), [2, 0, 0]).unwrap();
    let (mut client, session, _) = connect_first_chunk(&host, key1);

    let sub2 = SubscriptionId::new(session, NonZeroU64::new(2).unwrap());
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub2,
            request: request(ChunkKey::new(SpaceId(9), [0, 0, 0]).unwrap()),
        })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Ok(ServerControl::InterestResult(resp)) =
            client.try_receive_control(receive_limits())
            && resp.subscription() == sub2
        {
            assert!(matches!(
                resp.outcome(),
                InterestOutcome::Rejected(InterestRejection::InvalidRequest)
            ));
            break;
        }
        assert!(Instant::now() < deadline, "等待未登记空间拒绝响应超时");
        thread::sleep(Duration::from_millis(2));
    }

    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    let (entered, _) = probe
        .cv
        .wait_timeout_while(
            probe.entered.lock().unwrap(),
            Duration::from_secs(5),
            |entered| !*entered,
        )
        .unwrap();
    assert!(*entered, "等待 BeforeConfirmation 探针命中超时");
    drop(entered);

    let sub3 = SubscriptionId::new(session, NonZeroU64::new(3).unwrap());
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub3,
            request: request(key2),
        })
        .unwrap();
    wait_until(
        "等待暂缓加载槽位在确认前实际触发超时",
        || host.deferred_loads() > 0,
    );

    *probe.released.lock().unwrap() = true;
    probe.cv.notify_all();
    let snap2 = wait_for_snapshot(&mut client, key2);
    assert_eq!(snap2.key(), key2);
    assert_eq!(host.deferred_loads(), 0);
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

fn wait_until(msg: &str, mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !predicate() {
        assert!(Instant::now() < deadline, "{msg}");
        thread::sleep(Duration::from_millis(5));
    }
}

fn assert_reopened_blocks(
    dir: &std::path::Path,
    world_id: WorldId,
    mut config: host::ServerConfig,
    compute_pool: Arc<rayon::ThreadPool>,
    key: ChunkKey,
    positions: &[WorldPos],
    expected: voxel::BlockId,
) {
    let (generator2, _) = source(None, false);
    let opened2 = open_with_probe(dir, world_id, &generator2, None);
    assert_eq!(
        opened2.published.seq(),
        CommitSeq::new(positions.len() as u64)
    );
    config.run = opened2.run;
    let host2 = spawn_persistent_server(config, generator2, compute_pool, opened2).unwrap();
    let (client2, _, restored) = connect_first_chunk(&host2, key);
    for &pos in positions {
        assert_eq!(
            restored
                .data()
                .data()
                .get(ChunkIndex::containing(pos))
                .block,
            expected
        );
    }
    drop(client2);
    assert!(matches!(
        host2.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// BeforeCommit 保存故障后宿主暴露故障并拒绝新写，经 ServerHandle::retry_save 原批恢复落盘。
#[test]
fn save_fault_halts_writes_and_recovers_via_handle_retry() {
    let dir = tempfile::tempdir().unwrap();
    let world_id = WorldId::new(uuid::Uuid::from_u128(99));
    let (generator, _) = source(None, false);
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let opened = open_with_probe(
        dir.path(),
        world_id,
        &generator,
        Some(Arc::new(FailOnceBeforeCommit(AtomicBool::new(true)))),
    );

    let mut config = server_config();
    config.run = opened.run;
    let compute_pool = pool(1);
    let host = spawn_persistent_server(
        config,
        Arc::clone(&generator),
        Arc::clone(&compute_pool),
        opened,
    )
    .unwrap();

    let target = WorldPos::new(SpaceId(1), [2, 2, 2]);
    let key = ChunkKey::containing(target);
    let (mut client, _, _) = connect_first_chunk(&host, key);
    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    wait_until("等待保存故障暴露超时", || {
        host.storage_status()
            .is_some_and(|status| status.fault.is_some())
    });

    let op2 = OpId::FIRST.next().unwrap();
    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            op2,
            WorldPos::new(SpaceId(1), [3, 2, 2]),
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    wait_until("等待故障期编辑拒绝超时", || {
        if let Ok(ServerControl::EditOutcome { op_id, outcome }) =
            client.try_receive_control(receive_limits())
            && op_id == op2
        {
            assert_eq!(outcome, EditOutcome::Rejected(EditRejectReason::SaveFault));
            return true;
        }
        false
    });

    assert!(host.retry_save());
    wait_until("等待原批重试落盘超时", || {
        host.storage_status().is_some_and(|status| {
            status.fault.is_none() && status.saved.point().seq() == CommitSeq::new(1)
        })
    });
    let target2 = WorldPos::new(SpaceId(1), [3, 2, 2]);
    let op3 = op2.next().unwrap();
    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            op3,
            target2,
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    wait_until("等待恢复后第二笔编辑生效超时", || {
        matches!(
            client.try_receive_control(receive_limits()),
            Ok(ServerControl::EditOutcome {
                op_id,
                outcome: EditOutcome::Applied { .. },
            }) if op_id == op3
        )
    });
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert_reopened_blocks(
        dir.path(),
        world_id,
        config,
        compute_pool,
        key,
        &[target, target2],
        stone,
    );
}
