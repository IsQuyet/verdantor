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
use host::{DrainStatus, ServerExitReason, spawn_persistent_server};
use net::{
    ClientControl, ClientTransport, EditOutcome, ReceiveError, ReceiveLimits, ServerControl,
    SubscriptionId,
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

struct DrainAirProvider(Arc<AirGenerator>);

impl BaselineProvider for DrainAirProvider {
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

fn open_world(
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
            move |_, _, _| Ok(DrainAirProvider(gen_clone)),
            probe,
        )
        .unwrap()
    } else {
        WorldStore::open_or_create(
            dir,
            None,
            Arc::clone(generator.content()),
            SaveLimits::default(),
            move |_, _, _| Ok(DrainAirProvider(gen_clone)),
        )
        .unwrap()
    }
}

fn wait_until(msg: &str, mut predicate: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !predicate() {
        assert!(Instant::now() < deadline, "{msg}");
        thread::sleep(Duration::from_millis(5));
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

struct FailOnceAt {
    point: SaveProbePoint,
    armed: AtomicBool,
}

impl SaveProbe for FailOnceAt {
    fn at(&self, event: SaveProbePoint, _through: CommitPoint) -> Result<(), StorageError> {
        if event == self.point && self.armed.swap(false, Ordering::AcqRel) {
            return Err(StorageError::Io(std::io::Error::other("模拟刷新确认失败")));
        }
        Ok(())
    }
}

// BeforeConfirmation 故障期间，新订阅区块转为暂缓加载而不终止宿主；原批重试确认后自动恢复并送达快照。
#[test]
fn before_confirmation_fault_defers_load_and_recovers_on_retry() {
    let dir = tempfile::tempdir().unwrap();
    let world_id = WorldId::new(uuid::Uuid::from_u128(101));
    let (generator, _) = source(None, false);
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let probe = Arc::new(FailOnceAt {
        point: SaveProbePoint::BeforeConfirmation,
        armed: AtomicBool::new(true),
    });
    let opened = open_world(dir.path(), world_id, &generator, Some(probe));

    let mut config = server_config();
    config.run = opened.run;
    config.sessions.subscriptions_per_connection = NonZeroUsize::new(2).unwrap();
    let compute_pool = pool(1);
    let host =
        spawn_persistent_server(config, Arc::clone(&generator), compute_pool, opened).unwrap();

    let target = WorldPos::new(SpaceId(1), [1, 1, 1]);
    let key1 = ChunkKey::containing(target);
    let key2 = ChunkKey::new(SpaceId(1), [3, 0, 0]).unwrap();
    let (mut client, server) = connection();
    let receipt = host.acceptor().accept(server).unwrap();
    let session = receipt.session();
    client
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(session, NonZeroU64::MIN),
            request: request(key1),
        })
        .unwrap();
    let _ = wait_for_snapshot(&mut client, key1);

    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    wait_until("等待 BeforeConfirmation 保存故障暴露超时", || {
        host.storage_status()
            .is_some_and(|status| status.fault.is_some())
    });

    // 故障未确认期间订阅另一区块：SQLite 切点高于内存确认水位，加载必须转为 Deferred。
    client
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(session, NonZeroU64::new(2).unwrap()),
            request: request(key2),
        })
        .unwrap();
    wait_until("等待暂缓加载槽位出现超时", || {
        host.deferred_loads() > 0
    });

    // 发起原批重试成功后，暂缓区块自动恢复排队并送达客户端。
    assert!(host.retry_save());
    let snap2 = wait_for_snapshot(&mut client, key2);
    assert_eq!(snap2.key(), key2);
    assert_eq!(host.deferred_loads(), 0);
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

struct GatedFailOnce {
    entered: Mutex<bool>,
    released: Mutex<bool>,
    cv: Condvar,
    armed: AtomicBool,
}

impl SaveProbe for GatedFailOnce {
    fn at(&self, event: SaveProbePoint, _through: CommitPoint) -> Result<(), StorageError> {
        if event == SaveProbePoint::BeforeCommit && self.armed.swap(false, Ordering::AcqRel) {
            *self.entered.lock().unwrap() = true;
            self.cv.notify_all();
            let deadline = Instant::now() + Duration::from_secs(15);
            let mut rel = self.released.lock().unwrap();
            while !*rel {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                let (next, _) = self.cv.wait_timeout(rel, left).unwrap();
                rel = next;
            }
            return Err(StorageError::Io(std::io::Error::other(
                "模拟排空期首次写失败",
            )));
        }
        Ok(())
    }
}

struct ReleaseGated(Arc<GatedFailOnce>);

impl Drop for ReleaseGated {
    fn drop(&mut self) {
        *self.0.released.lock().unwrap() = true;
        self.0.cv.notify_all();
    }
}

fn assert_reopened_block(
    dir: &std::path::Path,
    world_id: WorldId,
    mut config: host::ServerConfig,
    compute_pool: Arc<rayon::ThreadPool>,
    target: WorldPos,
    stone: voxel::BlockId,
) {
    let key = ChunkKey::containing(target);
    let (generator2, _) = source(None, false);
    let opened2 = open_world(dir, world_id, &generator2, None);
    assert_eq!(opened2.published.seq(), CommitSeq::new(1));
    config.run = opened2.run;
    let host2 = spawn_persistent_server(config, generator2, compute_pool, opened2).unwrap();
    let (mut client2, server2) = connection();
    let receipt2 = host2.acceptor().accept(server2).unwrap();
    client2
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(receipt2.session(), NonZeroU64::MIN),
            request: request(key),
        })
        .unwrap();
    let restored = wait_for_snapshot(&mut client2, key);
    assert_eq!(
        restored
            .data()
            .data()
            .get(ChunkIndex::containing(target))
            .block,
        stone
    );
    drop(client2);
    assert!(matches!(
        host2.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}

// 关闭排空时才首次触发保存故障：begin_drain 先进入 Draining，排空期遇故障保留世界与原批，
// 经 retry_save 恢复为 Drained 后优雅关闭，重启读回已生效编辑。
#[test]
fn graceful_drain_keeps_world_alive_on_first_fault_and_commits_after_retry() {
    let dir = tempfile::tempdir().unwrap();
    let world_id = WorldId::new(uuid::Uuid::from_u128(102));
    let (generator, _) = source(None, false);
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let probe = Arc::new(GatedFailOnce {
        entered: Mutex::new(false),
        released: Mutex::new(false),
        cv: Condvar::new(),
        armed: AtomicBool::new(true),
    });
    let opened = open_world(
        dir.path(),
        world_id,
        &generator,
        Some(Arc::clone(&probe) as Arc<dyn SaveProbe>),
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
    // 释放守卫在 host 之后声明，确保断言失败展开时先唤醒探针再关闭宿主。
    let _release = ReleaseGated(Arc::clone(&probe));

    let target = WorldPos::new(SpaceId(1), [4, 2, 1]);
    let key = ChunkKey::containing(target);
    let (mut client, server) = connection();
    let receipt = host.acceptor().accept(server).unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(receipt.session(), NonZeroU64::MIN),
            request: request(key),
        })
        .unwrap();
    let _ = wait_for_snapshot(&mut client, key);

    // 提交编辑后立刻触发关闭排空，在门闩释放前先观测到 Draining 与无故障状态，再放行首次失败。
    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    wait_until("等待编辑权威生效回执超时", || {
        matches!(
            client.try_receive_control(receive_limits()),
            Ok(ServerControl::EditOutcome {
                op_id,
                outcome: EditOutcome::Applied { .. },
            }) if op_id == OpId::FIRST
        )
    });
    host.begin_drain();
    assert_eq!(host.drain_status(), DrainStatus::Draining);
    let (entered, _) = probe
        .cv
        .wait_timeout_while(
            probe.entered.lock().unwrap(),
            Duration::from_secs(5),
            |entered| !*entered,
        )
        .unwrap();
    assert!(*entered, "等待排空触发 BeforeCommit 门闩超时");
    drop(entered);
    assert_eq!(host.drain_status(), DrainStatus::Draining);
    assert!(
        host.storage_status()
            .is_some_and(|status| status.fault.is_none())
    );

    *probe.released.lock().unwrap() = true;
    probe.cv.notify_all();
    wait_until("等待关闭排空捕获首次保存故障超时", || {
        host.drain_status() == DrainStatus::Fault
    });
    assert!(
        host.storage_status()
            .is_some_and(|status| status.fault.is_some())
    );

    // 宿主与原待保存批次仍在位，重试后排空完成并可无损关闭。
    assert!(host.retry_save());
    wait_until("等待重试后排空完成超时", || {
        host.drain_status() == DrainStatus::Drained
    });
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
    assert_reopened_block(dir.path(), world_id, config, compute_pool, target, stone);
}
