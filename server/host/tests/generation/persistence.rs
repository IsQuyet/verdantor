use std::{
    num::NonZeroU64,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use edit::{EditCommand, EditContent, OpId, Precondition};
use host::{ServerExitReason, spawn_persistent_server};
use net::{
    ClientControl, ClientTransport, EditOutcome, ReceiveError, ReceiveLimits, ServerControl,
    SubscriptionId,
};
use space::{ChunkKey, SpaceId, WorldPos};
use storage::{
    BaselineProvider, GeneratorSpec, NewWorld, OpenedWorld, SaveLimits, SavedSpace, StorageError,
    WorldStore,
};
use voxel::{BlockId, ChunkIndex, ColumnKind};
use world_state::{CommitSeq, GenerationId, RunEpoch, UpdateResolution, WorldId};
use worldgen::Generator;

use super::support::{AirGenerator, connection, pool, request, server_config, source};

struct AirProvider(Arc<AirGenerator>);

impl BaselineProvider for AirProvider {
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

fn open_air_world(
    dir: &std::path::Path,
    world_id: WorldId,
    generator: &Arc<AirGenerator>,
    create: bool,
) -> OpenedWorld {
    let creation = create.then(|| {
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
    WorldStore::open_or_create(
        dir,
        creation,
        Arc::clone(generator.content()),
        SaveLimits::default(),
        move |_, _, _| Ok(AirProvider(gen_clone)),
    )
    .expect("打开测试存档应成功")
}

fn receive_limits() -> ReceiveLimits {
    ReceiveLimits {
        owned_bytes: std::num::NonZeroUsize::new(1_000_000).unwrap(),
        construction_extra_bytes: 0,
    }
}

fn wait_for_snapshot(
    client: &mut net::LocalClient,
    target_key: ChunkKey,
) -> world_state::ChunkSnapshot {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        while let Ok(chunk) = client.try_receive_chunk(receive_limits()) {
            if chunk.update.key() == target_key
                && let UpdateResolution::Ready(snapshot) = chunk.update.resolve(None).unwrap()
            {
                return snapshot;
            }
        }
        // 消费控制消息以免控制队列满阻塞供给。
        while !matches!(
            client.try_receive_control(receive_limits()),
            Err(ReceiveError::Empty)
        ) {}
        assert!(Instant::now() < deadline, "等待区域快照超时");
        thread::sleep(Duration::from_millis(2));
    }
}

fn wait_for_edit_and_watermark(
    client: &mut net::LocalClient,
    expected_op: OpId,
    expected_seq: CommitSeq,
) {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut applied = None;
    let mut watermark_covered = false;
    loop {
        while let Ok(control) = client.try_receive_control(receive_limits()) {
            match control {
                ServerControl::EditOutcome { op_id, outcome } if op_id == expected_op => {
                    let EditOutcome::Applied { at } = outcome else {
                        panic!("预期编辑成功，实际为 {outcome:?}");
                    };
                    assert_eq!(at.seq(), expected_seq);
                    applied = Some(at);
                }
                ServerControl::SavedWatermark(watermark) => {
                    if let Some(at) = applied
                        && watermark.covers(at).unwrap_or(false)
                    {
                        watermark_covered = true;
                    } else if watermark.point().seq().value() >= expected_seq.value() {
                        watermark_covered = true;
                    }
                }
                _ => {}
            }
        }
        while !matches!(
            client.try_receive_chunk(receive_limits()),
            Err(ReceiveError::Empty)
        ) {}
        if applied.is_some() && watermark_covered {
            return;
        }
        assert!(Instant::now() < deadline, "等待编辑回执与耐久水位超时");
        thread::sleep(Duration::from_millis(2));
    }
}

fn connect_and_fetch_snapshot(
    host: &host::ServerHandle,
    target_key: ChunkKey,
) -> (net::LocalClient, world_state::ChunkSnapshot) {
    let (mut client, server) = connection();
    let receipt = host.acceptor().accept(server).unwrap();
    let sub = SubscriptionId::new(receipt.session(), NonZeroU64::MIN);
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub,
            request: request(target_key),
        })
        .unwrap();
    let snapshot = wait_for_snapshot(&mut client, target_key);
    (client, snapshot)
}

// 持久化宿主完成放置落盘、优雅关闭后重开新世代，应恢复已保存方块并可继续编辑回基线。
#[test]
fn persistent_host_saves_and_restores_block_edits_across_restarts() {
    let dir = tempfile::tempdir().unwrap();
    let world_id = WorldId::new(uuid::Uuid::from_u128(77));
    let target = WorldPos::new(SpaceId(1), [3, 4, 5]);
    let target_key = ChunkKey::containing(target);
    let target_index = ChunkIndex::containing(target);
    let compute_pool = pool(1);

    // 世代 1：创建世界，放置石块并等待耐久水位覆盖后优雅关闭。
    let (generator, _) = source(None, false);
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .expect("基础内容含石块");
    let opened = open_air_world(dir.path(), world_id, &generator, true);
    assert_eq!(opened.run.epoch, RunEpoch::FIRST);
    let mut config = server_config();
    config.run = opened.run;
    let host = spawn_persistent_server(
        config,
        Arc::clone(&generator),
        Arc::clone(&compute_pool),
        opened,
    )
    .expect("启动持久化宿主成功");

    let (mut client, initial) = connect_and_fetch_snapshot(&host, target_key);
    assert_eq!(initial.data().data().get(target_index).block, BlockId(0));

    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    wait_for_edit_and_watermark(&mut client, OpId::FIRST, CommitSeq::new(1));
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));

    // 世代 2：重开同一目录，验证石块被恢复，随后移除并落盘。
    let (generator2, _) = source(None, false);
    let opened2 = open_air_world(dir.path(), world_id, &generator2, false);
    assert_eq!(opened2.run.epoch, RunEpoch::FIRST.next().unwrap());
    assert_eq!(opened2.published.seq(), CommitSeq::new(1));
    assert_eq!(opened2.saved.point().seq(), CommitSeq::new(1));
    config.run = opened2.run;
    let host2 = spawn_persistent_server(
        config,
        Arc::clone(&generator2),
        Arc::clone(&compute_pool),
        opened2,
    )
    .expect("重开持久化宿主成功");

    let (mut client2, restored) = connect_and_fetch_snapshot(&host2, target_key);
    assert_eq!(restored.data().data().get(target_index).block, stone);
    assert_eq!(restored.changed_at().seq(), CommitSeq::new(1));

    client2
        .try_send(ClientControl::SubmitEdit(EditCommand::remove_voxel(
            OpId::FIRST,
            target,
            ColumnKind::Block,
            Precondition::None,
        )))
        .unwrap();
    wait_for_edit_and_watermark(&mut client2, OpId::FIRST, CommitSeq::new(2));
    drop(client2);
    assert!(matches!(
        host2.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));

    // 世代 3：再次重开，确认移除已持久恢复为空方块。
    let (generator3, _) = source(None, false);
    let opened3 = open_air_world(dir.path(), world_id, &generator3, false);
    assert_eq!(opened3.published.seq(), CommitSeq::new(2));
    config.run = opened3.run;
    let host3 = spawn_persistent_server(config, generator3, compute_pool, opened3)
        .expect("第三次重开宿主成功");
    let (client3, restored3) = connect_and_fetch_snapshot(&host3, target_key);
    assert_eq!(restored3.data().data().get(target_index).block, BlockId(0));
    assert_eq!(restored3.changed_at().seq(), CommitSeq::new(2));
    drop(client3);
    assert!(matches!(
        host3.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
}
