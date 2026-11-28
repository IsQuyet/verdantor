use std::{
    num::{NonZeroU64, NonZeroUsize},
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
use world_state::{
    ChunkSnapshot, ChunkUpdateKind, CommitPoint, CommitSeq, GenerationId, RunEpoch,
    UpdateResolution, WorldId,
};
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

pub(super) fn open_air_world(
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

pub(super) fn receive_limits() -> ReceiveLimits {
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

struct AdoptedChunk {
    snapshot: ChunkSnapshot,
    at: CommitPoint,
    kind: ChunkUpdateKind,
    masks: [u64; 3],
}

fn adopt_single_chunk(
    client: &mut net::LocalClient,
    key: ChunkKey,
    next_fact: &mut u64,
    baseline: Option<&AdoptedChunk>,
    wait_saved: bool,
) -> AdoptedChunk {
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut manifest = None::<net::BatchManifest>;
    let mut packet = None::<net::ChunkResult>;
    let mut saved = None;
    loop {
        loop {
            let control = match client.try_receive_control(receive_limits()) {
                Ok(control) => control,
                Err(ReceiveError::Empty) => break,
                Err(error) => panic!("区域 {key:?} 控制接收失败：{error}"),
            };
            match control {
                ServerControl::Manifest(next) => assert!(manifest.replace(next).is_none()),
                ServerControl::SavedWatermark(next) => saved = Some(next),
                ServerControl::InterestResult(result) => {
                    assert_eq!(
                        result.outcome(),
                        net::InterestOutcome::Accepted,
                        "{result:?}"
                    );
                }
                ServerControl::EditOutcome { outcome, .. } => {
                    assert!(
                        matches!(outcome, EditOutcome::Applied { .. }),
                        "{outcome:?}"
                    );
                }
                _ => {}
            }
        }
        while let Ok(result) = client.try_receive_chunk(receive_limits()) {
            assert!(packet.replace(result).is_none());
        }
        if manifest
            .as_ref()
            .is_some_and(|value| value.required().is_empty())
        {
            assert!(packet.is_none());
            acknowledge(client, next_fact, manifest.take().unwrap().id());
        }
        if let (Some(manifest), Some(packet)) = (&manifest, &packet) {
            let at = manifest.change().target();
            if !wait_saved || saved.is_some_and(|mark| mark.covers(at) == Ok(true)) {
                assert_eq!(packet.batch, manifest.id());
                assert_eq!(manifest.required(), [key]);
                let base = baseline.map(|old| (&old.snapshot, old.at));
                let UpdateResolution::Ready(snapshot) = packet.update.resolve(base).unwrap() else {
                    panic!("必须收到可解析的区域结果");
                };
                assert_eq!(snapshot.key(), key);
                acknowledge(client, next_fact, manifest.id());
                return AdoptedChunk {
                    snapshot,
                    at,
                    kind: packet.update.kind(),
                    masks: packet.update.masks(),
                };
            }
        }
        assert!(
            Instant::now() < deadline,
            "等待区域 {key:?} 的采用批次超时：清单 {manifest:?}，载荷 {}",
            packet.is_some()
        );
        thread::sleep(Duration::from_millis(2));
    }
}

fn acknowledge(client: &mut net::LocalClient, next_fact: &mut u64, batch: net::BatchId) {
    client
        .try_send(ClientControl::Installed {
            fact: NonZeroU64::new(*next_fact).unwrap(),
            batch,
            discarded: Box::new([]),
        })
        .unwrap();
    *next_fact += 1;
}

fn move_interest(client: &mut net::LocalClient, sub: SubscriptionId, key: ChunkKey, version: u64) {
    client
        .try_send(ClientControl::UpdateInterest {
            subscription: sub,
            request: net::InterestRequest::new(
                net::InterestVersion::new(NonZeroU64::new(version).unwrap()),
                key,
                0,
                0,
                0,
                0,
                request(key).capacity(),
            ),
        })
        .unwrap();
}

fn edit_and_adopt(
    client: &mut net::LocalClient,
    next_fact: &mut u64,
    command: EditCommand,
    previous: &AdoptedChunk,
) -> AdoptedChunk {
    client.try_send(ClientControl::SubmitEdit(command)).unwrap();
    adopt_single_chunk(
        client,
        previous.snapshot.key(),
        next_fact,
        Some(previous),
        true,
    )
}

// 单槽持久宿主卸载含多列不同版本的 Chunk；方块回基线后重载仍可用原快照解空补丁。
#[test]
fn persistent_host_can_evict_an_edited_chunk_and_reenter_with_exact_patch() {
    let dir = tempfile::tempdir().unwrap();
    let (generator, _) = source(None, false);
    let opened = open_air_world(
        dir.path(),
        WorldId::new(uuid::Uuid::from_u128(79)),
        &generator,
        true,
    );
    let mut config = server_config();
    config.run = opened.run;
    config.residency.max_resident_chunks = NonZeroUsize::MIN;
    let held = NonZeroUsize::new(2).unwrap();
    config.sessions.held_chunks_per_subscription = held;
    config.sessions.audit =
        replication::AuditLimits::for_capacity(held, config.sessions.batch_max_age).unwrap();
    let stone = generator
        .content()
        .block_id("verdantor:stone_cube")
        .unwrap();
    let water = generator
        .content()
        .liquid_id(&content::LiquidState {
            kind: content::StableName::new("verdantor:water").unwrap(),
            form: content::LiquidForm::Source,
        })
        .unwrap();
    let host = spawn_persistent_server(config, generator, pool(1), opened).unwrap();
    let target = WorldPos::new(SpaceId(1), [3, 4, 5]);
    let water_target = WorldPos::new(SpaceId(1), [20, 21, 22]);
    let key = ChunkKey::containing(target);
    let other = ChunkKey::new(SpaceId(1), [1, 0, 0]).unwrap();

    let (mut client, server) = connection();
    let receipt = host.acceptor().accept(server).unwrap();
    let sub = SubscriptionId::new(receipt.session(), NonZeroU64::MIN);
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub,
            request: request(key),
        })
        .unwrap();
    let mut next_fact = 1;
    let baseline = adopt_single_chunk(&mut client, key, &mut next_fact, None, false);
    let second = OpId::FIRST.next().unwrap();
    let mut edited = baseline;
    for command in [
        EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        ),
        EditCommand::place_voxel(
            second,
            water_target,
            EditContent::Liquid(water),
            Precondition::None,
        ),
        EditCommand::remove_voxel(
            second.next().unwrap(),
            target,
            ColumnKind::Block,
            Precondition::None,
        ),
    ] {
        edited = edit_and_adopt(&mut client, &mut next_fact, command, &edited);
    }
    assert_eq!(
        edited
            .snapshot
            .column_versions()
            .map(world_state::ColumnVersion::value),
        [0, 3, 2]
    );
    let data = edited.snapshot.data().data();
    assert_eq!(data.get(ChunkIndex::containing(target)).block, BlockId(0));
    assert_eq!(data.get(ChunkIndex::containing(water_target)).liquid, water);

    move_interest(&mut client, sub, other, 2);
    adopt_single_chunk(&mut client, other, &mut next_fact, None, false);
    move_interest(&mut client, sub, key, 3);
    let restored = adopt_single_chunk(&mut client, key, &mut next_fact, Some(&edited), false);
    assert_eq!(restored.kind, ChunkUpdateKind::Patch);
    assert_eq!(restored.masks, [0; 3]);
    assert_eq!(
        restored.snapshot.revision_id(),
        edited.snapshot.revision_id()
    );
    assert_eq!(
        restored.snapshot.column_versions(),
        edited.snapshot.column_versions()
    );
    assert_eq!(
        restored.snapshot.brick_changes(),
        edited.snapshot.brick_changes()
    );
    drop(client);
    assert!(matches!(
        host.shutdown().wait().unwrap().reason,
        ServerExitReason::Stopped
    ));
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
