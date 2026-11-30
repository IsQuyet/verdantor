use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use edit::{EditCommand, EditContent, EditMode, EditShape, OpId, Precondition};
use net::{
    ClientControl, ClientTransport, EditOutcome, EditRejectReason, LocalLimits, QueueLimits,
    ServerControl, SubscriptionId, local_connection,
};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, VoxelSample};
use world::{Residency, ResidencyLimits};
use world_state::{
    CommitPoint, CommitSeq, GenerationId, RunEpoch, SavedWatermark, WorldId, WorldRun,
};
use worldgen::{DensityBounds, Generator};

use super::support::{INTEREST_LIMITS, RECEIVE_LIMITS, request};
use crate::{
    AdmissionGuard, AuditLimits, CacheLimits, ConnectionEnd, DisconnectReason, ServerSessions,
    SessionLimits,
};

pub(super) struct AirGenerator {
    content: Arc<CompiledContent>,
}

impl Generator for AirGenerator {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    fn input_id(&self, _space: SpaceId) -> GenerationId {
        GenerationId::from_hash(blake3::hash(b"edit-flow-test"))
    }

    fn point(&self, _pos: WorldPos) -> VoxelSample {
        VoxelSample::AIR
    }

    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 255, max: 255 }
    }

    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        ContentChunk::new(
            Arc::clone(&self.content),
            ChunkData::uniform(VoxelSample::AIR),
        )
    }
}

fn test_content() -> Arc<CompiledContent> {
    let pack = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    Arc::new(compile(&[pack]).unwrap())
}

fn session_limits() -> SessionLimits {
    let max_wait = Duration::from_secs(10);
    SessionLimits {
        connections: NonZeroUsize::new(4).unwrap(),
        subscriptions_per_connection: NonZeroUsize::new(2).unwrap(),
        held_chunks_per_subscription: NonZeroUsize::new(16).unwrap(),
        pending_payload_bytes: NonZeroUsize::new(8 * 1024 * 1024).unwrap(),
        batch_max_age: max_wait,
        receive: RECEIVE_LIMITS,
        interest: INTEREST_LIMITS,
        cache: CacheLimits::for_capacity(NonZeroUsize::new(16).unwrap(), max_wait).unwrap(),
        audit: AuditLimits::for_capacity(NonZeroUsize::new(16).unwrap(), max_wait).unwrap(),
    }
}

pub(super) fn transport_limits() -> LocalLimits {
    let queue = QueueLimits {
        messages: NonZeroUsize::new(32).unwrap(),
        bytes: NonZeroUsize::new(4 * 1024 * 1024).unwrap(),
    };
    LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    }
}

pub(super) fn edit_fixture() -> (
    WorldRun,
    voxel::BlockId,
    Residency<AirGenerator>,
    ServerSessions,
    AdmissionGuard,
) {
    let content = test_content();
    let stone = content.block_id("verdantor:stone_cube").unwrap();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(11)),
        epoch: RunEpoch::FIRST,
    };
    let residency = Residency::new(
        run,
        Arc::new(AirGenerator { content }),
        ResidencyLimits {
            max_interest_work: NonZeroUsize::new(16).unwrap(),
            max_in_flight: NonZeroUsize::new(4).unwrap(),
            max_resident_chunks: NonZeroUsize::new(16).unwrap(),
            max_resident_bytes: NonZeroUsize::new(8 * 1024 * 1024).unwrap(),
        },
    );
    let sessions = ServerSessions::new(session_limits());
    let guard = AdmissionGuard::new(NonZeroUsize::new(4).unwrap()).unwrap();
    (run, stone, residency, sessions, guard)
}

// 本地玩家须走选取复核，不能用受信离散命令入口直接修改地形。
#[test]
fn local_player_cannot_dispatch_a_direct_edit() {
    let (_, stone, mut world, mut sessions, guard) = edit_fixture();
    let (mut client, server) = local_connection(transport_limits());
    guard.acceptor().accept_local_player(server).unwrap();
    sessions.accept_queued(&guard.control());
    let target = WorldPos::new(SpaceId(0), [0; 3]);
    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            OpId::FIRST,
            target,
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    sessions.receive_requests_with_picks(&mut world, 8, &mut Instant::now, None, |_, _, _, _| {
        panic!("本地玩家的离散命令在接纳层拒绝")
    });
    sessions.supply(&mut world, 8, &mut Instant::now);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::EditOutcome {
            op_id: OpId::FIRST,
            outcome: EditOutcome::Rejected(EditRejectReason::InvalidContent),
        }
    );
}

// 服务端接收编辑指令后回报权威生效结果、拒绝未订阅会话越权编辑，且新连接立即取得当前耐久水位初值。
#[test]
fn edit_request_returns_outcome_and_new_session_receives_current_watermark() {
    let (run, stone, mut residency, mut sessions, guard) = edit_fixture();
    let control = guard.control();
    let acceptor = guard.acceptor();

    let (mut client, server) = local_connection(transport_limits());
    let receipt = acceptor.accept(server).unwrap();
    let session_id = receipt.session();
    sessions.accept_queued(&control);

    let key = ChunkKey::new(SpaceId(0), [0, 0, 0]).unwrap();
    let bounds = VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap();
    let sub = SubscriptionId::new(session_id, NonZeroU64::MIN);
    client
        .try_send(ClientControl::Subscribe {
            subscription: sub,
            request: request(bounds, 0, 1),
        })
        .unwrap();

    let now = Instant::now();
    sessions.receive_requests(&mut residency, 8, &mut || now);
    for job in residency.load_requests(8).unwrap() {
        residency.complete(job.run(&mut ())).unwrap();
    }
    sessions.supply(&mut residency, 16, &mut || now);
    while client.try_receive_control(RECEIVE_LIMITS).is_ok() {}
    while client.try_receive_chunk(RECEIVE_LIMITS).is_ok() {}

    // 提交单格放置指令。
    let pos = WorldPos::new(SpaceId(0), [2, 2, 2]);
    let cmd = EditCommand::place_voxel(
        OpId::FIRST,
        pos,
        EditContent::Block(stone),
        Precondition::None,
    );
    client.try_send(ClientControl::SubmitEdit(cmd)).unwrap();
    sessions.receive_requests(&mut residency, 8, &mut || now);
    sessions.supply(&mut residency, 16, &mut || now);

    let expected_at = CommitPoint::new(run, CommitSeq::new(1));
    let mut saw_applied = false;
    while let Ok(msg) = client.try_receive_control(RECEIVE_LIMITS) {
        if msg
            == (ServerControl::EditOutcome {
                op_id: OpId::FIRST,
                outcome: EditOutcome::Applied { at: expected_at },
            })
        {
            saw_applied = true;
        }
    }
    assert!(saw_applied, "客户端必须收到编辑权威生效回执");

    // 推进耐久水位，老连接收到更新，新连接接入后也立刻取得该初值。
    let watermark = SavedWatermark::from_confirmed(expected_at);
    sessions.set_watermark(watermark);
    sessions.supply(&mut residency, 16, &mut || now);
    let mut saw_watermark = false;
    while let Ok(msg) = client.try_receive_control(RECEIVE_LIMITS) {
        if msg == ServerControl::SavedWatermark(watermark) {
            saw_watermark = true;
        }
    }
    assert!(saw_watermark, "在线连接必须收到已保存水位广播");

    let (mut client2, server2) = local_connection(transport_limits());
    let _receipt2 = acceptor.accept(server2).unwrap();
    sessions.accept_queued(&control);
    sessions.supply(&mut residency, 8, &mut || now);
    assert_eq!(
        client2.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::SavedWatermark(watermark)
    );

    // 未订阅目标区域的第二会话不得编辑仅由其他会话维持的驻留区域。
    let other_cmd = EditCommand::place_voxel(
        OpId::FIRST,
        WorldPos::new(SpaceId(0), [4, 4, 4]),
        EditContent::Block(stone),
        Precondition::None,
    );
    client2
        .try_send(ClientControl::SubmitEdit(other_cmd))
        .unwrap();
    sessions.receive_requests(&mut residency, 8, &mut || now);
    sessions.supply(&mut residency, 8, &mut || now);
    assert_eq!(
        client2.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::EditOutcome {
            op_id: OpId::FIRST,
            outcome: EditOutcome::Rejected(EditRejectReason::NotResident(key)),
        }
    );
    assert_eq!(residency.published_at(), expected_at);

    // 重复 OpId 属于协议错误，服务端立即断开连接。
    client.try_send(ClientControl::SubmitEdit(cmd)).unwrap();
    sessions.receive_requests(&mut residency, 8, &mut || now);
    assert!(matches!(
        receipt.end(),
        Some(ConnectionEnd::Disconnected(
            DisconnectReason::InvalidRequest
        ))
    ));
}

// 锚点位于订阅内仍须检查笔刷跨越的其他区域，失败在调用编辑处理器前发生。
#[test]
fn region_edit_requires_every_dependency_in_active_interest() {
    let (_run, stone, mut residency, mut sessions, guard) = edit_fixture();
    let (mut client, server) = local_connection(transport_limits());
    let receipt = guard.acceptor().accept(server).unwrap();
    sessions.accept_queued(&guard.control());
    let key = ChunkKey::new(SpaceId(0), [0, 0, 0]).unwrap();
    let outer = key.checked_offset([1, 0, 0]).unwrap();
    let bounds = VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(receipt.session(), NonZeroU64::MIN),
            request: request(bounds, 0, 1),
        })
        .unwrap();
    let mut clock = Instant::now;
    sessions.receive_requests(&mut residency, 8, &mut clock);
    sessions.supply(&mut residency, 16, &mut clock);
    while client.try_receive_control(RECEIVE_LIMITS).is_ok() {}

    client
        .try_send(ClientControl::SubmitEdit(EditCommand {
            op_id: OpId::FIRST,
            shape: EditShape::Box {
                min: key.origin(),
                size: [u32::from(space::CHUNK_EDGE_U8) + 1, 1, 1],
            },
            mode: EditMode::Place(EditContent::Block(stone)),
            precondition: Precondition::None,
        }))
        .unwrap();
    sessions.receive_requests_with_edits(&mut residency, 8, &mut clock, |_, _| {
        panic!("超出活动订阅的笔刷不能抵达编辑处理器")
    });
    sessions.supply(&mut residency, 16, &mut clock);
    assert_eq!(
        client.try_receive_control(RECEIVE_LIMITS).unwrap(),
        ServerControl::EditOutcome {
            op_id: OpId::FIRST,
            outcome: EditOutcome::Rejected(EditRejectReason::NotResident(outer)),
        }
    );
}

// 服务端回执缓冲已满时，不得先调用编辑处理器或推进世界发布切点。
#[test]
fn full_outcome_queue_rejects_before_invoking_edit_handler() {
    let now = Instant::now();
    let (_run, stone, mut residency, mut sessions, guard) = edit_fixture();
    let control = guard.control();
    let acceptor = guard.acceptor();
    let queue = QueueLimits {
        messages: NonZeroUsize::new(128).unwrap(),
        bytes: NonZeroUsize::new(4 * 1024 * 1024).unwrap(),
    };
    let (mut client, server) = local_connection(LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let receipt = acceptor.accept(server).unwrap();
    let session_id = receipt.session();
    sessions.accept_queued(&control);

    let key = ChunkKey::new(SpaceId(0), [0, 0, 0]).unwrap();
    let bounds = VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap();
    let subscription = SubscriptionId::new(session_id, NonZeroU64::MIN);
    client
        .try_send(ClientControl::Subscribe {
            subscription,
            request: request(bounds, 0, 1),
        })
        .unwrap();
    sessions.receive_requests(&mut residency, 8, &mut || now);
    for job in residency.load_requests(8).unwrap() {
        residency.complete(job.run(&mut ())).unwrap();
    }
    sessions.supply(&mut residency, 16, &mut || now);
    while client.try_receive_control(RECEIVE_LIMITS).is_ok() {}
    while client.try_receive_chunk(RECEIVE_LIMITS).is_ok() {}

    // 连续提交 65 条编辑且不调用 supply 消费回执，第 65 条必须在进入处理器前因容量满被断开。
    let mut op = OpId::FIRST;
    for i in 0..65_i64 {
        let pos = WorldPos::new(SpaceId(0), [i % 16, (i / 16) % 16, 1]);
        let cmd = EditCommand::place_voxel(op, pos, EditContent::Block(stone), Precondition::None);
        client.try_send(ClientControl::SubmitEdit(cmd)).unwrap();
        op = op.next().unwrap();
    }
    let mut handler_calls = 0usize;
    sessions.receive_requests_with_edits(&mut residency, 128, &mut || now, |residency, command| {
        handler_calls += 1;
        match residency.apply_edit(command, |_, _| Ok::<_, ()>(())) {
            Ok(Some((commit, ()))) => EditOutcome::Applied { at: commit.point() },
            Ok(None) => EditOutcome::NoChange,
            Err(_) => EditOutcome::Rejected(EditRejectReason::InvalidContent),
        }
    });
    assert_eq!(handler_calls, 64);
    assert_eq!(residency.published_at().seq(), CommitSeq::new(64));
    assert!(matches!(
        receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::Capacity))
    ));
}

// 后台回报保留有序槽；后续操作不先发布，兴趣取消后原凭证只回报拒绝。
#[test]
fn deferred_receipts_preserve_order_and_recheck_interest() {
    use crate::EditDispatch;
    let now = Instant::now();
    let (_, stone, mut world, mut sessions, guard) = edit_fixture();
    let (mut client, server) = local_connection(transport_limits());
    let receipt = guard.acceptor().accept(server).unwrap();
    sessions.accept_queued(&guard.control());
    let key = ChunkKey::new(SpaceId(0), [0, 0, 0]).unwrap();
    let bounds = VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap();
    let subscription = SubscriptionId::new(receipt.session(), NonZeroU64::MIN);
    client
        .try_send(ClientControl::Subscribe {
            subscription,
            request: request(bounds, 0, 1),
        })
        .unwrap();
    let second = OpId::FIRST.next().unwrap();
    for op_id in [OpId::FIRST, second] {
        client
            .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
                op_id,
                key.origin(),
                EditContent::Block(stone),
                Precondition::None,
            )))
            .unwrap();
    }
    let mut ticket = None;
    sessions.receive_requests_with_dispatch(&mut world, 8, &mut || now, None, |_, next, _| {
        assert!(ticket.replace(next).is_none());
        EditDispatch::Deferred
    });
    sessions.supply(&mut world, 16, &mut || now);
    while let Ok(message) = client.try_receive_control(RECEIVE_LIMITS) {
        assert!(!matches!(message, ServerControl::EditOutcome { .. }));
    }
    client
        .try_send(ClientControl::Cancel(subscription))
        .unwrap();
    sessions.receive_requests(&mut world, 8, &mut || now);
    let ticket = ticket.unwrap();
    let at = world.published_at();
    for _ in 0..2 {
        sessions.complete_edit(ticket, &mut world, |_, _| {
            panic!("撤销或重复完成均不得执行编辑")
        });
    }
    sessions.supply(&mut world, 16, &mut || now);
    for (op_id, reason) in [
        (OpId::FIRST, EditRejectReason::NotResident(key)),
        (second, EditRejectReason::Backpressure),
    ] {
        assert_eq!(
            client.try_receive_control(RECEIVE_LIMITS).unwrap(),
            ServerControl::EditOutcome {
                op_id,
                outcome: EditOutcome::Rejected(reason)
            }
        );
    }
    assert!(matches!(
        client.try_receive_control(RECEIVE_LIMITS),
        Err(net::ReceiveError::Empty)
    ));
    assert_eq!(world.published_at(), at);
}

// 会话退役会丢弃后台槽，迟到凭证没有执行回调的资格。
#[test]
fn deferred_ticket_cannot_publish_after_connection_retirement() {
    let now = Instant::now();
    let (_, stone, mut world, mut sessions, guard) = edit_fixture();
    let (mut client, server) = local_connection(transport_limits());
    let receipt = guard.acceptor().accept(server).unwrap();
    sessions.accept_queued(&guard.control());
    let key = ChunkKey::new(SpaceId(0), [0, 0, 0]).unwrap();
    let bounds = VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap();
    client
        .try_send(ClientControl::Subscribe {
            subscription: SubscriptionId::new(receipt.session(), NonZeroU64::MIN),
            request: request(bounds, 0, 1),
        })
        .unwrap();
    client
        .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
            OpId::FIRST,
            key.origin(),
            EditContent::Block(stone),
            Precondition::None,
        )))
        .unwrap();
    let mut ticket = None;
    sessions.receive_requests_with_dispatch(&mut world, 8, &mut || now, None, |_, next, _| {
        ticket = Some(next);
        crate::EditDispatch::Deferred
    });
    drop(client);
    sessions.receive_requests(&mut world, 8, &mut || now);
    sessions.complete_edit(ticket.unwrap(), &mut world, |_, _| {
        panic!("退役会话不能提交")
    });
    assert!(matches!(
        receipt.end(),
        Some(ConnectionEnd::Disconnected(DisconnectReason::PeerClosed))
    ));
}
