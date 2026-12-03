use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use character::{Config, Controller, Pose, WalkConfig, WalkIntent, WalkOutcome, Walker};
use content::ContentChunk;
use edit::{EditMode, EditShape, Precondition};
use mesh::{InteractionGeometry, InteractionScratch};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, EditOutcome, LocalServer,
    MotionPose, MotionProgress, MotionStream, MovementSwitch, MovementSwitchOutcome, ReceiveError,
    SendRejected, ServerControl, ServerTransport, SessionId,
};
use query::TerrainChunk;
use space::{ChunkRange, Frame, SpaceId, WorldPos};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{
    ChunkSnapshot, ChunkUpdate, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use super::fixtures::{
    established_client, receive_limits, receive_session_limits, test_approval, test_key,
};
use crate::{ClientSession, GroupId, MotionQueueError, MotionReplay};

const GROUP: GroupId = GroupId(0);

fn walker() -> Walker {
    Walker::new(
        Controller::new(Config {
            half_segment: 0.3,
            radius: 0.2,
            clearance: 0.02,
            step_height: 0.0,
            snap_distance: 0.0,
            max_slope: 0.7,
        })
        .unwrap(),
        WalkConfig {
            speed: 4.0,
            gravity: 4.0,
            max_fall_speed: 8.0,
            jump_speed: 0.0,
            step: Duration::from_millis(250),
        },
    )
    .unwrap()
}

fn pose(x: f64) -> Pose {
    Pose::new(Frame::from(test_key(0)), [x, 12.0, 12.0]).unwrap()
}

fn stream_tick(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).unwrap()
}

fn receive_stream(client: &mut ClientSession, server: &mut LocalServer, update: MotionStream) {
    server
        .try_send_control(ServerControl::CharacterStream(Box::new(update)))
        .unwrap();
    client.receive(Instant::now());
}

fn spawn_stream(client: &mut ClientSession, server: &mut LocalServer) -> MotionPose {
    client
        .enable_motion_stream(walker(), NonZeroUsize::new(4).unwrap())
        .unwrap();
    client.request_motion_spawn().unwrap();
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SpawnCharacter
    );
    let sampled = MotionPose {
        tick: stream_tick(10),
        pose: pose(12.0),
        terrain_at: CommitPoint::baseline(client.run()),
    };
    receive_stream(
        client,
        server,
        MotionStream::Spawned {
            sampled,
            future_ticks: stream_tick(8),
        },
    );
    sampled
}

// 批次连续交付时不等回执；跳过的槽也随宿主处理进度结束，背压未交付的旧槽不再重发。
#[test]
fn sends_timed_batches_without_waiting_and_retires_ended_slots() {
    let (mut client, mut server, _, _) = established_client();
    let sampled = spawn_stream(&mut client, &mut server);
    let movement = WalkIntent::new([1.0, 0.0]).unwrap();
    for tick in [11, 12] {
        client.queue_motion_at(stream_tick(tick), movement).unwrap();
    }
    client.send();
    let ClientControl::MoveCharacterBatch(first) = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("应交付同帧准备的两步");
    };
    assert_eq!(
        (first.first_tick(), first.last_tick()),
        (stream_tick(11), stream_tick(12))
    );
    assert_eq!(first.intents(), [movement; 2]);
    client.queue_motion_at(stream_tick(13), movement).unwrap();
    client.send();
    let ClientControl::MoveCharacterBatch(second) = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("第二批不等待第一批回执");
    };
    assert_eq!(second.first_tick(), stream_tick(13));
    assert_eq!(
        client.queue_motion_at(stream_tick(15), movement),
        Err(MotionQueueError::TargetTick)
    );
    client.queue_motion_at(stream_tick(14), movement).unwrap();
    receive_stream(
        &mut client,
        &mut server,
        MotionStream::Progress(MotionProgress::new(stream_tick(14), sampled).unwrap()),
    );
    assert_eq!(client.motion_stream_progress().unwrap().sampled(), sampled);
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    assert_eq!(
        client.queue_motion_at(stream_tick(14), movement),
        Err(MotionQueueError::TargetTick)
    );
    client.queue_motion_at(stream_tick(15), movement).unwrap();
}

// 真实传输满时保留尚未结束的槽；腾出容量后只发送仍有效的原编号。
#[test]
fn transport_backpressure_retries_only_the_unexpired_slots() {
    let (mut client, mut server, _, _) = established_client();
    let sampled = spawn_stream(&mut client, &mut server);
    let super::super::session::Link::Online(transport) = &mut client.link else {
        panic!("夹具应保持在线");
    };
    for _ in 0..8 {
        transport.try_send(ClientControl::SpawnCharacter).unwrap();
    }
    assert!(matches!(
        transport.try_send(ClientControl::SpawnCharacter),
        Err(SendRejected::Full(ClientControl::SpawnCharacter))
    ));
    let walking = WalkIntent::new([1.0, 0.0]).unwrap();
    for tick in [11, 12] {
        client.queue_motion_at(stream_tick(tick), walking).unwrap();
    }
    client.send();
    receive_stream(
        &mut client,
        &mut server,
        MotionStream::Progress(MotionProgress::new(stream_tick(11), sampled).unwrap()),
    );
    for _ in 0..8 {
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::SpawnCharacter
        );
    }
    client.send();
    let ClientControl::MoveCharacterBatch(batch) = server.try_receive(receive_limits()).unwrap()
    else {
        panic!("背压解除后应交付仍开放的输入槽");
    };
    assert_eq!(batch.first_tick(), stream_tick(12));
    assert_eq!(batch.intents(), [walking]);
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 背压下编辑先进入可靠队列；等待期间拒绝新输入但仍接收旧进度和编辑耐久事实，切换只由权威回执完成。
#[test]
fn movement_switch_waits_for_edits_and_rebuilds_authoritative_modes() {
    let (mut client, mut server, _, _) = established_client();
    let sampled = spawn_stream(&mut client, &mut server);
    let op_id = client
        .submit_edit(
            EditShape::Voxel(WorldPos::new(SpaceId(1), [0, 12, 0])),
            EditMode::CarveSmooth,
            Precondition::None,
        )
        .unwrap();
    let walking = WalkIntent::new([1.0, 0.0]).unwrap();
    client.queue_motion_at(stream_tick(11), walking).unwrap();
    client.request_movement_switch(MovementSwitch::Fly).unwrap();
    assert!(client.movement_switch_pending());

    let super::super::session::Link::Online(transport) = &mut client.link else {
        panic!("夹具应保持在线");
    };
    for _ in 0..8 {
        transport.try_send(ClientControl::SpawnCharacter).unwrap();
    }
    client.send();
    assert_eq!(
        client.submit_edit(
            EditShape::Voxel(WorldPos::new(SpaceId(1), [1, 12, 0])),
            EditMode::CarveSmooth,
            Precondition::None,
        ),
        Err(crate::ClientError::MovementSwitchPending)
    );
    assert_eq!(
        client.queue_motion_at(stream_tick(12), walking),
        Err(MotionQueueError::SwitchPending)
    );
    assert_eq!(
        client.request_movement_switch(MovementSwitch::Fly),
        Err(MotionQueueError::SwitchPending)
    );

    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SpawnCharacter
    );
    client.send();
    for _ in 0..7 {
        assert_eq!(
            server.try_receive(receive_limits()).unwrap(),
            ClientControl::SpawnCharacter
        );
    }
    assert!(matches!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SubmitEdit(command) if command.op_id == op_id
    ));
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SwitchMovement(MovementSwitch::Fly)
    );
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );

    let watermark = world_state::SavedWatermark::baseline(client.run());
    server
        .try_send_control(ServerControl::EditOutcome {
            op_id,
            outcome: EditOutcome::NoChange,
        })
        .unwrap();
    server
        .try_send_control(ServerControl::SavedWatermark(watermark))
        .unwrap();
    server
        .try_send_control(ServerControl::CharacterStream(Box::new(
            MotionStream::Progress(MotionProgress::new(stream_tick(11), sampled).unwrap()),
        )))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(
        client.drain_edit_outcomes().collect::<Vec<_>>(),
        [(op_id, EditOutcome::NoChange)]
    );
    assert_eq!(client.saved_watermark(), Some(watermark));
    assert_eq!(
        client.motion_stream_progress().unwrap().through_tick(),
        stream_tick(11)
    );
    assert_eq!(client.motion_prediction(), None);
    assert!(client.movement_switch_pending());

    server
        .try_send_control(ServerControl::MovementSwitched(Box::new(
            MovementSwitchOutcome::Flying,
        )))
        .unwrap();
    client.receive(Instant::now());
    assert!(!client.movement_switch_pending());
    assert_eq!(client.motion_stream_progress(), None);
    assert_eq!(
        client.take_movement_switch_outcome(),
        Some(MovementSwitchOutcome::Flying)
    );
    assert_eq!(client.take_movement_switch_outcome(), None);
}

// 行走确认才安装新窗口；Fly 成功清空运动流，WalkRejected 维持飞行模式。
#[test]
fn walking_switch_installs_only_authoritative_state_and_rejection_keeps_flying() {
    let (mut client, mut server, _, _) = established_client();
    spawn_stream(&mut client, &mut server);
    client.request_movement_switch(MovementSwitch::Fly).unwrap();
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SwitchMovement(MovementSwitch::Fly)
    );
    server
        .try_send_control(ServerControl::MovementSwitched(Box::new(
            MovementSwitchOutcome::Flying,
        )))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(
        client.take_movement_switch_outcome(),
        Some(MovementSwitchOutcome::Flying)
    );
    assert!(client.motion_stream_progress().is_none());

    let walk_request = MovementSwitch::WalkNear {
        frame: Frame::from(test_key(0)),
        eye: [12.0, 12.0, 12.0],
    };
    client.request_movement_switch(walk_request).unwrap();
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SwitchMovement(walk_request)
    );
    let walking_sample = MotionPose {
        tick: stream_tick(20),
        pose: pose(15.0),
        terrain_at: CommitPoint::baseline(client.run()),
    };
    let walking_outcome = MovementSwitchOutcome::Walking {
        sampled: walking_sample,
        future_ticks: stream_tick(6),
    };
    server
        .try_send_control(ServerControl::MovementSwitched(Box::new(walking_outcome)))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(
        client.motion_stream_progress().unwrap().sampled(),
        walking_sample
    );
    assert_eq!(client.motion_stream_window(), Some(stream_tick(6)));
    assert_eq!(client.take_movement_switch_outcome(), Some(walking_outcome));

    client.request_movement_switch(MovementSwitch::Fly).unwrap();
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SwitchMovement(MovementSwitch::Fly)
    );
    server
        .try_send_control(ServerControl::MovementSwitched(Box::new(
            MovementSwitchOutcome::Flying,
        )))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(
        client.take_movement_switch_outcome(),
        Some(MovementSwitchOutcome::Flying)
    );
    assert!(client.motion_stream_progress().is_none());

    client.request_movement_switch(walk_request).unwrap();
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SwitchMovement(walk_request)
    );
    let rejected = MovementSwitchOutcome::WalkRejected(net::MotionRejection::NoSafeSpawn);
    server
        .try_send_control(ServerControl::MovementSwitched(Box::new(rejected)))
        .unwrap();
    client.receive(Instant::now());
    assert!(client.motion_stream_progress().is_none());
    assert_eq!(client.take_movement_switch_outcome(), Some(rejected));
    assert_eq!(
        client.request_movement_switch(MovementSwitch::Fly),
        Err(MotionQueueError::InvalidSwitch)
    );
}

// Dormant 表示尚无角色，与宿主无运动状态一致，因此可以直接请求安全落脚。
#[test]
fn dormant_flight_mode_can_request_walk_near_and_accept_authoritative_outcome() {
    let (mut client, mut server, _, _) = established_client();
    client
        .enable_motion_stream(walker(), NonZeroUsize::new(4).unwrap())
        .unwrap();
    assert_eq!(client.motion_stream_progress(), None);

    let request = MovementSwitch::WalkNear {
        frame: Frame::from(test_key(0)),
        eye: [12.0, 12.0, 12.0],
    };
    client.request_movement_switch(request).unwrap();
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SwitchMovement(request)
    );

    let sampled = MotionPose {
        tick: stream_tick(3),
        pose: pose(14.0),
        terrain_at: CommitPoint::baseline(client.run()),
    };
    let outcome = MovementSwitchOutcome::Walking {
        sampled,
        future_ticks: stream_tick(5),
    };
    server
        .try_send_control(ServerControl::MovementSwitched(Box::new(outcome)))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(client.motion_stream_progress().unwrap().sampled(), sampled);
    assert_eq!(client.motion_stream_window(), Some(stream_tick(5)));
    assert_eq!(client.take_movement_switch_outcome(), Some(outcome));
}

// Dormant 发出的 WalkNear 被拒绝时继续保持无角色，仍可再次请求安全落脚。
#[test]
fn rejected_dormant_walk_near_preserves_flight_without_a_role() {
    let (mut client, mut server, _, _) = established_client();
    client
        .enable_motion_stream(walker(), NonZeroUsize::new(4).unwrap())
        .unwrap();
    let request = MovementSwitch::WalkNear {
        frame: Frame::from(test_key(0)),
        eye: [12.0, 12.0, 12.0],
    };
    client.request_movement_switch(request).unwrap();
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SwitchMovement(request)
    );

    let rejected = MovementSwitchOutcome::WalkRejected(net::MotionRejection::NoSafeSpawn);
    server
        .try_send_control(ServerControl::MovementSwitched(Box::new(rejected)))
        .unwrap();
    client.receive(Instant::now());
    assert!(client.motion_stream_progress().is_none());
    assert_eq!(client.take_movement_switch_outcome(), Some(rejected));

    client.request_movement_switch(request).unwrap();
    assert!(client.movement_switch_pending());
}

// 等待出生请求或出生回执期间尚无权威飞行态，不接受安全落脚请求。
#[test]
fn spawn_pending_phases_reject_walk_near() {
    let request = MovementSwitch::WalkNear {
        frame: Frame::from(test_key(0)),
        eye: [12.0, 12.0, 12.0],
    };
    let (mut client, mut server, _, _) = established_client();
    client
        .enable_motion_stream(walker(), NonZeroUsize::new(4).unwrap())
        .unwrap();
    client.request_motion_spawn().unwrap();
    assert_eq!(
        client.request_movement_switch(request),
        Err(MotionQueueError::InvalidSwitch)
    );
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SpawnCharacter
    );
    assert_eq!(
        client.request_movement_switch(request),
        Err(MotionQueueError::InvalidSwitch)
    );
}

// 未请求或方向不匹配的运动切换终态按既有运动协议故障结束连接。
#[test]
fn unexpected_movement_switch_outcome_fails_the_connection() {
    let (mut client, mut server, _, _) = established_client();
    server
        .try_send_control(ServerControl::MovementSwitched(Box::new(
            MovementSwitchOutcome::Flying,
        )))
        .unwrap();
    client.receive(Instant::now());
    assert_eq!(
        client.status(),
        crate::ConnectionStatus::Failed(crate::ClientFault::UnexpectedMotion)
    );
    assert_eq!(client.take_movement_switch_outcome(), None);
}

fn confirmed_neighborhood() -> (ClientSession, LocalServer) {
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let content = Arc::new(content::compile(&[]).unwrap());
    let mut limits = receive_session_limits(receive_limits());
    let count = NonZeroUsize::new(64).unwrap();
    limits.replica.confirmed_chunks = count;
    limits.replica.chunks_per_batch = count;
    limits.replica.staged_chunks = count;
    limits.replica.confirmed_bytes = limits.receive.owned_bytes;
    limits.replica.staged_bytes = limits.receive.owned_bytes;
    limits.replica.rebuild_bytes = limits.receive.owned_bytes;
    limits.receive_chunks = count;
    let queue = net::QueueLimits {
        messages: count,
        bytes: limits.receive.owned_bytes,
    };
    let (transport, mut server) = net::local_connection(net::LocalLimits {
        requests: queue,
        control: queue,
        chunks: queue,
    });
    let mut client = ClientSession::new(
        run,
        Arc::clone(&content),
        SessionId::new(uuid::Uuid::from_u128(2)),
        limits,
        transport,
    )
    .unwrap();
    let root = test_key(0);
    let subscription = client.request(GROUP, root, 1, 0, 0, 0).unwrap();
    client.send();
    server.try_receive(receive_limits()).unwrap();
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let keys: Vec<_> = ChunkRange::around(root, 1).keys().collect();
    server
        .try_send_control(ServerControl::Manifest(
            BatchManifest::new(
                batch,
                BatchChange::Snapshot {
                    at: CommitPoint::baseline(run),
                },
                test_approval(&client, GROUP),
                keys.clone(),
            )
            .unwrap(),
        ))
        .unwrap();
    let generation = GenerationId::from_hash(blake3::hash(b"movement"));
    for key in keys {
        let snapshot = ChunkSnapshot::baseline(
            run,
            key,
            generation,
            ContentChunk::new(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR)).unwrap(),
        );
        server
            .try_send_chunk(ChunkResult {
                batch,
                update: ChunkUpdate::full(snapshot),
            })
            .unwrap();
    }
    let now = Instant::now();
    client.receive(now);
    let candidate = client.prepare(GROUP, now).unwrap().unwrap();
    client.adopt(GROUP, candidate, now).unwrap();
    client.send();
    server.try_receive(receive_limits()).unwrap();
    (client, server)
}

fn terrain(client: &ClientSession, different_generation: bool) -> TerrainChunk {
    let view = client.replica(GROUP).unwrap().confirmed();
    let geometry = InteractionGeometry::build(
        test_key(0),
        |key| {
            let Lookup::Known(source) = view.snapshot(key) else {
                return Lookup::NotResident;
            };
            let value = if different_generation {
                ChunkSnapshot::baseline(
                    client.run(),
                    key,
                    GenerationId::from_hash(blake3::hash(b"other")),
                    source.data().clone(),
                )
            } else {
                source.clone()
            };
            Lookup::Known(value)
        },
        &mut InteractionScratch::default(),
        8 << 20,
    )
    .unwrap();
    TerrainChunk::build(Arc::new(geometry)).unwrap()
}

// 从实际采用的姿势开始，跳过已经结束的槽；未来空槽按静止意图推进重力。
#[test]
fn timed_replay_skips_ended_slots_but_resolves_future_idle_gaps() {
    let (mut client, mut server) = confirmed_neighborhood();
    let sampled = spawn_stream(&mut client, &mut server);
    let walking = WalkIntent::new([1.0, 0.0]).unwrap();
    client.queue_motion_at(stream_tick(11), walking).unwrap();
    client.queue_motion_at(stream_tick(14), walking).unwrap();
    receive_stream(
        &mut client,
        &mut server,
        MotionStream::Progress(MotionProgress::new(stream_tick(12), sampled).unwrap()),
    );
    let stale = terrain(&client, true);
    assert_eq!(
        client
            .replay_motion_stream(GROUP, 0, |_| Some(&stale))
            .unwrap(),
        MotionReplay::NotReady(test_key(0))
    );
    assert_eq!(client.motion_prediction(), None);
    let current = terrain(&client, false);
    let mut expected = sampled.pose;
    for intent in [WalkIntent::IDLE, walking] {
        let WalkOutcome::Resolved(pose) =
            walker().step(expected, intent, |_| Some(&current)).unwrap()
        else {
            panic!("确认几何覆盖完整预测");
        };
        expected = pose;
    }
    assert_eq!(
        client
            .replay_motion_stream(GROUP, 0, |_| Some(&current))
            .unwrap(),
        MotionReplay::Resolved(expected)
    );
}

// 离地松键后仍按空意图预测；不补已经关闭的槽，也不将预测空步发给宿主。
#[test]
fn released_airborne_input_keeps_predicting_idle_ticks_within_the_window() {
    let (mut client, mut server) = confirmed_neighborhood();
    let sampled = spawn_stream(&mut client, &mut server);
    client
        .queue_motion_at(stream_tick(11), WalkIntent::new([1.0, 0.0]).unwrap())
        .unwrap();
    let closed = stream_tick(12);
    receive_stream(
        &mut client,
        &mut server,
        MotionStream::Progress(MotionProgress::new(closed, sampled).unwrap()),
    );
    let current = terrain(&client, false);
    let advance = |count| {
        (0..count).fold(sampled.pose, |pose, _| {
            let WalkOutcome::Resolved(next) = walker()
                .step(pose, WalkIntent::IDLE, |_| Some(&current))
                .unwrap()
            else {
                panic!("已确认的空气区应支持下落预测");
            };
            next
        })
    };
    let expected = advance(2);
    assert!(expected.center()[1] < sampled.pose.center()[1]);
    assert_eq!(
        client
            .replay_motion_stream(GROUP, 2, |_| Some(&current))
            .unwrap(),
        MotionReplay::Resolved(expected)
    );
    assert_eq!(
        client.replay_motion_stream(GROUP, 2, |_| None).unwrap(),
        MotionReplay::NotReady(test_key(0))
    );
    assert_eq!(client.motion_prediction(), Some(expected));
    assert_eq!(
        client
            .replay_motion_stream(GROUP, u64::MAX, |_| Some(&current))
            .unwrap(),
        MotionReplay::Resolved(advance(4))
    );
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
}

// 校正姿势引用更新的地形切点时，先等整批采用，保留此前完整预测。
#[test]
fn newer_pose_cut_keeps_the_previous_prediction_until_the_terrain_is_confirmed() {
    let (mut client, mut server) = confirmed_neighborhood();
    let initial = spawn_stream(&mut client, &mut server);
    let walking = WalkIntent::new([1.0, 0.0]).unwrap();
    client.queue_motion_at(stream_tick(11), walking).unwrap();
    let current = terrain(&client, false);
    let MotionReplay::Resolved(previous) = client
        .replay_motion_stream(GROUP, 0, |_| Some(&current))
        .unwrap()
    else {
        panic!("确认几何应能完整回放");
    };
    let ahead = CommitPoint::new(client.run(), CommitSeq::new(1));
    let corrected = MotionPose {
        pose: pose(14.0),
        tick: stream_tick(11),
        terrain_at: ahead,
    };
    receive_stream(
        &mut client,
        &mut server,
        MotionStream::Progress(MotionProgress::new(corrected.tick, corrected).unwrap()),
    );
    assert_eq!(
        client
            .replay_motion_stream(GROUP, 0, |_| panic!("采用切点前不得查询几何"))
            .unwrap(),
        MotionReplay::AwaitingTerrain(ahead)
    );
    assert_eq!(client.motion_prediction(), Some(previous));
    assert_ne!(previous, initial.pose);
}
