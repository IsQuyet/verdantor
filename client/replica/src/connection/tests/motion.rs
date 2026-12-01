use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use character::{Config, Controller, Pose, WalkConfig, WalkIntent, WalkOutcome, Walker};
use content::ContentChunk;
use mesh::{InteractionGeometry, InteractionScratch};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, LocalServer, MotionInput,
    MotionPose, MotionProgress, MotionRejection, MotionResponse, MotionSnapshot, MotionStream,
    ReceiveError, ServerControl, ServerTransport, SessionId,
};
use query::TerrainChunk;
use space::{ChunkRange, Frame};
use voxel::{ChunkData, Lookup, VoxelSample};
use world_state::{
    ChunkSnapshot, ChunkUpdate, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use super::fixtures::{
    established_client, receive_limits, receive_session_limits, test_approval, test_key,
};
use crate::{
    ClientFault, ClientSession, ConnectionStatus, GroupId, MotionQueueError, MotionReplay,
};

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
            step: Duration::from_millis(250),
        },
    )
    .unwrap()
}

fn pose(x: f64) -> Pose {
    Pose::new(Frame::from(test_key(0)), [x, 12.0, 12.0]).unwrap()
}

fn input(server: &mut LocalServer) -> MotionInput {
    let ClientControl::MoveCharacter(input) = server.try_receive(receive_limits()).unwrap() else {
        panic!("应收到角色运动输入");
    };
    input
}

fn respond(client: &mut ClientSession, server: &mut LocalServer, response: MotionResponse) {
    server
        .try_send_control(ServerControl::CharacterMotion(Box::new(response)))
        .unwrap();
    client.receive(Instant::now());
}

// 本地窗口满时不积压更多意图；可靠控制流只交付一个等待回执的编号。
#[test]
fn motion_queue_is_bounded_with_only_one_input_on_the_wire() {
    let (mut client, mut server, _, _) = established_client();
    client
        .enable_motion(walker(), NonZeroUsize::new(2).unwrap())
        .unwrap();
    client.queue_motion(WalkIntent::IDLE).unwrap();
    client
        .queue_motion(WalkIntent::new([1.0, 0.0]).unwrap())
        .unwrap();
    assert_eq!(
        client.queue_motion(WalkIntent::IDLE),
        Err(MotionQueueError::Full)
    );
    client.send();
    let first = input(&mut server);
    assert_eq!(first.sequence, NonZeroU64::MIN);
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    let baseline = CommitPoint::baseline(client.run());
    respond(
        &mut client,
        &mut server,
        MotionResponse::Applied(MotionSnapshot {
            pose: pose(12.0),
            tick: NonZeroU64::MIN,
            through_input: Some(first.sequence),
            terrain_at: baseline,
        }),
    );
    client.send();
    assert_eq!(input(&mut server).sequence.get(), 2);
}

// 权威拒绝回滚余量且不消耗编号；旧会话回执不能继续推进新前缀。
#[test]
fn rejection_clears_speculative_inputs_and_preserves_the_next_sequence() {
    let (mut client, mut server, _, _) = established_client();
    client
        .enable_motion(walker(), NonZeroUsize::new(2).unwrap())
        .unwrap();
    for _ in 0..2 {
        client.queue_motion(WalkIntent::IDLE).unwrap();
    }
    client.send();
    let first = input(&mut server);
    respond(
        &mut client,
        &mut server,
        MotionResponse::Rejected {
            sequence: first.sequence,
            reason: MotionRejection::OutsideInterest,
        },
    );
    assert_eq!(
        client.take_motion_rejection(),
        Some(MotionRejection::OutsideInterest)
    );
    client.send();
    assert_eq!(
        server.try_receive(receive_limits()),
        Err(ReceiveError::Empty)
    );
    client.queue_motion(WalkIntent::IDLE).unwrap();
    client.send();
    assert_eq!(input(&mut server).sequence, first.sequence);
    respond(
        &mut client,
        &mut server,
        MotionResponse::Rejected {
            sequence: NonZeroU64::MAX,
            reason: MotionRejection::OutsideInterest,
        },
    );
    assert_eq!(
        client.status(),
        ConnectionStatus::Failed(ClientFault::UnexpectedMotion)
    );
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
            .replay_motion_stream(GROUP, |_| Some(&stale))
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
            .replay_motion_stream(GROUP, |_| Some(&current))
            .unwrap(),
        MotionReplay::Resolved(expected)
    );
}

// 从校正位置只重放未确认后缀；旧索引和更早的确认地形都不能发布部分姿势。
#[test]
fn replays_from_corrected_pose_only_on_matching_confirmed_terrain() {
    let (mut client, mut server) = confirmed_neighborhood();
    let walker = walker();
    client
        .enable_motion(walker, NonZeroUsize::new(2).unwrap())
        .unwrap();
    let walking = WalkIntent::new([1.0, 0.0]).unwrap();
    client.queue_motion(walking).unwrap();
    client.queue_motion(walking).unwrap();
    client.send();
    let first = input(&mut server);
    let at = CommitPoint::baseline(client.run());
    let corrected = pose(10.25);
    respond(
        &mut client,
        &mut server,
        MotionResponse::Applied(MotionSnapshot {
            pose: corrected,
            tick: NonZeroU64::MIN,
            through_input: Some(first.sequence),
            terrain_at: at,
        }),
    );
    let stale = terrain(&client, true);
    assert_eq!(
        client.replay_motion(GROUP, |_| Some(&stale)).unwrap(),
        MotionReplay::NotReady(test_key(0))
    );
    assert_eq!(client.motion_prediction(), None);
    let current = terrain(&client, false);
    let WalkOutcome::Resolved(expected) =
        walker.step(corrected, walking, |_| Some(&current)).unwrap()
    else {
        panic!("根形状足够重放单步");
    };
    assert_eq!(
        client.replay_motion(GROUP, |_| Some(&current)).unwrap(),
        MotionReplay::Resolved(expected)
    );
    assert_eq!(client.motion_prediction(), Some(expected));

    client.send();
    let second = input(&mut server);
    let ahead = CommitPoint::new(client.run(), CommitSeq::new(1));
    respond(
        &mut client,
        &mut server,
        MotionResponse::Applied(MotionSnapshot {
            pose: pose(14.0),
            tick: NonZeroU64::new(2).unwrap(),
            through_input: Some(second.sequence),
            terrain_at: ahead,
        }),
    );
    assert_eq!(
        client
            .replay_motion(GROUP, |_| panic!("未采用地形切点前不得查询"))
            .unwrap(),
        MotionReplay::AwaitingTerrain(ahead)
    );
    assert_eq!(client.motion_prediction(), Some(expected));
}
