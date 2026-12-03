use std::num::{NonZeroU64, NonZeroUsize};

use character::{Pose, WalkIntent};
use edit::{EditCommand, EditContent, OpId, Precondition};
use net::{
    ClientControl, ClientTransport, MotionBatch, MotionBatchError, MotionPose, MotionProgress,
    MotionRejection, MotionStream, MovementSwitch, MovementSwitchOutcome, ReceiveError,
    ReceiveLimits, SendRejected, ServerControl, ServerTransport, local_connection,
};
use space::{ChunkKey, Frame, SpaceId, WorldPos};
use voxel::BlockId;
use world_state::CommitPoint;

use super::fixtures::{limits, receive_limits, run};

fn tick(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).unwrap()
}

// 每个批次按连续宿主 tick 编号；尾项可达到最大编号，但不可回绕。
#[test]
fn motion_batches_preserve_the_exact_tick_range() {
    let intent = WalkIntent::new([0.75, -0.25]).unwrap();
    let batch = MotionBatch::new(
        tick(u64::MAX - 2),
        Box::new([intent, WalkIntent::IDLE, intent]),
    )
    .unwrap();
    assert_eq!(batch.first_tick(), tick(u64::MAX - 2));
    assert_eq!(batch.last_tick(), NonZeroU64::MAX);
    assert_eq!(batch.intents(), [intent, WalkIntent::IDLE, intent]);
    assert_eq!(
        MotionBatch::new(tick(8), Box::new([])),
        Err(MotionBatchError::Empty)
    );
    assert_eq!(
        MotionBatch::new(NonZeroU64::MAX, Box::new([intent, intent])),
        Err(MotionBatchError::TickOverflow)
    );
}

// 可靠控制流可在没有回执时交付连续批次，发送及接收都计入批次的堆载荷。
#[test]
fn motion_batches_can_follow_each_other_without_a_reply() {
    let first = MotionBatch::new(tick(10), Box::new([WalkIntent::IDLE; 3])).unwrap();
    let next = MotionBatch::new(tick(13), Box::new([WalkIntent::IDLE; 2])).unwrap();
    let first_bytes = size_of::<ClientControl>() + size_of_val(first.intents());
    let first = ClientControl::MoveCharacterBatch(first);
    let next = ClientControl::MoveCharacterBatch(next);
    let (mut small_sender, _server) = local_connection(limits(4, first_bytes - 1));
    assert!(
        matches!(small_sender.try_send(first.clone()), Err(SendRejected::TooLarge(returned)) if returned == first)
    );

    let (mut client, mut server) = local_connection(limits(4, 64 * 1024));
    client.try_send(ClientControl::SpawnCharacter).unwrap();
    client.try_send(first.clone()).unwrap();
    client.try_send(next.clone()).unwrap();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SpawnCharacter
    );
    assert_eq!(server.try_receive(receive_limits()).unwrap(), first);
    assert_eq!(server.try_receive(receive_limits()).unwrap(), next);

    client.try_send(first).unwrap();
    assert!(matches!(
        server.try_receive(ReceiveLimits {
            owned_bytes: NonZeroUsize::new(first_bytes - 1).unwrap(),
            construction_extra_bytes: 0,
        }),
        Err(ReceiveError::TooLarge)
    ));
}

// 旧编辑与新模式共享可靠控制 FIFO，容量用尽时可原样重试切换请求。
#[test]
fn movement_switch_follows_an_edit_under_control_backpressure() {
    let target = WorldPos::new(SpaceId(1), [2, 3, 4]);
    let edit = ClientControl::SubmitEdit(EditCommand::place_voxel(
        OpId::FIRST,
        target,
        EditContent::Block(BlockId(7)),
        Precondition::None,
    ));
    let fly = ClientControl::SwitchMovement(MovementSwitch::Fly);
    let walk = ClientControl::SwitchMovement(MovementSwitch::WalkNear {
        frame: Frame::from(ChunkKey::containing(target)),
        eye: [4.5, 8.0, 5.5],
    });
    let (mut client, mut server) = local_connection(limits(1, size_of::<ClientControl>()));
    client.try_send(edit.clone()).unwrap();
    let Err(SendRejected::Full(returned)) = client.try_send(fly.clone()) else {
        panic!("队列占满时应归还切换请求");
    };
    assert_eq!(server.try_receive(receive_limits()), Ok(edit));
    client.try_send(returned).unwrap();
    assert_eq!(server.try_receive(receive_limits()), Ok(fly));
    client.try_send(walk.clone()).unwrap();
    assert_eq!(server.try_receive(receive_limits()), Ok(walk));
}

// 终态消息按完整盒内大小计费，并在新窗口的进度之前送达。
#[test]
fn movement_switch_outcomes_share_the_ordered_stream_and_charge_their_payload() {
    let sampled = MotionPose {
        pose: Pose::new(
            Frame::from(ChunkKey::new(SpaceId(1), [0; 3]).unwrap()),
            [2.5, 5.0, 4.5],
        )
        .unwrap(),
        tick: tick(12),
        terrain_at: CommitPoint::baseline(run()),
    };
    let charge = size_of::<ServerControl>() + size_of::<MovementSwitchOutcome>();
    let walking = ServerControl::MovementSwitched(Box::new(MovementSwitchOutcome::Walking {
        sampled,
        future_ticks: tick(8),
    }));
    let (_client, mut small) = local_connection(limits(4, charge - 1));
    assert!(
        matches!(small.try_send_control(walking.clone()), Err(SendRejected::TooLarge(returned)) if returned == walking)
    );
    let (mut client, mut server) = local_connection(limits(4, 64 * 1024));
    server.try_send_control(walking.clone()).unwrap();
    assert!(matches!(
        client.try_receive_control(ReceiveLimits {
            owned_bytes: NonZeroUsize::new(charge - 1).unwrap(),
            construction_extra_bytes: 0,
        }),
        Err(ReceiveError::TooLarge)
    ));

    let progress = MotionProgress::new(tick(13), sampled).unwrap();
    let controls = [
        ServerControl::MovementSwitched(Box::new(MovementSwitchOutcome::Flying)),
        ServerControl::MovementSwitched(Box::new(MovementSwitchOutcome::WalkRejected(
            MotionRejection::NoSafeSpawn,
        ))),
        walking,
        ServerControl::CharacterStream(Box::new(MotionStream::Progress(progress))),
    ];
    for control in &controls {
        server.try_send_control(control.clone()).unwrap();
    }
    for control in controls {
        assert_eq!(client.try_receive_control(receive_limits()), Ok(control));
    }
}

// 地形暂缺时可以确认输入槽已结束，原权威姿势仍携带实际求解的 tick 和切点。
#[test]
fn motion_progress_keeps_pose_and_input_time_distinct() {
    let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let sampled = MotionPose {
        pose: Pose::new(Frame::from(key), [4.5, 4.0, 8.5]).unwrap(),
        tick: tick(12),
        terrain_at: CommitPoint::baseline(run()),
    };
    assert_eq!(MotionProgress::new(tick(11), sampled), None);
    let progress = MotionProgress::new(tick(14), sampled).unwrap();
    assert_eq!(progress.through_tick(), tick(14));
    assert_eq!(progress.sampled(), sampled);
    let status = ServerControl::CharacterStream(Box::new(MotionStream::Progress(progress)));
    let (mut client, mut server) = local_connection(limits(4, 64 * 1024));
    let spawn = ServerControl::CharacterStream(Box::new(MotionStream::Spawned {
        sampled,
        future_ticks: tick(12),
    }));
    server.try_send_control(spawn.clone()).unwrap();
    assert_eq!(client.try_receive_control(receive_limits()).unwrap(), spawn);
    server.try_send_control(status.clone()).unwrap();
    assert!(matches!(
        client.try_receive_control(ReceiveLimits {
            owned_bytes: NonZeroUsize::new(
                size_of::<ServerControl>() + size_of::<MotionStream>() - 1
            )
            .unwrap(),
            construction_extra_bytes: 0,
        }),
        Err(ReceiveError::TooLarge)
    ));
    server.try_send_control(status.clone()).unwrap();
    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        status
    );
}
