use std::num::{NonZeroU64, NonZeroUsize};

use character::{Pose, WalkIntent};
use net::{
    ClientControl, ClientTransport, MotionBatch, MotionBatchError, MotionInput, MotionPose,
    MotionProgress, MotionRejection, MotionResponse, MotionStream, ReceiveError, ReceiveLimits,
    SendRejected, ServerControl, ServerTransport, local_connection,
};
use space::{ChunkKey, Frame, SpaceId};
use world_state::CommitPoint;

use super::fixtures::{limits, receive_limits, run};

// 运动输入与回执通过原有控制流，接收预算包含回执的盒内载荷。
#[test]
fn motion_uses_existing_control_queues_and_counts_boxed_response() {
    let (mut client, mut server) = local_connection(limits(4, 64 * 1024));
    let input = MotionInput {
        sequence: NonZeroU64::MIN,
        intent: WalkIntent::new([0.5, -0.25]).unwrap(),
    };
    client
        .try_send(ClientControl::MoveCharacter(input))
        .unwrap();
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::MoveCharacter(input)
    );
    let response = ServerControl::CharacterMotion(Box::new(MotionResponse::Rejected {
        sequence: input.sequence,
        reason: MotionRejection::NoSafeSpawn,
    }));
    server.try_send_control(response.clone()).unwrap();
    assert!(matches!(
        client.try_receive_control(ReceiveLimits {
            owned_bytes: NonZeroUsize::new(
                size_of::<ServerControl>() + size_of::<MotionResponse>() - 1
            )
            .unwrap(),
            construction_extra_bytes: 0,
        }),
        Err(ReceiveError::TooLarge)
    ));
    server.try_send_control(response.clone()).unwrap();
    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        response
    );
}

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
