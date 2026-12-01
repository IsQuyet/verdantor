use std::num::NonZeroU64;

use character::{Pose, WalkIntent};
use net::{
    ClientControl, MotionBatch, MotionInput, MotionPose, MotionRejection, MotionResponse,
    MotionStream, ServerControl,
};
use space::{Frame, WorldPos};
use world_state::CommitPoint;

use super::scheduling_fixtures::{drain, two_subscriptions};
use crate::session::scheduling::{ItemIdentity, OwnerSlot};

fn input(sequence: u64) -> MotionInput {
    MotionInput {
        sequence: NonZeroU64::new(sequence).unwrap(),
        intent: WalkIntent::IDLE,
    }
}

fn rejection(input: MotionInput) -> MotionResponse {
    MotionResponse::Rejected {
        sequence: input.sequence,
        reason: MotionRejection::Disabled,
    }
}

// 后续输入只在前一条输入的回执发送并释放唯一槽后才能进入模拟回调。
#[test]
fn movement_inputs_keep_their_receive_order_until_each_response_is_sent() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    state
        .lock()
        .unwrap()
        .requests
        .extend([input(1), input(2)].map(ClientControl::MoveCharacter));

    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    let mut advanced = Vec::new();
    session.advance_motion(&mut |_, movement, _| {
        advanced.push(movement.sequence);
        Some(rejection(movement))
    });
    assert_eq!(advanced, [NonZeroU64::MIN]);
    session.supply(&mut world, limits, 1, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(
        matches!(controls.as_slice(), [ServerControl::CharacterMotion(response)] if **response == rejection(input(1)))
    );

    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    session.advance_motion(&mut |_, movement, _| {
        advanced.push(movement.sequence);
        Some(rejection(movement))
    });
    assert_eq!(advanced, [NonZeroU64::MIN, NonZeroU64::new(2).unwrap()]);
}

// 唯一运动槽未释放时收到第二条输入会按协议拒绝该连接。
#[test]
fn receiving_another_movement_while_the_slot_is_occupied_is_invalid() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    state
        .lock()
        .unwrap()
        .requests
        .extend([input(1), input(2)].map(ClientControl::MoveCharacter));

    let result = session.requests(&mut world, &mut 1, limits, 2, now);

    assert!(matches!(
        result,
        Err(crate::DisconnectReason::InvalidRequest)
    ));
}

// 旧运动回执发送后仍锁定旧模式，不能借 SpawnCharacter 把已有角色当作新出生。
#[test]
fn legacy_motion_mode_rejects_spawn_after_its_response_is_sent() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::MoveCharacter(input(1)));
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    session.advance_motion(&mut |_, movement, _| Some(rejection(movement)));
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(matches!(
        controls.as_slice(),
        [ServerControl::CharacterMotion(response)] if **response == rejection(input(1))
    ));

    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::SpawnCharacter);
    assert!(matches!(
        session.requests(&mut world, &mut 1, limits, 1, now),
        Err(crate::DisconnectReason::InvalidRequest)
    ));
}

// 控制通道 Full 时同一响应与请求身份留在 owner 槽，恢复后只消耗一个发送预算。
#[test]
fn full_control_channel_preserves_the_same_motion_response_and_send_budget() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    let movement = input(7);
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::MoveCharacter(movement));
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    let expected = rejection(movement);
    session.advance_motion(&mut |_, _, _| Some(expected));

    {
        let mut queue = state.lock().unwrap();
        queue.block_control = true;
        queue.block_chunk = true;
    }
    for _ in 0..2 {
        session.supply(&mut world, limits, 8, now).unwrap();
    }
    let responsibility = session.scheduler.control.unwrap();
    assert_eq!(responsibility.owner, OwnerSlot::Motion);
    assert_eq!(responsibility.item, ItemIdentity::Motion(movement.sequence));
    assert_eq!(session.motion_sequence(), Some(movement.sequence));

    state.lock().unwrap().block_control = false;
    session.supply(&mut world, limits, 1, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(
        matches!(controls.as_slice(), [ServerControl::CharacterMotion(response)] if **response == expected)
    );
    assert_eq!(session.motion_sequence(), None);
}

fn pose(world: &world::Residency<worldgen::TerrainGenerator>, tick: u64) -> MotionPose {
    let anchor = WorldPos::new(space::SpaceId(1), [0; 3]);
    MotionPose {
        pose: Pose::new(Frame::new(anchor).unwrap(), [0.0, 1.0, 0.0]).unwrap(),
        tick: NonZeroU64::new(tick).unwrap(),
        terrain_at: CommitPoint::baseline(world.run_id()),
    }
}

fn batch(first_tick: u64, intents: Vec<WalkIntent>) -> MotionBatch {
    MotionBatch::new(
        NonZeroU64::new(first_tick).unwrap(),
        intents.into_boxed_slice(),
    )
    .unwrap()
}

// 多个连续批次可在任何回执发送前接纳，并逐个实际 tick 取用各自输入。
#[test]
fn motion_stream_consumes_contiguous_batches_without_waiting_for_receipts() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::SpawnCharacter);
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();

    session.advance_motion_stream(
        NonZeroU64::new(1).unwrap(),
        NonZeroU64::new(4).unwrap(),
        &mut |_, work, _| {
            assert_eq!(work, crate::MotionWork::Spawn);
            Some(Ok(pose(&world, 1)))
        },
    );
    state.lock().unwrap().requests.extend([
        ClientControl::MoveCharacterBatch(batch(
            2,
            vec![
                WalkIntent::new([1.0, 0.0]).unwrap(),
                WalkIntent::new([0.0, 1.0]).unwrap(),
            ],
        )),
        ClientControl::MoveCharacterBatch(batch(3, vec![WalkIntent::new([-1.0, 0.0]).unwrap()])),
    ]);
    session
        .requests(&mut world, &mut 1, limits, 2, now)
        .unwrap();

    let mut adopted = Vec::new();
    for tick in [2, 3] {
        session.advance_motion_stream(
            NonZeroU64::new(tick).unwrap(),
            NonZeroU64::new(4).unwrap(),
            &mut |_, work, _| {
                adopted.push(work);
                Some(Ok(pose(&world, tick)))
            },
        );
    }
    assert_eq!(
        adopted,
        [
            crate::MotionWork::Step(Some(WalkIntent::new([1.0, 0.0]).unwrap())),
            crate::MotionWork::Step(Some(WalkIntent::new([0.0, 1.0]).unwrap())),
        ]
    );
}

// 每个实际 tick 都结束输入槽，重复目标保留首项，迟到与窗口外输入不会被补走。
#[test]
fn motion_stream_bounds_and_deduplicates_inputs_and_steps_without_input() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::SpawnCharacter);
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    session.advance_motion_stream(
        NonZeroU64::new(1).unwrap(),
        NonZeroU64::new(2).unwrap(),
        &mut |_, _, _| Some(Ok(pose(&world, 1))),
    );

    state.lock().unwrap().requests.extend([
        ClientControl::MoveCharacterBatch(batch(
            1,
            vec![
                WalkIntent::new([0.0, 1.0]).unwrap(),
                WalkIntent::new([-1.0, 0.0]).unwrap(),
            ],
        )),
        ClientControl::MoveCharacterBatch(batch(2, vec![WalkIntent::new([1.0, 0.0]).unwrap()])),
        ClientControl::MoveCharacterBatch(batch(
            10_000,
            vec![WalkIntent::new([1.0, 0.0]).unwrap(); 10_000],
        )),
    ]);
    session
        .requests(&mut world, &mut 1, limits, 3, now)
        .unwrap();
    let mut adopted = Vec::new();
    session.advance_motion_stream(
        NonZeroU64::new(2).unwrap(),
        NonZeroU64::new(2).unwrap(),
        &mut |_, work, _| {
            adopted.push(work);
            Some(Ok(pose(&world, 2)))
        },
    );
    // tick 2 已结束后再来的重复输入会被丢弃；窗口上界为 tick 4。
    state.lock().unwrap().requests.extend([
        ClientControl::MoveCharacterBatch(batch(2, vec![WalkIntent::new([1.0, 0.0]).unwrap()])),
        ClientControl::MoveCharacterBatch(batch(5, vec![WalkIntent::new([1.0, 0.0]).unwrap()])),
    ]);
    session
        .requests(&mut world, &mut 1, limits, 2, now)
        .unwrap();
    for tick in [3, 4] {
        session.advance_motion_stream(
            NonZeroU64::new(tick).unwrap(),
            NonZeroU64::new(2).unwrap(),
            &mut |_, work, _| {
                adopted.push(work);
                Some(Err(MotionRejection::Disabled))
            },
        );
    }
    assert_eq!(
        adopted,
        [
            crate::MotionWork::Step(Some(WalkIntent::new([-1.0, 0.0]).unwrap())),
            crate::MotionWork::Step(None),
            crate::MotionWork::Step(None),
        ]
    );
}

// 出生回执在背压时保留首位，处理中间步骤只合并一个最新进度回执。
#[test]
fn motion_stream_backpressure_keeps_spawn_ahead_of_latest_progress() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::SpawnCharacter);
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    session.advance_motion_stream(
        NonZeroU64::new(1).unwrap(),
        NonZeroU64::new(2).unwrap(),
        &mut |_, _, _| Some(Ok(pose(&world, 1))),
    );
    state.lock().unwrap().block_control = true;
    session.supply(&mut world, limits, 8, now).unwrap();
    for tick in [2, 3] {
        session.advance_motion_stream(
            NonZeroU64::new(tick).unwrap(),
            NonZeroU64::new(2).unwrap(),
            &mut |_, _, _| Some(Err(MotionRejection::Disabled)),
        );
    }
    assert_eq!(
        session.motion_responsibility(),
        Some(crate::session::motion::MotionResponsibility::Spawn)
    );

    state.lock().unwrap().block_control = false;
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(matches!(
        controls.as_slice(),
        [
            ServerControl::CharacterStream(spawned),
            ServerControl::CharacterStream(progress),
        ] if matches!(spawned.as_ref(), MotionStream::Spawned { .. })
            && matches!(progress.as_ref(), MotionStream::Progress(progress) if progress.through_tick().get() == 3)
    ));
}

// 出生前批次属于协议错误，出生拒绝送达后可改选旧运动入口。
#[test]
fn motion_stream_rejects_pre_spawn_batches_and_allows_mode_retry_after_rejection() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::MoveCharacterBatch(batch(
            1,
            vec![WalkIntent::IDLE],
        )));
    assert!(matches!(
        session.requests(&mut world, &mut 1, limits, 1, now),
        Err(crate::DisconnectReason::InvalidRequest)
    ));

    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::SpawnCharacter);
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    session.advance_motion_stream(
        NonZeroU64::new(1).unwrap(),
        NonZeroU64::new(2).unwrap(),
        &mut |_, work, _| {
            assert_eq!(work, crate::MotionWork::Spawn);
            Some(Err(MotionRejection::NoSafeSpawn))
        },
    );
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(matches!(
        controls.as_slice(),
        [ServerControl::CharacterStream(response)]
            if matches!(response.as_ref(), MotionStream::SpawnRejected(MotionRejection::NoSafeSpawn))
    ));

    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::MoveCharacter(input(9)));
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    let mut legacy_retry = false;
    session.advance_motion(&mut |_, movement, _| {
        legacy_retry = movement.sequence == NonZeroU64::new(9).unwrap();
        Some(rejection(movement))
    });
    assert!(legacy_retry);
}

// 出生采样必须属于当前 tick，旧姿势的成功回调不会覆盖最近一次有效姿势。
#[test]
fn motion_stream_requires_current_tick_samples_for_spawn_and_step() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::SpawnCharacter);
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    session.advance_motion_stream(
        NonZeroU64::new(1).unwrap(),
        NonZeroU64::new(2).unwrap(),
        &mut |_, _, _| Some(Ok(pose(&world, 2))),
    );
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(matches!(
        controls.as_slice(),
        [ServerControl::CharacterStream(response)]
            if matches!(response.as_ref(), MotionStream::SpawnRejected(MotionRejection::Blocked))
    ));

    state
        .lock()
        .unwrap()
        .requests
        .push_back(ClientControl::SpawnCharacter);
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    session.advance_motion_stream(
        NonZeroU64::new(2).unwrap(),
        NonZeroU64::new(2).unwrap(),
        &mut |_, _, _| Some(Ok(pose(&world, 2))),
    );
    session.advance_motion_stream(
        NonZeroU64::new(3).unwrap(),
        NonZeroU64::new(2).unwrap(),
        &mut |_, work, _| {
            assert_eq!(work, crate::MotionWork::Step(None));
            Some(Ok(pose(&world, 2)))
        },
    );
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(matches!(
        controls.as_slice(),
        [
            ServerControl::CharacterStream(spawned),
            ServerControl::CharacterStream(progress),
        ] if matches!(spawned.as_ref(), MotionStream::Spawned { sampled, .. } if sampled.tick.get() == 2)
            && matches!(progress.as_ref(), MotionStream::Progress(progress)
                if progress.through_tick().get() == 3 && progress.sampled().tick.get() == 2)
    ));
}
