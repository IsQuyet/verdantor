use std::num::NonZeroU64;

use character::{Pose, WalkIntent};
use net::{
    ClientControl, EditAim, MotionBatch, MotionPose, MotionRejection, MotionStream, MovementSwitch,
    MovementSwitchOutcome, ServerControl,
};
use space::{Frame, WorldPos};
use world_state::CommitPoint;

use super::scheduling_fixtures::{drain, two_subscriptions};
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

// 出生前批次属于协议错误，出生拒绝送达后可再次请求出生。
#[test]
fn motion_stream_rejects_pre_spawn_batches_and_allows_spawn_retry_after_rejection() {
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
        .push_back(ClientControl::SpawnCharacter);
    session
        .requests(&mut world, &mut 1, limits, 1, now)
        .unwrap();
    let tick = NonZeroU64::new(2).unwrap();
    session.advance_motion_stream(tick, NonZeroU64::MIN, &mut |_, work, _| {
        assert_eq!(work, crate::MotionWork::Spawn);
        Some(Ok(pose(&world, 2)))
    });
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(matches!(
        controls.as_slice(),
        [ServerControl::CharacterStream(response)]
            if matches!(response.as_ref(), MotionStream::Spawned { sampled, .. } if sampled.tick == tick)
    ));
}

// 切换回执在背压时形成模式屏障，旧输入与旧进度不可越过这个边界。
#[test]
fn movement_switch_retires_old_inputs_and_orders_the_new_progress() {
    let (mut world, mut session, limits, state, now) = two_subscriptions();
    session.supply(&mut world, limits, 16, now).unwrap();
    drain(&mut state.lock().unwrap());
    let tick = |value| NonZeroU64::new(value).unwrap();
    let frame = pose(&world, 1).pose.frame();
    let camera = EditAim::LocalCamera {
        frame,
        eye: [1.0, 5.0, 1.0],
        direction: [0.0, -1.0, 0.0],
    };
    let character = EditAim::Character {
        direction: [0.0, -1.0, 0.0],
    };
    let walk = MovementSwitch::WalkNear {
        frame,
        eye: [1.0, 5.0, 1.0],
    };
    assert!(session.allows_player_aim(camera));
    session.request_spawn().unwrap();
    session.advance_motion_stream(tick(1), tick(8), &mut |_, _, _| Some(Ok(pose(&world, 1))));
    session.supply(&mut world, limits, 8, now).unwrap();
    drain(&mut state.lock().unwrap());
    assert!(session.allows_player_aim(character));
    assert!(!session.allows_player_aim(camera));

    session
        .ingest_motion_batch(&batch(6, vec![WalkIntent::new([1.0, 0.0]).unwrap()]))
        .unwrap();
    session.advance_motion_stream(tick(2), tick(8), &mut |_, _, _| Some(Ok(pose(&world, 2))));
    state.lock().unwrap().block_control = true;
    session.supply(&mut world, limits, 8, now).unwrap();
    session
        .request_movement_switch(MovementSwitch::Fly)
        .unwrap();
    assert!(!session.allows_player_aim(character));
    for time in [3, 4] {
        session.advance_motion_stream(tick(time), tick(8), &mut |_, _, _| {
            panic!("切飞后不可再推进旧角色")
        });
    }
    assert!(!session.needs_motion_actor());
    assert!(!session.allows_player_aim(camera));
    assert!(session.request_movement_switch(walk).is_err());
    state.lock().unwrap().block_control = false;
    session.supply(&mut world, limits, 8, now).unwrap();
    assert_eq!(
        drain(&mut state.lock().unwrap()).0,
        [ServerControl::MovementSwitched(Box::new(
            MovementSwitchOutcome::Flying
        ))]
    );
    assert!(session.allows_player_aim(camera));

    session.request_movement_switch(walk).unwrap();
    assert!(!session.allows_player_aim(camera));
    session.advance_motion_stream(tick(5), tick(8), &mut |_, work, _| {
        assert_eq!(
            work,
            crate::MotionWork::LandNear {
                frame,
                eye: [1.0, 5.0, 1.0]
            }
        );
        Some(Ok(pose(&world, 5)))
    });
    session.advance_motion_stream(tick(6), tick(8), &mut |_, work, _| {
        assert_eq!(
            work,
            crate::MotionWork::Step(None),
            "不得沿用前一个窗口的 tick 6 输入"
        );
        Some(Ok(pose(&world, 6)))
    });
    session.supply(&mut world, limits, 8, now).unwrap();
    let (controls, _) = drain(&mut state.lock().unwrap());
    assert!(matches!(
        controls.as_slice(),
        [ServerControl::MovementSwitched(switched), ServerControl::CharacterStream(progress)]
            if matches!(switched.as_ref(), MovementSwitchOutcome::Walking { sampled, .. } if sampled.tick == tick(5))
            && matches!(progress.as_ref(), MotionStream::Progress(progress) if progress.through_tick() == tick(6))
    ));
    assert!(session.allows_player_aim(character));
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
