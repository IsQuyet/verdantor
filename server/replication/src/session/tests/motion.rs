use std::num::NonZeroU64;

use character::WalkIntent;
use net::{ClientControl, MotionInput, MotionRejection, MotionResponse, ServerControl};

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
