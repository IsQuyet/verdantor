use std::num::{NonZeroU64, NonZeroUsize};

use character::WalkIntent;
use net::{
    ClientControl, ClientTransport, MotionInput, MotionRejection, MotionResponse, ReceiveError,
    ReceiveLimits, ServerControl, ServerTransport, local_connection,
};

use super::fixtures::{limits, receive_limits};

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
        reason: MotionRejection::OutsideInterest,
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
