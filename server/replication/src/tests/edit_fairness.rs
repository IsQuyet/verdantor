use std::{num::NonZeroU64, time::Instant};

use edit::{EditCommand, EditContent, OpId, Precondition};
use net::{
    ClientControl, ClientTransport, EditOutcome, EditRejectReason, ServerControl, SubscriptionId,
    local_connection,
};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox};

use super::{
    edit_flow::{edit_fixture, transport_limits},
    support::{RECEIVE_LIMITS, request},
};

// 每连接持续提交四条请求时，每轮只给八个全局配额，三个连接轮流让出配额。
#[test]
fn saturated_edit_budget_rotates_among_active_sessions() {
    use crate::EditDispatch;
    let now = Instant::now();
    let (_, stone, mut world, mut sessions, guard) = edit_fixture();
    let key = ChunkKey::new(SpaceId(0), [0; 3]).unwrap();
    let bounds = VoxelBox::new(key.origin(), RegionId::from(key).max_inclusive()).unwrap();
    let mut clients: [_; 3] = std::array::from_fn(|_| {
        let (mut client, server) = local_connection(transport_limits());
        let receipt = guard.acceptor().accept(server).unwrap();
        client
            .try_send(ClientControl::Subscribe {
                subscription: SubscriptionId::new(receipt.session(), NonZeroU64::MIN),
                request: request(bounds, 0, 1),
            })
            .unwrap();
        client
    });
    sessions.accept_queued(&guard.control());
    sessions.receive_requests(&mut world, 4, &mut || now);
    let mut accepted = [0; 3];
    let mut next = OpId::FIRST;
    for _ in 0..3 {
        for _ in 0..4 {
            for client in &mut clients {
                client
                    .try_send(ClientControl::SubmitEdit(EditCommand::place_voxel(
                        next,
                        key.origin(),
                        EditContent::Block(stone),
                        Precondition::None,
                    )))
                    .unwrap();
            }
            next = next.next().unwrap();
        }
        let mut remaining = 8;
        sessions.receive_requests_with_dispatch(&mut world, 4, &mut || now, None, |_, _, _| {
            EditDispatch::Ready(if remaining == 0 {
                EditOutcome::Rejected(EditRejectReason::Backpressure)
            } else {
                remaining -= 1;
                EditOutcome::NoChange
            })
        });
        assert_eq!(remaining, 0);
        sessions.supply(&mut world, 16, &mut || now);
        for (client, count) in clients.iter_mut().zip(&mut accepted) {
            while let Ok(message) = client.try_receive_control(RECEIVE_LIMITS) {
                if matches!(
                    message,
                    ServerControl::EditOutcome {
                        outcome: EditOutcome::NoChange,
                        ..
                    }
                ) {
                    *count += 1;
                }
            }
        }
    }
    assert_eq!(accepted, [8; 3]);
}
