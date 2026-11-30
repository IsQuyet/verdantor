//! 编辑命令与已保存水位控制消息在进程内传输上的顺序与容量合同测试。

use edit::{EditCommand, EditContent, OpId, Precondition};
use interaction::Action;
use net::{
    ClientControl, ClientTransport, EditAim, EditOutcome, EditRejectReason, PickIntent,
    SendRejected, ServerControl, ServerTransport, local_connection,
};
use query::{PickedContent, VoxelPick};
use space::{ChunkKey, Frame, SpaceId, WorldPos};
use voxel::BlockId;
use world_state::{CommitPoint, CommitSeq, RunEpoch, SavedWatermark, WorldId, WorldRun};

use super::fixtures::{limits, receive_limits};

// 选取请求完整穿过本地传输，队列额度包含盒内的实际选取和视线。
#[test]
fn picked_edit_round_trips_and_charges_for_its_owned_payload() {
    let target = WorldPos::new(SpaceId(1), [31, 3, 4]);
    let request = ClientControl::SubmitPickedEdit {
        op_id: OpId::FIRST,
        intent: Box::new(PickIntent {
            aim: EditAim::LocalCamera {
                frame: Frame::from(ChunkKey::containing(target)),
                eye: [32.5, 3.5, 4.5],
                direction: [-1.0, 0.0, 0.0],
            },
            expected: VoxelPick {
                target,
                content: PickedContent::Block(BlockId(7)),
                place: None,
            },
            action: Action::RemoveCell,
        }),
    };
    let (mut small, _server) = local_connection(limits(8, size_of::<ClientControl>()));
    assert!(
        matches!(small.try_send(request.clone()), Err(SendRejected::TooLarge(returned)) if returned == request)
    );
    let (mut client, mut server) = local_connection(limits(
        8,
        size_of::<ClientControl>() + size_of::<PickIntent>(),
    ));
    client.try_send(request.clone()).unwrap();
    assert_eq!(server.try_receive(receive_limits()), Ok(request));
}

// 编辑命令、权威生效/拒绝回执与已保存水位通知通过可靠控制流按序传递。
#[test]
fn edit_commands_outcomes_and_watermarks_round_trip_in_order() {
    let (mut client, mut server) = local_connection(limits(8, 64 * 1024));
    let pos = WorldPos::new(SpaceId(0), [1, 2, 3]);
    let cmd = EditCommand::place_voxel(
        OpId::FIRST,
        pos,
        EditContent::Block(BlockId(7)),
        Precondition::None,
    );
    client
        .try_send(ClientControl::SubmitEdit(cmd))
        .expect("提交编辑命令应入队");
    assert_eq!(
        server.try_receive(receive_limits()).unwrap(),
        ClientControl::SubmitEdit(cmd)
    );

    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(9)),
        epoch: RunEpoch::FIRST,
    };
    let at = CommitPoint::new(run, CommitSeq::new(3));
    let applied = ServerControl::EditOutcome {
        op_id: OpId::FIRST,
        outcome: EditOutcome::Applied { at },
    };
    let rejected = ServerControl::EditOutcome {
        op_id: OpId::FIRST.next().unwrap(),
        outcome: EditOutcome::Rejected(EditRejectReason::TargetOccupied),
    };
    let watermark = ServerControl::SavedWatermark(SavedWatermark::from_confirmed(at));

    server.try_send_control(applied.clone()).unwrap();
    server.try_send_control(rejected.clone()).unwrap();
    server.try_send_control(watermark.clone()).unwrap();

    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        applied
    );
    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        rejected
    );
    assert_eq!(
        client.try_receive_control(receive_limits()).unwrap(),
        watermark
    );
}
