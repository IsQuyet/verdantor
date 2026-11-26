//! 编辑命令与已保存水位控制消息在进程内传输上的顺序与容量合同测试。

use edit::{EditCommand, EditContent, OpId, Precondition};
use net::{
    ClientControl, ClientTransport, EditOutcome, EditRejectReason, ServerControl, ServerTransport,
    local_connection,
};
use space::{SpaceId, WorldPos};
use voxel::BlockId;
use world_state::{CommitPoint, CommitSeq, RunEpoch, SavedWatermark, WorldId, WorldRun};

use super::fixtures::{limits, receive_limits};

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
