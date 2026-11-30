use edit::{EditContent, EditMode, EditShape, Precondition};
use interaction::Action;
use net::{
    ClientControl, EditAim, EditOutcome, EditRejectReason, PickIntent, ServerControl,
    ServerTransport,
};
use query::{PickedContent, VoxelPick};
use replica::GroupId;
use space::{SpaceId, WorldPos};
use voxel::{ColumnKind, NaturalSample, VoxelSample};

use super::super::fixtures::{at, receive_limits};
use super::prediction::{Scene, sample};

const GROUP: GroupId = GroupId(0);
const CENTER: WorldPos = WorldPos::new(SpaceId(1), [i64::MIN + 31, i64::MIN + 16, i64::MIN + 16]);

fn intent(rock: voxel::NaturalId) -> PickIntent {
    PickIntent {
        aim: EditAim::Character {
            direction: [0.0, 0.0, -1.0],
        },
        expected: VoxelPick {
            target: CENTER,
            content: PickedContent::Natural(NaturalSample::saturated(rock)),
            place: Some(CENTER.checked_offset([1, 0, 0]).unwrap()),
        },
        action: Action::RemoveCell,
    }
}

// 选取意图解析出的命令驱动预测；传输满时完整选取载荷留队并在容量恢复后原样发送。
#[test]
fn picked_edit_predicts_and_preserves_intent_under_transport_backpressure() {
    let mut scene = Scene::new();
    let rock = scene.rock();
    let placed = scene
        .client()
        .submit_edit_with_prediction(
            GROUP,
            EditShape::Voxel(CENTER),
            EditMode::Place(EditContent::Natural(rock)),
            Precondition::None,
        )
        .unwrap();
    assert_eq!(
        sample(placed.prediction.unwrap().view(), CENTER)
            .natural
            .material(),
        rock
    );
    let mut other_edits = vec![placed.op];
    other_edits.extend((2..9).map(|offset| {
        let pos = CENTER.checked_offset([offset, 0, 0]).unwrap();
        scene
            .client()
            .submit_edit(
                EditShape::Voxel(pos),
                EditMode::Remove(ColumnKind::Natural),
                Precondition::None,
            )
            .unwrap()
    }));
    let intent = intent(rock);
    let predicted = scene
        .client()
        .submit_picked_edit_with_prediction(GROUP, intent.clone())
        .unwrap();
    assert_eq!(
        sample(predicted.prediction.unwrap().view(), CENTER),
        VoxelSample::AIR
    );

    scene.app.update();
    for expected in other_edits {
        assert!(matches!(
            scene.server.try_receive(receive_limits()).unwrap(),
            ClientControl::SubmitEdit(command) if command.op_id == expected
        ));
    }
    scene.app.update();
    assert!(matches!(
        scene.server.try_receive(receive_limits()).unwrap(),
        ClientControl::SubmitPickedEdit { op_id, intent: actual }
            if op_id == predicted.op && *actual == intent
    ));
}

// 服务端拒绝玩家工具命令后撤销该命令的投影，并保留前序已应用操作的预测。
#[test]
fn rejected_picked_edit_cancels_its_prediction() {
    let mut scene = Scene::new();
    let rock = scene.rock();
    let placed = scene
        .client()
        .submit_edit_with_prediction(
            GROUP,
            EditShape::Voxel(CENTER),
            EditMode::Place(EditContent::Natural(rock)),
            Precondition::None,
        )
        .unwrap();
    let intent = intent(rock);
    let picked = scene
        .client()
        .submit_picked_edit_with_prediction(GROUP, intent.clone())
        .unwrap();
    assert_eq!(
        sample(picked.prediction.unwrap().view(), CENTER),
        VoxelSample::AIR
    );

    scene.app.update();
    assert!(matches!(
        scene.server.try_receive(receive_limits()).unwrap(),
        ClientControl::SubmitEdit(command) if command.op_id == placed.op
    ));
    assert!(matches!(
        scene.server.try_receive(receive_limits()).unwrap(),
        ClientControl::SubmitPickedEdit { op_id, intent: actual }
            if op_id == picked.op && *actual == intent
    ));
    scene
        .server
        .try_send_control(ServerControl::EditOutcome {
            op_id: placed.op,
            outcome: EditOutcome::Applied { at: at(1) },
        })
        .unwrap();
    scene.app.update();
    scene
        .server
        .try_send_control(ServerControl::EditOutcome {
            op_id: picked.op,
            outcome: EditOutcome::Rejected(EditRejectReason::PreconditionFailed),
        })
        .unwrap();
    scene.app.update();

    assert_eq!(sample(&scene.view(), CENTER).natural.material(), rock);
    assert!(scene.client().take_replayed_predictions(GROUP).is_empty());
}
