use std::{sync::Arc, time::Instant};

use bevy_app::App;
use content::{CompiledContent, ContentChunk, PackSource, SOURCE_FORMAT_VERSION, compile};
use edit::{EditContent, EditMode, EditShape, OpId, Precondition, SphereBrush};
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ClientControl, EditOutcome, EditRejectReason,
    InterestApproval, LocalServer, ServerControl, ServerTransport,
};
use replica::{
    AdoptOutcome, ClientSession, GroupId, PresentationView, ViewChangeScope, install_client,
};
use space::{ChunkKey, ChunkRange, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world_state::{BrickChanges, ChunkSnapshot, ChunkUpdate, ColumnVersion, GenerationId};

use super::super::fixtures::{at, batch, receive_limits, run};
use super::fixtures::{connection, limits, session};

const GROUP: GroupId = GroupId(0);
const CENTER: WorldPos = WorldPos::new(SpaceId(1), [i64::MIN + 31, i64::MIN + 16, i64::MIN + 16]);

pub(super) struct Scene {
    pub(super) app: App,
    pub(super) server: LocalServer,
    content: Arc<CompiledContent>,
    approval: InterestApproval,
}

impl Scene {
    pub(super) fn new() -> Self {
        let pack = PackSource::parse(
            &format!(
                r#"{{"format_version":{SOURCE_FORMAT_VERSION},"id":"test","dependencies":[]}}"#
            ),
            r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
        )
        .unwrap();
        let content = Arc::new(compile(&[pack]).unwrap());
        let (transport, mut server) = connection(8);
        let mut client =
            ClientSession::new(run(), Arc::clone(&content), session(), limits(), transport)
                .unwrap();
        let key = ChunkKey::containing(CENTER);
        let sub = client.request(GROUP, key, 1, 0, 0, 0).unwrap();
        let mut app = App::new();
        install_client(&mut app, client).unwrap();
        app.update();
        let ClientControl::Subscribe {
            subscription,
            request,
        } = server.try_receive(receive_limits()).unwrap()
        else {
            panic!("应发送订阅");
        };
        assert_eq!(subscription, sub);
        let approval = InterestApproval::from_request(sub, request, 1, 0).unwrap();
        let mut scene = Self {
            app,
            server,
            content,
            approval,
        };
        let keys: Vec<_> = ChunkRange::around(key, 1).keys().collect();
        let id = scene.manifest(1, BatchChange::Snapshot { at: at(0) }, keys.clone());
        for key in keys {
            scene.send_chunk(id, key, 0, NaturalId(0));
        }
        scene.app.update();
        scene.adopt(id);
        scene.app.update();
        assert!(
            matches!(scene.server.try_receive(receive_limits()).unwrap(), ClientControl::Installed { batch, .. } if batch == id)
        );
        let _initial = scene.client().take_presentation_changes(GROUP).unwrap();
        scene
    }

    pub(super) fn client(&mut self) -> bevy_ecs::prelude::Mut<'_, ClientSession> {
        self.app.world_mut().resource_mut::<ClientSession>()
    }

    fn manifest(&mut self, serial: u64, change: BatchChange, keys: Vec<ChunkKey>) -> BatchId {
        let id = batch(self.approval.subscription(), serial);
        self.server
            .try_send_control(ServerControl::Manifest(
                BatchManifest::new(id, change, self.approval, keys).unwrap(),
            ))
            .unwrap();
        id
    }

    fn send_chunk(&mut self, batch: BatchId, key: ChunkKey, seq: u64, material: NaturalId) {
        let point = at(seq);
        let data = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(material),
            ..VoxelSample::AIR
        });
        let snapshot = ChunkSnapshot::new(
            key,
            GenerationId::from_hash(blake3::hash(b"prediction-test")),
            ContentChunk::new(Arc::clone(&self.content), data).unwrap(),
            [
                ColumnVersion::from_commit(point.seq()),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ],
            point,
            BrickChanges::from_sequences([[point.seq(); 64], [at(0).seq(); 64], [at(0).seq(); 64]]),
        )
        .unwrap();
        self.server
            .try_send_chunk(ChunkResult {
                batch,
                update: ChunkUpdate::full(snapshot),
            })
            .unwrap();
    }

    fn adopt(&mut self, expected: BatchId) {
        let now = Instant::now();
        let mut client = self.client();
        let ready = client.prepare(GROUP, now).unwrap().unwrap();
        assert_eq!(
            client.adopt(GROUP, ready, now).unwrap(),
            AdoptOutcome::Applied(expected)
        );
    }

    pub(super) fn rock(&self) -> NaturalId {
        self.content.natural_id("test:rock").unwrap()
    }

    pub(super) fn view(&self) -> PresentationView {
        self.app
            .world()
            .resource::<ClientSession>()
            .presentation(GROUP)
            .unwrap()
    }

    fn submit(&mut self, shape: EditShape, mode: EditMode) -> OpId {
        self.client()
            .submit_edit_with_prediction(GROUP, shape, mode, Precondition::None)
            .unwrap()
            .op
    }

    fn receive_outcome(&mut self, expected: OpId, outcome: EditOutcome) {
        assert!(
            matches!(self.server.try_receive(receive_limits()).unwrap(), ClientControl::SubmitEdit(cmd) if cmd.op_id == expected)
        );
        self.server
            .try_send_control(ServerControl::EditOutcome {
                op_id: expected,
                outcome,
            })
            .unwrap();
        self.app.update();
    }
}

pub(super) fn sample(view: &PresentationView, pos: WorldPos) -> VoxelSample {
    let Lookup::Known(snapshot) = view.snapshot(ChunkKey::containing(pos)) else {
        panic!("应有体素载荷");
    };
    snapshot.data().data().get(ChunkIndex::containing(pos))
}

// 跨区笔刷在同一覆盖中可见；生效回执和部分载荷均保留旧确认视图，整组采用一次替换覆盖。
#[test]
fn cross_chunk_prediction_stays_until_complete_adoption() {
    let mut scene = Scene::new();
    let other = CENTER.checked_offset([2, 0, 0]).unwrap();
    let keys = [ChunkKey::containing(CENTER), ChunkKey::containing(other)];
    let rock = scene.rock();
    let brush = EditShape::Sphere(SphereBrush::new(CENTER, [0.5; 3], 5.0).unwrap());
    let op = scene.submit(brush, EditMode::FillSmooth(rock));
    let predicted = scene.view();
    assert!(keys.into_iter().all(|key| predicted.predicts(key)));
    assert_eq!(sample(&predicted, other).natural.material(), rock);
    assert_eq!(predicted.confirmed().at(), Some(at(0)));
    scene.app.update();
    scene.receive_outcome(op, EditOutcome::Applied { at: at(1) });
    let id = scene.manifest(
        2,
        BatchChange::Delta {
            base: at(0),
            target: at(1),
        },
        keys.to_vec(),
    );
    scene.send_chunk(id, keys[0], 1, rock);
    scene.app.update();
    assert!(
        scene
            .client()
            .prepare(GROUP, Instant::now())
            .unwrap()
            .is_none()
    );
    let partial = scene.view();
    assert!(Arc::ptr_eq(predicted.confirmed(), partial.confirmed()));
    assert!(keys.into_iter().all(|key| partial.predicts(key)));
    scene.send_chunk(id, keys[1], 1, rock);
    scene.app.update();
    scene.adopt(id);
    let (adopted, scope) = scene
        .client()
        .take_presentation_changes(GROUP)
        .unwrap()
        .into_parts();
    assert_eq!(adopted.confirmed().at(), Some(at(1)));
    assert!(keys.into_iter().all(|key| !adopted.predicts(key)));
    assert!(
        matches!(scope, ViewChangeScope::Keys(changed) if keys.into_iter().all(|key| changed.contains(&key)))
    );
    assert_eq!(sample(&adopted, other).natural.material(), rock);
}

// 后一笔在旧覆盖上无变化或前置失配时仍留在途；前一笔被拒后可在基底上重新产生覆盖。
#[test]
fn dormant_predictions_replay_after_the_edit_that_suppressed_them_is_rejected() {
    use replica::PredictionMiss;
    for (condition, expected) in [
        (Precondition::None, PredictionMiss::NoChange),
        (
            Precondition::Expect {
                pos: CENTER,
                content: EditContent::Natural(NaturalId(0)),
            },
            PredictionMiss::StateRejected,
        ),
    ] {
        let mut scene = Scene::new();
        let other = CENTER.checked_offset([2, 0, 0]).unwrap();
        let brush = EditShape::Sphere(SphereBrush::new(CENTER, [0.5; 3], 5.0).unwrap());
        let mode = EditMode::FillSmooth(scene.rock());
        let first = scene
            .client()
            .submit_edit_with_prediction(GROUP, brush, mode, Precondition::None)
            .unwrap();
        let change = first.prediction.unwrap();
        assert!(change.changed().contains(&ChunkKey::containing(other)));
        assert_eq!(
            sample(change.view(), other).natural.material(),
            scene.rock()
        );
        let second = scene
            .client()
            .submit_edit_with_prediction(GROUP, brush, mode, condition)
            .unwrap();
        assert_eq!(second.prediction.unwrap_err(), expected);
        assert_eq!(
            scene.client().active_prediction_roots(GROUP, second.op),
            Some(&[][..])
        );
        assert!(scene.client().take_replayed_predictions(GROUP).is_empty());
        scene.app.update();
        scene.receive_outcome(
            first.op,
            EditOutcome::Rejected(EditRejectReason::Backpressure),
        );
        assert_eq!(scene.view().confirmed().at(), Some(at(0)));
        assert_eq!(
            sample(&scene.view(), other).natural.material(),
            scene.rock()
        );
        let mut replayed = scene.client().take_replayed_predictions(GROUP).into_iter();
        let (op, replay) = replayed.next().unwrap();
        assert!(replayed.next().is_none());
        assert_eq!(op, second.op);
        let roots = [ChunkKey::containing(CENTER), ChunkKey::containing(other)];
        for changed in [change.changed(), replay.changed()] {
            assert_eq!(changed.len(), roots.len());
            assert!(roots.iter().all(|key| changed.contains(key)));
        }
        assert_eq!(
            scene.client().active_prediction_roots(GROUP, op),
            Some(replay.changed())
        );
        assert_eq!(replay.view().confirmed().at(), Some(at(0)));
        assert_eq!(
            sample(replay.view(), other).natural.material(),
            scene.rock()
        );
        assert!(scene.client().take_replayed_predictions(GROUP).is_empty());
        scene.receive_outcome(
            second.op,
            EditOutcome::Rejected(EditRejectReason::Backpressure),
        );
        assert_eq!(scene.client().active_prediction_roots(GROUP, op), None);
        assert_eq!(sample(&scene.view(), other), VoxelSample::AIR);
        assert_eq!(
            sample(replay.view(), other).natural.material(),
            scene.rock()
        );
    }
}

// 同根块的命令各自报告本轮写入；已失配的操作仍在途，前置恢复后可再次写入。
#[test]
fn active_prediction_roots_follow_each_operation_through_rebase() {
    let mut scene = Scene::new();
    let b_pos = CENTER.checked_offset([2, 0, 0]).unwrap();
    let c_pos = CENTER.checked_offset([4, 0, 0]).unwrap();
    let root = ChunkKey::containing(b_pos);
    let rock = scene.rock();
    let place = EditMode::Place(EditContent::Natural(rock));
    let a = scene.submit(EditShape::Voxel(CENTER), place);
    let b = scene
        .client()
        .submit_edit_with_prediction(
            GROUP,
            EditShape::Voxel(b_pos),
            place,
            Precondition::Expect {
                pos: CENTER,
                content: EditContent::Natural(rock),
            },
        )
        .unwrap()
        .op;
    let c = scene.submit(EditShape::Voxel(c_pos), place);
    for op in [b, c] {
        assert_eq!(
            scene.client().active_prediction_roots(GROUP, op),
            Some(&[root][..])
        );
    }
    scene.app.update();
    scene.receive_outcome(a, EditOutcome::Rejected(EditRejectReason::Backpressure));
    assert_eq!(scene.client().active_prediction_roots(GROUP, a), None);
    assert_eq!(
        scene.client().active_prediction_roots(GROUP, b),
        Some(&[][..])
    );
    assert_eq!(
        scene.client().active_prediction_roots(GROUP, c),
        Some(&[root][..])
    );
    let view = scene.view();
    assert!(view.predicts(root));
    assert_eq!(sample(&view, b_pos), VoxelSample::AIR);
    assert_eq!(sample(&view, c_pos).natural.material(), rock);

    let a_root = ChunkKey::containing(CENTER);
    let id = scene.manifest(
        2,
        BatchChange::Delta {
            base: at(0),
            target: at(1),
        },
        vec![a_root],
    );
    scene.send_chunk(id, a_root, 1, rock);
    scene.app.update();
    scene.adopt(id);
    assert_eq!(
        scene.client().active_prediction_roots(GROUP, b),
        Some(&[root][..])
    );
    assert_eq!(sample(&scene.view(), b_pos).natural.material(), rock);
    assert!(scene.client().take_replayed_predictions(GROUP).is_empty());
}

// 首条命令被拒时，只撤掉这条命令的投影并重放后续操作；断开后撤掉仍待确认的投影。
#[test]
fn rejected_prediction_replays_remaining_edits_and_disconnect_clears_them() {
    let mut scene = Scene::new();
    let other = CENTER.checked_offset([2, 0, 0]).unwrap();
    let place = EditMode::Place(EditContent::Natural(scene.rock()));
    let first = scene.submit(EditShape::Voxel(CENTER), place);
    let second = scene.submit(EditShape::Voxel(other), place);
    scene.app.update();
    scene.receive_outcome(first, EditOutcome::Rejected(EditRejectReason::Backpressure));
    let view = scene.view();
    assert_eq!(sample(&view, CENTER), VoxelSample::AIR);
    assert_eq!(sample(&view, other).natural.material(), scene.rock());
    scene.receive_outcome(second, EditOutcome::Applied { at: at(1) });
    scene.client().disconnect();
    let view = scene.view();
    assert_eq!(sample(&view, other), VoxelSample::AIR);
    assert!(scene.client().take_presentation_changes(GROUP).is_some());
}
