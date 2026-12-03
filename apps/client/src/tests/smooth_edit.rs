use std::{
    path::Path,
    sync::{Arc, Mutex, PoisonError},
    thread,
    time::{Duration, Instant},
};

use bevy::{
    input::{
        ButtonState, InputPlugin,
        keyboard::{Key, KeyboardInput},
        mouse::MouseButtonInput,
    },
    prelude::*,
    window::PrimaryWindow,
};
use render::NaturalChunk;
use replica::{ClientSession, ClientSet, PresentationView};
use space::{ChunkKey, WorldPos};
use storage::{SaveProbe, SaveProbePoint, StorageError};
use voxel::{ChunkIndex, Lookup, NaturalSample};
use world_state::{CommitPoint, WorldRun};

use crate::{
    camera::{CameraFrame, FlyCamera},
    config::Options,
    edit_interaction::EditInteractionState,
    edit_pick::EditPick,
    retirement::RetirementWorker,
    runtime::{ClientRuntime, GROUP},
    startup::{start, start_with_save_probe},
    world_owner::WorldOwner,
    world_switch::{self, WorldScene, WorldSwitch},
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    lifecycle_support::{await_position, lifecycle_options},
};

fn window(app: &mut App) -> Entity {
    app.world_mut()
        .query_filtered::<Entity, With<PrimaryWindow>>()
        .single(app.world())
        .unwrap()
}

pub(super) fn tap(app: &mut App, key_code: KeyCode, logical_key: Key) {
    let window = window(app);
    app.world_mut().write_message(KeyboardInput {
        key_code,
        logical_key: logical_key.clone(),
        state: ButtonState::Pressed,
        text: None,
        repeat: false,
        window,
    });
    app.update();
    app.world_mut().write_message(KeyboardInput {
        key_code,
        logical_key,
        state: ButtonState::Released,
        text: None,
        repeat: false,
        window,
    });
}

pub(super) fn press_mouse(app: &mut App, button: MouseButton) {
    let window = window(app);
    app.world_mut().write_message(MouseButtonInput {
        button,
        state: ButtonState::Pressed,
        window,
    });
    app.update();
    app.world_mut().write_message(MouseButtonInput {
        button,
        state: ButtonState::Released,
        window,
    });
}

pub(super) fn press_left(app: &mut App) {
    press_mouse(app, MouseButton::Left);
}

pub(super) fn press_right(app: &mut App) {
    press_mouse(app, MouseButton::Right);
}

pub(super) fn presentation(world: &World) -> Option<PresentationView> {
    world.get_resource::<ClientSession>()?.presentation(GROUP)
}

fn sample(view: &PresentationView, pos: WorldPos) -> Option<NaturalSample> {
    let Lookup::Known(snapshot) = view.snapshot(ChunkKey::containing(pos)) else {
        return None;
    };
    Some(
        snapshot
            .data()
            .data()
            .get(ChunkIndex::containing(pos))
            .natural,
    )
}

pub(super) fn camera(app: &mut App) -> Transform {
    *app.world_mut()
        .query_filtered::<&Transform, With<FlyCamera>>()
        .single(app.world())
        .unwrap()
}

pub(super) fn aim_at_seam(app: &mut App) -> WorldPos {
    aim_at(app, 15.75, |view, pos| {
        pos.checked_offset([1, 2, 0])
            .ok()
            .and_then(|other| sample(view, other))
            .is_some_and(|sample| !sample.is_inside())
    })
}

fn aim_at(
    app: &mut App,
    x: f32,
    accepts: impl Fn(&PresentationView, WorldPos) -> bool,
) -> WorldPos {
    let view = presentation(app.world()).unwrap();
    let frame = app.world().resource::<CameraFrame>().0;
    let mut picking = EditPick::default();
    let (pose, hit) = [5.75, 0.75, 10.75, -4.25, 15.75]
        .into_iter()
        .flat_map(|y| (6_u8..26).map(move |z| (y, z)))
        .find_map(|(y, z)| {
            let pose = Transform::from_xyz(x, y, f32::from(z) * 0.5 + 0.25)
                .looking_to(Vec3::NEG_Y, Vec3::Z);
            let hit = picking.select_ready_for_test(&view, frame, &pose)?;
            accepts(&view, hit.place?).then_some((pose, hit))
        })
        .expect("预期地形夹具在指定位置有可填表面");
    *app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap() = pose;
    advance_until(app, "共享选取已生成放置预览", |world| {
        let preview = world.resource::<EditPick>().preview?;
        (preview.pick == hit && preview.anchors[1] == hit.place).then_some(())
    });
    hit.place.unwrap()
}

#[track_caller]
pub(super) fn advance_until<T>(
    app: &mut App,
    label: &str,
    mut ready: impl FnMut(&World) -> Option<T>,
) -> T {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(result) = ready(app.world()) {
            return result;
        }
        assert!(app.should_exit().is_none(), "等待 {label} 时应用退出");
        assert!(Instant::now() < deadline, "等待 {label} 超时");
        app.update();
        thread::yield_now();
    }
}

fn displayed(world: &World, view: &PresentationView, keys: [ChunkKey; 2]) -> bool {
    let Some(display) = world.resource::<ClientRuntime>().display() else {
        return false;
    };
    keys.into_iter().all(|key| matches!(display.displayed(key), Lookup::Known(record) if record.sources().matches_payload(|source| view.snapshot(source))))
}

pub(super) fn await_saved_display(
    app: &mut App,
    after: CommitPoint,
    keys: [ChunkKey; 2],
) -> CommitPoint {
    advance_until(app, "两侧确认、耐久和显示采用", |world| {
        let at = world.resource::<EditInteractionState>().last_applied()?;
        let view = presentation(world)?;
        let session = world.resource::<ClientSession>();
        (at.compare(after).is_ok_and(std::cmp::Ordering::is_gt)
            && view
                .confirmed()
                .at()?
                .compare(at)
                .is_ok_and(std::cmp::Ordering::is_ge)
            && keys.into_iter().all(|key| !view.predicts(key))
            && session.is_commit_saved(at)
            && displayed(world, &view, keys))
        .then_some(at)
    })
}

#[derive(Resource, Default)]
pub(super) struct HoldReceive(pub(super) bool);

fn receiving(hold: Res<HoldReceive>) -> bool {
    !hold.into_inner().0
}

#[derive(Default)]
struct FailFirstWrite(Mutex<Vec<CommitPoint>>);

impl SaveProbe for FailFirstWrite {
    fn at(&self, event: SaveProbePoint, through: CommitPoint) -> Result<(), StorageError> {
        if event == SaveProbePoint::BeforeCommit {
            let mut attempts = self.0.lock().unwrap();
            attempts.push(through);
            if attempts.len() == 1 {
                return Err(StorageError::Io(std::io::Error::other("模拟磁盘满")));
            }
        }
        Ok(())
    }
}

pub(super) fn start_persistent(directory: &Path, probe: Option<&Arc<dyn SaveProbe>>) -> App {
    let mut options = lifecycle_options(terrain_display::NaturalView::default());
    let args = ["--world".into(), directory.as_os_str().to_owned()];
    options.world = Options::parse(args).unwrap().unwrap().world;
    let (factory, integrated) = probe
        .map_or_else(
            || start(&options),
            |probe| start_with_save_probe(&options, probe),
        )
        .unwrap();
    let mut app = App::new();
    app.add_plugins(InputPlugin)
        .init_resource::<HoldReceive>()
        .configure_sets(Update, ClientSet::Receive.run_if(receiving));
    let (mut app, host, _) = headless_integrated(app, &options, integrated);
    super::lifecycle_support::install_mesher_selection(&mut app);
    let owner = WorldOwner::new(host, factory, RetirementWorker::start().unwrap());
    world_switch::install(&mut app, owner, WorldScene::new(&options).unwrap());
    app
}

pub(super) fn await_reopened(
    app: &mut App,
    old: WorldRun,
    expected: CommitPoint,
) -> PresentationView {
    advance_until(app, "F8 重开并采用持久副本", |world| {
        let session = world.get_resource::<ClientSession>()?;
        let view = presentation(world)?;
        (matches!(world.resource::<WorldSwitch>(), WorldSwitch::Active)
            && session.run() != old
            && session.run().world == old.world
            && view.confirmed().at()?.seq() == expected.seq()
            && session.saved_watermark()?.point().seq() == expected.seq())
        .then_some(view)
    })
}

pub(super) fn durable_at_host(world: &World) -> Option<CommitPoint> {
    Some(
        world
            .get_non_send::<WorldOwner>()?
            .storage_status()?
            .saved
            .point(),
    )
}

fn await_speculative_display(app: &mut App, keys: [ChunkKey; 2]) {
    advance_until(app, "预测显示采用", |world| {
        let view = presentation(world)?;
        (keys.into_iter().all(|key| view.predicts(key)) && displayed(world, &view, keys))
            .then_some(())
    });
}

fn pick_raised(app: &mut App, view: &PresentationView) -> WorldPos {
    let pose = camera(app);
    let frame = app.world().resource::<CameraFrame>().0;
    let hit = EditPick::default()
        .select_ready_for_test(view, frame, &pose)
        .unwrap();
    advance_until(app, "预测曲面的编辑预览", |world| {
        let preview = world.resource::<EditPick>().preview?;
        (preview.pick == hit && preview.smooth && preview.anchors[0] == Some(hit.target))
            .then_some(hit.target)
    })
}

// 第二笔键鼠编辑在第一笔尚未确认时拾取预测凸面；两侧显示收敛且 F8 同档重开保持样本。
#[test]
fn smooth_input_edits_the_chunk_seam_and_survives_f8_reopen() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let mut app = start_persistent(dir.path(), None);
    await_position(&mut app, [0; 3]);
    let anchor = aim_at_seam(&mut app);
    let other = anchor.checked_offset([1, 2, 0]).unwrap();
    let keys = [ChunkKey::containing(anchor), ChunkKey::containing(other)];
    assert_ne!(keys[0], keys[1]);
    let baseline = presentation(app.world()).unwrap();
    assert!(!sample(&baseline, other).unwrap().is_inside());
    let at = baseline.confirmed().at().unwrap();
    tap(&mut app, KeyCode::Digit2, Key::Character("2".into()));
    app.world_mut().resource_mut::<HoldReceive>().0 = true;
    press_right(&mut app);
    let prediction = presentation(app.world()).unwrap();
    assert!(keys.into_iter().all(|key| prediction.predicts(key)));
    assert_eq!(prediction.confirmed().at(), Some(at));
    assert!(sample(&prediction, other).unwrap().is_inside());
    await_speculative_display(&mut app, keys);
    let filled_at = advance_until(&mut app, "仅宿主耐久完成第一笔", |world| {
        durable_at_host(world)
            .filter(|saved| saved.compare(at).is_ok_and(std::cmp::Ordering::is_gt))
    });

    let raised = pick_raised(&mut app, &prediction);
    assert!(raised.coords[1] > anchor.coords[1]);
    press_left(&mut app);
    let cut = presentation(app.world()).unwrap();
    assert_eq!(cut.confirmed().at(), Some(at));
    assert!(!sample(&cut, raised).unwrap().is_inside());
    await_speculative_display(&mut app, keys);
    app.world_mut().resource_mut::<HoldReceive>().0 = false;
    let carved_at = await_saved_display(&mut app, filled_at, keys);
    let edited = presentation(app.world()).unwrap();
    let positions = [anchor, other, raised];
    let samples = positions.map(|pos| sample(&edited, pos).unwrap());
    assert_ne!(
        samples,
        positions.map(|pos| sample(&baseline, pos).unwrap())
    );
    tap(&mut app, KeyCode::F8, Key::F8);
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Confirming
    ));
    tap(&mut app, KeyCode::Enter, Key::Enter);
    let reopened = await_reopened(&mut app, at.run(), carved_at);
    assert_eq!(
        positions.map(|pos| sample(&reopened, pos).unwrap()),
        samples
    );
}

// 双故障时撤下真正依赖预测的资产；覆盖期间首次构建的等价边带仍保留同一 Mesh。
#[test]
fn runtime_fault_retires_only_assets_that_read_changed_prediction_bricks() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let writes = Arc::new(FailFirstWrite::default());
    let probe: Arc<dyn SaveProbe> = writes.clone();
    let mut app = start_persistent(dir.path(), Some(&probe));
    await_position(&mut app, [0; 3]);
    let anchor = aim_at(&mut app, 7.75, |_, _| true);
    let root = ChunkKey::containing(anchor);
    let neighbor = root.checked_offset([1, 0, 0]).unwrap();
    let baseline = presentation(app.world()).unwrap().confirmed().at().unwrap();
    tap(&mut app, KeyCode::Digit2, Key::Character("2".into()));
    app.world_mut().resource_mut::<HoldReceive>().0 = true;
    press_right(&mut app);
    let view = presentation(app.world()).unwrap();
    assert!(view.predicts(root));
    assert!(!view.predicts(neighbor));
    // 切换网格算法，确保邻块的当前资产在覆盖已经存在后首次构建和安装。
    let mode = terrain_display::NaturalView::Surface(mesh::NaturalMethod::MarchingCubes);
    app.world_mut()
        .resource_mut::<devtools::MeshSelection>()
        .request(mode);
    super::lifecycle_support::await_mode(&mut app, mode);
    let mut query = app.world_mut().query::<(&NaturalChunk, &Mesh3d)>();
    let mut mesh_id = |world: &World, key| {
        query
            .iter(world)
            .find_map(|(chunk, mesh)| (chunk.0 == key).then_some(mesh.id()))
    };
    let world = app.world();
    let speculative = mesh_id(world, root).expect("编辑块的预测资产已安装");
    let retained = mesh_id(world, neighbor).expect("邻块的等价资产已安装");
    let display = world.resource::<ClientRuntime>().display().unwrap();
    for (key, equivalent) in [(root, false), (neighbor, true)] {
        let Lookup::Known(record) = display.displayed(key) else {
            panic!("缺少 {key:?} 的显示记录");
        };
        assert!(record.sources().chunk_keys().any(|source| source == root));
        let same_samples =
            |left: &world_state::ChunkSnapshot, right: &world_state::ChunkSnapshot, masks| {
                left.data()
                    .data()
                    .differing_bricks_in(right.data().data(), masks)
                    == [0; 3]
            };
        let visible = record
            .sources()
            .rebound_using(|source| view.snapshot(source), same_samples)
            .expect("当前资产与冻结表现输入等价");
        assert_eq!(
            visible
                .rebound_using(|source| view.confirmed().snapshot(source), same_samples)
                .is_some(),
            equivalent,
            "{key:?} 的实读 Brick 与确认基底等价性"
        );
    }
    let failed = advance_until(&mut app, "原批保存失败", |world| {
        world
            .get_non_send::<WorldOwner>()?
            .storage_status()?
            .fault?;
        writes.0.lock().unwrap().first().copied()
    });
    app.world_mut()
        .resource_mut::<ClientRuntime>()
        .fail("测试运行故障".into());
    app.update();
    let world = app.world();
    assert!(matches!(
        world.resource::<WorldSwitch>(),
        WorldSwitch::Active
    ));
    assert!(app.should_exit().is_none());
    assert!(presentation(world).unwrap().predicts(root));
    assert_eq!(mesh_id(world, root), None);
    assert_eq!(mesh_id(world, neighbor), Some(retained));
    assert!(world.resource::<Assets<Mesh>>().contains(retained));
    assert_eq!(durable_at_host(world), Some(baseline));
    assert_eq!(*writes.0.lock().unwrap(), [failed]);
    advance_until(&mut app, "预测资产按预算回收", |world| {
        assert!(matches!(
            world.resource::<WorldSwitch>(),
            WorldSwitch::Active
        ));
        (!world.resource::<Assets<Mesh>>().contains(speculative)).then_some(())
    });

    tap(&mut app, KeyCode::F9, Key::F9);
    advance_until(&mut app, "原批 F9 耐久", |world| {
        (durable_at_host(world) == Some(failed)).then_some(())
    });
    assert_eq!(*writes.0.lock().unwrap(), [failed, failed]);
}

// 保存失败保留已发布凸面；下一笔挖除的预测回退，F9 耐久确认原批且不产生新提交。
#[test]
fn smooth_save_fault_rewinds_rejection_and_f9_retries_the_original_batch() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let writes = Arc::new(FailFirstWrite::default());
    let probe: Arc<dyn SaveProbe> = writes.clone();
    let mut app = start_persistent(dir.path(), Some(&probe));
    await_position(&mut app, [0; 3]);
    let anchor = aim_at_seam(&mut app);
    let other = anchor.checked_offset([1, 2, 0]).unwrap();
    let keys = [ChunkKey::containing(anchor), ChunkKey::containing(other)];
    let baseline = presentation(app.world()).unwrap().confirmed().at().unwrap();
    tap(&mut app, KeyCode::Digit2, Key::Character("2".into()));
    press_right(&mut app);
    let (applied, filled) =
        advance_until(&mut app, "已发布并显示、但保存故障", |world| {
            let owner = world.get_non_send::<WorldOwner>()?;
            let state = world.resource::<EditInteractionState>();
            let at = state.last_applied()?;
            let view = presentation(world)?;
            (owner.storage_status()?.fault.is_some()
                && view.confirmed().at() == Some(at)
                && displayed(world, &view, keys))
            .then_some((at, view))
        });
    assert_eq!(durable_at_host(app.world()), Some(baseline));
    let raised = pick_raised(&mut app, &filled);
    assert!(raised.coords[1] > anchor.coords[1]);
    press_left(&mut app);
    assert!(
        !sample(&presentation(app.world()).unwrap(), raised)
            .unwrap()
            .is_inside()
    );
    advance_until(&mut app, "停写拒绝并恢复确认显示", |world| {
        let view = presentation(world)?;
        let state = world.resource::<EditInteractionState>();
        (state.title_suffix(true)?.contains("拒绝：保存故障停写")
            && keys.into_iter().all(|key| !view.predicts(key))
            && sample(&view, raised)?.is_inside()
            && displayed(world, &view, keys))
        .then_some(())
    });
    assert_eq!(*writes.0.lock().unwrap(), [applied]);
    tap(&mut app, KeyCode::F9, Key::F9);
    assert_eq!(await_saved_display(&mut app, baseline, keys), applied);
    assert_eq!(*writes.0.lock().unwrap(), [applied, applied]);
}
