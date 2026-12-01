//! 用恢复的生成规格和真实玩家输入验收持久世界中的角色、选取与编辑。

use std::{
    path::Path,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use bevy::{
    input::{InputPlugin, keyboard::Key},
    prelude::*,
};
use content_io::{LoadLimits, load_packs};
use edit::{EditContent, EditMode, EditShape, Precondition};
use net::MotionPose;
use query::{PickedContent, VoxelPick};
use render::NaturalView;
use replica::{ClientSession, PresentationView};
use space::{CELL_EDGE_METERS, ChunkKey, SpaceId, WorldPos};
use voxel::{BlockId, ChunkIndex, Lookup, VoxelSample};
use world_state::{CommitPoint, CommitSeq};
use worldgen::{TerrainBindings, TerrainParameters};

use crate::{
    application::finish_shutdown,
    camera::FlyCamera,
    config::{ContentInput, Options},
    edit_interaction::EditInteractionState,
    edit_pick::EditPick,
    retirement::RetirementWorker,
    runtime::ClientRuntime,
    startup::{start, start_programmatic},
    world_owner::WorldOwner,
    world_storage::open_terrain_world,
    world_switch::{self, WorldScene, WorldSwitch},
};

use super::{
    headless::{APPLICATION_RUN, headless_integrated},
    lifecycle_support::{LIFECYCLE_WAIT, lifecycle_options, wait_state},
    smooth_edit::{
        advance_until, await_reopened, await_saved_display, camera, presentation, press_left, tap,
    },
    waiting::WaitGuard,
    walking::await_pose,
};

const FLOOR: i32 = 18;
const WINDOW: [i32; 3] = [-6, 21, 11];
const BACKSTOP: [i32; 3] = [-6, 21, 14];
const BEHIND: [i32; 3] = [-6, 21, 17];
const THIN_WALL: [i32; 3] = [-2, 18, 6];

fn pos(coords: [i32; 3]) -> WorldPos {
    WorldPos::new(SpaceId(1), coords.map(i64::from))
}

fn cell(view: &PresentationView, pos: WorldPos) -> VoxelSample {
    let Lookup::Known(snapshot) = view.confirmed().snapshot(ChunkKey::containing(pos)) else {
        panic!("已采用视图缺少 {pos:?}");
    };
    snapshot.data().data().get(ChunkIndex::containing(pos))
}

fn place_fixture(app: &mut App, name: &str, min: [i32; 3], size: [u32; 3], seq: u64) -> BlockId {
    let min = pos(min);
    let block = advance_until(app, "夹具区域采用", |world| {
        let view = presentation(world)?;
        let Lookup::Known(snapshot) = view.confirmed().snapshot(ChunkKey::containing(min)) else {
            return None;
        };
        snapshot.data().content().block_id(name)
    });
    app.world_mut()
        .resource_mut::<ClientSession>()
        .submit_edit(
            EditShape::Box { min, size },
            EditMode::Place(EditContent::Block(block)),
            Precondition::None,
        )
        .unwrap();
    advance_until(app, "夹具编辑耐久落盘", |world| {
        let at = world.resource::<EditInteractionState>().last_applied()?;
        (at.seq() == CommitSeq::new(seq) && world.resource::<ClientSession>().is_commit_saved(at))
            .then_some(())
    });
    block
}

fn prepare_save(directory: &Path, options: &Options) -> (BlockId, BlockId) {
    let ContentInput::Packs(packs) = &options.content else {
        panic!("夹具使用正式内容包");
    };
    let content = Arc::new(load_packs(packs, LoadLimits::default()).unwrap());
    // 只改新档生成规格。之后的正式启动和 F8 必须从磁盘恢复这个平面高度。
    let (mut opened, _) = open_terrain_world(
        directory,
        content,
        TerrainParameters {
            base_height: i64::from(FLOOR),
            sea_level: 0,
            relief: 0,
            caves: false,
            ..TerrainParameters::default()
        },
        &TerrainBindings::default(),
    )
    .unwrap();
    opened.store.shutdown().unwrap();
    drop(opened);

    let (factory, integrated) = start_programmatic(options, None).unwrap();
    let (mut app, host, completed) = headless_integrated(App::new(), options, integrated);
    let owner = WorldOwner::new(host, factory, RetirementWorker::start().unwrap());
    world_switch::install(&mut app, owner.clone(), WorldScene::new(options).unwrap());
    let window = place_fixture(&mut app, "verdantor:stone_window_frame", WINDOW, [1; 3], 1);
    let stone = place_fixture(&mut app, "verdantor:stone_cube", BACKSTOP, [1; 3], 2);
    place_fixture(
        &mut app,
        "verdantor:stone_cube",
        [-7, FLOOR, 11],
        [3, 3, 1],
        3,
    );
    place_fixture(
        &mut app,
        "verdantor:stone_thin_wall",
        THIN_WALL,
        [1, 5, 5],
        4,
    );
    place_fixture(&mut app, "verdantor:stone_cube", BEHIND, [1; 3], 5);
    drop(app);
    finish_shutdown(owner, &completed).unwrap();
    (window, stone)
}

fn coordinate(snapshot: MotionPose, axis: usize) -> f64 {
    f64::from(i32::try_from(snapshot.pose.frame().anchor().coords[axis]).unwrap())
        + snapshot.pose.center()[axis]
}

fn orient(app: &mut App, direction: Vec3) {
    let pose = camera(app).looking_to(direction, Vec3::Y);
    *app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap() = pose;
}

fn aim(app: &mut App, target: [f32; 3]) {
    let adopted = app
        .world()
        .resource::<ClientSession>()
        .motion_stream_progress()
        .map(|progress| progress.sampled())
        .unwrap()
        .pose;
    let origin = adopted
        .frame()
        .anchor()
        .coords
        .map(|axis| f64::from(i32::try_from(axis).unwrap()));
    let local = ((bevy::math::DVec3::from_array(target.map(f64::from))
        - bevy::math::DVec3::from_array(origin))
        * CELL_EDGE_METERS)
        .as_vec3();
    // F8 后回执可先于当前帧相机更新；以实际落地姿势确定夹具的瞄准方向。
    orient(app, local - crate::walk::eye(adopted));
}

#[track_caller]
fn pick(app: &mut App, accepts: impl Fn(VoxelPick) -> bool) -> VoxelPick {
    let mut wait = WaitGuard::new("采用当前眼位的精确选取", LIFECYCLE_WAIT);
    loop {
        app.update();
        let world = app.world();
        let preview = world.resource::<EditPick>().preview;
        let picked = preview.filter(|p| accepts(p.pick) && p.anchors[0] == Some(p.pick.target));
        if wait.check(Instant::now(), wait_state(app, picked.is_some()), || {
            (
                preview.map(|p| (p.pick, p.anchors)),
                world
                    .resource::<ClientSession>()
                    .motion_stream_progress()
                    .map(|progress| progress.sampled()),
            )
        }) {
            return picked.unwrap().pick;
        }
        thread::sleep(Duration::from_millis(1));
    }
}

fn walk_until(app: &mut App, key: KeyCode, ticks: u64) -> MotionPose {
    let first = app
        .world()
        .resource::<ClientSession>()
        .motion_stream_progress()
        .unwrap()
        .through_tick()
        .get();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(key);
    let end = await_pose(app, "持续输入被权威角色采用", |state| {
        state.tick.get() >= first + ticks
    });
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(key);
    end
}

fn settled_spawn(app: &mut App, ready: impl Fn(MotionPose) -> bool) -> MotionPose {
    let first = await_pose(app, "权威角色出生落地", |state| {
        ready(state) && state.pose.ground_normal().is_some()
    });
    // 出生姿势和后续静止步都可能成为客户端首个样本；统一比较接触求解稳定后的落脚点。
    await_pose(app, "出生后的静止接触稳定", |state| {
        ready(state)
            && state.tick.get() >= first.tick.get() + 4
            && state.pose.ground_normal().is_some()
    })
}

fn assert_thin_wall(app: &mut App) {
    orient(app, Vec3::NEG_Z);
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::KeyD);
    let reached = await_pose(app, "角色抵达石板前", |state| {
        coordinate(state, 0) > -2.31
    });
    let stopped = await_pose(app, "持续行走被石板阻挡", |state| {
        state.tick.get() >= reached.tick.get() + 12
    });
    let later = await_pose(app, "继续按住仍停在石板前", |state| {
        state.tick.get() >= stopped.tick.get() + 12
    });
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset(KeyCode::KeyD);
    let x = coordinate(later, 0);
    // 石板负 X 面位于 -1.5625 格；整格碰撞会在约 -2.62 格提前停下。
    assert!(
        (-2.3..-2.1).contains(&x),
        "角色未停在石板真实几何：{later:?}"
    );
    assert!((x - coordinate(stopped, 0)).abs() * CELL_EDGE_METERS < 0.02);
}

fn edit_applied(app: &mut App, after: CommitPoint) -> CommitPoint {
    advance_until(app, "当前编辑经宿主采用并耐久落盘", |world| {
        let at = world.resource::<EditInteractionState>().last_applied()?;
        (at.compare(after).is_ok_and(std::cmp::Ordering::is_gt)
            && world.resource::<ClientSession>().is_commit_saved(at))
        .then_some(at)
    })
}

// 真实窗口帧能从模板开口选中并移除后方石块，同一窄开口挡住角色胶囊。
fn edit_through_window(
    app: &mut App,
    window: BlockId,
    stone: BlockId,
    before: CommitPoint,
) -> CommitPoint {
    aim(app, [-5.07, 21.5, 11.5]);
    let view = presentation(app.world()).unwrap();
    assert_eq!(cell(&view, pos(WINDOW)).block, window);
    pick(app, |hit| {
        hit.target == pos(WINDOW) && hit.content == PickedContent::Block(window)
    });
    aim(app, [-5.5, 21.5, 14.5]);
    pick(app, |hit| {
        hit.target == pos(BACKSTOP) && hit.content == PickedContent::Block(stone)
    });
    press_left(app);
    let edited = edit_applied(app, before);
    orient(app, Vec3::Z);
    let reached = walk_until(app, KeyCode::KeyW, 28);
    let stopped = walk_until(app, KeyCode::KeyW, 12);
    let z = coordinate(stopped, 2);
    assert!(
        (9.9..11.0).contains(&z),
        "胶囊未走到窗前或穿过了窄洞：{stopped:?}"
    );
    assert!((z - coordinate(reached, 2)).abs() < 0.04);
    // 退到可从初始区选取接缝的范围，继续使用同一个角色会话。
    walk_until(app, KeyCode::KeyS, 13);
    // 接缝编辑从静止眼位发起：松键时此前安排的目标槽仍能被宿主采用。
    let progress = app
        .world()
        .resource::<ClientSession>()
        .motion_stream_progress()
        .unwrap();
    let last_possible =
        progress.through_tick().get() + u64::try_from(crate::walk::INPUT_WINDOW.get()).unwrap();
    let back = await_pose(app, "松键后接缝编辑眼位稳定", |state| {
        state.tick.get() >= last_possible && state.pose.ground_normal().is_some()
    });
    assert!(coordinate(back, 2) < 9.0);
    edited
}

fn carve_seam(
    app: &mut App,
    before: CommitPoint,
) -> (CommitPoint, [WorldPos; 2], [VoxelSample; 2]) {
    // 瞄准接缝旁的列内部；验证跨区编辑范围，避免让视线恰好落在两列的边界上。
    aim(app, [0.25, 18.0, 2.5]);
    let hit = pick(app, |hit| {
        matches!(hit.content, PickedContent::Natural(_)) && (-1..=0).contains(&hit.target.coords[0])
    });
    let [_, y, z] = hit.target.coords;
    let positions = [-1, 0].map(|x| WorldPos::new(SpaceId(1), [x, y, z]));
    let keys = positions.map(ChunkKey::containing);
    assert_ne!(keys[0], keys[1]);
    let original = presentation(app.world()).unwrap();
    assert!(
        positions
            .map(|pos| cell(&original, pos))
            .iter()
            .all(|sample| sample.natural.is_inside())
    );
    tap(app, KeyCode::KeyB, Key::Character("b".into()));
    press_left(app);
    advance_until(app, "跨区编辑取得权威回执", |world| {
        let state = world.resource::<EditInteractionState>();
        let status = state.title_suffix(true);
        assert!(
            !status
                .as_deref()
                .is_some_and(|status| status.contains("拒绝")),
            "跨区编辑未采用：{status:?}；目标：{hit:?}；预览：{:?}",
            world
                .resource::<EditPick>()
                .preview
                .map(|preview| preview.pick)
        );
        state.last_applied().filter(|at| at != &before)
    });
    let at = await_saved_display(app, before, keys);
    let edited = presentation(app.world()).unwrap();
    let samples = positions.map(|pos| cell(&edited, pos));
    assert!(samples.iter().all(|sample| !sample.natural.is_inside()));
    (at, positions, samples)
}

// 真实存档由同一玩家路径进入、行走、按视线编辑并耐久保存；F8 后用新角色与新视图复核。
#[test]
fn saved_walking_preserves_collision_and_picked_edits_after_f8() {
    let _guard = APPLICATION_RUN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tempfile::tempdir().unwrap();
    let mut options = lifecycle_options(NaturalView::default());
    options.world = Some(dir.path().to_path_buf());
    let (window, stone) = prepare_save(dir.path(), &options);
    options.walk = true;
    let (factory, integrated) = start(&options).unwrap();
    let mut base = App::new();
    base.add_plugins(InputPlugin);
    let (mut app, host, completed) = headless_integrated(base, &options, integrated);
    let owner = WorldOwner::new(host, factory, RetirementWorker::start().unwrap());
    world_switch::install(&mut app, owner.clone(), WorldScene::new(&options).unwrap());
    let first = settled_spawn(&mut app, |_| true);
    let requested = app
        .world()
        .resource::<ClientRuntime>()
        .walking_spawn()
        .unwrap();
    assert!((21.0..22.0).contains(&requested.center()[1]));
    assert!((19.5..20.0).contains(&coordinate(first, 1)));

    let through_window = edit_through_window(&mut app, window, stone, first.terrain_at);
    let (edited, positions, samples) = carve_seam(&mut app, through_window);
    assert_thin_wall(&mut app);
    tap(&mut app, KeyCode::F8, Key::F8);
    assert!(matches!(
        app.world().resource::<WorldSwitch>(),
        WorldSwitch::Confirming
    ));
    tap(&mut app, KeyCode::Enter, Key::Enter);
    let reopened = await_reopened(&mut app, first.terrain_at.run(), edited);
    assert_eq!(positions.map(|pos| cell(&reopened, pos)), samples);
    assert_eq!(cell(&reopened, pos(BACKSTOP)).block, BlockId(0));
    let landed = settled_spawn(&mut app, |state| {
        state.terrain_at.run() != first.terrain_at.run()
    });
    assert_eq!(landed.terrain_at.seq(), edited.seq());
    for axis in 0..3 {
        assert!(
            (coordinate(landed, axis) - coordinate(first, axis)).abs() < 1e-6,
            "重开后落脚位置漂移：{first:?} → {landed:?}"
        );
    }
    aim(&mut app, [-5.07, 21.5, 11.5]);
    pick(&mut app, |hit| {
        hit.target == pos(WINDOW) && hit.content == PickedContent::Block(window)
    });
    aim(&mut app, [-5.5, 21.5, 14.5]);
    // 同一视线穿过开口和已移除的格，命中原来被遮挡的远石块。
    pick(&mut app, |hit| {
        hit.target == pos(BEHIND) && hit.content == PickedContent::Block(stone)
    });
    assert_thin_wall(&mut app);
    drop(app);
    finish_shutdown(owner, &completed).unwrap();
}
