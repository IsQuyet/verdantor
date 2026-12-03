//! 运动控制器与真实冻结地形之间的黑盒合同。

use std::{num::NonZeroU16, sync::Arc};

use character::{Config, Controller, LandingOutcome, MoveOutcome, Pose};
use content::{
    BlockState, CompiledContent, ContentChunk, PackSource, QuarterTurn, StableName, compile,
};
use mesh::{InteractionGeometry, InteractionScratch};
use query::TerrainChunk;
use space::{ChunkKey, Frame, SpaceId};
use voxel::{BlockId, ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

const STANDING: f64 = 8.72;

fn root() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

fn config() -> Config {
    Config {
        half_segment: 0.5,
        radius: 0.2,
        clearance: 0.02,
        step_height: 0.55,
        snap_distance: 1.1,
        max_slope: std::f64::consts::FRAC_PI_4,
    }
}

fn scene(sample: impl Fn(&CompiledContent, [i64; 3]) -> VoxelSample) -> TerrainChunk {
    scene_at(root(), sample)
}

fn scene_at(
    key: ChunkKey,
    sample: impl Fn(&CompiledContent, [i64; 3]) -> VoxelSample,
) -> TerrainChunk {
    let pack = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let content = Arc::new(compile(&[pack]).unwrap());
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let generation = GenerationId::from_hash(blake3::hash(b"motion-test"));
    let geometry = InteractionGeometry::build(
        key,
        |key| {
            let origin = key.origin().coords;
            let data = ChunkData::from_fn(|index| {
                let cell = index.coords();
                sample(
                    &content,
                    std::array::from_fn(|axis| origin[axis] + i64::from(cell[axis])),
                )
            });
            Lookup::Known(ChunkSnapshot::baseline(
                run,
                key,
                generation,
                ContentChunk::new(Arc::clone(&content), data).unwrap(),
            ))
        },
        &mut InteractionScratch::default(),
        16 << 20,
    )
    .unwrap();
    TerrainChunk::build(Arc::new(geometry)).unwrap()
}

fn blocks(content: &CompiledContent, name: &str) -> BlockId {
    content
        .block_state_id(&BlockState {
            kind: StableName::new(name).unwrap(),
            rotation: QuarterTurn::R0,
        })
        .unwrap()
}

fn hard_scene(block_at: impl Fn([i64; 3]) -> Option<&'static str>) -> TerrainChunk {
    scene(move |content, at| VoxelSample {
        block: block_at(at).map_or(BlockId(0), |name| blocks(content, name)),
        ..VoxelSample::AIR
    })
}

fn move_on(
    terrain: &TerrainChunk,
    cfg: Config,
    center: [f64; 3],
    displacement: [f64; 3],
) -> ([f64; 3], Option<[f64; 3]>) {
    let outcome = Controller::new(cfg)
        .unwrap()
        .translate(Frame::from(root()), center, displacement, |key| {
            (key == terrain.key()).then_some(terrain)
        })
        .unwrap();
    let MoveOutcome::Resolved {
        center,
        ground_normal,
    } = outcome
    else {
        panic!("场景应得到可用位置，实际为 {outcome:?}");
    };
    (center, ground_normal)
}

fn assert_flat_ground(ground: Option<[f64; 3]>) {
    let [x, y, z] = ground.expect("平地应提供支撑");
    assert!(
        x.abs() < 1e-6 && y > 0.999_999 && z.abs() < 1e-6,
        "{ground:?}"
    );
}

// 斜向撞墙后保留切向位移，胶囊不会穿墙或丢失脚下支撑。
#[test]
fn slides_along_wall() {
    let terrain = hard_scene(|[x, y, _]| {
        (y == 7 || (x == 14 && (8..=10).contains(&y))).then_some("verdantor:stone_cube")
    });
    let (end, ground) = move_on(&terrain, config(), [12.0, STANDING, 12.0], [4.0, 0.0, 3.0]);
    assert!((end[0] - 13.78).abs() < 1e-4, "{end:?}");
    assert!((end[2] - 15.0).abs() < 1e-4, "{end:?}");
    assert_flat_ground(ground);
}

// 先上行、再横跨、最后在真实模板低台阶上取得支撑。
#[test]
fn steps_onto_lower_half_of_template() {
    let terrain = hard_scene(|at| {
        if at == [14, 8, 12] {
            Some("verdantor:stone_stair")
        } else {
            (at[1] == 7).then_some("verdantor:stone_cube")
        }
    });
    let (end, ground) = move_on(&terrain, config(), [12.5, STANDING, 12.25], [2.0, 0.0, 0.0]);
    assert!((end[0] - 14.5).abs() < 1e-5, "{end:?}");
    assert!((end[1] - (STANDING + 0.5)).abs() < 1e-4, "{end:?}");
    assert_flat_ground(ground);
}

// 起点保留的接触间隙不能让角色越过略高于配置的台阶。
#[test]
fn step_limit_does_not_borrow_start_clearance() {
    let terrain = hard_scene(|at| {
        if at == [14, 8, 12] {
            Some("verdantor:stone_stair")
        } else {
            (at[1] == 7).then_some("verdantor:stone_cube")
        }
    });
    let cfg = Config {
        step_height: 0.49,
        ..config()
    };
    let (end, _) = move_on(&terrain, cfg, [12.5, STANDING, 12.25], [2.0, 0.0, 0.0]);
    assert!(end[0] < 14.0 && (end[1] - STANDING).abs() < 1e-4, "{end:?}");
}

// 同一移动遇到超过允许高度的整格时留在台阶之前。
#[test]
fn does_not_step_over_too_high_obstacle() {
    let terrain =
        hard_scene(|at| (at[1] == 7 || at == [14, 8, 12]).then_some("verdantor:stone_cube"));
    let (end, _) = move_on(&terrain, config(), [12.5, STANDING, 12.5], [2.0, 0.0, 0.0]);
    assert!(end[0] < 14.0 && (end[1] - STANDING).abs() < 1e-4, "{end:?}");
}

// 从有支撑的位置走下短落差时吸附到下层；显式上行仍离开地面。
#[test]
fn snaps_after_walking_down_but_does_not_cancel_ascent() {
    let terrain =
        hard_scene(|[x, y, _]| (y == if x < 14 { 7 } else { 6 }).then_some("verdantor:stone_cube"));
    let (end, ground) = move_on(&terrain, config(), [12.0, STANDING, 12.0], [4.0, 0.0, 0.0]);
    assert!((end[1] - (STANDING - 1.0)).abs() < 1e-4, "{end:?}");
    assert_flat_ground(ground);
    let (air, ground) = move_on(&terrain, config(), [12.0, STANDING, 12.0], [0.0, 0.3, 0.0]);
    assert!(air[1] > STANDING + 0.29);
    assert_eq!(ground, None);
}

fn ramp(slope: i64) -> TerrainChunk {
    scene(move |content, [x, y, _]| {
        let radius = NonZeroU16::new(content.natural_id("verdantor:rock").unwrap().0).unwrap();
        let density = 128 + 16 * (2 * y + 1 - 16) - slope * (2 * x + 1 - 24);
        VoxelSample {
            natural: NaturalSample::from_density(
                u8::try_from(density.clamp(0, 255)).unwrap(),
                radius,
            ),
            ..VoxelSample::AIR
        }
    })
}

// 可走自然斜坡保留向前分量，并沿坡面上升。
#[test]
fn walks_up_shallow_natural_slope() {
    let (end, ground) = move_on(&ramp(8), config(), [12.0, 8.75, 12.0], [2.0, 0.0, 0.0]);
    assert!(end[0] > 13.0 && end[1] > 9.2, "{end:?}");
    assert!(ground.is_some_and(|normal| normal[1] > 0.8), "{ground:?}");
}

// 纯前进输入不能通过法线投影被变换成陡坡攀爬。
#[test]
fn refuses_to_walk_up_steep_natural_slope() {
    let (end, ground) = move_on(&ramp(32), config(), [12.0, 9.0, 12.0], [2.0, 0.0, 0.0]);
    assert!(end[0] < 12.1 && (end[1] - 9.0).abs() < 1e-5, "{end:?}");
    assert_eq!(ground, None);
}

// 即便起点已经找到脚下支撑，目标区块缺失也不返回可采用的部分位移。
#[test]
fn movement_waits_for_missing_neighbor_geometry() {
    let terrain = hard_scene(|[_, y, _]| (y == 7).then_some("verdantor:stone_cube"));
    let outcome = Controller::new(config())
        .unwrap()
        .translate(
            Frame::from(root()),
            [30.5, STANDING, 12.0],
            [4.0, 0.0, 0.0],
            |key| (key == root()).then_some(&terrain),
        )
        .unwrap();
    assert_eq!(
        outcome,
        MoveOutcome::NotReady {
            key: root().checked_offset([1, 0, 0]).unwrap()
        }
    );
}

fn walker() -> character::Walker {
    character::Walker::new(
        Controller::new(config()).unwrap(),
        character::WalkConfig {
            speed: 4.0,
            gravity: 20.0,
            max_fall_speed: 30.0,
            jump_speed: 8.0,
            step: std::time::Duration::from_millis(50),
        },
    )
    .unwrap()
}

// 出生落点与正常站立共用胶囊间隙和可行走支撑，移动前的速度为零。
#[test]
fn landing_returns_the_same_standing_clearance_as_walking() {
    let terrain = hard_scene(|[_, y, _]| (y == 7).then_some("verdantor:stone_cube"));
    let start = Pose::new(Frame::from(root()), [12.0, 13.0, 12.0]).unwrap();
    let LandingOutcome::Supported(landed) =
        walker().landing(start, 8.0, |_| Some(&terrain)).unwrap()
    else {
        panic!("应在平整地面采用安全姿势");
    };
    assert!((landed.center()[1] - STANDING).abs() < 1e-6);
    assert!(
        landed
            .ground_normal()
            .is_some_and(|normal| normal[1] > 0.99)
    );
    assert_eq!(landed.vertical_speed().to_bits(), 0.0_f64.to_bits());
}

// 缺少任何必要交互几何时保留等待，已证实被占据或没有支撑时排除候选。
#[test]
fn landing_distinguishes_unknown_terrain_from_unavailable_candidates() {
    let start = Pose::new(Frame::from(root()), [12.5; 3]).unwrap();
    assert_eq!(
        walker().landing(start, 4.0, |_| None).unwrap(),
        LandingOutcome::NotReady { key: root() }
    );
    let air = scene(|_, _| VoxelSample::AIR);
    let blocked = hard_scene(|pos| (pos == [12; 3]).then_some("verdantor:stone_cube"));
    for terrain in [&air, &blocked] {
        assert_eq!(
            walker().landing(start, 4.0, |_| Some(terrain)).unwrap(),
            LandingOutcome::Unavailable
        );
    }
}

// 有限但越出允许范围的行走分量报告专属输入错误。
#[test]
fn walk_intent_rejects_out_of_range_finite_components() {
    assert!(matches!(
        character::WalkIntent::new([1.01, 0.0]),
        Err(character::MoveError::InvalidWalkIntent)
    ));
}

// 固定步长决定每步位移，归一化斜向输入不会提高水平速度。
#[test]
fn fixed_step_and_diagonal_intent_preserve_speed() {
    let terrain = scene(|_, _| VoxelSample::AIR);
    let frame = Frame::from(root());
    let start = character::Pose::new(frame, [12.0, 12.0, 12.0]).unwrap();
    let forward = walker()
        .step(
            start,
            character::WalkIntent::new([1.0, 0.0]).unwrap(),
            |_| Some(&terrain),
        )
        .unwrap();
    let diagonal = walker()
        .step(
            start,
            character::WalkIntent::new([1.0, 1.0]).unwrap(),
            |_| Some(&terrain),
        )
        .unwrap();
    let character::WalkOutcome::Resolved(forward) = forward else {
        panic!("场景应完成固定步进");
    };
    let character::WalkOutcome::Resolved(diagonal) = diagonal else {
        panic!("场景应完成斜向固定步进");
    };
    let forward_delta = forward.center()[0] - start.center()[0];
    let diagonal_delta = [
        diagonal.center()[0] - start.center()[0],
        diagonal.center()[2] - start.center()[2],
    ];
    assert!((forward_delta - 0.2).abs() < 1e-9);
    assert!((diagonal_delta[0].hypot(diagonal_delta[1]) - forward_delta).abs() < 1e-9);
}

// 半隐式重力持续增加下落速度，接触地面后将速度归零。
#[test]
fn falling_pose_lands_and_resets_vertical_speed() {
    let terrain = hard_scene(|[_, y, _]| (y == 7).then_some("verdantor:stone_cube"));
    let start = character::Pose::new(Frame::from(root()), [12.0, 10.0, 12.0]).unwrap();
    let mut pose = start;
    for _ in 0..20 {
        let result = walker()
            .step(pose, character::WalkIntent::IDLE, |_| Some(&terrain))
            .unwrap();
        let character::WalkOutcome::Resolved(next) = result else {
            panic!("下落过程中地形应保持可用");
        };
        pose = next;
        if pose.ground_normal().is_some() {
            break;
        }
    }
    assert!(pose.ground_normal().is_some());
    assert!(pose.vertical_speed().abs() < f64::EPSILON);
    assert!((pose.center()[1] - STANDING).abs() < 1e-4);
}

fn standing(walker: character::Walker, terrain: &TerrainChunk) -> Pose {
    let probe = Pose::new(Frame::from(root()), [12.0, 9.0, 12.0]).unwrap();
    let LandingOutcome::Supported(pose) = walker.landing(probe, 1.0, |_| Some(terrain)).unwrap()
    else {
        panic!("应获得有支撑的起跳姿势");
    };
    pose
}

fn step_on(
    walker: character::Walker,
    pose: Pose,
    intent: character::WalkIntent,
    terrain: &TerrainChunk,
) -> Pose {
    let character::WalkOutcome::Resolved(next) =
        walker.step(pose, intent, |_| Some(terrain)).unwrap()
    else {
        panic!("应得到完整的固定步姿势");
    };
    next
}

// 地面跳跃可同时前进；空中再按与空意图产生同一竖直轨迹，最后落回地面。
#[test]
fn a_grounded_jump_keeps_horizontal_input_and_cannot_launch_again_in_the_air() {
    use character::WalkIntent;

    let floor = hard_scene(|[_, y, _]| (y == 7).then_some("verdantor:stone_cube"));
    let walker = walker();
    let start = standing(walker, &floor);
    let jump = WalkIntent::new([1.0, 0.0]).unwrap().with_jump();
    let airborne = step_on(walker, start, jump, &floor);
    assert!((airborne.center()[0] - start.center()[0] - 0.2).abs() < 1e-9);
    assert!(airborne.center()[1] > start.center()[1]);
    assert!(airborne.ground_normal().is_none());
    assert_eq!(
        step_on(walker, airborne, WalkIntent::IDLE.with_jump(), &floor),
        step_on(walker, airborne, WalkIntent::IDLE, &floor)
    );
    let landed = (0..20).fold(airborne, |pose, _| {
        step_on(walker, pose, WalkIntent::IDLE, &floor)
    });
    assert!(landed.ground_normal().is_some());
    assert!((landed.center()[1] - start.center()[1]).abs() < 1e-6);
}

// 上升扫掠命中低顶即清除向上速度，下一步从接触位置下落。
#[test]
fn a_low_ceiling_stops_jump_velocity_at_contact() {
    use character::WalkIntent;

    let room = hard_scene(|[_, y, _]| matches!(y, 7 | 10).then_some("verdantor:stone_cube"));
    let walker = walker();
    let start = standing(walker, &room);
    let bump = step_on(walker, start, WalkIntent::IDLE.with_jump(), &room);
    assert!(bump.center()[1] > start.center()[1] && bump.center()[1] < 9.3);
    // 地面到低顶仍有余量，第二步才撞顶。
    let bump = step_on(walker, bump, WalkIntent::IDLE, &room);
    assert!((bump.center()[1] - 9.28).abs() < 1e-6);
    assert!(bump.vertical_speed().abs() < f64::EPSILON);
    assert!(step_on(walker, bump, WalkIntent::IDLE, &room).vertical_speed() < 0.0);
}

// 起跳依据本步地形：刚被移除的地面无法借力，未知地形返回等待而非新姿势。
#[test]
fn jumping_rechecks_support_in_the_current_terrain() {
    let floor = hard_scene(|[_, y, _]| (y == 7).then_some("verdantor:stone_cube"));
    let air = scene(|_, _| VoxelSample::AIR);
    let walker = walker();
    let start = standing(walker, &floor);
    let jump = character::WalkIntent::IDLE.with_jump();
    assert!(step_on(walker, start, jump, &air).vertical_speed() < 0.0);
    assert_eq!(
        walker.step(start, jump, |_| None).unwrap(),
        character::WalkOutcome::NotReady { key: root() }
    );
}

// 缺少本步所需地形时返回缺失区块，不产生可采用的新姿势。
#[test]
fn missing_terrain_returns_not_ready_without_a_partial_pose() {
    let terrain = hard_scene(|[_, y, _]| (y == 7).then_some("verdantor:stone_cube"));
    let pose = character::Pose::new(Frame::from(root()), [31.7, STANDING, 12.0]).unwrap();
    let result = walker()
        .step(
            pose,
            character::WalkIntent::new([1.0, 0.0]).unwrap(),
            |key| (key == root()).then_some(&terrain),
        )
        .unwrap();
    assert_eq!(
        result,
        character::WalkOutcome::NotReady {
            key: root().checked_offset([1, 0, 0]).unwrap()
        }
    );
    let center = pose.center();
    assert!((center[0] - 31.7).abs() < 1e-9);
    assert!((center[1] - STANDING).abs() < 1e-9);
    assert!((center[2] - 12.0).abs() < 1e-9);
}

// 跨越 Chunk 边界时姿势换锚，且新旧局部表示对应同一连续世界位置。
#[test]
fn crossing_chunk_rebases_pose_without_changing_world_position() {
    let east = root().checked_offset([1, 0, 0]).unwrap();
    let floor = |key| {
        scene_at(key, |content, [_, y, _]| VoxelSample {
            block: if y == 7 {
                blocks(content, "verdantor:stone_cube")
            } else {
                BlockId(0)
            },
            ..VoxelSample::AIR
        })
    };
    let west_terrain = floor(root());
    let east_terrain = floor(east);
    let start = character::Pose::new(Frame::from(root()), [31.9, STANDING, 12.0]).unwrap();
    let result = walker()
        .step(
            start,
            character::WalkIntent::new([1.0, 0.0]).unwrap(),
            |key| match key {
                key if key == root() => Some(&west_terrain),
                key if key == east => Some(&east_terrain),
                _ => None,
            },
        )
        .unwrap();
    let character::WalkOutcome::Resolved(end) = result else {
        panic!("相邻区块就绪时应完成跨块移动");
    };
    assert_eq!(end.frame().anchor().coords, [32, 0, 0]);
    assert!((end.center()[0] - 0.1).abs() < 1e-8, "{:?}", end.center());
    let start_world_x =
        f64::from(i32::try_from(start.frame().anchor().coords[0]).unwrap()) + start.center()[0];
    let end_world_x =
        f64::from(i32::try_from(end.frame().anchor().coords[0]).unwrap()) + end.center()[0];
    assert!((end_world_x - start_world_x - 0.2).abs() < 1e-8);
}
