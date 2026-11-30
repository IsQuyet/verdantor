//! 运动控制器与真实冻结地形之间的黑盒合同。

use std::{num::NonZeroU16, sync::Arc};

use character::{Config, Controller, MoveOutcome};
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
        root(),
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
