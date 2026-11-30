use std::{
    convert::Infallible,
    num::{NonZeroU64, NonZeroUsize},
    time::Duration,
};

use character::{Config, Controller, Pose, WalkConfig, WalkIntent, Walker};
use edit::{EditCommand, EditContent, OpId, Precondition};
use host::{MotionAuthority, MotionError, MotionInput, MotionStep};
use query::TerrainChunk;
use space::{ChunkKey, Frame, RegionId, SpaceId, VoxelBox};
use world::{InstallOutcome, InterestId, InterestOrder, Residency, ResidencyLimits};

use super::support::{AirGenerator, run, source};

fn root() -> ChunkKey {
    ChunkKey::new(SpaceId(1), [0; 3]).unwrap()
}

fn value(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).unwrap()
}

fn authority(center: [f64; 3]) -> MotionAuthority {
    let controller = Controller::new(Config {
        half_segment: 0.5,
        radius: 0.25,
        clearance: 0.02,
        step_height: 0.55,
        snap_distance: 0.1,
        max_slope: std::f64::consts::FRAC_PI_4,
    })
    .unwrap();
    let walker = Walker::new(
        controller,
        WalkConfig {
            speed: 16.0,
            gravity: 1.0,
            max_fall_speed: 4.0,
            step: Duration::from_millis(250),
        },
    )
    .unwrap();
    MotionAuthority::new(
        run(),
        walker,
        Pose::new(Frame::from(root()), center).unwrap(),
    )
}

fn world() -> Residency<AirGenerator> {
    let (generator, _) = source(None, false);
    let mut world = Residency::new(
        run(),
        generator,
        ResidencyLimits {
            max_interest_work: NonZeroUsize::new(64).unwrap(),
            max_in_flight: NonZeroUsize::new(64).unwrap(),
            max_resident_chunks: NonZeroUsize::new(64).unwrap(),
            max_resident_bytes: NonZeroUsize::new(8 << 20).unwrap(),
        },
    );
    let bounds = VoxelBox::new(
        root().checked_offset([-1; 3]).unwrap().origin(),
        RegionId::from(root().checked_offset([2, 1, 1]).unwrap()).max_inclusive(),
    )
    .unwrap();
    world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
    for job in world.load_requests(usize::MAX).unwrap() {
        assert_eq!(
            world.complete(job.run(&mut Vec::new())).unwrap(),
            InstallOutcome::Installed
        );
    }
    world
}

fn input(sequence: u64) -> MotionInput {
    MotionInput {
        sequence: value(sequence),
        intent: WalkIntent::new([1.0, 0.0]).unwrap(),
    }
}

// 缺少邻区块的查询形状时，权威位置、最近模拟步和输入确认均不推进。
#[test]
fn retries_the_same_input_after_the_required_neighbor_is_ready() {
    let mut world = world();
    let origin = root();
    let next = origin.checked_offset([1, 0, 0]).unwrap();
    let current = TerrainChunk::build(world.prepare_interaction_geometry(origin).unwrap()).unwrap();
    let mut actor = authority([29.5, 15.0, 15.0]);
    let initial = actor.pose();
    let outcome = actor
        .advance(&world, value(1), Some(input(1)), |key| {
            (key == origin).then_some(&current)
        })
        .unwrap();
    assert!(matches!(outcome, MotionStep::NotReady { key } if key == next));
    assert!(actor.latest().is_none());
    assert_eq!(actor.pose(), initial);

    let neighbor = TerrainChunk::build(world.prepare_interaction_geometry(next).unwrap()).unwrap();
    let lookup = |key| {
        if key == origin {
            Some(&current)
        } else if key == next {
            Some(&neighbor)
        } else {
            None
        }
    };
    let MotionStep::Applied(moved) = actor
        .advance(&world, value(2), Some(input(1)), lookup)
        .unwrap()
    else {
        panic!("地形准备完成后须采用仍未确认的输入");
    };
    assert_eq!(moved.tick, value(2));
    assert_eq!(moved.through_input, Some(value(1)));
    assert_eq!(moved.terrain_at, world.published_at());
    assert_eq!(moved.pose.frame(), Frame::from(next));
    assert!((moved.pose.center()[0] - 1.5).abs() < 1e-8);

    let MotionStep::Applied(neutral) = actor.advance(&world, value(3), None, lookup).unwrap()
    else {
        panic!("空闲步仍积分重力");
    };
    assert_eq!(neutral.through_input, moved.through_input);
    assert_eq!(neutral.pose.frame(), moved.pose.frame());
    assert!((neutral.pose.center()[0] - moved.pose.center()[0]).abs() < 1e-8);
    assert!(neutral.pose.center()[1] < moved.pose.center()[1]);
}

// 重复 tick、重复输入和序号缺口在读几何前拒绝，不增加任何确认前缀。
#[test]
fn rejects_duplicate_ticks_and_nonconsecutive_inputs_before_lookup() {
    let mut world = world();
    let terrain = TerrainChunk::build(world.prepare_interaction_geometry(root()).unwrap()).unwrap();
    let mut actor = authority([12.0; 3]);
    let MotionStep::Applied(initial) = actor
        .advance(&world, value(1), Some(input(1)), |_| Some(&terrain))
        .unwrap()
    else {
        panic!("地形就绪时须接受第一个输入");
    };
    let forbidden_lookup = |_| panic!("已知无效的序号不应触发地形读取");
    assert!(
        matches!(actor.advance(&world, value(1), Some(input(2)), forbidden_lookup), Err(MotionError::TickOrder { previous, received }) if previous == value(1) && received == value(1))
    );
    for received in [1, 3] {
        assert!(
            matches!(actor.advance(&world, value(2), Some(input(received)), forbidden_lookup), Err(MotionError::InputOrder { expected, received: actual }) if expected == value(2) && actual == value(received))
        );
    }
    assert_eq!(actor.latest().unwrap().tick, initial.tick);
    assert_eq!(actor.latest().unwrap().through_input, initial.through_input);
}

// 编辑成功后旧形状不能被标为新地形切点；换成同一权威来源的形状后才推进。
#[test]
fn rejects_old_collision_shape_after_terrain_publication() {
    let mut world = world();
    let old = TerrainChunk::build(world.prepare_interaction_geometry(root()).unwrap()).unwrap();
    let stone = world.content().block_id("verdantor:stone_cube").unwrap();
    let obstacle = root().origin().checked_offset([17, 15, 15]).unwrap();
    let (commit, ()) = world
        .apply_edit(
            &EditCommand::place_voxel(
                OpId::FIRST,
                obstacle,
                EditContent::Block(stone),
                Precondition::None,
            ),
            |_, _| Ok::<_, Infallible>(()),
        )
        .unwrap()
        .unwrap();
    let mut actor = authority([15.0, 15.5, 15.5]);
    let stale = actor
        .advance(&world, value(1), Some(input(1)), |_| Some(&old))
        .unwrap();
    assert!(matches!(stale, MotionStep::NotReady { key } if key == root()));
    assert!(actor.latest().is_none());

    let fresh = TerrainChunk::build(world.prepare_interaction_geometry(root()).unwrap()).unwrap();
    let MotionStep::Applied(current) = actor
        .advance(&world, value(2), Some(input(1)), |_| Some(&fresh))
        .unwrap()
    else {
        panic!("当前切点的匹配形状应允许求解");
    };
    assert_eq!(current.terrain_at, commit.point());
    assert_eq!(current.through_input, Some(value(1)));
    assert!(
        (current.pose.center()[0] - 16.73).abs() < 1e-3,
        "{:?}",
        current.pose.center()
    );
}
