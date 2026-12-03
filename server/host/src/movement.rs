use std::num::NonZeroU64;

use character::{MoveError, Pose, WalkIntent, WalkOutcome, Walker};
use net::MotionPose;
use query::TerrainChunk;
use space::ChunkKey;
use world::Residency;
use world_state::WorldRun;
use worldgen::Generator;

/// 角色在当前 tick 的推进结果。
#[derive(Debug, Clone, Copy)]
pub(crate) enum MotionStep {
    /// 本步已采用权威姿势与其实际求解 tick。
    Applied(MotionPose),
    /// 所需查询几何未准备或已与当前权威地形失配；姿势状态保持不变。
    NotReady {
        /// 首个需要准备的几何归属。
        key: ChunkKey,
    },
    /// 胶囊与地形相交，当前动作无法求解；保留原状态等待显式处置。
    InitiallyIntersecting,
}

/// 世界运行、tick 顺序或行走求解出错，本步不采用任何角色事实。
#[derive(Debug, thiserror::Error)]
pub(crate) enum MotionError {
    /// 调用方传入了不属于角色当前世界运行的驻留表。
    #[error("角色运动与地形不属于同一世界运行")]
    WorldRunMismatch,
    /// 同一角色不能在已经采用的 tick 上重复推进或倒退。
    #[error("角色运动 tick {received} 未超出已采用的 {previous}")]
    TickOrder {
        /// 最近已采用的 tick。
        previous: NonZeroU64,
        /// 请求的 tick。
        received: NonZeroU64,
    },
    /// 共享行走规则未能求解。
    #[error(transparent)]
    Walk(#[from] MoveError),
}

/// 一个角色的权威运动所有者，供服务端模拟线程按固定 tick 调用。
///
/// 几何准备、输入排队和角色的生命期由调用方安排；本类型只读取已准备的形状，
/// 每次推进先完整求解，再一次性采用结果。该状态不写入地形发布记录。
#[derive(Debug)]
pub(crate) struct MotionAuthority {
    run: WorldRun,
    walker: Walker,
    state: MotionState,
}

#[derive(Debug)]
enum MotionState {
    Initial(Pose),
    Stepped(MotionPose),
}

impl MotionAuthority {
    /// 以服务端确定的姿势和固定步配置创建角色运动状态。
    #[must_use]
    pub const fn new(run: WorldRun, walker: Walker, initial: Pose) -> Self {
        Self {
            run,
            walker,
            state: MotionState::Initial(initial),
        }
    }

    /// 当前权威姿势；首次推进前为服务端给定的初始姿势。
    #[must_use]
    pub const fn pose(&self) -> Pose {
        match self.state {
            MotionState::Initial(pose) => pose,
            MotionState::Stepped(snapshot) => snapshot.pose,
        }
    }

    /// 最近一次成功求解的姿势；尚未成功模拟时为空。
    #[must_use]
    pub const fn latest(&self) -> Option<MotionPose> {
        match self.state {
            MotionState::Initial(_) => None,
            MotionState::Stepped(snapshot) => Some(snapshot),
        }
    }

    /// 在不可变的当前权威地形上执行一个固定模拟步。
    ///
    /// `lookup` 提供预先构建的查询几何。只有与驻留表当前不可变输入精确匹配的条目
    /// 才能参与求解。未就绪时不采用姿势，调用者可在后续 tick 重试。
    ///
    /// # Errors
    ///
    /// 世界运行或 tick 不匹配，或者共享行走规则无法求解时返回错误。
    pub(crate) fn advance<'a, G: Generator + 'static>(
        &mut self,
        world: &Residency<G>,
        tick: NonZeroU64,
        intent: WalkIntent,
        lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionStep, MotionError> {
        self.check_step(world, tick)?;
        self.solve(world, tick, intent, lookup)
    }

    fn check_step<G: Generator + 'static>(
        &self,
        world: &Residency<G>,
        tick: NonZeroU64,
    ) -> Result<(), MotionError> {
        if world.run_id() != self.run {
            return Err(MotionError::WorldRunMismatch);
        }
        if let Some(snapshot) = self.latest()
            && tick <= snapshot.tick
        {
            return Err(MotionError::TickOrder {
                previous: snapshot.tick,
                received: tick,
            });
        }
        Ok(())
    }

    fn solve<'a, G: Generator + 'static>(
        &mut self,
        world: &Residency<G>,
        tick: NonZeroU64,
        intent: WalkIntent,
        mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionStep, MotionError> {
        let pose = match self.walker.step(self.pose(), intent, |key| {
            let current = world.interaction(key)?;
            let chunk = lookup(key)?;
            chunk.is_prepared_from(current).then_some(chunk)
        })? {
            WalkOutcome::Resolved(pose) => pose,
            WalkOutcome::NotReady { key } => return Ok(MotionStep::NotReady { key }),
            WalkOutcome::InitiallyIntersecting => return Ok(MotionStep::InitiallyIntersecting),
        };
        let sampled = MotionPose {
            pose,
            tick,
            terrain_at: world.published_at(),
        };
        self.state = MotionState::Stepped(sampled);
        Ok(MotionStep::Applied(sampled))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        convert::Infallible,
        num::{NonZeroU64, NonZeroUsize},
        sync::Arc,
        time::Duration,
    };

    use character::{Config, Controller, WalkConfig};
    use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
    use edit::{EditCommand, EditContent, OpId, Precondition};
    use query::TerrainChunk;
    use space::{ChunkKey, Frame, RegionId, SpaceId, VoxelBox};
    use voxel::{ChunkData, VoxelSample};
    use world::{InstallOutcome, InterestId, InterestOrder, Residency, ResidencyLimits};
    use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
    use worldgen::{DensityBounds, Generator};

    use super::{MotionAuthority, MotionError, MotionStep};

    #[derive(Debug)]
    struct AirGenerator {
        content: Arc<CompiledContent>,
    }

    impl Generator for AirGenerator {
        type Scratch = Vec<u8>;

        fn content(&self) -> &Arc<CompiledContent> {
            &self.content
        }

        fn input_id(&self, _space: SpaceId) -> GenerationId {
            GenerationId::from_hash(blake3::hash(b"host-motion-test-air-v1"))
        }

        fn point(&self, _pos: space::WorldPos) -> VoxelSample {
            VoxelSample::AIR
        }

        fn bounds(&self, _region: RegionId) -> DensityBounds {
            DensityBounds { min: 255, max: 255 }
        }

        fn chunk(
            &self,
            _key: ChunkKey,
            _scratch: &mut Vec<u8>,
        ) -> Result<ContentChunk, (voxel::ChunkIndex, ContentRuleError)> {
            ContentChunk::new(
                Arc::clone(&self.content),
                ChunkData::uniform(VoxelSample::AIR),
            )
        }
    }

    fn root() -> ChunkKey {
        ChunkKey::new(SpaceId(1), [0; 3]).expect("测试根区块有效")
    }

    fn run() -> WorldRun {
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        }
    }

    fn world() -> Residency<AirGenerator> {
        let source = PackSource::parse(
            include_str!("../../../content/verdantor.base/manifest.json"),
            include_str!("../../../content/verdantor.base/definitions.json"),
        )
        .expect("内置内容清单有效");
        let generator = Arc::new(AirGenerator {
            content: Arc::new(compile(&[source]).expect("内置内容可编译")),
        });
        let mut world = Residency::new(
            run(),
            generator,
            ResidencyLimits {
                max_interest_work: NonZeroUsize::new(64).expect("非零容量"),
                max_in_flight: NonZeroUsize::new(64).expect("非零容量"),
                max_resident_chunks: NonZeroUsize::new(64).expect("非零容量"),
                max_resident_bytes: NonZeroUsize::new(8 << 20).expect("非零容量"),
            },
        );
        let bounds = VoxelBox::new(
            root().checked_offset([-1; 3]).expect("下界有效").origin(),
            RegionId::from(root().checked_offset([2, 1, 1]).expect("上界有效")).max_inclusive(),
        )
        .expect("测试地形边界有效");
        world
            .set_interest(
                InterestId(1),
                bounds,
                bounds,
                0,
                InterestOrder::RangeMidpoint,
            )
            .expect("测试兴趣有效");
        for job in world.load_requests(usize::MAX).expect("地形任务可读取") {
            assert_eq!(
                world
                    .complete(job.run(&mut Vec::new()))
                    .expect("地形安装成功"),
                InstallOutcome::Installed
            );
        }
        world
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
        .expect("控制器参数有效");
        let walker = character::Walker::new(
            controller,
            WalkConfig {
                speed: 16.0,
                gravity: 1.0,
                max_fall_speed: 4.0,
                jump_speed: 0.0,
                step: Duration::from_millis(250),
            },
        )
        .expect("行走参数有效");
        MotionAuthority::new(
            run(),
            walker,
            character::Pose::new(Frame::from(root()), center).expect("初始姿势有效"),
        )
    }

    fn geometry(world: &mut Residency<AirGenerator>, key: ChunkKey) -> TerrainChunk {
        TerrainChunk::build(
            world
                .prepare_interaction_geometry(key)
                .expect("查询几何就绪"),
        )
        .expect("查询几何可构建")
    }

    fn intent() -> character::WalkIntent {
        character::WalkIntent::new([1.0, 0.0]).expect("行走意图有效")
    }

    // 缺少邻区块查询形状时不采用 tick 或姿势，准备后可在新 tick 重试同一意图。
    #[test]
    fn retries_after_required_neighbor_is_ready() {
        let mut world = world();
        let origin = root();
        let next = origin.checked_offset([1, 0, 0]).expect("邻区块有效");
        let current = geometry(&mut world, origin);
        let mut actor = authority([29.5, 15.0, 15.0]);
        let initial = actor.pose();
        let outcome = actor
            .advance(&world, NonZeroU64::MIN, intent(), |key| {
                (key == origin).then_some(&current)
            })
            .expect("尚未准备的几何为可恢复状态");
        assert!(matches!(outcome, MotionStep::NotReady { key } if key == next));
        assert!(actor.latest().is_none());
        assert_eq!(actor.pose(), initial);

        let neighbor = geometry(&mut world, next);
        let lookup = |key| match key {
            key if key == origin => Some(&current),
            key if key == next => Some(&neighbor),
            _ => None,
        };
        let MotionStep::Applied(sampled) = actor
            .advance(
                &world,
                NonZeroU64::new(2).expect("tick 非零"),
                intent(),
                lookup,
            )
            .expect("准备后求解成功")
        else {
            panic!("地形准备完成后应采用仍待处理的意图");
        };
        assert_eq!(sampled.tick, NonZeroU64::new(2).expect("tick 非零"));
        assert_eq!(sampled.terrain_at, world.published_at());
        assert_eq!(sampled.pose.frame(), Frame::from(next));
        assert!((sampled.pose.center()[0] - 1.5).abs() < 1e-8);
    }

    // 同一权威 tick 不可重复采用；拒绝发生在查询几何访问之前。
    #[test]
    fn rejects_duplicate_tick_before_geometry_lookup() {
        let mut world = world();
        let terrain = geometry(&mut world, root());
        let mut actor = authority([12.0; 3]);
        let MotionStep::Applied(initial) = actor
            .advance(&world, NonZeroU64::MIN, intent(), |_| Some(&terrain))
            .expect("首步成功")
        else {
            panic!("地形就绪时首步应成功");
        };
        let forbidden_lookup = |_| panic!("重复 tick 不应访问地形");
        assert!(matches!(
            actor.advance(&world, NonZeroU64::MIN, intent(), forbidden_lookup),
            Err(MotionError::TickOrder { previous, received })
                if previous == NonZeroU64::MIN && received == NonZeroU64::MIN
        ));
        assert_eq!(actor.latest(), Some(initial));
    }

    // 地形发布后旧碰撞形状不能推进姿势；匹配新切点的形状才允许求解。
    #[test]
    fn rejects_old_collision_shape_after_terrain_publication() {
        let mut world = world();
        let old = geometry(&mut world, root());
        let stone = world
            .content()
            .block_id("verdantor:stone_cube")
            .expect("内置石块存在");
        let obstacle = root()
            .origin()
            .checked_offset([17, 15, 15])
            .expect("障碍位置有效");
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
            .expect("编辑事务有效")
            .expect("编辑成功");
        let mut actor = authority([15.0, 15.5, 15.5]);
        let stale = actor
            .advance(&world, NonZeroU64::MIN, intent(), |_| Some(&old))
            .expect("旧几何应作为未就绪处理");
        assert!(matches!(stale, MotionStep::NotReady { key } if key == root()));
        assert!(actor.latest().is_none());

        let fresh = geometry(&mut world, root());
        let MotionStep::Applied(current) = actor
            .advance(
                &world,
                NonZeroU64::new(2).expect("tick 非零"),
                intent(),
                |_| Some(&fresh),
            )
            .expect("新切点形状应允许求解")
        else {
            panic!("当前权威切点应允许求解");
        };
        assert_eq!(current.terrain_at, commit.point());
        assert!((current.pose.center()[0] - 16.73).abs() < 1e-3);
    }
}
