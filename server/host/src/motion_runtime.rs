use std::{
    collections::{HashMap, HashSet},
    num::{NonZeroU64, NonZeroUsize},
    time::Duration,
};

use character::{Controller, Pose, WalkConfig, WalkIntent, Walker};
use net::{MotionPose, MotionRejection, SessionId};
use query::TerrainChunk;
use replication::{MotionWork, ServerSessions};
use space::ChunkKey;
use world::{Residency, ResidencyError};
use worldgen::Generator;

use crate::{
    StartError,
    movement::{MotionAuthority, MotionError, MotionStep},
    spawn::{self, Search},
};

const MAX_INDEXES_PER_ACTOR: usize = 16;
// 宿主以此限制每连接能占用的未来槽位；客户端所用预测提前量另按响应时序确定。
const FUTURE_TICKS_LIMIT: NonZeroU64 = NonZeroU64::MIN.saturating_add(7);

/// 启用会话角色运动的服务端配置。宿主在给定位置附近寻找安全的首次站立姿势。
#[derive(Debug, Clone, Copy)]
pub struct MotionConfig {
    /// 碰撞约束与地面支撑规则。
    pub controller: Controller,
    /// 行走与重力参数；步长必须等于宿主 tick 间隔。
    pub walk: WalkConfig,
    /// 初次出生的可选参考姿势。缺省时仍可从本地飞行请求在相机附近落脚。
    pub spawn: Option<Pose>,
    /// 所有会话共享的每 tick 几何准备次数。
    pub preparations_per_tick: NonZeroUsize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MotionSetup {
    walker: Walker,
    spawn: Option<Pose>,
    preparations_per_tick: NonZeroUsize,
}

impl MotionSetup {
    pub(crate) fn new(config: MotionConfig, interval: Duration) -> Result<Self, StartError> {
        if config.walk.step != interval {
            return Err(StartError::InvalidConfiguration);
        }
        let walker = Walker::new(config.controller, config.walk)
            .map_err(|_| StartError::InvalidConfiguration)?;
        Ok(Self {
            walker,
            spawn: config.spawn,
            preparations_per_tick: config.preparations_per_tick,
        })
    }
}

pub(crate) struct MotionRuntime {
    setup: Option<MotionSetup>,
    actors: HashMap<SessionId, Actor>,
}

impl MotionRuntime {
    pub(crate) fn new(setup: Option<MotionSetup>) -> Self {
        Self {
            setup,
            actors: HashMap::new(),
        }
    }

    pub(crate) fn adopted_pose(&self, session: SessionId) -> Option<Pose> {
        self.actors
            .get(&session)?
            .state
            .as_ref()?
            .latest()
            .map(|snapshot| snapshot.pose)
    }

    pub(crate) fn advance<G: Generator + 'static>(
        &mut self,
        sessions: &mut ServerSessions,
        world: &mut Residency<G>,
        tick: NonZeroU64,
    ) {
        let Some(setup) = self.setup else {
            sessions.advance_motion_stream(tick, FUTURE_TICKS_LIMIT, |_, _, _| {
                Some(Err(MotionRejection::Disabled))
            });
            return;
        };
        #[cfg(feature = "profiling")]
        let _motion_tick = tracing::info_span!(target: "verdantor::profiling", "host.motion.tick", tick = tick.get()).entered();
        let mut prepares = setup.preparations_per_tick.get();
        sessions.advance_motion_stream(tick, FUTURE_TICKS_LIMIT, |id, work, allows| {
            self.actors.entry(id).or_default().advance_timed(
                world,
                &setup,
                tick,
                work,
                allows,
                &mut prepares,
            )
        });
    }

    pub(crate) fn retain_active(&mut self, sessions: &ServerSessions) {
        if self.actors.is_empty() {
            return;
        }
        let live = sessions.motion_actor_ids().collect::<HashSet<_>>();
        self.actors.retain(|id, _| live.contains(id));
    }
}

#[derive(Default)]
struct Actor {
    state: Option<MotionAuthority>,
    terrain: HashMap<ChunkKey, TerrainChunk>,
}

impl Actor {
    fn advance_timed<G: Generator + 'static>(
        &mut self,
        world: &mut Residency<G>,
        setup: &MotionSetup,
        tick: NonZeroU64,
        work: MotionWork,
        allows: &dyn Fn(ChunkKey) -> bool,
        prepares: &mut usize,
    ) -> Option<Result<MotionPose, MotionRejection>> {
        #[cfg(feature = "profiling")]
        let has_input = matches!(work, MotionWork::Step(Some(_)));
        let result = self.solve(world, setup, tick, work, allows, prepares);
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", tick = tick.get(), input = has_input,
            adopted = matches!(result, Ok(Some(_))),
            vertical_speed = ?result.as_ref().ok().and_then(|sampled| sampled.as_ref()).map(|sampled| sampled.pose.vertical_speed()),
            "host.motion.stream_step");
        result
            .map(|sampled| {
                sampled.map(|sampled| MotionPose {
                    pose: sampled.pose,
                    tick: sampled.tick,
                    terrain_at: sampled.terrain_at,
                })
            })
            .transpose()
    }

    fn solve<G: Generator + 'static>(
        &mut self,
        world: &mut Residency<G>,
        setup: &MotionSetup,
        tick: NonZeroU64,
        work: MotionWork,
        allows: &dyn Fn(ChunkKey) -> bool,
        prepares: &mut usize,
    ) -> Result<Option<MotionPose>, MotionRejection> {
        self.terrain.retain(|&key, chunk| {
            allows(key)
                && world
                    .interaction(key)
                    .is_some_and(|source| chunk.is_prepared_from(source))
        });
        let mut read = HashSet::new();
        let step = {
            #[cfg(feature = "profiling")]
            let _solve = tracing::info_span!(target: "verdantor::profiling", "host.motion.solve",
                tick = tick.get(), cached_indexes = self.terrain.len())
            .entered();
            step(&mut self.state, world, setup, tick, work, allows, |key| {
                let chunk = allows(key).then(|| self.terrain.get(&key)).flatten()?;
                read.insert(key);
                Some(chunk)
            })
        }?;
        match step {
            MotionStep::Applied(snapshot) => Ok(Some(snapshot)),
            MotionStep::NotReady { key } => {
                let preparation = self.prepare(world, key, allows, prepares, &read)?;
                if matches!(
                    (work, preparation),
                    (MotionWork::LandNear { .. }, Preparation::Missing)
                ) {
                    return Err(MotionRejection::Blocked);
                }
                Ok(None)
            }
            MotionStep::InitiallyIntersecting => Err(MotionRejection::Blocked),
        }
    }

    fn prepare<G: Generator + 'static>(
        &mut self,
        world: &mut Residency<G>,
        key: ChunkKey,
        allows: &dyn Fn(ChunkKey) -> bool,
        prepares: &mut usize,
        read: &HashSet<ChunkKey>,
    ) -> Result<Preparation, MotionRejection> {
        if !allows(key) {
            return Err(MotionRejection::OutsideInterest);
        }
        if self.terrain.len() == MAX_INDEXES_PER_ACTOR {
            // 保留已证实为本次求解必需的前缀，容量不足时显式拒绝，避免反复淘汰和重建。
            self.terrain.retain(|key, _| read.contains(key));
            if self.terrain.len() == MAX_INDEXES_PER_ACTOR {
                return Err(MotionRejection::Capacity);
            }
        }
        if *prepares == 0 {
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", root = ?key, reason = "budget", "host.motion.wait");
            return Ok(Preparation::Retry);
        }
        *prepares -= 1;
        let source = if let Some(source) = world.interaction(key) {
            std::sync::Arc::clone(source)
        } else {
            let geometry = {
                #[cfg(feature = "profiling")]
                let _geometry =
                    tracing::info_span!(target: "verdantor::profiling", "host.motion.geometry",
                    root = ?key)
                    .entered();
                world.prepare_interaction_geometry(key)
            };
            match geometry {
                Ok(source) => source,
                Err(ResidencyError::NotResident { key }) if allows(key) => {
                    #[cfg(feature = "profiling")]
                    tracing::info!(target: "verdantor::profiling", root = ?key, reason = "terrain", "host.motion.wait");
                    return Ok(Preparation::Missing);
                }
                Err(ResidencyError::NotResident { .. }) => {
                    return Err(MotionRejection::OutsideInterest);
                }
                Err(error) if error.is_edit_capacity() => return Err(MotionRejection::Capacity),
                Err(_) => return Err(MotionRejection::Blocked),
            }
        };
        #[cfg(feature = "profiling")]
        let _index = tracing::info_span!(target: "verdantor::profiling", "host.motion.index",
            root = ?key, source_bytes = source.retained_bytes())
        .entered();
        let geometry = TerrainChunk::build(source).map_err(|_| MotionRejection::Blocked)?;
        self.terrain.insert(key, geometry);
        Ok(Preparation::Retry)
    }
}

// 区分几何准备的正常重试与缺少权威区块。手动落脚可在后者发生时保留飞行并反馈。
enum Preparation {
    Retry,
    Missing,
}

fn step<'a, G: Generator + 'static>(
    state: &mut Option<MotionAuthority>,
    world: &Residency<G>,
    setup: &MotionSetup,
    tick: NonZeroU64,
    work: MotionWork,
    allows: &dyn Fn(ChunkKey) -> bool,
    mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
) -> Result<MotionStep, MotionRejection> {
    let preferred = match work {
        MotionWork::Step(intent) => {
            return state
                .as_mut()
                .ok_or(MotionRejection::Blocked)?
                .advance(world, tick, intent.unwrap_or(WalkIntent::IDLE), lookup)
                .map_err(|error| motion_rejection(&error));
        }
        MotionWork::Spawn => setup.spawn.ok_or(MotionRejection::Disabled)?,
        MotionWork::LandNear { frame, eye } => Pose::new(frame, interaction::character_center(eye))
            .map_err(|_| MotionRejection::Blocked)?,
    };
    let result = spawn::choose(world, &setup.walker, preferred, allows, &mut lookup)
        .map_err(|_| MotionRejection::Blocked)?;
    let pose = match result {
        Search::Found(pose) => pose,
        Search::Missing(key) => return Ok(MotionStep::NotReady { key }),
        Search::Exhausted => return Err(MotionRejection::NoSafeSpawn),
    };
    let mut starting = MotionAuthority::new(world.run_id(), setup.walker, pose);
    let step = starting
        .advance(world, tick, WalkIntent::IDLE, lookup)
        .map_err(|error| motion_rejection(&error))?;
    // 只有首次姿势和地形切点都就绪时才建立角色。
    if matches!(step, MotionStep::Applied(_)) {
        *state = Some(starting);
    }
    Ok(step)
}

fn motion_rejection(error: &MotionError) -> MotionRejection {
    match error {
        MotionError::WorldRunMismatch | MotionError::TickOrder { .. } | MotionError::Walk(_) => {
            MotionRejection::Blocked
        }
    }
}
