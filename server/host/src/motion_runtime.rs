use std::{
    collections::{HashMap, HashSet},
    num::{NonZeroU64, NonZeroUsize},
    time::Duration,
};

use character::{Controller, Pose, WalkConfig, WalkIntent, Walker};
use net::{MotionInput, MotionPose, MotionRejection, MotionResponse, MotionSnapshot, SessionId};
use query::TerrainChunk;
use replication::{MotionWork, ServerSessions};
use space::ChunkKey;
use world::{Residency, ResidencyError};
use worldgen::Generator;

use crate::{
    MotionAuthority, MotionError, MotionStep, StartError,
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
    /// 出生搜索的可信参考姿势；实际落点由权威地形决定。
    pub spawn: Pose,
    /// 所有会话共享的每 tick 几何准备次数。
    pub preparations_per_tick: NonZeroUsize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MotionSetup {
    walker: Walker,
    spawn: Pose,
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

    pub(crate) const fn enabled(&self) -> bool {
        self.setup.is_some()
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
            sessions.advance_motion(|_, input, _| Some(reject(input, MotionRejection::Disabled)));
            sessions.advance_motion_stream(tick, FUTURE_TICKS_LIMIT, |_, _, _| {
                Some(Err(MotionRejection::Disabled))
            });
            return;
        };
        #[cfg(feature = "profiling")]
        let _motion_tick = tracing::info_span!(target: "verdantor::profiling", "host.motion.tick", tick = tick.get()).entered();
        let mut prepares = setup.preparations_per_tick.get();
        sessions.advance_motion(|id, input, allows| {
            #[cfg(feature = "profiling")]
            let _attempt = tracing::info_span!(target: "verdantor::profiling", "host.motion.input",
                session = ?id, sequence = input.sequence.get(), tick = tick.get(), terrain_at = ?world.published_at()).entered();
            let actor = self.actors.entry(id).or_default();
            actor.advance(world, &setup, tick, input, allows, &mut prepares)
        });
        sessions.advance_motion_stream(tick, FUTURE_TICKS_LIMIT, |id, work, allows| {
            let intent = match work {
                MotionWork::Spawn => None,
                MotionWork::Step(intent) => intent,
            };
            self.actors.entry(id).or_default().advance_timed(
                world,
                &setup,
                tick,
                intent,
                allows,
                &mut prepares,
            )
        });
    }

    pub(crate) fn retain_active(&mut self, sessions: &ServerSessions) {
        if self.actors.is_empty() {
            return;
        }
        let live = sessions.active_session_ids().collect::<HashSet<_>>();
        self.actors.retain(|id, _| live.contains(id));
    }
}

// 在客户端切换完成前，两种会话输入由同一权威角色求解路径承接。
#[derive(Clone, Copy)]
enum Drive {
    Request(MotionInput),
    Timed(WalkIntent),
}

#[derive(Default)]
struct Actor {
    state: Option<MotionAuthority>,
    terrain: HashMap<ChunkKey, TerrainChunk>,
}

impl Actor {
    fn advance<G: Generator + 'static>(
        &mut self,
        world: &mut Residency<G>,
        setup: &MotionSetup,
        tick: NonZeroU64,
        input: MotionInput,
        allows: &dyn Fn(ChunkKey) -> bool,
        prepares: &mut usize,
    ) -> Option<MotionResponse> {
        match self.solve(world, setup, tick, Drive::Request(input), allows, prepares) {
            Ok(Some(pose)) => Some(MotionResponse::Applied(pose)),
            Ok(None) => None,
            Err(reason) => Some(reject(input, reason)),
        }
    }

    fn advance_timed<G: Generator + 'static>(
        &mut self,
        world: &mut Residency<G>,
        setup: &MotionSetup,
        tick: NonZeroU64,
        intent: Option<WalkIntent>,
        allows: &dyn Fn(ChunkKey) -> bool,
        prepares: &mut usize,
    ) -> Option<Result<MotionPose, MotionRejection>> {
        let drive = Drive::Timed(intent.unwrap_or(WalkIntent::IDLE));
        let result = self.solve(world, setup, tick, drive, allows, prepares);
        #[cfg(feature = "profiling")]
        tracing::info!(target: "verdantor::profiling", tick = tick.get(), input = intent.is_some(),
            adopted = matches!(result, Ok(Some(_))), "host.motion.stream_step");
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
        drive: Drive,
        allows: &dyn Fn(ChunkKey) -> bool,
        prepares: &mut usize,
    ) -> Result<Option<MotionSnapshot>, MotionRejection> {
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
            step(&mut self.state, world, setup, tick, drive, allows, |key| {
                let chunk = allows(key).then(|| self.terrain.get(&key)).flatten()?;
                read.insert(key);
                Some(chunk)
            })
        }?;
        match step {
            MotionStep::Applied(snapshot) => Ok(Some(snapshot)),
            MotionStep::NotReady { key } => {
                self.prepare(world, key, allows, prepares, &read)?;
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
    ) -> Result<(), MotionRejection> {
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
            return Ok(());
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
                    return Ok(());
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
        Ok(())
    }
}

fn step<'a, G: Generator + 'static>(
    state: &mut Option<MotionAuthority>,
    world: &Residency<G>,
    setup: &MotionSetup,
    tick: NonZeroU64,
    drive: Drive,
    allows: &dyn Fn(ChunkKey) -> bool,
    mut lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
) -> Result<MotionStep, MotionRejection> {
    let adopt = |state: &mut MotionAuthority, lookup| {
        match drive {
            Drive::Request(input) => state.advance(world, tick, Some(input), lookup),
            Drive::Timed(intent) => state.advance_intent(world, tick, intent, lookup),
        }
        .map_err(|error| motion_rejection(&error))
    };
    if let Some(state) = state {
        return adopt(state, lookup);
    }
    if let Drive::Request(input) = drive
        && input.sequence != NonZeroU64::MIN
    {
        return Err(MotionRejection::InputOrder);
    }
    let result = spawn::choose(world, &setup.walker, setup.spawn, allows, &mut lookup)
        .map_err(|_| MotionRejection::Blocked)?;
    let pose = match result {
        Search::Found(pose) => pose,
        Search::Missing(key) => return Ok(MotionStep::NotReady { key }),
        Search::Exhausted => return Err(MotionRejection::NoSafeSpawn),
    };
    let mut starting = MotionAuthority::new(world.run_id(), setup.walker, pose);
    let step = adopt(&mut starting, lookup)?;
    // 只有首次姿势、输入前缀和地形切点都就绪时才建立角色。
    if matches!(step, MotionStep::Applied(_)) {
        *state = Some(starting);
    }
    Ok(step)
}

fn motion_rejection(error: &MotionError) -> MotionRejection {
    match error {
        MotionError::InputOrder { .. } | MotionError::InputExhausted => MotionRejection::InputOrder,
        _ => MotionRejection::Blocked,
    }
}

fn reject(input: MotionInput, reason: MotionRejection) -> MotionResponse {
    MotionResponse::Rejected {
        sequence: input.sequence,
        reason,
    }
}
