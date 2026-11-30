use std::{
    collections::{HashMap, HashSet},
    num::{NonZeroU64, NonZeroUsize},
    time::Duration,
};

use character::{Controller, Pose, WalkConfig, Walker};
use net::{MotionInput, MotionRejection, MotionResponse, SessionId};
use query::TerrainChunk;
use replication::ServerSessions;
use space::ChunkKey;
use world::{Residency, ResidencyError};
use world_state::WorldRun;
use worldgen::Generator;

use crate::{MotionAuthority, MotionError, MotionStep, StartError};

const MAX_INDEXES_PER_ACTOR: usize = 16;

/// 启用会话角色运动的服务端配置。每个角色从宿主给定的出生姿势开始。
#[derive(Debug, Clone, Copy)]
pub struct MotionConfig {
    /// 碰撞约束与地面支撑规则。
    pub controller: Controller,
    /// 行走与重力参数；步长必须等于宿主 tick 间隔。
    pub walk: WalkConfig,
    /// 可信出生位置，由宿主装配而非客户端请求提供。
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
    run: WorldRun,
    setup: Option<MotionSetup>,
    actors: HashMap<SessionId, Actor>,
}

impl MotionRuntime {
    pub(crate) fn new(run: WorldRun, setup: Option<MotionSetup>) -> Self {
        Self {
            run,
            setup,
            actors: HashMap::new(),
        }
    }

    pub(crate) fn advance<G: Generator + 'static>(
        &mut self,
        sessions: &mut ServerSessions,
        world: &mut Residency<G>,
        tick: NonZeroU64,
    ) {
        let Some(setup) = self.setup else {
            sessions.advance_motion(|_, input, _| Some(reject(input, MotionRejection::Disabled)));
            return;
        };
        let mut prepares = setup.preparations_per_tick.get();
        sessions.advance_motion(|id, input, allows| {
            let actor = self.actors.entry(id).or_insert_with(|| Actor {
                state: MotionAuthority::new(self.run, setup.walker, setup.spawn),
                terrain: HashMap::new(),
            });
            actor.advance(world, tick, input, allows, &mut prepares)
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

struct Actor {
    state: MotionAuthority,
    terrain: HashMap<ChunkKey, TerrainChunk>,
}

impl Actor {
    fn advance<G: Generator + 'static>(
        &mut self,
        world: &mut Residency<G>,
        tick: NonZeroU64,
        input: MotionInput,
        allows: &dyn Fn(ChunkKey) -> bool,
        prepares: &mut usize,
    ) -> Option<MotionResponse> {
        self.terrain.retain(|&key, chunk| {
            allows(key)
                && world
                    .interaction(key)
                    .is_some_and(|source| chunk.is_prepared_from(source))
        });
        let mut read = HashSet::new();
        let reason = match self.state.advance(world, tick, Some(input), |key| {
            let chunk = allows(key).then(|| self.terrain.get(&key)).flatten()?;
            read.insert(key);
            Some(chunk)
        }) {
            Ok(MotionStep::Applied(snapshot)) => return Some(MotionResponse::Applied(snapshot)),
            Ok(MotionStep::NotReady { key }) => {
                return self.prepare(world, input, key, allows, prepares, &read);
            }
            Err(MotionError::InputOrder { .. } | MotionError::InputExhausted) => {
                MotionRejection::InputOrder
            }
            Ok(MotionStep::InitiallyIntersecting) | Err(_) => MotionRejection::Blocked,
        };
        Some(reject(input, reason))
    }

    fn prepare<G: Generator + 'static>(
        &mut self,
        world: &mut Residency<G>,
        input: MotionInput,
        key: ChunkKey,
        allows: &dyn Fn(ChunkKey) -> bool,
        prepares: &mut usize,
        read: &HashSet<ChunkKey>,
    ) -> Option<MotionResponse> {
        if !allows(key) {
            return Some(reject(input, MotionRejection::OutsideInterest));
        }
        if self.terrain.len() == MAX_INDEXES_PER_ACTOR {
            // 保留已证实为本次求解必需的前缀，容量不足时显式拒绝，避免反复淘汰和重建。
            self.terrain.retain(|key, _| read.contains(key));
            if self.terrain.len() == MAX_INDEXES_PER_ACTOR {
                return Some(reject(input, MotionRejection::Capacity));
            }
        }
        if *prepares == 0 {
            return None;
        }
        *prepares -= 1;
        let source = match world.interaction(key) {
            Some(source) => std::sync::Arc::clone(source),
            None => match world.prepare_interaction_geometry(key) {
                Ok(source) => source,
                Err(ResidencyError::NotResident { key }) if allows(key) => return None,
                Err(ResidencyError::NotResident { .. }) => {
                    return Some(reject(input, MotionRejection::OutsideInterest));
                }
                Err(error) if error.is_edit_capacity() => {
                    return Some(reject(input, MotionRejection::Capacity));
                }
                Err(_) => return Some(reject(input, MotionRejection::Blocked)),
            },
        };
        match TerrainChunk::build(source) {
            Ok(geometry) => {
                self.terrain.insert(key, geometry);
                None
            }
            Err(_) => Some(reject(input, MotionRejection::Blocked)),
        }
    }
}

fn reject(input: MotionInput, reason: MotionRejection) -> MotionResponse {
    MotionResponse::Rejected {
        sequence: input.sequence,
        reason,
    }
}
