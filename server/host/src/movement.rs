use std::num::NonZeroU64;

use character::{MoveError, Pose, WalkIntent, WalkOutcome, Walker};
use net::{MotionInput, MotionSnapshot};
use query::TerrainChunk;
use space::ChunkKey;
use world::Residency;
use world_state::WorldRun;
use worldgen::Generator;

/// 角色在当前 tick 的推进结果。
#[derive(Debug, Clone, Copy)]
pub enum MotionStep {
    /// 本步已同时采用姿势、tick 和输入前缀。
    Applied(MotionSnapshot),
    /// 所需查询几何未准备或已与当前权威地形失配；姿势和输入均未推进。
    NotReady {
        /// 首个需要准备的几何归属。
        key: ChunkKey,
    },
    /// 胶囊与地形相交，当前动作无法求解；保留原状态等待显式处置。
    InitiallyIntersecting,
}

/// 输入边界或几何出错，本步不采用任何角色事实。
#[derive(Debug, thiserror::Error)]
pub enum MotionError {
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
    /// 有编号的输入必须连续采用，重复和缺口都不执行。
    #[error("角色运动预期输入 {expected}，实际为 {received}")]
    InputOrder {
        /// 下一个可采用的编号。
        expected: NonZeroU64,
        /// 本次提供的编号。
        received: NonZeroU64,
    },
    /// 输入序列已到上限；不会回绕。
    #[error("角色运动输入序列已耗尽")]
    InputExhausted,
    /// 共享行走规则未能求解。
    #[error(transparent)]
    Walk(#[from] MoveError),
}

/// 一个角色的权威运动所有者，供服务端模拟线程按固定 tick 调用。
///
/// 几何准备、输入排队和角色的生命期由调用方安排；本类型只读取已准备的形状，
/// 每次推进先完整求解，再一次性采用结果。该状态不写入地形发布记录。
#[derive(Debug)]
pub struct MotionAuthority {
    run: WorldRun,
    walker: Walker,
    state: MotionState,
}

#[derive(Debug)]
enum MotionState {
    Initial(Pose),
    Stepped(MotionSnapshot),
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

    /// 最近一次采用的运动状态；尚未成功模拟时为空。
    #[must_use]
    pub const fn latest(&self) -> Option<MotionSnapshot> {
        match self.state {
            MotionState::Initial(_) => None,
            MotionState::Stepped(snapshot) => Some(snapshot),
        }
    }

    /// 在不可变的当前权威地形上执行一个固定模拟步。无输入时静止意图仍受重力影响。
    ///
    /// `lookup` 提供预先构建的查询几何。只有与驻留表当前不可变输入精确匹配的条目
    /// 才能参与求解。未就绪时不消费输入，调用者可保留该输入在后续 tick 重试。
    ///
    /// # Errors
    ///
    /// 世界运行、tick 或输入编号不匹配，或者共享行走规则无法求解时返回错误。
    pub fn advance<'a, G: Generator + 'static>(
        &mut self,
        world: &Residency<G>,
        tick: NonZeroU64,
        input: Option<MotionInput>,
        lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionStep, MotionError> {
        self.check_step(world, tick)?;
        let prior = self.latest().and_then(|snapshot| snapshot.through_input);
        let (intent, through_input) = if let Some(input) = input {
            let expected = match prior {
                Some(sequence) => sequence.checked_add(1).ok_or(MotionError::InputExhausted)?,
                None => NonZeroU64::MIN,
            };
            if input.sequence != expected {
                return Err(MotionError::InputOrder {
                    expected,
                    received: input.sequence,
                });
            }
            (input.intent, Some(input.sequence))
        } else {
            (WalkIntent::IDLE, prior)
        };
        self.solve(world, tick, intent, through_input, lookup)
    }

    pub(crate) fn advance_intent<'a, G: Generator + 'static>(
        &mut self,
        world: &Residency<G>,
        tick: NonZeroU64,
        intent: WalkIntent,
        lookup: impl FnMut(ChunkKey) -> Option<&'a TerrainChunk>,
    ) -> Result<MotionStep, MotionError> {
        self.check_step(world, tick)?;
        // 定时流由会话层结束 tick 槽；运动所有者只采用成功求解的姿势。
        self.solve(world, tick, intent, None, lookup)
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
        through_input: Option<NonZeroU64>,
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
        let snapshot = MotionSnapshot {
            pose,
            tick,
            through_input,
            terrain_at: world.published_at(),
        };
        self.state = MotionState::Stepped(snapshot);
        Ok(MotionStep::Applied(snapshot))
    }
}
