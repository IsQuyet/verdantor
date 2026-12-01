use std::num::NonZeroU64;

use character::{Pose, WalkIntent};
use world_state::CommitPoint;

use crate::MotionBatchError;

/// 依附于当前连接的一段连续行走意图，每条意图只对其目标宿主 tick 有效。
///
/// 首项编号加上其后的索引即可得到目标 tick。不同批可有间隔；已结束的 tick
/// 不再接纳，缺失的输入用中性意图求解。接收方按会话预算限制可缓冲的未来范围。
#[derive(Debug, Clone, PartialEq)]
pub struct MotionBatch {
    first_tick: NonZeroU64,
    last_tick: NonZeroU64,
    intents: Box<[WalkIntent]>,
}

impl MotionBatch {
    /// 用首个目标 tick 和依序取得的意图构造一批输入。
    ///
    /// # Errors
    ///
    /// 输入为空或包含不能编号的 tick 时拒绝整批。
    pub fn new(
        first_tick: NonZeroU64,
        intents: Box<[WalkIntent]>,
    ) -> Result<Self, MotionBatchError> {
        let last_index = intents
            .len()
            .checked_sub(1)
            .ok_or(MotionBatchError::Empty)?;
        let offset = u64::try_from(last_index).map_err(|_| MotionBatchError::TickOverflow)?;
        let last_tick = first_tick
            .checked_add(offset)
            .ok_or(MotionBatchError::TickOverflow)?;
        Ok(Self {
            first_tick,
            last_tick,
            intents,
        })
    }

    /// 首个意图的目标宿主 tick。
    #[must_use]
    pub const fn first_tick(&self) -> NonZeroU64 {
        self.first_tick
    }

    /// 最后一个意图的目标宿主 tick。
    #[must_use]
    pub const fn last_tick(&self) -> NonZeroU64 {
        self.last_tick
    }

    /// 在连续目标范围内按序排列的意图。
    #[must_use]
    pub fn intents(&self) -> &[WalkIntent] {
        &self.intents
    }
}

/// 一次成功求解的权威角色姿势及其依赖的地形切点。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionPose {
    /// 固定步求解后的姿势与落地状态。
    pub pose: Pose,
    /// 本次姿势实际成功求解的宿主 tick。
    pub tick: NonZeroU64,
    /// 求解所用的权威地形切点，同时绑定本次世界运行。
    pub terrain_at: CommitPoint,
}

/// 宿主权威姿势和已结束的输入 tick 前缀，两者可以在不同的 tick 上。
///
/// 遇到地形未就绪时，宿主保留最近有效姿势和实际切点，仍结束旧输入槽；客户端
/// 以处理进度清理过期输入，用姿势切点核对用于回放的确认地形。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionProgress {
    through_tick: NonZeroU64,
    sampled: MotionPose,
}

impl MotionProgress {
    /// 绑定已结束的宿主 tick 和最近实际采用的姿势。
    ///
    /// 姿势晚于处理进度时返回 `None`，避免把未来姿势当作已采用事实。
    #[must_use]
    pub fn new(through_tick: NonZeroU64, sampled: MotionPose) -> Option<Self> {
        (sampled.tick <= through_tick).then_some(Self {
            through_tick,
            sampled,
        })
    }

    /// 至此所有输入槽均已结束；存在输入、已执行位移和实际成功求解分别由宿主判断。
    #[must_use]
    pub const fn through_tick(&self) -> NonZeroU64 {
        self.through_tick
    }

    /// 最近有效的权威姿势和它实际使用的地形。
    #[must_use]
    pub const fn sampled(&self) -> MotionPose {
        self.sampled
    }
}

/// 当前连接的定时运动流消息。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionStream {
    /// 已安全出生，首个权威姿势和窗口共同确定后续输入的时间边界。
    Spawned {
        /// 首次安全站立的权威姿势。
        sampled: MotionPose,
        /// 相对于最新已结束 tick 可接纳的最大提前步数，由宿主配置。
        future_ticks: NonZeroU64,
    },
    /// 出生未成功；无已建立角色，不推进输入槽。
    SpawnRejected(MotionRejection),
    /// 已出生角色的新处理水位和最近有效姿势。
    Progress(MotionProgress),
}

/// 已校验的行走意图。编号在会话角色生命期内从 1 起连续递增。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionInput {
    /// 本次请求的输入编号，与服务器模拟 tick 分开。
    pub sequence: NonZeroU64,
    /// 平面行走意图。位置和速度由权威姿势决定。
    pub intent: WalkIntent,
}

/// 一次成功采用的权威角色运动。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionSnapshot {
    /// 步进后的姿势与落地状态。
    pub pose: Pose,
    /// 服务端采用本次姿势的模拟 tick。
    pub tick: NonZeroU64,
    /// 已采用输入的连续前缀；无主动输入的模拟步保持此前缀。
    pub through_input: Option<NonZeroU64>,
    /// 查询所用的权威地形切点，与耐久水位无关。
    pub terrain_at: CommitPoint,
}

/// 一次行走输入没有被采用的原因；拒绝不推进输入前缀。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionRejection {
    /// 该宿主未启用角色运动。
    Disabled,
    /// 本次编号不等于下一个可采用输入。
    InputOrder,
    /// 地形相交或无法产生可靠的运动结果。
    Blocked,
    /// 求解需要尚未获准驻留的范围。
    OutsideInterest,
    /// 为这次行走准备的地形达到工作预算。
    Capacity,
    /// 在出生点附近的完整权威地形中未找到安全的站立位置。
    NoSafeSpawn,
}

/// 对发起方的行走回执；等待已获准但尚未就绪的地形时不提前回执。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionResponse {
    /// 输入与步进结果一并采用。
    Applied(MotionSnapshot),
    /// 未采用本条输入。
    Rejected {
        /// 被拒绝的请求编号。
        sequence: NonZeroU64,
        /// 未采用的原因。
        reason: MotionRejection,
    },
}
