use std::num::NonZeroU64;

use character::{Pose, WalkIntent};
use world_state::CommitPoint;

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
