//! 会话行走流对调用方报告的输入和预测状态。

use character::Pose;
use space::ChunkKey;
use world_state::CommitPoint;

/// 本地行走输入无法进入会话的原因。
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MotionQueueError {
    /// 连接已结束。
    #[error("连接已结束")]
    Closed,
    /// 本连接已有运动预测状态。
    #[error("连接已启用运动预测")]
    AlreadyEnabled,
    /// 本连接未启用运动预测。
    #[error("连接尚未启用运动预测")]
    NotEnabled,
    /// 正等待当前连接的权威出生。
    #[error("尚未取得权威出生")]
    AwaitingSpawn,
    /// 目标槽已结束、超过窗口或未严格递增。
    #[error("目标运动 tick 不在可接纳窗口或顺序无效")]
    TargetTick,
    /// 当前连接已有尚未完成或尚未取走结果的运动方式切换。
    #[error("运动方式切换仍待处理")]
    SwitchPending,
    /// 请求的运动方式与当前权威运动状态不符。
    #[error("当前运动状态不允许此切换")]
    InvalidSwitch,
}

/// 执行一次完整预测回放的状态。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MotionReplay {
    /// 尚无可信的权威姿势。
    AwaitingAuthority,
    /// 当前组尚未确认到权威姿势所用的地形切点。
    AwaitingTerrain(CommitPoint),
    /// 仍有一个必要区块缺少同版本碰撞形状。
    NotReady(ChunkKey),
    /// 校正或回放起点已与地形相交。
    InitiallyIntersecting,
    /// 整个窗口重放完成，预测姿势可采用。
    Resolved(Pose),
}
