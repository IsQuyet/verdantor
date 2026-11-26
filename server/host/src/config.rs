use std::{num::NonZeroUsize, time::Duration};

use replication::SessionLimits;
use world::ResidencyLimits;
use world_state::WorldRun;

/// 每次模拟 tick 的有限工作量，连接工作预算逐连接公平分配。
#[derive(Debug, Clone, Copy)]
pub struct TickBudget {
    /// 每连接最多接收的控制消息数。
    pub requests_per_connection: NonZeroUsize,
    /// 最多消费的生成回报数。
    pub generation_results: NonZeroUsize,
    /// 最多派发的生成任务数。
    pub generation_requests: NonZeroUsize,
    /// 每连接最多成功交付的控制消息与区域结果总数。
    pub sends_per_connection: NonZeroUsize,
    /// 最多卸载的耐久区域数。
    pub evictions: NonZeroUsize,
}

/// 服务端 App 的装配参数，两种进程部署方式共用，不含集成模式开关。
#[derive(Debug, Clone, Copy)]
pub struct ServerConfig {
    /// 已分配的世界运行身份。
    pub run: WorldRun,
    /// 权威世界的驻留与物理任务预算。
    pub residency: ResidencyLimits,
    /// 共享计算池中本次运行可接纳的生成任务数。
    pub generation_capacity: NonZeroUsize,
    /// 固定模拟 tick 间隔，过载不通过无界补跑追赶。
    pub tick_interval: Duration,
    /// 每 tick 工作预算。
    pub tick: TickBudget,
    /// 连接与供给预算。
    pub sessions: SessionLimits,
}
