use std::{num::NonZeroUsize, time::Duration};

use world::ResidencyLimits;
use world_state::WorldRun;

use crate::HostAuditLimits;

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

/// 单次宿主运行的连接与交付预算。
#[derive(Debug, Clone, Copy)]
pub struct SessionLimits {
    /// 初始连接数上限，退出连接只保留不含世界数据的结束原因。
    pub connections: NonZeroUsize,
    /// 每连接的活跃订阅数上限。
    pub subscriptions_per_connection: NonZeroUsize,
    /// 每订阅持有账条目上限，包含未维护缓存，不与权威世界驻留容量混用。
    pub held_chunks_per_subscription: NonZeroUsize,
    /// 每连接冻结完整目标与待传输初发、修复载荷的总字节，不跨对象扣除共享。
    ///
    /// 每个 `ChunkUpdate` 计完整内联对象、可达编码与 Brick 历史堆分配。
    /// 传输接纳只释放待发对象，冻结目标保留至安装回执或订阅结束。
    /// 清单、目标目录和队列容器另由订阅数、持有账与世界兴趣工作上限约束，
    /// 不包含内容表、传输队列或旧客户端视图。
    pub pending_payload_bytes: NonZeroUsize,
    /// 连续未满足区域需求的就绪预算，以及每批从准备到完整安装回执的等待预算。
    ///
    /// 部分采用、无关世界提交和优先级或滞回更新不为持续缺失的需求续期。
    pub max_wait: Duration,
    /// 持有账审计逐连接隔离的工作、内存和等待预算。
    pub audit: HostAuditLimits,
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
