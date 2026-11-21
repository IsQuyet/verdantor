use std::{num::NonZeroUsize, time::Duration};

use world::ResidencyLimits;
use world_state::WorldRun;

use crate::{HostAuditLimits, HostCacheLimits, HostInterestLimits};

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
    /// 同时承担责任的连接上限，覆盖排队、服务与退役清理中的连接。
    pub connections: NonZeroUsize,
    /// 每连接尚未取消的订阅生命周期数上限，包含首次请求已拒绝的结果责任。
    pub subscriptions_per_connection: NonZeroUsize,
    /// 观察需求的显示、保留与输入供给政策。
    pub interest: HostInterestLimits,
    /// 每订阅持有账条目上限，包含未维护缓存，不与权威世界驻留容量混用。
    pub held_chunks_per_subscription: NonZeroUsize,
    /// 单条接收消息的自有对象 E 和解码额外构造 D，开始接收前交给传输强制执行。
    ///
    /// 本连接一次接收一项。旧 `last_fact` 在事实原子替换或连接退役前继续持有。
    /// 输入组合上界为 2E + D 加会话固定元数据及独立终态槽，独立于冻结/交付预算 L。
    pub receive: net::ReceiveLimits,
    /// 每连接冻结、交付与构造的总预留 L，各订阅批次的 B 相加受此限制。
    ///
    /// 每批 `B = F + max(I, r) + metadata + construction_peak`。F 对 Full 初发只持有
    /// 目标描述符，对 Patch/Cache 初发持有同目标修复 Full；I 包含统一初发队列
    /// 及发送清单副本，r 包含唯一物化的 Full 修复。
    /// metadata 包含 pending、规范目标与维护目录、原清单及容器空槽；构造峰值
    /// 覆盖仍存活的轻量工作区和额外封装。共享载荷按逻辑 owner 分别全额计费。
    ///
    /// 本实现保守保留整批 B 至 Installed 或退役，发送接纳不把其修复资格借给
    /// 其他批次。传输控制与区域队列各有独立限额，接纳只转移消息 owner。
    /// 缓存报价、审计、正常 H/M 和内容表由自身限额管理，旧客户端视图归客户端。
    /// 正常 H 的条目受 `held_chunks_per_subscription` 限制，M 及范围差额受世界兴趣
    /// 工作规模限制；ACK 建立新 M 时旧确认根与新根的逻辑条目各计一份，pending
    /// 目录仍由 B 持有。持久树节点指针和分配器开销沿既有逻辑口径排除。
    pub pending_payload_bytes: NonZeroUsize,
    /// 已接纳冻结批次从绑定目标并开始材化至完整 Installed 的绝对资源留存时长。
    ///
    /// 构造、发送、修复和回执共用本起点，部分进展不续期。尚未冻结的生成与
    /// 额度排队由各自的工作 owner 持续管理，不消耗本批次期限。
    pub batch_max_age: Duration,
    /// 持有账审计逐连接隔离的工作、内存和等待预算。
    pub audit: HostAuditLimits,
    /// 首次订阅前可选缓存报价的提示、分页和等待预算。
    pub cache: HostCacheLimits,
}

impl SessionLimits {
    pub(crate) fn receive_combined_bytes(self) -> Option<usize> {
        // LastFact 的内联已包含在 E；会话布局之外的一次性终态由其所有者给出实际费用。
        let fixed = size_of::<crate::session::Session>()
            .checked_sub(size_of::<net::ClientControl>())?
            .checked_add(crate::admission::ConnectionResponsibility::terminal_bytes())?;
        self.receive
            .checked_max_bytes()?
            .checked_add(self.receive.owned_bytes.get())?
            .checked_add(fixed)
    }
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
