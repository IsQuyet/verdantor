use std::{
    num::{NonZeroU32, NonZeroUsize},
    time::{Duration, Instant},
};

use crate::{
    ConfigError, audit::AuditRound, cache::CacheExchange, reconciliation::holding_audit_bytes,
};

/// 服务端观察需求的范围政策，半径均以 Chunk 为单位。
///
/// `r/e` 按上限裁小；请求的 `h` 原样保留，超出供给能力时拒绝。
/// 当前生成器接受完整 `SpaceId(u32)` 值域，坐标合法性由 `ChunkKey` 保证。
#[derive(Debug, Clone, Copy)]
pub struct InterestLimits {
    /// 实际批准显示半径的最大值。
    pub max_display_radius: u32,
    /// 实际批准额外保留半径的最大值。
    pub max_retention_extra: u32,
    /// 服务端能够完整供给的最大输入边带。
    pub max_input_halo: u32,
}

const AUDIT_WORK_PER_TICK: usize = 256;
const AUDIT_PAGE_ENTRIES: u32 = 64;
const AUDIT_INTERVAL: Duration = Duration::from_secs(30);

/// 单连接缓存报价的提示条目、工作和绝对等待预算，不包含客户端缓存载荷。
#[derive(Debug, Clone, Copy)]
pub struct CacheLimits {
    /// 完整接纳的提示数量上限，独立于各订阅的实际持有账。
    pub entries_per_connection: NonZeroUsize,
    /// 报价所有者、索引键值、接收页及控制槽的保守逻辑费用。
    ///
    /// 不含树节点指针与分配器开销；这些结构的元素数同时受条目和页长约束。
    pub metadata_bytes_per_connection: NonZeroUsize,
    /// 每 tick 逐连接验证、索引或退休的条目工作步数。
    pub entries_per_tick_per_connection: NonZeroUsize,
    /// 单个未结清分页 credit 的最大条目数。
    pub page_entries: NonZeroU32,
    /// 从收到报价头到完成响应的固定期限，分页与背压均不续期。
    pub max_duration: Duration,
}

impl CacheLimits {
    /// 按候选条目上限推导报价预算，初始工作步数为 256、页长为 64。
    ///
    /// # Errors
    ///
    /// 数量费用溢出或等待预算为零时拒绝配置。
    pub fn for_capacity(entries: NonZeroUsize, max_wait: Duration) -> Result<Self, ConfigError> {
        let page_entries = NonZeroU32::new(64).ok_or(ConfigError)?;
        let bytes = CacheExchange::required_bytes(entries.get(), page_entries.get() as usize)
            .and_then(NonZeroUsize::new)
            .ok_or(ConfigError)?;
        if max_wait.is_zero() {
            return Err(ConfigError);
        }
        Ok(Self {
            entries_per_connection: entries,
            metadata_bytes_per_connection: bytes,
            entries_per_tick_per_connection: NonZeroUsize::new(256).ok_or(ConfigError)?,
            page_entries,
            max_duration: max_wait,
        })
    }

    fn valid(self, connections: usize) -> bool {
        !self.max_duration.is_zero()
            && CacheExchange::required_bytes(
                self.entries_per_connection.get(),
                self.page_entries.get() as usize,
            )
            .is_some_and(|bytes| bytes <= self.metadata_bytes_per_connection.get())
            && self
                .metadata_bytes_per_connection
                .get()
                .checked_mul(connections)
                .is_some()
            && self
                .entries_per_tick_per_connection
                .get()
                .checked_mul(connections)
                .is_some()
    }
}

/// 每连接一个持有账审计的元数据、工作与绝对期限预算。
#[derive(Debug, Clone, Copy)]
pub struct AuditLimits {
    /// 冻结目录、排序输出、候选账、派生工作、单页和控制消息的逻辑费用。
    ///
    /// 不扣除持久根共享，不含树节点指针与分配器开销，条目总数沿用持有账上限。
    pub metadata_bytes_per_connection: NonZeroUsize,
    /// 每 tick 逐连接分配的元数据处理与退役工作步数。
    pub entries_per_tick_per_connection: NonZeroUsize,
    /// 单个未结清分页 credit 的最大条目数。
    pub page_entries: NonZeroU32,
    /// 从开轮起固定的绝对期限，重复、分页和发送背压均不续期。
    pub max_duration: Duration,
    /// 一次结束后到下一次审计的最短间隔。
    pub interval: Duration,
}

impl AuditLimits {
    /// 按实际持有账容量推导初始审计预算，工作步数与页长仍可由宿主调整。
    ///
    /// # Errors
    ///
    /// 容量算术溢出或等待预算无效时返回配置错误。
    pub fn for_capacity(held: NonZeroUsize, max_wait: Duration) -> Result<Self, ConfigError> {
        let metadata = Self::required_bytes(held.get()).ok_or(ConfigError)?;
        if max_wait.is_zero() {
            return Err(ConfigError);
        }
        Ok(Self {
            metadata_bytes_per_connection: NonZeroUsize::new(metadata).ok_or(ConfigError)?,
            entries_per_tick_per_connection: NonZeroUsize::new(AUDIT_WORK_PER_TICK)
                .ok_or(ConfigError)?,
            page_entries: NonZeroU32::new(AUDIT_PAGE_ENTRIES).ok_or(ConfigError)?,
            max_duration: max_wait,
            interval: AUDIT_INTERVAL,
        })
    }

    fn required_bytes(held: usize) -> Option<usize> {
        // 各所有者提供真实布局的保守峰值，阶段之间不扣除共享或释放空间。
        holding_audit_bytes(held)?.checked_add(AuditRound::required_bytes(held)?)
    }

    pub(crate) fn valid(self, held: usize, connections: usize) -> bool {
        !self.max_duration.is_zero()
            && !self.interval.is_zero()
            && Self::required_bytes(held)
                .is_some_and(|bytes| bytes <= self.metadata_bytes_per_connection.get())
            && self
                .metadata_bytes_per_connection
                .get()
                .checked_mul(connections)
                .is_some()
            && self
                .entries_per_tick_per_connection
                .get()
                .checked_mul(connections)
                .is_some()
    }
}

/// 单次宿主运行的连接与交付预算。
#[derive(Debug, Clone, Copy)]
pub struct SessionLimits {
    /// 同时承担责任的连接上限，覆盖排队、服务与退役清理中的连接。
    pub connections: NonZeroUsize,
    /// 每连接尚未取消的订阅生命周期数上限，包含首次请求已拒绝的结果责任。
    pub subscriptions_per_connection: NonZeroUsize,
    /// 观察需求的显示、保留与输入供给政策。
    pub interest: InterestLimits,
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
    pub audit: AuditLimits,
    /// 首次订阅前可选缓存报价的提示、分页和等待预算。
    pub cache: CacheLimits,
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

    /// 校验会话连接、接收、缓存报价与持有账审计预算是否一致且不溢出。
    ///
    /// # Errors
    ///
    /// 任一时长为零、元数据预算不足以覆盖真实布局或以 `now` 为基点发生溢出时返回 `ConfigError`。
    pub fn validate(&self, now: Instant) -> Result<(), ConfigError> {
        let connections = self.connections.get();
        if self.batch_max_age.is_zero()
            || self
                .receive_combined_bytes()
                .and_then(|bytes| bytes.checked_mul(connections))
                .is_none()
            || !self.cache.valid(connections)
            || now.checked_add(self.cache.max_duration).is_none()
            || !self
                .audit
                .valid(self.held_chunks_per_subscription.get(), connections)
            || now.checked_add(self.audit.max_duration).is_none()
            || now.checked_add(self.audit.interval).is_none()
        {
            return Err(ConfigError);
        }
        Ok(())
    }
}
