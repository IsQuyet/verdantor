use std::{
    num::{NonZeroU32, NonZeroUsize},
    time::Duration,
};

use crate::{
    StartError, audit::AuditRound, cache::CacheExchange, reconciliation::holding_audit_bytes,
};

/// 服务端观察需求的范围政策，半径均以 Chunk 为单位。
///
/// `r/e` 按上限裁小；请求的 `h` 原样保留，超出供给能力时拒绝。
/// 当前生成器接受完整 `SpaceId(u32)` 值域，坐标合法性由 `ChunkKey` 保证。
#[derive(Debug, Clone, Copy)]
pub struct HostInterestLimits {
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
pub struct HostCacheLimits {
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

impl HostCacheLimits {
    /// 按候选条目上限推导报价预算，初始工作步数为 256、页长为 64。
    ///
    /// # Errors
    ///
    /// 数量费用溢出或等待预算为零时拒绝配置。
    pub fn for_capacity(entries: NonZeroUsize, max_wait: Duration) -> Result<Self, StartError> {
        let page_entries = NonZeroU32::new(64).ok_or(StartError::InvalidConfiguration)?;
        let bytes = CacheExchange::required_bytes(entries.get(), page_entries.get() as usize)
            .and_then(NonZeroUsize::new)
            .ok_or(StartError::InvalidConfiguration)?;
        if max_wait.is_zero() {
            return Err(StartError::InvalidConfiguration);
        }
        Ok(Self {
            entries_per_connection: entries,
            metadata_bytes_per_connection: bytes,
            entries_per_tick_per_connection: NonZeroUsize::new(256)
                .ok_or(StartError::InvalidConfiguration)?,
            page_entries,
            max_duration: max_wait,
        })
    }

    pub(crate) fn valid(self, connections: usize) -> bool {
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
pub struct HostAuditLimits {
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

impl HostAuditLimits {
    /// 按实际持有账容量推导初始审计预算，工作步数与页长仍可由宿主调整。
    ///
    /// # Errors
    ///
    /// 容量算术溢出或等待预算无效时返回配置错误。
    pub fn for_capacity(held: NonZeroUsize, max_wait: Duration) -> Result<Self, StartError> {
        let metadata = Self::required_bytes(held.get()).ok_or(StartError::InvalidConfiguration)?;
        if max_wait.is_zero() {
            return Err(StartError::InvalidConfiguration);
        }
        Ok(Self {
            metadata_bytes_per_connection: NonZeroUsize::new(metadata)
                .ok_or(StartError::InvalidConfiguration)?,
            entries_per_tick_per_connection: NonZeroUsize::new(AUDIT_WORK_PER_TICK)
                .ok_or(StartError::InvalidConfiguration)?,
            page_entries: NonZeroU32::new(AUDIT_PAGE_ENTRIES)
                .ok_or(StartError::InvalidConfiguration)?,
            max_duration: max_wait,
            interval: AUDIT_INTERVAL,
        })
    }

    pub(crate) fn required_bytes(held: usize) -> Option<usize> {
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
