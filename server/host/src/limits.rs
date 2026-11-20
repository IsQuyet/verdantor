use std::{
    num::{NonZeroU32, NonZeroUsize},
    time::Duration,
};

use crate::{StartError, audit::AuditRound, reconciliation::holding_audit_bytes};

const AUDIT_WORK_PER_TICK: usize = 256;
const AUDIT_PAGE_ENTRIES: u32 = 64;
const AUDIT_INTERVAL: Duration = Duration::from_secs(30);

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
