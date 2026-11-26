use std::{num::NonZeroUsize, time::Duration};

use replication::{AuditLimits, CacheLimits};

use crate::StartError;

/// 过渡期兼容构造入口，待下游直接迁移到 `replication::CacheLimits` 后移除。
#[derive(Debug, Clone, Copy)]
pub struct HostCacheLimits;

impl HostCacheLimits {
    /// 按候选条目上限推导缓存报价预算，并将配置错误映射为 `StartError`。
    ///
    /// # Errors
    ///
    /// 数量费用溢出或等待预算为零时返回 `StartError::InvalidConfiguration`。
    pub fn for_capacity(
        entries: NonZeroUsize,
        max_wait: Duration,
    ) -> Result<CacheLimits, StartError> {
        CacheLimits::for_capacity(entries, max_wait).map_err(Into::into)
    }
}

/// 过渡期兼容构造入口，待下游直接迁移到 `replication::AuditLimits` 后移除。
#[derive(Debug, Clone, Copy)]
pub struct HostAuditLimits;

impl HostAuditLimits {
    /// 按实际持有账容量推导审计预算，并将配置错误映射为 `StartError`。
    ///
    /// # Errors
    ///
    /// 容量算术溢出或等待预算无效时返回 `StartError::InvalidConfiguration`。
    pub fn for_capacity(held: NonZeroUsize, max_wait: Duration) -> Result<AuditLimits, StartError> {
        AuditLimits::for_capacity(held, max_wait).map_err(Into::into)
    }
}
