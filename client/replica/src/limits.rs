use std::{
    num::{NonZeroU32, NonZeroUsize},
    time::Duration,
};

use crate::ClientError;

/// 每连接至多一轮持有账审计，冻结根和全部元数据在结束前持续占额。
#[derive(Debug, Clone, Copy)]
pub struct ClientAuditLimits {
    /// 包含冻结载荷、H/M 键值、排序元数据、输出、单页和两个无号屏障的保守总费用。
    ///
    /// 按结构实际大小保守计费，不抵扣共享根；树节点指针、分配器及共享内容表不计，
    /// 对应元素规模仍由 `confirmed_chunks` 约束，冻结载荷按 `confirmed_bytes` 上限预留。
    pub metadata_bytes: NonZeroUsize,
    /// 每次客户端更新的投影、排序、页复制与退休条目工作总数。
    pub entries_per_tick: NonZeroUsize,
    /// 单页可响应的最大条目数。
    pub page_entries: NonZeroU32,
    /// 从收到开始请求起的绝对期限，重复消息与背压不续期。
    pub max_duration: Duration,
}

impl ClientAuditLimits {
    /// 根据已有副本容量推导审计初始限额，工作预算初值为 256 项、单页 64 项。
    ///
    /// # Errors
    ///
    /// 冻结根和元数据峰值费用溢出时返回 `AuditCapacity`。
    pub fn for_replica(replica: ReplicaLimits) -> Result<Self, ClientError> {
        let page_entries = NonZeroU32::new(64).ok_or(ClientError::AuditCapacity)?;
        let bytes = Self::required_bytes(
            replica,
            replica.confirmed_chunks.get(),
            page_entries.get() as usize,
        )
        .and_then(NonZeroUsize::new)
        .ok_or(ClientError::AuditCapacity)?;
        Ok(Self {
            metadata_bytes: bytes,
            entries_per_tick: NonZeroUsize::new(256).ok_or(ClientError::AuditCapacity)?,
            page_entries,
            max_duration: replica.max_wait,
        })
    }

    pub(crate) fn required_bytes(
        replica: ReplicaLimits,
        entries: usize,
        page: usize,
    ) -> Option<usize> {
        net::HoldingInventoryBuilder::required_bytes(entries)?
            .checked_add(replica.confirmed_bytes.get())?
            .checked_add(
                crate::directory::ConfirmedDirectory::retained_metadata_bytes(
                    entries,
                    replica.confirmed_chunks.get(),
                )?,
            )?
            .checked_add(page.checked_mul(size_of::<net::HoldingEntry>())?)?
            .checked_add(2 * size_of::<crate::facts::QueuedFact>())?
            .checked_add(size_of::<crate::audit::ClientAudit>())
    }
}

/// 装配与确认数据各自的有界预算，旧视图的外部持有者另行负责其生命周期。
#[derive(Debug, Clone, Copy)]
pub struct ReplicaLimits {
    /// 包括先到数据尚无清单的批次数。
    pub pending_batches: NonZeroUsize,
    /// 每批必要区域数上限，也约束清单前暂存的区域数。
    pub chunks_per_batch: NonZeroUsize,
    /// 所有待装配区域结果数上限。
    pub staged_chunks: NonZeroUsize,
    /// 装配元数据、清单、冻结目标与实际保留载荷（含 Brick 历史）之和。
    ///
    /// 完整更新验证后只保留一份载荷，补丁原始载荷与重建缓存分别计费。
    /// 不跨对象扣除共享编码或历史，不额外分配修复队列。
    ///
    /// 不含共享内容表、目录分配器开销、外部旧视图及外部候选引用。
    pub staged_bytes: NonZeroUsize,
    /// 发布视图和单个候选各自的持有区域数（含缓存）与维护合同区域数上限。
    ///
    /// 同时约束范围交接的退出条目数，丢弃载荷不能使维护合同无界增长。
    /// 未消费的视图变化最多保留同样数量的不同区域键，超限提升为完整重查。
    pub confirmed_chunks: NonZeroUsize,
    /// 发布视图和单个候选各自的全部持有载荷与安装版本凭据计费上限，包含未维护缓存。
    pub confirmed_bytes: NonZeroUsize,
    /// 从本批首个清单或区域到达起的等待预算，重复消息不会续期。
    pub max_wait: Duration,
}

/// 连接收发与需求合并预算，区域装配预算逐完整组计算。
#[derive(Debug, Clone, Copy)]
pub struct ClientLimits {
    /// 本连接唯一审计轮的内存、工作和等待预算。
    pub audit: ClientAuditLimits,
    /// 包括尚待取消完成的组数，控制背压不能使取消目录无界增长。
    pub groups: NonZeroUsize,
    /// 等待可靠控制流接纳的实际客户端事实条目上限。
    pub pending_facts: NonZeroUsize,
    /// 待发事实的固定事实号、内联条目与区域列表总字节上限，不含队列分配器开销。
    pub pending_fact_bytes: NonZeroUsize,
    /// 每次更新最多接收的控制消息数。
    pub receive_control: NonZeroUsize,
    /// 每次更新最多接收的区域结果数。
    pub receive_chunks: NonZeroUsize,
    /// 每次更新最多成功发送的控制消息数。
    pub send_control: NonZeroUsize,
    /// 每组连续失败后允许重新建立完整快照的次数，采用成功后归零。
    pub resync_attempts: NonZeroUsize,
    /// 每组各自的装配与确认预算，总组数另由 groups 约束。
    pub replica: ReplicaLimits,
}
