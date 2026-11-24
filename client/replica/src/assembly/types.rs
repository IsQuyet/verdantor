use net::BatchId;

/// 范围退出后的本地载荷策略，不改变服务端维护合同。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExitPolicy {
    /// 退出时实际丢弃载荷，并随采用事实报告。
    #[default]
    Discard,
    /// 保留为不再维护的缓存，不能作为当前维护视图读取。
    Cache,
}

/// 当前订阅的同步状态，与旧确认视图是否仍可读分别表达。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncState {
    /// 尚未采用本次订阅的首次完整快照。
    AwaitingSnapshot,
    /// 已建立基底，可沿完整事务链前进。
    Following,
    /// 当前生命周期失效，须以新订阅建立完整边界。
    NeedsResync,
}

/// 一条入站消息的处置，不以接收成功表示已采用。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiveOutcome {
    /// 已装配或暂存，等待完整性与采用屏障。
    Staged,
    /// 身份、来源及内容均与仍在装配的结果一致。
    Duplicate,
    /// 旧订阅、已结束批次或失效生命周期，没有修改当前状态。
    Stale,
}

/// 候选在采用屏障中的处置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdoptOutcome {
    /// 完整视图已一次替换。
    Applied(BatchId),
    /// 候选的订阅、基底或所属实例已失效。
    Stale,
}

/// 从装配事实派生的统计，不含外部持有的视图。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplicaStats {
    /// 等待中的批次数，包括数据先到的批次。
    pub pending_batches: usize,
    /// 等待中的区域数。
    pub staged_chunks: usize,
    /// 装配区当前保守计费字节数。
    pub staged_bytes: usize,
    /// 当前发布视图的区域数。
    pub confirmed_chunks: usize,
}
