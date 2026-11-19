use std::num::NonZeroUsize;

/// 单条传输队列的条目与保守可达载荷预算。
#[derive(Debug, Clone, Copy)]
pub struct QueueLimits {
    /// 排队消息数上限。
    pub messages: NonZeroUsize,
    /// 所有排队消息计费字节之和，不跨消息扣除共享。
    ///
    /// 包含消息及其区域载荷、清单列表，不含共享内容表、通道元数据和分配器开销。
    pub bytes: NonZeroUsize,
}

/// 三条独立队列，区域慢消费不占用控制队列的预算。
#[derive(Debug, Clone, Copy)]
pub struct LocalLimits {
    /// 客户端至服务端控制队列。
    pub requests: QueueLimits,
    /// 服务端至客户端控制队列。
    pub control: QueueLimits,
    /// 服务端至客户端区域结果队列。
    pub chunks: QueueLimits,
}
