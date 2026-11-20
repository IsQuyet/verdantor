/// 审计停止的明确原因，停止不会回滚已经完整提交的持有账。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditStop {
    /// 目标订阅被调用方取消。
    Cancelled,
    /// 目标订阅需要重新建立同步边界。
    Recovering,
    /// 本轮元数据或分页预算不足。
    Capacity,
    /// 本轮绝对等待期限已到。
    TimedOut,
    /// 当前已采用边界与请求不符。
    BoundaryChanged,
}

/// 持有账审计的最终结果，确认维护合同和世界切点保持原值。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditOutcome {
    /// 两端完整持有账摘要一致。
    Matched,
    /// 完整清单校验通过，服务端已原子替换持有账。
    Reconciled,
    /// 提交替换前停止，本轮保留原持有账。
    Aborted(AuditStop),
}

/// 客户端结束屏障的意图，屏障之后才允许新的目标组事实。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuditEnd {
    /// 已收到服务端最终结果并确认结束。
    Finished,
    /// 客户端请求有序停止，已提交的结果仍由服务端保留。
    Stopped(AuditStop),
}
