use std::num::NonZeroUsize;

/// 单连接接收对象与解码构造暂态的统一字节额度。
///
/// `owned_bytes` (E) 限制交给目标所有者的 Rust 对象留存费用；
/// `construction_extra_bytes` (D) 限制构造期间额外存在的解码暂态。后端须在构造拥有对象前
/// 证明其 Rust 留存费用不超过 E，并将控制与区域通道的持久解码暂态合计约束在 D 内，
/// 包括跨非阻塞 `Empty` 保留的部分帧。线上长度可用于提前拒绝，不能替代 Rust 对象费用。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceiveLimits {
    /// 单个交付对象可占用的 Rust 留存费用 E。
    pub owned_bytes: NonZeroUsize,
    /// 两条接收通道合计可持有的构造或解码暂态 D。
    pub construction_extra_bytes: usize,
}

impl ReceiveLimits {
    /// 计算单连接 E+D 上界；额度溢出时返回 `None`。
    #[must_use]
    pub const fn checked_max_bytes(self) -> Option<usize> {
        self.owned_bytes
            .get()
            .checked_add(self.construction_extra_bytes)
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    // 接收额度只有 E+D 可表示时才构成有效单连接上界。
    #[test]
    fn receive_limit_upper_bound_uses_checked_addition() {
        let representable = ReceiveLimits {
            owned_bytes: NonZeroUsize::new(4).unwrap(),
            construction_extra_bytes: usize::MAX - 4,
        };
        assert_eq!(representable.checked_max_bytes(), Some(usize::MAX));

        let overflow = ReceiveLimits {
            owned_bytes: NonZeroUsize::new(4).unwrap(),
            construction_extra_bytes: usize::MAX - 3,
        };
        assert_eq!(overflow.checked_max_bytes(), None);
    }
}
