//! 单个快照可达的内存计量。

/// 单个快照可达的内存统计，不跨快照去重。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryUsage {
    /// 句柄自身占用的字节数。
    pub inline_bytes: usize,
    /// 可达对象、容器容量与 Arc 计数器的字节数。
    ///
    /// 共享对象在本快照内只计一次，不含分配器元数据与对齐取整。
    pub heap_bytes: usize,
}

impl MemoryUsage {
    /// 句柄与可达堆数据的总字节数。
    #[must_use]
    pub const fn total_bytes(self) -> usize {
        self.inline_bytes + self.heap_bytes
    }
}
