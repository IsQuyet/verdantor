//! 单个快照的内存报价与同一时点的共享载荷盘点。

#[cfg(feature = "memory-inventory")]
use std::{marker::PhantomData, sync::Arc};

#[cfg(feature = "memory-inventory")]
use crate::{ChunkData, chunk::Payload};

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

/// 同一盘点中仍被借用的共享载荷身份，可比较与去重。
///
/// 它随载荷借用有效，用于比较活着的分配，不表示区块版本或内容等价。
#[cfg(feature = "memory-inventory")]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PayloadAllocationId<'a> {
    address: usize,
    borrowed: PhantomData<&'a ()>,
}

/// 一组随同一个 Arc 载荷一起存亡的堆字节。
///
/// 例如一个混合 Brick 与其独占的编码缓冲共同计量。字节口径沿用 [`MemoryUsage`]，
/// 包含容器容量与 Arc 计数器，不估计分配器开销。
#[cfg(feature = "memory-inventory")]
#[derive(Clone, Copy)]
pub struct PayloadAllocation<'a> {
    id: PayloadAllocationId<'a>,
    bytes: usize,
}

#[cfg(feature = "memory-inventory")]
impl<'a> PayloadAllocation<'a> {
    pub(crate) fn of<T>(allocation: &'a Arc<T>, bytes: usize) -> Self {
        Self {
            id: PayloadAllocationId {
                address: Arc::as_ptr(allocation).addr(),
                borrowed: PhantomData,
            },
            bytes,
        }
    }

    /// 本组载荷的共享身份。
    #[must_use]
    pub const fn id(self) -> PayloadAllocationId<'a> {
        self.id
    }

    /// 本组载荷及其独占缓冲的堆字节数。
    #[must_use]
    pub const fn bytes(self) -> usize {
        self.bytes
    }
}

#[cfg(feature = "memory-inventory")]
impl ChunkData {
    /// 从区块向下访问列目录与 Brick 的共享堆载荷；均匀区块没有堆载荷。
    ///
    /// 来访者返回 `false` 时跳过该载荷的子项，适合对已访问的共享对象剪枝。
    /// 重复的身份仍可能经不同路径到达，由调用方在同一盘点内去重。
    pub fn visit_payload_allocations<'a>(
        &'a self,
        mut visit: impl FnMut(PayloadAllocation<'a>) -> bool,
    ) {
        if let Payload::Mixed(chunk) = &self.payload
            && visit(PayloadAllocation::of(chunk, Self::MIXED_OWNER_BYTES))
        {
            chunk.natural.visit_payload_allocations(&mut visit);
            chunk.block.visit_payload_allocations(&mut visit);
            chunk.liquid.visit_payload_allocations(&mut visit);
        }
    }
}

#[cfg(all(test, feature = "memory-inventory"))]
mod tests {
    use std::collections::HashMap;

    use crate::{ChunkIndex, NaturalId, NaturalSample, VoxelSample};

    use super::*;

    fn mixed() -> ChunkData {
        let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
        let outside = NaturalSample::new(NaturalId(0), 144).unwrap();
        editor.set_natural(ChunkIndex::new(0).unwrap(), outside);
        editor.set_natural(ChunkIndex::new(32767).unwrap(), outside);
        editor.finish()
    }

    fn inventory(data: &ChunkData) -> HashMap<PayloadAllocationId<'_>, usize> {
        let mut allocations = HashMap::new();
        data.visit_payload_allocations(|item| {
            allocations.insert(item.id(), item.bytes()).is_none()
        });
        allocations
    }

    // 相同句柄只计一次；逻辑值相同的独立编码仍是不同分配。
    #[test]
    fn allocation_identity_distinguishes_clones_from_independent_equal_payloads() {
        let old = mixed();
        let shared = old.clone();
        let independent = mixed();
        let originals = inventory(&old);
        assert_eq!(
            originals.values().sum::<usize>(),
            old.memory_usage().heap_bytes
        );
        assert!(originals == inventory(&shared));
        assert!(
            inventory(&independent)
                .keys()
                .all(|id| !originals.contains_key(id))
        );
        let mut visited = 0;
        old.visit_payload_allocations(|_| {
            visited += 1;
            false
        });
        assert_eq!(visited, 1);
        assert!(inventory(&ChunkData::uniform(VoxelSample::AIR)).is_empty());
    }

    // 单个 Brick 编辑会新建区块和变动列目录，未改 Brick 与其余列继续共享。
    #[test]
    fn one_brick_edit_only_replaces_the_changed_allocation_path() {
        let old = mixed();
        let mut editor = old.edit();
        editor.set_natural(
            ChunkIndex::new(0).unwrap(),
            NaturalSample::new(NaturalId(0), 145).unwrap(),
        );
        let new = editor.finish();
        let originals = inventory(&old);
        let updated = inventory(&new);
        assert_eq!(originals.len(), 6);
        assert_eq!(updated.len(), 6);
        assert_eq!(
            updated.values().sum::<usize>(),
            new.memory_usage().heap_bytes
        );
        assert_eq!(
            originals
                .keys()
                .filter(|id| updated.contains_key(id))
                .count(),
            3
        );
    }
}
