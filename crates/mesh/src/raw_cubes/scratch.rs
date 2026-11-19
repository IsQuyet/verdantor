use voxel::{ChunkIndex, MemoryUsage, NaturalId};

use super::RawNeighborhood;

/// 单个原始格盒任务复用的根块材料解码缓冲，不持有输出或可变世界引用。
#[derive(Debug, Default)]
pub struct RawScratch {
    materials: Vec<NaturalId>,
}

impl RawScratch {
    pub(super) fn prepare(&mut self, input: &RawNeighborhood) {
        input.decode_root(&mut self.materials);
    }

    pub(super) fn material(&self, index: ChunkIndex) -> NaturalId {
        self.materials[index.linear()]
    }

    /// 缓冲自身的 Rust 容量，不含区域输入、输出及分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.materials.capacity() * size_of::<NaturalId>(),
        }
    }
}
