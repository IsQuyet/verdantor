use voxel::{ChunkIndex, MemoryUsage, NaturalId};

use super::RawNeighborhood;
use crate::MeshError;
use world_state::SourceReadSession;

/// 单个原始格盒任务复用的根块材料解码缓冲，不持有输出或可变世界引用。
#[derive(Debug, Default)]
pub struct RawScratch {
    materials: Vec<NaturalId>,
}

impl RawScratch {
    pub(super) fn prepare<'input>(
        &mut self,
        input: &'input RawNeighborhood,
        sources: &mut SourceReadSession<'_, 'input>,
    ) -> Result<(), MeshError> {
        input.decode_root(&mut self.materials, sources)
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
