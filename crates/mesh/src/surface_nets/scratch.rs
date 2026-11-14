use space::CHUNK_LEVEL;
use voxel::{MemoryUsage, NaturalSample};

use crate::{ChunkNeighborhood, MeshError};

pub(super) use crate::neighborhood::NATURAL_SAMPLE_EDGE as SAMPLE_EDGE;
pub(super) const CHUNK: u8 = 1 << CHUNK_LEVEL;
pub(super) const CELL_EDGE: usize = (1 << CHUNK_LEVEL) + 1;

/// 单个 Surface Nets 任务的可复用私有缓冲，不含输出网格或可变世界引用。
#[derive(Debug, Default)]
pub struct SurfaceScratch {
    pub(super) samples: Vec<NaturalSample>,
    pub(super) vertices: Vec<Option<u32>>,
}
impl SurfaceScratch {
    pub(super) fn prepare(&mut self, neighborhood: &ChunkNeighborhood) -> Result<bool, MeshError> {
        let may_cross = neighborhood.decode_natural(&mut self.samples)?;
        if may_cross {
            self.vertices.resize(CELL_EDGE.pow(3), None);
            self.vertices.fill(None);
        }
        Ok(may_cross)
    }

    /// 缓冲自身的 Rust 容量，不包含区域输入、输出或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.samples.capacity() * size_of::<NaturalSample>()
                + self.vertices.capacity() * size_of::<Option<u32>>(),
        }
    }
}

pub(super) const fn linear([x, y, z]: [usize; 3], edge: usize) -> usize {
    x + edge * (y + edge * z)
}
