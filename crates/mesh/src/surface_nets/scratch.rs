use space::CHUNK_LEVEL;
use voxel::{MemoryUsage, NaturalSample};

use crate::{ChunkNeighborhood, MeshError, NATURAL_HALO};

pub(super) const CHUNK: u8 = 1 << CHUNK_LEVEL;
pub(super) const SAMPLE_EDGE: usize = (1 << CHUNK_LEVEL) + 2 * NATURAL_HALO as usize;
pub(super) const CELL_EDGE: usize = (1 << CHUNK_LEVEL) + 1;

/// 单个 Surface Nets 任务的可复用私有缓冲，不含输出网格或可变世界引用。
#[derive(Debug, Default)]
pub struct SurfaceScratch {
    pub(super) samples: Vec<NaturalSample>,
    pub(super) vertices: Vec<Option<u32>>,
}
impl SurfaceScratch {
    pub(super) fn prepare(&mut self, neighborhood: &ChunkNeighborhood) -> Result<(), MeshError> {
        self.samples.clear();
        self.samples.reserve(SAMPLE_EDGE.pow(3));
        let min = -i32::from(NATURAL_HALO);
        let max = i32::from(CHUNK) + i32::from(NATURAL_HALO);
        for z in min..max {
            for y in min..max {
                for x in min..max {
                    self.samples.push(neighborhood.natural([x, y, z])?.sample);
                }
            }
        }
        self.vertices.resize(CELL_EDGE.pow(3), None);
        self.vertices.fill(None);
        Ok(())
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
