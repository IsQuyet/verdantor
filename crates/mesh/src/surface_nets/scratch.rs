use space::CHUNK_EDGE_USIZE;
use voxel::MemoryUsage;
use world_state::SourceManifest;

use crate::{ChunkNeighborhood, MeshError, natural_field::NaturalField};

pub(super) use crate::natural_field::linear;
pub(super) use space::CHUNK_EDGE_U8 as CHUNK;
pub(super) const CELL_EDGE: usize = CHUNK_EDGE_USIZE + 1;

/// 单个 Surface Nets 任务的可复用私有缓冲，不含输出网格或可变世界引用。
#[derive(Debug, Default)]
pub struct SurfaceScratch {
    pub(super) field: NaturalField,
    pub(super) vertices: Vec<Option<u32>>,
}

impl SurfaceScratch {
    pub(super) fn prepare(
        &mut self,
        neighborhood: &ChunkNeighborhood,
        sources: &mut SourceManifest,
    ) -> Result<bool, MeshError> {
        let may_cross = self.field.prepare(neighborhood, sources)?;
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
            heap_bytes: self.field.memory_usage().heap_bytes
                + self.vertices.capacity() * size_of::<Option<u32>>(),
        }
    }
}
