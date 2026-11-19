use voxel::MemoryUsage;

use crate::natural_field::NaturalField;

/// 单个 Marching Cubes 任务的私有缓冲，采样与法线规则和 Surface Nets 共用。
#[derive(Debug, Default)]
pub struct MarchingScratch {
    pub(super) field: NaturalField,
    pub(super) triangles: Vec<[u8; 3]>,
}

impl MarchingScratch {
    /// 缓冲自身的 Rust 容量，不包含输入快照、输出或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.field.memory_usage().heap_bytes
                + self.triangles.capacity() * size_of::<[u8; 3]>(),
        }
    }
}
