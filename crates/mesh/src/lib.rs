//! 纯 CPU 几何构建，输入绑定不可变区域事实，不读取 ECS、当前相机或全局内容表。

mod error;
mod neighborhood;

pub use error::MeshError;
pub use neighborhood::{ChunkNeighborhood, NATURAL_HALO};
