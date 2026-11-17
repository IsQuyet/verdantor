use std::sync::Arc;

use content::{SurfaceId, TexturePeriod};
use space::ChunkKey;
use voxel::{BlockId, MemoryUsage};
use world_state::SourceManifest;

use crate::{CubeFace, MeshError};

/// 同一表面与纹理周期的轴向外露矩形，坐标使用根 Chunk 局部格单位。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQuad {
    pub(super) origin: [f64; 3],
    pub(super) face: CubeFace,
    pub(super) size: [f64; 2],
    pub(super) surface: SurfaceId,
    pub(super) period: TexturePeriod,
}
impl BlockQuad {
    /// 相对所属 Chunk 原点的分量最小角点，不在 CPU 层乘世界米制尺度。
    #[must_use]
    pub const fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// 正向 u、v 坐标轴，u × v 指向外部。
    ///
    /// 四角依次是 O、O+u·width、O+u·width+v·height、O+v·height。
    #[must_use]
    pub fn axes(&self) -> [usize; 2] {
        self.face.axes()
    }

    /// 沿 u、v 轴的有限正尺寸，单位为格。
    #[must_use]
    pub const fn size(&self) -> [f64; 2] {
        self.size
    }

    /// 世界六面方向，决定法线、绕序与纹理投影。
    #[must_use]
    pub const fn face(&self) -> CubeFace {
        self.face
    }

    /// 由本结果冻结内容解释的表面身份。
    #[must_use]
    pub const fn surface(&self) -> SurfaceId {
        self.surface
    }

    /// 完整保留的精确世界格纹理周期，不因裁剪或矩形尺寸重置。
    #[must_use]
    pub const fn period(&self) -> TexturePeriod {
        self.period
    }

    pub(super) fn validate(&self, block: BlockId) -> Result<(), MeshError> {
        let invalid = MeshError::InvalidBlockGeometry { block };
        if self
            .origin
            .into_iter()
            .any(|value| !value.is_finite() || !(0.0..=32.0).contains(&value))
            || self
                .size
                .into_iter()
                .any(|value| !value.is_finite() || value <= 0.0)
        {
            return Err(invalid);
        }
        for (axis, size) in self.axes().into_iter().zip(self.size) {
            let end = self.origin[axis] + size;
            if !end.is_finite() || end <= self.origin[axis] || end > 32.0 {
                return Err(invalid);
            }
        }
        Ok(())
    }
}

/// 一个 Chunk 所有 Cube、Template 自有面的不可变矩形及来源。
#[derive(Debug, Clone)]
pub struct BlockMesh {
    key: ChunkKey,
    quads: Arc<[BlockQuad]>,
    sources: Arc<SourceManifest>,
}
impl BlockMesh {
    pub(super) fn new(key: ChunkKey, quads: Vec<BlockQuad>, sources: SourceManifest) -> Self {
        Self {
            key,
            quads: Arc::from(quads.into_boxed_slice()),
            sources: Arc::new(sources),
        }
    }

    /// 输出面片的所有者与局部坐标原点。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 仅包含本 Chunk 所有者的外露部分，不生成邻 Chunk 的面。
    #[must_use]
    pub fn quads(&self) -> &[BlockQuad] {
        &self.quads
    }

    /// 构建绑定的方块列及唯一内容解释。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    /// 单结果可达 Rust 载荷，不跨外部共享扣重，不含内容表及分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: 4 * size_of::<usize>()
                + size_of_val(self.quads())
                + self.sources.memory_usage().total_bytes(),
        }
    }

    pub(super) fn required_bytes(sources: &SourceManifest, count: usize) -> Option<usize> {
        count
            .checked_mul(size_of::<BlockQuad>())?
            .checked_add(size_of::<Self>())?
            .checked_add(4 * size_of::<usize>())?
            .checked_add(sources.memory_usage().total_bytes())
    }
}
