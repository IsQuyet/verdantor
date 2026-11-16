use std::sync::Arc;

use content::{SurfaceId, TexturePeriod};
use space::ChunkKey;
use voxel::MemoryUsage;
use world_state::SourceManifest;

use super::CubeFace;

/// 同一绘制语义的规范整数格面矩形，不携带自然材料或插值坐标。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubeQuad {
    pub(super) origin: [u8; 3],
    pub(super) face: CubeFace,
    pub(super) size: [u8; 2],
    pub(super) surface: SurfaceId,
    pub(super) period: TexturePeriod,
}
impl CubeQuad {
    /// 相对所属 Chunk 原点的分量最小角点，各坐标位于闭区间 0..=32。
    #[must_use]
    pub const fn origin(&self) -> [u8; 3] {
        self.origin
    }

    /// 朝外面身份，决定法线、纹理方向及绕序。
    #[must_use]
    pub const fn face(&self) -> CubeFace {
        self.face
    }

    /// 尺寸对应的正向 u、v 轴，u × v 指向方块外部。
    ///
    /// 四角依次为 O、O + u·width、O + u·width + v·height、O + v·height。
    /// 三角形索引 [0, 1, 2, 0, 2, 3] 因而具有朝外绕序。
    #[must_use]
    pub fn axes(&self) -> [usize; 2] {
        self.face.axes()
    }

    /// 沿 u、v 轴的正整数格数，各分量位于 1..=32。
    #[must_use]
    pub const fn size(&self) -> [u8; 2] {
        self.size
    }

    /// 由本结果来源中的唯一内容快照解释的逐面表面身份。
    #[must_use]
    pub const fn surface(&self) -> SurfaceId {
        self.surface
    }

    /// 合并前后不变的精确世界格纹理周期，不因矩形大小重置重复次数。
    #[must_use]
    pub const fn period(&self) -> TexturePeriod {
        self.period
    }
}

/// 一个 Chunk 自有方块的不可变贪心矩形及其绑定来源。
#[derive(Debug, Clone)]
pub struct CubeMesh {
    key: ChunkKey,
    quads: Arc<[CubeQuad]>,
    sources: Arc<SourceManifest>,
}
impl CubeMesh {
    pub(super) fn new(key: ChunkKey, quads: Vec<CubeQuad>, sources: SourceManifest) -> Self {
        Self {
            key,
            quads: Arc::from(quads.into_boxed_slice()),
            sources: Arc::new(sources),
        }
    }

    /// 占据格及矩形归属的 Chunk，也是矩形坐标的参考原点。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 每个矩形只覆盖本 Chunk 占据格的可见格面，不跨 Chunk 合并。
    #[must_use]
    pub fn quads(&self) -> &[CubeQuad] {
        &self.quads
    }

    /// 构建绑定的方块列及内容解释，不依赖自然列或液体列。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    /// 单结果可达 Rust 载荷，不跨外部共享扣重，不含内容表和分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let arc_header = 2 * size_of::<usize>();
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: 2 * arc_header
                + size_of_val(self.quads())
                + self.sources.memory_usage().total_bytes(),
        }
    }
}
