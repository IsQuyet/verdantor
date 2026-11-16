use mesh::{NaturalMesh, NaturalMethod, RawNaturalMesh};
use space::ChunkKey;
use voxel::MemoryUsage;
use world_state::SourceManifest;

/// 自然列的显示表示，不把原始格盒当作自然场的曲面提取算法。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NaturalView {
    /// 按格心标量重建自然曲面。
    Surface(NaturalMethod),
    /// 直接显示非空自然材料的原始格盒，不合并格边界。
    RawCubes,
}
impl Default for NaturalView {
    fn default() -> Self {
        Self::Surface(NaturalMethod::default())
    }
}

/// 已构建的自然显示载荷，各表示保留自己的真实顶点与材料语义。
#[derive(Debug, Clone)]
pub enum DisplayMesh {
    /// 顶点绑定产生它的插值单元及八角材料采样。
    Surface(NaturalMesh),
    /// 整数格盒顶点直接绑定占据格的自然材料编号。
    RawCubes(RawNaturalMesh),
}
impl DisplayMesh {
    /// 产生本结果的实际显示表示。
    #[must_use]
    pub const fn mode(&self) -> NaturalView {
        match self {
            Self::Surface(mesh) => NaturalView::Surface(mesh.method()),
            Self::RawCubes(_) => NaturalView::RawCubes,
        }
    }

    /// 输出几何的精确世界归属，顶点仍相对此 Chunk 原点。
    #[must_use]
    pub fn key(&self) -> ChunkKey {
        match self {
            Self::Surface(mesh) => mesh.geometry().key(),
            Self::RawCubes(mesh) => mesh.geometry().key(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::Surface(mesh) => mesh.geometry().indices().is_empty(),
            Self::RawCubes(mesh) => mesh.geometry().indices().is_empty(),
        }
    }

    /// 实际绑定的不可变输入与解释上下文，不因显示表示而伪造世界变化。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        match self {
            Self::Surface(mesh) => mesh.sources(),
            Self::RawCubes(mesh) => mesh.sources(),
        }
    }

    /// 自然曲面的真实载荷，原始格盒不会伪装成带插值单元的结果。
    #[must_use]
    pub const fn surface(&self) -> Option<&NaturalMesh> {
        match self {
            Self::Surface(mesh) => Some(mesh),
            Self::RawCubes(_) => None,
        }
    }

    /// 原始格盒的真实载荷，不生成虚构的八角材料输入。
    #[must_use]
    pub const fn raw_cubes(&self) -> Option<&RawNaturalMesh> {
        match self {
            Self::RawCubes(mesh) => Some(mesh),
            Self::Surface(_) => None,
        }
    }

    /// 单结果可达 Rust 载荷，不跨外部共享扣重，不包含共享内容表和分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let inner = match self {
            Self::Surface(mesh) => mesh.memory_usage(),
            Self::RawCubes(mesh) => mesh.memory_usage(),
        };
        Self::payload_usage(inner)
    }

    pub(crate) fn payload_usage(inner: MemoryUsage) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: inner.heap_bytes,
        }
    }
}
