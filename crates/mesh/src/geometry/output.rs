//! 自然曲面的不可变输出、来源绑定与可达载荷计费。

use std::sync::Arc;

use space::ChunkKey;
use voxel::MemoryUsage;
use world_state::SourceManifest;

/// 实际执行的自然曲面提取方法，不以输入版本代替构建方式身份。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NaturalMethod {
    /// 跨面单元的边交点质心，连接由规范采样边决定。
    #[default]
    SurfaceNets,
    /// 跨阈值采样边定位，采用 MC33 的面与内部拓扑判定。
    MarchingCubes,
}

/// 一个规范单元产生的 Chunk 本地顶点，单位是 L0 格。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NaturalVertex {
    shape: SurfaceVertex,
    sample: SurfaceSample,
}

/// 发布后使用的精确局部形状。梯度奇点保留缺少唯一法线的状态。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceVertex {
    position: [f64; 3],
    normal: Option<[f64; 3]>,
}

impl SurfaceVertex {
    /// 相对归属 Chunk 原点的精确位置，单位是 L0 格。
    #[must_use]
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// 朝自然外部的单位梯度方向，奇点没有唯一方向时为 None。
    #[must_use]
    pub const fn normal(&self) -> Option<[f64; 3]> {
        self.normal
    }
}

/// 顶点原有的材料采样位置，保留边带规范小数，独立于精确裁剪位置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceSample {
    cell: [i32; 3],
    fraction: [f64; 3],
}

impl SurfaceSample {
    /// 局部插值单元最小采样索引。
    #[must_use]
    pub const fn cell(&self) -> [i32; 3] {
        self.cell
    }

    /// 单元内的精确小数坐标。
    #[must_use]
    pub const fn fraction(&self) -> [f64; 3] {
        self.fraction
    }
}

impl NaturalVertex {
    pub(crate) fn from_cell(cell: [i32; 3], fraction: [f64; 3], normal: Option<[f64; 3]>) -> Self {
        let position = std::array::from_fn(|axis| f64::from(cell[axis]) + 0.5 + fraction[axis]);
        Self::from_parts(position, fraction, normal, cell)
    }

    /// 调用方提供已由本 Chunk 实际三角形裁出的有限位置，不把盒交线重新量化为小数坐标。
    #[expect(
        clippy::cast_possible_truncation,
        reason = "位置来自固定自然边带内的三角形，单元索引有界且 floor 后为整数"
    )]
    pub(crate) fn from_position(position: [f64; 3], normal: Option<[f64; 3]>) -> Self {
        let cell = position.map(|value| (value - 0.5).floor() as i32);
        let fraction = std::array::from_fn(|axis| position[axis] - (f64::from(cell[axis]) + 0.5));
        Self::from_parts(position, fraction, normal, cell)
    }

    fn from_parts(
        position: [f64; 3],
        fraction: [f64; 3],
        normal: Option<[f64; 3]>,
        cell: [i32; 3],
    ) -> Self {
        Self {
            shape: SurfaceVertex { position, normal },
            sample: SurfaceSample { cell, fraction },
        }
    }

    /// 相对归属 Chunk 原点的位置，可因边带复算而超出该 Chunk 的格盒。
    #[must_use]
    pub const fn position(&self) -> [f64; 3] {
        self.shape.position()
    }

    /// 在所属单元内的坐标，保留共享边带复算的规范小数，不先加 Chunk 原点。
    #[must_use]
    pub const fn fraction(&self) -> [f64; 3] {
        self.sample.fraction()
    }

    /// 朝自然外部的单位梯度方向，奇点没有唯一方向时为 None，不伪造默认法线。
    #[must_use]
    pub const fn normal(&self) -> Option<[f64; 3]> {
        self.shape.normal()
    }

    /// 产生该顶点的局部插值单元最小采样索引，不是体素格位置。
    #[must_use]
    pub const fn cell(&self) -> [i32; 3] {
        self.sample.cell()
    }

    pub(super) const fn split(self) -> (SurfaceVertex, SurfaceSample) {
        (self.shape, self.sample)
    }

    fn join(shape: SurfaceVertex, sample: SurfaceSample) -> Self {
        Self { shape, sample }
    }
}

/// 实际三角形在 Chunk 本地坐标中的闭包围盒。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalBounds {
    min: [f64; 3],
    max: [f64; 3],
}

impl LocalBounds {
    pub(crate) fn from_positions(positions: impl IntoIterator<Item = [f64; 3]>) -> Option<Self> {
        let mut positions = positions.into_iter();
        let mut min = positions.next()?;
        let mut max = min;
        for position in positions {
            for axis in 0..3 {
                min[axis] = min[axis].min(position[axis]);
                max[axis] = max[axis].max(position[axis]);
            }
        }
        Some(Self { min, max })
    }

    /// 每轴最小位置。
    #[must_use]
    pub const fn min(self) -> [f64; 3] {
        self.min
    }

    /// 每轴最大位置。
    #[must_use]
    pub const fn max(self) -> [f64; 3] {
        self.max
    }
}

/// 可共享的自然形状载荷，不随内容编号映射或相机参考系重建。
#[derive(Debug)]
pub struct SurfaceGeometry {
    key: ChunkKey,
    vertices: Box<[SurfaceVertex]>,
    indices: Box<[u32]>,
    bounds: Option<LocalBounds>,
}

impl SurfaceGeometry {
    /// 顶点所使用的 Chunk 本地参考原点。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 本地顶点，索引缓冲只引用这里的合法元素。
    #[must_use]
    pub fn vertices(&self) -> &[SurfaceVertex] {
        &self.vertices
    }

    /// 每三个索引构成一个从自然内部朝外部看为逆时针的三角形。
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// 没有非零面积三角形时为 None，不以零大小包围盒冒充几何。
    #[must_use]
    pub const fn bounds(&self) -> Option<LocalBounds> {
        self.bounds
    }
}

/// 单个自然曲面结果的可达 Rust 载荷分项，所有字段均以字节计。
///
/// 分项互不重叠，合计与对应曲面结果的内存费用一致。共享载荷按本结果完整计入，
/// 不跨外部共享扣重，不包含共享内容表、分配器元数据、RSS 或物理 GPU 占用。
/// 本值按需计算，不存入网格。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NaturalMeshMemoryBreakdown {
    /// 曲面结果句柄本身的大小。
    pub inline_bytes: usize,
    /// 精确形状顶点数组，以及仅在构建结果中存在的采样数组。
    pub vertices_bytes: usize,
    /// 三角形索引数组。
    pub indices_bytes: usize,
    /// 来源清单自身及其容器容量，不含清单外部的共享内容表。
    pub sources_bytes: usize,
    /// 形状结构和两个 Arc 的计数器，不含上述数组与来源清单。
    pub structure_bytes: usize,
}

impl NaturalMeshMemoryBreakdown {
    /// 按原口径恢复句柄与堆载荷计费，单位为字节。
    #[must_use]
    pub const fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: self.inline_bytes,
            heap_bytes: self.vertices_bytes
                + self.indices_bytes
                + self.sources_bytes
                + self.structure_bytes,
        }
    }
}

/// 发布后的不可变精确曲面与构建来源，独立于材质采样坐标的寿命。
#[derive(Debug, Clone)]
pub struct SurfaceMesh {
    method: NaturalMethod,
    geometry: Arc<SurfaceGeometry>,
    sources: Arc<SourceManifest>,
}

impl SurfaceMesh {
    fn from_parts(
        key: ChunkKey,
        method: NaturalMethod,
        vertices: Vec<SurfaceVertex>,
        indices: Vec<u32>,
        sources: SourceManifest,
    ) -> Self {
        let bounds = LocalBounds::from_positions(vertices.iter().map(SurfaceVertex::position));
        Self {
            method,
            geometry: Arc::new(SurfaceGeometry {
                key,
                vertices: vertices.into_boxed_slice(),
                indices: indices.into_boxed_slice(),
                bounds,
            }),
            sources: Arc::new(sources),
        }
    }

    /// 产生本结果的提取方式。
    #[must_use]
    pub const fn method(&self) -> NaturalMethod {
        self.method
    }

    /// Chunk 本地形状及其归属身份，换锚点不改变这份载荷。
    #[must_use]
    pub const fn geometry(&self) -> &Arc<SurfaceGeometry> {
        &self.geometry
    }

    /// 构建时绑定的区域列与不可变内容解释上下文。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    pub(crate) fn with_sources(&self, sources: SourceManifest) -> Self {
        Self {
            method: self.method,
            geometry: Arc::clone(&self.geometry),
            sources: Arc::new(sources),
        }
    }

    fn fixed_memory_breakdown(sources: &SourceManifest) -> NaturalMeshMemoryBreakdown {
        NaturalMeshMemoryBreakdown {
            inline_bytes: size_of::<Self>(),
            vertices_bytes: 0,
            indices_bytes: 0,
            sources_bytes: sources.memory_usage().total_bytes(),
            structure_bytes: 2 * (2 * size_of::<usize>()) + size_of::<SurfaceGeometry>(),
        }
    }

    /// 按字节拆分本结果的可达载荷，不跨外部共享扣重，不创建载荷副本。
    #[must_use]
    pub fn memory_breakdown(&self) -> NaturalMeshMemoryBreakdown {
        NaturalMeshMemoryBreakdown {
            vertices_bytes: size_of_val(self.geometry.vertices()),
            indices_bytes: size_of_val(self.geometry.indices()),
            ..Self::fixed_memory_breakdown(&self.sources)
        }
    }

    /// 单结果可达 Rust 载荷，不跨外部共享扣重，不含共享内容表或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        self.memory_breakdown().memory_usage()
    }
}

#[derive(Debug)]
struct SurfaceSampling {
    coordinates: Box<[SurfaceSample]>,
}

/// 一次自然曲面构建的精确形状、来源与逐顶点采样位置。
#[derive(Debug, Clone)]
pub struct NaturalMesh {
    surface: SurfaceMesh,
    sampling: Arc<SurfaceSampling>,
}

impl NaturalMesh {
    pub(super) fn from_parts(
        key: ChunkKey,
        method: NaturalMethod,
        vertices: Vec<SurfaceVertex>,
        samples: Vec<SurfaceSample>,
        indices: Vec<u32>,
        sources: SourceManifest,
    ) -> Self {
        debug_assert_eq!(vertices.len(), samples.len());
        Self {
            surface: SurfaceMesh::from_parts(key, method, vertices, indices, sources),
            sampling: Arc::new(SurfaceSampling {
                coordinates: samples.into_boxed_slice(),
            }),
        }
    }

    /// 产生本结果的提取方式。
    #[must_use]
    pub const fn method(&self) -> NaturalMethod {
        self.surface.method()
    }

    /// 精确形状和索引。采样坐标另按相同顶点顺序保存。
    #[must_use]
    pub const fn geometry(&self) -> &Arc<SurfaceGeometry> {
        self.surface.geometry()
    }

    /// 构建时绑定的实际读取来源。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        self.surface.sources()
    }

    /// 和几何顶点逐一对应的材料采样坐标。
    #[must_use]
    pub fn samples(&self) -> &[SurfaceSample] {
        &self.sampling.coordinates
    }

    /// 按索引顺序读取带采样位置的完整自然顶点，不构造额外数组。
    #[must_use]
    pub fn vertices(
        &self,
    ) -> impl ExactSizeIterator<Item = NaturalVertex> + DoubleEndedIterator + '_ {
        self.geometry()
            .vertices()
            .iter()
            .copied()
            .zip(self.samples().iter().copied())
            .map(|(vertex, sample)| NaturalVertex::join(vertex, sample))
    }

    pub(crate) fn vertex(&self, index: usize) -> NaturalVertex {
        NaturalVertex::join(self.geometry().vertices()[index], self.samples()[index])
    }

    /// 消费构建结果，仅移交精确几何和来源，不复制顶点或索引。
    #[must_use]
    pub fn into_surface(self) -> SurfaceMesh {
        self.surface
    }

    pub(crate) fn with_sources(&self, sources: SourceManifest) -> Self {
        Self {
            surface: self.surface.with_sources(sources),
            sampling: Arc::clone(&self.sampling),
        }
    }

    fn fixed_memory_breakdown(sources: &SourceManifest) -> NaturalMeshMemoryBreakdown {
        let surface = SurfaceMesh::fixed_memory_breakdown(sources);
        NaturalMeshMemoryBreakdown {
            inline_bytes: size_of::<Self>(),
            structure_bytes: surface.structure_bytes
                + size_of::<SurfaceSampling>()
                + 2 * size_of::<usize>(),
            ..surface
        }
    }

    pub(crate) fn fixed_bytes(sources: &SourceManifest) -> usize {
        Self::fixed_memory_breakdown(sources)
            .memory_usage()
            .total_bytes()
    }

    /// 几何和仍活跃的构建采样均计入可达载荷。
    #[must_use]
    pub fn memory_breakdown(&self) -> NaturalMeshMemoryBreakdown {
        NaturalMeshMemoryBreakdown {
            vertices_bytes: size_of_val(self.geometry().vertices()) + size_of_val(self.samples()),
            indices_bytes: size_of_val(self.geometry().indices()),
            ..Self::fixed_memory_breakdown(self.sources())
        }
    }

    /// 可达 Rust 载荷，不跨外部共享扣重或估计分配器成本。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        self.memory_breakdown().memory_usage()
    }
}

#[cfg(test)]
mod tests {
    use super::{NaturalVertex, SurfaceVertex};

    // 形状与采样拆合保留全部 f64 位值和无有效方向的状态。
    #[test]
    fn splitting_a_vertex_preserves_exact_shape_and_sample() {
        assert_eq!(size_of::<SurfaceVertex>(), 56);
        let cell = [-1, 31, 0];
        let fraction = [f64::EPSILON, 0.7, 1.0];
        let position = std::array::from_fn(|axis| f64::from(cell[axis]) + 0.5 + fraction[axis]);
        let normal = Some([-0.0, 1.0, f64::EPSILON]);
        let bits = |vector: [f64; 3]| vector.map(f64::to_bits);
        let sampled = NaturalVertex::from_cell(cell, fraction, normal);
        assert_eq!(sampled.cell(), cell);
        assert_eq!(bits(sampled.fraction()), bits(fraction));
        let (shape, sample) = sampled.split();
        assert_eq!(bits(shape.position()), bits(position));
        assert_eq!(shape.normal().map(bits), normal.map(bits));
        let joined = NaturalVertex::join(shape, sample);
        assert_eq!(bits(joined.fraction()), bits(fraction));

        let edge = [-f64::EPSILON, 0.45, 32.0];
        let clipped = NaturalVertex::from_position(edge, None);
        assert_eq!(bits(clipped.position()), bits(edge));
        assert_eq!(clipped.normal(), None);
    }
}
