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
    position: [f64; 3],
    fraction: [f64; 3],
    normal: [f64; 3],
    cell: [i32; 3],
    // 存在位与单元坐标共用尾部对齐空间，保留法线三个分量的原精度。
    has_normal: bool,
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
            position,
            fraction,
            normal: normal.unwrap_or([0.0; 3]),
            cell,
            has_normal: normal.is_some(),
        }
    }

    /// 相对归属 Chunk 原点的位置，可因边带复算而超出该 Chunk 的格盒。
    #[must_use]
    pub const fn position(&self) -> [f64; 3] {
        self.position
    }

    /// 在所属单元内的坐标，保留共享边带复算的规范小数，不先加 Chunk 原点。
    #[must_use]
    pub const fn fraction(&self) -> [f64; 3] {
        self.fraction
    }

    /// 朝自然外部的单位梯度方向，奇点没有唯一方向时为 None，不伪造默认法线。
    #[must_use]
    pub const fn normal(&self) -> Option<[f64; 3]> {
        if self.has_normal {
            Some(self.normal)
        } else {
            None
        }
    }

    /// 产生该顶点的局部插值单元最小采样索引，不是体素格位置。
    #[must_use]
    pub const fn cell(&self) -> [i32; 3] {
        self.cell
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
    vertices: Box<[NaturalVertex]>,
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
    pub fn vertices(&self) -> &[NaturalVertex] {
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
/// 分项互不重叠，合计与 [`NaturalMesh::memory_usage`] 一致。共享载荷按本结果完整计入，
/// 不跨外部共享扣重，不包含共享内容表、分配器元数据、RSS 或物理 GPU 占用。
/// 本值按需计算，不存入网格，也不改变原有布局或预算口径。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NaturalMeshMemoryBreakdown {
    /// `NaturalMesh` 句柄本身的大小。
    pub inline_bytes: usize,
    /// 完整自然顶点数组，包含位置、单元坐标、分数位置与可选法线。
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

/// 一次提取的不可变形状与读取来源，两者不能分别错配。
///
/// 顶点保留所属单元和单元内坐标，材料解释由外观阶段从绑定的冻结邻域派生。
/// 后续来源复核可共享未变形状，不在提取器内决定内容的材质混合规则。
#[derive(Debug, Clone)]
pub struct NaturalMesh {
    method: NaturalMethod,
    geometry: Arc<SurfaceGeometry>,
    sources: Arc<SourceManifest>,
}

impl NaturalMesh {
    pub(super) fn from_parts(
        key: ChunkKey,
        method: NaturalMethod,
        vertices: Vec<NaturalVertex>,
        indices: Vec<u32>,
        sources: SourceManifest,
    ) -> Self {
        let bounds = LocalBounds::from_positions(vertices.iter().map(NaturalVertex::position));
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

    pub(crate) fn fixed_bytes(sources: &SourceManifest) -> usize {
        Self::fixed_memory_breakdown(sources)
            .memory_usage()
            .total_bytes()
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

#[cfg(test)]
mod tests {
    use super::NaturalVertex;

    // 法线存在位共用尾部空间，同时完整保留 f64 位值和无有效方向的状态。
    #[test]
    fn natural_vertex_normal_round_trips_in_the_compact_layout() {
        assert_eq!(size_of::<NaturalVertex>(), 88);
        let cell = [-1, 31, 0];
        let fraction = [f64::EPSILON, 0.7, 1.0];
        let position = std::array::from_fn(|axis| f64::from(cell[axis]) + 0.5 + fraction[axis]);
        let normal = Some([-0.0, 1.0, f64::EPSILON]);
        let bits = |vector: [f64; 3]| vector.map(f64::to_bits);
        let sampled = NaturalVertex::from_cell(cell, fraction, normal);
        assert_eq!(sampled.cell(), cell);
        assert_eq!(bits(sampled.fraction()), bits(fraction));
        assert_eq!(bits(sampled.position()), bits(position));
        assert_eq!(sampled.normal().map(bits), normal.map(bits));

        let edge = [-f64::EPSILON, 0.45, 32.0];
        let clipped = NaturalVertex::from_position(edge, None);
        assert_eq!(bits(clipped.position()), bits(edge));
        assert_eq!(clipped.normal(), None);
    }
}
