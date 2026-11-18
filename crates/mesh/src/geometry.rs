use std::sync::Arc;

use space::ChunkKey;
use voxel::{MemoryUsage, NaturalSample};
use world_state::SourceManifest;

use crate::MeshError;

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
    pub(crate) fraction: [f64; 3],
    pub(crate) normal: Option<[f64; 3]>,
    pub(crate) cell: [i32; 3],
}
impl NaturalVertex {
    pub(crate) fn from_cell(cell: [i32; 3], fraction: [f64; 3], normal: Option<[f64; 3]>) -> Self {
        Self {
            position: std::array::from_fn(|axis| f64::from(cell[axis]) + 0.5 + fraction[axis]),
            fraction,
            normal,
            cell,
        }
    }

    /// 调用方提供已由本 Chunk 实际三角形裁出的有限位置，不把盒交线重新量化为小数坐标。
    #[expect(
        clippy::cast_possible_truncation,
        reason = "位置来自固定自然边带内的三角形，单元索引有界且 floor 后为整数"
    )]
    pub(crate) fn from_position(position: [f64; 3], normal: Option<[f64; 3]>) -> Self {
        let cell = position.map(|value| (value - 0.5).floor() as i32);
        let fraction = std::array::from_fn(|axis| position[axis] - (f64::from(cell[axis]) + 0.5));
        Self {
            position,
            fraction,
            normal,
            cell,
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
        self.normal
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
    /// 每顶点八角材料与密度的原始输入数组，不是派生材料混合。
    pub material_inputs_bytes: usize,
    /// 来源清单自身及其容器容量，不含清单外部的共享内容表。
    pub sources_bytes: usize,
    /// 形状结构和三个 Arc 的计数器，不含上述数组与来源清单。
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
                + self.material_inputs_bytes
                + self.sources_bytes
                + self.structure_bytes,
        }
    }
}

/// 一次提取的不可变形状、材料输入和读取来源，三者不能分别错配。
///
/// 材料输入与形状分开持有，后续材料更新可在来源复核后共享未变形状。
/// 当前保留每个顶点所属单元的八个自然采样，不在提取器内决定内容的材质混合规则。
#[derive(Debug, Clone)]
pub struct NaturalMesh {
    method: NaturalMethod,
    geometry: Arc<SurfaceGeometry>,
    material_inputs: Arc<[[NaturalSample; 8]]>,
    sources: Arc<SourceManifest>,
}
impl NaturalMesh {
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
    /// 与顶点一一对应的八角材料与密度，角点顺序为 dx + 2dy + 4dz。
    #[must_use]
    pub fn material_inputs(&self) -> &[[NaturalSample; 8]] {
        &self.material_inputs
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
            material_inputs: Arc::clone(&self.material_inputs),
            sources: Arc::new(sources),
        }
    }

    fn fixed_memory_breakdown(sources: &SourceManifest) -> NaturalMeshMemoryBreakdown {
        NaturalMeshMemoryBreakdown {
            inline_bytes: size_of::<Self>(),
            vertices_bytes: 0,
            indices_bytes: 0,
            material_inputs_bytes: 0,
            sources_bytes: sources.memory_usage().total_bytes(),
            structure_bytes: 3 * (2 * size_of::<usize>()) + size_of::<SurfaceGeometry>(),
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
            material_inputs_bytes: size_of_val(self.material_inputs()),
            ..Self::fixed_memory_breakdown(&self.sources)
        }
    }

    /// 单结果可达 Rust 载荷，不跨外部共享扣重，不含共享内容表或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        self.memory_breakdown().memory_usage()
    }
}

/// 自然提取和接触裁剪共用非退化判据，不通过面积平方把可表示的薄片下溢成零。
pub(crate) fn has_triangle_area([a, b, c]: [[f64; 3]; 3]) -> bool {
    let ab: [f64; 3] = std::array::from_fn(|axis| b[axis] - a[axis]);
    let ac: [f64; 3] = std::array::from_fn(|axis| c[axis] - a[axis]);
    let area = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    if area.into_iter().any(|value| value != 0.0) {
        return true;
    }
    // cross 为零可能是精确共线，也可能是乘积下溢或相减抵消。有限 f64 的两个
    // 53 位尾数相乘可由 i128 精确保存，指数分开后不需要 epsilon 或缩放舍入。
    (0..3).any(|axis| {
        let axis_u = (axis + 1) % 3;
        let axis_v = (axis + 2) % 3;
        exact_product(ab[axis_u], ac[axis_v]) != exact_product(ab[axis_v], ac[axis_u])
    })
}

fn exact_product(a: f64, b: f64) -> (i128, i32) {
    fn parts(value: f64) -> (i128, i32) {
        debug_assert!(value.is_finite());
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let mut mantissa = bits & ((1_u64 << 52) - 1);
        let exponent = if exponent == 0 {
            -1074
        } else {
            mantissa |= 1_u64 << 52;
            exponent - 1075
        };
        let sign = if bits >> 63 == 0 { 1 } else { -1 };
        (sign * i128::from(mantissa), exponent)
    }
    let (a, exponent_a) = parts(a);
    let (b, exponent_b) = parts(b);
    let product = a * b;
    if product == 0 {
        return (0, 0);
    }
    let shift = product.trailing_zeros().cast_signed();
    (product >> shift, exponent_a + exponent_b + shift)
}

#[derive(Default)]
pub(crate) struct MeshBuilder {
    vertices: Vec<NaturalVertex>,
    material_inputs: Vec<[NaturalSample; 8]>,
    indices: Vec<u32>,
}
impl MeshBuilder {
    /// 接触裁剪先合并核算工作集，再精确预留，后续 push 不触发几何倍增分配。
    pub(crate) fn reserve_exact(&mut self, vertices: usize, indices: usize) {
        self.vertices.reserve_exact(vertices);
        self.material_inputs.reserve_exact(vertices);
        self.indices.reserve_exact(indices);
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.vertices.capacity() * size_of::<NaturalVertex>()
            + self.material_inputs.capacity() * size_of::<[NaturalSample; 8]>()
            + self.indices.capacity() * size_of::<u32>()
    }

    pub(crate) fn additional_bytes(&self, vertices: usize, indices: usize) -> usize {
        (self.vertices.len() + vertices).saturating_sub(self.vertices.capacity())
            * size_of::<NaturalVertex>()
            + (self.material_inputs.len() + vertices)
                .saturating_sub(self.material_inputs.capacity())
                * size_of::<[NaturalSample; 8]>()
            + (self.indices.len() + indices).saturating_sub(self.indices.capacity())
                * size_of::<u32>()
    }

    pub(crate) fn vertex(
        &mut self,
        vertex: NaturalVertex,
        samples: [NaturalSample; 8],
    ) -> Result<u32, MeshError> {
        let id = u32::try_from(self.vertices.len()).map_err(|_| MeshError::VertexLimit)?;
        self.vertices.push(vertex);
        self.material_inputs.push(samples);
        Ok(id)
    }

    pub(crate) fn quad(&mut self, [a, b, c, d]: [u32; 4]) -> Result<(), MeshError> {
        self.triangle([a, b, c])?;
        self.triangle([a, c, d])
    }

    pub(crate) fn triangle(&mut self, indices: [u32; 3]) -> Result<(), MeshError> {
        let positions = indices.map(|index| {
            usize::try_from(index)
                .map(|index| self.vertices[index].position())
                .map_err(|_| MeshError::VertexLimit)
        });
        let [a, b, c] = positions;
        if has_triangle_area([a?, b?, c?]) {
            self.indices.extend_from_slice(&indices);
        }
        Ok(())
    }

    pub(crate) fn finish(
        mut self,
        key: ChunkKey,
        method: NaturalMethod,
        sources: SourceManifest,
    ) -> NaturalMesh {
        if self.indices.is_empty() {
            self.vertices.clear();
            self.material_inputs.clear();
        }
        let bounds = LocalBounds::from_positions(self.vertices.iter().map(NaturalVertex::position));
        NaturalMesh {
            method,
            geometry: Arc::new(SurfaceGeometry {
                key,
                vertices: self.vertices.into_boxed_slice(),
                indices: self.indices.into_boxed_slice(),
                bounds,
            }),
            material_inputs: Arc::from(self.material_inputs.into_boxed_slice()),
            sources: Arc::new(sources),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use space::{ChunkKey, SpaceId};
    use voxel::{MemoryUsage, NaturalSample};
    use world_state::{RunEpoch, SourceManifest, WorldId, WorldRun};

    use super::{
        MeshBuilder, NaturalMesh, NaturalMeshMemoryBreakdown, NaturalMethod, NaturalVertex,
        SurfaceGeometry, has_triangle_area,
    };

    fn sources() -> SourceManifest {
        SourceManifest::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(content::compile(&[]).unwrap()),
        )
    }

    #[test]
    fn empty_mesh_breakdown_retains_fixed_payload() {
        let sources = sources();
        let expected_sources = sources.memory_usage().total_bytes();
        let expected_fixed = NaturalMesh::fixed_bytes(&sources);
        let mesh = MeshBuilder::default().finish(
            ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
            NaturalMethod::SurfaceNets,
            sources,
        );
        let breakdown = mesh.memory_breakdown();
        assert_eq!(
            breakdown,
            NaturalMeshMemoryBreakdown {
                inline_bytes: size_of::<NaturalMesh>(),
                vertices_bytes: 0,
                indices_bytes: 0,
                material_inputs_bytes: 0,
                sources_bytes: expected_sources,
                structure_bytes: size_of::<SurfaceGeometry>() + 6 * size_of::<usize>(),
            }
        );
        assert_eq!(breakdown.memory_usage().total_bytes(), expected_fixed);
        assert_eq!(breakdown.memory_usage(), mesh.memory_usage());
    }

    #[test]
    fn mesh_breakdown_separates_vertices_indices_and_eight_corner_inputs() {
        let mut builder = MeshBuilder::default();
        for fraction in [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            builder
                .vertex(
                    NaturalVertex::from_cell([0; 3], fraction, Some([0.0, 0.0, 1.0])),
                    [NaturalSample::AIR; 8],
                )
                .unwrap();
        }
        builder.triangle([0, 1, 2]).unwrap();
        let mesh = builder.finish(
            ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
            NaturalMethod::MarchingCubes,
            sources(),
        );
        let breakdown = mesh.memory_breakdown();
        assert_eq!(breakdown.vertices_bytes, 3 * size_of::<NaturalVertex>());
        assert_eq!(breakdown.indices_bytes, 3 * size_of::<u32>());
        assert_eq!(
            breakdown.material_inputs_bytes,
            3 * size_of::<[NaturalSample; 8]>()
        );
        assert_eq!(
            breakdown.memory_usage(),
            MemoryUsage {
                inline_bytes: size_of::<NaturalMesh>(),
                heap_bytes: size_of::<SurfaceGeometry>()
                    + 6 * size_of::<usize>()
                    + size_of_val(mesh.geometry().vertices())
                    + size_of_val(mesh.geometry().indices())
                    + size_of_val(mesh.material_inputs())
                    + mesh.sources().memory_usage().total_bytes(),
            }
        );
        let clone = mesh.clone();
        assert!(Arc::ptr_eq(mesh.geometry(), clone.geometry()));
        assert_eq!(clone.memory_breakdown(), breakdown);
    }

    #[test]
    fn 极薄和双轴极小三角形不会因面积平方或乘积下溢消失() {
        let tiny = f64::MIN_POSITIVE;
        assert!(has_triangle_area([
            [0.0; 3],
            [tiny, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ]));
        assert!(has_triangle_area([
            [0.0; 3],
            [tiny, 0.0, 0.0],
            [0.0, tiny, 0.0]
        ]));
        assert!(!has_triangle_area([
            [0.0; 3],
            [tiny, tiny, 0.0],
            [2.0 * tiny, 2.0 * tiny, 0.0]
        ]));
    }
}
