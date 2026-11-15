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
    pub(crate) fraction: [f64; 3],
    pub(crate) normal: Option<[f64; 3]>,
    pub(crate) cell: [i32; 3],
}
impl NaturalVertex {
    /// 相对归属 Chunk 原点的位置，可因边带复算而超出该 Chunk 的格盒。
    #[must_use]
    pub fn position(&self) -> [f64; 3] {
        std::array::from_fn(|axis| f64::from(self.cell[axis]) + 0.5 + self.fraction[axis])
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
    /// 单结果可达 Rust 载荷，不跨外部共享扣重，不含共享内容表或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let arc_header = 2 * size_of::<usize>();
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: 3 * arc_header
                + size_of::<SurfaceGeometry>()
                + size_of_val(self.geometry.vertices())
                + size_of_val(self.geometry.indices())
                + size_of_val(self.material_inputs())
                + self.sources.memory_usage().total_bytes(),
        }
    }
}

#[derive(Default)]
pub(crate) struct MeshBuilder {
    vertices: Vec<NaturalVertex>,
    material_inputs: Vec<[NaturalSample; 8]>,
    indices: Vec<u32>,
}
impl MeshBuilder {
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
        let [a, b, c] =
            indices.map(|index| usize::try_from(index).map_err(|_| MeshError::VertexLimit));
        let a = self.vertices[a?].position();
        let b = self.vertices[b?].position();
        let c = self.vertices[c?].position();
        let ab: [f64; 3] = std::array::from_fn(|axis| b[axis] - a[axis]);
        let ac: [f64; 3] = std::array::from_fn(|axis| c[axis] - a[axis]);
        let area = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        if area.into_iter().map(|value| value * value).sum::<f64>() > 0.0 {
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
