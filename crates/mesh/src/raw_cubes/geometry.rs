use std::sync::Arc;

use space::ChunkKey;
use voxel::{MemoryUsage, NaturalId};
use world_state::SourceManifest;

use crate::{MeshError, geometry::LocalBounds};

use super::conventions::Face;

/// 原始格盒的整数角点和所属面身份，不借用自然曲面的单元或插值坐标。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RawVertex {
    position: [u8; 3],
    face: Face,
}
impl RawVertex {
    /// 相对归属 Chunk 原点的整数角点，各轴位于闭区间 [0, 32]。
    #[must_use]
    pub const fn position(&self) -> [u8; 3] {
        self.position
    }

    /// 由六向面身份派生的朝外轴向单位法线。
    #[must_use]
    pub fn normal(&self) -> [f64; 3] {
        self.face.normal()
    }
}

/// 原始格盒的独立形状载荷，每个可见格面保留四个顶点和两个三角形。
#[derive(Debug)]
pub struct RawGeometry {
    key: ChunkKey,
    vertices: Box<[RawVertex]>,
    indices: Box<[u32]>,
    bounds: Option<LocalBounds>,
}
impl RawGeometry {
    /// 占据格所属的 Chunk，也是所有顶点的本地参考原点。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 保留逐格边界的真实整数角点，不跨格合并顶点。
    #[must_use]
    pub fn vertices(&self) -> &[RawVertex] {
        &self.vertices
    }

    /// 每三个索引构成一个朝外法线方向为正向的逆时针三角形。
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// 实际几何的本地包围盒，零面结果为 None。
    #[must_use]
    pub const fn bounds(&self) -> Option<LocalBounds> {
        self.bounds
    }
}

/// 不可变原始格盒结果，形状、逐顶点实际材料与来源保持绑定。
///
/// 这是独立于自然插值曲面的真实载荷，不携带虚构的八角采样或分数位置。
#[derive(Debug, Clone)]
pub struct RawNaturalMesh {
    geometry: Arc<RawGeometry>,
    materials: Arc<[NaturalId]>,
    sources: Arc<SourceManifest>,
}
impl RawNaturalMesh {
    /// 可共享的 Chunk 本地整数格盒形状。
    #[must_use]
    pub const fn geometry(&self) -> &Arc<RawGeometry> {
        &self.geometry
    }

    /// 与每个顶点一一对应的占据格自然材料，不包含空气材料。
    #[must_use]
    pub fn materials(&self) -> &[NaturalId] {
        &self.materials
    }

    /// 输入实际绑定的合法 Chunk 自然列与不可变内容解释。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    /// 单结果可达 Rust 载荷，不跨外部 Arc 扣重，不含内容表或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let arc_header = 2 * size_of::<usize>();
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: 3 * arc_header
                + size_of::<RawGeometry>()
                + size_of_val(self.geometry.vertices())
                + size_of_val(self.geometry.indices())
                + size_of_val(self.materials())
                + self.sources.memory_usage().total_bytes(),
        }
    }
}

#[derive(Default)]
pub(super) struct RawBuilder {
    vertices: Vec<RawVertex>,
    indices: Vec<u32>,
    materials: Vec<NaturalId>,
}
impl RawBuilder {
    pub(super) fn quad(
        &mut self,
        cell: [u8; 3],
        face: Face,
        material: NaturalId,
    ) -> Result<(), MeshError> {
        let base = u32::try_from(self.vertices.len()).map_err(|_| MeshError::VertexLimit)?;
        let last = base.checked_add(3).ok_or(MeshError::VertexLimit)?;
        for position in face.corners(cell) {
            self.vertices.push(RawVertex { position, face });
            self.materials.push(material);
        }
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, last]);
        Ok(())
    }

    pub(super) fn finish(self, key: ChunkKey, sources: SourceManifest) -> RawNaturalMesh {
        let bounds = LocalBounds::from_positions(
            self.vertices
                .iter()
                .map(|vertex| vertex.position().map(f64::from)),
        );
        RawNaturalMesh {
            geometry: Arc::new(RawGeometry {
                key,
                vertices: self.vertices.into_boxed_slice(),
                indices: self.indices.into_boxed_slice(),
                bounds,
            }),
            materials: Arc::from(self.materials.into_boxed_slice()),
            sources: Arc::new(sources),
        }
    }
}
