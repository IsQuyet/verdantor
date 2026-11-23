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

/// 单个原始自然格盒结果的可达 Rust 载荷分项，所有字段均以字节计。
///
/// 分项互不重叠，合计与 [`RawNaturalMesh::memory_usage`] 一致。共享载荷按本结果完整计入，
/// 不跨外部共享扣重，不包含共享内容表、分配器元数据、RSS 或物理 GPU 占用。
/// 原始格盒保留逐顶点材料编号，不采用自然曲面的插值材料分布。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawNaturalMeshMemoryBreakdown {
    /// `RawNaturalMesh` 句柄本身的大小。
    pub inline_bytes: usize,
    /// 整数格盒顶点数组，包含角点与面身份。
    pub vertices_bytes: usize,
    /// 三角形索引数组。
    pub indices_bytes: usize,
    /// 与顶点对应的实际自然材料编号数组，不是八角输入或派生材料混合。
    pub materials_bytes: usize,
    /// 来源清单自身及其容器容量，不含共享内容表。
    pub sources_bytes: usize,
    /// 形状结构和三个 Arc 的计数器，不含上述数组与来源清单。
    pub structure_bytes: usize,
}
impl RawNaturalMeshMemoryBreakdown {
    /// 按原口径恢复句柄与堆载荷计费，单位为字节。
    #[must_use]
    pub const fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: self.inline_bytes,
            heap_bytes: self.vertices_bytes
                + self.indices_bytes
                + self.materials_bytes
                + self.sources_bytes
                + self.structure_bytes,
        }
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

    /// 按字节拆分本结果的可达载荷，不跨外部共享扣重，不创建载荷副本。
    #[must_use]
    pub fn memory_breakdown(&self) -> RawNaturalMeshMemoryBreakdown {
        RawNaturalMeshMemoryBreakdown {
            inline_bytes: size_of::<Self>(),
            vertices_bytes: size_of_val(self.geometry.vertices()),
            indices_bytes: size_of_val(self.geometry.indices()),
            materials_bytes: size_of_val(self.materials()),
            sources_bytes: self.sources.memory_usage().total_bytes(),
            structure_bytes: 3 * (2 * size_of::<usize>()) + size_of::<RawGeometry>(),
        }
    }

    /// 单结果可达 Rust 载荷，不跨外部 Arc 扣重，不含内容表或分配器元数据。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        self.memory_breakdown().memory_usage()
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use space::{ChunkKey, SpaceId};
    use voxel::{MemoryUsage, NaturalId};
    use world_state::{RunEpoch, SourceManifest, WorldId, WorldRun};

    use super::{
        Face, RawBuilder, RawGeometry, RawNaturalMesh, RawNaturalMeshMemoryBreakdown, RawVertex,
    };

    fn mesh(occupied: bool) -> RawNaturalMesh {
        let sources = SourceManifest::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(content::compile(&[]).unwrap()),
        );
        let mut builder = RawBuilder::default();
        if occupied {
            builder.quad([1; 3], Face::PositiveY, NaturalId(1)).unwrap();
        }
        builder.finish(ChunkKey::new(SpaceId(1), [0; 3]).unwrap(), sources)
    }

    // 空原始网格仍计入固定结构与来源载荷，分项合计与总计费一致。
    #[test]
    fn empty_raw_mesh_breakdown_retains_fixed_payload() {
        let mesh = mesh(false);
        let breakdown = mesh.memory_breakdown();
        assert_eq!(
            breakdown,
            RawNaturalMeshMemoryBreakdown {
                inline_bytes: size_of::<RawNaturalMesh>(),
                vertices_bytes: 0,
                indices_bytes: 0,
                materials_bytes: 0,
                sources_bytes: mesh.sources().memory_usage().total_bytes(),
                structure_bytes: size_of::<RawGeometry>() + 6 * size_of::<usize>(),
            }
        );
        assert_eq!(breakdown.memory_usage(), mesh.memory_usage());
    }

    // 原始网格按实际顶点、索引和材料载荷计费，共享几何的克隆保留相同分项。
    #[test]
    fn raw_mesh_breakdown_keeps_actual_vertex_materials() {
        let mesh = mesh(true);
        let breakdown = mesh.memory_breakdown();
        assert_eq!(breakdown.vertices_bytes, 4 * size_of::<RawVertex>());
        assert_eq!(breakdown.indices_bytes, 6 * size_of::<u32>());
        assert_eq!(breakdown.materials_bytes, 4 * size_of::<NaturalId>());
        assert_eq!(
            breakdown.memory_usage(),
            MemoryUsage {
                inline_bytes: size_of::<RawNaturalMesh>(),
                heap_bytes: size_of::<RawGeometry>()
                    + 6 * size_of::<usize>()
                    + size_of_val(mesh.geometry().vertices())
                    + size_of_val(mesh.geometry().indices())
                    + size_of_val(mesh.materials())
                    + mesh.sources().memory_usage().total_bytes(),
            }
        );
        let clone = mesh.clone();
        assert!(Arc::ptr_eq(mesh.geometry(), clone.geometry()));
        assert_eq!(clone.memory_breakdown(), breakdown);
    }
}
