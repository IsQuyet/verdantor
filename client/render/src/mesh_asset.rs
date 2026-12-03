use bevy_asset::RenderAssetUsages;
use bevy_math::{DVec3, Vec3};
use bevy_mesh::{Indices, Mesh, PrimitiveTopology};
use mesh::{MeshError, SurfaceGeometry};
use space::{CELL_EDGE_METERS, ChunkKey, Frame, SpaceError};

use terrain_display::DisplayMesh;

/// 可交给 Bevy 资源系统的自然形状，位置相对 Chunk 原点，单位为米。
///
/// 梯度奇点按实际三角形拆点并使用面法线。源顶点映射保留派生材料分布的对应关系，
/// 不在形状适配时选择材料，也不把当前相机参考系烘焙到顶点中。
pub struct NaturalMeshAsset {
    key: ChunkKey,
    mesh: Mesh,
    source_vertices: Box<[u32]>,
}
impl NaturalMeshAsset {
    /// 本地顶点的世界归属，不使用运行时资源句柄代替它。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 尚未提交的标准网格，包含位置、法线和三角形索引。
    #[must_use]
    pub const fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// 每个输出顶点对应的源几何顶点索引，用于关联显示记录的派生材料分布。
    #[must_use]
    pub fn source_vertices(&self) -> &[u32] {
        &self.source_vertices
    }

    /// 交出形状资源及源顶点映射，不保留另一份网格载荷。
    #[must_use]
    pub fn into_parts(self) -> (Mesh, Box<[u32]>) {
        (self.mesh, self.source_vertices)
    }
}

/// 将已经提取的自然形状适配为标准 Bevy 网格，不访问世界或内容注册表。
///
/// 有梯度的顶点继续共享，无唯一梯度的顶点只对实际非退化面拆点。
/// 转换为 GPU 的 f32 后严格零面积的面不提交，不用 epsilon 删除薄面。
///
/// # Errors
///
/// 输出顶点不能由 u32 索引表达时返回错误。
pub fn prepare_natural_mesh(geometry: &SurfaceGeometry) -> Result<NaturalMeshAsset, MeshError> {
    let points: Vec<_> = geometry
        .vertices()
        .iter()
        .map(|vertex| (DVec3::from_array(vertex.position()) * CELL_EDGE_METERS).as_vec3())
        .collect();
    let mut shared = vec![None; points.len()];
    let mut output = Vertices::default();
    let mut indices = Vec::with_capacity(geometry.indices().len());
    for triangle in geometry.indices().chunks_exact(3) {
        let [a, b, c] = [triangle[0], triangle[1], triangle[2]]
            .map(|index| usize::try_from(index).map_err(|_| MeshError::VertexLimit));
        let [a, b, c] = [a?, b?, c?];
        let Some(face_normal) = (points[b].as_dvec3() - points[a].as_dvec3())
            .cross(points[c].as_dvec3() - points[a].as_dvec3())
            .try_normalize()
            .map(DVec3::as_vec3)
        else {
            continue;
        };
        for (&source, index) in triangle.iter().zip([a, b, c]) {
            let output_index = if let Some(normal) = geometry.vertices()[index].normal() {
                if let Some(existing) = shared[index] {
                    existing
                } else {
                    let inserted =
                        output.push(points[index], DVec3::from_array(normal).as_vec3(), source)?;
                    shared[index] = Some(inserted);
                    inserted
                }
            } else {
                output.push(points[index], face_normal, source)?
            };
            indices.push(output_index);
        }
    }
    Ok(output.finish(geometry.key(), indices))
}

/// 将真实自然显示载荷适配为同一种标准网格，不改变各表示的材料输入语义。
///
/// 曲面保留梯度奇点的拆点规则，格盒直接使用整数角点及所属面的轴向法线。
///
/// # Errors
///
/// 输出顶点不能由 u32 索引表达时返回错误。
pub fn prepare_display_mesh(mesh: &DisplayMesh) -> Result<NaturalMeshAsset, MeshError> {
    match mesh {
        DisplayMesh::Surface(mesh) => prepare_natural_mesh(mesh.geometry()),
        DisplayMesh::RawCubes(mesh) => {
            let geometry = mesh.geometry();
            let mut output = Vertices::default();
            for (source, vertex) in geometry.vertices().iter().enumerate() {
                let position =
                    DVec3::from_array(vertex.position().map(f64::from)) * CELL_EDGE_METERS;
                output.push(
                    position.as_vec3(),
                    DVec3::from_array(vertex.normal()).as_vec3(),
                    u32::try_from(source).map_err(|_| MeshError::VertexLimit)?,
                )?;
            }
            Ok(output.finish(geometry.key(), geometry.indices().to_vec()))
        }
    }
}

/// 按当前相机参考系放置一个 Chunk，先做精确整数差，再换算为局部米坐标。
///
/// 换锚点只重算本变换，不需要重新构建网格。参考系的换锚点时机由客户端运行层决定。
///
/// # Errors
///
/// 空间不同或相对格偏移超出参考系可表示范围时返回错误，不截断世界坐标。
pub fn chunk_translation(frame: Frame, key: ChunkKey) -> Result<Vec3, SpaceError> {
    let local = frame.to_local_voxel(key.origin())?;
    Ok((DVec3::from_array(local.0.map(f64::from)) * CELL_EDGE_METERS).as_vec3())
}

#[derive(Default)]
struct Vertices {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    sources: Vec<u32>,
}
impl Vertices {
    fn finish(self, key: ChunkKey, indices: Vec<u32>) -> NaturalMeshAsset {
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_indices(Indices::U32(indices));
        NaturalMeshAsset {
            key,
            mesh,
            source_vertices: self.sources.into_boxed_slice(),
        }
    }

    fn push(&mut self, position: Vec3, normal: Vec3, source: u32) -> Result<u32, MeshError> {
        let index = u32::try_from(self.positions.len()).map_err(|_| MeshError::VertexLimit)?;
        self.positions.push(position.to_array());
        self.normals.push(normal.to_array());
        self.sources.push(source);
        Ok(index)
    }
}
