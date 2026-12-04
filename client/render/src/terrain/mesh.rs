use std::{mem::size_of, sync::Arc};

use bevy_asset::RenderAssetUsages;
use bevy_material::OpaqueRendererMethod;
use bevy_mesh::{Mesh, MeshVertexAttribute};
use bevy_pbr::StandardMaterial;
use bevy_render::{render_resource::VertexFormat, storage::ShaderBuffer};
use space::ChunkKey;

use crate::prepare_display_mesh;
use terrain_display::{DisplayMesh, DisplayRecord};

use super::{
    ContentGpuAssets, TerrainError, TerrainExtension, TerrainInfluence, TerrainLayout,
    TerrainMaterial, TerrainUniform,
    distributions::SourceDistributions,
    packing::{
        Barycentric, IndexFormat, MaterialSpans, PackingBudget, TerrainVertex, TerrainVertices,
        check_budget, record_distributions,
    },
};

pub(crate) const ATTRIBUTE_MATERIAL_SPAN: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainMaterialSpan",
    0xf241_ba39_107a_8d01,
    VertexFormat::Uint32x2,
);
pub(crate) const ATTRIBUTE_BARYCENTRIC: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainBarycentric",
    0xf241_ba39_107a_8d02,
    VertexFormat::Unorm8x4,
);

/// 设备无关的已打包 Chunk 网格、材质影响项与冻结行布局。
pub struct PackedTerrainMesh {
    key: ChunkKey,
    mesh: Mesh,
    influences: Vec<TerrainInfluence>,
    layout: Arc<TerrainLayout>,
    bytes: usize,
}

impl PackedTerrainMesh {
    /// 精确世界归属，几何仍使用 Chunk-local 米坐标。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 已打包标准三角网格，资产尚未注册至图形设备。
    #[must_use]
    pub const fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// 按照冻结布局材料行编码的顶点影响项。
    #[must_use]
    pub fn influences(&self) -> &[TerrainInfluence] {
        &self.influences
    }

    /// 顶点、索引、参数块和材质影响项的总逻辑字节。
    #[must_use]
    pub const fn asset_bytes(&self) -> usize {
        self.bytes
    }

    /// 构建与打包时共用的设备无关材质布局。
    #[must_use]
    pub const fn layout(&self) -> &Arc<TerrainLayout> {
        &self.layout
    }
}

/// 已关联共享图形内容版本、可交给现有场景安装流程的网格资产组。
pub struct PreparedTerrainMesh {
    pub(super) key: ChunkKey,
    pub(super) mesh: Mesh,
    pub(super) influences: Vec<TerrainInfluence>,
    pub(crate) content: Arc<ContentGpuAssets>,
    pub(super) bytes: usize,
}

impl PreparedTerrainMesh {
    pub(crate) fn bind(
        packed: PackedTerrainMesh,
        content: Arc<ContentGpuAssets>,
    ) -> Result<Self, TerrainError> {
        if !Arc::ptr_eq(packed.layout(), content.layout()) {
            return Err(TerrainError::InvalidContent("打包结果与 GPU 内容布局不同"));
        }
        Ok(Self {
            key: packed.key,
            mesh: packed.mesh,
            influences: packed.influences,
            content,
            bytes: packed.bytes,
        })
    }

    /// 精确世界归属，几何仍使用 Chunk-local 米坐标。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 顶点、索引、两个材质参数块及影响项缓冲的总逻辑字节。
    #[must_use]
    pub const fn asset_bytes(&self) -> usize {
        self.bytes
    }

    /// 实际将提交的标准三角形 Mesh。
    #[must_use]
    pub const fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    pub(crate) fn into_assets(
        self,
        influence_handle: bevy_asset::Handle<ShaderBuffer>,
    ) -> (Mesh, TerrainMaterial) {
        let content = &self.content;
        let material = TerrainMaterial {
            base: StandardMaterial {
                perceptual_roughness: 0.95,
                opaque_render_method: OpaqueRendererMethod::Forward,
                ..Default::default()
            },
            extension: TerrainExtension {
                uniform: TerrainUniform {
                    mode: content.mode().shader_value(),
                    ..Default::default()
                },
                image: content.image.clone(),
                surfaces: content.surfaces.clone(),
                naturals: content.naturals.clone(),
                hard_neighbors: content.hard_neighbors.clone(),
                influences: influence_handle,
            },
        };
        (self.mesh, material)
    }

    pub(crate) fn take_buffer(&mut self) -> ShaderBuffer {
        ShaderBuffer::new(
            std::mem::take(&mut self.influences),
            RenderAssetUsages::RENDER_WORLD,
        )
    }
}

/// 为显示记录计算保守的逻辑资产周转上界，并按调用方剩余额度截断。
///
/// 合法投影的拆点数不超过自然三角形索引数与硬面四边形数乘六之和；
/// 每个自然三角形至多贡献布局中的全部材料行。无法安全计算时返回完整额度。
pub(crate) fn packing_reservation(
    record: &DisplayRecord,
    layout: &TerrainLayout,
    ceiling: usize,
) -> usize {
    if record.is_empty() {
        return 0;
    }

    let index_count = match record.mesh().as_ref() {
        DisplayMesh::Surface(mesh) => mesh.geometry().indices().len(),
        DisplayMesh::RawCubes(mesh) => mesh.geometry().indices().len(),
    };
    if !index_count.is_multiple_of(3) {
        return ceiling;
    }
    let Some(hard_face_indices) = record.blocks().quads().len().checked_mul(6) else {
        return ceiling;
    };
    let Some(max_indices) = index_count.checked_add(hard_face_indices) else {
        return ceiling;
    };
    let max_influences = if layout.mode() == super::ShadingMode::Content {
        let Some(influences) = (index_count / 3).checked_mul(layout.rows().len()) else {
            return ceiling;
        };
        influences
    } else {
        0
    };
    let Ok(budget) = PackingBudget::new(max_indices, ceiling) else {
        return ceiling;
    };
    budget
        .required(max_indices, max_influences)
        .map_or(ceiling, |required| required.min(ceiling))
}

/// 将显示结果与其冻结材料分布投影到同一个标准 Mesh 材质组。
///
/// 按需规范化实际引用的源分布，以有序三身份精确共享区间；新增区间才归并完整材料集合。
/// 顶点只插值重心坐标，不插值材料身份。
/// 常量材料场使用同一规范重心坐标，变化场保留三个角的完整系数。
/// `Geometry` 跳过 GPU 外观求值，但沿用冻结分布的规范身份，保持相同几何与资产生命周期。
///
/// # Errors
///
/// 来源不符、源映射或分布无效、缺少实际外观、计费溢出或超过单结果预算时拒绝准备。
pub fn prepare_terrain_mesh(
    record: &DisplayRecord,
    content: Arc<ContentGpuAssets>,
    max_bytes: usize,
) -> Result<PreparedTerrainMesh, TerrainError> {
    if !Arc::ptr_eq(record.sources().content(), content.content()) {
        return Err(TerrainError::InvalidContent("显示结果与共享资源来源不同"));
    }
    let packed = pack_terrain_mesh(record, Arc::clone(content.layout()), max_bytes)?;
    PreparedTerrainMesh::bind(packed, content)
}

/// 在没有 `RenderDevice` 或 Bevy 场景资产的条件下，打包冻结显示记录。
///
/// 输出绑定不可变 [`TerrainLayout`]，包括 Chunk-local Mesh 属性、材质影响项和完整逻辑字节；
/// 调用方可以随后把同一布局交给 [`ContentGpuAssets`](super::ContentGpuAssets) 注册 GPU 表。
/// 该函数与现有设备资产准备共用唯一投影算法。
///
/// # Errors
///
/// 来源、几何或材质分布非法、预算不足及可表示尺寸溢出均返回 [`TerrainError`]。
#[expect(
    clippy::too_many_lines,
    reason = "纯地形打包需在同次预算内维护三角形、材质跨度与来源关系"
)]
pub fn pack_terrain_mesh(
    record: &DisplayRecord,
    layout: Arc<TerrainLayout>,
    max_bytes: usize,
) -> Result<PackedTerrainMesh, TerrainError> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.pack", key = ?record.mesh().key(), ticket = record.ticket().value(), mode = ?record.mesh().mode(), max_bytes).entered();
    if !Arc::ptr_eq(record.sources().content(), layout.content()) {
        return Err(TerrainError::InvalidContent("显示结果与打包布局来源不同"));
    }
    let asset = prepare_display_mesh(record.mesh())?;
    let key = asset.key();
    let (source_mesh, source_vertices) = asset.into_parts();
    let positions = source_mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .and_then(|values| values.as_float3())
        .ok_or(TerrainError::InvalidMesh("缺少标准位置属性"))?;
    let normals = source_mesh
        .attribute(Mesh::ATTRIBUTE_NORMAL)
        .and_then(|values| values.as_float3())
        .ok_or(TerrainError::InvalidMesh("缺少标准法线属性"))?;
    if positions.len() != normals.len() || positions.len() != source_vertices.len() {
        return Err(TerrainError::InvalidMesh("属性数与源映射数不同"));
    }
    let source_indices = source_mesh
        .indices()
        .ok_or(TerrainError::InvalidMesh("缺少三角形索引"))?;
    if !source_indices.len().is_multiple_of(3) {
        return Err(TerrainError::InvalidMesh("索引不是完整三角形"));
    }
    if record.is_empty() {
        let format = IndexFormat::for_index_count(0);
        let mesh = TerrainVertices::with_index_capacity(0, format).finish();
        return Ok(PackedTerrainMesh {
            key,
            mesh,
            influences: Vec::new(),
            layout,
            bytes: 0,
        });
    }
    let count = record
        .blocks()
        .quads()
        .len()
        .checked_mul(6)
        .and_then(|cubes| source_indices.len().checked_add(cubes))
        .ok_or(TerrainError::SizeOverflow)?;
    let budget = PackingBudget::new(count, max_bytes)?;
    budget.check(0, 0)?;
    let mut output = TerrainVertices::with_index_capacity(count, budget.index_format);
    let mut spans = MaterialSpans::default();
    let mut distributions = SourceDistributions::default();
    let mut source_triangles = source_indices.iter();
    while let Some(a) = source_triangles.next() {
        let (Some(b), Some(c)) = (source_triangles.next(), source_triangles.next()) else {
            return Err(TerrainError::InvalidMesh("索引不是完整三角形"));
        };
        let triangle = [a, b, c];
        let mut sources = [0_u32; 3];
        for (corner, &index) in triangle.iter().enumerate() {
            sources[corner] = *source_vertices
                .get(index)
                .ok_or(TerrainError::InvalidMesh("三角形源映射越界"))?;
        }
        // 两种着色共用冻结分布的规范身份，不能因 Geometry 不上传影响项而改变拓扑。
        let identities = record_distributions(record, sources, &mut distributions)?;
        let span = spans.intern(
            identities,
            &distributions,
            record,
            &layout,
            output.positions.len(),
            budget,
        )?;
        for (corner, &index) in triangle.iter().enumerate() {
            let position = *positions
                .get(index)
                .ok_or(TerrainError::InvalidMesh("三角形位置越界"))?;
            let normal = *normals
                .get(index)
                .ok_or(TerrainError::InvalidMesh("三角形法线越界"))?;
            // 三个角的完整分布相等时，整个三角形的仿射材料场就是常量。
            let barycentric = Barycentric::CORNERS[if span.constant { 0 } else { corner }];
            output.push(
                TerrainVertex {
                    position,
                    normal,
                    span: span.shader,
                    barycentric,
                    uv: [0.0; 2],
                },
                Some(span.identity),
                budget,
                spans.influences.len(),
            )?;
        }
    }
    output.blocks(record.blocks(), &layout, budget, spans.influences.len())?;
    #[cfg(feature = "profiling")]
    {
        let [sources, unique, coefficients] = distributions.counts();
        let [
            source_capacity,
            bucket_capacity,
            entry_capacity,
            coefficient_capacity,
            scratch_capacity,
        ] = distributions.capacities();
        tracing::info!(target: "verdantor::profiling", key = ?key, ticket = record.ticket().value(), referenced_sources = sources, unique_distributions = unique, canonical_coefficients = coefficients, source_cache_capacity = source_capacity, distribution_bucket_capacity = bucket_capacity, distribution_entry_capacity = entry_capacity, coefficient_capacity, coefficient_scratch_capacity = scratch_capacity, material_spans = spans.entries.len(), span_capacity = spans.entries.capacity(), "render.scene.materials");
    }
    let influences = spans.into_influences();
    let mesh = output.finish();
    let bytes = mesh
        .get_vertex_buffer_size()
        .checked_add(mesh.get_index_buffer_bytes().map_or(0, <[u8]>::len))
        .and_then(|bytes| {
            bytes.checked_add(
                influences
                    .len()
                    .checked_mul(size_of::<TerrainInfluence>())?,
            )
        })
        .and_then(|bytes| bytes.checked_add(budget.parameters))
        .ok_or(TerrainError::SizeOverflow)?;
    check_budget(bytes, max_bytes)?;
    Ok(PackedTerrainMesh {
        key,
        mesh,
        influences,
        layout,
        bytes,
    })
}
