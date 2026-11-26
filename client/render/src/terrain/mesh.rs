use std::{mem::size_of, sync::Arc};

use bevy_asset::RenderAssetUsages;
use bevy_material::OpaqueRendererMethod;
use bevy_mesh::{Mesh, MeshVertexAttribute};
use bevy_pbr::StandardMaterial;
use bevy_render::{render_resource::VertexFormat, storage::ShaderBuffer};
use space::ChunkKey;

use crate::{DisplayRecord, prepare_display_mesh};

use super::{
    ContentGpuAssets, GpuInfluence, TerrainError, TerrainExtension, TerrainMaterial,
    TerrainUniform,
    distributions::SourceDistributions,
    packing::{
        MaterialSpans, PackingBudget, TerrainVertex, TerrainVertices, check_budget,
        record_distributions,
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
    VertexFormat::Float32x3,
);

/// 尚未注册的完整不可变网格资产组，包含真实来源绑定与准确逻辑计费。
pub struct PreparedTerrainMesh {
    pub(super) key: ChunkKey,
    pub(super) mesh: Mesh,
    pub(super) influences: Vec<GpuInfluence>,
    pub(crate) content: Arc<ContentGpuAssets>,
    pub(super) bytes: usize,
}

impl PreparedTerrainMesh {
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

    pub(crate) fn buffer_bytes(&self) -> usize {
        self.influences.len() * size_of::<GpuInfluence>()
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
                    mode: content.mode.shader_value(),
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
#[expect(
    clippy::too_many_lines,
    reason = "一次受限投影同时维护三角形拆点、来源和完整材料区间的不变量"
)]
pub fn prepare_terrain_mesh(
    record: &DisplayRecord,
    content: Arc<ContentGpuAssets>,
    max_bytes: usize,
) -> Result<PreparedTerrainMesh, TerrainError> {
    #[cfg(feature = "profiling")]
    let _span = tracing::info_span!(target: "verdantor::profiling", "render.scene.pack", key = ?record.mesh().key(), ticket = record.ticket().value(), mode = ?record.mesh().mode(), max_bytes).entered();
    if !Arc::ptr_eq(record.sources().content(), content.content()) {
        return Err(TerrainError::InvalidContent("显示结果与共享资源来源不同"));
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
        let mesh = TerrainVertices::default().finish();
        return Ok(PreparedTerrainMesh {
            key,
            mesh,
            influences: Vec::new(),
            content,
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
    let mut output = TerrainVertices::with_index_capacity(count);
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
            &content,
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
            let mut barycentric = [0.0; 3];
            // 三个角的完整分布相等时，整个三角形的仿射材料场就是常量。
            barycentric[if span.constant { 0 } else { corner }] = 1.0;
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
    output.blocks(record.blocks(), &content, budget, spans.influences.len())?;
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
            bytes.checked_add(influences.len().checked_mul(size_of::<GpuInfluence>())?)
        })
        .and_then(|bytes| bytes.checked_add(budget.parameters))
        .ok_or(TerrainError::SizeOverflow)?;
    check_budget(bytes, max_bytes)?;
    Ok(PreparedTerrainMesh {
        key,
        mesh,
        influences,
        content,
        bytes,
    })
}
