use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    mem::size_of,
    num::NonZeroU32,
    sync::Arc,
};

use bevy_asset::RenderAssetUsages;
use bevy_material::OpaqueRendererMethod;
use bevy_math::{DVec3, I64Vec3, IVec3, UVec4, Vec4};
use bevy_mesh::{Indices, Mesh, MeshVertexAttribute, PrimitiveTopology};
use bevy_pbr::{StandardMaterial, StandardMaterialUniform};
use bevy_render::{
    render_resource::{ShaderType, VertexFormat},
    storage::ShaderBuffer,
};
use content::TexturePeriod;
use space::{CELL_EDGE_METERS, ChunkKey};
#[cfg(test)]
use voxel::NaturalId;

use crate::{DisplayRecord, prepare_display_mesh};

use super::{
    ContentGpuAssets, GpuInfluence, ShadingMode, TerrainError, TerrainExtension, TerrainMaterial,
    TerrainUniform,
    distributions::{DistributionId, SourceDistributions},
};

#[cfg(test)]
use std::collections::BTreeMap;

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
    key: ChunkKey,
    mesh: Mesh,
    influences: Vec<GpuInfluence>,
    pub(crate) content: Arc<ContentGpuAssets>,
    bytes: usize,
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

#[derive(Clone, Copy)]
struct PackingBudget {
    indices: usize,
    parameters: usize,
    limit: usize,
}

impl PackingBudget {
    fn new(indices: usize, limit: usize) -> Result<Self, TerrainError> {
        Ok(Self {
            indices,
            parameters: material_parameter_bytes()?,
            limit,
        })
    }

    fn check(self, vertices: usize, influences: usize) -> Result<(), TerrainError> {
        let required = self
            .indices
            .checked_mul(size_of::<u32>())
            .and_then(|bytes| bytes.checked_add(vertices.checked_mul(size_of::<TerrainVertex>())?))
            .and_then(|bytes| {
                bytes.checked_add(influences.max(1).checked_mul(size_of::<GpuInfluence>())?)
            })
            .and_then(|bytes| bytes.checked_add(self.parameters))
            .ok_or(TerrainError::SizeOverflow)?;
        check_budget(required, self.limit)
    }
}

#[derive(Clone, Copy)]
struct MaterialSpan {
    identity: NonZeroU32,
    shader: [u32; 2],
    constant: bool,
}

/// 完整有序三身份作为键，HashMap 的精确判等覆盖哈希碰撞；命中不重建代表并集。
#[derive(Default)]
struct MaterialSpans {
    entries: HashMap<[DistributionId; 3], MaterialSpan>,
    influences: Vec<GpuInfluence>,
}

impl MaterialSpans {
    fn intern(
        &mut self,
        identities: [DistributionId; 3],
        distributions: &SourceDistributions,
        record: &DisplayRecord,
        content: &ContentGpuAssets,
        vertices: usize,
        budget: PackingBudget,
    ) -> Result<MaterialSpan, TerrainError> {
        if let Some(&span) = self.entries.get(&identities) {
            return Ok(span);
        }
        let identity = next_identity(self.entries.len())?;
        let mut shader = [0; 2];
        if content.mode == ShadingMode::Content {
            let union = distributions.union(identities)?;
            let length = union.clone().count();
            let count = self
                .influences
                .len()
                .checked_add(length)
                .ok_or(TerrainError::SizeOverflow)?;
            budget.check(vertices, count)?;
            shader = [
                u32::try_from(self.influences.len()).map_err(|_| TerrainError::SizeOverflow)?,
                u32::try_from(length).map_err(|_| TerrainError::SizeOverflow)?,
            ];
            self.influences.reserve_exact(length);
            for (id, weights) in union {
                let row = content.material_row(id)?;
                let phase = texture_phase(record.mesh().key().origin().coords, content.period(id)?);
                self.influences.push(GpuInfluence {
                    weights: Vec4::new(weights[0], weights[1], weights[2], 0.0),
                    material: UVec4::new(row, 0, 0, 0),
                    phase: Vec4::new(phase[0], phase[1], phase[2], 0.0),
                });
            }
        }
        let span = MaterialSpan {
            identity,
            shader,
            constant: identities[0] == identities[1] && identities[0] == identities[2],
        };
        self.entries.insert(identities, span);
        Ok(span)
    }

    fn into_influences(mut self) -> Vec<GpuInfluence> {
        if self.influences.is_empty() {
            self.influences.push(GpuInfluence::default());
        }
        self.influences
    }
}

fn record_distributions(
    record: &DisplayRecord,
    sources: [u32; 3],
    distributions: &mut SourceDistributions,
) -> Result<[DistributionId; 3], TerrainError> {
    let mut intern = |source| {
        distributions.intern(source, || {
            record
                .materials()
                .vertex(source)
                .map(|items| items.iter().map(|item| (item.material(), item.weight())))
        })
    };
    Ok([
        intern(sources[0])?,
        intern(sources[1])?,
        intern(sources[2])?,
    ])
}

#[cfg(test)]
fn record_union(
    record: &DisplayRecord,
    sources: [u32; 3],
) -> Result<BTreeMap<NaturalId, [f32; 3]>, TerrainError> {
    triangle_union(sources, |source| {
        record
            .materials()
            .vertex(source)
            .map(|items| items.iter().map(|item| (item.material(), item.weight())))
    })
}

#[cfg(test)]
fn constant_distribution(union: &BTreeMap<NaturalId, [f32; 3]>) -> bool {
    union.values().all(|weights| {
        weights[0].to_bits() == weights[1].to_bits() && weights[0].to_bits() == weights[2].to_bits()
    })
}

#[cfg(test)]
fn same_distribution(
    left: &BTreeMap<NaturalId, [f32; 3]>,
    right: &BTreeMap<NaturalId, [f32; 3]>,
) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|((left_id, left), (right_id, right))| {
                left_id == right_id && left.map(f32::to_bits) == right.map(f32::to_bits)
            })
}

fn next_identity(len: usize) -> Result<NonZeroU32, TerrainError> {
    u32::try_from(len)
        .ok()
        .and_then(|index| index.checked_add(1))
        .and_then(NonZeroU32::new)
        .ok_or(TerrainError::SizeOverflow)
}

fn identity_index(identity: NonZeroU32) -> Result<usize, TerrainError> {
    usize::try_from(identity.get() - 1).map_err(|_| TerrainError::SizeOverflow)
}

type VertexBits = ([u32; 3], [u32; 3], [u32; 2], [u32; 3], [u32; 2]);

/// 字段恰好对应标准 Mesh 的五个紧凑属性，repr(C) 让预算的大小不依赖 Rust 字段重排。
#[repr(C)]
#[derive(Clone, Copy)]
struct TerrainVertex {
    position: [f32; 3],
    normal: [f32; 3],
    span: [u32; 2],
    barycentric: [f32; 3],
    uv: [f32; 2],
}

impl TerrainVertex {
    fn bits(self) -> VertexBits {
        (
            self.position.map(f32::to_bits),
            self.normal.map(f32::to_bits),
            self.span,
            self.barycentric.map(f32::to_bits),
            self.uv.map(f32::to_bits),
        )
    }

    fn fingerprint(self, identity: Option<NonZeroU32>) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.bits().hash(&mut hasher);
        identity.hash(&mut hasher);
        hasher.finish()
    }
}

/// 属性数组本身是顶点事实，目录只持有哈希链，不再复制一份完整浮点顶点 key。
/// 首次出现顺序决定输出编号，哈希表的随机布局及碰撞不会影响结果或跨 seam 合并。
#[derive(Default)]
struct TerrainVertices {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    spans: Vec<[u32; 2]>,
    barycentrics: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
    buckets: HashMap<u64, NonZeroU32>,
    next: Vec<Option<NonZeroU32>>,
    identities: Vec<Option<NonZeroU32>>,
}

impl TerrainVertices {
    fn with_index_capacity(count: usize) -> Self {
        Self {
            indices: Vec::with_capacity(count),
            ..Self::default()
        }
    }

    fn vertex(&self, index: usize) -> TerrainVertex {
        TerrainVertex {
            position: self.positions[index],
            normal: self.normals[index],
            span: self.spans[index],
            barycentric: self.barycentrics[index],
            uv: self.uvs[index],
        }
    }

    fn push(
        &mut self,
        vertex: TerrainVertex,
        identity: Option<NonZeroU32>,
        budget: PackingBudget,
        influences: usize,
    ) -> Result<(), TerrainError> {
        if self.indices.len() >= budget.indices {
            return Err(TerrainError::InvalidMesh("索引数超出准备范围"));
        }
        let hash = vertex.fingerprint(identity);
        let mut candidate = self.buckets.get(&hash).copied();
        while let Some(previous) = candidate {
            let index = identity_index(previous)?;
            if self.identities[index] == identity && self.vertex(index).bits() == vertex.bits() {
                self.indices.push(previous.get() - 1);
                return Ok(());
            }
            candidate = self.next[index];
        }
        let count = self
            .positions
            .len()
            .checked_add(1)
            .ok_or(TerrainError::SizeOverflow)?;
        budget.check(count, influences)?;
        let index = next_identity(self.positions.len())?;
        self.positions.push(vertex.position);
        self.normals.push(vertex.normal);
        self.spans.push(vertex.span);
        self.barycentrics.push(vertex.barycentric);
        self.uvs.push(vertex.uv);
        self.identities.push(identity);
        self.next.push(self.buckets.get(&hash).copied());
        self.buckets.insert(hash, index);
        self.indices.push(index.get() - 1);
        Ok(())
    }

    fn blocks(
        &mut self,
        blocks: &mesh::BlockMesh,
        content: &ContentGpuAssets,
        budget: PackingBudget,
        influences: usize,
    ) -> Result<(), TerrainError> {
        for quad in blocks.quads() {
            let surface = quad.surface();
            if content.content().surface(surface).is_none() {
                return Err(TerrainError::InvalidContent("Cube 表面引用越界"));
            }
            let row = u32::try_from(surface.index()).map_err(|_| TerrainError::SizeOverflow)?;
            let [u, v] = quad.axes();
            let [width, height] = quad.size();
            let phase = texture_phase(blocks.key().origin().coords, quad.period());
            let rate = super::content::texture_rate(quad.period());
            let normal = IVec3::from_array(quad.face().normal()).as_vec3().to_array();
            let phase = phase.map(f64::from);
            let rate = f64::from(rate);
            for [du, dv] in [
                [0.0, 0.0],
                [width, 0.0],
                [width, height],
                [0.0, 0.0],
                [width, height],
                [0.0, height],
            ] {
                let mut position = quad.origin();
                position[u] += du;
                position[v] += dv;
                let uv = bevy_math::DVec2::new(
                    phase[u] + position[u] * rate,
                    phase[v] + position[v] * rate,
                )
                .as_vec2()
                .to_array();
                // span 长度零明确表示逐面 SurfaceId，绝不将 BlockId 当 NaturalId 查询。
                self.push(
                    TerrainVertex {
                        position: (DVec3::from_array(position) * CELL_EDGE_METERS)
                            .as_vec3()
                            .to_array(),
                        normal,
                        span: [row, 0],
                        barycentric: [0.0; 3],
                        uv,
                    },
                    None,
                    budget,
                    influences,
                )?;
            }
        }
        Ok(())
    }

    fn finish(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(ATTRIBUTE_MATERIAL_SPAN, self.spans)
        .with_inserted_attribute(ATTRIBUTE_BARYCENTRIC, self.barycentrics)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
        .with_inserted_indices(Indices::U32(self.indices))
    }
}

#[cfg(test)]
fn triangle_union<I>(
    sources: [u32; 3],
    mut mixtures: impl FnMut(u32) -> Option<I>,
) -> Result<BTreeMap<NaturalId, [f32; 3]>, TerrainError>
where
    I: IntoIterator<Item = (NaturalId, f32)>,
{
    let mut output = BTreeMap::<NaturalId, [f32; 3]>::new();
    for (corner, source) in sources.iter().enumerate() {
        let source = *source;
        let items = mixtures(source).ok_or(TerrainError::InvalidMixture { vertex: source })?;
        let mut total = 0.0_f64;
        for (id, weight) in items {
            if id.0 == 0 || !weight.is_finite() || weight < 0.0 {
                return Err(TerrainError::InvalidMixture { vertex: source });
            }
            total += f64::from(weight);
            if weight > 0.0 {
                output.entry(id).or_default()[corner] += weight;
            }
        }
        if (total - 1.0).abs() > 0.000_01 {
            return Err(TerrainError::InvalidMixture { vertex: source });
        }
    }
    Ok(output)
}

/// 先在整数域计算周期余数乘重复次数，转换时只剩一个有界周期内的相位。
fn texture_phase(origin: [i64; 3], period: TexturePeriod) -> [f32; 3] {
    let cells = i64::from(period.cells.get());
    let repeats = i64::from(period.repeats.get());
    // cells 为 u32、repeats 为 u16，余数乘积严格小于 2^48，不会溢出 i64。
    let remainder =
        origin.map(|coordinate| (coordinate.rem_euclid(cells) * repeats).rem_euclid(cells));
    (I64Vec3::from_array(remainder).as_dvec3() / f64::from(period.cells.get()))
        .as_vec3()
        .to_array()
}

fn material_parameter_bytes() -> Result<usize, TerrainError> {
    usize::try_from(StandardMaterialUniform::min_size().get())
        .map_err(|_| TerrainError::SizeOverflow)?
        .checked_add(size_of::<TerrainUniform>())
        .ok_or(TerrainError::SizeOverflow)
}

fn check_budget(required: usize, limit: usize) -> Result<(), TerrainError> {
    if required > limit {
        Err(TerrainError::Budget { required, limit })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU16, NonZeroU32, NonZeroU64};

    use super::*;

    fn approval(subscription: net::SubscriptionId, center: ChunkKey) -> net::InterestApproval {
        let request = net::InterestRequest::new(
            net::InterestVersion::new(NonZeroU64::MIN),
            center,
            8,
            2,
            4,
            3,
            net::InterestCapacity::new(128, 64, 256),
        );
        net::InterestApproval::from_request(subscription, request, 8, 4).unwrap()
    }

    fn packing_content() -> Arc<content::CompiledContent> {
        let source = content::PackSource::parse(
            &format!(r#"{{"format_version":{},"id":"test","dependencies":[]}}"#, content::SOURCE_FORMAT_VERSION),
            r#"[
                {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[120,140,160,255]}}},
                {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}},
                {"operation":"define","id":"test:a","definition":{"kind":"natural","appearance":{"sides":"test:surface","period":{"cells":7,"repeats":3},"projection_sharpness":4.0}}},
                {"operation":"define","id":"test:b","definition":{"kind":"natural","appearance":{"sides":"test:surface","period":{"cells":7,"repeats":3},"projection_sharpness":4.0}}}
            ]"#,
        ).unwrap();
        Arc::new(content::compile(&[source]).unwrap())
    }

    fn packing_snapshot(
        key: ChunkKey,
        run: world_state::WorldRun,
        content: &Arc<content::CompiledContent>,
        mixed: bool,
    ) -> world_state::ChunkSnapshot {
        use voxel::{ChunkData, NaturalSample, VoxelSample};
        let a = NonZeroU16::new(content.natural_id("test:a").unwrap().0).unwrap();
        let b = NonZeroU16::new(content.natural_id("test:b").unwrap().0).unwrap();
        let data = ChunkData::from_fn(|index| {
            let local = index.coords();
            let x = key.coords()[0] * 32 + i64::from(local[0]);
            let y = key.coords()[1] * 32 + i64::from(local[1]);
            let density = u8::try_from((128 + 4 * (2 * y + 1 - 17)).clamp(0, 255)).unwrap();
            VoxelSample {
                natural: NaturalSample::from_density(
                    density,
                    if mixed && x.rem_euclid(6) < 3 { b } else { a },
                ),
                ..VoxelSample::AIR
            }
        });
        world_state::ChunkSnapshot::baseline(
            run,
            key,
            world_state::GenerationId::from_hash(blake3::hash(b"packing-fixture")),
            content::ContentChunk::new(Arc::clone(content), data).unwrap(),
        )
    }

    fn packing_gpu(
        content: Arc<content::CompiledContent>,
        mode: ShadingMode,
    ) -> Arc<ContentGpuAssets> {
        let count = |value| std::num::NonZeroUsize::new(value).unwrap();
        let limits = super::super::ContentGpuLimits::new(
            count(1_000_000),
            count(1),
            &bevy_render::render_resource::WgpuLimits::default(),
        )
        .unwrap();
        Arc::new(
            ContentGpuAssets::plan(content, mode, &limits)
                .unwrap()
                .install(
                    &mut bevy_asset::Assets::default(),
                    &mut bevy_asset::Assets::default(),
                ),
        )
    }

    fn projection_fixture(mixed: bool) -> (crate::NaturalDisplay, Arc<ContentGpuAssets>) {
        use net::{
            BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId,
            SubscriptionId,
        };
        use replica::{Replica, ReplicaLimits};
        use space::SpaceId;
        use std::num::{NonZeroU64, NonZeroUsize};
        use world_state::{CommitPoint, RunEpoch, WorldId, WorldRun};

        let content = packing_content();
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(71)),
            epoch: RunEpoch::FIRST,
        };
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let keys: Vec<_> = (-1..=1)
            .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
            .map(|offset| root.checked_offset(offset).unwrap())
            .collect();
        let subscription =
            SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(72)), NonZeroU64::MIN);
        let batch = BatchId::new(subscription, NonZeroU64::MIN);
        let count = |value| NonZeroUsize::new(value).unwrap();
        let mut replica = Replica::new(
            run,
            Arc::clone(&content),
            subscription,
            ReplicaLimits {
                pending_batches: count(1),
                chunks_per_batch: count(27),
                staged_chunks: count(27),
                staged_bytes: count(32_000_000),
                rebuild_bytes: count(32_000_000),
                confirmed_chunks: count(27),
                confirmed_bytes: count(32_000_000),
                max_wait: std::time::Duration::from_secs(10),
            },
        );
        let now = std::time::Instant::now();
        replica
            .receive_control(
                ServerControl::Manifest(
                    BatchManifest::new(
                        batch,
                        BatchChange::Snapshot {
                            at: CommitPoint::baseline(run),
                        },
                        approval(subscription, root),
                        keys.clone(),
                    )
                    .unwrap(),
                ),
                now,
            )
            .unwrap();
        for key in keys {
            let snapshot = packing_snapshot(key, run, &content, mixed);
            replica
                .receive_chunk(
                    ChunkResult {
                        batch,
                        update: world_state::ChunkUpdate::full(snapshot),
                    },
                    now,
                )
                .unwrap();
        }
        let candidate = replica.prepare(now).unwrap().unwrap();
        replica.adopt(candidate, now).unwrap();
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        let mut display = crate::NaturalDisplay::new(
            run,
            pool,
            crate::DisplayLimits {
                max_targets: count(1),
                max_in_flight: count(1),
                max_input_bytes: count(32_000_000),
                max_meshes: count(1),
                max_mesh_bytes: count(32_000_000),
                max_build_bytes: count(32_000_000),
            },
        );
        display
            .set_targets(
                crate::DisplayGroupId(0),
                root,
                &[root],
                Arc::clone(replica.confirmed()),
            )
            .unwrap();
        await_projection(&mut display, root);
        (display, packing_gpu(content, ShadingMode::Content))
    }

    #[track_caller]
    fn await_projection(display: &mut crate::NaturalDisplay, root: ChunkKey) {
        let timeout = std::time::Duration::from_secs(10);
        let started = std::time::Instant::now();
        let origin = std::panic::Location::caller();
        let budget = crate::DisplayBudget {
            results: 1,
            requests: 1,
        };
        let mut history = std::collections::VecDeque::with_capacity(8);
        loop {
            display.advance(budget).unwrap_or_else(|error| {
                panic!(
                    "等待投影结果时推进失败：site={origin}, target={root:?}, elapsed={:?}, stats={:?}, issue={:?}, fault={:?}, error={error:?}, history={history:?}",
                    started.elapsed(),
                    display.stats(),
                    display.issue(root),
                    display.fault(),
                )
            });
            let elapsed = started.elapsed();
            if let Some(fault) = display.fault() {
                panic!(
                    "显示域已故障：site={origin}, target={root:?}, elapsed={elapsed:?}, fault={fault:?}, history={history:?}"
                );
            }
            if matches!(display.displayed(root), voxel::Lookup::Known(_)) {
                return;
            }
            assert!(
                elapsed < timeout,
                "投影结果未及时准备：site={origin}, target={root:?}, elapsed={elapsed:?}, timeout={timeout:?}, stats={:?}, issue={:?}, fault={:?}, history={history:?}",
                display.stats(),
                display.issue(root),
                display.fault(),
            );
            if history
                .back()
                .is_none_or(|(at, _)| elapsed.saturating_sub(*at) >= timeout / 8)
            {
                if history.len() == 8 {
                    history.pop_front();
                }
                history.push_back((
                    elapsed,
                    format!(
                        "stats={:?}, issue={:?}",
                        display.stats(),
                        display.issue(root),
                    ),
                ));
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn display_record(display: &crate::NaturalDisplay) -> &DisplayRecord {
        let key = ChunkKey::new(space::SpaceId(1), [0; 3]).unwrap();
        let voxel::Lookup::Known(record) = display.displayed(key) else {
            panic!("完整显示")
        };
        record
    }

    #[derive(Default)]
    struct ReferenceSpans {
        buckets: HashMap<u64, usize>,
        entries: Vec<([u32; 3], MaterialSpan, Option<usize>)>,
        influences: Vec<GpuInfluence>,
        union_builds: usize,
    }

    impl ReferenceSpans {
        fn intern(
            &mut self,
            sources: [u32; 3],
            record: &DisplayRecord,
            content: &ContentGpuAssets,
            vertices: usize,
            budget: PackingBudget,
        ) -> MaterialSpan {
            let union = record_union(record, sources).unwrap();
            self.union_builds += 1;
            let mut hasher = DefaultHasher::new();
            union.len().hash(&mut hasher);
            for (id, weights) in &union {
                id.hash(&mut hasher);
                weights.map(f32::to_bits).hash(&mut hasher);
            }
            let hash = hasher.finish();
            let mut previous = self.buckets.get(&hash).copied();
            while let Some(index) = previous {
                let (sources, span, next) = self.entries[index];
                let cached = record_union(record, sources).unwrap();
                self.union_builds += 1;
                if same_distribution(&union, &cached) {
                    return span;
                }
                previous = next;
            }
            let span = MaterialSpan {
                identity: next_identity(self.entries.len()).unwrap(),
                shader: reference_influences(
                    &union,
                    record,
                    content,
                    &mut self.influences,
                    vertices,
                    budget,
                ),
                constant: constant_distribution(&union),
            };
            self.entries
                .push((sources, span, self.buckets.get(&hash).copied()));
            self.buckets.insert(hash, self.entries.len() - 1);
            span
        }
    }

    fn reference_influences(
        union: &BTreeMap<NaturalId, [f32; 3]>,
        record: &DisplayRecord,
        content: &ContentGpuAssets,
        influences: &mut Vec<GpuInfluence>,
        vertices: usize,
        budget: PackingBudget,
    ) -> [u32; 2] {
        if content.mode != ShadingMode::Content {
            return [0; 2];
        }
        budget
            .check(vertices, influences.len() + union.len())
            .unwrap();
        let shader = [
            u32::try_from(influences.len()).unwrap(),
            u32::try_from(union.len()).unwrap(),
        ];
        influences.reserve_exact(union.len());
        for (&id, weights) in union {
            let row = content.material_row(id).unwrap();
            let phase = texture_phase(
                record.mesh().key().origin().coords,
                content.period(id).unwrap(),
            );
            influences.push(GpuInfluence {
                weights: Vec4::new(weights[0], weights[1], weights[2], 0.0),
                material: UVec4::new(row, 0, 0, 0),
                phase: Vec4::new(phase[0], phase[1], phase[2], 0.0),
            });
        }
        shader
    }

    fn reference_projection(
        record: &DisplayRecord,
        content: Arc<ContentGpuAssets>,
    ) -> PreparedTerrainMesh {
        let original = prepare_display_mesh(record.mesh()).unwrap();
        let positions = original
            .mesh()
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let normals = original
            .mesh()
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .unwrap()
            .as_float3()
            .unwrap();
        let indices: Vec<_> = original.mesh().indices().unwrap().iter().collect();
        let count = indices.len() + record.blocks().quads().len() * 6;
        let budget = PackingBudget::new(count, usize::MAX).unwrap();
        let mut output = TerrainVertices::with_index_capacity(count);
        let mut spans = ReferenceSpans::default();
        for triangle in indices.chunks_exact(3) {
            let sources =
                std::array::from_fn(|corner| original.source_vertices()[triangle[corner]]);
            let span = spans.intern(sources, record, &content, output.positions.len(), budget);
            for (corner, &index) in triangle.iter().enumerate() {
                let mut barycentric = [0.0; 3];
                barycentric[if span.constant { 0 } else { corner }] = 1.0;
                output
                    .push(
                        TerrainVertex {
                            position: positions[index],
                            normal: normals[index],
                            span: span.shader,
                            barycentric,
                            uv: [0.0; 2],
                        },
                        Some(span.identity),
                        budget,
                        spans.influences.len(),
                    )
                    .unwrap();
            }
        }
        output
            .blocks(record.blocks(), &content, budget, spans.influences.len())
            .unwrap();
        if spans.influences.is_empty() {
            spans.influences.push(GpuInfluence::default());
        }
        let mesh = output.finish();
        let bytes = mesh.get_vertex_buffer_size()
            + mesh.get_index_buffer_bytes().unwrap().len()
            + spans.influences.len() * size_of::<GpuInfluence>()
            + material_parameter_bytes().unwrap();
        PreparedTerrainMesh {
            key: original.key(),
            mesh,
            influences: spans.influences,
            content,
            bytes,
        }
    }

    fn assert_projection_bits(actual: &PreparedTerrainMesh, expected: &PreparedTerrainMesh) {
        use bevy_mesh::VertexAttributeValues;
        for attribute in [
            Mesh::ATTRIBUTE_POSITION,
            Mesh::ATTRIBUTE_NORMAL,
            Mesh::ATTRIBUTE_UV_0,
            ATTRIBUTE_MATERIAL_SPAN,
            ATTRIBUTE_BARYCENTRIC,
        ] {
            match (
                actual.mesh.attribute(attribute).unwrap(),
                expected.mesh.attribute(attribute).unwrap(),
            ) {
                (VertexAttributeValues::Float32x3(a), VertexAttributeValues::Float32x3(b)) => {
                    assert_eq!(
                        a.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>(),
                        b.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>()
                    );
                }
                (VertexAttributeValues::Float32x2(a), VertexAttributeValues::Float32x2(b)) => {
                    assert_eq!(
                        a.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>(),
                        b.iter().map(|v| v.map(f32::to_bits)).collect::<Vec<_>>()
                    );
                }
                (VertexAttributeValues::Uint32x2(a), VertexAttributeValues::Uint32x2(b)) => {
                    assert_eq!(a, b);
                }
                _ => panic!("标准属性类型应保持"),
            }
        }
        assert_eq!(actual.mesh.indices(), expected.mesh.indices());
        assert_eq!(
            bytemuck::cast_slice::<GpuInfluence, u8>(&actual.influences),
            bytemuck::cast_slice::<GpuInfluence, u8>(&expected.influences)
        );
        assert_eq!(actual.asset_bytes(), expected.asset_bytes());
    }

    // 三种自然表示、常量与混合场、两种着色模式的全部输出位模式均保持原投影。
    #[test]
    fn canonical_projection_matches_reference_for_all_display_and_shading_modes() {
        for mixed in [false, true] {
            let (mut display, gpu) = projection_fixture(mixed);
            for mode in [
                crate::NaturalView::default(),
                crate::NaturalView::RawCubes,
                crate::NaturalView::Surface(mesh::NaturalMethod::MarchingCubes),
            ] {
                display.set_mode(mode).unwrap();
                await_projection(
                    &mut display,
                    ChunkKey::new(space::SpaceId(1), [0; 3]).unwrap(),
                );
                for shading in [ShadingMode::Content, ShadingMode::Geometry] {
                    let content = packing_gpu(Arc::clone(gpu.content()), shading);
                    let record = display_record(&display);
                    let actual =
                        prepare_terrain_mesh(record, Arc::clone(&content), usize::MAX).unwrap();
                    let expected = reference_projection(record, content);
                    assert_projection_bits(&actual, &expected);
                }
            }
            assert!(display.shutdown().wait().unwrap().fault.is_none());
        }
    }

    fn assert_projected_distribution(record: &DisplayRecord, prepared: &PreparedTerrainMesh) {
        use bevy_mesh::VertexAttributeValues;
        let original = prepare_display_mesh(record.mesh()).unwrap();
        let positions = original
            .mesh()
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let original_indices: Vec<_> = original.mesh().indices().unwrap().iter().collect();
        let indices: Vec<_> = prepared.mesh.indices().unwrap().iter().collect();
        let actual_positions = prepared
            .mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let VertexAttributeValues::Uint32x2(spans) =
            prepared.mesh.attribute(ATTRIBUTE_MATERIAL_SPAN).unwrap()
        else {
            panic!("区间属性")
        };
        let VertexAttributeValues::Float32x3(barycentrics) =
            prepared.mesh.attribute(ATTRIBUTE_BARYCENTRIC).unwrap()
        else {
            panic!("重心属性")
        };
        assert_eq!(indices.len(), original_indices.len());
        for (source_triangle, triangle) in original_indices
            .chunks_exact(3)
            .zip(indices.chunks_exact(3))
        {
            let sources =
                std::array::from_fn(|corner| original.source_vertices()[source_triangle[corner]]);
            let union = record_union(record, sources).unwrap();
            let [begin, count] = spans[triangle[0]];
            let begin = usize::try_from(begin).unwrap();
            let count = usize::try_from(count).unwrap();
            assert_eq!(count, union.len());
            for corner in 0..3 {
                assert_eq!(
                    actual_positions[triangle[corner]].map(f32::to_bits),
                    positions[source_triangle[corner]].map(f32::to_bits)
                );
                assert_eq!(spans[triangle[corner]], spans[triangle[0]]);
            }
            for ((&id, weights), influence) in
                union.iter().zip(&prepared.influences[begin..begin + count])
            {
                assert_eq!(
                    influence.material.x,
                    prepared.content.material_row(id).unwrap()
                );
                for point in [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.25, 0.5, 0.25],
                    [0.5, 0.25, 0.25],
                ] {
                    let mut basis = [0.0; 3];
                    for corner in 0..3 {
                        for (axis, value) in basis.iter_mut().enumerate() {
                            *value +=
                                point[corner] * f64::from(barycentrics[triangle[corner]][axis]);
                        }
                    }
                    let actual = basis
                        .into_iter()
                        .zip(influence.weights.to_array())
                        .map(|(weight, value)| weight * f64::from(value))
                        .sum::<f64>();
                    let expected = point
                        .into_iter()
                        .zip(weights)
                        .map(|(weight, &value)| weight * f64::from(value))
                        .sum::<f64>();
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
    }

    // 用真实单材质和变化混合场核对完整插值、两模式同构及压缩后的精确预算。
    #[test]
    fn preserves_real_mixture_interpolation_and_exact_packed_budget() {
        for mixed in [false, true] {
            let (display, content) = projection_fixture(mixed);
            let record = display_record(&display);
            let prepared = prepare_terrain_mesh(record, Arc::clone(&content), usize::MAX).unwrap();
            assert_projected_distribution(record, &prepared);
            let geometry = prepare_terrain_mesh(
                record,
                packing_gpu(Arc::clone(content.content()), ShadingMode::Geometry),
                usize::MAX,
            )
            .unwrap();
            for attribute in [
                Mesh::ATTRIBUTE_POSITION,
                Mesh::ATTRIBUTE_NORMAL,
                Mesh::ATTRIBUTE_UV_0,
                ATTRIBUTE_BARYCENTRIC,
            ] {
                assert_eq!(
                    prepared.mesh.attribute(attribute),
                    geometry.mesh.attribute(attribute)
                );
            }
            assert_eq!(prepared.mesh.indices(), geometry.mesh.indices());
            assert_eq!(geometry.influences.len(), 1);
            let count = prepared.mesh.indices().unwrap().len();
            assert!(prepared.mesh.count_vertices() < count);
            if !mixed {
                assert_eq!(prepared.influences.len(), 1);
                assert!(prepared.mesh.count_vertices() * 4 < count);
            }
            let required = prepared.asset_bytes();
            assert_eq!(
                required,
                prepared.mesh.get_vertex_buffer_size()
                    + prepared.mesh.get_index_buffer_bytes().unwrap().len()
                    + prepared.influences.len() * size_of::<GpuInfluence>()
                    + material_parameter_bytes().unwrap()
            );
            let exact = prepare_terrain_mesh(record, Arc::clone(&content), required).unwrap();
            assert_eq!(exact.asset_bytes(), required);
            assert_eq!(
                bytemuck::cast_slice::<GpuInfluence, u8>(&exact.influences),
                bytemuck::cast_slice::<GpuInfluence, u8>(&prepared.influences)
            );
            assert_eq!(
                prepare_terrain_mesh(record, content, required - 1).err(),
                Some(TerrainError::Budget {
                    required,
                    limit: required - 1
                })
            );
            assert!(display.shutdown().wait().unwrap().fault.is_none());
        }
    }

    // 三身份区间区分完整有序材料场，重复准备不受哈希表布局影响。
    #[test]
    fn verifies_canonical_spans_and_keeps_packing_deterministic() {
        let (display, content) = projection_fixture(true);
        let record = display_record(&display);
        let geometry = record.mesh().surface().unwrap().geometry();
        let first: [u32; 3] = geometry.indices()[..3].try_into().unwrap();
        let first_union = record_union(record, first).unwrap();
        let second: [u32; 3] = geometry
            .indices()
            .chunks_exact(3)
            .map(|triangle| triangle.try_into().unwrap())
            .find(|&triangle| {
                !same_distribution(&first_union, &record_union(record, triangle).unwrap())
            })
            .unwrap();
        let second_union = record_union(record, second).unwrap();
        let budget = PackingBudget::new(6, usize::MAX).unwrap();
        let mut cache = MaterialSpans::default();
        let mut distributions = SourceDistributions::default();
        let first = record_distributions(record, first, &mut distributions).unwrap();
        let second = record_distributions(record, second, &mut distributions).unwrap();
        let original = cache
            .intern(first, &distributions, record, &content, 0, budget)
            .unwrap();
        let different = cache
            .intern(second, &distributions, record, &content, 0, budget)
            .unwrap();
        assert_ne!(different.identity, original.identity);
        assert_eq!(
            cache
                .intern(second, &distributions, record, &content, 0, budget)
                .unwrap()
                .identity,
            different.identity
        );
        assert_eq!(
            cache.influences.len(),
            first_union.len() + second_union.len()
        );
        let first = prepare_terrain_mesh(record, Arc::clone(&content), usize::MAX).unwrap();
        let second = prepare_terrain_mesh(record, content, usize::MAX).unwrap();
        for attribute in [
            Mesh::ATTRIBUTE_POSITION,
            Mesh::ATTRIBUTE_NORMAL,
            Mesh::ATTRIBUTE_UV_0,
            ATTRIBUTE_MATERIAL_SPAN,
            ATTRIBUTE_BARYCENTRIC,
        ] {
            assert_eq!(
                first.mesh.attribute(attribute),
                second.mesh.attribute(attribute)
            );
        }
        assert_eq!(first.mesh.indices(), second.mesh.indices());
        assert_eq!(
            bytemuck::cast_slice::<GpuInfluence, u8>(&first.influences),
            bytemuck::cast_slice::<GpuInfluence, u8>(&second.influences)
        );
        assert!(display.shutdown().wait().unwrap().fault.is_none());
    }

    fn projection_workload(record: &DisplayRecord, content: &ContentGpuAssets) -> String {
        let original = prepare_display_mesh(record.mesh()).unwrap();
        let indices: Vec<_> = original.mesh().indices().unwrap().iter().collect();
        let budget = PackingBudget::new(indices.len(), usize::MAX).unwrap();
        let mut pool = SourceDistributions::default();
        let mut spans = MaterialSpans::default();
        let mut reference = ReferenceSpans::default();
        for triangle in indices.chunks_exact(3) {
            let sources =
                std::array::from_fn(|corner| original.source_vertices()[triangle[corner]]);
            let ids = record_distributions(record, sources, &mut pool).unwrap();
            let actual = spans
                .intern(ids, &pool, record, content, 0, budget)
                .unwrap();
            let expected = reference.intern(sources, record, content, 0, budget);
            assert_eq!(actual.identity, expected.identity);
            assert_eq!(actual.shader, expected.shader);
            assert_eq!(actual.constant, expected.constant);
        }
        assert_eq!(
            bytemuck::cast_slice::<GpuInfluence, u8>(&spans.influences),
            bytemuck::cast_slice::<GpuInfluence, u8>(&reference.influences)
        );
        format!(
            "triangles={} source_visits={} source_counts={:?} source_capacities={:?} spans={} span_capacity={} span_item_bytes={} old_union_builds={}",
            indices.len() / 3,
            indices.len(),
            pool.counts(),
            pool.capacities(),
            spans.entries.len(),
            spans.entries.capacity(),
            size_of::<([DistributionId; 3], MaterialSpan)>(),
            reference.union_builds
        )
    }

    // 冻结输入构造放在计时外，以原完整并集算法比较一次 prepare 的工作量和重复样本。
    #[test]
    #[ignore = "使用优化构建单独采集材料打包成本"]
    fn canonical_material_projection_local_measurement() {
        use std::{hint::black_box, time::Instant};
        for mixed in [false, true] {
            let (display, content) = projection_fixture(mixed);
            let record = display_record(&display);
            let actual = prepare_terrain_mesh(record, Arc::clone(&content), usize::MAX).unwrap();
            let expected = reference_projection(record, Arc::clone(&content));
            assert_projection_bits(&actual, &expected);
            eprintln!(
                "materials mixed={mixed} {}",
                projection_workload(record, &content)
            );
            for sample in 0..7 {
                let start = Instant::now();
                for _ in 0..10 {
                    black_box(
                        prepare_terrain_mesh(black_box(record), Arc::clone(&content), usize::MAX)
                            .unwrap(),
                    );
                }
                let canonical = start.elapsed().as_secs_f64() * 100.0;
                let start = Instant::now();
                for _ in 0..10 {
                    black_box(reference_projection(
                        black_box(record),
                        Arc::clone(&content),
                    ));
                }
                let reference = start.elapsed().as_secs_f64() * 100.0;
                eprintln!(
                    "materials mixed={mixed} sample={sample} canonical_pack_ms={canonical:.4} reference_pack_ms={reference:.4} asset_bytes={}",
                    actual.asset_bytes()
                );
            }
            assert!(display.shutdown().wait().unwrap().fault.is_none());
        }
    }

    // 规范源三路归并与原并集逐材料逐系数位模式一致，覆盖重复项、正负零及全材料集合。
    #[test]
    fn canonical_triangle_matches_reference_with_ordered_duplicate_accumulation() {
        let half_ulp = 2.0_f32.powi(-25);
        let mut mixtures = vec![vec![
            (NaturalId(1), 0.5),
            (NaturalId(1), half_ulp),
            (NaturalId(1), half_ulp),
            (NaturalId(1), 0.5 - 2.0 * half_ulp),
            (NaturalId(2), -0.0),
            (NaturalId(3), 0.0),
        ]];
        for source in 0..63_u16 {
            let values: Vec<_> = (0..21_u16)
                .map(|index| (source * 13 + index * 7) % 23 + 1)
                .collect();
            let total: f32 = values.iter().map(|&value| f32::from(value)).sum();
            mixtures.push(
                values
                    .iter()
                    .enumerate()
                    .map(|(i, &value)| {
                        (
                            NaturalId(u16::try_from(i % 7).unwrap() + 1),
                            f32::from(value) / total,
                        )
                    })
                    .collect(),
            );
        }
        for source in 0..3_u16 {
            mixtures.push(
                (0..7_u16)
                    .map(|i| (NaturalId(source * 7 + i + 1), 1.0 / 7.0))
                    .collect(),
            );
        }
        let mut pool = SourceDistributions::default();
        let ids: Vec<_> = mixtures
            .iter()
            .enumerate()
            .map(|(source, items)| {
                pool.intern(u32::try_from(source).unwrap(), || {
                    Some(items.iter().copied())
                })
                .unwrap()
            })
            .collect();
        let triangles = (0..64_u32)
            .map(|i| [i, (i + 1) % 64, (i + 17) % 64])
            .chain([[0; 3], [64, 65, 66], [1, 1, 2], [1, 2, 1]]);
        for sources in triangles {
            let reference = triangle_union(sources, |source| {
                Some(mixtures[usize::try_from(source).unwrap()].iter().copied())
            })
            .unwrap();
            let actual: BTreeMap<_, _> = pool
                .union(sources.map(|source| ids[usize::try_from(source).unwrap()]))
                .unwrap()
                .collect();
            assert!(same_distribution(&actual, &reference));
        }
        let constant: Vec<_> = pool.union([ids[0]; 3]).unwrap().collect();
        assert_eq!(
            constant[0].1.map(f32::to_bits),
            [1.0_f32.next_down().to_bits(); 3]
        );
        assert_eq!(pool.union([ids[64], ids[65], ids[66]]).unwrap().count(), 21);
    }

    fn vertex() -> TerrainVertex {
        TerrainVertex {
            position: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            span: [0, 1],
            barycentric: [1.0, 0.0, 0.0],
            uv: [0.0; 2],
        }
    }

    // 顶点只在完整属性位模式和材料语义都相同时共享，保留所有 seam。
    #[test]
    fn shares_vertices_only_when_all_attributes_and_semantic_seams_match() {
        let original = vertex();
        let mut variants = [original; 5];
        variants[0].position[0] = f32::from_bits(1);
        variants[1].normal[1] = -1.0;
        variants[2].span[0] = 1;
        variants[3].barycentric = [0.0, 1.0, 0.0];
        variants[4].uv[0] = -0.0;
        let mut output = TerrainVertices::default();
        let budget = PackingBudget::new(9, usize::MAX).unwrap();
        let identity = NonZeroU32::new(1);
        for point in [original, original].into_iter().chain(variants) {
            output.push(point, identity, budget, 1).unwrap();
        }
        output
            .push(original, NonZeroU32::new(2), budget, 1)
            .unwrap();
        output.push(original, None, budget, 1).unwrap();
        assert_eq!(output.positions.len(), 8);
        assert_eq!(output.indices, [0, 0, 1, 2, 3, 4, 5, 6, 7]);
    }

    // 哈希碰撞必须继续核对全部属性，不能把指纹当作身份。
    #[test]
    fn checks_vertex_hash_collisions_against_complete_attributes() {
        let original = vertex();
        let mut changed = original;
        changed.uv[0] = 0.25;
        let mut output = TerrainVertices::default();
        let budget = PackingBudget::new(3, usize::MAX).unwrap();
        output.push(original, None, budget, 1).unwrap();
        output
            .buckets
            .insert(changed.fingerprint(None), NonZeroU32::new(1).unwrap());
        output.push(changed, None, budget, 1).unwrap();
        output.push(changed, None, budget, 1).unwrap();
        assert_eq!(output.indices, [0, 1, 1]);
        assert_eq!(output.positions.len(), 2);
    }

    // 按实际唯一顶点和完整索引收费，差一个字节时在新增前拒绝。
    #[test]
    fn charges_unique_vertices_and_all_indices_before_growing() {
        let mut triangle = [vertex(); 3];
        triangle[1].position[0] = 1.0;
        triangle[2].position[2] = 1.0;
        let parameters = material_parameter_bytes().unwrap();
        let required = parameters
            + 6 * size_of::<u32>()
            + 3 * size_of::<TerrainVertex>()
            + size_of::<GpuInfluence>();
        let budget = PackingBudget::new(6, required).unwrap();
        let mut output = TerrainVertices::default();
        for point in triangle.into_iter().cycle().take(6) {
            output.push(point, None, budget, 1).unwrap();
        }
        assert_eq!(output.indices, [0, 1, 2, 0, 1, 2]);
        let mesh = output.finish();
        assert_eq!(
            mesh.get_vertex_buffer_size(),
            3 * size_of::<TerrainVertex>()
        );
        assert_eq!(
            mesh.get_index_buffer_bytes().unwrap().len(),
            6 * size_of::<u32>()
        );
        let mut limited = TerrainVertices::default();
        let budget = PackingBudget::new(6, required - 1).unwrap();
        limited.push(triangle[0], None, budget, 1).unwrap();
        limited.push(triangle[1], None, budget, 1).unwrap();
        assert_eq!(
            limited.push(triangle[2], None, budget, 1),
            Err(TerrainError::Budget {
                required,
                limit: required - 1
            })
        );
        assert_eq!(limited.positions.len(), 2);
        assert_eq!(limited.indices.len(), 2);
    }

    // 常量场要求完整分布的三个角逐位相同，不吞掉一位系数变化。
    #[test]
    fn recognizes_constant_fields_without_ignoring_coefficient_bits() {
        let uniform = BTreeMap::from([(NaturalId(1), [0.25; 3]), (NaturalId(2), [0.75; 3])]);
        assert!(constant_distribution(&uniform));
        let mut varying = uniform.clone();
        varying.get_mut(&NaturalId(2)).unwrap()[1] = 0.75_f32.next_up();
        assert!(!constant_distribution(&varying));
        assert!(!same_distribution(&uniform, &varying));
        assert!(!same_distribution(
            &uniform,
            &BTreeMap::from([(NaturalId(3), [0.25; 3]), (NaturalId(2), [0.75; 3])])
        ));
    }

    // 三角形材料并集保留不同顶点集合与完整身份而不截取四项。
    #[test]
    fn triangle_union_preserves_all_material_ids_and_vertex_weights() {
        let union = triangle_union([0, 1, 2], |vertex| {
            Some(
                (0..7)
                    .map(|index| {
                        (
                            NaturalId(u16::try_from(vertex * 7 + index + 1).unwrap()),
                            1.0 / 7.0,
                        )
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .unwrap();
        assert_eq!(union.len(), 21);
        for (&id, weights) in &union {
            let corner = usize::from((id.0 - 1) / 7);
            for (index, &weight) in weights.iter().enumerate() {
                let expected = if index == corner { 1.0_f32 / 7.0 } else { 0.0 };
                assert_eq!(weight.to_bits(), expected.to_bits());
            }
        }
    }

    // 同一材料的槽位顺序不影响跨顶点权重归属。
    #[test]
    fn material_slot_order_preserves_cross_vertex_weight_ownership() {
        let union = triangle_union([0, 1, 2], |vertex| {
            Some(if vertex == 1 {
                vec![(NaturalId(2), 0.75), (NaturalId(1), 0.25)]
            } else {
                vec![(NaturalId(1), 0.75), (NaturalId(2), 0.25)]
            })
        })
        .unwrap();
        assert_eq!(
            union[&NaturalId(1)].map(f32::to_bits),
            [0.75_f32, 0.25, 0.75].map(f32::to_bits)
        );
        assert_eq!(
            union[&NaturalId(2)].map(f32::to_bits),
            [0.25_f32, 0.75, 0.25].map(f32::to_bits)
        );
    }

    // 原始格盒单材料保留真实编号及三个角上的单位权重。
    #[test]
    fn single_raw_material_preserves_its_id_and_unit_corner_weights() {
        let union = triangle_union([2, 3, 4], |_| Some(vec![(NaturalId(65535), 1.0)])).unwrap();
        assert_eq!(
            union.into_iter().collect::<Vec<_>>(),
            [(NaturalId(65535), [1.0; 3])]
        );
    }

    // 非法或未归一化材料分布明确拒绝。
    #[test]
    fn rejects_invalid_or_unnormalized_material_distributions() {
        for weight in [f32::NAN, f32::INFINITY, -1.0, 0.0, 0.5] {
            assert!(triangle_union([0, 1, 2], |_| Some(vec![(NaturalId(1), weight)])).is_err());
        }
        assert!(triangle_union([0, 1, 2], |_| Some(vec![(NaturalId(0), 1.0)])).is_err());
    }

    // 周期七在负坐标与i64两端使用整数余数而不依赖相机锚点。
    #[test]
    fn period_seven_phase_uses_integer_residues_at_negative_and_extreme_origins() {
        let period = TexturePeriod {
            cells: NonZeroU32::new(7).unwrap(),
            repeats: NonZeroU16::new(3).unwrap(),
        };
        for origin in [i64::MIN + 256, -32, 0, 32, i64::MAX - 256] {
            let phase = texture_phase([origin; 3], period);
            let expected =
                f64::from(u32::try_from((i128::from(origin) * 3).rem_euclid(7)).unwrap()) / 7.0;
            assert!(
                phase
                    .into_iter()
                    .all(|value| (f64::from(value) - expected).abs() < 0.000_000_1)
            );
            let next = texture_phase([origin + 32; 3], period);
            let before = (f64::from(phase[0]) + 32.0 * 3.0 / 7.0).rem_euclid(1.0);
            let difference = (before - f64::from(next[0])).abs();
            assert!(difference.min((1.0 - difference).abs()) < 0.000_001);
        }
    }
}
