use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    mem::size_of,
    num::NonZeroU32,
};

use bevy_asset::RenderAssetUsages;
use bevy_math::{DVec3, I64Vec3, IVec3, UVec4, Vec4};
use bevy_mesh::{Indices, Mesh, PrimitiveTopology, VertexAttributeValues};
use bevy_pbr::StandardMaterialUniform;
use bevy_render::render_resource::ShaderType;
use content::TexturePeriod;
use space::CELL_EDGE_METERS;

use terrain_display::DisplayRecord;

use super::{
    ShadingMode, TerrainError, TerrainInfluence, TerrainUniform,
    distributions::{DistributionId, SourceDistributions},
    layout::TerrainLayout,
    mesh::{ATTRIBUTE_BARYCENTRIC, ATTRIBUTE_MATERIAL_SPAN},
    texture::texture_rate,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum IndexFormat {
    U16,
    U32,
}

impl IndexFormat {
    pub(super) fn for_index_count(index_count: usize) -> Self {
        if index_count <= usize::from(u16::MAX) + 1 {
            Self::U16
        } else {
            Self::U32
        }
    }

    const fn element_bytes(self) -> usize {
        match self {
            Self::U16 => size_of::<u16>(),
            Self::U32 => size_of::<u32>(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PackingBudget {
    pub(super) indices: usize,
    pub(super) index_format: IndexFormat,
    pub(super) parameters: usize,
    limit: usize,
}

impl PackingBudget {
    pub(super) fn new(indices: usize, limit: usize) -> Result<Self, TerrainError> {
        Ok(Self {
            indices,
            index_format: IndexFormat::for_index_count(indices),
            parameters: material_parameter_bytes()?,
            limit,
        })
    }

    pub(super) fn required(
        self,
        vertices: usize,
        influences: usize,
    ) -> Result<usize, TerrainError> {
        self.indices
            .checked_mul(self.index_format.element_bytes())
            .and_then(|bytes| bytes.checked_add(vertices.checked_mul(size_of::<TerrainVertex>())?))
            .and_then(|bytes| {
                bytes.checked_add(
                    influences
                        .max(1)
                        .checked_mul(size_of::<TerrainInfluence>())?,
                )
            })
            .and_then(|bytes| bytes.checked_add(self.parameters))
            .ok_or(TerrainError::SizeOverflow)
    }

    pub(super) fn check(self, vertices: usize, influences: usize) -> Result<(), TerrainError> {
        check_budget(self.required(vertices, influences)?, self.limit)
    }
}

#[derive(Clone, Copy)]
pub(super) struct MaterialSpan {
    pub(super) identity: NonZeroU32,
    pub(super) shader: [u32; 2],
    pub(super) constant: bool,
}

/// 完整有序三身份作为键，HashMap 的精确判等覆盖哈希碰撞；命中不重建代表并集。
#[derive(Default)]
pub(super) struct MaterialSpans {
    pub(super) entries: HashMap<[DistributionId; 3], MaterialSpan>,
    pub(super) influences: Vec<TerrainInfluence>,
}

impl MaterialSpans {
    pub(super) fn intern(
        &mut self,
        identities: [DistributionId; 3],
        distributions: &SourceDistributions,
        record: &DisplayRecord,
        layout: &TerrainLayout,
        vertices: usize,
        budget: PackingBudget,
    ) -> Result<MaterialSpan, TerrainError> {
        if let Some(&span) = self.entries.get(&identities) {
            return Ok(span);
        }
        let identity = next_identity(self.entries.len())?;
        let mut shader = [0; 2];
        if layout.mode() == ShadingMode::Content {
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
                let row = layout.material_row(id)?;
                let phase = texture_phase(record.mesh().key().origin().coords, layout.period(id)?);
                self.influences.push(TerrainInfluence {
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

    pub(super) fn into_influences(mut self) -> Vec<TerrainInfluence> {
        if self.influences.is_empty() {
            self.influences.push(TerrainInfluence::default());
        }
        self.influences
    }
}

pub(super) fn record_distributions(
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

pub(super) fn next_identity(len: usize) -> Result<NonZeroU32, TerrainError> {
    u32::try_from(len)
        .ok()
        .and_then(|index| index.checked_add(1))
        .and_then(NonZeroU32::new)
        .ok_or(TerrainError::SizeOverflow)
}

fn identity_index(identity: NonZeroU32) -> Result<usize, TerrainError> {
    usize::try_from(identity.get() - 1).map_err(|_| TerrainError::SizeOverflow)
}

/// 自然曲面顶点只来自三个角之一，硬几何不参与自然材料混合。
/// Unorm8 在顶点获取时把两个端点精确还原为 0.0 与 1.0，第四分量恒为零。
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Barycentric([u8; 4]);

impl Barycentric {
    pub(super) const UNUSED: Self = Self([0; 4]);
    pub(super) const CORNERS: [Self; 3] = [
        Self([255, 0, 0, 0]),
        Self([0, 255, 0, 0]),
        Self([0, 0, 255, 0]),
    ];
}

type VertexBits = ([u32; 3], [u32; 3], [u32; 2], Barycentric, [u32; 2]);

/// 字段恰好对应标准 Mesh 的五个紧凑属性，repr(C) 让预算的大小不依赖 Rust 字段重排。
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TerrainVertex {
    pub(super) position: [f32; 3],
    pub(super) normal: [f32; 3],
    pub(super) span: [u32; 2],
    pub(super) barycentric: Barycentric,
    pub(super) uv: [f32; 2],
}

impl TerrainVertex {
    fn bits(self) -> VertexBits {
        (
            self.position.map(f32::to_bits),
            self.normal.map(f32::to_bits),
            self.span,
            self.barycentric,
            self.uv.map(f32::to_bits),
        )
    }

    pub(super) fn fingerprint(self, identity: Option<NonZeroU32>) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.bits().hash(&mut hasher);
        identity.hash(&mut hasher);
        hasher.finish()
    }
}

/// 属性数组本身是顶点事实，目录只持有哈希链，不再复制一份完整浮点顶点 key。
/// 首次出现顺序决定输出编号，哈希表的随机布局及碰撞不会影响结果或跨 seam 合并。
enum PackedIndices {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl PackedIndices {
    fn with_capacity(format: IndexFormat, capacity: usize) -> Self {
        match format {
            IndexFormat::U16 => Self::U16(Vec::with_capacity(capacity)),
            IndexFormat::U32 => Self::U32(Vec::with_capacity(capacity)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::U16(indices) => indices.len(),
            Self::U32(indices) => indices.len(),
        }
    }

    fn push(&mut self, index: u32) -> Result<(), TerrainError> {
        match self {
            Self::U16(indices) => indices.push(
                u16::try_from(index)
                    .map_err(|_| TerrainError::InvalidMesh("u16 索引超出可表示范围"))?,
            ),
            Self::U32(indices) => indices.push(index),
        }
        Ok(())
    }

    fn finish(self) -> Indices {
        match self {
            Self::U16(indices) => Indices::U16(indices),
            Self::U32(indices) => Indices::U32(indices),
        }
    }
}

pub(super) struct TerrainVertices {
    pub(super) positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    spans: Vec<[u32; 2]>,
    barycentrics: Vec<[u8; 4]>,
    uvs: Vec<[f32; 2]>,
    indices: PackedIndices,
    pub(super) buckets: HashMap<u64, NonZeroU32>,
    next: Vec<Option<NonZeroU32>>,
    identities: Vec<Option<NonZeroU32>>,
}

impl Default for TerrainVertices {
    fn default() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            spans: Vec::new(),
            barycentrics: Vec::new(),
            uvs: Vec::new(),
            indices: PackedIndices::with_capacity(IndexFormat::U32, 0),
            buckets: HashMap::new(),
            next: Vec::new(),
            identities: Vec::new(),
        }
    }
}

impl TerrainVertices {
    pub(super) fn with_index_capacity(count: usize, format: IndexFormat) -> Self {
        Self {
            indices: PackedIndices::with_capacity(format, count),
            ..Self::default()
        }
    }

    pub(super) fn push_index(&mut self, index: u32) -> Result<(), TerrainError> {
        self.indices.push(index)
    }

    #[cfg(test)]
    pub(super) fn index_count(&self) -> usize {
        self.indices.len()
    }

    fn vertex(&self, index: usize) -> TerrainVertex {
        TerrainVertex {
            position: self.positions[index],
            normal: self.normals[index],
            span: self.spans[index],
            barycentric: Barycentric(self.barycentrics[index]),
            uv: self.uvs[index],
        }
    }

    pub(super) fn push(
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
                self.push_index(previous.get() - 1)?;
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
        self.barycentrics.push(vertex.barycentric.0);
        self.uvs.push(vertex.uv);
        self.identities.push(identity);
        self.next.push(self.buckets.get(&hash).copied());
        self.buckets.insert(hash, index);
        self.push_index(index.get() - 1)
    }

    pub(super) fn blocks(
        &mut self,
        blocks: &mesh::BlockMesh,
        layout: &TerrainLayout,
        budget: PackingBudget,
        influences: usize,
    ) -> Result<(), TerrainError> {
        for quad in blocks.quads() {
            let surface = quad.surface();
            if layout.content().surface(surface).is_none() {
                return Err(TerrainError::InvalidContent("Cube 表面引用越界"));
            }
            let row = u32::try_from(surface.index()).map_err(|_| TerrainError::SizeOverflow)?;
            let [u, v] = quad.axes();
            let [width, height] = quad.size();
            let phase = texture_phase(blocks.key().origin().coords, quad.period());
            let rate = texture_rate(quad.period());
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
                        barycentric: Barycentric::UNUSED,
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

    pub(super) fn finish(self) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals)
        .with_inserted_attribute(ATTRIBUTE_MATERIAL_SPAN, self.spans)
        .with_inserted_attribute(
            ATTRIBUTE_BARYCENTRIC,
            VertexAttributeValues::Unorm8x4(self.barycentrics),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, self.uvs)
        .with_inserted_indices(self.indices.finish())
    }
}

/// 先在整数域计算周期余数乘重复次数，转换时只剩一个有界周期内的相位。
pub(super) fn texture_phase(origin: [i64; 3], period: TexturePeriod) -> [f32; 3] {
    let cells = i64::from(period.cells.get());
    let repeats = i64::from(period.repeats.get());
    // cells 为 u32、repeats 为 u16，余数乘积严格小于 2^48，不会溢出 i64。
    let remainder =
        origin.map(|coordinate| (coordinate.rem_euclid(cells) * repeats).rem_euclid(cells));
    (I64Vec3::from_array(remainder).as_dvec3() / f64::from(period.cells.get()))
        .as_vec3()
        .to_array()
}

pub(super) fn material_parameter_bytes() -> Result<usize, TerrainError> {
    usize::try_from(StandardMaterialUniform::min_size().get())
        .map_err(|_| TerrainError::SizeOverflow)?
        .checked_add(size_of::<TerrainUniform>())
        .ok_or(TerrainError::SizeOverflow)
}

pub(super) fn check_budget(required: usize, limit: usize) -> Result<(), TerrainError> {
    if required > limit {
        Err(TerrainError::Budget { required, limit })
    } else {
        Ok(())
    }
}
