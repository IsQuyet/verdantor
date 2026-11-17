use std::{collections::BTreeMap, mem::size_of, sync::Arc};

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
use voxel::NaturalId;

use crate::{DisplayRecord, prepare_display_mesh};

use super::{
    ContentGpuAssets, GpuInfluence, ShadingMode, TerrainError, TerrainExtension, TerrainMaterial,
    TerrainUniform,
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
/// 每个三角形收集全部材料并集，拆点后只插值重心坐标，不插值材料身份。
/// `Geometry` 模式显式跳过外观求值，但仍使用相同 shader、属性与资产生命周期。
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
    let parameter_bytes = material_parameter_bytes()?;
    let base_bytes = count
        .checked_mul(12 + 12 + 8 + 12 + 8 + 4)
        .and_then(|bytes| bytes.checked_add(parameter_bytes))
        .ok_or(TerrainError::SizeOverflow)?;
    check_budget(
        base_bytes
            .checked_add(size_of::<GpuInfluence>())
            .ok_or(TerrainError::SizeOverflow)?,
        max_bytes,
    )?;
    let mut output = TerrainVertices::with_capacity(count);
    let mut influences = Vec::new();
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
        let begin = u32::try_from(influences.len()).map_err(|_| TerrainError::SizeOverflow)?;
        if content.mode == ShadingMode::Content {
            let union = triangle_union(sources, |source| {
                record
                    .materials()
                    .vertex(source)
                    .map(|items| items.iter().map(|item| (item.material(), item.weight())))
            })?;
            let required = base_bytes
                .checked_add(
                    influences
                        .len()
                        .checked_add(union.len())
                        .and_then(|len| len.checked_mul(size_of::<GpuInfluence>()))
                        .ok_or(TerrainError::SizeOverflow)?,
                )
                .ok_or(TerrainError::SizeOverflow)?;
            check_budget(required, max_bytes)?;
            for (id, weights) in union {
                let row = content.material_row(id)?;
                let phase = texture_phase(key.origin().coords, content.period(id)?);
                influences.push(GpuInfluence {
                    weights: Vec4::new(weights[0], weights[1], weights[2], 0.0),
                    material: UVec4::new(row, 0, 0, 0),
                    phase: Vec4::new(phase[0], phase[1], phase[2], 0.0),
                });
            }
        }
        let end = u32::try_from(influences.len()).map_err(|_| TerrainError::SizeOverflow)?;
        for (corner, &index) in triangle.iter().enumerate() {
            let position = *positions
                .get(index)
                .ok_or(TerrainError::InvalidMesh("三角形位置越界"))?;
            let normal = *normals
                .get(index)
                .ok_or(TerrainError::InvalidMesh("三角形法线越界"))?;
            let mut barycentric = [0.0; 3];
            barycentric[corner] = 1.0;
            output.push(
                position,
                normal,
                [begin, end - begin],
                barycentric,
                [0.0; 2],
            )?;
        }
    }
    if influences.is_empty() {
        influences.push(GpuInfluence::default());
    }
    output.blocks(record.blocks(), &content)?;
    let mesh = output.finish();
    let bytes = mesh
        .get_vertex_buffer_size()
        .checked_add(mesh.get_index_buffer_bytes().map_or(0, <[u8]>::len))
        .and_then(|bytes| {
            bytes.checked_add(influences.len().checked_mul(size_of::<GpuInfluence>())?)
        })
        .and_then(|bytes| bytes.checked_add(parameter_bytes))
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

#[derive(Default)]
struct TerrainVertices {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    spans: Vec<[u32; 2]>,
    barycentrics: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl TerrainVertices {
    fn with_capacity(count: usize) -> Self {
        Self {
            positions: Vec::with_capacity(count),
            normals: Vec::with_capacity(count),
            spans: Vec::with_capacity(count),
            barycentrics: Vec::with_capacity(count),
            uvs: Vec::with_capacity(count),
            indices: Vec::with_capacity(count),
        }
    }

    fn push(
        &mut self,
        position: [f32; 3],
        normal: [f32; 3],
        span: [u32; 2],
        barycentric: [f32; 3],
        uv: [f32; 2],
    ) -> Result<(), TerrainError> {
        self.indices
            .push(u32::try_from(self.positions.len()).map_err(|_| TerrainError::SizeOverflow)?);
        self.positions.push(position);
        self.normals.push(normal);
        self.spans.push(span);
        self.barycentrics.push(barycentric);
        self.uvs.push(uv);
        Ok(())
    }

    fn blocks(
        &mut self,
        blocks: &mesh::BlockMesh,
        content: &ContentGpuAssets,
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
                    (DVec3::from_array(position) * CELL_EDGE_METERS)
                        .as_vec3()
                        .to_array(),
                    normal,
                    [row, 0],
                    [0.0; 3],
                    uv,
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
    use std::num::{NonZeroU16, NonZeroU32};

    use super::*;

    #[test]
    fn 三角形材料并集保留不同顶点集合与完整身份而不截取四项() {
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

    #[test]
    fn 同一材料的槽位顺序不影响跨顶点权重归属() {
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

    #[test]
    fn 原始格盒单材料保留真实编号及三个角上的单位权重() {
        let union = triangle_union([2, 3, 4], |_| Some(vec![(NaturalId(65535), 1.0)])).unwrap();
        assert_eq!(
            union.into_iter().collect::<Vec<_>>(),
            [(NaturalId(65535), [1.0; 3])]
        );
    }

    #[test]
    fn 非法或未归一化材料分布明确拒绝() {
        for weight in [f32::NAN, f32::INFINITY, -1.0, 0.0, 0.5] {
            assert!(triangle_union([0, 1, 2], |_| Some(vec![(NaturalId(1), weight)])).is_err());
        }
        assert!(triangle_union([0, 1, 2], |_| Some(vec![(NaturalId(0), 1.0)])).is_err());
    }

    #[test]
    fn 周期七在负坐标与i64两端使用整数余数而不依赖相机锚点() {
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
