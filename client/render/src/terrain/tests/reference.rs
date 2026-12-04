use std::{
    collections::{BTreeMap, HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    mem::size_of,
    sync::Arc,
};

use bevy_math::{UVec4, Vec4};
use bevy_mesh::{Mesh, VertexAttributeValues};
use voxel::NaturalId;

use terrain_display::DisplayRecord;

use crate::{
    prepare_display_mesh,
    terrain::{
        ContentGpuAssets, PreparedTerrainMesh, ShadingMode, TerrainError, TerrainInfluence,
        TerrainLayout,
        mesh::{ATTRIBUTE_BARYCENTRIC, ATTRIBUTE_MATERIAL_SPAN},
        packing::{
            Barycentric, MaterialSpan, PackingBudget, TerrainVertex, TerrainVertices,
            material_parameter_bytes, next_identity, texture_phase,
        },
    },
};

pub(super) fn record_union(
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

pub(super) fn constant_distribution(union: &BTreeMap<NaturalId, [f32; 3]>) -> bool {
    union.values().all(|weights| {
        weights[0].to_bits() == weights[1].to_bits() && weights[0].to_bits() == weights[2].to_bits()
    })
}

pub(super) fn same_distribution(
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

pub(super) fn triangle_union<I>(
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

#[derive(Default)]
pub(super) struct ReferenceSpans {
    buckets: HashMap<u64, usize>,
    entries: Vec<([u32; 3], MaterialSpan, Option<usize>)>,
    pub(super) influences: Vec<TerrainInfluence>,
    pub(super) union_builds: usize,
}

impl ReferenceSpans {
    pub(super) fn intern(
        &mut self,
        sources: [u32; 3],
        record: &DisplayRecord,
        content: &TerrainLayout,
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
    content: &TerrainLayout,
    influences: &mut Vec<TerrainInfluence>,
    vertices: usize,
    budget: PackingBudget,
) -> [u32; 2] {
    if content.mode() != ShadingMode::Content {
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
        influences.push(TerrainInfluence {
            weights: Vec4::new(weights[0], weights[1], weights[2], 0.0),
            material: UVec4::new(row, 0, 0, 0),
            phase: Vec4::new(phase[0], phase[1], phase[2], 0.0),
        });
    }
    shader
}

pub(super) fn reference_projection(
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
    let mut output = TerrainVertices::with_index_capacity(count, budget.index_format);
    let mut spans = ReferenceSpans::default();
    for triangle in indices.chunks_exact(3) {
        let sources = std::array::from_fn(|corner| original.source_vertices()[triangle[corner]]);
        let span = spans.intern(
            sources,
            record,
            content.layout(),
            output.positions.len(),
            budget,
        );
        for (corner, &index) in triangle.iter().enumerate() {
            let barycentric = Barycentric::CORNERS[if span.constant { 0 } else { corner }];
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
        .blocks(
            record.blocks(),
            content.layout(),
            budget,
            spans.influences.len(),
        )
        .unwrap();
    if spans.influences.is_empty() {
        spans.influences.push(TerrainInfluence::default());
    }
    let mesh = output.finish();
    let bytes = mesh.get_vertex_buffer_size()
        + mesh.get_index_buffer_bytes().unwrap().len()
        + spans.influences.len() * size_of::<TerrainInfluence>()
        + material_parameter_bytes().unwrap();
    PreparedTerrainMesh {
        key: original.key(),
        mesh,
        influences: spans.influences,
        content,
        bytes,
    }
}

pub(super) fn assert_projection_bits(actual: &PreparedTerrainMesh, expected: &PreparedTerrainMesh) {
    assert_eq!(
        actual.mesh.primitive_topology(),
        expected.mesh.primitive_topology()
    );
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
            (VertexAttributeValues::Unorm8x4(a), VertexAttributeValues::Unorm8x4(b)) => {
                assert_eq!(a, b);
            }
            _ => panic!("标准属性类型应保持"),
        }
    }
    assert_eq!(
        actual.mesh.indices().unwrap().iter().collect::<Vec<_>>(),
        expected.mesh.indices().unwrap().iter().collect::<Vec<_>>()
    );
    assert_eq!(
        bytemuck::cast_slice::<TerrainInfluence, u8>(&actual.influences),
        bytemuck::cast_slice::<TerrainInfluence, u8>(&expected.influences)
    );
    assert_eq!(actual.asset_bytes(), expected.asset_bytes());
}
