use bevy::asset::RenderAssetUsages;
use bevy::camera::primitives::Aabb;
use bevy::math::Vec3;
use bevy::mesh::{Indices, Mesh, MeshVertexAttribute, PrimitiveTopology};
use bevy::render::render_resource::VertexFormat;
use mesher::{SurfaceGeometry, SurfaceVertex};

/// 每个体素边长对应 0.5 米，保证 32³ Chunk 恰好为 16 米立方。
pub const VOXEL_METERS: f32 = 0.5;
pub const CHUNK_SIZE_METERS: f32 = voxel::CHUNK_EDGE as f32 * VOXEL_METERS;

/// 紧凑 4 槽位自然材质编号属性（按 `[m0 | (m1 << 16), m2 | (m3 << 16)]` 打包）。
pub const ATTRIBUTE_MAT_IDS: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainMatIds",
    0x5645_5244_0000_0008,
    VertexFormat::Uint32x2,
);

/// 与 `ATTRIBUTE_MAT_IDS` 对齐的 4 路线性插值权重。
pub const ATTRIBUTE_MAT_WEIGHTS: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainMatWeights",
    0x5645_5244_0000_0009,
    VertexFormat::Float32x4,
);

/// 单 Chunk 打包时的顶点重映射与膨胀率统计。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VertexPackStats {
    pub input_vertices: usize,
    pub output_vertices: usize,
    pub triangle_count: usize,
    pub gpu_bytes: usize,
}

/// 准备上传 GPU 的紧凑地形网格及精确包围盒。
pub struct PackedTerrainMesh {
    pub mesh: Mesh,
    pub aabb: Aabb,
    pub stats: VertexPackStats,
}

#[derive(Clone, Copy)]
struct RemapEntry {
    mat_ids: [u16; 4],
    out_idx: u32,
    next: u32,
}

/// 可跨 Chunk 复用的网格打包工作区，避免反复分配哈希表。
#[derive(Default)]
pub struct MeshPackScratch {
    head: Vec<u32>,
    entries: Vec<RemapEntry>,
}

/// 将 `SurfaceGeometry` 转为对齐 4 材质槽位的 GPU 网格。
///
/// 同一三角形的三个角点必须使用相同的有序材质槽位 `[m0, m1, m2, m3]`，
/// 否则片元线性插值权重会错位；绝大多数 1–2 材质区域可零拆点复用顶点。
pub fn pack_terrain_mesh(
    geometry: &SurfaceGeometry,
    scratch: &mut MeshPackScratch,
) -> Option<PackedTerrainMesh> {
    if geometry.is_empty() || geometry.vertices.is_empty() {
        return None;
    }

    let input_count = geometry.vertices.len();
    scratch.head.clear();
    scratch.head.resize(input_count, u32::MAX);
    scratch.entries.clear();

    let cap = input_count + input_count / 16;
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(cap);
    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(cap);
    let mut mat_ids: Vec<[u32; 2]> = Vec::with_capacity(cap);
    let mut mat_weights: Vec<[f32; 4]> = Vec::with_capacity(cap);
    let mut indices: Vec<u32> = Vec::with_capacity(geometry.indices.len());

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];

    for tri in geometry.indices.chunks_exact(3) {
        let corners = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let slot_ids = align_triangle_materials([
            &geometry.vertices[corners[0]],
            &geometry.vertices[corners[1]],
            &geometry.vertices[corners[2]],
        ]);
        let packed_ids = pack_mat_ids(slot_ids);

        for orig_idx in corners {
            if let Some(reused) = find_remapped(scratch, orig_idx, slot_ids) {
                indices.push(reused);
                continue;
            }

            let vertex = &geometry.vertices[orig_idx];
            let pos = [
                vertex.position[0] * VOXEL_METERS,
                vertex.position[1] * VOXEL_METERS,
                vertex.position[2] * VOXEL_METERS,
            ];
            for axis in 0..3 {
                min[axis] = min[axis].min(pos[axis]);
                max[axis] = max[axis].max(pos[axis]);
            }

            let out_idx = u32::try_from(positions.len()).expect("单 Chunk 顶点数不超过 u32 上限");
            positions.push(pos);
            normals.push(vertex.normal);
            mat_ids.push(packed_ids);
            mat_weights.push(remap_weights(vertex, slot_ids));
            indices.push(out_idx);

            let prev = scratch.head[orig_idx];
            let entry_idx = u32::try_from(scratch.entries.len()).expect("重映射表项数不超过 u32");
            scratch.entries.push(RemapEntry {
                mat_ids: slot_ids,
                out_idx,
                next: prev,
            });
            scratch.head[orig_idx] = entry_idx;
        }
    }

    if indices.is_empty() {
        return None;
    }

    let gpu_bytes = positions.len() * std::mem::size_of::<[f32; 3]>()
        + normals.len() * std::mem::size_of::<[f32; 3]>()
        + mat_ids.len() * std::mem::size_of::<[u32; 2]>()
        + mat_weights.len() * std::mem::size_of::<[f32; 4]>()
        + indices.len() * std::mem::size_of::<u32>();

    let stats = VertexPackStats {
        input_vertices: input_count,
        output_vertices: positions.len(),
        triangle_count: indices.len() / 3,
        gpu_bytes,
    };

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(ATTRIBUTE_MAT_IDS, mat_ids);
    mesh.insert_attribute(ATTRIBUTE_MAT_WEIGHTS, mat_weights);
    mesh.insert_indices(Indices::U32(indices));

    let aabb = Aabb::from_min_max(Vec3::from_array(min), Vec3::from_array(max));
    Some(PackedTerrainMesh { mesh, aabb, stats })
}

#[inline]
fn find_remapped(scratch: &MeshPackScratch, orig_idx: usize, slot_ids: [u16; 4]) -> Option<u32> {
    let mut cursor = scratch.head[orig_idx];
    while cursor != u32::MAX {
        let entry = scratch.entries[cursor as usize];
        if entry.mat_ids == slot_ids {
            return Some(entry.out_idx);
        }
        cursor = entry.next;
    }
    None
}

#[inline]
fn pack_mat_ids(ids: [u16; 4]) -> [u32; 2] {
    [
        u32::from(ids[0]) | (u32::from(ids[1]) << 16),
        u32::from(ids[2]) | (u32::from(ids[3]) << 16),
    ]
}

fn align_triangle_materials(corners: [&SurfaceVertex; 3]) -> [u16; 4] {
    let mut accum = [(0_u16, 0.0_f32); 12];
    let mut len = 0_usize;

    for vertex in corners {
        for slot in 0..4 {
            let id = vertex.materials[slot].0;
            let weight = vertex.weights[slot];
            if id == 0 || weight <= 0.0 {
                continue;
            }
            if let Some(existing) = accum[..len].iter_mut().find(|entry| entry.0 == id) {
                existing.1 += weight;
            } else {
                accum[len] = (id, weight);
                len += 1;
            }
        }
    }

    if len == 0 {
        return [0; 4];
    }

    if len > 4 {
        accum[..len].sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        len = 4;
    }

    let mut out = [0_u16; 4];
    for (dst, &(id, _)) in out[..len].iter_mut().zip(&accum[..len]) {
        *dst = id;
    }
    out[..len].sort_unstable();
    out
}

fn remap_weights(vertex: &SurfaceVertex, slot_ids: [u16; 4]) -> [f32; 4] {
    let mut out = [0.0_f32; 4];
    let mut sum = 0.0_f32;
    for (slot, &id) in slot_ids.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let mut w = 0.0_f32;
        for src in 0..4 {
            if vertex.materials[src].0 == id {
                w += vertex.weights[src].max(0.0);
            }
        }
        out[slot] = w;
        sum += w;
    }

    if sum > 0.0 {
        let inv = 1.0 / sum;
        for w in &mut out {
            *w *= inv;
        }
        out
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use bevy::mesh::VertexAttributeValues;
    use voxel::{ChunkCoord, NaturalId};
    use world::{StreamerConfig, TerrainConfig, TerrainGenerator, WorldEvent, WorldStreamer};

    use super::*;

    fn make_vertex(pos: [f32; 3], pairs: &[(u16, f32)]) -> SurfaceVertex {
        let mut materials = [NaturalId(0); 4];
        let mut weights = [0.0_f32; 4];
        for (i, &(id, w)) in pairs.iter().take(4).enumerate() {
            materials[i] = NaturalId(id);
            weights[i] = w;
        }
        SurfaceVertex {
            position: pos,
            normal: [0.0, 1.0, 0.0],
            materials,
            weights,
        }
    }

    #[test]
    fn reversed_dual_material_vertices_share_without_splitting() {
        let geometry = SurfaceGeometry {
            vertices: vec![
                make_vertex([0.0, 0.0, 0.0], &[(1, 0.8), (2, 0.2)]),
                make_vertex([1.0, 0.0, 0.0], &[(2, 0.7), (1, 0.3)]),
                make_vertex([0.0, 0.0, 1.0], &[(1, 0.5), (2, 0.5)]),
                make_vertex([1.0, 0.0, 1.0], &[(2, 0.9), (1, 0.1)]),
            ],
            indices: vec![0, 1, 2, 1, 3, 2],
        };

        let mut scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&geometry, &mut scratch).expect("非空网格必须成功打包");
        assert_eq!(packed.stats.input_vertices, 4);
        assert_eq!(packed.stats.output_vertices, 4);

        let Some(VertexAttributeValues::Uint32x2(ids)) = packed.mesh.attribute(ATTRIBUTE_MAT_IDS)
        else {
            panic!("缺少对齐后的材质编号属性");
        };
        let Some(VertexAttributeValues::Float32x4(weights)) =
            packed.mesh.attribute(ATTRIBUTE_MAT_WEIGHTS)
        else {
            panic!("缺少对齐后的材质权重属性");
        };

        let expected = pack_mat_ids([1, 2, 0, 0]);
        assert!(ids.iter().all(|&v| v == expected));
        assert!((weights[0][0] - 0.8).abs() < 1e-6);
        assert!((weights[0][1] - 0.2).abs() < 1e-6);
        assert!((weights[1][0] - 0.3).abs() < 1e-6);
        assert!((weights[1][1] - 0.7).abs() < 1e-6);
    }

    #[test]
    fn boundary_triangles_split_only_conflicting_corners_and_handle_five_materials() {
        let geometry = SurfaceGeometry {
            vertices: vec![
                make_vertex([0.0, 0.0, 0.0], &[(1, 1.0)]),
                make_vertex([1.0, 0.0, 0.0], &[(1, 0.5), (2, 0.5)]),
                make_vertex([0.0, 0.0, 1.0], &[(1, 1.0)]),
                make_vertex([1.0, 0.0, 1.0], &[(3, 0.6), (4, 0.3), (5, 0.1)]),
            ],
            indices: vec![0, 2, 1, 1, 2, 3],
        };

        let mut scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&geometry, &mut scratch).expect("应成功打包");
        assert_eq!(packed.stats.triangle_count, 2);
        // 顶点 1 和 2 在两个三角形中的材质并集不同（[1,2] vs [1,2,3,4]），因此局部拆点。
        assert_eq!(packed.stats.output_vertices, 6);

        let Some(VertexAttributeValues::Uint32x2(ids)) = packed.mesh.attribute(ATTRIBUTE_MAT_IDS)
        else {
            panic!("缺少材质编号属性");
        };
        let Some(VertexAttributeValues::Float32x4(weights)) =
            packed.mesh.attribute(ATTRIBUTE_MAT_WEIGHTS)
        else {
            panic!("缺少材质权重属性");
        };
        let Some(Indices::U32(indices)) = packed.mesh.indices() else {
            panic!("缺少 U32 索引");
        };

        for tri in indices.chunks_exact(3) {
            assert_eq!(ids[tri[0] as usize], ids[tri[1] as usize]);
            assert_eq!(ids[tri[1] as usize], ids[tri[2] as usize]);
        }
        for w in weights {
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "权重和应归一化为 1.0，实际 {sum}");
        }
    }

    #[test]
    fn real_terrain_vertex_split_inflation_stays_low() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut streamer = WorldStreamer::new(generator, StreamerConfig::default());
        streamer.update_focus(ChunkCoord::new(0, 0, 0), 2);
        let mut events = Vec::new();
        streamer.wait_until_idle(&mut events);

        let mut scratch = MeshPackScratch::default();
        let mut total_in = 0_usize;
        let mut total_out = 0_usize;
        let mut total_tris = 0_usize;

        for event in events {
            if let WorldEvent::MeshReady { geometry, .. } = event
                && let Some(packed) = pack_terrain_mesh(&geometry, &mut scratch)
            {
                total_in += packed.stats.input_vertices;
                total_out += packed.stats.output_vertices;
                total_tris += packed.stats.triangle_count;

                let Some(VertexAttributeValues::Uint32x2(ids)) =
                    packed.mesh.attribute(ATTRIBUTE_MAT_IDS)
                else {
                    panic!("缺少材质编号属性");
                };
                let Some(Indices::U32(indices)) = packed.mesh.indices() else {
                    panic!("缺少索引");
                };
                for tri in indices.chunks_exact(3) {
                    let a = ids[tri[0] as usize];
                    assert_eq!(a, ids[tri[1] as usize]);
                    assert_eq!(a, ids[tri[2] as usize]);
                }
            }
        }

        assert!(total_tris > 0 && total_in > 0);
        let inflation = total_out as f64 / total_in as f64;
        assert!(
            inflation < 1.30,
            "真实地形顶点拆点膨胀率过高: {inflation:.4} ({total_in} -> {total_out})"
        );
    }
}
