use bevy::asset::RenderAssetUsages;
use bevy::camera::primitives::Aabb;
use bevy::math::Vec3;
use bevy::mesh::{Indices, Mesh, MeshVertexAttribute, PrimitiveTopology, VertexAttributeValues};
use bevy::render::render_resource::VertexFormat;
use mesher::{SurfaceGeometry, SurfaceVertex};

/// 每个体素边长对应 0.5 米，保证 32³ Chunk 恰好为 16 米立方。
pub const VOXEL_METERS: f32 = 0.5;
pub const CHUNK_SIZE_METERS: f32 = voxel::CHUNK_EDGE as f32 * VOXEL_METERS;

/// 打包局部坐标最小边界（米）：覆盖 32³ 块体 `[0, 16]` m、SN 边界格元外延及 LOD 裙边。
pub const PACKED_POS_MIN: f32 = -1.5;
/// 打包局部坐标跨度（米）：`16.0 / 20.0 * 65535 = 52428` 为精确整数，保证跨块接缝零裂隙。
pub const PACKED_POS_SPAN: f32 = 20.0;

/// 紧凑 16-bit 归一化局部坐标属性（`Unorm16x4`，8 B/顶点；xyz 映射 `[-1.5, 18.5]` m，w 保留为 0）。
pub const ATTRIBUTE_PACKED_POS: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainPackedPos",
    0x5645_5244_0000_0006,
    VertexFormat::Unorm16x4,
);

/// 八面体编码单位法线属性（`Snorm16x2`，4 B/顶点，着色器无分支解码）。
pub const ATTRIBUTE_PACKED_NORMAL: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainPackedNormal",
    0x5645_5244_0000_0007,
    VertexFormat::Snorm16x2,
);

/// 紧凑 4 槽位材质编号属性（`Uint16x4`，8 B/顶点，完整保留 16-bit ID 与 `BLOCK_MATERIAL_FLAG`）。
pub const ATTRIBUTE_MAT_IDS: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainMatIds",
    0x5645_5244_0000_0008,
    VertexFormat::Uint16x4,
);

/// 与 `ATTRIBUTE_MAT_IDS` 对齐的 4 路线性插值权重（`Unorm8x4`，4 B/顶点）。
pub const ATTRIBUTE_MAT_WEIGHTS: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainMatWeights",
    0x5645_5244_0000_0009,
    VertexFormat::Unorm8x4,
);

/// 直接从 Bevy `Mesh` 的顶点属性与索引缓冲计算真实 GPU 几何字节数（顶点缓冲 + 索引缓冲）。
#[must_use]
pub fn mesh_gpu_bytes(mesh: &Mesh) -> usize {
    mesh.get_vertex_buffer_size() + mesh.get_index_buffer_bytes().map_or(0, <[_]>::len)
}

/// 可跨 Chunk 复用的网格打包工作区，避免反复分配哈希表与临时索引缓冲。
#[derive(Default)]
pub struct MeshPackScratch {
    head: Vec<u32>,
    entries: Vec<RemapEntry>,
    indices: Vec<u32>,
}

/// 将局部米制坐标线性量化到 `[0..=65535]`（L0 量化误差 <= 0.16 mm，`w` 通道保留为 0）。
#[inline]
#[must_use]
pub fn encode_packed_pos(pos_m: [f32; 3]) -> [u16; 4] {
    const SCALE: f32 = 65535.0 / PACKED_POS_SPAN;
    [
        ((pos_m[0] - PACKED_POS_MIN) * SCALE + 0.5).clamp(0.0, 65535.0) as u16,
        ((pos_m[1] - PACKED_POS_MIN) * SCALE + 0.5).clamp(0.0, 65535.0) as u16,
        ((pos_m[2] - PACKED_POS_MIN) * SCALE + 0.5).clamp(0.0, 65535.0) as u16,
        0,
    ]
}

/// 将 `Unorm16x4` 打包位置解码回局部米制坐标（与 GPU 解包公式一致）。
#[cfg(test)]
#[inline]
#[must_use]
pub fn decode_packed_pos(packed: [u16; 4]) -> [f32; 3] {
    [
        PACKED_POS_MIN + (f32::from(packed[0]) / 65535.0) * PACKED_POS_SPAN,
        PACKED_POS_MIN + (f32::from(packed[1]) / 65535.0) * PACKED_POS_SPAN,
        PACKED_POS_MIN + (f32::from(packed[2]) / 65535.0) * PACKED_POS_SPAN,
    ]
}

/// 将单位法线执行八面体投影并量化至 `Snorm16x2`（精度 < 0.01°）。
#[inline]
#[must_use]
pub fn encode_octahedral_normal(normal: [f32; 3]) -> [i16; 2] {
    let mut n = Vec3::from_array(normal);
    let len = n.length();
    if len > 1e-12 && n.is_finite() {
        n /= len;
    } else {
        n = Vec3::Y;
    }
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    let mut ox = n.x / l1;
    let mut oy = n.y / l1;
    if n.z < 0.0 {
        let wx = (1.0 - oy.abs()) * if ox >= 0.0 { 1.0 } else { -1.0 };
        let wy = (1.0 - ox.abs()) * if oy >= 0.0 { 1.0 } else { -1.0 };
        ox = wx;
        oy = wy;
    }
    let qx = (ox * 32767.0).clamp(-32767.0, 32767.0);
    let qy = (oy * 32767.0).clamp(-32767.0, 32767.0);
    [
        (qx + 0.5_f32.copysign(qx)) as i16,
        (qy + 0.5_f32.copysign(qy)) as i16,
    ]
}

#[cfg(test)]
#[inline]
#[must_use]
pub fn decode_octahedral_normal(packed: [i16; 2]) -> [f32; 3] {
    let ex = (f32::from(packed[0]) / 32767.0).clamp(-1.0, 1.0);
    let ey = (f32::from(packed[1]) / 32767.0).clamp(-1.0, 1.0);
    let nz = 1.0 - ex.abs() - ey.abs();
    let t = (-nz).max(0.0);
    let wx = if ex >= 0.0 { -t } else { t };
    let wy = if ey >= 0.0 { -t } else { t };
    Vec3::new(ex + wx, ey + wy, nz).normalize().to_array()
}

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
    /// 粗 LOD 地下封闭洞穴免太阳阴影标记（直接透传自 `SurfaceGeometry::enclosed_underground`，零顶点开销）。
    pub enclosed_underground: bool,
}

#[derive(Clone, Copy)]
struct RemapEntry {
    mat_ids: [u16; 4],
    mat_weights: [u8; 4],
    out_idx: u32,
    next: u32,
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
    scratch.indices.clear();
    scratch.indices.reserve(geometry.indices.len());

    let cap = input_count + input_count / 16;
    let mut positions: Vec<[u16; 4]> = Vec::with_capacity(cap);
    let mut normals: Vec<[i16; 2]> = Vec::with_capacity(cap);
    let mut mat_ids: Vec<[u16; 4]> = Vec::with_capacity(cap);
    let mut mat_weights: Vec<[u8; 4]> = Vec::with_capacity(cap);

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];

    for tri in geometry.indices.chunks_exact(3) {
        let corners = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (slot_ids, fallback_weights) = align_triangle_materials([
            &geometry.vertices[corners[0]],
            &geometry.vertices[corners[1]],
            &geometry.vertices[corners[2]],
        ]);

        for orig_idx in corners {
            let vertex = &geometry.vertices[orig_idx];
            let weights = encode_mat_weights(remap_weights(vertex, slot_ids, fallback_weights));
            if let Some(reused) = find_remapped(scratch, orig_idx, slot_ids, weights) {
                scratch.indices.push(reused);
                continue;
            }

            let pos_m = [
                vertex.position[0] * VOXEL_METERS,
                vertex.position[1] * VOXEL_METERS,
                vertex.position[2] * VOXEL_METERS,
            ];
            for axis in 0..3 {
                min[axis] = min[axis].min(pos_m[axis]);
                max[axis] = max[axis].max(pos_m[axis]);
            }

            let out_idx = u32::try_from(positions.len()).expect("单 Chunk 顶点数不超过 u32 上限");
            positions.push(encode_packed_pos(pos_m));
            normals.push(encode_octahedral_normal(vertex.normal));
            mat_ids.push(slot_ids);
            mat_weights.push(weights);
            scratch.indices.push(out_idx);

            let prev = scratch.head[orig_idx];
            let entry_idx = u32::try_from(scratch.entries.len()).expect("重映射表项数不超过 u32");
            scratch.entries.push(RemapEntry {
                mat_ids: slot_ids,
                mat_weights: weights,
                out_idx,
                next: prev,
            });
            scratch.head[orig_idx] = entry_idx;
        }
    }

    if scratch.indices.is_empty() {
        return None;
    }

    let triangle_count = scratch.indices.len() / 3;
    let output_vertices = positions.len();
    let mesh_indices = if output_vertices <= usize::from(u16::MAX) {
        Indices::U16(scratch.indices.iter().map(|&i| i as u16).collect())
    } else {
        Indices::U32(scratch.indices.clone())
    };

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    );
    mesh.insert_attribute(
        ATTRIBUTE_PACKED_POS,
        VertexAttributeValues::Unorm16x4(positions),
    );
    mesh.insert_attribute(
        ATTRIBUTE_PACKED_NORMAL,
        VertexAttributeValues::Snorm16x2(normals),
    );
    mesh.insert_attribute(ATTRIBUTE_MAT_IDS, VertexAttributeValues::Uint16x4(mat_ids));
    mesh.insert_attribute(
        ATTRIBUTE_MAT_WEIGHTS,
        VertexAttributeValues::Unorm8x4(mat_weights),
    );
    mesh.insert_indices(mesh_indices);

    let stats = VertexPackStats {
        input_vertices: input_count,
        output_vertices,
        triangle_count,
        gpu_bytes: mesh_gpu_bytes(&mesh),
    };

    // 包围盒预留 0.5 mm 量化余量，确保 GPU 解包顶点严格落在剔除边界内。
    const QUANT_MARGIN: f32 = 0.0005;
    let aabb = Aabb::from_min_max(
        Vec3::from_array(min) - Vec3::splat(QUANT_MARGIN),
        Vec3::from_array(max) + Vec3::splat(QUANT_MARGIN),
    );
    Some(PackedTerrainMesh {
        mesh,
        aabb,
        stats,
        enclosed_underground: geometry.enclosed_underground,
    })
}

#[inline]
fn find_remapped(
    scratch: &MeshPackScratch,
    orig_idx: usize,
    slot_ids: [u16; 4],
    mat_weights: [u8; 4],
) -> Option<u32> {
    let mut cursor = scratch.head[orig_idx];
    while cursor != u32::MAX {
        let entry = scratch.entries[cursor as usize];
        if entry.mat_ids == slot_ids && entry.mat_weights == mat_weights {
            return Some(entry.out_idx);
        }
        cursor = entry.next;
    }
    None
}

#[inline]
fn encode_mat_weights(weights: [f32; 4]) -> [u8; 4] {
    weights.map(|w| (w * 255.0 + 0.5).clamp(0.0, 255.0) as u8)
}

fn align_triangle_materials(corners: [&SurfaceVertex; 3]) -> ([u16; 4], [f32; 4]) {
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
        return ([0; 4], [1.0, 0.0, 0.0, 0.0]);
    }

    if len > 4 {
        accum[..len].sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        len = 4;
    }

    accum[..len].sort_unstable_by_key(|&(id, _)| id);

    let mut slot_ids = [0_u16; 4];
    let mut fallback_weights = [0.0_f32; 4];
    let sum_w: f32 = accum[..len].iter().map(|&(_, w)| w).sum();
    if sum_w > 0.0 {
        let inv = 1.0 / sum_w;
        for (i, &(id, w)) in accum[..len].iter().enumerate() {
            slot_ids[i] = id;
            fallback_weights[i] = w * inv;
        }
    } else {
        for (i, &(id, _)) in accum[..len].iter().enumerate() {
            slot_ids[i] = id;
        }
        fallback_weights[0] = 1.0;
    }
    (slot_ids, fallback_weights)
}

fn remap_weights(
    vertex: &SurfaceVertex,
    slot_ids: [u16; 4],
    fallback_weights: [f32; 4],
) -> [f32; 4] {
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
        fallback_weights
    }
}

#[cfg(test)]
mod tests {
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
            enclosed_underground: false,
        };

        let mut scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&geometry, &mut scratch).expect("非空网格必须成功打包");
        assert_eq!(packed.stats.input_vertices, 4);
        assert_eq!(packed.stats.output_vertices, 4);

        let Some(VertexAttributeValues::Uint16x4(ids)) = packed.mesh.attribute(ATTRIBUTE_MAT_IDS)
        else {
            panic!("缺少对齐后的材质编号属性");
        };
        let Some(VertexAttributeValues::Unorm8x4(weights)) =
            packed.mesh.attribute(ATTRIBUTE_MAT_WEIGHTS)
        else {
            panic!("缺少对齐后的材质权重属性");
        };

        assert!(ids.iter().all(|&v| v == [1, 2, 0, 0]));
        assert!((f32::from(weights[0][0]) / 255.0 - 0.8).abs() < 0.005);
        assert!((f32::from(weights[0][1]) / 255.0 - 0.2).abs() < 0.005);
        assert!((f32::from(weights[1][0]) / 255.0 - 0.3).abs() < 0.005);
        assert!((f32::from(weights[1][1]) / 255.0 - 0.7).abs() < 0.005);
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
            enclosed_underground: false,
        };

        let mut scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&geometry, &mut scratch).expect("应成功打包");
        assert_eq!(packed.stats.triangle_count, 2);
        // 顶点 1 和 2 在两个三角形中的材质并集不同（[1,2] vs [1,2,3,4]），因此局部拆点。
        assert_eq!(packed.stats.output_vertices, 6);

        let Some(VertexAttributeValues::Uint16x4(ids)) = packed.mesh.attribute(ATTRIBUTE_MAT_IDS)
        else {
            panic!("缺少材质编号属性");
        };
        let Some(VertexAttributeValues::Unorm8x4(weights)) =
            packed.mesh.attribute(ATTRIBUTE_MAT_WEIGHTS)
        else {
            panic!("缺少材质权重属性");
        };
        let Some(Indices::U16(indices)) = packed.mesh.indices() else {
            panic!("缺少 U16 索引");
        };

        for tri in indices.chunks_exact(3) {
            assert_eq!(ids[tri[0] as usize], ids[tri[1] as usize]);
            assert_eq!(ids[tri[1] as usize], ids[tri[2] as usize]);
        }
        for w in weights {
            let sum: f32 = w.iter().map(|&b| f32::from(b) / 255.0).sum();
            assert!((sum - 1.0).abs() < 0.01, "权重和应归一化为 1.0，实际 {sum}");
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
                assert_eq!(packed.mesh.get_vertex_size(), 24);
                assert_eq!(packed.stats.gpu_bytes, mesh_gpu_bytes(&packed.mesh));

                let Some(VertexAttributeValues::Uint16x4(ids)) =
                    packed.mesh.attribute(ATTRIBUTE_MAT_IDS)
                else {
                    panic!("缺少材质编号属性");
                };
                let Some(Indices::U16(indices)) = packed.mesh.indices() else {
                    panic!("缺少 U16 索引");
                };
                assert_eq!(
                    packed.stats.gpu_bytes,
                    packed.stats.output_vertices * 24 + indices.len() * 2
                );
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

    #[test]
    fn packed_position_unorm16_roundtrip_stays_submillimeter_and_preserves_seams() {
        let mut max_err = 0.0_f32;
        for &vx in &[-1.25_f32, -0.5, 0.0, 0.375, 16.0, 31.875, 32.0, 32.5, 33.25] {
            let pos = [vx * VOXEL_METERS, 8.1234, (32.0 - vx) * VOXEL_METERS];
            let packed = encode_packed_pos(pos);
            assert!(packed[0] > 0 && packed[0] < u16::MAX);
            assert!(packed[2] > 0 && packed[2] < u16::MAX);
            let decoded = decode_packed_pos(packed);
            for axis in 0..3 {
                max_err = max_err.max((decoded[axis] - pos[axis]).abs());
            }
        }
        assert!(max_err < 1e-3, "L0 位置量化误差超限: {max_err}");

        // 接缝校验：x=0 与相邻块 x=16.0 量化差值为精确整数 52428，解码跨度严格等于 CHUNK_SIZE_METERS。
        let seam_a = encode_packed_pos([0.123, 5.678, 9.012]);
        let seam_b = encode_packed_pos([CHUNK_SIZE_METERS + 0.123, 5.678, 9.012]);
        assert_eq!(seam_b[0] - seam_a[0], 52_428);
        assert!(
            ((decode_packed_pos(seam_b)[0] - decode_packed_pos(seam_a)[0]) - 16.0).abs() < 1e-5
        );
    }

    #[test]
    fn packed_normal_octahedral_snorm16_roundtrip_all_octants() {
        let mut dirs = vec![
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for sx in [-1.0_f32, 0.0, 1.0] {
            for sy in [-1.0_f32, -0.37, 0.37, 1.0] {
                for sz in [-1.0_f32, -0.15, 0.15, 1.0] {
                    if sx != 0.0 || sy != 0.0 || sz != 0.0 {
                        dirs.push(Vec3::new(sx, sy, sz).normalize().to_array());
                    }
                }
            }
        }
        let mut max_deg = 0.0_f32;
        for dir in dirs {
            let decoded = Vec3::from_array(decode_octahedral_normal(encode_octahedral_normal(dir)));
            assert!(decoded.is_finite());
            let deg = Vec3::from_array(dir)
                .dot(decoded)
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            max_deg = max_deg.max(deg);
        }
        assert!(max_deg < 0.05, "八面体法线最大误差超限: {max_deg:.4}°");

        let fallback = decode_octahedral_normal(encode_octahedral_normal([0.0, 0.0, 0.0]));
        assert_eq!(fallback, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn pack_terrain_mesh_selects_u16_up_to_65535_and_falls_back_to_u32() {
        let make_n_verts = |n: usize| -> SurfaceGeometry {
            let vertices = (0..n)
                .map(|i| {
                    let t = (i % 64) as f32 * 0.5;
                    make_vertex([t, 8.0, (i / 64 % 64) as f32 * 0.5], &[(1, 1.0)])
                })
                .collect();
            SurfaceGeometry {
                vertices,
                indices: vec![0, 1, (n - 1) as u32],
                enclosed_underground: false,
            }
        };

        let mut scratch = MeshPackScratch::default();
        let u16_packed = pack_terrain_mesh(&make_n_verts(65_535), &mut scratch).unwrap();
        assert_eq!(u16_packed.mesh.get_vertex_size(), 24);
        assert!(matches!(u16_packed.mesh.indices(), Some(Indices::U16(_))));
        assert!(!u16_packed.mesh.contains_attribute(Mesh::ATTRIBUTE_POSITION));
        assert!(!u16_packed.mesh.contains_attribute(Mesh::ATTRIBUTE_NORMAL));
        assert_eq!(u16_packed.stats.gpu_bytes, 3 * 24 + 3 * 2);

        // 所有 65_535 个顶点均被引用的满载网格，依然走 U16 且字节数精确等于 65_535 * 24 + indices * 2。
        let mut full_u16 = make_n_verts(65_535);
        full_u16.indices = (0..65_535_u32).collect();
        let full_u16_packed = pack_terrain_mesh(&full_u16, &mut scratch).unwrap();
        assert!(matches!(
            full_u16_packed.mesh.indices(),
            Some(Indices::U16(_))
        ));
        assert_eq!(full_u16_packed.stats.gpu_bytes, 65_535 * 24 + 65_535 * 2);
        assert_eq!(
            full_u16_packed.stats.gpu_bytes,
            mesh_gpu_bytes(&full_u16_packed.mesh)
        );

        // 65_536 顶点（补齐 3 的倍数个索引以覆盖 0..=65_535）必须安全回退 Indices::U32。
        let mut u32_geom = make_n_verts(65_536);
        u32_geom.indices = (0..65_536_u32).chain([0, 1]).collect();
        let u32_packed = pack_terrain_mesh(&u32_geom, &mut scratch).unwrap();
        assert_eq!(u32_packed.stats.output_vertices, 65_536);
        assert!(matches!(u32_packed.mesh.indices(), Some(Indices::U32(_))));
        assert_eq!(u32_packed.stats.gpu_bytes, 65_536 * 24 + 65_538 * 4);
        assert_eq!(u32_packed.stats.gpu_bytes, mesh_gpu_bytes(&u32_packed.mesh));
    }

    #[test]
    fn corner_losing_election_uses_triangle_weight_fallback_invariant_to_id_order() {
        // 构造 8 材质交界三角形：角点 2 的 4 个材质 [E,F,G,H] 全部落选 Top-4 [A,B,C,D]。
        // 无论材质数字 ID 如何重排，角点 2 必须按三角形累计权重比例分配代表材质，绝不涂成最小编号材质 100%。
        let permutations: [[u16; 8]; 3] = [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [80, 70, 60, 50, 40, 30, 20, 10],
            [73, 19, 104, 5, 41, 88, 12, 60],
        ];
        let expected_logical = [0.275_f32, 0.275, 0.225, 0.225];
        let mut scratch = MeshPackScratch::default();

        for perm in permutations {
            let [a, b, c, d, e, f, g, h] = perm;
            let geometry = SurfaceGeometry {
                vertices: vec![
                    make_vertex(
                        [0.0, 0.0, 0.0],
                        &[(a, 0.30), (b, 0.30), (c, 0.20), (d, 0.20)],
                    ),
                    make_vertex(
                        [1.0, 0.0, 0.0],
                        &[(a, 0.25), (b, 0.25), (c, 0.25), (d, 0.25)],
                    ),
                    make_vertex(
                        [0.0, 0.0, 1.0],
                        &[(e, 0.25), (f, 0.25), (g, 0.25), (h, 0.25)],
                    ),
                ],
                indices: vec![0, 1, 2],
                enclosed_underground: false,
            };
            let packed = pack_terrain_mesh(&geometry, &mut scratch).expect("应成功打包");
            let Some(VertexAttributeValues::Uint16x4(ids)) =
                packed.mesh.attribute(ATTRIBUTE_MAT_IDS)
            else {
                panic!("缺少 ATTRIBUTE_MAT_IDS");
            };
            let Some(VertexAttributeValues::Unorm8x4(weights)) =
                packed.mesh.attribute(ATTRIBUTE_MAT_WEIGHTS)
            else {
                panic!("缺少 ATTRIBUTE_MAT_WEIGHTS");
            };

            let corner_ids = ids[2];
            let corner_w = weights[2];
            for (logical_idx, &logical_id) in [a, b, c, d].iter().enumerate() {
                let slot = corner_ids
                    .iter()
                    .position(|&id| id == logical_id)
                    .expect("幸存材质必须出现在槽位中");
                let actual_w = f32::from(corner_w[slot]) / 255.0;
                assert!(
                    (actual_w - expected_logical[logical_idx]).abs() < 0.01,
                    "ID 排列 {perm:?} 下逻辑材质 {logical_idx} (id={logical_id}) 权重漂移: 期望 {}, 实际 {actual_w}",
                    expected_logical[logical_idx]
                );
            }
        }
    }
}
