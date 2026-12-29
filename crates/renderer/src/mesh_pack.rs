use bevy::camera::primitives::Aabb;
use bevy::math::Vec3;
use bevy::mesh::MeshVertexAttribute;
use bevy::render::render_resource::VertexFormat;
use mesher::{SurfaceGeometry, SurfaceVertex, decode_block_material};
use voxel::NaturalId;

/// 地形 GPU 紧凑顶点步长（严格 16 B / 128 bit，与未来全局页式 GPU Arena Vertex Pulling 位布局一致）。
pub const TERRAIN_VERTEX_STRIDE_BYTES: usize = 16;

/// 每个体素边长对应 0.5 米，保证 32³ Chunk 恰好为 16 米立方（复用 `voxel` 权威定义）。
pub const VOXEL_METERS: f32 = voxel::VOXEL_SIZE_METERS;
pub use voxel::CHUNK_SIZE_METERS;

/// 打包局部坐标最小边界（米）：覆盖 32³ 块体 `[0, 16]` m、边界外延及过渡带。
pub const PACKED_POS_MIN: f32 = -1.5;
/// 打包局部坐标跨度（米）：`16.0 / 20.0 * 65535 = 52428` 为精确整数，相对旧 24 B 方案保留同精度 16-bit 量化与跨块整除不变量。
pub const PACKED_POS_SPAN: f32 = 20.0;

/// 八面体法线单轴量化位数（`[-2047, 2047]` 偏置至 `[0..=4094]`，全向最大误差 `< 0.06°`，六主轴零误差）。
pub const OCT_NORMAL_BITS: u32 = 12;
pub const OCT_NORMAL_BIAS: i32 = (1 << (OCT_NORMAL_BITS - 1)) - 1;
pub const OCT_NORMAL_MAX: f32 = OCT_NORMAL_BIAS as f32;

/// 自然材质单通道权重位数（7-bit `[0..=127]`，四路权重之和恒等于 `127`，第 4 路由 `127 - w0 - w1 - w2` 精确还原）。
pub const MAT_WEIGHT_BITS: u32 = 7;
pub const MAT_WEIGHT_MAX: u8 = (1 << MAT_WEIGHT_BITS) - 1;

/// `word1` 第 30 位标记：`0` = 自然 4 路混合模式，`1` = 硬方块单材质模式。
pub const WORD1_IS_BLOCK_BIT: u32 = 1 << 30;

/// 16 B（`Uint32x4`）紧凑地形顶点属性：
/// - `w0` (`[0..16)=px`, `[16..32)=py`): `Unorm16` 局部 X/Y（`[-1.5, 18.5]` m）
/// - `w1` (`[0..16)=pz`, `[16..23)=w0`, `[23..30)=w1`, `[30]=is_block`, `[31]=0`): 局部 Z + 前两路权重 + 模式位
/// - `w2` (`[0..32)`): 自然模式打包 `id0..id3`（`4×u8`）；方块模式直接存 32 位 `BlockId`（为未来 `BlockId > 255` 扩展无损保留；当前 `MaterialSlotMap` 查询上限为 256，超限回退槽 0）
/// - `w3` (`[0..12)=nx`, `[12..24)=ny`, `[24..31)=w2`, `[31]=0`): 12-bit 八面体法线 + 第 3 路权重
pub const ATTRIBUTE_PACKED_VERTEX: MeshVertexAttribute = MeshVertexAttribute::new(
    "TerrainPackedVertex",
    0x5645_5244_0000_000A,
    VertexFormat::Uint32x4,
);

const _: () = assert!(VertexFormat::Uint32x4.size() as usize == TERRAIN_VERTEX_STRIDE_BYTES);

/// 可跨 Chunk 复用的网格打包工作区，避免反复分配哈希表与临时索引缓冲。
#[derive(Default)]
pub struct MeshPackScratch {
    head: Vec<u32>,
    entries: Vec<RemapEntry>,
    indices: Vec<u32>,
    packed_vertices: Vec<[u32; 4]>,
    reordered_vertices: Vec<[u32; 4]>,
    tipsify_out_indices: Vec<u32>,
    tipsify_vert_valence: Vec<u32>,
    tipsify_vert_offset: Vec<u32>,
    tipsify_tri_adj: Vec<u32>,
    tipsify_tri_emitted: Vec<u8>,
    tipsify_cache_ts: Vec<u32>,
    tipsify_dead_stack: Vec<u32>,
    tipsify_candidates: Vec<u32>,
    fetch_remap: Vec<u32>,
}

/// 守恒量化后的 4 路自然材质权重（四通道整数之和恒等于 `MAT_WEIGHT_MAX = 127`）。
///
/// 内部数组保持私有，确保外部调用只能经由归一化量化或显式校验入口构造，杜绝非法状态进入编码路径。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedNaturalWeights([u8; 4]);

impl PackedNaturalWeights {
    /// 从浮点权重经 `f64` 清洗归一化与最大余数法量化构造（四通道之和恒等于 `127`）。
    #[must_use]
    pub fn from_f32(weights: [f32; 4]) -> Self {
        Self(quantize_mat_weights(weights))
    }

    /// 从已量化整数权重构造，仅当四通道之和严格等于 `MAT_WEIGHT_MAX`（`127`）时返回 `Some`。
    #[must_use]
    pub const fn try_from_quantized(weights: [u8; 4]) -> Option<Self> {
        let sum = weights[0] as u16 + weights[1] as u16 + weights[2] as u16 + weights[3] as u16;
        if sum == MAT_WEIGHT_MAX as u16 {
            Some(Self(weights))
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_array(self) -> [u8; 4] {
        self.0
    }
}

/// 16 B 顶点内部携带的材质载荷（自然 4 路混合或硬方块单材质）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackedMaterial {
    Natural {
        ids: [u8; 4],
        weights: PackedNaturalWeights,
    },
    Block {
        id: u32,
    },
}

impl PackedMaterial {
    /// 构造自然 4 路混合材质载荷，由唯一权威量化入口保证权重守恒。
    #[must_use]
    pub fn natural(ids: [u8; 4], weights: [f32; 4]) -> Self {
        Self::Natural {
            ids,
            weights: PackedNaturalWeights::from_f32(weights),
        }
    }
}

/// 将局部米制坐标线性量化到 `[0..=65535]`（L0 单步约 `0.31 mm`、L4 `4.88 mm`，相对旧 24 B 方案零精度退化）。
#[inline]
#[must_use]
pub fn encode_packed_pos(pos_m: [f32; 3]) -> [u16; 3] {
    const SCALE: f32 = 65535.0 / PACKED_POS_SPAN;
    [
        ((pos_m[0] - PACKED_POS_MIN) * SCALE + 0.5).clamp(0.0, 65535.0) as u16,
        ((pos_m[1] - PACKED_POS_MIN) * SCALE + 0.5).clamp(0.0, 65535.0) as u16,
        ((pos_m[2] - PACKED_POS_MIN) * SCALE + 0.5).clamp(0.0, 65535.0) as u16,
    ]
}

/// 将 16-bit 量化位置解码回局部米制坐标（与 GPU 解包公式一致）。
#[cfg(test)]
#[inline]
#[must_use]
pub fn decode_packed_pos(packed: [u16; 3]) -> [f32; 3] {
    [
        PACKED_POS_MIN + (f32::from(packed[0]) / 65535.0) * PACKED_POS_SPAN,
        PACKED_POS_MIN + (f32::from(packed[1]) / 65535.0) * PACKED_POS_SPAN,
        PACKED_POS_MIN + (f32::from(packed[2]) / 65535.0) * PACKED_POS_SPAN,
    ]
}

/// 将单位法线执行八面体投影并量化至对称 12-bit 整数 `[-2047, 2047]`（全向最大误差 `< 0.06°`）。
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
    let qx = (ox * OCT_NORMAL_MAX).clamp(-OCT_NORMAL_MAX, OCT_NORMAL_MAX);
    let qy = (oy * OCT_NORMAL_MAX).clamp(-OCT_NORMAL_MAX, OCT_NORMAL_MAX);
    [
        (qx + 0.5_f32.copysign(qx)) as i16,
        (qy + 0.5_f32.copysign(qy)) as i16,
    ]
}

#[cfg(test)]
#[inline]
#[must_use]
pub fn decode_octahedral_normal(packed: [i16; 2]) -> [f32; 3] {
    let ex = (f32::from(packed[0]) / OCT_NORMAL_MAX).clamp(-1.0, 1.0);
    let ey = (f32::from(packed[1]) / OCT_NORMAL_MAX).clamp(-1.0, 1.0);
    let nz = 1.0 - ex.abs() - ey.abs();
    let t = (-nz).max(0.0);
    let wx = if ex >= 0.0 { -t } else { t };
    let wy = if ey >= 0.0 { -t } else { t };
    Vec3::new(ex + wx, ey + wy, nz).normalize().to_array()
}

#[inline]
fn sanitize_weight(w: f32) -> f64 {
    if w.is_finite() && w > 0.0 {
        f64::from(w)
    } else {
        0.0
    }
}

fn quantize_mat_weights_f64(clean: [f64; 4]) -> [u8; 4] {
    let sum: f64 = clean.iter().sum();
    if sum <= 0.0 {
        return [MAT_WEIGHT_MAX, 0, 0, 0];
    }

    let scale = f64::from(MAT_WEIGHT_MAX) / sum;
    let mut out = [0_u8; 4];
    let mut rem = [0.0_f64; 4];
    let mut total = 0_u32;

    for i in 0..4 {
        let exact = clean[i] * scale;
        let base = (exact.floor() as u32).min(u32::from(MAT_WEIGHT_MAX));
        out[i] = base as u8;
        rem[i] = exact - f64::from(base);
        total += base;
    }

    let target = u32::from(MAT_WEIGHT_MAX);
    while total < target {
        let mut best_idx = None;
        let mut best_rem = -1.0_f64;
        for i in 0..4 {
            if clean[i] > 0.0 && out[i] < MAT_WEIGHT_MAX && rem[i] > best_rem {
                best_rem = rem[i];
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else {
            break;
        };
        out[idx] += 1;
        rem[idx] = -1.0;
        total += 1;
    }

    while total > target {
        let mut drop_idx = None;
        let mut smallest_rem = f64::INFINITY;
        for i in 0..4 {
            if out[i] > 0 && rem[i] < smallest_rem {
                smallest_rem = rem[i];
                drop_idx = Some(i);
            }
        }
        let Some(idx) = drop_idx else {
            break;
        };
        out[idx] -= 1;
        rem[idx] = f64::INFINITY;
        total -= 1;
    }

    out
}

/// 将 4 路材质权重经 `f64` 清洗归一化并按最大余数法量化至整数 `[0..=127]`，严格保证四通道之和恒等于 `127`。
#[must_use]
pub fn quantize_mat_weights(weights: [f32; 4]) -> [u8; 4] {
    quantize_mat_weights_f64(weights.map(sanitize_weight))
}

/// 将局部坐标、法线与材质载荷打包为 16 B（`[u32; 4]`）紧凑 GPU 顶点。
#[inline]
#[must_use]
pub fn pack_terrain_vertex(
    pos_m: [f32; 3],
    normal: [f32; 3],
    material: PackedMaterial,
) -> [u32; 4] {
    let [px, py, pz] = encode_packed_pos(pos_m);
    let [nx, ny] = encode_octahedral_normal(normal);
    let qx = (i32::from(nx) + OCT_NORMAL_BIAS) as u32;
    let qy = (i32::from(ny) + OCT_NORMAL_BIAS) as u32;

    let w0 = u32::from(px) | (u32::from(py) << 16);
    match material {
        PackedMaterial::Natural { ids, weights } => {
            let w = weights.as_array();
            let w1 = u32::from(pz)
                | (u32::from(w[0] & MAT_WEIGHT_MAX) << 16)
                | (u32::from(w[1] & MAT_WEIGHT_MAX) << 23);
            let w2 = u32::from_le_bytes(ids);
            let w3 = qx | (qy << 12) | (u32::from(w[2] & MAT_WEIGHT_MAX) << 24);
            [w0, w1, w2, w3]
        }
        PackedMaterial::Block { id } => {
            let w1 = u32::from(pz) | WORD1_IS_BLOCK_BIT;
            let w2 = id;
            let w3 = qx | (qy << 12);
            [w0, w1, w2, w3]
        }
    }
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct UnpackedTerrainVertex {
    pub pos_m: [f32; 3],
    pub normal: [f32; 3],
    pub material: PackedMaterial,
}

#[cfg(test)]
#[must_use]
pub(crate) fn unpack_terrain_vertex(packed: [u32; 4]) -> UnpackedTerrainVertex {
    let px = (packed[0] & 0xFFFF) as u16;
    let py = (packed[0] >> 16) as u16;
    let pz = (packed[1] & 0xFFFF) as u16;
    let pos_m = decode_packed_pos([px, py, pz]);

    let nx = ((packed[3] & 0xFFF) as i32 - OCT_NORMAL_BIAS) as i16;
    let ny = (((packed[3] >> 12) & 0xFFF) as i32 - OCT_NORMAL_BIAS) as i16;
    let normal = decode_octahedral_normal([nx, ny]);

    let is_block = (packed[1] & WORD1_IS_BLOCK_BIT) != 0;
    let material = if is_block {
        PackedMaterial::Block { id: packed[2] }
    } else {
        let ids = packed[2].to_le_bytes();
        let w0 = ((packed[1] >> 16) & u32::from(MAT_WEIGHT_MAX)) as u8;
        let w1 = ((packed[1] >> 23) & u32::from(MAT_WEIGHT_MAX)) as u8;
        let w2 = ((packed[3] >> 24) & u32::from(MAT_WEIGHT_MAX)) as u8;
        let w3 = MAT_WEIGHT_MAX.saturating_sub(w0.saturating_add(w1).saturating_add(w2));
        PackedMaterial::Natural {
            ids,
            weights: PackedNaturalWeights::try_from_quantized([w0, w1, w2, w3])
                .expect("合法打包顶点前三路权重之和不超过 127"),
        }
    };

    UnpackedTerrainVertex {
        pos_m,
        normal,
        material,
    }
}

/// 单 Chunk 打包时的顶点重映射与膨胀率统计。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VertexPackStats {
    pub input_vertices: usize,
    pub output_vertices: usize,
    pub triangle_count: usize,
    pub gpu_bytes: usize,
}

/// 准备上传 GPU 的紧凑地形网格及精确包围盒（零冗余 Bevy `Mesh` 副本）。
#[derive(Debug)]
pub struct PackedTerrainMesh {
    /// 紧凑 16 B × `vertex_count` 小端字节流（严格 16 B 对齐）。
    pub vertex_bytes: Vec<u8>,
    /// `u16` 或 `u32` 小端索引字节流（末尾按 `wgpu` `COPY_BUFFER_ALIGNMENT` 补零对齐至 4 B 倍数）。
    pub index_bytes: Vec<u8>,
    pub vertex_count: u32,
    pub index_count: u32,
    pub index_is_u32: bool,
    pub aabb: Aabb,
    pub stats: VertexPackStats,
    /// 粗 LOD 地下封闭洞穴免太阳阴影标记（直接透传自 `SurfaceGeometry::enclosed_underground`，零顶点开销）。
    pub enclosed_underground: bool,
    /// 粗 LOD 简化前几何误差缩放因子（`∈ [0.35, 1.0]`，L0 与默认情况恒为 `1.0`，随 `MeshLruCache` 复用）。
    pub error_scale: f32,
}

impl PackedTerrainMesh {
    /// 返回结构体自身与顶点/索引缓冲容量之和，供 CPU 驻留 LRU 统计字节预算。
    #[inline]
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.vertex_bytes.capacity() + self.index_bytes.capacity()
    }

    /// 检查已打包顶点流中是否包含任意硬方块单材质顶点（通过 `word1` 第 30 位判定）。
    #[inline]
    #[must_use]
    pub fn has_block_material(&self) -> bool {
        self.vertex_bytes
            .chunks_exact(TERRAIN_VERTEX_STRIDE_BYTES)
            .any(|c| {
                let word1 = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                (word1 & WORD1_IS_BLOCK_BIT) != 0
            })
    }
    /// 按 16 B 步长读取原始打包顶点词（`[u32; 4]`）。
    #[cfg(test)]
    #[must_use]
    pub fn vertex_words(&self) -> Vec<[u32; 4]> {
        self.vertex_bytes
            .chunks_exact(TERRAIN_VERTEX_STRIDE_BYTES)
            .map(|c| {
                [
                    u32::from_le_bytes(c[0..4].try_into().unwrap()),
                    u32::from_le_bytes(c[4..8].try_into().unwrap()),
                    u32::from_le_bytes(c[8..12].try_into().unwrap()),
                    u32::from_le_bytes(c[12..16].try_into().unwrap()),
                ]
            })
            .collect()
    }

    /// 读取真实有效索引值（忽略末尾用于 4 B 对齐的补零字节）。
    #[cfg(test)]
    #[must_use]
    pub fn index_values(&self) -> Vec<u32> {
        let count = self.index_count as usize;
        if self.index_is_u32 {
            self.index_bytes[..count * 4]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        } else {
            self.index_bytes[..count * 2]
                .chunks_exact(2)
                .map(|c| u32::from(u16::from_le_bytes(c.try_into().unwrap())))
                .collect()
        }
    }
}

#[derive(Clone, Copy)]
struct RemapEntry {
    material: PackedMaterial,
    out_idx: u32,
    next: u32,
}

/// 将 `SurfaceGeometry` 转为对齐 4 材质槽位的 16 B 紧凑 GPU 网格。
///
/// 同一三角形的三个角点必须使用相同的有序材质槽位 `[m0, m1, m2, m3]`（或同为方块单材质），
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
    scratch.packed_vertices.clear();
    scratch
        .packed_vertices
        .reserve(input_count + input_count / 16);

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];

    for tri in geometry.indices.chunks_exact(3) {
        let corners = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let (slot_ids, fallback_weights) = align_triangle_materials([
            &geometry.vertices[corners[0]],
            &geometry.vertices[corners[1]],
            &geometry.vertices[corners[2]],
        ]);
        let block_id = decode_block_material(NaturalId(slot_ids[0]));

        for orig_idx in corners {
            let vertex = &geometry.vertices[orig_idx];
            let material = if let Some(bid) = block_id {
                PackedMaterial::Block {
                    id: u32::from(bid.0),
                }
            } else {
                // 使用完整的 u16 槽位匹配权重，再将 NaturalId >= 256 映射到 0 号回退槽并保留其混合权重。
                let weights = PackedNaturalWeights(quantize_mat_weights_f64(remap_weights(
                    vertex,
                    slot_ids,
                    fallback_weights,
                )));
                let nat_ids = slot_ids.map(|id| u8::try_from(id).unwrap_or(0));
                PackedMaterial::Natural {
                    ids: nat_ids,
                    weights,
                }
            };

            if let Some(reused) = find_remapped(scratch, orig_idx, material) {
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

            let out_idx = u32::try_from(scratch.packed_vertices.len())
                .expect("单 Chunk 顶点数不超过 u32 上限");
            scratch
                .packed_vertices
                .push(pack_terrain_vertex(pos_m, vertex.normal, material));
            scratch.indices.push(out_idx);

            let prev = scratch.head[orig_idx];
            let entry_idx = u32::try_from(scratch.entries.len()).expect("重映射表项数不超过 u32");
            scratch.entries.push(RemapEntry {
                material,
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
    if triangle_count > 16 {
        optimize_vertex_cache_and_fetch(scratch);
    }

    let output_vertices = scratch.packed_vertices.len();
    let index_count = u32::try_from(scratch.indices.len()).expect("单 Chunk 索引数不超过 u32 上限");
    let vertex_count = u32::try_from(output_vertices).expect("单 Chunk 顶点数不超过 u32 上限");
    let index_is_u32 = output_vertices > usize::from(u16::MAX);

    let mut vertex_bytes = Vec::with_capacity(output_vertices * TERRAIN_VERTEX_STRIDE_BYTES);
    for v in &scratch.packed_vertices {
        for word in v {
            vertex_bytes.extend_from_slice(&word.to_le_bytes());
        }
    }

    let index_bytes = if !index_is_u32 {
        let extra = if scratch.indices.len() & 1 == 1 { 2 } else { 0 };
        let mut bytes = Vec::with_capacity(scratch.indices.len() * 2 + extra);
        for &i in &scratch.indices {
            bytes.extend_from_slice(&(i as u16).to_le_bytes());
        }
        // wgpu queue.write_buffer 要求写入字节长度为 4 的倍数；index_count 仍保持精确有效索引数。
        if extra > 0 {
            bytes.extend_from_slice(&[0, 0]);
        }
        bytes
    } else {
        let mut bytes = Vec::with_capacity(scratch.indices.len() * 4);
        for &i in &scratch.indices {
            bytes.extend_from_slice(&i.to_le_bytes());
        }
        bytes
    };

    let stats = VertexPackStats {
        input_vertices: input_count,
        output_vertices,
        triangle_count,
        gpu_bytes: vertex_bytes.len() + index_bytes.len(),
    };

    // 包围盒预留 0.5 mm 量化余量，确保 GPU 解包顶点严格落在剔除边界内。
    const QUANT_MARGIN: f32 = 0.0005;
    let aabb = Aabb::from_min_max(
        Vec3::from_array(min) - Vec3::splat(QUANT_MARGIN),
        Vec3::from_array(max) + Vec3::splat(QUANT_MARGIN),
    );
    Some(PackedTerrainMesh {
        vertex_bytes,
        index_bytes,
        vertex_count,
        index_count,
        index_is_u32,
        aabb,
        stats,
        enclosed_underground: geometry.enclosed_underground,
        error_scale: 1.0,
    })
}

/// 标准 `O(V + T)` Tipsify 顶点缓存重排（FIFO K = 16）与单遍首次引用顶点拉取重映射。
///
/// 全程复用 `MeshPackScratch` 内部缓冲（零每块堆分配），严格保持每个三角形内部的 3 顶点 CCW 绕序不变。
fn optimize_vertex_cache_and_fetch(scratch: &mut MeshPackScratch) {
    const CACHE_SIZE: u32 = 16;

    let v_count = scratch.packed_vertices.len();
    let index_len = scratch.indices.len();
    let tri_count = index_len / 3;
    if v_count == 0 || tri_count <= 16 {
        return;
    }

    scratch.tipsify_vert_valence.clear();
    scratch.tipsify_vert_valence.resize(v_count, 0);
    for &idx in &scratch.indices {
        scratch.tipsify_vert_valence[idx as usize] += 1;
    }

    scratch.tipsify_vert_offset.clear();
    scratch.tipsify_vert_offset.resize(v_count + 1, 0);
    let mut sum = 0_u32;
    for v in 0..v_count {
        let count = scratch.tipsify_vert_valence[v];
        scratch.tipsify_vert_offset[v] = sum;
        sum += count;
        scratch.tipsify_vert_valence[v] = 0;
    }
    scratch.tipsify_vert_offset[v_count] = sum;

    scratch.tipsify_tri_adj.resize(sum as usize, 0);
    for t in 0..tri_count {
        let base = t * 3;
        for k in 0..3 {
            let v = scratch.indices[base + k] as usize;
            let write_pos =
                (scratch.tipsify_vert_offset[v] + scratch.tipsify_vert_valence[v]) as usize;
            scratch.tipsify_tri_adj[write_pos] = t as u32;
            scratch.tipsify_vert_valence[v] += 1;
        }
    }

    scratch.tipsify_tri_emitted.clear();
    scratch.tipsify_tri_emitted.resize(tri_count, 0);
    scratch.tipsify_cache_ts.clear();
    scratch.tipsify_cache_ts.resize(v_count, 0);
    scratch.tipsify_dead_stack.clear();
    scratch.tipsify_out_indices.clear();
    scratch.tipsify_out_indices.reserve(index_len);

    let mut timestamp = CACHE_SIZE + 1;
    let mut cursor = 0_usize;
    let mut fan_vertex = usize::MAX;
    while cursor < v_count {
        if scratch.tipsify_vert_valence[cursor] > 0 {
            fan_vertex = cursor;
            cursor += 1;
            break;
        }
        cursor += 1;
    }

    while fan_vertex != usize::MAX {
        scratch.tipsify_candidates.clear();
        let adj_start = scratch.tipsify_vert_offset[fan_vertex] as usize;
        let adj_end = scratch.tipsify_vert_offset[fan_vertex + 1] as usize;
        for idx in adj_start..adj_end {
            let t = scratch.tipsify_tri_adj[idx] as usize;
            if scratch.tipsify_tri_emitted[t] != 0 {
                continue;
            }
            scratch.tipsify_tri_emitted[t] = 1;
            let base = t * 3;
            let i0 = scratch.indices[base];
            let i1 = scratch.indices[base + 1];
            let i2 = scratch.indices[base + 2];
            scratch.tipsify_out_indices.extend_from_slice(&[i0, i1, i2]);
            for v in [i0, i1, i2] {
                let vu = v as usize;
                scratch.tipsify_vert_valence[vu] -= 1;
                scratch.tipsify_candidates.push(v);
                scratch.tipsify_dead_stack.push(v);
                if timestamp - scratch.tipsify_cache_ts[vu] > CACHE_SIZE {
                    scratch.tipsify_cache_ts[vu] = timestamp;
                    timestamp += 1;
                }
            }
        }

        let mut next_vertex = usize::MAX;
        let mut best_priority = -1_i32;
        for &v in &scratch.tipsify_candidates {
            let vu = v as usize;
            let rem = scratch.tipsify_vert_valence[vu];
            if rem == 0 {
                continue;
            }
            let age = timestamp - scratch.tipsify_cache_ts[vu];
            let priority = if age + 2 * rem <= CACHE_SIZE {
                age as i32
            } else {
                0
            };
            if priority > best_priority {
                best_priority = priority;
                next_vertex = vu;
            }
        }

        if next_vertex == usize::MAX {
            while let Some(v) = scratch.tipsify_dead_stack.pop() {
                let vu = v as usize;
                if scratch.tipsify_vert_valence[vu] > 0 {
                    next_vertex = vu;
                    break;
                }
            }
        }

        if next_vertex == usize::MAX {
            while cursor < v_count {
                if scratch.tipsify_vert_valence[cursor] > 0 {
                    next_vertex = cursor;
                    cursor += 1;
                    break;
                }
                cursor += 1;
            }
        }

        fan_vertex = next_vertex;
    }

    debug_assert_eq!(scratch.tipsify_out_indices.len(), index_len);
    std::mem::swap(&mut scratch.indices, &mut scratch.tipsify_out_indices);

    // 紧接线性单遍顶点首次引用重映射：按重排后索引流首次出现序紧凑重排顶点，优化 StorageBuffer 拉取局部性。
    scratch.fetch_remap.clear();
    scratch.fetch_remap.resize(v_count, u32::MAX);
    scratch.reordered_vertices.clear();
    scratch.reordered_vertices.reserve(v_count);

    for idx in &mut scratch.indices {
        let old = *idx as usize;
        let mapped = scratch.fetch_remap[old];
        if mapped == u32::MAX {
            let new_id = scratch.reordered_vertices.len() as u32;
            scratch.fetch_remap[old] = new_id;
            scratch
                .reordered_vertices
                .push(scratch.packed_vertices[old]);
            *idx = new_id;
        } else {
            *idx = mapped;
        }
    }

    debug_assert_eq!(scratch.reordered_vertices.len(), v_count);
    std::mem::swap(
        &mut scratch.packed_vertices,
        &mut scratch.reordered_vertices,
    );
}

#[inline]
fn find_remapped(
    scratch: &MeshPackScratch,
    orig_idx: usize,
    material: PackedMaterial,
) -> Option<u32> {
    let mut cursor = scratch.head[orig_idx];
    while cursor != u32::MAX {
        let entry = scratch.entries[cursor as usize];
        if entry.material == material {
            return Some(entry.out_idx);
        }
        cursor = entry.next;
    }
    None
}

fn align_triangle_materials(corners: [&SurfaceVertex; 3]) -> ([u16; 4], [f64; 4]) {
    let mut accum = [(0_u16, 0.0_f64); 12];
    let mut len = 0_usize;

    for vertex in corners {
        for slot in 0..4 {
            let id = vertex.materials[slot].0;
            let weight = sanitize_weight(vertex.weights[slot]);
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
    let mut fallback_weights = [0.0_f64; 4];
    let sum_w: f64 = accum[..len].iter().map(|&(_, w)| w).sum();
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
    fallback_weights: [f64; 4],
) -> [f64; 4] {
    let mut out = [0.0_f64; 4];
    let mut sum = 0.0_f64;
    for (slot, &id) in slot_ids.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let mut w = 0.0_f64;
        for src in 0..4 {
            if vertex.materials[src].0 == id {
                w += sanitize_weight(vertex.weights[src]);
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
    use mesher::encode_block_material;
    use voxel::{BlockId, NaturalId};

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

    fn unpack_packed_vertices(packed: &PackedTerrainMesh) -> Vec<UnpackedTerrainVertex> {
        assert_eq!(packed.vertex_bytes.len() % TERRAIN_VERTEX_STRIDE_BYTES, 0);
        packed
            .vertex_words()
            .into_iter()
            .map(unpack_terrain_vertex)
            .collect()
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
        assert_eq!(packed.vertex_bytes.len(), 4 * TERRAIN_VERTEX_STRIDE_BYTES);

        let verts = unpack_packed_vertices(&packed);
        for v in &verts {
            let PackedMaterial::Natural { ids, weights } = v.material else {
                panic!("期望自然模式顶点");
            };
            assert_eq!(ids, [1, 2, 0, 0]);
            assert_eq!(
                weights
                    .as_array()
                    .iter()
                    .map(|&w| u16::from(w))
                    .sum::<u16>(),
                127
            );
        }
        let PackedMaterial::Natural { weights: w0, .. } = verts[0].material else {
            unreachable!();
        };
        let PackedMaterial::Natural { weights: w1, .. } = verts[1].material else {
            unreachable!();
        };
        let w0 = w0.as_array();
        let w1 = w1.as_array();
        assert!((f32::from(w0[0]) / 127.0 - 0.8).abs() < 0.008);
        assert!((f32::from(w0[1]) / 127.0 - 0.2).abs() < 0.008);
        assert!((f32::from(w1[0]) / 127.0 - 0.3).abs() < 0.008);
        assert!((f32::from(w1[1]) / 127.0 - 0.7).abs() < 0.008);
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

        let verts = unpack_packed_vertices(&packed);
        assert!(!packed.index_is_u32);
        let indices = packed.index_values();

        for tri in indices.chunks_exact(3) {
            let ids_of = |idx: u32| match verts[idx as usize].material {
                PackedMaterial::Natural { ids, .. } => ids,
                PackedMaterial::Block { .. } => panic!("期望自然模式"),
            };
            assert_eq!(ids_of(tri[0]), ids_of(tri[1]));
            assert_eq!(ids_of(tri[1]), ids_of(tri[2]));
        }
        for v in verts {
            let PackedMaterial::Natural { weights, .. } = v.material else {
                panic!("期望自然模式");
            };
            assert_eq!(
                weights
                    .as_array()
                    .iter()
                    .map(|&w| u16::from(w))
                    .sum::<u16>(),
                127
            );
        }
    }

    /// 构造包含多自然材质过渡带、5+ 材质交界拆点与硬方块补丁的纯 `SurfaceGeometry`（零线程、零地形生成器）。
    fn build_synthetic_terrain_surfaces() -> Vec<SurfaceGeometry> {
        let mut natural_vertices = Vec::new();
        let mut natural_indices = Vec::new();
        let grid = 24_u32;
        let stride = grid + 1;
        for z in 0..=grid {
            for x in 0..=grid {
                let fx = x as f32;
                let fz = z as f32;
                let y = 12.0 + (fx * 0.25).sin() * 2.5 + (fz * 0.20).cos() * 2.0;
                let pairs: &[(u16, f32)] = match (x / 8, z / 8) {
                    (0, 0) => &[(1, 0.8), (2, 0.2)],
                    (1, 0) => &[(1, 0.4), (2, 0.4), (3, 0.2)],
                    (2, 0) => &[(2, 0.5), (3, 0.3), (4, 0.2)],
                    (0, 1) => &[(1, 0.6), (4, 0.4)],
                    (1, 1) => &[(2, 0.4), (3, 0.3), (4, 0.2), (5, 0.1)],
                    (2, 1) => &[(3, 0.5), (5, 0.3), (6, 0.2)],
                    _ => &[(4, 0.7), (6, 0.3)],
                };
                natural_vertices.push(make_vertex([fx + 1.0, y, fz + 1.0], pairs));
            }
        }
        for z in 0..grid {
            for x in 0..grid {
                let i0 = z * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                natural_indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        // 额外构造一块包含自然与硬方块混合表面的区块几何。
        let mut mixed_vertices = Vec::new();
        let mut mixed_indices = Vec::new();
        for z in 0..=12_u32 {
            for x in 0..=12_u32 {
                let mut v =
                    make_vertex([x as f32 + 2.0, 8.0, z as f32 + 2.0], &[(1, 0.7), (3, 0.3)]);
                if x >= 8 && z >= 8 {
                    let block_id = if (x + z).is_multiple_of(2) {
                        BlockId(1)
                    } else {
                        BlockId(2)
                    };
                    let encoded_blk = encode_block_material(block_id);
                    v.materials = [encoded_blk, NaturalId(0), NaturalId(0), NaturalId(0)];
                    v.weights = [1.0, 0.0, 0.0, 0.0];
                }
                mixed_vertices.push(v);
            }
        }
        for z in 0..12_u32 {
            for x in 0..12_u32 {
                let i0 = z * 13 + x;
                let i1 = i0 + 1;
                let i2 = i0 + 13;
                let i3 = i2 + 1;
                mixed_indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        vec![
            SurfaceGeometry {
                vertices: natural_vertices,
                indices: natural_indices,
                enclosed_underground: false,
            },
            SurfaceGeometry {
                vertices: mixed_vertices,
                indices: mixed_indices,
                enclosed_underground: false,
            },
        ]
    }

    #[test]
    fn real_terrain_vertex_split_inflation_stays_low() {
        let geometries = build_synthetic_terrain_surfaces();
        let mut scratch = MeshPackScratch::default();
        let mut total_in = 0_usize;
        let mut total_out = 0_usize;
        let mut total_tris = 0_usize;

        for geometry in &geometries {
            if let Some(packed) = pack_terrain_mesh(geometry, &mut scratch) {
                total_in += packed.stats.input_vertices;
                total_out += packed.stats.output_vertices;
                total_tris += packed.stats.triangle_count;
                assert_eq!(
                    packed.vertex_bytes.len(),
                    packed.stats.output_vertices * TERRAIN_VERTEX_STRIDE_BYTES
                );
                assert_eq!(packed.index_bytes.len() % 4, 0);
                assert_eq!(
                    packed.stats.gpu_bytes,
                    packed.vertex_bytes.len() + packed.index_bytes.len()
                );

                let verts = unpack_packed_vertices(&packed);
                assert!(!packed.index_is_u32);
                let indices = packed.index_values();
                assert_eq!(
                    packed.index_bytes.len(),
                    (indices.len() * 2).next_multiple_of(4)
                );
                #[derive(Debug, PartialEq, Eq)]
                enum TriMaterialKey {
                    Natural([u8; 4]),
                    Block(u32),
                }
                for tri in indices.chunks_exact(3) {
                    let key_of = |idx: u32| match verts[idx as usize].material {
                        PackedMaterial::Natural { ids, .. } => TriMaterialKey::Natural(ids),
                        PackedMaterial::Block { id } => TriMaterialKey::Block(id),
                    };
                    let a = key_of(tri[0]);
                    assert_eq!(a, key_of(tri[1]));
                    assert_eq!(a, key_of(tri[2]));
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
    fn packed_position_precision_matches_24b_baseline_and_preserves_interchunk_step() {
        let mut max_l0_err = 0.0_f32;
        for &vx in &[-1.25_f32, -0.5, 0.0, 0.375, 16.0, 31.875, 32.0, 32.5, 33.25] {
            let pos = [vx * VOXEL_METERS, 8.1234, (32.0 - vx) * VOXEL_METERS];
            let packed = pack_terrain_vertex(
                pos,
                [0.0, 1.0, 0.0],
                PackedMaterial::natural([1, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            );
            let decoded = unpack_terrain_vertex(packed).pos_m;
            for axis in 0..3 {
                max_l0_err = max_l0_err.max((decoded[axis] - pos[axis]).abs());
            }
        }
        assert!(max_l0_err < 2e-4, "L0 位置量化误差超限: {max_l0_err}");

        // 相对旧 24 B 方案零精度退化：保留相同 16-bit 量化与 `52428` 跨块整除不变量（x 与 x + 16.0）。
        // 在 L4（16× 缩放）下单轴最大量化步长为 16 × (20.0 / 65535) ≈ 4.88 mm，同级跨块偏移完全对称。
        for &sample_x in &[
            0.0_f32, 0.015_625, 0.031_25, 0.062_5, 0.123, 0.25, 0.5, 1.25,
        ] {
            let seam_a = encode_packed_pos([sample_x, 5.678, 9.012]);
            let seam_b = encode_packed_pos([CHUNK_SIZE_METERS + sample_x, 5.678, 9.012]);
            assert_eq!(seam_b[0] - seam_a[0], 52_428);
            let l4_world_gap = ((decode_packed_pos(seam_b)[0] - decode_packed_pos(seam_a)[0])
                - CHUNK_SIZE_METERS)
                .abs()
                * 16.0;
            assert!(
                l4_world_gap < 2e-4,
                "同级跨块 52428 步长在 16× 缩放下偏差过大: {l4_world_gap}"
            );
        }

        // L4 单轴世界坐标最大量化误差：16 × (20.0 / 65535 / 2) ≈ 2.44 mm < 2.5 mm（相对旧 24 B 零退化）。
        let mut max_l4_world_err = 0.0_f32;
        for step in 0..=400_u32 {
            let local_x = (step as f32 / 400.0) * 16.25;
            let q = encode_packed_pos([local_x, 0.0, 0.0]);
            let decoded_x = decode_packed_pos(q)[0];
            max_l4_world_err = max_l4_world_err.max((decoded_x - local_x).abs() * 16.0);
        }
        assert!(
            max_l4_world_err < 0.0025,
            "L4 粗块世界位置最大量化误差超限: {max_l4_world_err:.6} m"
        );
    }

    #[test]
    fn packed_normal_octahedral_12bit_roundtrip_all_octants() {
        let cardinals = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for dir in cardinals {
            let packed = pack_terrain_vertex(
                [8.0, 8.0, 8.0],
                dir,
                PackedMaterial::natural([1, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]),
            );
            let decoded = Vec3::from_array(unpack_terrain_vertex(packed).normal);
            let deg = Vec3::from_array(dir)
                .dot(decoded)
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            assert!(deg < 1e-4, "六主轴法线必须零误差还原: {dir:?} -> {deg}°");
        }

        let mut dirs = Vec::new();
        for sx in [-1.0_f32, -0.45, 0.0, 0.45, 1.0] {
            for sy in [-1.0_f32, -0.37, 0.13, 0.37, 1.0] {
                for sz in [-1.0_f32, -0.15, 0.15, 0.72, 1.0] {
                    if sx != 0.0 || sy != 0.0 || sz != 0.0 {
                        dirs.push(Vec3::new(sx, sy, sz).normalize().to_array());
                    }
                }
            }
        }
        let mut max_deg = 0.0_f32;
        for dir in dirs {
            let packed =
                pack_terrain_vertex([4.0, 8.0, 12.0], dir, PackedMaterial::Block { id: 1 });
            let decoded = Vec3::from_array(unpack_terrain_vertex(packed).normal);
            assert!(decoded.is_finite());
            let deg = Vec3::from_array(dir)
                .dot(decoded)
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            max_deg = max_deg.max(deg);
        }
        assert!(
            max_deg < 0.065,
            "12-bit 八面体法线最大误差超限: {max_deg:.4}°"
        );

        let fallback = decode_octahedral_normal(encode_octahedral_normal([0.0, 0.0, 0.0]));
        assert_eq!(fallback, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn natural_four_way_weights_conserve_across_boundaries_and_rounding() {
        let cases: [[f32; 4]; 14] = [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.4, 0.3, 0.2, 0.1],
            [0.999, 0.001, 0.0, 0.0],
            [0.0001, 0.0001, 0.0001, 0.9997],
            [0.004, 0.004, 0.004, 0.988],
            [0.0, 0.0, 0.0, 0.0],
            [-0.5, f32::NAN, 0.6, 0.4],
            [f32::INFINITY, 0.3, 0.7, -1.0],
            [f32::MAX, f32::MAX, 0.0, 0.0],
            [f32::MIN_POSITIVE, f32::MIN_POSITIVE, 0.0, 0.0],
            [1e-42_f32, 1e-42_f32, 0.0, 0.0],
        ];

        for weights in cases {
            let q = quantize_mat_weights(weights);
            let sum: u16 = q.iter().map(|&b| u16::from(b)).sum();
            assert_eq!(
                sum,
                u16::from(MAT_WEIGHT_MAX),
                "权重 {weights:?} 量化结果 {q:?} 之和必须恒等于 127"
            );
            assert!(
                u16::from(q[0]) + u16::from(q[1]) + u16::from(q[2]) <= u16::from(MAT_WEIGHT_MAX),
                "前三路权重之和不可超过 127，避免第 4 路还原下溢"
            );

            // 验证零输入槽位（含 NaN/Inf/负值清洗后为零）不会平白分配到非零权重（全零回退除外）。
            let clean_positive = weights.map(|w| w.is_finite() && w > 0.0);
            if clean_positive.iter().any(|&p| p) {
                for i in 0..4 {
                    if !clean_positive[i] {
                        assert_eq!(q[i], 0, "零输入通道 {i} 不应获得权重: {weights:?} -> {q:?}");
                    }
                }
            }

            let mat = PackedMaterial::natural([11, 22, 33, 44], weights);
            let packed = pack_terrain_vertex([1.25, 2.5, 3.75], [0.0, 1.0, 0.0], mat);
            let unpacked = unpack_terrain_vertex(packed);
            assert_eq!(
                unpacked.material, mat,
                "16 B 位域打包与解包必须无损还原四路权重与材质 ID"
            );
        }

        // 极端对称输入：f32::MAX / f32::MIN_POSITIVE / 次正规数均不得溢出为 [1,1,0,0] 或 [127,127,0,0]。
        assert_eq!(
            quantize_mat_weights([f32::MAX, f32::MAX, 0.0, 0.0]),
            [64, 63, 0, 0]
        );
        assert_eq!(
            quantize_mat_weights([f32::MIN_POSITIVE, f32::MIN_POSITIVE, 0.0, 0.0]),
            [64, 63, 0, 0]
        );
        assert_eq!(
            quantize_mat_weights([1e-42_f32, 1e-42_f32, 0.0, 0.0]),
            [64, 63, 0, 0]
        );

        // 不变量归属验证：非法手工重量数组无法通过公开入口构造。
        assert!(PackedNaturalWeights::try_from_quantized([64, 64, 64, 63]).is_none());
        assert!(PackedNaturalWeights::try_from_quantized([64, 63, 0, 0]).is_some());
    }

    #[test]
    fn extreme_mesh_weights_and_inf_inputs_sanitize_consistently() {
        let mut scratch = MeshPackScratch::default();

        // 1. [(1, +inf), (2, 1.0)]：非有限权重清洗后应统一退化为 100% 材质 2，而不是因 sum=inf 产生 NaN 后吞掉材质 2。
        let inf_geom = SurfaceGeometry {
            vertices: vec![
                make_vertex([0.0, 0.0, 0.0], &[(1, f32::INFINITY), (2, 1.0)]),
                make_vertex([1.0, 0.0, 0.0], &[(1, f32::INFINITY), (2, 1.0)]),
                make_vertex([0.0, 0.0, 1.0], &[(1, f32::INFINITY), (2, 1.0)]),
            ],
            indices: vec![0, 1, 2],
            enclosed_underground: false,
        };
        let inf_packed = pack_terrain_mesh(&inf_geom, &mut scratch).expect("应成功打包");
        for v in unpack_packed_vertices(&inf_packed) {
            let PackedMaterial::Natural { ids, weights } = v.material else {
                panic!("期望自然模式");
            };
            assert_eq!(ids, [2, 0, 0, 0]);
            assert_eq!(weights.as_array(), [127, 0, 0, 0]);
        }

        // 2. [(1, f32::MAX), (2, f32::MAX)]：f64 归一化不得溢出为 inf，保持 64/63 均衡分割。
        let max_geom = SurfaceGeometry {
            vertices: vec![
                make_vertex([0.0, 0.0, 0.0], &[(1, f32::MAX), (2, f32::MAX)]),
                make_vertex([1.0, 0.0, 0.0], &[(1, f32::MAX), (2, f32::MAX)]),
                make_vertex([0.0, 0.0, 1.0], &[(1, f32::MAX), (2, f32::MAX)]),
            ],
            indices: vec![0, 1, 2],
            enclosed_underground: false,
        };
        let max_packed = pack_terrain_mesh(&max_geom, &mut scratch).expect("应成功打包");
        for v in unpack_packed_vertices(&max_packed) {
            let PackedMaterial::Natural { ids, weights } = v.material else {
                panic!("期望自然模式");
            };
            assert_eq!(ids, [1, 2, 0, 0]);
            assert_eq!(weights.as_array(), [64, 63, 0, 0]);
        }
    }

    #[test]
    fn out_of_range_natural_id_preserves_weight_for_slot0_fallback() {
        let mut scratch = MeshPackScratch::default();

        // 反例：[(1, 0.5), (256, 0.5)]。越界 NaturalId(256) 映射到 0 号回退槽，但必须保留其 0.5 混合权重，
        // 不可在 remap_weights 中被丢弃而静默变成 100% 材质 1。
        let geom = SurfaceGeometry {
            vertices: vec![
                make_vertex([0.0, 0.0, 0.0], &[(1, 0.5), (256, 0.5)]),
                make_vertex([1.0, 0.0, 0.0], &[(1, 0.5), (256, 0.5)]),
                make_vertex([0.0, 0.0, 1.0], &[(1, 0.5), (256, 0.5)]),
            ],
            indices: vec![0, 1, 2],
            enclosed_underground: false,
        };
        let packed = pack_terrain_mesh(&geom, &mut scratch).expect("应成功打包");
        for v in unpack_packed_vertices(&packed) {
            let PackedMaterial::Natural { ids, weights } = v.material else {
                panic!("期望自然模式");
            };
            assert_eq!(ids, [1, 0, 0, 0]);
            assert_eq!(weights.as_array(), [64, 63, 0, 0]);
        }

        // 多路越界 NaturalId(256) 与 NaturalId(257) 共同参与混合时，各自槽位均保留精确权重，供着色器合并采样 0 号回退槽。
        let multi_geom = SurfaceGeometry {
            vertices: vec![
                make_vertex([0.0, 0.0, 0.0], &[(1, 0.4), (256, 0.3), (257, 0.3)]),
                make_vertex([1.0, 0.0, 0.0], &[(1, 0.4), (256, 0.3), (257, 0.3)]),
                make_vertex([0.0, 0.0, 1.0], &[(1, 0.4), (256, 0.3), (257, 0.3)]),
            ],
            indices: vec![0, 1, 2],
            enclosed_underground: false,
        };
        let multi_packed = pack_terrain_mesh(&multi_geom, &mut scratch).expect("应成功打包");
        assert!(
            !multi_packed.has_block_material(),
            "纯自然顶点（含高权重位）不得误判为包含硬方块材质"
        );
        for v in unpack_packed_vertices(&multi_packed) {
            let PackedMaterial::Natural { ids, weights } = v.material else {
                panic!("期望自然模式");
            };
            assert_eq!(ids, [1, 0, 0, 0]);
            assert_eq!(weights.as_array(), [51, 38, 38, 0]);
        }
    }

    #[test]
    fn block_and_natural_mode_switching_preserves_large_block_ids() {
        // 1. 顶点级编解码验证：自然模式 [0..=255] 与方块模式 32 位 BlockId 载荷无损隔离；
        // 当前 GPU MaterialSlotMap 查询上限仍为 256（超限回退槽 0），顶点位布局为未来 BlockId > 255 扩展保留完整载荷。
        for &bid in &[1_u32, 255, 256, 1024, 32_767, 65_535, 131_071] {
            let packed = pack_terrain_vertex(
                [8.0, 8.0, 8.0],
                [0.0, 0.0, -1.0],
                PackedMaterial::Block { id: bid },
            );
            let unpacked = unpack_terrain_vertex(packed);
            assert_eq!(unpacked.material, PackedMaterial::Block { id: bid });
        }

        let nat_mat = PackedMaterial::natural([1, 128, 255, 0], [40.0, 40.0, 47.0, 0.0]);
        let nat_packed = pack_terrain_vertex([8.0, 8.0, 8.0], [0.0, 1.0, 0.0], nat_mat);
        assert_eq!(unpack_terrain_vertex(nat_packed).material, nat_mat);

        // 2. 混合网格级验证：同一 Chunk 内同时包含自然三角形与 BlockId(300) 硬方块三角形，打包互不串扰。
        let block_id_300 = BlockId(300);
        let encoded_blk = encode_block_material(block_id_300);
        let geometry = SurfaceGeometry {
            vertices: vec![
                make_vertex([0.0, 0.0, 0.0], &[(2, 0.6), (255, 0.4)]),
                make_vertex([1.0, 0.0, 0.0], &[(2, 0.3), (255, 0.7)]),
                make_vertex([0.0, 0.0, 1.0], &[(2, 0.5), (255, 0.5)]),
                SurfaceVertex {
                    position: [2.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [encoded_blk, NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
                SurfaceVertex {
                    position: [3.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [encoded_blk, NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
                SurfaceVertex {
                    position: [2.0, 0.0, 1.0],
                    normal: [0.0, 1.0, 0.0],
                    materials: [encoded_blk, NaturalId(0), NaturalId(0), NaturalId(0)],
                    weights: [1.0, 0.0, 0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2, 3, 4, 5],
            enclosed_underground: false,
        };

        let mut scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&geometry, &mut scratch).expect("混合网格应成功打包");
        assert!(
            packed.has_block_material(),
            "包含硬方块三角形的混合网格必须识别为包含硬方块材质"
        );
        assert_eq!(packed.vertex_bytes.len(), 6 * TERRAIN_VERTEX_STRIDE_BYTES);
        let verts = unpack_packed_vertices(&packed);
        assert_eq!(verts.len(), 6);
        let nat_count = verts
            .iter()
            .filter(|v| {
                matches!(
                    v.material,
                    PackedMaterial::Natural {
                        ids: [2, 255, 0, 0],
                        ..
                    }
                )
            })
            .count();
        let blk_count = verts
            .iter()
            .filter(|v| v.material == PackedMaterial::Block { id: 300 })
            .count();
        assert_eq!(nat_count, 3);
        assert_eq!(blk_count, 3);
        let indices = packed.index_values();
        for tri in indices.chunks_exact(3) {
            let tri_mats = [0, 1, 2].map(|k| verts[tri[k] as usize].material);
            match tri_mats[0] {
                PackedMaterial::Natural { ids: ids0, .. } => {
                    for m in tri_mats {
                        let PackedMaterial::Natural { ids, weights } = m else {
                            panic!("同一三角形内不可混用自然与方块模式");
                        };
                        assert_eq!(ids, ids0);
                        assert_eq!(
                            weights
                                .as_array()
                                .iter()
                                .map(|&w| u16::from(w))
                                .sum::<u16>(),
                            127
                        );
                    }
                }
                PackedMaterial::Block { id: id0 } => {
                    for m in tri_mats {
                        assert_eq!(m, PackedMaterial::Block { id: id0 });
                    }
                }
            }
        }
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
        assert_eq!(
            u16_packed.vertex_bytes.len(),
            3 * TERRAIN_VERTEX_STRIDE_BYTES
        );
        assert!(!u16_packed.index_is_u32);
        assert_eq!(u16_packed.index_count, 3);
        // 单三角形 3 个 u16 原始 6 B 必须补零对齐至 8 B 以满足 wgpu 4 B 复制约束。
        assert_eq!(u16_packed.index_bytes.len(), 8);
        assert_eq!(&u16_packed.index_bytes[6..8], &[0, 0]);
        assert_eq!(u16_packed.stats.gpu_bytes, 3 * 16 + 8);

        // 所有 65_535 个顶点均被引用的满载网格，依然走 U16 且字节数按 4 B 对齐。
        let mut full_u16 = make_n_verts(65_535);
        full_u16.indices = (0..65_535_u32).collect();
        let full_u16_packed = pack_terrain_mesh(&full_u16, &mut scratch).unwrap();
        assert!(!full_u16_packed.index_is_u32);
        assert_eq!(full_u16_packed.index_count, 65_535);
        assert_eq!(
            full_u16_packed.index_bytes.len(),
            (65_535 * 2_usize).next_multiple_of(4)
        );
        assert_eq!(
            full_u16_packed.stats.gpu_bytes,
            65_535 * 16 + (65_535 * 2_usize).next_multiple_of(4)
        );

        // 65_536 顶点（补齐 3 的倍数个索引以覆盖 0..=65_535）必须安全回退 U32 索引。
        let mut u32_geom = make_n_verts(65_536);
        u32_geom.indices = (0..65_536_u32).chain([0, 1]).collect();
        let u32_packed = pack_terrain_mesh(&u32_geom, &mut scratch).unwrap();
        assert_eq!(u32_packed.stats.output_vertices, 65_536);
        assert!(u32_packed.index_is_u32);
        assert_eq!(u32_packed.index_count, 65_538);
        assert_eq!(u32_packed.index_bytes.len(), 65_538 * 4);
        assert_eq!(u32_packed.stats.gpu_bytes, 65_536 * 16 + 65_538 * 4);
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
            let verts = unpack_packed_vertices(&packed);
            let PackedMaterial::Natural {
                ids: corner_ids,
                weights: corner_w,
            } = verts[2].material
            else {
                panic!("期望自然模式");
            };

            for (logical_idx, &logical_id) in [a, b, c, d].iter().enumerate() {
                let target_id = u8::try_from(logical_id).unwrap();
                let slot = corner_ids
                    .iter()
                    .position(|&id| id == target_id)
                    .expect("幸存材质必须出现在槽位中");
                let actual_w = f32::from(corner_w.as_array()[slot]) / f32::from(MAT_WEIGHT_MAX);
                assert!(
                    (actual_w - expected_logical[logical_idx]).abs() < 0.015,
                    "ID 排列 {perm:?} 下逻辑材质 {logical_idx} (id={logical_id}) 权重漂移: 期望 {}, 实际 {actual_w}",
                    expected_logical[logical_idx]
                );
            }
        }
    }

    fn compute_fifo_acmr(indices: &[u32], cache_size: usize) -> f64 {
        use std::collections::VecDeque;
        let tri_count = indices.len() / 3;
        if tri_count == 0 {
            return 0.0;
        }
        let mut cache = VecDeque::with_capacity(cache_size);
        let mut misses = 0_usize;
        for &idx in indices {
            if !cache.contains(&idx) {
                misses += 1;
                if cache.len() == cache_size {
                    cache.pop_front();
                }
                cache.push_back(idx);
            }
        }
        misses as f64 / tri_count as f64
    }

    #[test]
    fn tipsify_and_fetch_remap_preserve_geometry_winding_and_reduce_acmr() {
        // 构造 32×32（大于 cache size 16 的行跨度）混合材质曲面网格，验证 Tipsify + 首次引用重映射。
        let grid = 32_u32;
        let stride = grid + 1;
        let mut vertices = Vec::with_capacity((stride * stride) as usize);
        let mut indices = Vec::with_capacity((grid * grid * 6) as usize);

        for z in 0..=grid {
            for x in 0..=grid {
                let fx = x as f32;
                let fz = z as f32;
                let y = 10.0 + (fx * 0.25).sin() * 2.0 + (fz * 0.3).cos() * 1.5;
                let n = Vec3::new(-(fx * 0.25).cos() * 0.5, 1.0, (fz * 0.3).sin() * 0.45)
                    .normalize()
                    .to_array();
                let mat = if x < 16 {
                    &[(1_u16, 0.7_f32), (2, 0.3)][..]
                } else {
                    &[(2, 0.6), (3, 0.4)][..]
                };
                let mut v = make_vertex([fx * 0.5, y * 0.5, fz * 0.5], mat);
                v.normal = n;
                vertices.push(v);
            }
        }

        for z in 0..grid {
            for x in 0..grid {
                let i0 = z * stride + x;
                let i1 = i0 + 1;
                let i2 = i0 + stride;
                let i3 = i2 + 1;
                indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
            }
        }

        // 打乱三角形发射顺序模拟非局部网格流，同时保留完整单三角形 CCW 绕序。
        let tri_total = indices.len() / 3;
        let mut shuffled_indices = Vec::with_capacity(indices.len());
        for step in 0..tri_total {
            let src_tri = (step * 97) % tri_total;
            let base = src_tri * 3;
            shuffled_indices.extend_from_slice(&indices[base..base + 3]);
        }

        let geometry = SurfaceGeometry {
            vertices,
            indices: shuffled_indices,
            enclosed_underground: false,
        };

        let mut scratch = MeshPackScratch::default();
        let packed = pack_terrain_mesh(&geometry, &mut scratch).expect("大网格必须成功打包");
        let out_verts = packed.vertex_words();
        let out_indices = packed.index_values();

        assert_eq!(packed.stats.input_vertices, geometry.vertices.len());
        assert_eq!(packed.stats.output_vertices, out_verts.len());
        assert_eq!(packed.index_count as usize, out_indices.len());
        assert_eq!(packed.stats.triangle_count, tri_total);
        assert!(
            out_indices
                .iter()
                .all(|&idx| (idx as usize) < out_verts.len())
        );

        // 验证首次引用紧凑顺序：顶点首次出现在索引流中的序号必须严格单调递增 0, 1, 2, ...
        let mut next_expected_first = 0_u32;
        for &idx in &out_indices {
            if idx >= next_expected_first {
                assert_eq!(idx, next_expected_first);
                next_expected_first += 1;
            }
        }
        assert_eq!(next_expected_first as usize, out_verts.len());

        // 验证集合等价与单三角形 CCW 绕序完全一致（按几何量化后顶点三元组集合对比）。
        let canonical_tri = |tri_words: [[u32; 4]; 3]| -> [[u32; 4]; 3] {
            let min_pos = if tri_words[0] <= tri_words[1] && tri_words[0] <= tri_words[2] {
                0
            } else if tri_words[1] <= tri_words[2] {
                1
            } else {
                2
            };
            [
                tri_words[min_pos],
                tri_words[(min_pos + 1) % 3],
                tri_words[(min_pos + 2) % 3],
            ]
        };

        let mut expected_tris = Vec::with_capacity(tri_total);
        for tri in geometry.indices.chunks_exact(3) {
            let corners = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            let (slot_ids, fallback_weights) = align_triangle_materials([
                &geometry.vertices[corners[0]],
                &geometry.vertices[corners[1]],
                &geometry.vertices[corners[2]],
            ]);
            let tri_words: [[u32; 4]; 3] = std::array::from_fn(|k| {
                let v = &geometry.vertices[corners[k]];
                let weights = PackedNaturalWeights(quantize_mat_weights_f64(remap_weights(
                    v,
                    slot_ids,
                    fallback_weights,
                )));
                let mat = PackedMaterial::Natural {
                    ids: slot_ids.map(|id| u8::try_from(id).unwrap_or(0)),
                    weights,
                };
                let pos_m = [
                    v.position[0] * VOXEL_METERS,
                    v.position[1] * VOXEL_METERS,
                    v.position[2] * VOXEL_METERS,
                ];
                pack_terrain_vertex(pos_m, v.normal, mat)
            });
            expected_tris.push(canonical_tri(tri_words));
        }

        let mut actual_tris: Vec<[[u32; 4]; 3]> = out_indices
            .chunks_exact(3)
            .map(|tri| {
                canonical_tri([
                    out_verts[tri[0] as usize],
                    out_verts[tri[1] as usize],
                    out_verts[tri[2] as usize],
                ])
            })
            .collect();

        expected_tris.sort_unstable();
        actual_tris.sort_unstable();
        assert_eq!(actual_tris, expected_tris);

        // 验证打乱输入 ACMR 与标准行序网格 ACMR 均因 Tipsify 而严格下降。
        let before_shuffled_acmr = compute_fifo_acmr(&geometry.indices, 16);
        let before_row_acmr = compute_fifo_acmr(&indices, 16);
        let after_acmr = compute_fifo_acmr(&out_indices, 16);
        assert!(
            after_acmr < before_shuffled_acmr && after_acmr < before_row_acmr,
            "Tipsify 后 ACMR 必须严格下降: shuffled={before_shuffled_acmr:.3}, row={before_row_acmr:.3}, after={after_acmr:.3}"
        );
    }
}
