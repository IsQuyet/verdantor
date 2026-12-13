use std::mem::size_of;

use voxel::{BlockId, CHUNK_EDGE_USIZE, NaturalId, NaturalSample};

use crate::block_mesh::append_block_mesh;
use crate::contact_surface::{ClipTriangle, SolidBox, clip_contact_surface};
use crate::light::{DEFAULT_VERTEX_LIGHT, LightSampleGrid};
use crate::neighborhood::{
    BLOCK_VOLUME, ChunkNeighborhood, FIELD_EDGE, FIELD_EDGE2, FIELD_VOLUME, HALO,
};

const CELL_EDGE: usize = CHUNK_EDGE_USIZE + 1;
const CELL_EDGE2: usize = CELL_EDGE * CELL_EDGE;
const CELL_VOLUME: usize = CELL_EDGE * CELL_EDGE * CELL_EDGE;
pub(crate) const INVALID_VERTEX: u32 = u32::MAX;
const SURFACE_F32: f32 = NaturalSample::SURFACE as f32;

/// 零拆点紧凑地形顶点（52 字节，渲染与碰撞共享）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub materials: [NaturalId; 4],
    pub weights: [f32; 4],
    /// `[r, g, b, sky]` 体素光照采样值，每通道 `0..=15`。
    pub light: [u8; 4],
}

const _: () = assert!(size_of::<SurfaceVertex>() == 52);

/// 单个 Chunk 的自然曲面几何输出（局部坐标，渲染与 M3 物理碰撞共享同一 `Arc<SurfaceGeometry>`）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SurfaceGeometry {
    pub vertices: Vec<SurfaceVertex>,
    pub indices: Vec<u32>,
}

impl SurfaceGeometry {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.vertices.len() * size_of::<SurfaceVertex>() + self.indices.len() * size_of::<u32>()
    }
}

#[derive(Debug, Clone, Copy)]
struct BoundaryEdge {
    lo: u32,
    hi: u32,
    dir: i8,
}

/// 可跨 Chunk 复用的 SurfaceNets / BlockMesh / ContactSurface 私有工作缓冲。
#[derive(Debug, Default)]
pub struct SurfaceScratch {
    densities: Vec<u8>,
    materials: Vec<NaturalId>,
    cell_vertices: Vec<u32>,
    mat_accum: Vec<(NaturalId, f32)>,
    boundary_edges: Vec<BoundaryEdge>,
    skirt_remap: Vec<u32>,
    blocks: Vec<BlockId>,
    center_has_blocks: bool,
    halo_has_blocks: bool,
    nat_vertices: Vec<SurfaceVertex>,
    nat_indices: Vec<u32>,
    contact_remap: Vec<u32>,
    contact_boxes: Vec<SolidBox>,
    contact_fragments: Vec<ClipTriangle>,
    contact_next: Vec<ClipTriangle>,
}

impl SurfaceScratch {
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.densities.capacity() * size_of::<u8>()
            + self.materials.capacity() * size_of::<NaturalId>()
            + self.cell_vertices.capacity() * size_of::<u32>()
            + self.mat_accum.capacity() * size_of::<(NaturalId, f32)>()
            + self.boundary_edges.capacity() * size_of::<BoundaryEdge>()
            + self.skirt_remap.capacity() * size_of::<u32>()
            + self.blocks.capacity() * size_of::<BlockId>()
            + self.nat_vertices.capacity() * size_of::<SurfaceVertex>()
            + self.nat_indices.capacity() * size_of::<u32>()
            + self.contact_remap.capacity() * size_of::<u32>()
            + self.contact_boxes.capacity() * size_of::<SolidBox>()
            + self.contact_fragments.capacity() * size_of::<ClipTriangle>()
            + self.contact_next.capacity() * size_of::<ClipTriangle>()
    }

    /// 准备并返回可写的 36³ 密度与材料边带缓冲，供 LOD 粗采样直接填充。
    pub fn halo_buffers_mut(&mut self) -> (&mut [u8], &mut [NaturalId]) {
        if self.densities.len() != FIELD_VOLUME {
            self.densities.resize(FIELD_VOLUME, u8::MAX);
            self.materials.resize(FIELD_VOLUME, NaturalId(0));
        }
        (&mut self.densities, &mut self.materials)
    }

    /// 准备并返回可写的 34³ 硬方块边带缓冲，供粗层或自定义采样直接填充。
    pub fn block_halo_buffer_mut(&mut self) -> &mut [BlockId] {
        if self.blocks.len() != BLOCK_VOLUME {
            self.blocks.resize(BLOCK_VOLUME, BlockId(0));
        }
        &mut self.blocks
    }

    /// 应用已填充的 34³ 硬方块边带缓冲：先裁剪自然接触面，再追加中心区贪心硬方块网格。
    pub fn apply_block_halo_to_surface(
        &mut self,
        center_has_blocks: bool,
        halo_has_blocks: bool,
        out: &mut SurfaceGeometry,
    ) {
        self.center_has_blocks = center_has_blocks;
        self.halo_has_blocks = halo_has_blocks;
        if !halo_has_blocks {
            return;
        }
        if !out.indices.is_empty() {
            self.clip_contact_decoded(out);
        }
        if center_has_blocks {
            self.append_block_mesh_decoded(out);
        }
    }

    /// 仅解包 36³ 自然边带到复用缓冲；若邻域处于等值面同侧则 O(1) 早退并返回 `false`。
    pub fn decode_halo(&mut self, neighborhood: &ChunkNeighborhood<'_>) -> bool {
        if neighborhood.all_uniform_same_side() {
            return false;
        }
        if self.densities.len() != FIELD_VOLUME {
            self.densities.resize(FIELD_VOLUME, u8::MAX);
            self.materials.resize(FIELD_VOLUME, NaturalId(0));
        }
        neighborhood.decode_halo(&mut self.densities, &mut self.materials)
    }

    /// 解包 34³ 硬方块边带到复用缓冲；若中心与 1 格邻域均无硬方块则 O(1) 早退并返回 `false`。
    pub fn decode_block_halo(&mut self, neighborhood: &ChunkNeighborhood<'_>) -> bool {
        if !neighborhood.any_potential_blocks() {
            self.center_has_blocks = false;
            self.halo_has_blocks = false;
            return false;
        }
        if self.blocks.len() != BLOCK_VOLUME {
            self.blocks.resize(BLOCK_VOLUME, BlockId(0));
        }
        let (center_has, halo_has) = neighborhood.decode_block_halo(&mut self.blocks);
        self.center_has_blocks = center_has;
        self.halo_has_blocks = halo_has;
        halo_has
    }

    /// 使用已解包的 34³ 方块边带对 `out` 中的自然曲面执行交界裁剪。
    pub fn clip_contact_decoded(&mut self, out: &mut SurfaceGeometry) {
        if !self.halo_has_blocks || out.indices.is_empty() {
            return;
        }
        let Ok(blocks): Result<&[BlockId; BLOCK_VOLUME], _> = self.blocks.as_slice().try_into()
        else {
            return;
        };
        clip_contact_surface(
            blocks,
            out,
            &mut self.nat_vertices,
            &mut self.nat_indices,
            &mut self.contact_remap,
            &mut self.contact_boxes,
            &mut self.contact_fragments,
            &mut self.contact_next,
        );
    }

    /// 从已解包的 34³ 方块边带执行单遍贪心合面，将外露硬方块面追加进 `out`。
    pub fn append_block_mesh_decoded(&mut self, out: &mut SurfaceGeometry) {
        if !self.center_has_blocks {
            return;
        }
        let Ok(blocks): Result<&[BlockId; BLOCK_VOLUME], _> = self.blocks.as_slice().try_into()
        else {
            return;
        };
        append_block_mesh(blocks, out);
    }

    /// 从已解包的边带缓冲提取自然曲面到 `out`（会先清空 `out`）。
    pub fn extract_decoded(&mut self, out: &mut SurfaceGeometry) {
        self.extract_decoded_with_skirt(out, 0.0);
    }

    /// 从已解包或按步长直接填充的 36³ 边带提取自然曲面；`skirt_depth > 0.0` 时沿 6 个边界面轮廓追加防缝裙边。
    pub fn extract_decoded_with_skirt(&mut self, out: &mut SurfaceGeometry, skirt_depth: f32) {
        out.vertices.clear();
        out.indices.clear();
        let emit_skirt = skirt_depth.is_finite() && skirt_depth > 0.0;
        self.boundary_edges.clear();

        if self.cell_vertices.len() != CELL_VOLUME {
            self.cell_vertices.resize(CELL_VOLUME, INVALID_VERTEX);
        } else {
            self.cell_vertices.fill(INVALID_VERTEX);
        }

        let Ok(densities): Result<&[u8; FIELD_VOLUME], _> = self.densities.as_slice().try_into()
        else {
            return;
        };
        let Ok(materials): Result<&[NaturalId; FIELD_VOLUME], _> =
            self.materials.as_slice().try_into()
        else {
            return;
        };
        let cell_vertices: &mut [u32; CELL_VOLUME] = self
            .cell_vertices
            .as_mut_slice()
            .try_into()
            .expect("cell_vertices 长度已对齐至 CELL_VOLUME");

        let mut ctx = ExtractCtx {
            densities,
            materials,
            cell_vertices,
            mat_accum: &mut self.mat_accum,
            boundary_edges: &mut self.boundary_edges,
            emit_skirt,
            out,
        };

        for z in 0..CHUNK_EDGE_USIZE {
            let z_off = (z + HALO) * FIELD_EDGE2;
            for y in 0..CHUNK_EDGE_USIZE {
                let row = HALO + FIELD_EDGE * (y + HALO) + z_off;
                let row_d = &densities[row..row + CHUNK_EDGE_USIZE + 1];
                let row_y = &densities[row + FIELD_EDGE..row + FIELD_EDGE + CHUNK_EDGE_USIZE];
                let row_z = &densities[row + FIELD_EDGE2..row + FIELD_EDGE2 + CHUNK_EDGE_USIZE];
                for x in 0..CHUNK_EDGE_USIZE {
                    let d0 = row_d[x];
                    let dx = row_d[x + 1];
                    let dy = row_y[x];
                    let dz = row_z[x];
                    if ((d0 ^ dx) | (d0 ^ dy) | (d0 ^ dz)) & 0x80 == 0 {
                        continue;
                    }
                    let inside = (d0 & 0x80) == 0;
                    if ((d0 ^ dx) & 0x80) != 0 {
                        ctx.emit_quad([x, y, z], 0, inside);
                    }
                    if ((d0 ^ dy) & 0x80) != 0 {
                        ctx.emit_quad([x, y, z], 1, inside);
                    }
                    if ((d0 ^ dz) & 0x80) != 0 {
                        ctx.emit_quad([x, y, z], 2, inside);
                    }
                }
            }
        }

        if ctx.out.indices.is_empty() {
            ctx.out.vertices.clear();
            return;
        }

        if emit_skirt && !self.boundary_edges.is_empty() {
            append_boundary_skirts(
                out,
                &mut self.boundary_edges,
                &mut self.skirt_remap,
                skirt_depth,
            );
        }
    }
}

struct ExtractCtx<'a> {
    densities: &'a [u8; FIELD_VOLUME],
    materials: &'a [NaturalId; FIELD_VOLUME],
    cell_vertices: &'a mut [u32; CELL_VOLUME],
    mat_accum: &'a mut Vec<(NaturalId, f32)>,
    boundary_edges: &'a mut Vec<BoundaryEdge>,
    emit_skirt: bool,
    out: &'a mut SurfaceGeometry,
}

impl ExtractCtx<'_> {
    fn emit_quad(&mut self, min: [usize; 3], axis: usize, inside: bool) {
        let b = (axis + 1) % 3;
        let c = (axis + 2) % 3;
        let upper_cell = [min[0] + 1, min[1] + 1, min[2] + 1];
        let mut lower_cell = upper_cell;
        lower_cell[b] -= 1;
        lower_cell[c] -= 1;
        let mut along_b = upper_cell;
        along_b[c] -= 1;
        let mut along_c = upper_cell;
        along_c[b] -= 1;

        let cells = if inside {
            [lower_cell, along_b, upper_cell, along_c]
        } else {
            [lower_cell, along_c, upper_cell, along_b]
        };

        let v0 = self.vertex_at(cells[0]);
        let v1 = self.vertex_at(cells[1]);
        let v2 = self.vertex_at(cells[2]);
        let v3 = self.vertex_at(cells[3]);

        let p0 = self.out.vertices[v0 as usize].position;
        let p1 = self.out.vertices[v1 as usize].position;
        let p2 = self.out.vertices[v2 as usize].position;
        let p3 = self.out.vertices[v3 as usize].position;

        if has_triangle_area(p0, p1, p2) {
            self.out.indices.extend_from_slice(&[v0, v1, v2]);
        }
        if has_triangle_area(p0, p2, p3) {
            self.out.indices.extend_from_slice(&[v0, v2, v3]);
        }

        if self.emit_skirt {
            let masks = cells.map(cell_boundary_mask);
            if (masks[0] | masks[1] | masks[2] | masks[3]) != 0 {
                let verts = [v0, v1, v2, v3];
                for i in 0..4 {
                    let j = (i + 1) & 3;
                    if (masks[i] & masks[j]) != 0 {
                        let va = verts[i];
                        let vb = verts[j];
                        let edge = if va < vb {
                            BoundaryEdge {
                                lo: va,
                                hi: vb,
                                dir: 1,
                            }
                        } else {
                            BoundaryEdge {
                                lo: vb,
                                hi: va,
                                dir: -1,
                            }
                        };
                        self.boundary_edges.push(edge);
                    }
                }
            }
        }
    }

    fn vertex_at(&mut self, cell: [usize; 3]) -> u32 {
        let slot = cell[0] + CELL_EDGE * cell[1] + CELL_EDGE2 * cell[2];
        let existing = self.cell_vertices[slot];
        if existing != INVALID_VERTEX {
            return existing;
        }

        if self.out.vertices.is_empty() {
            self.out.vertices.reserve(256);
            self.out.indices.reserve(1536);
        }

        // cell ∈ [0..=32], HALO = 2 => base = cell + 1 ∈ [1..=33]
        let base_idx = (cell[0] + 1) + FIELD_EDGE * (cell[1] + 1) + FIELD_EDGE2 * (cell[2] + 1);
        let fraction = cell_fraction(self.densities, base_idx);
        let position = [
            cell[0] as f32 - 0.5 + fraction[0],
            cell[1] as f32 - 0.5 + fraction[1],
            cell[2] as f32 - 0.5 + fraction[2],
        ];
        let normal = cell_normal(self.densities, base_idx, fraction);
        let mat_origin = cell[0] + FIELD_EDGE * cell[1] + FIELD_EDGE2 * cell[2];
        let (materials, weights) =
            cell_materials(self.materials, self.mat_accum, mat_origin, fraction);

        let id = u32::try_from(self.out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
        self.out.vertices.push(SurfaceVertex {
            position,
            normal,
            materials,
            weights,
            light: DEFAULT_VERTEX_LIGHT,
        });
        self.cell_vertices[slot] = id;
        id
    }
}

#[inline]
fn cell_fraction(densities: &[u8; FIELD_VOLUME], b: usize) -> [f32; 3] {
    let d000 = densities[b];
    let d100 = densities[b + 1];
    let d010 = densities[b + FIELD_EDGE];
    let d110 = densities[b + 1 + FIELD_EDGE];
    let d001 = densities[b + FIELD_EDGE2];
    let d101 = densities[b + 1 + FIELD_EDGE2];
    let d011 = densities[b + FIELD_EDGE + FIELD_EDGE2];
    let d111 = densities[b + 1 + FIELD_EDGE + FIELD_EDGE2];

    let mut sum = [0.0_f32; 3];
    let mut count = 0_u32;

    let mut edge_x = |da: u8, db: u8, y: f32, z: f32| {
        if ((da ^ db) & 0x80) != 0 {
            let t = (SURFACE_F32 - f32::from(da)) / (f32::from(db) - f32::from(da));
            sum[0] += t;
            sum[1] += y;
            sum[2] += z;
            count += 1;
        }
    };
    edge_x(d000, d100, 0.0, 0.0);
    edge_x(d010, d110, 1.0, 0.0);
    edge_x(d001, d101, 0.0, 1.0);
    edge_x(d011, d111, 1.0, 1.0);

    let mut edge_y = |da: u8, db: u8, x: f32, z: f32| {
        if ((da ^ db) & 0x80) != 0 {
            let t = (SURFACE_F32 - f32::from(da)) / (f32::from(db) - f32::from(da));
            sum[0] += x;
            sum[1] += t;
            sum[2] += z;
            count += 1;
        }
    };
    edge_y(d000, d010, 0.0, 0.0);
    edge_y(d100, d110, 1.0, 0.0);
    edge_y(d001, d011, 0.0, 1.0);
    edge_y(d101, d111, 1.0, 1.0);

    let mut edge_z = |da: u8, db: u8, x: f32, y: f32| {
        if ((da ^ db) & 0x80) != 0 {
            let t = (SURFACE_F32 - f32::from(da)) / (f32::from(db) - f32::from(da));
            sum[0] += x;
            sum[1] += y;
            sum[2] += t;
            count += 1;
        }
    };
    edge_z(d000, d001, 0.0, 0.0);
    edge_z(d100, d101, 1.0, 0.0);
    edge_z(d010, d011, 0.0, 1.0);
    edge_z(d110, d111, 1.0, 1.0);

    debug_assert!(count > 0);
    let inv = 1.0 / (count as f32);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

#[inline]
fn cell_normal(densities: &[u8; FIELD_VOLUME], b: usize, [fx, fy, fz]: [f32; 3]) -> [f32; 3] {
    let ix = 1.0 - fx;
    let iy = 1.0 - fy;
    let iz = 1.0 - fz;

    let corners = [
        (b, ix * iy * iz),
        (b + 1, fx * iy * iz),
        (b + FIELD_EDGE, ix * fy * iz),
        (b + 1 + FIELD_EDGE, fx * fy * iz),
        (b + FIELD_EDGE2, ix * iy * fz),
        (b + 1 + FIELD_EDGE2, fx * iy * fz),
        (b + FIELD_EDGE + FIELD_EDGE2, ix * fy * fz),
        (b + 1 + FIELD_EDGE + FIELD_EDGE2, fx * fy * fz),
    ];

    let mut gx = 0.0_f32;
    let mut gy = 0.0_f32;
    let mut gz = 0.0_f32;
    for (c, w) in corners {
        let dx = f32::from(densities[c + 1]) - f32::from(densities[c - 1]);
        let dy = f32::from(densities[c + FIELD_EDGE]) - f32::from(densities[c - FIELD_EDGE]);
        let dz = f32::from(densities[c + FIELD_EDGE2]) - f32::from(densities[c - FIELD_EDGE2]);
        gx += w * dx;
        gy += w * dy;
        gz += w * dz;
    }

    let len_sq = gx * gx + gy * gy + gz * gz;
    if len_sq > 0.0 {
        let inv = 1.0 / len_sq.sqrt();
        return [gx * inv, gy * inv, gz * inv];
    }

    // 零梯度奇点兜底：优先取单元八角单侧差分，仍为零时退回单位上法向避免 shader NaN。
    let d000 = f32::from(densities[b]);
    let d100 = f32::from(densities[b + 1]);
    let d010 = f32::from(densities[b + FIELD_EDGE]);
    let d110 = f32::from(densities[b + 1 + FIELD_EDGE]);
    let d001 = f32::from(densities[b + FIELD_EDGE2]);
    let d101 = f32::from(densities[b + 1 + FIELD_EDGE2]);
    let d011 = f32::from(densities[b + FIELD_EDGE + FIELD_EDGE2]);
    let d111 = f32::from(densities[b + 1 + FIELD_EDGE + FIELD_EDGE2]);
    let fx_g = (d100 + d110 + d101 + d111) - (d000 + d010 + d001 + d011);
    let fy_g = (d010 + d110 + d011 + d111) - (d000 + d100 + d001 + d101);
    let fz_g = (d001 + d101 + d011 + d111) - (d000 + d100 + d010 + d110);
    let f_len_sq = fx_g * fx_g + fy_g * fy_g + fz_g * fz_g;
    if f_len_sq > 0.0 {
        let inv = 1.0 / f_len_sq.sqrt();
        [fx_g * inv, fy_g * inv, fz_g * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn cell_materials(
    materials: &[NaturalId; FIELD_VOLUME],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    origin: usize,
    fraction: [f32; 3],
) -> ([NaturalId; 4], [f32; 4]) {
    let wx = bspline_weights(fraction[0]);
    let wy = bspline_weights(fraction[1]);
    let wz = bspline_weights(fraction[2]);

    mat_accum.clear();
    for (oz, &wz_v) in wz.iter().enumerate() {
        let z_off = origin + oz * FIELD_EDGE2;
        for (oy, &wy_v) in wy.iter().enumerate() {
            let wyz = wy_v * wz_v;
            let row = z_off + oy * FIELD_EDGE;
            let m0 = materials[row];
            let m1 = materials[row + 1];
            let m2 = materials[row + 2];
            let m3 = materials[row + 3];
            if (m0.0 | m1.0 | m2.0 | m3.0) == 0 {
                continue;
            }
            if m0 == m1 && m0 == m2 && m0 == m3 {
                add_material(mat_accum, m0, wyz);
                continue;
            }
            for (ox, m) in [m0, m1, m2, m3].into_iter().enumerate() {
                if m.0 != 0 {
                    add_material(mat_accum, m, wx[ox] * wyz);
                }
            }
        }
    }

    if mat_accum.is_empty() {
        return ([NaturalId(0); 4], [0.0; 4]);
    }

    // 按权重降序、相同权重按材料编号升序截断至前 4 项并重新归一化，保证跨边界确定性。
    mat_accum.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let count = mat_accum.len().min(4);
    let total: f32 = mat_accum[..count].iter().map(|&(_, w)| w).sum();
    let inv = if total > 0.0 { 1.0 / total } else { 0.0 };

    let mut ids = [NaturalId(0); 4];
    let mut weights = [0.0_f32; 4];
    for i in 0..count {
        ids[i] = mat_accum[i].0;
        weights[i] = mat_accum[i].1 * inv;
    }
    (ids, weights)
}

/// 从 3×3×3 邻域提取唯一自然曲面几何，结果直接面向全局 `StorageBuffer` 与 M3 碰撞共享。
#[must_use]
pub fn extract_surface(
    neighborhood: &ChunkNeighborhood<'_>,
    scratch: &mut SurfaceScratch,
) -> SurfaceGeometry {
    let mut geometry = SurfaceGeometry::default();
    extract_surface_into(neighborhood, scratch, &mut geometry);
    geometry
}

/// 复用目标 `SurfaceGeometry` 容量提取自然曲面几何。
pub fn extract_surface_into(
    neighborhood: &ChunkNeighborhood<'_>,
    scratch: &mut SurfaceScratch,
    out: &mut SurfaceGeometry,
) {
    extract_surface_with_skirt_into(neighborhood, scratch, 0.0, out);
}

/// 复用目标 `SurfaceGeometry` 容量提取自然曲面与硬方块统一几何，并在 `skirt_depth > 0.0` 时生成边界裙边。
pub fn extract_surface_with_skirt_into(
    neighborhood: &ChunkNeighborhood<'_>,
    scratch: &mut SurfaceScratch,
    skirt_depth: f32,
    out: &mut SurfaceGeometry,
) {
    extract_surface_with_light_into(neighborhood, scratch, skirt_depth, None, out);
}

/// 复用目标 `SurfaceGeometry` 容量提取自然曲面与硬方块统一几何，并在提供 `LightSampleGrid` 时采样顶点平滑光照。
pub fn extract_surface_with_light_into(
    neighborhood: &ChunkNeighborhood<'_>,
    scratch: &mut SurfaceScratch,
    skirt_depth: f32,
    light: Option<&LightSampleGrid>,
    out: &mut SurfaceGeometry,
) {
    out.vertices.clear();
    out.indices.clear();

    let center_has_blocks = neighborhood.center_has_potential_blocks();
    let any_potential_blocks = center_has_blocks || neighborhood.any_potential_blocks();

    if scratch.decode_halo(neighborhood) {
        scratch.extract_decoded_with_skirt(out, skirt_depth);
    }

    if !any_potential_blocks || (out.indices.is_empty() && !center_has_blocks) {
        if let Some(grid) = light {
            for v in &mut out.vertices {
                v.light = grid.sample_smooth(v.position, v.normal);
            }
        }
        return;
    }

    if scratch.decode_block_halo(neighborhood) {
        if !out.indices.is_empty() {
            scratch.clip_contact_decoded(out);
        }
        if scratch.center_has_blocks {
            scratch.append_block_mesh_decoded(out);
        }
    }

    if let Some(grid) = light {
        for v in &mut out.vertices {
            v.light = grid.sample_smooth(v.position, v.normal);
        }
    }
}

#[inline]
const fn cell_boundary_mask(cell: [usize; 3]) -> u8 {
    ((cell[0] == 0) as u8)
        | (((cell[0] == CHUNK_EDGE_USIZE) as u8) << 1)
        | (((cell[1] == 0) as u8) << 2)
        | (((cell[1] == CHUNK_EDGE_USIZE) as u8) << 3)
        | (((cell[2] == 0) as u8) << 4)
        | (((cell[2] == CHUNK_EDGE_USIZE) as u8) << 5)
}

fn append_boundary_skirts(
    out: &mut SurfaceGeometry,
    boundary_edges: &mut [BoundaryEdge],
    skirt_remap: &mut Vec<u32>,
    skirt_depth: f32,
) {
    boundary_edges.sort_unstable_by(|a, b| a.lo.cmp(&b.lo).then_with(|| a.hi.cmp(&b.hi)));
    let orig_len = out.vertices.len();
    skirt_remap.clear();
    skirt_remap.resize(orig_len, INVALID_VERTEX);

    let mut idx = 0_usize;
    while idx < boundary_edges.len() {
        let lo = boundary_edges[idx].lo;
        let hi = boundary_edges[idx].hi;
        let mut net = i32::from(boundary_edges[idx].dir);
        idx += 1;
        while idx < boundary_edges.len()
            && boundary_edges[idx].lo == lo
            && boundary_edges[idx].hi == hi
        {
            net += i32::from(boundary_edges[idx].dir);
            idx += 1;
        }
        if net == 0 {
            continue;
        }

        let (va, vb) = if net > 0 { (lo, hi) } else { (hi, lo) };
        let va_drop = get_or_push_skirt_vertex(va, skirt_depth, &mut out.vertices, skirt_remap);
        let vb_drop = get_or_push_skirt_vertex(vb, skirt_depth, &mut out.vertices, skirt_remap);

        let pa = out.vertices[va as usize].position;
        let pb = out.vertices[vb as usize].position;
        let pad = out.vertices[va_drop as usize].position;
        let pbd = out.vertices[vb_drop as usize].position;

        if has_triangle_area(pa, pad, pb) {
            out.indices.extend_from_slice(&[va, va_drop, vb]);
        }
        if has_triangle_area(pb, pad, pbd) {
            out.indices.extend_from_slice(&[vb, va_drop, vb_drop]);
        }
    }
}

#[inline]
fn get_or_push_skirt_vertex(
    orig_idx: u32,
    skirt_depth: f32,
    vertices: &mut Vec<SurfaceVertex>,
    skirt_remap: &mut [u32],
) -> u32 {
    let slot = &mut skirt_remap[orig_idx as usize];
    if *slot != INVALID_VERTEX {
        return *slot;
    }
    let src = vertices[orig_idx as usize];
    let mut dropped = src;
    dropped.position = [
        src.position[0] - skirt_depth * src.normal[0],
        src.position[1] - skirt_depth * src.normal[1],
        src.position[2] - skirt_depth * src.normal[2],
    ];
    let id = u32::try_from(vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    vertices.push(dropped);
    *slot = id;
    id
}

#[inline]
fn add_material(accum: &mut Vec<(NaturalId, f32)>, material: NaturalId, weight: f32) {
    for entry in accum.iter_mut() {
        if entry.0 == material {
            entry.1 += weight;
            return;
        }
    }
    accum.push((material, weight));
}

/// 三次 B 样条四点平滑核（和恒为 1，单角点最小正支撑 >= 1/6）。
#[inline]
fn bspline_weights(f: f32) -> [f32; 4] {
    let inv = 1.0 - f;
    let inv2 = inv * inv;
    let f2 = f * f;
    [
        (inv2 * inv) / 6.0,
        (1.0 + 3.0 * inv + 3.0 * inv2 * f) / 6.0,
        (1.0 + 3.0 * f + 3.0 * f2 * inv) / 6.0,
        (f2 * f) / 6.0,
    ]
}

#[inline]
pub(crate) fn has_triangle_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cx = ab[1] * ac[2] - ab[2] * ac[1];
    let cy = ab[2] * ac[0] - ab[0] * ac[2];
    let cz = ab[0] * ac[1] - ab[1] * ac[0];
    cx != 0.0 || cy != 0.0 || cz != 0.0
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, num::NonZeroU16};

    use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};

    use super::*;

    fn chunk_from_world(
        origin: [i32; 3],
        sample_fn: impl Fn([i32; 3]) -> NaturalSample,
    ) -> ChunkData {
        ChunkData::from_fn(|index| {
            let [lx, ly, lz] = index.coords();
            let wx = origin[0] + i32::from(lx);
            let wy = origin[1] + i32::from(ly);
            let wz = origin[2] + i32::from(lz);
            VoxelSample {
                natural: sample_fn([wx, wy, wz]),
                ..VoxelSample::AIR
            }
        })
    }

    fn plane_density(wx: i32, wy: i32, wz: i32, weights: [i32; 3], offset: i32) -> u8 {
        let raw =
            128 + weights[0] * (2 * wx + 1) + weights[1] * (2 * wy + 1) + weights[2] * (2 * wz + 1)
                - offset;
        raw.clamp(0, 255) as u8
    }

    fn assert_valid_geometry_in_bounds(mesh: &SurfaceGeometry, margin: f32) {
        assert!(mesh.indices.len().is_multiple_of(3));
        for tri in mesh.indices.chunks_exact(3) {
            let a = mesh.vertices[tri[0] as usize];
            let b = mesh.vertices[tri[1] as usize];
            let c = mesh.vertices[tri[2] as usize];
            assert!(has_triangle_area(a.position, b.position, c.position));
        }
        for v in &mesh.vertices {
            for c in v.position {
                assert!(c.is_finite() && (-0.5 - margin..=32.5 + margin).contains(&c));
            }
            let n_len =
                (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2])
                    .sqrt();
            assert!((n_len - 1.0).abs() < 1e-4);
            let w_sum: f32 = v.weights.iter().sum();
            assert!((w_sum - 1.0).abs() < 1e-5);
            for i in 0..4 {
                assert_eq!(v.materials[i].0 == 0, v.weights[i] == 0.0);
                assert!(v.weights[i] >= 0.0);
            }
        }
    }

    fn assert_valid_geometry(mesh: &SurfaceGeometry) {
        assert_valid_geometry_in_bounds(mesh, 0.0);
    }

    #[test]
    fn uniform_air_and_rock_early_exit_with_zero_scratch_allocation() {
        let mut scratch = SurfaceScratch::default();
        let air = ChunkData::uniform(VoxelSample::AIR);
        let air_nb = ChunkNeighborhood::new(&air);
        assert!(extract_surface(&air_nb, &mut scratch).is_empty());
        assert_eq!(scratch.memory_bytes(), 0);

        let rock_sample = NaturalSample::saturated(NaturalId(1));
        let rock = ChunkData::uniform(VoxelSample {
            natural: rock_sample,
            ..VoxelSample::AIR
        });
        let mut rock_nb = ChunkNeighborhood::new(&rock).with_missing_default(rock_sample);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    rock_nb.set_neighbor(dx, dy, dz, &rock);
                }
            }
        }
        assert!(extract_surface(&rock_nb, &mut scratch).is_empty());
        assert_eq!(scratch.memory_bytes(), 0);
    }

    #[test]
    fn plane_and_cavity_winding_and_normals_match_outward_direction() {
        let mut scratch = SurfaceScratch::default();
        let mat = NonZeroU16::new(1).unwrap();
        let rock = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(NaturalId(1)),
            ..VoxelSample::AIR
        });
        let air = ChunkData::uniform(VoxelSample::AIR);
        let center = chunk_from_world([0, 0, 0], |[wx, wy, wz]| {
            NaturalSample::from_density(plane_density(wx, wy, wz, [0, 32, 0], 1024), mat)
        });
        let mut nb = ChunkNeighborhood::new(&center);
        for dz in -1..=1 {
            for dx in -1..=1 {
                nb.set_neighbor(dx, -1, dz, &rock);
                nb.set_neighbor(dx, 1, dz, &air);
                if dx != 0 || dz != 0 {
                    nb.set_neighbor(dx, 0, dz, &center);
                }
            }
        }
        let plane = extract_surface(&nb, &mut scratch);
        assert_valid_geometry(&plane);
        assert_eq!(plane.triangle_count(), 32 * 32 * 2);
        for v in &plane.vertices {
            assert!((v.position[1] - 16.0).abs() < 1e-6);
            assert!((v.normal[1] - 1.0).abs() < 1e-5);
        }
        for tri in plane.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| plane.vertices[tri[i] as usize].position);
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cross_y = ab[2] * ac[0] - ab[0] * ac[2];
            assert!(cross_y > 0.0);
        }

        // 空腔：球内部为空气（朝球心外侧即法线指向球心）。
        let cavity_center = ChunkData::from_fn(|index: ChunkIndex| {
            let [x, y, z] = index.coords().map(i32::from);
            let d2 = (2 * x + 1 - 32).pow(2) + (2 * y + 1 - 32).pow(2) + (2 * z + 1 - 32).pow(2);
            let raw = (128 + 4 * 8 * 8 - d2).clamp(0, 255) as u8;
            VoxelSample {
                natural: NaturalSample::from_density(raw, mat),
                ..VoxelSample::AIR
            }
        });
        let mut cav_nb = ChunkNeighborhood::new(&cavity_center);
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx != 0 || dy != 0 || dz != 0 {
                        cav_nb.set_neighbor(dx, dy, dz, &rock);
                    }
                }
            }
        }
        let cavity = extract_surface(&cav_nb, &mut scratch);
        assert_valid_geometry(&cavity);
        assert!(cavity.triangle_count() > 500);
        for v in &cavity.vertices {
            let to_center = [
                16.0 - v.position[0],
                16.0 - v.position[1],
                16.0 - v.position[2],
            ];
            let dot = to_center[0] * v.normal[0]
                + to_center[1] * v.normal[1]
                + to_center[2] * v.normal[2];
            assert!(dot > 0.0);
        }
    }

    #[test]
    fn adjacent_chunks_share_watertight_seam_positions_and_normals() {
        let mat = NonZeroU16::new(2).unwrap();
        let make_chunk = |cx: i32, cy: i32, cz: i32| {
            chunk_from_world([cx * 32, cy * 32, cz * 32], |[wx, wy, wz]| {
                NaturalSample::from_density(plane_density(wx, wy, wz, [8, 16, 24], 1792), mat)
            })
        };
        let mut grid = BTreeMap::new();
        for cz in -1..=1 {
            for cy in -1..=1 {
                for cx in -1..=2 {
                    grid.insert([cx, cy, cz], make_chunk(cx, cy, cz));
                }
            }
        }
        let build_nb = |origin: [i32; 3]| {
            let center = &grid[&origin];
            let mut nb = ChunkNeighborhood::new(center);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx != 0 || dy != 0 || dz != 0 {
                            let key = [
                                origin[0] + i32::from(dx),
                                origin[1] + i32::from(dy),
                                origin[2] + i32::from(dz),
                            ];
                            nb.set_neighbor(dx, dy, dz, &grid[&key]);
                        }
                    }
                }
            }
            nb
        };

        let mut scratch = SurfaceScratch::default();
        let left = extract_surface(&build_nb([0, 0, 0]), &mut scratch);
        let right = extract_surface(&build_nb([1, 0, 0]), &mut scratch);
        assert_valid_geometry(&left);
        assert_valid_geometry(&right);

        let seam_key = |p: [f32; 3]| {
            (
                (p[1] * 1000.0).round() as i32,
                (p[2] * 1000.0).round() as i32,
            )
        };
        let left_seam: BTreeMap<_, _> = left
            .vertices
            .iter()
            .filter(|v| (v.position[0] - 32.0).abs() <= 0.6)
            .map(|v| (seam_key(v.position), *v))
            .collect();
        let mut matched = 0;
        for rv in &right.vertices {
            if rv.position[0].abs() <= 0.6
                && let Some(lv) = left_seam.get(&seam_key(rv.position))
            {
                assert!((lv.position[0] - 32.0 - rv.position[0]).abs() < 1e-5);
                assert!((lv.position[1] - rv.position[1]).abs() < 1e-5);
                assert!((lv.position[2] - rv.position[2]).abs() < 1e-5);
                for a in 0..3 {
                    assert!((lv.normal[a] - rv.normal[a]).abs() < 1e-5);
                }
                assert_eq!(lv.materials, rv.materials);
                matched += 1;
            }
        }
        assert!(matched > 10);
    }

    #[test]
    fn multi_material_interface_blends_and_normalizes_weights() {
        let mut scratch = SurfaceScratch::default();
        let center = ChunkData::from_fn(|index: ChunkIndex| {
            let [x, y, z] = index.coords().map(i32::from);
            let density = plane_density(x, y, z, [0, 32, 0], 1024);
            let mat_id = match (x / 16, z / 16) {
                (0, 0) => 1,
                (1, 0) => 2,
                (0, 1) => 3,
                _ => 4,
            };
            VoxelSample {
                natural: NaturalSample::from_density(density, NonZeroU16::new(mat_id).unwrap()),
                ..VoxelSample::AIR
            }
        });
        let nb = ChunkNeighborhood::new(&center);
        let mesh = extract_surface(&nb, &mut scratch);
        assert_valid_geometry(&mesh);
        let blended = mesh.vertices.iter().filter(|v| v.weights[1] > 0.0).count();
        let four_way = mesh.vertices.iter().filter(|v| v.weights[3] > 0.0).count();
        assert!(blended > 0);
        assert!(four_way > 0);
    }

    #[test]
    fn boundary_skirt_adds_outward_perimeter_and_matches_direct_halo_fill() {
        let mut scratch = SurfaceScratch::default();
        let mut direct_scratch = SurfaceScratch::default();
        let mat = NonZeroU16::new(1).unwrap();

        let rock = ChunkData::uniform(VoxelSample {
            natural: NaturalSample::saturated(NaturalId(1)),
            ..VoxelSample::AIR
        });
        let air = ChunkData::uniform(VoxelSample::AIR);
        let center = chunk_from_world([0, 0, 0], |[wx, wy, wz]| {
            NaturalSample::from_density(plane_density(wx, wy, wz, [0, 32, 0], 1024), mat)
        });
        let mut nb = ChunkNeighborhood::new(&center);
        for dz in -1..=1 {
            for dx in -1..=1 {
                nb.set_neighbor(dx, -1, dz, &rock);
                nb.set_neighbor(dx, 1, dz, &air);
                if dx != 0 || dz != 0 {
                    nb.set_neighbor(dx, 0, dz, &center);
                }
            }
        }

        let mut base = SurfaceGeometry::default();
        extract_surface_into(&nb, &mut scratch, &mut base);
        assert_eq!(base.vertex_count(), 33 * 33);
        assert_eq!(base.triangle_count(), 32 * 32 * 2);

        let depth = 0.75_f32;
        let mut skirted = SurfaceGeometry::default();
        extract_surface_with_skirt_into(&nb, &mut scratch, depth, &mut skirted);
        assert_valid_geometry_in_bounds(&skirted, depth);
        // 平面四周共 4 * 32 = 128 个独立边界顶点与 128 条边界轮廓边（每边 2 个三角形）。
        assert_eq!(skirted.vertex_count(), base.vertex_count() + 128);
        assert_eq!(skirted.triangle_count(), base.triangle_count() + 256);

        // 验证直接填充 36³ 边带缓冲的结果与邻域解包完全一致。
        let (densities, materials) = direct_scratch.halo_buffers_mut();
        for fz in 0..FIELD_EDGE {
            let wz = fz as i32 - HALO as i32;
            for fy in 0..FIELD_EDGE {
                let wy = fy as i32 - HALO as i32;
                let row = FIELD_EDGE * (fy + FIELD_EDGE * fz);
                for fx in 0..FIELD_EDGE {
                    let wx = fx as i32 - HALO as i32;
                    let s = NaturalSample::from_density(
                        plane_density(wx, wy, wz, [0, 32, 0], 1024),
                        mat,
                    );
                    densities[row + fx] = s.density();
                    materials[row + fx] = s.material();
                }
            }
        }
        let mut direct_geom = SurfaceGeometry::default();
        direct_scratch.extract_decoded_with_skirt(&mut direct_geom, depth);
        assert_eq!(direct_geom, skirted);

        // 验证边界上的裙边三角形法线向外指向水平边界面外侧（y 分量为 0）。
        for tri in skirted.indices[base.indices.len()..].chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| skirted.vertices[tri[i] as usize].position);
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            assert!(cross[1].abs() < 1e-5);
            assert!(cross[0] * (a[0] - 16.0) + cross[2] * (a[2] - 16.0) > 0.0);
        }
    }

    #[test]
    fn pure_natural_terrain_matches_pure_surface_nets_bit_for_bit() {
        let mut scratch = SurfaceScratch::default();
        let mat = NonZeroU16::new(2).unwrap();
        let center = chunk_from_world([0, 0, 0], |[wx, wy, wz]| {
            NaturalSample::from_density(plane_density(wx, wy, wz, [8, 24, 12], 1408), mat)
        });
        let nb = ChunkNeighborhood::new(&center);
        let unified = extract_surface(&nb, &mut scratch);
        let mem_before_block_check = scratch.memory_bytes();

        let mut pure = SurfaceGeometry::default();
        assert!(scratch.decode_halo(&nb));
        scratch.extract_decoded(&mut pure);

        assert_eq!(unified.vertices.len(), pure.vertices.len());
        assert_eq!(unified.indices, pure.indices);
        for (a, b) in unified.vertices.iter().zip(&pure.vertices) {
            assert_eq!(a.position.map(f32::to_bits), b.position.map(f32::to_bits));
            assert_eq!(a.normal.map(f32::to_bits), b.normal.map(f32::to_bits));
            assert_eq!(a.materials, b.materials);
            assert_eq!(a.weights.map(f32::to_bits), b.weights.map(f32::to_bits));
        }
        assert!(!scratch.decode_block_halo(&nb));
        assert_eq!(scratch.memory_bytes(), mem_before_block_check);
    }
}
