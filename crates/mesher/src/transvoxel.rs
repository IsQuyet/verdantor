mod clipping;
mod regular;
mod slab;

use voxel::{CHUNK_EDGE_USIZE, NaturalId, NaturalSample};

use self::{
    regular::{create_regular_edge_vertex, record_coarse_face_edge, regular_edge_slot_mut},
    slab::emit_transition_face,
};
use crate::mc_tables::{REG_CELLS, REG_EDGES};
use crate::neighborhood::{ChunkNeighborhood, FIELD_EDGE, FIELD_EDGE2, FIELD_VOLUME, HALO};
use crate::surface::{INVALID_VERTEX, SurfaceGeometry, SurfaceScratch, has_triangle_area};

const CORNER_GRID_EDGE: usize = CHUNK_EDGE_USIZE + 1;
const CORNER_SLICE_AREA: usize = CORNER_GRID_EDGE * CORNER_GRID_EDGE;
const SURFACE_F32: f32 = NaturalSample::SURFACE as f32;

/// 过渡单元压缩宽度（占粗网格单元边长的比例，`w = 0.5` 将粗面内缩至 `[0.5, 1.0]` 以腾出过渡带 `[0.0, 0.5]`）。
const TRANSITION_INSET: f32 = 0.5;

/// 1:2 LOD 过渡面细分辨率边界板条边长（65 个高分辨率角点 + 两侧各 2 格法线/材质边带 = 69）。
pub const TRANSITION_SLAB_UV_EDGE: usize = 2 * CHUNK_EDGE_USIZE + 1 + 4;
/// 1:2 LOD 过渡面法向层数（`w ∈ {-1, 0, +1}`，`w = 1` 索引为共面边界层）。
pub const TRANSITION_SLAB_W_LAYERS: usize = 3;
/// 单个过渡面细分辨率板条总采样点数（`69 * 69 * 3 = 14,283`）。
pub const TRANSITION_SLAB_LEN: usize =
    TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_W_LAYERS;

/// 粗块邻接 2× 细块的 6 面位掩码（按 [`TransitionFace::bit`] 编码）。
pub type TransitionFaceMask = u8;

/// 粗块邻接细块的六个轴向面枚举（位掩码第 `face as u8` 位）。
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransitionFace {
    NegX = 0,
    PosX = 1,
    NegY = 2,
    PosY = 3,
    NegZ = 4,
    PosZ = 5,
}

impl TransitionFace {
    pub const ALL: [Self; 6] = [
        Self::NegX,
        Self::PosX,
        Self::NegY,
        Self::PosY,
        Self::NegZ,
        Self::PosZ,
    ];

    #[inline]
    #[must_use]
    pub const fn bit(self) -> u8 {
        1_u8 << (self as u8)
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// 1:2 LOD 过渡配置：记录当前粗块邻接 2× 细块的 6 个面位掩码，以及各轴向邻块的过渡面位掩码。
///
/// 依据 Transvoxel 棱边约束规则，仅当垂直邻面本身也是过渡面或同层邻块共享同一过渡面时，
/// 才允许将共享棱边向内缩进；否则保持零内缩位移，避免在多面棱角处拉裂与无过渡粗块的共享棱边。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TransitionSpec {
    /// 当前粗块邻接细块的 6 面位掩码（`TransitionFace::bit()`）。
    pub faces: TransitionFaceMask,
    /// 各轴向邻块（同层粗块）的过渡面位掩码（索引对应 `TransitionFace::index()`）。
    pub neighbor_faces: [TransitionFaceMask; 6],
}

impl TransitionSpec {
    pub const NONE: Self = Self {
        faces: 0,
        neighbor_faces: [0; 6],
    };

    /// 当相邻同层粗块共享相同过渡面布局时的快捷构造（例如单面平坦 LOD 边界或独立单块）。
    #[inline]
    #[must_use]
    pub const fn uniform(faces: u8) -> Self {
        Self {
            faces,
            neighbor_faces: [faces; 6],
        }
    }

    /// 显式指定 6 个轴向邻块过渡掩码的完整构造（用于 2 面/3 面八叉树棱角交汇）。
    #[inline]
    #[must_use]
    pub const fn with_neighbors(faces: u8, neighbor_faces: [u8; 6]) -> Self {
        Self {
            faces,
            neighbor_faces,
        }
    }
}

/// 过渡面高分辨率板条索引 `(u, v, w)`，其中 `u, v ∈ 0..69`（`2..=66` 为边界网格角点），`w ∈ 0..3`（`w = 1` 为交界面）。
#[inline]
#[must_use]
pub const fn transition_slab_index(u: usize, v: usize, w: usize) -> usize {
    u + TRANSITION_SLAB_UV_EDGE * (v + TRANSITION_SLAB_UV_EDGE * w)
}

/// 过渡面对应的右手局部坐标基 `(u_axis, v_axis, w_axis)`，满足 `u × v = w` 且 `w` 指向粗块内部。
#[derive(Clone, Copy)]
pub(crate) struct FaceBasis {
    pub(crate) origin: [i32; 3],
    pub(crate) u_dir: [i32; 3],
    pub(crate) v_dir: [i32; 3],
    pub(crate) w_dir: [i32; 3],
}

impl FaceBasis {
    #[inline]
    pub(crate) const fn for_face(face: TransitionFace) -> Self {
        match face {
            TransitionFace::NegX => Self {
                origin: [0, 0, 0],
                u_dir: [0, 1, 0],
                v_dir: [0, 0, 1],
                w_dir: [1, 0, 0],
            },
            TransitionFace::PosX => Self {
                origin: [CHUNK_EDGE_USIZE as i32, 0, 0],
                u_dir: [0, 0, 1],
                v_dir: [0, 1, 0],
                w_dir: [-1, 0, 0],
            },
            TransitionFace::NegY => Self {
                origin: [0, 0, 0],
                u_dir: [0, 0, 1],
                v_dir: [1, 0, 0],
                w_dir: [0, 1, 0],
            },
            TransitionFace::PosY => Self {
                origin: [0, CHUNK_EDGE_USIZE as i32, 0],
                u_dir: [1, 0, 0],
                v_dir: [0, 0, 1],
                w_dir: [0, -1, 0],
            },
            TransitionFace::NegZ => Self {
                origin: [0, 0, 0],
                u_dir: [1, 0, 0],
                v_dir: [0, 1, 0],
                w_dir: [0, 0, 1],
            },
            TransitionFace::PosZ => Self {
                origin: [0, 0, CHUNK_EDGE_USIZE as i32],
                u_dir: [0, 1, 0],
                v_dir: [1, 0, 0],
                w_dir: [0, 0, -1],
            },
        }
    }

    #[inline]
    pub(crate) const fn map_fine_offset(
        self,
        fu_step: i32,
        fv_step: i32,
        fw_step: i32,
    ) -> [f32; 3] {
        [
            self.origin[0] as f32
                + 0.5
                    * (self.u_dir[0] * fu_step + self.v_dir[0] * fv_step + self.w_dir[0] * fw_step)
                        as f32,
            self.origin[1] as f32
                + 0.5
                    * (self.u_dir[1] * fu_step + self.v_dir[1] * fv_step + self.w_dir[1] * fw_step)
                        as f32,
            self.origin[2] as f32
                + 0.5
                    * (self.u_dir[2] * fu_step + self.v_dir[2] * fv_step + self.w_dir[2] * fw_step)
                        as f32,
        ]
    }
}

/// 可跨 Chunk 复用的 Marching Cubes + Transvoxel 私有工作缓冲。
#[derive(Debug, Default)]
pub(crate) struct McScratch {
    slice_xy_curr: Vec<u32>,
    slice_xy_next: Vec<u32>,
    slice_z: Vec<u32>,
    coarse_face_edges: [Vec<u32>; 6],
    slab_densities: [Vec<u8>; 6],
    slab_materials: [Vec<NaturalId>; 6],
    corner_fallback: Vec<u32>,
    mat_accum: Vec<(NaturalId, f32)>,
    pub(crate) regular_index_end: usize,
}

impl McScratch {
    pub(crate) fn memory_bytes(&self) -> usize {
        let mut total = (self.slice_xy_curr.capacity()
            + self.slice_xy_next.capacity()
            + self.slice_z.capacity()
            + self.corner_fallback.capacity())
            * std::mem::size_of::<u32>()
            + self.mat_accum.capacity() * std::mem::size_of::<(NaturalId, f32)>();
        for f in 0..6 {
            total += self.coarse_face_edges[f].capacity() * std::mem::size_of::<u32>();
            total += self.slab_densities[f].capacity() * std::mem::size_of::<u8>();
            total += self.slab_materials[f].capacity() * std::mem::size_of::<NaturalId>();
        }
        total
    }

    pub(crate) fn slabs_ref(&self) -> (&[Vec<u8>; 6], &[Vec<NaturalId>; 6]) {
        (&self.slab_densities, &self.slab_materials)
    }

    pub(crate) fn transition_slab_mut(
        &mut self,
        face: TransitionFace,
    ) -> (&mut [u8], &mut [NaturalId]) {
        let fi = face.index();
        if self.slab_densities[fi].len() != TRANSITION_SLAB_LEN {
            self.slab_densities[fi].resize(TRANSITION_SLAB_LEN, u8::MAX);
            self.slab_materials[fi].resize(TRANSITION_SLAB_LEN, NaturalId(0));
        }
        (&mut self.slab_densities[fi], &mut self.slab_materials[fi])
    }

    fn prepare_regular(&mut self, transition_mask: u8) {
        let xy_len = CORNER_SLICE_AREA * 2;
        if self.slice_xy_curr.len() != xy_len {
            self.slice_xy_curr.resize(xy_len, INVALID_VERTEX);
            self.slice_xy_next.resize(xy_len, INVALID_VERTEX);
            self.slice_z.resize(CORNER_SLICE_AREA, INVALID_VERTEX);
        } else {
            self.slice_xy_curr.fill(INVALID_VERTEX);
            self.slice_xy_next.fill(INVALID_VERTEX);
            self.slice_z.fill(INVALID_VERTEX);
        }
        for face in TransitionFace::ALL {
            if (transition_mask & face.bit()) != 0 {
                let buf = &mut self.coarse_face_edges[face.index()];
                if buf.len() != xy_len {
                    buf.resize(xy_len, INVALID_VERTEX);
                } else {
                    buf.fill(INVALID_VERTEX);
                }
            }
        }
    }
}

/// 从 3×3×3 邻域提取实验组 1（Marching Cubes + Transvoxel）统一自然与硬方块表面几何。
pub fn extract_mc_transvoxel_into(
    neighborhood: &ChunkNeighborhood<'_>,
    scratch: &mut SurfaceScratch,
    lod_level: u8,
    spec: TransitionSpec,
    out: &mut SurfaceGeometry,
) {
    out.vertices.clear();
    out.indices.clear();
    out.enclosed_underground = false;
    scratch.reset_regular_index_end();

    let center_has_blocks = neighborhood.center_has_potential_blocks();
    let any_potential_blocks = center_has_blocks || neighborhood.any_potential_blocks();

    let all_uniform = neighborhood.all_uniform_same_side();
    let coarse_crosses = if all_uniform {
        false
    } else {
        scratch.decode_halo(neighborhood)
    };
    let slab_needs_pass = if coarse_crosses || spec.faces == 0 {
        false
    } else {
        let coarse_side_is_air = if all_uniform {
            neighborhood
                .center()
                .uniform_value()
                .expect("all_uniform_same_side 为真时中心块必为均匀值")
                .natural
                .density()
                >= NaturalSample::SURFACE
        } else {
            scratch.center_origin_density() >= NaturalSample::SURFACE
        };
        scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air)
    };
    if coarse_crosses || slab_needs_pass {
        if all_uniform {
            // 仅当 27 邻块全部为均匀同侧（decode_halo 跳过写入边带）且细分辨率过渡板条有局部穿透时，
            // 才按中心均匀值填充边带；若粗邻域已解包混合密度（如全实心混合岩石），严禁覆盖为空气！
            let uniform = neighborhood
                .center()
                .uniform_value()
                .expect("all_uniform_same_side 为真时中心块必为均匀值")
                .natural;
            let (densities, materials) = scratch.halo_buffers_mut();
            densities.fill(uniform.density());
            materials.fill(uniform.material());
        }
        scratch.extract_mc_transvoxel_decoded(lod_level, spec, out);
    }

    if !any_potential_blocks || (out.indices.is_empty() && !center_has_blocks) {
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
}

pub(crate) struct BisectContext<'a> {
    pub(crate) origin_l0: [i128; 3],
    pub(crate) lod_level: u8,
    pub(crate) sample_l0: &'a mut dyn FnMut(i128, i128, i128) -> NaturalSample,
}

pub(crate) fn extract_mc_transvoxel_from_halo(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    mc: &mut McScratch,
    lod_level: u8,
    spec: TransitionSpec,
    mut bisect: Option<BisectContext<'_>>,
    out: &mut SurfaceGeometry,
) {
    out.vertices.clear();
    out.indices.clear();
    mc.regular_index_end = 0;

    mc.prepare_regular(spec.faces);
    let grid_offset = 0.5_f32 / f32::from(1_u16 << lod_level.min(8));

    for z in 0..CHUNK_EDGE_USIZE {
        let z_off = (z + HALO) * FIELD_EDGE2;
        for y in 0..CHUNK_EDGE_USIZE {
            let row0 = HALO + FIELD_EDGE * (y + HALO) + z_off;
            let row1 = row0 + FIELD_EDGE;
            let row2 = row0 + FIELD_EDGE2;
            let row3 = row1 + FIELD_EDGE2;
            for x in 0..CHUNK_EDGE_USIZE {
                let d0 = densities[row0 + x];
                let d1 = densities[row0 + x + 1];
                let d2 = densities[row1 + x];
                let d3 = densities[row1 + x + 1];
                let d4 = densities[row2 + x];
                let d5 = densities[row2 + x + 1];
                let d6 = densities[row3 + x];
                let d7 = densities[row3 + x + 1];

                let sign_or = d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7;
                let sign_and = d0 & d1 & d2 & d3 & d4 & d5 & d6 & d7;
                if ((sign_or ^ sign_and) & 0x80) == 0 {
                    continue;
                }

                let case_mask = ((d0 < NaturalSample::SURFACE) as usize)
                    | (((d1 < NaturalSample::SURFACE) as usize) << 1)
                    | (((d2 < NaturalSample::SURFACE) as usize) << 2)
                    | (((d3 < NaturalSample::SURFACE) as usize) << 3)
                    | (((d4 < NaturalSample::SURFACE) as usize) << 4)
                    | (((d5 < NaturalSample::SURFACE) as usize) << 5)
                    | (((d6 < NaturalSample::SURFACE) as usize) << 6)
                    | (((d7 < NaturalSample::SURFACE) as usize) << 7);

                let cell_entry = &REG_CELLS[case_mask];
                let tri_count = usize::from(cell_entry[0]);
                if tri_count == 0 {
                    continue;
                }

                if out.vertices.is_empty() {
                    out.vertices.reserve(256);
                    out.indices.reserve(1536);
                }

                let corner_d = [d0, d1, d2, d3, d4, d5, d6, d7];
                let corner_xyz = [
                    [x, y, z],
                    [x + 1, y, z],
                    [x, y + 1, z],
                    [x + 1, y + 1, z],
                    [x, y, z + 1],
                    [x + 1, y, z + 1],
                    [x, y + 1, z + 1],
                    [x + 1, y + 1, z + 1],
                ];

                let mut edge_verts = [INVALID_VERTEX; 12];
                for &edge_idx in &cell_entry[1..1 + tri_count * 3] {
                    let ei = usize::from(edge_idx);
                    if edge_verts[ei] != INVALID_VERTEX {
                        continue;
                    }
                    let (ca, cb) = REG_EDGES[ei];
                    let pa = corner_xyz[usize::from(ca)];
                    let pb = corner_xyz[usize::from(cb)];
                    let da = corner_d[usize::from(ca)];
                    let db = corner_d[usize::from(cb)];

                    let cached = *regular_edge_slot_mut(mc, ei, x, y);
                    let vid = if cached != INVALID_VERTEX {
                        cached
                    } else {
                        let axis = ei / 4;
                        let id = create_regular_edge_vertex(
                            densities,
                            materials,
                            &mut mc.mat_accum,
                            pa,
                            pb,
                            axis,
                            da,
                            db,
                            grid_offset,
                            spec,
                            bisect.as_mut(),
                            out,
                        );
                        *regular_edge_slot_mut(mc, ei, x, y) = id;
                        if spec.faces != 0 {
                            record_coarse_face_edge(mc, spec.faces, axis, pa, id);
                        }
                        id
                    };
                    edge_verts[ei] = vid;
                }

                for ti in 0..tri_count {
                    let v0 = edge_verts[usize::from(cell_entry[1 + ti * 3])];
                    let v1 = edge_verts[usize::from(cell_entry[1 + ti * 3 + 1])];
                    let v2 = edge_verts[usize::from(cell_entry[1 + ti * 3 + 2])];
                    let p0 = out.vertices[v0 as usize].position;
                    let p1 = out.vertices[v1 as usize].position;
                    let p2 = out.vertices[v2 as usize].position;
                    if has_triangle_area(p0, p1, p2) {
                        out.indices.extend_from_slice(&[v0, v1, v2]);
                    }
                }
            }
        }

        std::mem::swap(&mut mc.slice_xy_curr, &mut mc.slice_xy_next);
        mc.slice_xy_next.fill(INVALID_VERTEX);
        mc.slice_z.fill(INVALID_VERTEX);
    }

    let mut regular_index_end = out.indices.len();
    if spec.faces != 0 {
        for face in TransitionFace::ALL {
            if (spec.faces & face.bit()) != 0 {
                emit_transition_face(
                    densities,
                    materials,
                    mc,
                    face,
                    spec,
                    grid_offset,
                    bisect.as_mut(),
                    &mut regular_index_end,
                    out,
                );
            }
        }
    }

    if out.indices.is_empty() {
        out.vertices.clear();
        mc.regular_index_end = 0;
    } else {
        mc.regular_index_end = regular_index_end;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::{clipping::cross2_uv, *};
    use crate::mc_tables::{TRANS_EDGES, trans_cell_tris};

    #[test]
    fn regular_and_transition_tables_preserve_closed_seam_topology() {
        // 验证 256 常规态与 512 过渡态无越界边引用，且互补对称态具有闭合一致的边界环。
        for (m, row) in REG_CELLS.iter().enumerate() {
            let tc = usize::from(row[0]);
            assert!(tc <= 5);
            for &e in &row[1..1 + tc * 3] {
                assert!(usize::from(e) < 12, "reg mask {m} invalid edge {e}");
            }
        }
        for m in 0..512_usize {
            let tri_edges = trans_cell_tris(m);
            let tc = tri_edges.len() / 3;
            assert!(tc <= 12);
            for &e in tri_edges {
                assert!(usize::from(e) < 16, "trans mask {m} invalid edge {e}");
            }
        }
        // 验证全部 62 个纯细面掩码（fcm == 0 或 fcm == 15，含环形 mask 341）在边中点处全部三角形有向 2D 面积严格同号无重叠。
        let fine_pts: [[f32; 2]; 9] = std::array::from_fn(|i| [(i % 3) as f32, (i / 3) as f32]);
        let fine_mid: [[f32; 2]; 12] = std::array::from_fn(|e| {
            let (a, b) = TRANS_EDGES[e];
            let pa = fine_pts[usize::from(a)];
            let pb = fine_pts[usize::from(b)];
            [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])]
        });
        for m in 1..511_usize {
            let fcm =
                (m & 1) | (((m >> 2) & 1) << 1) | (((m >> 6) & 1) << 2) | (((m >> 8) & 1) << 3);
            if fcm != 0 && fcm != 15 {
                continue;
            }
            let expected_sign = if fcm == 0 { 1.0_f32 } else { -1.0_f32 };
            for tri in trans_cell_tris(m).chunks_exact(3) {
                let a = fine_mid[usize::from(tri[0])];
                let b = fine_mid[usize::from(tri[1])];
                let c = fine_mid[usize::from(tri[2])];
                let area2 = cross2_uv(a, b, c);
                assert!(
                    area2 * expected_sign > 1e-4,
                    "fine-only mask {m} has zero/inverted triangle {tri:?} area2={area2}"
                );
            }
        }
        // 验证 512 过渡态的粗侧面 (12..16) 与常规 -X 面 (edges 4,6,8,10) 在所有 512x256 相容对上一致。
        let net_edges = |tris: &[[u8; 3]]| {
            let mut map: BTreeMap<(u8, u8), i32> = BTreeMap::new();
            for &[a, b, c] in tris {
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let (lo, hi, dir) = if u < v { (u, v, 1) } else { (v, u, -1) };
                    *map.entry((lo, hi)).or_default() += dir;
                }
            }
            map.into_iter()
                .filter_map(|((lo, hi), n)| match n {
                    1 => Some((lo, hi)),
                    -1 => Some((hi, lo)),
                    0 => None,
                    _ => panic!("non-manifold edge"),
                })
                .collect::<BTreeSet<_>>()
        };
        let mut reg_bnd = Vec::with_capacity(256);
        for row in &REG_CELLS {
            let tc = usize::from(row[0]);
            let tris: Vec<[u8; 3]> = (0..tc)
                .map(|i| [row[1 + 3 * i], row[2 + 3 * i], row[3 + 3 * i]])
                .collect();
            reg_bnd.push(net_edges(&tris));
        }
        for tm in 0..512_usize {
            let tri_edges = trans_cell_tris(tm);
            let tris: Vec<[u8; 3]> = tri_edges
                .chunks_exact(3)
                .map(|t| [t[0], t[1], t[2]])
                .collect();
            let tb = net_edges(&tris);
            let t_coarse: BTreeSet<(u8, u8)> = tb
                .iter()
                .filter_map(|&(u, v)| {
                    let m = |e| match e {
                        12 => Some(4),
                        13 => Some(6),
                        14 => Some(8),
                        15 => Some(10),
                        _ => None,
                    };
                    Some((m(u)?, m(v)?))
                })
                .collect();
            for (rm, rb) in reg_bnd.iter().enumerate() {
                let t = |c: u8| ((tm >> c) & 1) != 0;
                let r = |c: u8| ((rm >> c) & 1) != 0;
                if t(0) != r(0) || t(2) != r(2) || t(6) != r(4) || t(8) != r(6) {
                    continue;
                }
                let r_neg_x: BTreeSet<(u8, u8)> = rb
                    .iter()
                    .filter(|&&(u, v)| matches!(u, 4 | 6 | 8 | 10) && matches!(v, 4 | 6 | 8 | 10))
                    .map(|&(u, v)| (v, u))
                    .collect();
                assert_eq!(t_coarse, r_neg_x, "coarse seam mismatch tm={tm} rm={rm}");
            }
        }
    }
}
