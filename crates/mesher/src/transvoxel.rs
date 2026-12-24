use voxel::{CHUNK_EDGE_USIZE, NaturalId, NaturalSample};

use crate::mc_tables::{REG_CELLS, REG_EDGES, TRANS_EDGES, trans_cell_tris};
use crate::neighborhood::{ChunkNeighborhood, FIELD_EDGE, FIELD_EDGE2, FIELD_VOLUME, HALO};
use crate::surface::{
    INVALID_VERTEX, SurfaceGeometry, SurfaceScratch, SurfaceVertex, add_material, bspline_weights,
    has_triangle_area,
};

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

    if spec.faces != 0 {
        let mut regular_index_end = out.indices.len();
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
    }
}

#[inline]
fn face_corner_xyz(basis: FaceBasis, cm_u: usize, cm_v: usize) -> [usize; 3] {
    [
        (basis.origin[0] + cm_u as i32 * basis.u_dir[0] + cm_v as i32 * basis.v_dir[0]) as usize,
        (basis.origin[1] + cm_u as i32 * basis.u_dir[1] + cm_v as i32 * basis.v_dir[1]) as usize,
        (basis.origin[2] + cm_u as i32 * basis.u_dir[2] + cm_v as i32 * basis.v_dir[2]) as usize,
    ]
}

#[inline]
fn face_corner_pos(
    basis: FaceBasis,
    cm_u: usize,
    cm_v: usize,
    spec: TransitionSpec,
    grid_offset: f32,
) -> [f32; 3] {
    let pm = face_corner_xyz(basis, cm_u, cm_v);
    let mut pos = [pm[0] as f32, pm[1] as f32, pm[2] as f32];
    if spec.faces != 0 {
        let [px, py, pz] = pos;
        let dx = axis_transition_delta(
            spec,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
        );
        let dy = axis_transition_delta(
            spec,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
        );
        let dz = axis_transition_delta(
            spec,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
        );
        pos = [px + dx, py + dy, pz + dz];
    }
    [
        pos[0] + grid_offset,
        pos[1] + grid_offset,
        pos[2] + grid_offset,
    ]
}

/// 在共享粗角点 `(cm_u, cm_v)` 按与常规 MC 边顶点完全一致的内缩位移 `axis_transition_delta`
/// 生成或复用精确角点顶点，全程复用 `McScratch::corner_fallback`（零每块临时堆分配）与
/// 各向同性 3×3×3 角点材质采样（`pm ∈ [0..=32]³` 严格不越界）。
#[expect(
    clippy::too_many_arguments,
    reason = "过渡单元临界角点生成需要读取邻域密度/材质、复用的角点缓存、面基与内缩配置以保证位级位置一致"
)]
fn resolve_corner_fallback_vertex(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    slab_m: &[NaturalId],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    corner_fallback: &mut Vec<u32>,
    corner_fallback_ready: &mut bool,
    basis: FaceBasis,
    cm_u: usize,
    cm_v: usize,
    spec: TransitionSpec,
    grid_offset: f32,
    out: &mut SurfaceGeometry,
) -> u32 {
    if !*corner_fallback_ready {
        if corner_fallback.len() != CORNER_SLICE_AREA {
            corner_fallback.resize(CORNER_SLICE_AREA, INVALID_VERTEX);
        } else {
            corner_fallback.fill(INVALID_VERTEX);
        }
        *corner_fallback_ready = true;
    }
    let slot = cm_u + CORNER_GRID_EDGE * cm_v;
    if corner_fallback[slot] != INVALID_VERTEX {
        return corner_fallback[slot];
    }

    let pm = face_corner_xyz(basis, cm_u, cm_v);
    let world_pos = face_corner_pos(basis, cm_u, cm_v, spec, grid_offset);

    let fidx = field_idx(pm[0] + HALO, pm[1] + HALO, pm[2] + HALO);
    let g = gradient_at_field(densities, fidx);
    let len_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    let normal = if len_sq > 1e-8 {
        let inv = 1.0 / len_sq.sqrt();
        [g[0] * inv, g[1] * inv, g[2] * inv]
    } else if densities[fidx] >= NaturalSample::SURFACE {
        // 粗侧空气 (>=128)、细侧实心 (<128) 时，由实向空法线沿 +w_dir（与 D 封口 CCW 几何法向 u×v = +w 一致）。
        [
            basis.w_dir[0] as f32,
            basis.w_dir[1] as f32,
            basis.w_dir[2] as f32,
        ]
    } else {
        [
            -basis.w_dir[0] as f32,
            -basis.w_dir[1] as f32,
            -basis.w_dir[2] as f32,
        ]
    };
    let (mut mats, mut weights) = point_materials_3d(
        materials,
        mat_accum,
        [pm[0] + HALO, pm[1] + HALO, pm[2] + HALO],
    );
    if mats[0].0 == 0 && slab_m.len() == TRANSITION_SLAB_LEN {
        // 当粗邻域全空气（例如薄层 |x-0.5|-0.01）导致粗材质为零时，回退采样细板条 w=1 交界面 3×3 邻域材质。
        let su = 2 * cm_u + 2;
        let sv = 2 * cm_v + 2;
        let w_int = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
        mat_accum.clear();
        for (ov, &vv) in [sv - 1, sv, sv + 1].iter().enumerate() {
            for (ou, &uu) in [su - 1, su, su + 1].iter().enumerate() {
                let m = slab_m[transition_slab_index(uu, vv, 1)];
                if m.0 != 0 {
                    add_material(mat_accum, m, w_int[ou] * w_int[ov]);
                }
            }
        }
        (mats, weights) = finalize_materials(mat_accum);
    }

    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(SurfaceVertex {
        position: world_pos,
        normal,
        materials: mats,
        weights,
    });
    corner_fallback[slot] = id;
    id
}

/// 当细分辨率板条与粗分辨率网格因量化临界（例如 `d_fine = 127 < 128` 而 `d_coarse = 128 >= 128`）
/// 在共享角点处出现符号临界偏差时，不篡改粗密度（严格保持与相邻无过渡粗块共享棱边一致），
/// 而是回退至该共享粗角点的精确角点顶点。
#[expect(
    clippy::too_many_arguments,
    reason = "过渡单元粗边临界回退需要读取邻域密度/材质、面基与内缩配置以保证位级位置一致"
)]
fn resolve_missing_coarse_edge_vertex(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    slab_m: &[NaturalId],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    corner_fallback: &mut Vec<u32>,
    corner_fallback_ready: &mut bool,
    basis: FaceBasis,
    cu: usize,
    cv: usize,
    ei: usize,
    s: &[u8; 9],
    spec: TransitionSpec,
    grid_offset: f32,
    out: &mut SurfaceGeometry,
) -> u32 {
    let ((cu_a, cv_a, fa), (cu_b, cv_b, fb)) = match ei {
        12 => ((cu, cv, 0_usize), (cu + 1, cv, 2_usize)),
        13 => ((cu, cv + 1, 6_usize), (cu + 1, cv + 1, 8_usize)),
        14 => ((cu, cv, 0_usize), (cu, cv + 1, 6_usize)),
        15 => ((cu + 1, cv, 2_usize), (cu + 1, cv + 1, 8_usize)),
        _ => unreachable!(),
    };
    let face_grid_xyz = |u: usize, v: usize| -> [usize; 3] {
        [
            (basis.origin[0] + u as i32 * basis.u_dir[0] + v as i32 * basis.v_dir[0]) as usize,
            (basis.origin[1] + u as i32 * basis.u_dir[1] + v as i32 * basis.v_dir[1]) as usize,
            (basis.origin[2] + u as i32 * basis.u_dir[2] + v as i32 * basis.v_dir[2]) as usize,
        ]
    };
    let pa = face_grid_xyz(cu_a, cv_a);
    let pb = face_grid_xyz(cu_b, cv_b);
    let dc_a = densities[field_idx(pa[0] + HALO, pa[1] + HALO, pa[2] + HALO)];
    let dc_b = densities[field_idx(pb[0] + HALO, pb[1] + HALO, pb[2] + HALO)];
    let a_mismatch = (s[fa] < NaturalSample::SURFACE) != (dc_a < NaturalSample::SURFACE);
    let b_mismatch = (s[fb] < NaturalSample::SURFACE) != (dc_b < NaturalSample::SURFACE);
    let (cm_u, cm_v) = if a_mismatch || !b_mismatch {
        (cu_a, cv_a)
    } else {
        (cu_b, cv_b)
    };
    resolve_corner_fallback_vertex(
        densities,
        materials,
        slab_m,
        mat_accum,
        corner_fallback,
        corner_fallback_ready,
        basis,
        cm_u,
        cm_v,
        spec,
        grid_offset,
        out,
    )
}

#[inline]
fn regular_edge_slot_mut(mc: &mut McScratch, edge_idx: usize, x: usize, y: usize) -> &mut u32 {
    match edge_idx {
        0 => &mut mc.slice_xy_curr[2 * (x + CORNER_GRID_EDGE * y)],
        1 => &mut mc.slice_xy_curr[2 * (x + CORNER_GRID_EDGE * (y + 1))],
        2 => &mut mc.slice_xy_next[2 * (x + CORNER_GRID_EDGE * y)],
        3 => &mut mc.slice_xy_next[2 * (x + CORNER_GRID_EDGE * (y + 1))],
        4 => &mut mc.slice_xy_curr[2 * (x + CORNER_GRID_EDGE * y) + 1],
        5 => &mut mc.slice_xy_curr[2 * (x + 1 + CORNER_GRID_EDGE * y) + 1],
        6 => &mut mc.slice_xy_next[2 * (x + CORNER_GRID_EDGE * y) + 1],
        7 => &mut mc.slice_xy_next[2 * (x + 1 + CORNER_GRID_EDGE * y) + 1],
        8 => &mut mc.slice_z[x + CORNER_GRID_EDGE * y],
        9 => &mut mc.slice_z[x + 1 + CORNER_GRID_EDGE * y],
        10 => &mut mc.slice_z[x + CORNER_GRID_EDGE * (y + 1)],
        11 => &mut mc.slice_z[x + 1 + CORNER_GRID_EDGE * (y + 1)],
        _ => unreachable!(),
    }
}

#[inline]
fn record_coarse_face_edge(
    mc: &mut McScratch,
    transition_mask: u8,
    axis: usize,
    pa: [usize; 3],
    id: u32,
) {
    let [x, y, z] = pa;
    if axis != 0 {
        let local_axis = usize::from(axis == 2); // y->0 (u), z->1 (v)
        if x == 0 && (transition_mask & TransitionFace::NegX.bit()) != 0 {
            mc.coarse_face_edges[TransitionFace::NegX.index()]
                [2 * (y + CORNER_GRID_EDGE * z) + local_axis] = id;
        }
        if x == CHUNK_EDGE_USIZE && (transition_mask & TransitionFace::PosX.bit()) != 0 {
            // PosX: u=+Z, v=+Y -> z is u(0), y is v(1)
            let uv_axis = 1 - local_axis;
            mc.coarse_face_edges[TransitionFace::PosX.index()]
                [2 * (z + CORNER_GRID_EDGE * y) + uv_axis] = id;
        }
    }
    if axis != 1 {
        let local_axis = usize::from(axis == 0); // z->0 (u), x->1 (v)
        if y == 0 && (transition_mask & TransitionFace::NegY.bit()) != 0 {
            mc.coarse_face_edges[TransitionFace::NegY.index()]
                [2 * (z + CORNER_GRID_EDGE * x) + local_axis] = id;
        }
        if y == CHUNK_EDGE_USIZE && (transition_mask & TransitionFace::PosY.bit()) != 0 {
            let uv_axis = 1 - local_axis;
            mc.coarse_face_edges[TransitionFace::PosY.index()]
                [2 * (x + CORNER_GRID_EDGE * z) + uv_axis] = id;
        }
    }
    if axis != 2 {
        let local_axis = usize::from(axis == 1); // x->0 (u), y->1 (v)
        if z == 0 && (transition_mask & TransitionFace::NegZ.bit()) != 0 {
            mc.coarse_face_edges[TransitionFace::NegZ.index()]
                [2 * (x + CORNER_GRID_EDGE * y) + local_axis] = id;
        }
        if z == CHUNK_EDGE_USIZE && (transition_mask & TransitionFace::PosZ.bit()) != 0 {
            let uv_axis = 1 - local_axis;
            mc.coarse_face_edges[TransitionFace::PosZ.index()]
                [2 * (y + CORNER_GRID_EDGE * x) + uv_axis] = id;
        }
    }
}

/// 将原生 L0 边插值参数量化为固定 12 位二进分数（`1 / 4096` 体素）。
///
/// 块内局部顶点坐标范围在 `[0, 33.5]` 内（`f32` 最粗 ULP 为 `2^-18`）。当 `t_sub` 为 `2^-12` 的整数倍时，
/// 任意层级 `L ∈ 0..=4`（乃至 `L6`）的局部坐标 `(p_lo_local + 0.5 + t_sub) / 2^L` 均为 `2^-(12 + L) >= 2^-18`
/// 的精确二进分数，在局部 `f32` 与乘以 `2^L` 回到世界坐标时均零舍入误差，保证相邻不同原点/层级的粗细块
/// 对同一条原生子边算出逐位一致的世界坐标。
#[inline]
fn quantize_edge_t(t: f32) -> f32 {
    const QUANT_SCALE: f32 = 4096.0;
    const QUANT_INV: f32 = 1.0 / QUANT_SCALE;
    (t.clamp(0.0, 1.0) * QUANT_SCALE).round() * QUANT_INV
}

/// 对异号粗边 `[world_a, world_a + (1 << level) * e_axis]` 执行 1:2 层级中点递归定位至原生 L0 子边，
/// 并在距等值面最近的原生端点处采样 6 邻域中心差分法线与交点附近表层材质。
///
/// 同一世界空间有向边在相邻同级粗块及 1:2 过渡面细边中产生完全一致的 `(world_a, axis, level)`，
/// 保证跨块与跨层级 1:2 过渡水密对齐（0 开放边）。
#[expect(
    clippy::too_many_arguments,
    reason = "1:2 粗边二分定位直接复用端点密度/材质、回调与材质累加缓冲，避免中间堆分配"
)]
fn bisect_edge_vertex_attrs(
    world_a: [i128; 3],
    axis: usize,
    level: u8,
    da: u8,
    db: u8,
    ma: NaturalId,
    mb: NaturalId,
    sample_l0: &mut dyn FnMut(i128, i128, i128) -> NaturalSample,
    mat_accum: &mut Vec<(NaturalId, f32)>,
) -> (f32, [f32; 3], [NaturalId; 4], [f32; 4]) {
    let step = 1_i128 << level;
    let mut lo_off = 0_i128;
    let mut span = step;
    let mut d_lo = da;
    let mut d_hi = db;
    let mut m_lo = ma;
    let mut m_hi = mb;

    while span > 1 {
        let half = span >> 1;
        let mid_off = lo_off + half;
        let mut mid_w = world_a;
        mid_w[axis] += mid_off;
        let s_mid = sample_l0(mid_w[0], mid_w[1], mid_w[2]);
        let d_mid = s_mid.density();
        let m_mid = if s_mid.is_inside() {
            s_mid.material()
        } else {
            NaturalId(0)
        };
        if (d_lo < NaturalSample::SURFACE) != (d_mid < NaturalSample::SURFACE) {
            d_hi = d_mid;
            m_hi = m_mid;
        } else {
            lo_off = mid_off;
            d_lo = d_mid;
            m_lo = m_mid;
        }
        span = half;
    }

    let denom = f32::from(d_hi) - f32::from(d_lo);
    let t_sub = if denom.abs() > 0.0 {
        quantize_edge_t((SURFACE_F32 - f32::from(d_lo)) / denom)
    } else {
        0.5
    };
    let t = (lo_off as f32 + t_sub) / (step as f32);

    let mut p_lo = world_a;
    p_lo[axis] += lo_off;
    let mut p_hi = p_lo;
    p_hi[axis] += 1;

    let dist_lo = (i16::from(d_lo) - i16::from(NaturalSample::SURFACE)).abs();
    let dist_hi = (i16::from(d_hi) - i16::from(NaturalSample::SURFACE)).abs();
    let near_is_lo = dist_lo <= dist_hi;
    let p_near = if near_is_lo { p_lo } else { p_hi };

    let mut sample_at = |dx: i128, dy: i128, dz: i128| -> (u8, NaturalId) {
        let s = sample_l0(p_near[0] + dx, p_near[1] + dy, p_near[2] + dz);
        let m = if s.is_inside() {
            s.material()
        } else {
            NaturalId(0)
        };
        (s.density(), m)
    };

    // 沿 axis 的一侧即是原生子边的另一端，仅需补采反侧与 4 个切向邻点（共 5 次 L0 采样）。
    let mut extra_neighbors = [(0_u8, NaturalId(0)); 5];
    let mut extra_len = 0_usize;
    let mut push_extra = |dm: (u8, NaturalId)| {
        extra_neighbors[extra_len] = dm;
        extra_len += 1;
        dm
    };

    let (dxm, dxp) = if axis == 0 {
        if near_is_lo {
            (push_extra(sample_at(-1, 0, 0)), (d_hi, m_hi))
        } else {
            ((d_lo, m_lo), push_extra(sample_at(1, 0, 0)))
        }
    } else {
        (
            push_extra(sample_at(-1, 0, 0)),
            push_extra(sample_at(1, 0, 0)),
        )
    };
    let (dym, dyp) = if axis == 1 {
        if near_is_lo {
            (push_extra(sample_at(0, -1, 0)), (d_hi, m_hi))
        } else {
            ((d_lo, m_lo), push_extra(sample_at(0, 1, 0)))
        }
    } else {
        (
            push_extra(sample_at(0, -1, 0)),
            push_extra(sample_at(0, 1, 0)),
        )
    };
    let (dzm, dzp) = if axis == 2 {
        if near_is_lo {
            (push_extra(sample_at(0, 0, -1)), (d_hi, m_hi))
        } else {
            ((d_lo, m_lo), push_extra(sample_at(0, 0, 1)))
        }
    } else {
        (
            push_extra(sample_at(0, 0, -1)),
            push_extra(sample_at(0, 0, 1)),
        )
    };

    let mut g = [
        f32::from(dxp.0) - f32::from(dxm.0),
        f32::from(dyp.0) - f32::from(dym.0),
        f32::from(dzp.0) - f32::from(dzm.0),
    ];
    // 薄实体层 / 薄空腔处，p_near 反侧邻点已跨过另一侧界面，中心差分会失真甚至与三角形朝向完全反向。
    // 此时用未跨界的原生子边单侧差分（×2 对齐 2 格中心差分量纲）替代轴向分量，严格保持法线由实心指向空气。
    let d_near = if near_is_lo { d_lo } else { d_hi };
    let d_opp = match axis {
        0 => {
            if near_is_lo {
                dxm.0
            } else {
                dxp.0
            }
        }
        1 => {
            if near_is_lo {
                dym.0
            } else {
                dyp.0
            }
        }
        _ => {
            if near_is_lo {
                dzm.0
            } else {
                dzp.0
            }
        }
    };
    let g_edge_axis = f32::from(d_hi) - f32::from(d_lo);
    let opp_crosses_surface = (d_near < NaturalSample::SURFACE) != (d_opp < NaturalSample::SURFACE);
    if g_edge_axis != 0.0 && (opp_crosses_surface || g[axis] * g_edge_axis <= 0.0) {
        g[axis] = 2.0 * g_edge_axis;
    }

    let len_sq = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
    let normal = if len_sq > 1e-8 {
        let inv = 1.0 / len_sq.sqrt();
        [g[0] * inv, g[1] * inv, g[2] * inv]
    } else {
        let mut fallback = [0.0_f32; 3];
        fallback[axis] = if d_lo < d_hi { 1.0 } else { -1.0 };
        fallback
    };

    let solid_mat = if d_lo < NaturalSample::SURFACE {
        m_lo
    } else {
        m_hi
    };
    mat_accum.clear();
    let mut dom = solid_mat;
    let mut uniform_ok = dom.0 != 0;
    if solid_mat.0 != 0 {
        add_material(mat_accum, solid_mat, 4.0);
    }
    for &(d, m) in &extra_neighbors[..extra_len] {
        if d < NaturalSample::SURFACE && m.0 != 0 {
            if dom.0 == 0 {
                dom = m;
                uniform_ok = true;
            } else if m != dom {
                uniform_ok = false;
            }
            add_material(mat_accum, m, 1.0);
        }
    }
    let (mats, weights) = if uniform_ok {
        (
            [dom, NaturalId(0), NaturalId(0), NaturalId(0)],
            [1.0, 0.0, 0.0, 0.0],
        )
    } else {
        finalize_materials(mat_accum)
    };

    (t, normal, mats, weights)
}

#[expect(
    clippy::too_many_arguments,
    reason = "常规 MC 边顶点生成直接使用邻域密度、材质与工作缓冲引用，避免中间封装"
)]
fn create_regular_edge_vertex(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    pa: [usize; 3],
    pb: [usize; 3],
    axis: usize,
    da: u8,
    db: u8,
    grid_offset: f32,
    spec: TransitionSpec,
    bisect: Option<&mut BisectContext<'_>>,
    out: &mut SurfaceGeometry,
) -> u32 {
    let (t, normal, mats, weights) = if let Some(ctx) = bisect
        && ctx.lod_level > 0
    {
        let step = 1_i128 << ctx.lod_level;
        let world_a = [
            ctx.origin_l0[0] + pa[0] as i128 * step,
            ctx.origin_l0[1] + pa[1] as i128 * step,
            ctx.origin_l0[2] + pa[2] as i128 * step,
        ];
        let ma = materials[field_idx(pa[0] + HALO, pa[1] + HALO, pa[2] + HALO)];
        let mb = materials[field_idx(pb[0] + HALO, pb[1] + HALO, pb[2] + HALO)];
        bisect_edge_vertex_attrs(
            world_a,
            axis,
            ctx.lod_level,
            da,
            db,
            ma,
            mb,
            ctx.sample_l0,
            mat_accum,
        )
    } else {
        let denom = f32::from(db) - f32::from(da);
        let t = if denom.abs() > 0.0 {
            quantize_edge_t((SURFACE_F32 - f32::from(da)) / denom)
        } else {
            0.5
        };
        let normal = edge_normal_3d(
            densities,
            field_idx(pa[0] + HALO, pa[1] + HALO, pa[2] + HALO),
            field_idx(pb[0] + HALO, pb[1] + HALO, pb[2] + HALO),
            axis,
            da,
            db,
            t,
        );
        let (mats, weights) = edge_materials_3d(
            materials,
            mat_accum,
            [pa[0] + HALO, pa[1] + HALO, pa[2] + HALO],
            axis,
            t,
        );
        (t, normal, mats, weights)
    };

    let mut pos = [pa[0] as f32, pa[1] as f32, pa[2] as f32];
    pos[axis] += t;

    if spec.faces != 0 {
        let [px, py, pz] = pos;
        let dx = axis_transition_delta(
            spec,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
        );
        let dy = axis_transition_delta(
            spec,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
        );
        let dz = axis_transition_delta(
            spec,
            pz,
            TransitionFace::NegZ,
            TransitionFace::PosZ,
            px,
            TransitionFace::NegX,
            TransitionFace::PosX,
            py,
            TransitionFace::NegY,
            TransitionFace::PosY,
        );
        pos = [px + dx, py + dy, pz + dz];
    }

    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(SurfaceVertex {
        position: [
            pos[0] + grid_offset,
            pos[1] + grid_offset,
            pos[2] + grid_offset,
        ],
        normal,
        materials: mats,
        weights,
    });
    id
}

#[expect(
    clippy::too_many_arguments,
    reason = "计算单轴方向考虑垂直邻块约束的过渡单元内缩位移"
)]
#[inline]
fn axis_transition_delta(
    spec: TransitionSpec,
    coord: f32,
    neg_face: TransitionFace,
    pos_face: TransitionFace,
    u_coord: f32,
    u_neg: TransitionFace,
    u_pos: TransitionFace,
    v_coord: f32,
    v_neg: TransitionFace,
    v_pos: TransitionFace,
) -> f32 {
    let max_c = CHUNK_EDGE_USIZE as f32;
    if (spec.faces & neg_face.bit()) != 0 && coord < 1.0 {
        let fu = face_perp_factor(spec, neg_face, u_coord, u_neg, u_pos);
        let fv = face_perp_factor(spec, neg_face, v_coord, v_neg, v_pos);
        TRANSITION_INSET * fu * fv * (1.0 - coord)
    } else if (spec.faces & pos_face.bit()) != 0 && coord > max_c - 1.0 {
        let fu = face_perp_factor(spec, pos_face, u_coord, u_neg, u_pos);
        let fv = face_perp_factor(spec, pos_face, v_coord, v_neg, v_pos);
        -TRANSITION_INSET * fu * fv * (coord - (max_c - 1.0))
    } else {
        0.0
    }
}

#[inline]
fn face_perp_factor(
    spec: TransitionSpec,
    face: TransitionFace,
    perp_coord: f32,
    perp_neg: TransitionFace,
    perp_pos: TransitionFace,
) -> f32 {
    let max_c = CHUNK_EDGE_USIZE as f32;
    if perp_coord < 1.0 {
        let allowed = (spec.faces & perp_neg.bit()) != 0
            || (spec.neighbor_faces[perp_neg.index()] & face.bit()) != 0;
        if allowed {
            1.0
        } else {
            perp_coord.clamp(0.0, 1.0)
        }
    } else if perp_coord > max_c - 1.0 {
        let allowed = (spec.faces & perp_pos.bit()) != 0
            || (spec.neighbor_faces[perp_pos.index()] & face.bit()) != 0;
        if allowed {
            1.0
        } else {
            (max_c - perp_coord).clamp(0.0, 1.0)
        }
    } else {
        1.0
    }
}

#[inline]
const fn field_idx(fx: usize, fy: usize, fz: usize) -> usize {
    fx + FIELD_EDGE * (fy + FIELD_EDGE * fz)
}

#[inline]
fn gradient_at_field(densities: &[u8; FIELD_VOLUME], idx: usize) -> [f32; 3] {
    [
        f32::from(densities[idx + 1]) - f32::from(densities[idx - 1]),
        f32::from(densities[idx + FIELD_EDGE]) - f32::from(densities[idx - FIELD_EDGE]),
        f32::from(densities[idx + FIELD_EDGE2]) - f32::from(densities[idx - FIELD_EDGE2]),
    ]
}

#[inline]
fn edge_normal_3d(
    densities: &[u8; FIELD_VOLUME],
    idx_a: usize,
    idx_b: usize,
    axis: usize,
    da: u8,
    db: u8,
    t: f32,
) -> [f32; 3] {
    let ga = gradient_at_field(densities, idx_a);
    let gb = gradient_at_field(densities, idx_b);
    let inv_t = 1.0 - t;
    let gx = inv_t * ga[0] + t * gb[0];
    let gy = inv_t * ga[1] + t * gb[1];
    let gz = inv_t * ga[2] + t * gb[2];
    let len_sq = gx * gx + gy * gy + gz * gz;
    if len_sq > 1e-8 {
        let inv = 1.0 / len_sq.sqrt();
        return [gx * inv, gy * inv, gz * inv];
    }
    let mut fallback = [0.0_f32; 3];
    fallback[axis] = if da < db { 1.0 } else { -1.0 };
    fallback
}

fn edge_materials_3d(
    materials: &[NaturalId; FIELD_VOLUME],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    pa_field: [usize; 3],
    axis: usize,
    t: f32,
) -> ([NaturalId; 4], [f32; 4]) {
    let [fx, fy, fz] = pa_field;
    // 快速路径：检查端点及最近邻若全为单一非零材料（或空气），直接返回 [m, 0, 0, 0]。
    let ma = materials[field_idx(fx, fy, fz)];
    let mb_idx = match axis {
        0 => field_idx(fx + 1, fy, fz),
        1 => field_idx(fx, fy + 1, fz),
        _ => field_idx(fx, fy, fz + 1),
    };
    let mb = materials[mb_idx];
    let dom = if ma.0 != 0 { ma } else { mb };

    let x_range = if axis == 0 {
        [fx - 1, fx, fx + 1, fx + 2]
    } else {
        [fx - 1, fx, fx + 1, fx]
    };
    let y_range = if axis == 1 {
        [fy - 1, fy, fy + 1, fy + 2]
    } else {
        [fy - 1, fy, fy + 1, fy]
    };
    let z_range = if axis == 2 {
        [fz - 1, fz, fz + 1, fz + 2]
    } else {
        [fz - 1, fz, fz + 1, fz]
    };

    let wt = bspline_weights(t);
    let w_int = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0];
    let wx = if axis == 0 { wt } else { w_int };
    let wy = if axis == 1 { wt } else { w_int };
    let wz = if axis == 2 { wt } else { w_int };
    let nx = if axis == 0 { 4 } else { 3 };
    let ny = if axis == 1 { 4 } else { 3 };
    let nz = if axis == 2 { 4 } else { 3 };

    mat_accum.clear();
    let mut uniform_ok = dom.0 != 0;
    for oz in 0..nz {
        let wz_v = wz[oz];
        let z_off = z_range[oz] * FIELD_EDGE2;
        for oy in 0..ny {
            let wyz = wy[oy] * wz_v;
            let y_off = z_off + y_range[oy] * FIELD_EDGE;
            for ox in 0..nx {
                let m = materials[y_off + x_range[ox]];
                if m.0 != 0 {
                    if m != dom {
                        uniform_ok = false;
                    }
                    add_material(mat_accum, m, wx[ox] * wyz);
                }
            }
        }
    }

    if uniform_ok {
        return (
            [dom, NaturalId(0), NaturalId(0), NaturalId(0)],
            [1.0, 0.0, 0.0, 0.0],
        );
    }

    finalize_materials(mat_accum)
}

/// 格点精确坐标 `[fx, fy, fz]`（`fx, fy, fz ∈ 2..=34`）的对称 3×3×3 B-spline 材质采样，
/// 严格访问 `[f-1..=f+1] ⊆ 1..=35 < FIELD_EDGE`，永不越界。
fn point_materials_3d(
    materials: &[NaturalId; FIELD_VOLUME],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    p_field: [usize; 3],
) -> ([NaturalId; 4], [f32; 4]) {
    let [fx, fy, fz] = p_field;
    let center = materials[field_idx(fx, fy, fz)];
    let w_int = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0];
    let x_range = [fx - 1, fx, fx + 1];
    let y_range = [fy - 1, fy, fy + 1];
    let z_range = [fz - 1, fz, fz + 1];

    mat_accum.clear();
    let mut dom = center;
    let mut uniform_ok = dom.0 != 0;
    for (oz, &zz) in z_range.iter().enumerate() {
        let wz = w_int[oz];
        let z_off = zz * FIELD_EDGE2;
        for (oy, &yy) in y_range.iter().enumerate() {
            let wyz = w_int[oy] * wz;
            let y_off = z_off + yy * FIELD_EDGE;
            for (ox, &xx) in x_range.iter().enumerate() {
                let m = materials[y_off + xx];
                if m.0 != 0 {
                    if dom.0 == 0 {
                        dom = m;
                        uniform_ok = true;
                    } else if m != dom {
                        uniform_ok = false;
                    }
                    add_material(mat_accum, m, w_int[ox] * wyz);
                }
            }
        }
    }

    if uniform_ok {
        return (
            [dom, NaturalId(0), NaturalId(0), NaturalId(0)],
            [1.0, 0.0, 0.0, 0.0],
        );
    }

    finalize_materials(mat_accum)
}

#[inline]
fn finalize_materials(mat_accum: &mut [(NaturalId, f32)]) -> ([NaturalId; 4], [f32; 4]) {
    if mat_accum.is_empty() {
        return ([NaturalId(0); 4], [0.0; 4]);
    }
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

#[derive(Clone, Copy)]
enum CapVertex {
    Corner(u8),
    Edge(u8),
}

#[derive(Clone, Copy, Default)]
struct FacePolyVert {
    vid: u32,
    uv: [f32; 2],
}

#[derive(Clone, Copy, Default)]
struct FacePoly {
    verts: [FacePolyVert; 8],
    len: usize,
}

impl FacePoly {
    #[inline]
    fn push(&mut self, v: FacePolyVert) {
        if self.len > 0
            && (v.uv[0] - self.verts[self.len - 1].uv[0]).abs()
                + (v.uv[1] - self.verts[self.len - 1].uv[1]).abs()
                <= 1e-5
        {
            return;
        }
        if self.len < self.verts.len() {
            self.verts[self.len] = v;
            self.len += 1;
        }
    }

    fn close(&mut self) {
        while self.len > 1
            && (self.verts[0].uv[0] - self.verts[self.len - 1].uv[0]).abs()
                + (self.verts[0].uv[1] - self.verts[self.len - 1].uv[1]).abs()
                <= 1e-5
        {
            self.len -= 1;
        }
    }

    fn area2(&self) -> f32 {
        if self.len < 3 {
            return 0.0;
        }
        let mut s = 0.0_f32;
        for i in 0..self.len {
            let a = self.verts[i].uv;
            let b = self.verts[(i + 1) % self.len].uv;
            s += a[0] * b[1] - b[0] * a[1];
        }
        s
    }
}

#[inline]
fn project_face_uv(p: [f32; 3], basis: FaceBasis, grid_offset: f32) -> [f32; 2] {
    let rx = p[0] - (basis.origin[0] as f32 + grid_offset);
    let ry = p[1] - (basis.origin[1] as f32 + grid_offset);
    let rz = p[2] - (basis.origin[2] as f32 + grid_offset);
    [
        rx * basis.u_dir[0] as f32 + ry * basis.u_dir[1] as f32 + rz * basis.u_dir[2] as f32,
        rx * basis.v_dir[0] as f32 + ry * basis.v_dir[1] as f32 + rz * basis.v_dir[2] as f32,
    ]
}

/// 从 `out.indices[0..*regular_index_end]` 中 O(1) 交换删除指定起始下标 `tri_idx` 的常规三角形。
fn remove_regular_triangle_at(
    tri_idx: usize,
    regular_index_end: &mut usize,
    out: &mut SurfaceGeometry,
) {
    let last_reg = *regular_index_end - 3;
    if tri_idx != last_reg {
        out.indices[tri_idx] = out.indices[last_reg];
        out.indices[tri_idx + 1] = out.indices[last_reg + 1];
        out.indices[tri_idx + 2] = out.indices[last_reg + 2];
    }
    let last_all = out.indices.len() - 3;
    if last_reg != last_all {
        out.indices[last_reg] = out.indices[last_all];
        out.indices[last_reg + 1] = out.indices[last_all + 1];
        out.indices[last_reg + 2] = out.indices[last_all + 2];
    }
    out.indices.truncate(last_all);
    *regular_index_end = last_reg;
}

fn push_interpolated_face_vertex(va: u32, vb: u32, t: f32, out: &mut SurfaceGeometry) -> u32 {
    let a = out.vertices[va as usize];
    let b = out.vertices[vb as usize];
    let inv = 1.0 - t;
    let pos = [
        inv * a.position[0] + t * b.position[0],
        inv * a.position[1] + t * b.position[1],
        inv * a.position[2] + t * b.position[2],
    ];
    let nx = inv * a.normal[0] + t * b.normal[0];
    let ny = inv * a.normal[1] + t * b.normal[1];
    let nz = inv * a.normal[2] + t * b.normal[2];
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    let normal = if nlen > 1e-6 {
        [nx / nlen, ny / nlen, nz / nlen]
    } else {
        a.normal
    };
    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(SurfaceVertex {
        position: pos,
        normal,
        materials: a.materials,
        weights: a.weights,
    });
    id
}

fn clip_convex_halfplane(
    poly: &FacePoly,
    a: [f32; 2],
    b: [f32; 2],
    keep_left: bool,
    shared_crossing: Option<FacePolyVert>,
    out: &mut SurfaceGeometry,
) -> FacePoly {
    if poly.len < 3 {
        return FacePoly::default();
    }
    let sgn = if keep_left { 1.0_f32 } else { -1.0_f32 };
    let mut res = FacePoly::default();
    for i in 0..poly.len {
        let p = poly.verts[i];
        let q = poly.verts[(i + 1) % poly.len];
        let dp = cross2_uv(a, b, p.uv) * sgn;
        let dq = cross2_uv(a, b, q.uv) * sgn;
        if dp >= -1e-6 {
            res.push(p);
        }
        if (dp > 1e-6 && dq < -1e-6) || (dp < -1e-6 && dq > 1e-6) {
            let t = (dp / (dp - dq)).clamp(0.0, 1.0);
            let uv = [
                p.uv[0] + t * (q.uv[0] - p.uv[0]),
                p.uv[1] + t * (q.uv[1] - p.uv[1]),
            ];
            let vid = if let Some(sc) = shared_crossing
                && (uv[0] - sc.uv[0]).abs() + (uv[1] - sc.uv[1]).abs() <= 1e-4
            {
                sc.vid
            } else {
                push_interpolated_face_vertex(p.vid, q.vid, t, out)
            };
            res.push(FacePolyVert { vid, uv });
        }
    }
    res.close();
    if res.len < 3 {
        FacePoly::default()
    } else {
        res
    }
}

fn convex_intersect_area2(a: &FacePoly, b: &FacePoly) -> f32 {
    if a.len < 3 || b.len < 3 {
        return 0.0;
    }
    let mut rem = *a;
    for i in 0..b.len {
        if rem.len < 3 {
            return 0.0;
        }
        let u = b.verts[i].uv;
        let v = b.verts[(i + 1) % b.len].uv;
        let mut next = FacePoly::default();
        for k in 0..rem.len {
            let p = rem.verts[k];
            let q = rem.verts[(k + 1) % rem.len];
            let dp = cross2_uv(u, v, p.uv);
            let dq = cross2_uv(u, v, q.uv);
            if dp >= -1e-6 {
                next.push(p);
            }
            if (dp > 1e-6 && dq < -1e-6) || (dp < -1e-6 && dq > 1e-6) {
                let t = (dp / (dp - dq)).clamp(0.0, 1.0);
                next.push(FacePolyVert {
                    vid: INVALID_VERTEX,
                    uv: [
                        p.uv[0] + t * (q.uv[0] - p.uv[0]),
                        p.uv[1] + t * (q.uv[1] - p.uv[1]),
                    ],
                });
            }
        }
        next.close();
        rem = if next.len >= 3 {
            next
        } else {
            FacePoly::default()
        };
    }
    rem.area2()
}

fn emit_convex_poly_tris(poly: &FacePoly, reverse_cw: bool, out: &mut SurfaceGeometry) {
    if poly.len < 3 || poly.area2() <= 1e-6 {
        return;
    }
    let v0 = poly.verts[0].vid;
    let p0 = out.vertices[v0 as usize].position;
    for i in 1..(poly.len - 1) {
        let (va, vb) = if reverse_cw {
            (poly.verts[i + 1].vid, poly.verts[i].vid)
        } else {
            (poly.verts[i].vid, poly.verts[i + 1].vid)
        };
        if has_triangle_area(
            p0,
            out.vertices[va as usize].position,
            out.vertices[vb as usize].position,
        ) {
            out.indices.extend_from_slice(&[v0, va, vb]);
        }
    }
}

fn emit_convex_subtract(
    a: &FacePoly,
    b: &FacePoly,
    reverse_cw: bool,
    shared_crossing: Option<FacePolyVert>,
    out: &mut SurfaceGeometry,
) {
    let mut rem = *a;
    for i in 0..b.len {
        if rem.len < 3 {
            break;
        }
        let u = b.verts[i].uv;
        let v = b.verts[(i + 1) % b.len].uv;
        let outside = clip_convex_halfplane(&rem, u, v, false, shared_crossing, out);
        if outside.len >= 3 && outside.area2() > 1e-6 {
            emit_convex_poly_tris(&outside, reverse_cw, out);
        }
        rem = clip_convex_halfplane(&rem, u, v, true, shared_crossing, out);
    }
}

fn seg_interior_intersection(
    a: [f32; 2],
    b: [f32; 2],
    c: [f32; 2],
    d: [f32; 2],
) -> Option<(f32, [f32; 2])> {
    let rx = b[0] - a[0];
    let ry = b[1] - a[1];
    let sx = d[0] - c[0];
    let sy = d[1] - c[1];
    let den = rx * sy - ry * sx;
    if den.abs() < 1e-7 {
        return None;
    }
    let qpx = c[0] - a[0];
    let qpy = c[1] - a[1];
    let t = (qpx * sy - qpy * sx) / den;
    let u = (qpx * ry - qpy * rx) / den;
    if t > 1e-4 && t < 1.0 - 1e-4 && u > 1e-4 && u < 1.0 - 1e-4 {
        Some((t, [a[0] + t * rx, a[1] + t * ry]))
    } else {
        None
    }
}

struct CapResult {
    cap_range: std::ops::Range<usize>,
    /// 当 `R` 与 `D` 存在内部交叉点 `v_x` 时，返回 `D` 上被切分的有向边 `(da, db, v_x)`，
    /// 供同单元过渡三角形生成后同步切分匹配边 `(db -> da)` 以消除 T-junction。
    trans_edge_split: Option<(u32, u32, u32)>,
}

/// 当共享 4 角点因粗细量化临界导致 `cm != fcm` 且 `cm ⊂ fcm`（翻转角点满足 `d_coarse = 128, d_fine = 127`）时，
/// 按 2D 覆盖域差集处理 `D = P(fcm) \ P(cm)` 与常规单元共面覆盖域 `R`：
/// - 无共面重叠时直接补发 `D`（封堵鞍点三角孔如 `mask 60 vs mask 255` 及多角临界缝）；
/// - 存在共面反向重叠（含不同对角线半格/全格重叠如 `REG[85]` vs `(0, 11)`）时，
///   移除 `R` 并仅输出严格互不重叠的 `R \ D`（CW）与 `D \ R`（CCW），若有交叉点则同步切分邻接常规/过渡边。
#[expect(
    clippy::too_many_arguments,
    reason = "量化异号粗面覆盖域差集需要读取粗边缓存、角点回退缓存、常规索引前缀与输出几何"
)]
fn emit_quantization_mismatch_cap(
    cm: u8,
    fcm: u8,
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    slab_m: &[NaturalId],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    coarse_edges: &[u32],
    corner_fallback: &mut Vec<u32>,
    corner_fallback_ready: &mut bool,
    basis: FaceBasis,
    cu: usize,
    cv: usize,
    spec: TransitionSpec,
    grid_offset: f32,
    regular_index_end: &mut usize,
    out: &mut SurfaceGeometry,
) -> CapResult {
    use CapVertex::{Corner as C, Edge as E};

    let empty = CapResult {
        cap_range: 0..0,
        trans_edge_split: None,
    };

    let cap_tokens: (&[CapVertex], usize) = match (cm, fcm) {
        (0, 7) | (8, 15) => (&[C(0), C(1), C(2)], 3),
        (0, 11) | (4, 15) => (&[C(0), C(1), C(3)], 3),
        (0, 13) | (2, 15) => (&[C(0), C(3), C(2)], 3),
        (0, 14) | (1, 15) => (&[C(1), C(3), C(2)], 3),
        (0, 15) => (&[C(0), C(1), C(3), C(2)], 4),
        (1, 11) | (4, 14) => (&[C(1), C(3), E(14)], 3),
        (1, 13) | (2, 14) => (&[C(2), E(12), C(3)], 3),
        (2, 7) | (8, 13) => (&[C(0), E(15), C(2)], 3),
        (4, 7) | (8, 11) => (&[C(0), C(1), E(13)], 3),
        (6, 7) => (&[C(0), E(15), E(13)], 3),
        (6, 14) => (&[C(3), E(14), E(12)], 3),
        (9, 11) => (&[C(1), E(13), E(14)], 3),
        (9, 13) => (&[C(2), E(12), E(15)], 3),
        _ => return empty,
    };

    let mut d_poly = FacePoly::default();
    for &tok in &cap_tokens.0[..cap_tokens.1] {
        let vid = match tok {
            C(c) => {
                let (u, v) = match c {
                    0 => (cu, cv),
                    1 => (cu + 1, cv),
                    2 => (cu, cv + 1),
                    3 => (cu + 1, cv + 1),
                    _ => unreachable!(),
                };
                resolve_corner_fallback_vertex(
                    densities,
                    materials,
                    slab_m,
                    mat_accum,
                    corner_fallback,
                    corner_fallback_ready,
                    basis,
                    u,
                    v,
                    spec,
                    grid_offset,
                    out,
                )
            }
            E(e) => {
                let slot = match e {
                    12 => 2 * (cu + CORNER_GRID_EDGE * cv),
                    13 => 2 * (cu + CORNER_GRID_EDGE * (cv + 1)),
                    14 => 2 * (cu + CORNER_GRID_EDGE * cv) + 1,
                    15 => 2 * (cu + 1 + CORNER_GRID_EDGE * cv) + 1,
                    _ => unreachable!(),
                };
                let vid = coarse_edges[slot];
                if vid == INVALID_VERTEX {
                    return empty;
                }
                vid
            }
        };
        let uv = project_face_uv(out.vertices[vid as usize].position, basis, grid_offset);
        d_poly.push(FacePolyVert { vid, uv });
    }
    d_poly.close();
    if d_poly.len < 3 || d_poly.area2() <= 1e-6 {
        return empty;
    }

    // 收集本单元粗面上的全部 8 个候选点位置（4 角 + 最多 4 条激活粗边），线性扫描常规前缀定位共面 CW 三角形集合 R。
    let corner_positions = [
        face_corner_pos(basis, cu, cv, spec, grid_offset),
        face_corner_pos(basis, cu + 1, cv, spec, grid_offset),
        face_corner_pos(basis, cu, cv + 1, spec, grid_offset),
        face_corner_pos(basis, cu + 1, cv + 1, spec, grid_offset),
    ];
    let mut cand_pos = [[0.0_f32; 3]; 8];
    let mut cand_len = 4_usize;
    cand_pos[..4].copy_from_slice(&corner_positions);
    let edge_slots = [
        2 * (cu + CORNER_GRID_EDGE * cv),
        2 * (cu + CORNER_GRID_EDGE * (cv + 1)),
        2 * (cu + CORNER_GRID_EDGE * cv) + 1,
        2 * (cu + 1 + CORNER_GRID_EDGE * cv) + 1,
    ];
    for slot in edge_slots {
        let vid = coarse_edges[slot];
        if vid != INVALID_VERTEX {
            cand_pos[cand_len] = out.vertices[vid as usize].position;
            cand_len += 1;
        }
    }
    let is_cell_face_pos =
        |p: [f32; 3]| -> bool { cand_pos[..cand_len].iter().any(|&cp| !distinct_pos(p, cp)) };

    let mut reg_hits = [0_usize; 2];
    let mut reg_hit_count = 0_usize;
    let reg_end = *regular_index_end;
    let mut i = 0_usize;
    while i + 2 < reg_end {
        let p0 = out.vertices[out.indices[i] as usize].position;
        let p1 = out.vertices[out.indices[i + 1] as usize].position;
        let p2 = out.vertices[out.indices[i + 2] as usize].position;
        if is_cell_face_pos(p0) && is_cell_face_pos(p1) && is_cell_face_pos(p2) {
            let uv0 = project_face_uv(p0, basis, grid_offset);
            let uv1 = project_face_uv(p1, basis, grid_offset);
            let uv2 = project_face_uv(p2, basis, grid_offset);
            if cross2_uv(uv0, uv1, uv2) < -1e-6 && reg_hit_count < reg_hits.len() {
                reg_hits[reg_hit_count] = i;
                reg_hit_count += 1;
            }
        }
        i += 3;
    }

    if reg_hit_count == 0 {
        let start = out.indices.len();
        emit_convex_poly_tris(&d_poly, false, out);
        let end = out.indices.len();
        return CapResult {
            cap_range: start..end,
            trans_edge_split: None,
        };
    }

    // 构造常规共面凸多边形 R（转为 CCW 便于统一做 2D 凸集布尔差）。
    let mut r_poly = FacePoly::default();
    if reg_hit_count == 1 {
        let base = reg_hits[0];
        let v0 = out.indices[base];
        let v1 = out.indices[base + 1];
        let v2 = out.indices[base + 2];
        for vid in [v0, v2, v1] {
            let uv = project_face_uv(out.vertices[vid as usize].position, basis, grid_offset);
            r_poly.push(FacePolyVert { vid, uv });
        }
    } else {
        // 2 片 CW 共面常规三角覆盖整个粗格正方形 [C0, C1, C3, C2]
        let tri_verts = [
            out.indices[reg_hits[0]],
            out.indices[reg_hits[0] + 1],
            out.indices[reg_hits[0] + 2],
            out.indices[reg_hits[1]],
            out.indices[reg_hits[1] + 1],
            out.indices[reg_hits[1] + 2],
        ];
        let mut corner_vids = [INVALID_VERTEX; 4];
        for (ci, &cpos) in corner_positions.iter().enumerate() {
            for &vid in &tri_verts {
                if !distinct_pos(out.vertices[vid as usize].position, cpos) {
                    corner_vids[ci] = vid;
                    break;
                }
            }
        }
        if corner_vids.iter().all(|&v| v != INVALID_VERTEX) {
            for ci in [0_usize, 1, 3, 2] {
                let vid = corner_vids[ci];
                let uv = project_face_uv(out.vertices[vid as usize].position, basis, grid_offset);
                r_poly.push(FacePolyVert { vid, uv });
            }
        }
    }
    r_poly.close();

    if r_poly.len < 3 || convex_intersect_area2(&r_poly, &d_poly) <= 1e-6 {
        let start = out.indices.len();
        emit_convex_poly_tris(&d_poly, false, out);
        let end = out.indices.len();
        return CapResult {
            cap_range: start..end,
            trans_edge_split: None,
        };
    }

    // 存在真重叠：若 R 与 D 的内边相交，预先构造唯一共享交点 v_x，供 R\D、D\R 及邻接边同步切分。
    let mut crossing_info: Option<(
        FacePolyVert,
        FacePolyVert,
        FacePolyVert,
        FacePolyVert,
        FacePolyVert,
    )> = None;
    'outer: for ri in 0..r_poly.len {
        let ra = r_poly.verts[ri];
        let rb = r_poly.verts[(ri + 1) % r_poly.len];
        for di in 0..d_poly.len {
            let da = d_poly.verts[di];
            let db = d_poly.verts[(di + 1) % d_poly.len];
            if let Some((t_r, x_uv)) = seg_interior_intersection(ra.uv, rb.uv, da.uv, db.uv) {
                let vx_id = push_interpolated_face_vertex(ra.vid, rb.vid, t_r, out);
                let vx = FacePolyVert {
                    vid: vx_id,
                    uv: x_uv,
                };
                crossing_info = Some((ra, rb, da, db, vx));
                break 'outer;
            }
        }
    }

    // 倒序删除被重叠的常规共面三角形（交换删除保持 regular_index_end 前缀紧凑）。
    for idx in (0..reg_hit_count).rev() {
        remove_regular_triangle_at(reg_hits[idx], regular_index_end, out);
    }

    let (shared_x, trans_edge_split) = if let Some((ra, rb, da, db, vx)) = crossing_info {
        // r_poly 为 CCW (ra->rb)，原 CW 常规共面为 (rb->ra)，故常规内部邻接边为 (ra->rb)；
        // split_coarse_edge_in_range(va, vb, ...) 匹配 (vb->va)，传 (rb, ra) 切分常规边 (ra->rb)。
        let _ = split_coarse_edge_in_range(rb.vid, ra.vid, vx.vid, 0..*regular_index_end, out);
        (Some(vx), Some((da.vid, db.vid, vx.vid)))
    } else {
        (None, None)
    };

    let start = out.indices.len();
    // 仅输出严格互不重叠的覆盖差域：R \ D 保持 CW（-w 法向），D \ R 保持 CCW（+w 法向）。
    emit_convex_subtract(&r_poly, &d_poly, true, shared_x, out);
    emit_convex_subtract(&d_poly, &r_poly, false, shared_x, out);
    let end = out.indices.len();
    CapResult {
        cap_range: start..end,
        trans_edge_split,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "过渡面生成需要邻域密度/材质、工作缓冲、内缩配置与常规单元索引边界以支持临界角点与双侧捏合重剖分"
)]
fn emit_transition_face(
    densities: &[u8; FIELD_VOLUME],
    materials: &[NaturalId; FIELD_VOLUME],
    mc: &mut McScratch,
    face: TransitionFace,
    spec: TransitionSpec,
    grid_offset: f32,
    mut bisect: Option<&mut BisectContext<'_>>,
    regular_index_end: &mut usize,
    out: &mut SurfaceGeometry,
) {
    let fi = face.index();
    if mc.slab_densities[fi].len() != TRANSITION_SLAB_LEN {
        return;
    }
    let basis = FaceBasis::for_face(face);
    let slab_d = mc.slab_densities[fi].as_slice();
    let slab_m = mc.slab_materials[fi].as_slice();
    let coarse_edges = mc.coarse_face_edges[fi].as_slice();
    let corner_fallback = &mut mc.corner_fallback;
    let mat_accum = &mut mc.mat_accum;

    // 滚动行缓冲复用高分辨率 65×65 网格边顶点：每行 65 个角点各有 (u边, v边) 2 个槽位，共 3 行覆盖 2×2 细单元。
    const ROW_STRIDE: usize = (2 * CHUNK_EDGE_USIZE + 1) * 2;
    let mut fine_rows = [[INVALID_VERTEX; ROW_STRIDE]; 3];
    let mut corner_fallback_ready = false;

    let origin_fidx = field_idx(
        basis.origin[0] as usize + HALO,
        basis.origin[1] as usize + HALO,
        basis.origin[2] as usize + HALO,
    ) as isize;
    let u_stride = basis.u_dir[0] as isize
        + basis.u_dir[1] as isize * FIELD_EDGE as isize
        + basis.u_dir[2] as isize * FIELD_EDGE2 as isize;
    let v_stride = basis.v_dir[0] as isize
        + basis.v_dir[1] as isize * FIELD_EDGE as isize
        + basis.v_dir[2] as isize * FIELD_EDGE2 as isize;

    let sample_at =
        |fu: usize, fv: usize| -> u8 { slab_d[transition_slab_index(fu + 2, fv + 2, 1)] };

    for cv in 0..CHUNK_EDGE_USIZE {
        fine_rows[1].fill(INVALID_VERTEX);
        fine_rows[2].fill(INVALID_VERTEX);
        let fv_base = 2 * cv;
        let row_fidx = origin_fidx + cv as isize * v_stride;

        for cu in 0..CHUNK_EDGE_USIZE {
            let fu_base = 2 * cu;
            let s = [
                sample_at(fu_base, fv_base),
                sample_at(fu_base + 1, fv_base),
                sample_at(fu_base + 2, fv_base),
                sample_at(fu_base, fv_base + 1),
                sample_at(fu_base + 1, fv_base + 1),
                sample_at(fu_base + 2, fv_base + 1),
                sample_at(fu_base, fv_base + 2),
                sample_at(fu_base + 1, fv_base + 2),
                sample_at(fu_base + 2, fv_base + 2),
            ];

            let mut case_mask = 0_usize;
            for (i, &d) in s.iter().enumerate() {
                if d < NaturalSample::SURFACE {
                    case_mask |= 1_usize << i;
                }
            }
            if case_mask == 0 {
                continue;
            }

            let c0_fidx = row_fidx + cu as isize * u_stride;
            let dc0 = densities[c0_fidx as usize];
            let dc1 = densities[(c0_fidx + u_stride) as usize];
            let dc2 = densities[(c0_fidx + v_stride) as usize];
            let dc3 = densities[(c0_fidx + u_stride + v_stride) as usize];
            let cm = ((dc0 < NaturalSample::SURFACE) as u8)
                | (((dc1 < NaturalSample::SURFACE) as u8) << 1)
                | (((dc2 < NaturalSample::SURFACE) as u8) << 2)
                | (((dc3 < NaturalSample::SURFACE) as u8) << 3);
            let fcm = (((case_mask) & 1) as u8)
                | ((((case_mask >> 2) & 1) as u8) << 1)
                | ((((case_mask >> 6) & 1) as u8) << 2)
                | ((((case_mask >> 8) & 1) as u8) << 3);

            if case_mask == 511 {
                if cm != 15 {
                    let _ = emit_quantization_mismatch_cap(
                        cm,
                        fcm,
                        densities,
                        materials,
                        slab_m,
                        mat_accum,
                        coarse_edges,
                        corner_fallback,
                        &mut corner_fallback_ready,
                        basis,
                        cu,
                        cv,
                        spec,
                        grid_offset,
                        regular_index_end,
                        out,
                    );
                }
                continue;
            }

            let tri_edges = trans_cell_tris(case_mask);
            let tri_count = tri_edges.len() / 3;
            if tri_count == 0 {
                continue;
            }

            let cap = if cm != fcm && (cm & !fcm) == 0 {
                emit_quantization_mismatch_cap(
                    cm,
                    fcm,
                    densities,
                    materials,
                    slab_m,
                    mat_accum,
                    coarse_edges,
                    corner_fallback,
                    &mut corner_fallback_ready,
                    basis,
                    cu,
                    cv,
                    spec,
                    grid_offset,
                    regular_index_end,
                    out,
                )
            } else {
                CapResult {
                    cap_range: 0..0,
                    trans_edge_split: None,
                }
            };

            let mut edge_verts = [INVALID_VERTEX; 16];
            for &edge_idx in tri_edges {
                let ei = usize::from(edge_idx);
                if edge_verts[ei] != INVALID_VERTEX {
                    continue;
                }
                let vid = if ei >= 12 {
                    // 复用常规单元内缩面上的粗边顶点；若遇量化临界异号（d_coarse=128 vs d_fine=127），
                    // 回退至该共享粗角点精确位置而不篡改粗块密度。
                    let slot = match ei {
                        12 => 2 * (cu + CORNER_GRID_EDGE * cv),
                        13 => 2 * (cu + CORNER_GRID_EDGE * (cv + 1)),
                        14 => 2 * (cu + CORNER_GRID_EDGE * cv) + 1,
                        15 => 2 * (cu + 1 + CORNER_GRID_EDGE * cv) + 1,
                        _ => unreachable!(),
                    };
                    let cached = coarse_edges[slot];
                    if cached != INVALID_VERTEX {
                        cached
                    } else {
                        resolve_missing_coarse_edge_vertex(
                            densities,
                            materials,
                            slab_m,
                            mat_accum,
                            corner_fallback,
                            &mut corner_fallback_ready,
                            basis,
                            cu,
                            cv,
                            ei,
                            &s,
                            spec,
                            grid_offset,
                            out,
                        )
                    }
                } else {
                    let (ca, cb) = TRANS_EDGES[ei];
                    let au_off = usize::from(ca % 3);
                    let av_off = usize::from(ca / 3);
                    let bv_off = usize::from(cb / 3);
                    let axis_v = usize::from(bv_off > av_off); // 0 => U 边, 1 => V 边
                    let slot_idx = 2 * (fu_base + au_off) + axis_v;
                    let cached = fine_rows[av_off][slot_idx];
                    if cached != INVALID_VERTEX {
                        cached
                    } else {
                        let id = create_transition_fine_vertex(
                            slab_d,
                            slab_m,
                            mat_accum,
                            basis,
                            fu_base + au_off,
                            fv_base + av_off,
                            axis_v,
                            s[usize::from(ca)],
                            s[usize::from(cb)],
                            grid_offset,
                            bisect.as_deref_mut(),
                            out,
                        );
                        fine_rows[av_off][slot_idx] = id;
                        id
                    }
                };
                edge_verts[ei] = vid;
            }

            let w_depth_pos = |p: [f32; 3]| -> f32 {
                let rx = p[0] - (basis.origin[0] as f32 + grid_offset);
                let ry = p[1] - (basis.origin[1] as f32 + grid_offset);
                let rz = p[2] - (basis.origin[2] as f32 + grid_offset);
                (rx * basis.w_dir[0] as f32
                    + ry * basis.w_dir[1] as f32
                    + rz * basis.w_dir[2] as f32)
                    .abs()
            };

            let mut needs_pinch_retri = false;
            for ti in 0..tri_count {
                let e0 = tri_edges[ti * 3];
                let e1 = tri_edges[ti * 3 + 1];
                let e2 = tri_edges[ti * 3 + 2];
                let v0 = edge_verts[usize::from(e0)];
                let v1 = edge_verts[usize::from(e1)];
                let v2 = edge_verts[usize::from(e2)];
                let p0 = out.vertices[v0 as usize].position;
                let p1 = out.vertices[v1 as usize].position;
                let p2 = out.vertices[v2 as usize].position;
                let tri_has_coarse_edge = e0 >= 12 || e1 >= 12 || e2 >= 12;
                let all_on_w0 =
                    w_depth_pos(p0) <= 1e-4 && w_depth_pos(p1) <= 1e-4 && w_depth_pos(p2) <= 1e-4;
                // 仅当包含粗边（e >= 12）的三角形被双侧捏合压平至 w=0 平面，
                // 或三顶点互异但退化为零面积时触发重剖分；纯细面单元（无粗边）保留表项自带无重叠剖分或按 2D 耳切处理。
                if tri_has_coarse_edge
                    && all_on_w0
                    && distinct_pos(p0, p1)
                    && distinct_pos(p1, p2)
                    && distinct_pos(p2, p0)
                {
                    needs_pinch_retri = true;
                    break;
                }
                if !has_triangle_area(p0, p1, p2)
                    && distinct_pos(p0, p1)
                    && distinct_pos(p1, p2)
                    && distinct_pos(p2, p0)
                {
                    needs_pinch_retri = true;
                    break;
                }
            }

            let trans_start = out.indices.len();
            if !needs_pinch_retri {
                let mut fine_only_tris = [[0_u32; 3]; 12];
                let mut fine_only_len = 0_usize;
                for ti in 0..tri_count {
                    let e0 = tri_edges[ti * 3];
                    let e1 = tri_edges[ti * 3 + 1];
                    let e2 = tri_edges[ti * 3 + 2];
                    let v0 = edge_verts[usize::from(e0)];
                    let v1 = edge_verts[usize::from(e1)];
                    let v2 = edge_verts[usize::from(e2)];
                    if e0 < 12 && e1 < 12 && e2 < 12 {
                        if fine_only_len < fine_only_tris.len() {
                            fine_only_tris[fine_only_len] = [v0, v1, v2];
                            fine_only_len += 1;
                        }
                        continue;
                    }
                    let p0 = out.vertices[v0 as usize].position;
                    let p1 = out.vertices[v1 as usize].position;
                    let p2 = out.vertices[v2 as usize].position;
                    if has_triangle_area(p0, p1, p2) {
                        out.indices.extend_from_slice(&[v0, v1, v2]);
                    }
                }
                if fine_only_len > 0 {
                    emit_lifted_fine_only_tris(
                        &fine_only_tris[..fine_only_len],
                        face,
                        basis,
                        spec.faces,
                        grid_offset,
                        out,
                    );
                }
            } else {
                emit_pinched_transition_cell(
                    tri_edges,
                    &edge_verts,
                    face,
                    basis,
                    spec.faces,
                    grid_offset,
                    *regular_index_end,
                    cap.cap_range,
                    out,
                );
            }
            if let Some((da, db, vx)) = cap.trans_edge_split {
                let trans_end = out.indices.len();
                let _ = split_coarse_edge_in_range(da, db, vx, trans_start..trans_end, out);
            }
        }

        fine_rows[0] = fine_rows[2];
    }
}

#[inline]
fn distinct_pos(a: [f32; 3], b: [f32; 3]) -> bool {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz > 1e-10
}

/// 在指定索引范围内查找反向有向粗边 `(vb -> va)` 并用抬升中点 `v_mid` 一分为二。
fn split_coarse_edge_in_range(
    va: u32,
    vb: u32,
    v_mid: u32,
    range: std::ops::Range<usize>,
    out: &mut SurfaceGeometry,
) -> bool {
    let pa = out.vertices[va as usize].position;
    let pb = out.vertices[vb as usize].position;
    let same_v = |id: u32, target_id: u32, target_pos: [f32; 3]| -> bool {
        id == target_id || !distinct_pos(out.vertices[id as usize].position, target_pos)
    };
    let mut split_any = false;
    let mut i = range.start;
    while i + 2 < range.end {
        let t0 = out.indices[i];
        let t1 = out.indices[i + 1];
        let t2 = out.indices[i + 2];
        let matched = if same_v(t0, vb, pb) && same_v(t1, va, pa) {
            Some((t2, t0, t1))
        } else if same_v(t1, vb, pb) && same_v(t2, va, pa) {
            Some((t0, t1, t2))
        } else if same_v(t2, vb, pb) && same_v(t0, va, pa) {
            Some((t1, t2, t0))
        } else {
            None
        };
        if let Some((other, e_start, e_end)) = matched {
            // 原 (other, e_start, e_end) -> (other, e_start, v_mid) + (other, v_mid, e_end)
            out.indices[i] = other;
            out.indices[i + 1] = e_start;
            out.indices[i + 2] = v_mid;
            out.indices.extend_from_slice(&[other, v_mid, e_end]);
            split_any = true;
        }
        i += 3;
    }
    split_any
}

/// 在常规单元三角形（及同单元刚补发的量化封口）中查找反向有向粗边 `(vb -> va)` 并用抬升中点 `v_mid` 一分为二，
/// 保持本块内部常规/过渡接缝严格水密且完全不触碰邻块外边界。
fn split_regular_coarse_edge(
    va: u32,
    vb: u32,
    v_mid: u32,
    regular_index_end: usize,
    cap_range: std::ops::Range<usize>,
    out: &mut SurfaceGeometry,
) -> bool {
    let mut split_any = split_coarse_edge_in_range(va, vb, v_mid, 0..regular_index_end, out);
    if !cap_range.is_empty() {
        split_any |= split_coarse_edge_in_range(va, vb, v_mid, cap_range, out);
    }
    split_any
}

#[inline]
fn cross2_uv(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn point_in_or_on_tri_2d(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2], sign: f32) -> bool {
    let eps = -1e-6_f32;
    cross2_uv(a, b, p) * sign >= eps
        && cross2_uv(b, c, p) * sign >= eps
        && cross2_uv(c, a, p) * sign >= eps
}

/// 计算粗块局部坐标点 `p` 到所有**垂直于当前面 `face` 且已激活**的相邻过渡面的最小垂直距离。
/// 将任意纯细面盖帽的抬升高度钳制在 `<= 0.5 * d_perp`（重心）与 `<= 0.35 * d_perp`（内部边中点），
/// 即可保证相邻 2 面共享棱或 3 面共享角处的各面抬升三角严格落入互不相交的开楔形域 `w_f <= 0.5 * w_{f'}`，
/// 从数学上杜绝跨激活过渡面的 3D 非共面自交。
#[inline]
fn min_perp_active_face_dist(
    p: [f32; 3],
    face: TransitionFace,
    active_faces: u8,
    grid_offset: f32,
) -> f32 {
    let lx = p[0] - grid_offset;
    let ly = p[1] - grid_offset;
    let lz = p[2] - grid_offset;
    let edge = CHUNK_EDGE_USIZE as f32;
    let face_axis = face.index() / 2;
    let mut min_d = f32::INFINITY;
    if face_axis != 0 {
        if (active_faces & TransitionFace::NegX.bit()) != 0 {
            min_d = min_d.min(lx.max(0.0));
        }
        if (active_faces & TransitionFace::PosX.bit()) != 0 {
            min_d = min_d.min((edge - lx).max(0.0));
        }
    }
    if face_axis != 1 {
        if (active_faces & TransitionFace::NegY.bit()) != 0 {
            min_d = min_d.min(ly.max(0.0));
        }
        if (active_faces & TransitionFace::PosY.bit()) != 0 {
            min_d = min_d.min((edge - ly).max(0.0));
        }
    }
    if face_axis != 2 {
        if (active_faces & TransitionFace::NegZ.bit()) != 0 {
            min_d = min_d.min(lz.max(0.0));
        }
        if (active_faces & TransitionFace::PosZ.bit()) != 0 {
            min_d = min_d.min((edge - lz).max(0.0));
        }
    }
    min_d
}

/// 对纯细面无粗边三角形集合（`e0, e1, e2 < 12`）执行受垂直激活面距离约束的连续高度抬升
/// （重心 `min(0.08 * inset, 0.5 * d_perp)`，共享内部边中点 `min(0.05 * inset, 0.35 * d_perp)`），
/// 严格保留全部 `w = 0` 外轮廓边（`0` 开放边）的同时，杜绝贴合 `w = 0` 的跨网格共面重叠与多面棱角 3D 自交。
fn emit_lifted_fine_only_tris(
    raw_tris: &[[u32; 3]],
    face: TransitionFace,
    basis: FaceBasis,
    active_faces: u8,
    grid_offset: f32,
    out: &mut SurfaceGeometry,
) {
    let mut canon_ids = [INVALID_VERTEX; 16];
    let mut canon_len = 0_usize;
    let mut canonicalize = |vid: u32, out: &SurfaceGeometry| -> u32 {
        let p = out.vertices[vid as usize].position;
        for &existing in &canon_ids[..canon_len] {
            if !distinct_pos(out.vertices[existing as usize].position, p) {
                return existing;
            }
        }
        if canon_len < canon_ids.len() {
            canon_ids[canon_len] = vid;
            canon_len += 1;
        }
        vid
    };

    let mut tris = [[0_u32; 3]; 16];
    let mut tri_len = 0_usize;
    for &[r0, r1, r2] in raw_tris {
        let v0 = canonicalize(r0, out);
        let v1 = canonicalize(r1, out);
        let v2 = canonicalize(r2, out);
        if v0 == v1 || v1 == v2 || v2 == v0 {
            continue;
        }
        let p0 = out.vertices[v0 as usize].position;
        let p1 = out.vertices[v1 as usize].position;
        let p2 = out.vertices[v2 as usize].position;
        if has_triangle_area(p0, p1, p2) && tri_len < tris.len() {
            tris[tri_len] = [v0, v1, v2];
            tri_len += 1;
        }
    }
    if tri_len == 0 {
        return;
    }

    // 找出所有被两片非退化三角形反向共享的内部边 (u, v)，统一生成受垂直面距离约束的抬升中点顶点。
    let mut internal_mids = [(0_u32, 0_u32, INVALID_VERTEX); 24];
    let mut internal_len = 0_usize;
    let max_lift_edge = 0.05 * TRANSITION_INSET;
    for i in 0..tri_len {
        let t = tris[i];
        for k in 0..3 {
            let a = t[k];
            let b = t[(k + 1) % 3];
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            if internal_mids[..internal_len]
                .iter()
                .any(|&(u, v, _)| u == lo && v == hi)
            {
                continue;
            }
            let has_twin = tris[..tri_len].iter().any(|&other| {
                (other[0] == b && other[1] == a)
                    || (other[1] == b && other[2] == a)
                    || (other[2] == b && other[0] == a)
            });
            if has_twin && internal_len < internal_mids.len() {
                let va = out.vertices[lo as usize];
                let vb = out.vertices[hi as usize];
                let base_mid = [
                    0.5 * (va.position[0] + vb.position[0]),
                    0.5 * (va.position[1] + vb.position[1]),
                    0.5 * (va.position[2] + vb.position[2]),
                ];
                let d_perp = min_perp_active_face_dist(base_mid, face, active_faces, grid_offset);
                let lift_edge = max_lift_edge.min(0.35 * d_perp);
                let pos = [
                    base_mid[0] + lift_edge * basis.w_dir[0] as f32,
                    base_mid[1] + lift_edge * basis.w_dir[1] as f32,
                    base_mid[2] + lift_edge * basis.w_dir[2] as f32,
                ];
                let nx = va.normal[0] + vb.normal[0];
                let ny = va.normal[1] + vb.normal[1];
                let nz = va.normal[2] + vb.normal[2];
                let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
                let normal = if nlen > 1e-6 {
                    [nx / nlen, ny / nlen, nz / nlen]
                } else {
                    va.normal
                };
                let mid_id =
                    u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
                out.vertices.push(SurfaceVertex {
                    position: pos,
                    normal,
                    materials: va.materials,
                    weights: va.weights,
                });
                internal_mids[internal_len] = (lo, hi, mid_id);
                internal_len += 1;
            }
        }
    }

    let max_lift_center = 0.08 * TRANSITION_INSET;
    for &[v0, v1, v2] in &tris[..tri_len] {
        let a = out.vertices[v0 as usize];
        let b = out.vertices[v1 as usize];
        let c = out.vertices[v2 as usize];
        let base_c = [
            (a.position[0] + b.position[0] + c.position[0]) / 3.0,
            (a.position[1] + b.position[1] + c.position[1]) / 3.0,
            (a.position[2] + b.position[2] + c.position[2]) / 3.0,
        ];
        let d_perp = min_perp_active_face_dist(base_c, face, active_faces, grid_offset);
        let lift_center = max_lift_center.min(0.5 * d_perp);
        let pos = [
            base_c[0] + lift_center * basis.w_dir[0] as f32,
            base_c[1] + lift_center * basis.w_dir[1] as f32,
            base_c[2] + lift_center * basis.w_dir[2] as f32,
        ];
        let nx = a.normal[0] + b.normal[0] + c.normal[0];
        let ny = a.normal[1] + b.normal[1] + c.normal[1];
        let nz = a.normal[2] + b.normal[2] + c.normal[2];
        let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
        let normal = if nlen > 1e-6 {
            [nx / nlen, ny / nlen, nz / nlen]
        } else {
            a.normal
        };
        let v_c = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
        out.vertices.push(SurfaceVertex {
            position: pos,
            normal,
            materials: a.materials,
            weights: a.weights,
        });
        let edges = [(v0, v1), (v1, v2), (v2, v0)];
        for (eu, ev) in edges {
            let (lo, hi) = if eu < ev { (eu, ev) } else { (ev, eu) };
            if let Some(&(_, _, v_m)) = internal_mids[..internal_len]
                .iter()
                .find(|&&(u, v, _)| u == lo && v == hi)
            {
                out.indices.extend_from_slice(&[v_c, eu, v_m, v_c, v_m, ev]);
            } else {
                out.indices.extend_from_slice(&[v_c, eu, ev]);
            }
        }
    }
}

/// 对完全位于 `w = 0` 交界面内的无粗边 2D 简单多边形环执行严格定向耳切并同步抬升脱离 `w = 0` 平面：
/// 保留所有共线中间点（防止 T-junction 长弦跨点）且保证每片三角形与多边形有向面积同号（防止非凸环反向折叠）。
fn ear_clip_2d_on_face(
    cyc: &[u32],
    face: TransitionFace,
    basis: FaceBasis,
    active_faces: u8,
    grid_offset: f32,
    out: &mut SurfaceGeometry,
) {
    let mut rem = [0_u32; 16];
    let mut uv = [[0.0_f32; 2]; 16];
    let mut m = 0_usize;
    for &vid in cyc {
        let p = out.vertices[vid as usize].position;
        if m > 0 && !distinct_pos(out.vertices[rem[m - 1] as usize].position, p) {
            continue;
        }
        let rx = p[0] - (basis.origin[0] as f32 + grid_offset);
        let ry = p[1] - (basis.origin[1] as f32 + grid_offset);
        let rz = p[2] - (basis.origin[2] as f32 + grid_offset);
        rem[m] = vid;
        uv[m] = [
            rx * basis.u_dir[0] as f32 + ry * basis.u_dir[1] as f32 + rz * basis.u_dir[2] as f32,
            rx * basis.v_dir[0] as f32 + ry * basis.v_dir[1] as f32 + rz * basis.v_dir[2] as f32,
        ];
        m += 1;
    }
    while m > 1
        && !distinct_pos(
            out.vertices[rem[0] as usize].position,
            out.vertices[rem[m - 1] as usize].position,
        )
    {
        m -= 1;
    }
    if m < 3 {
        return;
    }

    let mut area2 = 0.0_f32;
    for i in 0..m {
        let a = uv[i];
        let b = uv[(i + 1) % m];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    if area2.abs() <= 1e-8 {
        return;
    }
    let sign = if area2 > 0.0 { 1.0_f32 } else { -1.0_f32 };

    let mut clipped_tris = [[0_u32; 3]; 16];
    let mut clipped_len = 0_usize;
    while m > 3 {
        let mut clipped_idx: Option<usize> = None;
        for i in 0..m {
            let prev = (i + m - 1) % m;
            let next = (i + 1) % m;
            let pa = uv[prev];
            let pb = uv[i];
            let pc = uv[next];
            if cross2_uv(pa, pb, pc) * sign <= 1e-7 {
                continue;
            }
            let mut blocked = false;
            for (j, &pj) in uv.iter().enumerate().take(m) {
                if j == prev || j == i || j == next {
                    continue;
                }
                if point_in_or_on_tri_2d(pj, pa, pb, pc, sign) {
                    blocked = true;
                    break;
                }
            }
            if !blocked {
                let va = rem[prev];
                let vb = rem[i];
                let vc = rem[next];
                if has_triangle_area(
                    out.vertices[va as usize].position,
                    out.vertices[vb as usize].position,
                    out.vertices[vc as usize].position,
                ) && clipped_len < clipped_tris.len()
                {
                    clipped_tris[clipped_len] = [va, vb, vc];
                    clipped_len += 1;
                }
                clipped_idx = Some(i);
                break;
            }
        }
        if let Some(i) = clipped_idx {
            for k in i..(m - 1) {
                rem[k] = rem[k + 1];
                uv[k] = uv[k + 1];
            }
            m -= 1;
        } else {
            break;
        }
    }

    if m == 3 && cross2_uv(uv[0], uv[1], uv[2]) * sign > 1e-7 {
        let va = rem[0];
        let vb = rem[1];
        let vc = rem[2];
        if has_triangle_area(
            out.vertices[va as usize].position,
            out.vertices[vb as usize].position,
            out.vertices[vc as usize].position,
        ) && clipped_len < clipped_tris.len()
        {
            clipped_tris[clipped_len] = [va, vb, vc];
            clipped_len += 1;
        }
    }

    if clipped_len > 0 {
        emit_lifted_fine_only_tris(
            &clipped_tris[..clipped_len],
            face,
            basis,
            active_faces,
            grid_offset,
            out,
        );
    }
}

/// 当过渡块外棱边由于相邻无过渡粗块约束而被捏合到 `w = 0` 时：
/// - 单侧捏合（轮廓环仍存在 `w > 0` 顶点）：从离交界面最远的顶点扇形重剖分，消除共线零面积三角；
/// - 双侧捏合（含粗边的轮廓环全部塌缩到 `w = 0` 平面，如角格 `mask = 1` 的交叉领结四边形）：
///   将本块独有的内部粗边 `(c_a -> c_b)` 中点沿 `basis.w_dir` 抬升至 `min(0.25 * inset, 0.5 * d_perp)`（块内 `w > 0`），
///   同步一分为二对应常规单元三角形，并以该抬升枢纽扇形剖分简单折线，彻底消除反向重叠与自交；
/// - 无粗边的独立细面环（如混合掩码中的独立细面岛）：按 2D 定向耳切剖分并同步抬升脱离 `w = 0`。
#[expect(
    clippy::too_many_arguments,
    reason = "捏合重剖分需要面标识、垂直面掩码、常规前缀与封口索引范围以保证无自交与水密"
)]
fn emit_pinched_transition_cell(
    tri_edges: &[u8],
    edge_verts: &[u32; 16],
    face: TransitionFace,
    basis: FaceBasis,
    active_faces: u8,
    grid_offset: f32,
    regular_index_end: usize,
    cap_range: std::ops::Range<usize>,
    out: &mut SurfaceGeometry,
) {
    // 1. 提取该单元所有三角形的净有向边界边 (eu, ev)（内部对角线互相抵消）。
    let mut next_edge = [u8::MAX; 16];
    let mut edge_pairs: [(u8, u8); 27] = [(0, 0); 27];
    let mut pair_count = 0_usize;

    for tri in tri_edges.chunks_exact(3) {
        for k in 0..3 {
            let u = tri[k];
            let v = tri[(k + 1) % 3];
            if let Some(pos) = edge_pairs[..pair_count]
                .iter()
                .position(|&(pu, pv)| pu == v && pv == u)
            {
                pair_count -= 1;
                edge_pairs[pos] = edge_pairs[pair_count];
            } else {
                edge_pairs[pair_count] = (u, v);
                pair_count += 1;
            }
        }
    }
    for &(u, v) in &edge_pairs[..pair_count] {
        next_edge[usize::from(u)] = v;
    }

    let w_depth = |p: [f32; 3]| -> f32 {
        let rx = p[0] - (basis.origin[0] as f32 + grid_offset);
        let ry = p[1] - (basis.origin[1] as f32 + grid_offset);
        let rz = p[2] - (basis.origin[2] as f32 + grid_offset);
        (rx * basis.w_dir[0] as f32 + ry * basis.w_dir[1] as f32 + rz * basis.w_dir[2] as f32).abs()
    };

    let mut visited = [false; 16];
    for start in 0..16_u8 {
        if next_edge[usize::from(start)] == u8::MAX || visited[usize::from(start)] {
            continue;
        }
        let mut cyc_edges = [0_u8; 16];
        let mut cyc = [0_u32; 16];
        let mut len = 0_usize;
        let mut cur = start;
        while !visited[usize::from(cur)] && cur != u8::MAX {
            visited[usize::from(cur)] = true;
            cyc_edges[len] = cur;
            cyc[len] = edge_verts[usize::from(cur)];
            len += 1;
            cur = next_edge[usize::from(cur)];
        }
        if len < 3 {
            continue;
        }
        // 选择离 w=0 交界面最远的顶点作为扇形枢纽
        let mut piv_idx = 0_usize;
        let mut best_w = -1.0_f32;
        for (i, &vid) in cyc[..len].iter().enumerate() {
            let w = w_depth(out.vertices[vid as usize].position);
            if w > best_w {
                best_w = w;
                piv_idx = i;
            }
        }

        if best_w <= 1e-4 {
            // 双侧捏合导致整个环塌缩在 w=0 平面：查找本块内部粗边 (e_a >= 12, e_b >= 12) 并抬升中点枢纽。
            let mut coarse_seg: Option<usize> = None;
            for i in 0..len {
                let next_i = (i + 1) % len;
                if cyc_edges[i] >= 12
                    && cyc_edges[next_i] >= 12
                    && distinct_pos(
                        out.vertices[cyc[i] as usize].position,
                        out.vertices[cyc[next_i] as usize].position,
                    )
                {
                    coarse_seg = Some(i);
                    break;
                }
            }
            if let Some(seg_i) = coarse_seg {
                let seg_next = (seg_i + 1) % len;
                let va = cyc[seg_i];
                let vb = cyc[seg_next];
                let vtx_a = out.vertices[va as usize];
                let vtx_b = out.vertices[vb as usize];
                let base_mid = [
                    0.5 * (vtx_a.position[0] + vtx_b.position[0]),
                    0.5 * (vtx_a.position[1] + vtx_b.position[1]),
                    0.5 * (vtx_a.position[2] + vtx_b.position[2]),
                ];
                let d_perp = min_perp_active_face_dist(base_mid, face, active_faces, grid_offset);
                let lift = (0.25 * TRANSITION_INSET).min(0.5 * d_perp);
                let mid_pos = [
                    base_mid[0] + lift * basis.w_dir[0] as f32,
                    base_mid[1] + lift * basis.w_dir[1] as f32,
                    base_mid[2] + lift * basis.w_dir[2] as f32,
                ];
                let nx = vtx_a.normal[0] + vtx_b.normal[0];
                let ny = vtx_a.normal[1] + vtx_b.normal[1];
                let nz = vtx_a.normal[2] + vtx_b.normal[2];
                let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
                let mid_normal = if nlen > 1e-6 {
                    [nx / nlen, ny / nlen, nz / nlen]
                } else {
                    vtx_a.normal
                };
                let v_mid =
                    u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
                out.vertices.push(SurfaceVertex {
                    position: mid_pos,
                    normal: mid_normal,
                    materials: vtx_a.materials,
                    weights: vtx_a.weights,
                });
                let _ = split_regular_coarse_edge(
                    va,
                    vb,
                    v_mid,
                    regular_index_end,
                    cap_range.clone(),
                    out,
                );
                // 环中 (va -> vb) 替换为 (va -> v_mid -> vb)，以 v_mid 为锥顶连接剩余非自交折线：
                for step in 1..len {
                    let c0 = cyc[(seg_i + step) % len];
                    let c1 = cyc[(seg_i + step + 1) % len];
                    let p0 = out.vertices[c0 as usize].position;
                    let p1 = out.vertices[c1 as usize].position;
                    if has_triangle_area(mid_pos, p0, p1) {
                        out.indices.extend_from_slice(&[v_mid, c0, c1]);
                    }
                }
                continue;
            }
            // 无粗边的纯细面 2D 多边形环：严禁盲目顶点扇剖，改用保留共线点且保证同号面积的 2D 耳切并受垂直面距离约束抬升。
            ear_clip_2d_on_face(&cyc[..len], face, basis, active_faces, grid_offset, out);
            continue;
        }

        let v_piv = cyc[piv_idx];
        let p_piv = out.vertices[v_piv as usize].position;
        for i in 1..(len - 1) {
            let va = cyc[(piv_idx + i) % len];
            let vb = cyc[(piv_idx + i + 1) % len];
            let pa = out.vertices[va as usize].position;
            let pb = out.vertices[vb as usize].position;
            if has_triangle_area(p_piv, pa, pb) {
                out.indices.extend_from_slice(&[v_piv, va, vb]);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "过渡面高分辨率边顶点直接读取板条缓冲并写入共享表面输出"
)]
fn create_transition_fine_vertex(
    slab_d: &[u8],
    slab_m: &[NaturalId],
    mat_accum: &mut Vec<(NaturalId, f32)>,
    basis: FaceBasis,
    fu: usize,
    fv: usize,
    axis_v: usize,
    da: u8,
    db: u8,
    grid_offset: f32,
    bisect: Option<&mut BisectContext<'_>>,
    out: &mut SurfaceGeometry,
) -> u32 {
    let su = fu + 2;
    let sv = fv + 2;
    let sw = 1;
    let idx_a = transition_slab_index(su, sv, sw);
    let idx_b = if axis_v == 0 {
        transition_slab_index(su + 1, sv, sw)
    } else {
        transition_slab_index(su, sv + 1, sw)
    };
    let step_dir = if axis_v == 0 {
        basis.u_dir
    } else {
        basis.v_dir
    };

    let (t, normal, materials, weights) = if let Some(ctx) = bisect
        && ctx.lod_level > 1
    {
        let fine_level = ctx.lod_level - 1;
        let fine_step = 1_i128 << fine_level;
        let base_fine = [
            basis.origin[0] * 2,
            basis.origin[1] * 2,
            basis.origin[2] * 2,
        ];
        let dx = base_fine[0] + fu as i32 * basis.u_dir[0] + fv as i32 * basis.v_dir[0];
        let dy = base_fine[1] + fu as i32 * basis.u_dir[1] + fv as i32 * basis.v_dir[1];
        let dz = base_fine[2] + fu as i32 * basis.u_dir[2] + fv as i32 * basis.v_dir[2];
        let world_a = [
            ctx.origin_l0[0] + i128::from(dx) * fine_step,
            ctx.origin_l0[1] + i128::from(dy) * fine_step,
            ctx.origin_l0[2] + i128::from(dz) * fine_step,
        ];
        let axis = if step_dir[0] != 0 {
            0
        } else if step_dir[1] != 0 {
            1
        } else {
            2
        };
        bisect_edge_vertex_attrs(
            world_a,
            axis,
            fine_level,
            da,
            db,
            slab_m[idx_a],
            slab_m[idx_b],
            ctx.sample_l0,
            mat_accum,
        )
    } else {
        let denom = f32::from(db) - f32::from(da);
        let t = if denom.abs() > 0.0 {
            quantize_edge_t((SURFACE_F32 - f32::from(da)) / denom)
        } else {
            0.5
        };

        let grad_slab = |idx: usize| -> [f32; 3] {
            let gu = f32::from(slab_d[idx + 1]) - f32::from(slab_d[idx - 1]);
            let gv = f32::from(slab_d[idx + TRANSITION_SLAB_UV_EDGE])
                - f32::from(slab_d[idx - TRANSITION_SLAB_UV_EDGE]);
            let gw = f32::from(slab_d[idx + TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE])
                - f32::from(slab_d[idx - TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE]);
            [
                gu * basis.u_dir[0] as f32
                    + gv * basis.v_dir[0] as f32
                    + gw * basis.w_dir[0] as f32,
                gu * basis.u_dir[1] as f32
                    + gv * basis.v_dir[1] as f32
                    + gw * basis.w_dir[1] as f32,
                gu * basis.u_dir[2] as f32
                    + gv * basis.v_dir[2] as f32
                    + gw * basis.w_dir[2] as f32,
            ]
        };

        let ga = grad_slab(idx_a);
        let gb = grad_slab(idx_b);
        let inv_t = 1.0 - t;
        let gx = inv_t * ga[0] + t * gb[0];
        let gy = inv_t * ga[1] + t * gb[1];
        let gz = inv_t * ga[2] + t * gb[2];
        let len_sq = gx * gx + gy * gy + gz * gz;
        let normal = if len_sq > 1e-8 {
            let inv = 1.0 / len_sq.sqrt();
            [gx * inv, gy * inv, gz * inv]
        } else {
            let sign = if da < db { 1.0 } else { -1.0 };
            [
                step_dir[0] as f32 * sign,
                step_dir[1] as f32 * sign,
                step_dir[2] as f32 * sign,
            ]
        };

        let ma = slab_m[idx_a];
        let mb = slab_m[idx_b];
        let dom = if ma.0 != 0 { ma } else { mb };
        let u_range = if axis_v == 0 {
            [su - 1, su, su + 1, su + 2]
        } else {
            [su - 1, su, su + 1, su]
        };
        let v_range = if axis_v == 1 {
            [sv - 1, sv, sv + 1, sv + 2]
        } else {
            [sv - 1, sv, sv + 1, sv]
        };
        let w_range = [sw - 1, sw, sw + 1];
        let wt = bspline_weights(t);
        let w_int = [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0];
        let wu = if axis_v == 0 { wt } else { w_int };
        let wv = if axis_v == 1 { wt } else { w_int };
        let nu = if axis_v == 0 { 4 } else { 3 };
        let nv = if axis_v == 1 { 4 } else { 3 };

        mat_accum.clear();
        let mut uniform_ok = dom.0 != 0;
        for ow in 0..3 {
            let ww = w_int[ow];
            let w_off = w_range[ow] * TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE;
            for ov in 0..nv {
                let wvw = wv[ov] * ww;
                let v_off = w_off + v_range[ov] * TRANSITION_SLAB_UV_EDGE;
                for ou in 0..nu {
                    let m = slab_m[v_off + u_range[ou]];
                    if m.0 != 0 {
                        if m != dom {
                            uniform_ok = false;
                        }
                        add_material(mat_accum, m, wu[ou] * wvw);
                    }
                }
            }
        }
        let (materials, weights) = if uniform_ok {
            (
                [dom, NaturalId(0), NaturalId(0), NaturalId(0)],
                [1.0, 0.0, 0.0, 0.0],
            )
        } else {
            finalize_materials(mat_accum)
        };
        (t, normal, materials, weights)
    };

    let base_pos = basis.map_fine_offset(fu as i32, fv as i32, 0);
    let delta = 0.5 * t;
    let position = [
        base_pos[0] + delta * step_dir[0] as f32 + grid_offset,
        base_pos[1] + delta * step_dir[1] as f32 + grid_offset,
        base_pos[2] + delta * step_dir[2] as f32 + grid_offset,
    ];

    let id = u32::try_from(out.vertices.len()).expect("单 Chunk 顶点数不超过 u32 上限");
    out.vertices.push(SurfaceVertex {
        position,
        normal,
        materials,
        weights,
    });
    id
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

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
