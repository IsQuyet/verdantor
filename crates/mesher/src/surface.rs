use std::mem::size_of;

use voxel::{BlockId, CHUNK_EDGE_USIZE, NaturalId, NaturalSample};

use crate::block_mesh::append_block_mesh;
use crate::contact_surface::{ClipTriangle, SolidBox, clip_contact_surface};
use crate::neighborhood::{BLOCK_VOLUME, ChunkNeighborhood, FIELD_EDGE, FIELD_VOLUME, HALO};
use crate::transvoxel::{
    BisectContext, FaceBasis, McScratch, TRANSITION_SLAB_LEN, TRANSITION_SLAB_UV_EDGE,
    TransitionFace, TransitionFaceMask, TransitionSpec, extract_mc_transvoxel_from_halo,
    extract_mc_transvoxel_into, transition_slab_index,
};

pub(crate) const INVALID_VERTEX: u32 = u32::MAX;

/// 零拆点紧凑地形顶点（48 字节，纯几何，渲染与碰撞共享；光照已解耦至 GPU 3D 光照体）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub materials: [NaturalId; 4],
    pub weights: [f32; 4],
}

const _: () = assert!(size_of::<SurfaceVertex>() == 48);

/// 单个 Chunk 的自然曲面几何输出（局部坐标，渲染与 M3 物理碰撞共享同一 `Arc<SurfaceGeometry>`）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SurfaceGeometry {
    pub vertices: Vec<SurfaceVertex>,
    pub indices: Vec<u32>,
    /// 仅对程序化完整埋藏于地表以下的粗 LOD 洞穴块置 `true`，供渲染层物理免太阳阴影投射（零顶点开销）。
    pub enclosed_underground: bool,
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

/// 可跨 Chunk 复用的 MC+Transvoxel / BlockMesh / ContactSurface 私有工作缓冲。
#[derive(Debug, Default)]
pub struct SurfaceScratch {
    densities: Vec<u8>,
    materials: Vec<NaturalId>,
    blocks: Vec<BlockId>,
    pub(crate) center_has_blocks: bool,
    pub(crate) halo_has_blocks: bool,
    nat_vertices: Vec<SurfaceVertex>,
    nat_indices: Vec<u32>,
    contact_remap: Vec<u32>,
    contact_boxes: Vec<SolidBox>,
    contact_fragments: Vec<ClipTriangle>,
    contact_next: Vec<ClipTriangle>,
    mc: McScratch,
}

impl SurfaceScratch {
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.densities.capacity() * size_of::<u8>()
            + self.materials.capacity() * size_of::<NaturalId>()
            + self.blocks.capacity() * size_of::<BlockId>()
            + self.nat_vertices.capacity() * size_of::<SurfaceVertex>()
            + self.nat_indices.capacity() * size_of::<u32>()
            + self.contact_remap.capacity() * size_of::<u32>()
            + self.contact_boxes.capacity() * size_of::<SolidBox>()
            + self.contact_fragments.capacity() * size_of::<ClipTriangle>()
            + self.contact_next.capacity() * size_of::<ClipTriangle>()
            + self.mc.memory_bytes()
    }

    /// 返回最近一次自然曲面提取得到的常规 MC 索引边界（`indices[regular_index_end..]` 为过渡面/补帽/耳切三角形）。
    #[inline]
    #[must_use]
    pub fn regular_index_end(&self) -> usize {
        self.mc.regular_index_end
    }

    #[inline]
    pub(crate) fn reset_regular_index_end(&mut self) {
        self.mc.regular_index_end = 0;
    }

    /// 准备并返回指定 1:2 LOD 过渡面的可写 69×69×3 细分辨率板条缓冲（`w ∈ 0..3`，`w = 1` 为交界面）。
    pub fn transition_slab_mut(&mut self, face: TransitionFace) -> (&mut [u8], &mut [NaturalId]) {
        self.mc.transition_slab_mut(face)
    }

    /// 检查激活的过渡面细分辨率板条交界面有效区（`u, v ∈ 2..=66, w = 1`）内部是否存在等值面穿越，
    /// 或与同侧无穿越的粗块密度符号相反（例如粗场全空气而细面 `w = 1` 全为 `127` 触发整面 `511` 封口）。
    #[must_use]
    pub fn any_transition_slab_has_surface(
        &self,
        faces: TransitionFaceMask,
        coarse_side_is_air: bool,
    ) -> bool {
        let (slab_d, _) = self.mc.slabs_ref();
        let active_edge = 2 * CHUNK_EDGE_USIZE + 1;
        for face in TransitionFace::ALL {
            if (faces & face.bit()) == 0 {
                continue;
            }
            let buf = &slab_d[face.index()];
            if buf.len() != TRANSITION_SLAB_LEN {
                continue;
            }
            let mut or_acc = 0_u8;
            let mut and_acc = u8::MAX;
            for fv in 0..active_edge {
                let row_start = transition_slab_index(2, fv + 2, 1);
                for &d in &buf[row_start..row_start + active_edge] {
                    or_acc |= d;
                    and_acc &= d;
                }
            }
            if ((or_acc ^ and_acc) & 0x80) != 0 {
                return true;
            }
            if coarse_side_is_air && (and_acc & 0x80) == 0 {
                return true;
            }
            if !coarse_side_is_air && (or_acc & 0x80) != 0 {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(crate) fn center_origin_density(&self) -> u8 {
        self.densities[HALO + FIELD_EDGE * (HALO + FIELD_EDGE * HALO)]
    }

    /// 基于已解包的 `36³` 粗边带对指定 1:2 过渡面执行稀疏剪枝采样（3 层 `w ∈ 0..3`，`w = 1` 为交界面）：
    /// 仅对粗面 4 角点未全部深饱和（非全 `255` 深空气且非全 `0` 深岩石）的活跃格元及其法线/材质邻域调用 `sample_fine`，
    /// 对任意 1-Lipschitz SDF 在数学上与全量板条采样完全等价；返回实际执行的细点采样次数。
    pub fn fill_transition_slab_sparse(
        &mut self,
        face: TransitionFace,
        mut sample_fine: impl FnMut(i32, i32, i32) -> NaturalSample,
    ) -> usize {
        debug_assert_eq!(self.densities.len(), FIELD_VOLUME);
        debug_assert_eq!(self.materials.len(), FIELD_VOLUME);

        let basis = FaceBasis::for_face(face);
        let base_fine = [
            basis.origin[0] * 2,
            basis.origin[1] * 2,
            basis.origin[2] * 2,
        ];
        let uv_area = TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE;
        let mut need_uv = [0_u8; TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE];
        // 记录深饱和纯岩石粗格元（全 0）的代表材质，用于在稀疏模式下免采样填满对应细格元。
        let mut solid_cells = [NaturalId(0); CHUNK_EDGE_USIZE * CHUNK_EDGE_USIZE];
        let mut any_active = false;
        let mut any_solid = false;

        let coarse_idx = |cu: usize, cv: usize| -> usize {
            let fx = (basis.origin[0] + cu as i32 * basis.u_dir[0] + cv as i32 * basis.v_dir[0])
                as usize
                + HALO;
            let fy = (basis.origin[1] + cu as i32 * basis.u_dir[1] + cv as i32 * basis.v_dir[1])
                as usize
                + HALO;
            let fz = (basis.origin[2] + cu as i32 * basis.u_dir[2] + cv as i32 * basis.v_dir[2])
                as usize
                + HALO;
            fx + FIELD_EDGE * (fy + FIELD_EDGE * fz)
        };

        for cv in 0..CHUNK_EDGE_USIZE {
            for cu in 0..CHUNK_EDGE_USIZE {
                let i00 = coarse_idx(cu, cv);
                let d00 = self.densities[i00];
                let d10 = self.densities[coarse_idx(cu + 1, cv)];
                let d01 = self.densities[coarse_idx(cu, cv + 1)];
                let d11 = self.densities[coarse_idx(cu + 1, cv + 1)];
                if d00 == u8::MAX && d10 == u8::MAX && d01 == u8::MAX && d11 == u8::MAX {
                    continue;
                }
                if d00 == 0 && d10 == 0 && d01 == 0 && d11 == 0 {
                    let mat = self.materials[i00];
                    solid_cells[cu + CHUNK_EDGE_USIZE * cv] =
                        if mat.0 != 0 { mat } else { NaturalId(1) };
                    any_solid = true;
                    continue;
                }
                any_active = true;
                let u_lo = 2 * cu + 1;
                let u_hi = (2 * cu + 5).min(TRANSITION_SLAB_UV_EDGE - 1);
                let v_lo = 2 * cv + 1;
                let v_hi = (2 * cv + 5).min(TRANSITION_SLAB_UV_EDGE - 1);
                for v in v_lo..=v_hi {
                    let row = v * TRANSITION_SLAB_UV_EDGE;
                    need_uv[row + u_lo..=row + u_hi].fill(1);
                }
            }
        }

        let (slab_d, slab_m) = self.mc.transition_slab_mut(face);
        // 重置 3 层板条为深空气，避免残留上一块的旧密度；随后仅填充深饱和实心格元与活跃采样点。
        slab_d.fill(u8::MAX);
        slab_m.fill(NaturalId(0));

        if any_solid {
            let w_off = uv_area; // 交界面层 w = 1
            for cv in 0..CHUNK_EDGE_USIZE {
                for cu in 0..CHUNK_EDGE_USIZE {
                    let mat = solid_cells[cu + CHUNK_EDGE_USIZE * cv];
                    if mat.0 == 0 {
                        continue;
                    }
                    let u_lo = 2 * cu + 2;
                    let u_hi = 2 * cu + 4;
                    let v_lo = 2 * cv + 2;
                    let v_hi = 2 * cv + 4;
                    for v in v_lo..=v_hi {
                        let row = w_off + v * TRANSITION_SLAB_UV_EDGE;
                        slab_d[row + u_lo..=row + u_hi].fill(0);
                        slab_m[row + u_lo..=row + u_hi].fill(mat);
                    }
                }
            }
        }

        if !any_active {
            return 0;
        }

        let mut sampled_points = 0_usize;
        for w in 0..3_usize {
            let dw = w as i32 - 1;
            let w_off = w * uv_area;
            for v in 0..TRANSITION_SLAB_UV_EDGE {
                let dv = v as i32 - 2;
                let uv_row = v * TRANSITION_SLAB_UV_EDGE;
                for u in 0..TRANSITION_SLAB_UV_EDGE {
                    if need_uv[uv_row + u] == 0 {
                        continue;
                    }
                    let du = u as i32 - 2;
                    let dx = base_fine[0]
                        + du * basis.u_dir[0]
                        + dv * basis.v_dir[0]
                        + dw * basis.w_dir[0];
                    let dy = base_fine[1]
                        + du * basis.u_dir[1]
                        + dv * basis.v_dir[1]
                        + dw * basis.w_dir[1];
                    let dz = base_fine[2]
                        + du * basis.u_dir[2]
                        + dv * basis.v_dir[2]
                        + dw * basis.w_dir[2];
                    let s = sample_fine(dx, dy, dz);
                    let idx = w_off + uv_row + u;
                    slab_d[idx] = s.density();
                    slab_m[idx] = s.material();
                    sampled_points += 1;
                }
            }
        }
        sampled_points
    }

    /// 基于共享有效 L0 符号填充指定 1:2 过渡面细板条：
    /// - 共享偶数角点直接从已填充的 `36³` 粗边带复用（严格同号、零重复采样）；
    /// - 交界面 `w = 1` 全部奇数细点完整采样（不依赖可能漏检粗格内细特征的 `0/255` 剪枝）；
    /// - 当 `fine_level == 0`（`L1 ↔ L0`）时，仅对存在异号细边穿越的邻域补采 `w = 0/2` 与外围 2 格边带；
    /// - 当 `fine_level > 0`（`L2..L4`）时，细边顶点由 1:2 二分定位直接求值，跳过 `w = 0/2` 与外围边带。
    pub fn fill_transition_slab_shared_l0(
        &mut self,
        face: TransitionFace,
        fine_level: u8,
        mut sample_fine: impl FnMut(i32, i32, i32) -> NaturalSample,
    ) -> usize {
        debug_assert_eq!(self.densities.len(), FIELD_VOLUME);
        debug_assert_eq!(self.materials.len(), FIELD_VOLUME);

        let basis = FaceBasis::for_face(face);
        let base_fine = [
            basis.origin[0] * 2,
            basis.origin[1] * 2,
            basis.origin[2] * 2,
        ];
        let uv_area = TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE;
        let active_edge = 2 * CHUNK_EDGE_USIZE + 1;

        let coarse_densities = &self.densities;
        let coarse_materials = &self.materials;
        let (slab_d, slab_m) = self.mc.transition_slab_mut(face);
        slab_d.fill(u8::MAX);
        slab_m.fill(NaturalId(0));

        let mut sampled_points = 0_usize;
        let w1_off = uv_area;
        for fv in 0..active_edge {
            let v = fv + 2;
            let row_off = w1_off + v * TRANSITION_SLAB_UV_EDGE;
            for fu in 0..active_edge {
                let u = fu + 2;
                let idx = row_off + u;
                if (fu & 1) == 0 && (fv & 1) == 0 {
                    let cu = (fu >> 1) as i32;
                    let cv = (fv >> 1) as i32;
                    let fx = (basis.origin[0] + cu * basis.u_dir[0] + cv * basis.v_dir[0]) as usize
                        + HALO;
                    let fy = (basis.origin[1] + cu * basis.u_dir[1] + cv * basis.v_dir[1]) as usize
                        + HALO;
                    let fz = (basis.origin[2] + cu * basis.u_dir[2] + cv * basis.v_dir[2]) as usize
                        + HALO;
                    let cidx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                    slab_d[idx] = coarse_densities[cidx];
                    slab_m[idx] = coarse_materials[cidx];
                } else {
                    let dx = base_fine[0] + fu as i32 * basis.u_dir[0] + fv as i32 * basis.v_dir[0];
                    let dy = base_fine[1] + fu as i32 * basis.u_dir[1] + fv as i32 * basis.v_dir[1];
                    let dz = base_fine[2] + fu as i32 * basis.u_dir[2] + fv as i32 * basis.v_dir[2];
                    let s = sample_fine(dx, dy, dz);
                    slab_d[idx] = s.density();
                    slab_m[idx] = if s.is_inside() {
                        s.material()
                    } else {
                        NaturalId(0)
                    };
                    sampled_points += 1;
                }
            }
        }

        if fine_level > 0 {
            return sampled_points;
        }

        let mut need_uv = [0_u8; TRANSITION_SLAB_UV_EDGE * TRANSITION_SLAB_UV_EDGE];
        let mut any_crossing = false;
        for fv in 0..active_edge {
            let v = fv + 2;
            let row_w1 = w1_off + v * TRANSITION_SLAB_UV_EDGE;
            for fu in 0..active_edge {
                let u = fu + 2;
                let d0 = slab_d[row_w1 + u];
                let s0 = d0 < NaturalSample::SURFACE;
                if fu + 1 < active_edge {
                    let s1 = slab_d[row_w1 + u + 1] < NaturalSample::SURFACE;
                    if s0 != s1 {
                        any_crossing = true;
                        let u_lo = fu + 1;
                        let u_hi = fu + 4;
                        let v_lo = fv + 1;
                        let v_hi = fv + 3;
                        for nv in v_lo..=v_hi {
                            let nr = nv * TRANSITION_SLAB_UV_EDGE;
                            need_uv[nr + u_lo..=nr + u_hi].fill(1);
                        }
                    }
                }
                if fv + 1 < active_edge {
                    let s2 = slab_d[row_w1 + TRANSITION_SLAB_UV_EDGE + u] < NaturalSample::SURFACE;
                    if s0 != s2 {
                        any_crossing = true;
                        let u_lo = fu + 1;
                        let u_hi = fu + 3;
                        let v_lo = fv + 1;
                        let v_hi = fv + 4;
                        for nv in v_lo..=v_hi {
                            let nr = nv * TRANSITION_SLAB_UV_EDGE;
                            need_uv[nr + u_lo..=nr + u_hi].fill(1);
                        }
                    }
                }
            }
        }

        if !any_crossing {
            return sampled_points;
        }

        for w in 0..3_usize {
            let dw = w as i32 - 1;
            let w_off = w * uv_area;
            for v in 0..TRANSITION_SLAB_UV_EDGE {
                let dv = v as i32 - 2;
                let uv_row = v * TRANSITION_SLAB_UV_EDGE;
                let v_interior = (2..=66).contains(&v);
                for u in 0..TRANSITION_SLAB_UV_EDGE {
                    if need_uv[uv_row + u] == 0 {
                        continue;
                    }
                    if w == 1 && v_interior && (2..=66).contains(&u) {
                        continue;
                    }
                    let du = u as i32 - 2;
                    let dx = base_fine[0]
                        + du * basis.u_dir[0]
                        + dv * basis.v_dir[0]
                        + dw * basis.w_dir[0];
                    let dy = base_fine[1]
                        + du * basis.u_dir[1]
                        + dv * basis.v_dir[1]
                        + dw * basis.w_dir[1];
                    let dz = base_fine[2]
                        + du * basis.u_dir[2]
                        + dv * basis.v_dir[2]
                        + dw * basis.w_dir[2];
                    let s = sample_fine(dx, dy, dz);
                    let idx = w_off + uv_row + u;
                    slab_d[idx] = s.density();
                    slab_m[idx] = if s.is_inside() {
                        s.material()
                    } else {
                        NaturalId(0)
                    };
                    sampled_points += 1;
                }
            }
        }
        sampled_points
    }

    /// 使用 Marching Cubes + Transvoxel 从已解包的 36³ 边带提取自然曲面几何。
    pub fn extract_mc_transvoxel_decoded(
        &mut self,
        lod_level: u8,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) {
        let Ok(densities): Result<&[u8; FIELD_VOLUME], _> = self.densities.as_slice().try_into()
        else {
            out.vertices.clear();
            out.indices.clear();
            return;
        };
        let Ok(materials): Result<&[NaturalId; FIELD_VOLUME], _> =
            self.materials.as_slice().try_into()
        else {
            out.vertices.clear();
            out.indices.clear();
            return;
        };
        extract_mc_transvoxel_from_halo(
            densities,
            materials,
            &mut self.mc,
            lod_level,
            spec,
            None,
            out,
        );
    }

    /// 使用共享有效 L0 符号与异号粗边 1:2 二分定位提取 `lod_level` 层自然曲面几何。
    ///
    /// 当 `lod_level == 0` 时直接退化为标准 L0 线性插值且不调用 `sample_l0`；
    /// 当 `lod_level > 0` 时，异号粗边按 1:2 中点递归定位至原生 L0 子边并在交点附近取法线与表层材质；
    /// 当 `lod_level > 1` 时，激活过渡面的细边同步按 `lod_level - 1` 级二分定位，确保 1:2 接缝水密对齐。
    pub fn extract_mc_transvoxel_bisected(
        &mut self,
        lod_level: u8,
        origin_l0: [i128; 3],
        spec: TransitionSpec,
        mut sample_l0: impl FnMut(i128, i128, i128) -> NaturalSample,
        out: &mut SurfaceGeometry,
    ) {
        let Ok(densities): Result<&[u8; FIELD_VOLUME], _> = self.densities.as_slice().try_into()
        else {
            out.vertices.clear();
            out.indices.clear();
            return;
        };
        let Ok(materials): Result<&[NaturalId; FIELD_VOLUME], _> =
            self.materials.as_slice().try_into()
        else {
            out.vertices.clear();
            out.indices.clear();
            return;
        };
        let bisect = if lod_level > 0 {
            Some(BisectContext {
                origin_l0,
                lod_level,
                sample_l0: &mut sample_l0,
            })
        } else {
            None
        };
        extract_mc_transvoxel_from_halo(
            densities,
            materials,
            &mut self.mc,
            lod_level,
            spec,
            bisect,
            out,
        );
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
            &mut self.mc.regular_index_end,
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

    /// 从已解包的边带缓冲提取 L0 自然曲面到 `out`（会先清空 `out`）。
    pub fn extract_decoded(&mut self, out: &mut SurfaceGeometry) {
        self.extract_mc_transvoxel_decoded(0, TransitionSpec::NONE, out);
    }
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

/// 复用目标 `SurfaceGeometry` 容量提取 L0 统一自然与硬方块表面几何。
pub fn extract_surface_into(
    neighborhood: &ChunkNeighborhood<'_>,
    scratch: &mut SurfaceScratch,
    out: &mut SurfaceGeometry,
) {
    extract_mc_transvoxel_into(neighborhood, scratch, 0, TransitionSpec::NONE, out);
}

#[inline]
pub(crate) fn add_material(accum: &mut Vec<(NaturalId, f32)>, material: NaturalId, weight: f32) {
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
pub(crate) fn bspline_weights(f: f32) -> [f32; 4] {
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

    fn assert_valid_geometry(mesh: &SurfaceGeometry) {
        assert!(mesh.indices.len().is_multiple_of(3));
        for tri in mesh.indices.chunks_exact(3) {
            let a = mesh.vertices[tri[0] as usize];
            let b = mesh.vertices[tri[1] as usize];
            let c = mesh.vertices[tri[2] as usize];
            assert!(has_triangle_area(a.position, b.position, c.position));
        }
        for v in &mesh.vertices {
            for c in v.position {
                assert!(c.is_finite() && (-0.5..=32.5).contains(&c));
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
    fn pure_natural_terrain_matches_decoded_bit_for_bit() {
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

    #[test]
    fn six_face_transition_scratch_peak_stays_under_budget_with_zero_per_face_allocs() {
        let mut scratch = SurfaceScratch::default();
        let (densities, materials) = scratch.halo_buffers_mut();
        for fz in 0..FIELD_EDGE {
            for fy in 0..FIELD_EDGE {
                let d = if fy < HALO + 16 { 0 } else { u8::MAX };
                let m = if d < 128 { NaturalId(1) } else { NaturalId(0) };
                let row = FIELD_EDGE * (fy + FIELD_EDGE * fz);
                densities[row..row + FIELD_EDGE].fill(d);
                materials[row..row + FIELD_EDGE].fill(m);
            }
        }
        let mut out = SurfaceGeometry::default();
        for face in TransitionFace::ALL {
            scratch.fill_transition_slab_sparse(face, |_, dy, _| {
                if dy < 32 {
                    NaturalSample::saturated(NaturalId(1))
                } else {
                    NaturalSample::AIR
                }
            });
        }
        let all_faces = 0b0011_1111;
        scratch.extract_mc_transvoxel_decoded(1, TransitionSpec::uniform(all_faces), &mut out);
        let peak_bytes = scratch.memory_bytes();
        assert!(
            peak_bytes <= 480 * 1024,
            "3-layer 6-face peak scratch must stay ~460 KiB (<= 480 KiB), got {peak_bytes} B"
        );

        // Steady-state second run across all 6 faces must allocate 0 extra bytes in scratch.
        for face in TransitionFace::ALL {
            scratch.fill_transition_slab_sparse(face, |_, dy, _| {
                if dy < 32 {
                    NaturalSample::saturated(NaturalId(1))
                } else {
                    NaturalSample::AIR
                }
            });
        }
        scratch.extract_mc_transvoxel_decoded(1, TransitionSpec::uniform(all_faces), &mut out);
        assert_eq!(scratch.memory_bytes(), peak_bytes);
    }
}
