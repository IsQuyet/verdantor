//! 视觉粗尺度（L1..=L4）构网桥与只读脏块叠加采样器。
//!
//! 仅依赖 `worldgen`、`mesher`、`voxel` 与 `world::ColdChunkSource`，彻底解耦于持久化实现。

use std::{cell::RefCell, sync::Arc};

use mesher::{
    BLOCK_EDGE, BLOCK_EDGE2, BLOCK_HALO, FIELD_EDGE, HALO, SimplifyScratch, SurfaceGeometry,
    SurfaceScratch, TransitionFace, TransitionSpec, estimate_coarse_error_scale,
    simplify_coarse_surface, simplify_coarse_surface_with_scratch,
};
use voxel::{
    BRICK_EDGE, BRICK_VOLUME, BRICKS_PER_AXIS, BlockId, BrickIndex, BrickView, ChunkCoord,
    ChunkData, ColumnKind, LocalPos, LodCoord, NaturalId, NaturalSample, VoxelSample,
};
use world::{ColdChunkSource, VoxelWorld};
use worldgen::{
    CaveGridMeta, LodHaloFill, MaterialVoteCounter, ProceduralL0Sampler, TerrainGenerator,
    WorldgenScratch,
};

use super::volume_state::{
    VISUAL_SURFACE_DETAIL_BAND_VOXELS, is_full_volume_coarse_tag, is_unevaluated_coarse_tag,
    unevaluated_face_mask_from_coarse_tag,
};

const _: () = assert!(worldgen::FIELD_HALO == mesher::HALO);
const _: () = assert!(worldgen::FIELD_EDGE == mesher::FIELD_EDGE);
const _: () = assert!(worldgen::FIELD_EDGE2 == mesher::FIELD_EDGE2);

const BRICK_EDGE_USIZE: usize = BRICK_EDGE as usize;
const BRICK_EDGE2_USIZE: usize = BRICK_EDGE_USIZE * BRICK_EDGE_USIZE;
static EMPTY_BLOCK_CHUNK: ChunkData = ChunkData::uniform(VoxelSample::AIR);

thread_local! {
    static SIMPLIFY_SCRATCH: RefCell<SimplifyScratch> = RefCell::new(SimplifyScratch::default());
}

#[inline]
fn simplify_coarse_with_tls(out: &mut SurfaceGeometry, lod_level: u8, regular_index_end: usize) {
    if lod_level == 0 || out.is_empty() {
        return;
    }
    SIMPLIFY_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            let _ = simplify_coarse_surface_with_scratch(
                out,
                lod_level,
                regular_index_end,
                &mut scratch,
            );
        } else {
            let _ = simplify_coarse_surface(out, lod_level, regular_index_end);
        }
    });
}

/// 传给后台 Rayon 构网线程的只读粗节点叠加任务快照。
pub(super) struct CoarseMeshJob {
    coord: LodCoord,
    dirty_entries: Vec<(ChunkCoord, Option<Arc<ChunkData>>)>,
    cold_source: Option<Arc<dyn ColdChunkSource>>,
}

impl CoarseMeshJob {
    #[cfg(test)]
    pub(super) fn from_entries_for_test(
        coord: LodCoord,
        dirty_entries: Vec<(ChunkCoord, Option<Arc<ChunkData>>)>,
    ) -> Self {
        Self {
            coord,
            dirty_entries,
            cold_source: None,
        }
    }

    /// 基于 `&VoxelWorld` 的只读脏块索引与视觉本地缓存构建后台叠加任务；无活跃脏块时返回 `None`（零堆分配）。
    pub(super) fn prepare(
        world: &VoxelWorld,
        visual_chunks: &bevy::platform::collections::HashMap<ChunkCoord, Arc<ChunkData>>,
        supply_chunks: &bevy::platform::collections::HashMap<ChunkCoord, Arc<ChunkData>>,
        coord: LodCoord,
    ) -> Option<Self> {
        let dirty = world.lod_overlay().dirty_coords_for_lod(coord);
        if dirty.is_empty() {
            return None;
        }
        let cold_source = world.cold_source().cloned();
        let dirty_entries = dirty
            .iter()
            .copied()
            .map(|c| {
                let data = visual_chunks
                    .get(&c)
                    .cloned()
                    .or_else(|| world.vdb_chunk_arc(c))
                    .or_else(|| supply_chunks.get(&c).cloned())
                    .or_else(|| world.lod_overlay().get_cached_chunk(c));
                (c, data)
            })
            .collect();
        Some(Self {
            coord,
            dirty_entries,
            cold_source,
        })
    }

    /// 按可选叠加任务生成 LOD 网格，并返回简化前基于真实 3D 表面估计的 `error_scale ∈ [0.35, 1.0]`。
    /// 无叠加任务时直走纯程序化零开销快路径。
    #[expect(
        clippy::too_many_arguments,
        reason = "后台无状态构网入口直接传递规范体积状态印记与复用工作缓冲"
    )]
    pub(super) fn run_or_procedural(
        job: Option<Self>,
        generator: &TerrainGenerator,
        coord: LodCoord,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        volume_tag: u8,
        out: &mut SurfaceGeometry,
    ) -> f32 {
        match job {
            Some(job) => {
                job.generate_into(generator, gen_scratch, surf_scratch, spec, volume_tag, out)
            }
            None => generate_lod_mesh_into(
                generator,
                coord,
                gen_scratch,
                surf_scratch,
                spec,
                volume_tag,
                out,
            ),
        }
    }

    fn generate_into(
        mut self,
        generator: &TerrainGenerator,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        volume_tag: u8,
        out: &mut SurfaceGeometry,
    ) -> f32 {
        out.vertices.clear();
        out.indices.clear();
        out.enclosed_underground = false;
        let Some(lod_origin) = self.coord.origin_voxel() else {
            return 1.0;
        };

        let mut resolved = Vec::with_capacity(self.dirty_entries.len());
        let dirty_entries = std::mem::take(&mut self.dirty_entries);
        for (coord, cached_opt) in dirty_entries {
            if let Some(chunk) = self.resolve_dirty_chunk(coord, cached_opt) {
                resolved.push((coord, chunk));
            }
        }
        if resolved.is_empty() {
            return generate_lod_mesh_into(
                generator,
                self.coord,
                gen_scratch,
                surf_scratch,
                spec,
                volume_tag,
                out,
            );
        }
        resolved.sort_unstable_by_key(|(c, _)| (c.x, c.y, c.z));

        let has_transitions = self.coord.level > 0 && spec.faces != 0;
        let unevaluated_face_mask = unevaluated_face_mask_from_coarse_tag(volume_tag);
        let cave_meta = fill_lod_halo_full(
            generator,
            self.coord,
            unevaluated_face_mask,
            gen_scratch,
            surf_scratch,
            has_transitions,
        );

        let any_blocks = resolved
            .iter()
            .any(|(_, chunk)| !chunk.shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block));
        let mut center_has_blocks = false;
        let mut halo_has_blocks = false;
        if any_blocks {
            let blocks = surf_scratch.block_halo_buffer_mut();
            blocks.fill(BlockId(0));
            for &(c_coord, ref chunk) in &resolved {
                if !chunk.shares_column(&EMPTY_BLOCK_CHUNK, ColumnKind::Block) {
                    apply_block_chunk(
                        self.coord,
                        lod_origin,
                        c_coord,
                        chunk,
                        blocks,
                        &mut center_has_blocks,
                        &mut halo_has_blocks,
                    );
                }
            }
        }

        {
            let (densities, materials) = surf_scratch.halo_buffers_mut();
            apply_natural_overlay(self.coord, lod_origin, &resolved, densities, materials);
        }

        let origin_l0 = [
            i128::from(lod_origin[0]),
            i128::from(lod_origin[1]),
            i128::from(lod_origin[2]),
        ];
        let mut sampler = OverlayL0Sampler::new(
            &resolved,
            ProceduralL0Sampler::with_cave_cache(generator, gen_scratch, cave_meta),
        );
        if has_transitions {
            for face in TransitionFace::ALL {
                if (spec.faces & face.bit()) == 0 {
                    continue;
                }
                let (face_min, face_max) =
                    transition_slab_voxel_bounds(lod_origin, self.coord.level, face);
                if box_overlaps_dirty_chunks(&resolved, face_min, face_max) {
                    fill_transition_slab_with_overlay(
                        self.coord,
                        lod_origin,
                        face,
                        &mut sampler,
                        surf_scratch,
                    );
                } else {
                    fill_transition_slab_procedural(
                        self.coord,
                        lod_origin,
                        face,
                        &mut sampler,
                        surf_scratch,
                    );
                }
            }
        }

        let (coarse_has_surface, coarse_side_is_air) = {
            let densities = surf_scratch.halo_buffers_mut().0;
            let origin_d = densities[HALO + FIELD_EDGE * (HALO + FIELD_EDGE * HALO)];
            (
                halo_has_surface(densities),
                origin_d >= NaturalSample::SURFACE,
            )
        };
        let mut error_scale = 1.0_f32;
        if coarse_has_surface
            || (has_transitions
                && surf_scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air))
        {
            let span_l0 = 32_i128 << self.coord.level;
            let extract_min = [origin_l0[0] - 1, origin_l0[1] - 1, origin_l0[2] - 1];
            let extract_max = [
                origin_l0[0] + span_l0 + 1,
                origin_l0[1] + span_l0 + 1,
                origin_l0[2] + span_l0 + 1,
            ];
            if box_overlaps_dirty_chunks(&resolved, extract_min, extract_max) {
                surf_scratch.extract_mc_transvoxel_bisected(
                    self.coord.level,
                    origin_l0,
                    spec,
                    |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                    out,
                );
            } else {
                surf_scratch.extract_mc_transvoxel_bisected(
                    self.coord.level,
                    origin_l0,
                    spec,
                    |wx, wy, wz| sampler.sample_procedural_only(wx, wy, wz),
                    out,
                );
            }
            error_scale = estimate_coarse_error_scale(out, self.coord.level);
            simplify_coarse_with_tls(out, self.coord.level, surf_scratch.regular_index_end());
        }
        if halo_has_blocks {
            surf_scratch.apply_block_halo_to_surface(center_has_blocks, halo_has_blocks, out);
            error_scale = 1.0;
        }
        error_scale
    }

    fn resolve_dirty_chunk(
        &self,
        coord: ChunkCoord,
        cached_opt: Option<Arc<ChunkData>>,
    ) -> Option<Arc<ChunkData>> {
        if let Some(chunk) = cached_opt {
            return Some(chunk);
        }
        let source = self.cold_source.as_deref()?;
        match source.load_chunk(coord) {
            Ok(Some(chunk)) => Some(chunk),
            Ok(None) => None,
            Err(err) => {
                eprintln!("verdantor visual coarse overlay cold load failed for {coord:?}: {err}");
                None
            }
        }
    }
}

/// 始终将 36³ 密度与材料边带填充为确定性程序化有效 L0 基线（供稀疏脏块覆写），并返回洞穴缓存元信息。
pub(super) fn fill_lod_halo_full(
    generator: &TerrainGenerator,
    lod: LodCoord,
    unevaluated_face_mask: u8,
    scratch: &mut WorldgenScratch,
    surf_scratch: &mut SurfaceScratch,
    has_transitions: bool,
) -> Option<CaveGridMeta> {
    let (densities, materials) = surf_scratch.halo_buffers_mut();
    generator
        .fill_lod_halo_with_options(
            lod,
            None,
            unevaluated_face_mask,
            scratch,
            densities,
            materials,
            true,
            has_transitions,
        )
        .1
}

/// 生成纯程序化指定 LOD 区块的自然曲面网格（共享有效 L0 符号 + 异号粗边 1:2 二分定位），
/// 并返回简化前基于真实 3D 几何特征估计的 `error_scale ∈ [0.35, 1.0]`。
pub(super) fn generate_lod_mesh_into(
    generator: &TerrainGenerator,
    lod: LodCoord,
    gen_scratch: &mut WorldgenScratch,
    surf_scratch: &mut SurfaceScratch,
    spec: TransitionSpec,
    volume_tag: u8,
    out: &mut SurfaceGeometry,
) -> f32 {
    out.vertices.clear();
    out.indices.clear();
    out.enclosed_underground = false;
    if is_unevaluated_coarse_tag(volume_tag) {
        return 1.0;
    }
    let Some([ox, oy, oz]) = lod.origin_voxel() else {
        return 1.0;
    };
    let origin_l0 = [i128::from(ox), i128::from(oy), i128::from(oz)];
    let has_transitions = lod.level > 0 && spec.faces != 0;
    let max_detail_depth =
        (!is_full_volume_coarse_tag(volume_tag)).then_some(VISUAL_SURFACE_DETAIL_BAND_VOXELS);
    let unevaluated_face_mask = unevaluated_face_mask_from_coarse_tag(volume_tag);

    let (fill, cave_meta) = {
        let (densities, materials) = surf_scratch.halo_buffers_mut();
        generator.fill_lod_halo_with_options(
            lod,
            max_detail_depth,
            unevaluated_face_mask,
            gen_scratch,
            densities,
            materials,
            false,
            has_transitions,
        )
    };
    let mut sampler = ProceduralL0Sampler::with_cave_cache(generator, gen_scratch, cave_meta)
        .with_surface_band(max_detail_depth);

    let fill_slabs = |surf: &mut SurfaceScratch, sampler: &mut ProceduralL0Sampler<'_>| {
        if has_transitions {
            let fine_level = lod.level - 1;
            let fine_step = 1_i128 << fine_level;
            for face in TransitionFace::ALL {
                if (spec.faces & face.bit()) != 0 {
                    surf.fill_transition_slab_shared_l0(face, fine_level, |dx, dy, dz| {
                        let wx = origin_l0[0] + i128::from(dx) * fine_step;
                        let wy = origin_l0[1] + i128::from(dy) * fine_step;
                        let wz = origin_l0[2] + i128::from(dz) * fine_step;
                        sampler.sample_natural(wx, wy, wz)
                    });
                }
            }
        }
    };

    match fill {
        LodHaloFill::EmptyNoBuffers => {}
        LodHaloFill::EmptyWithBuffers(coarse_side_is_air) => {
            if has_transitions {
                fill_slabs(surf_scratch, &mut sampler);
                if surf_scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air) {
                    surf_scratch.extract_mc_transvoxel_bisected(
                        lod.level,
                        origin_l0,
                        spec,
                        |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                        out,
                    );
                }
            }
        }
        LodHaloFill::SunlitSurface => {
            fill_slabs(surf_scratch, &mut sampler);
            surf_scratch.extract_mc_transvoxel_bisected(
                lod.level,
                origin_l0,
                spec,
                |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                out,
            );
        }
        LodHaloFill::EnclosedUnderground => {
            fill_slabs(surf_scratch, &mut sampler);
            surf_scratch.extract_mc_transvoxel_bisected(
                lod.level,
                origin_l0,
                spec,
                |wx, wy, wz| sampler.sample_natural(wx, wy, wz),
                out,
            );
            out.enclosed_underground = true;
        }
    }

    let error_scale = estimate_coarse_error_scale(out, lod.level);
    simplify_coarse_with_tls(out, lod.level, surf_scratch.regular_index_end());
    error_scale
}

#[inline]
fn halo_has_surface(densities: &[u8]) -> bool {
    let mut or_acc = 0_u8;
    let mut and_acc = u8::MAX;
    for &d in densities {
        or_acc |= d;
        and_acc &= d;
        if (and_acc & 0x80) == 0 && (or_acc & 0x80) != 0 {
            return true;
        }
    }
    false
}

#[inline]
const fn block_threshold_for_level(level: u8) -> u16 {
    match level {
        1 => 1,
        2 => 8,
        3 => 32,
        _ => 64,
    }
}

#[inline]
fn find_resolved_chunk(
    resolved: &[(ChunkCoord, Arc<ChunkData>)],
    coord: ChunkCoord,
) -> Option<&ChunkData> {
    let key = (coord.x, coord.y, coord.z);
    resolved
        .binary_search_by_key(&key, |(c, _)| (c.x, c.y, c.z))
        .ok()
        .map(|idx| resolved[idx].1.as_ref())
}

#[inline]
fn dirty_voxel_bounds(resolved: &[(ChunkCoord, Arc<ChunkData>)]) -> ([i128; 3], [i128; 3]) {
    let mut min_v = [i128::MAX; 3];
    let mut max_v = [i128::MIN; 3];
    for &(coord, _) in resolved {
        if let Some([cx0, cy0, cz0]) = coord.origin_voxel() {
            let x0 = i128::from(cx0);
            let y0 = i128::from(cy0);
            let z0 = i128::from(cz0);
            min_v[0] = min_v[0].min(x0);
            min_v[1] = min_v[1].min(y0);
            min_v[2] = min_v[2].min(z0);
            max_v[0] = max_v[0].max(x0 + 31);
            max_v[1] = max_v[1].max(y0 + 31);
            max_v[2] = max_v[2].max(z0 + 31);
        }
    }
    (min_v, max_v)
}

#[inline]
fn box_overlaps_dirty_chunks(
    resolved: &[(ChunkCoord, Arc<ChunkData>)],
    box_min: [i128; 3],
    box_max: [i128; 3],
) -> bool {
    resolved.iter().any(|&(coord, _)| {
        let Some([cx0, cy0, cz0]) = coord.origin_voxel() else {
            return false;
        };
        let x0 = i128::from(cx0);
        let y0 = i128::from(cy0);
        let z0 = i128::from(cz0);
        x0 <= box_max[0]
            && x0 + 31 >= box_min[0]
            && y0 <= box_max[1]
            && y0 + 31 >= box_min[1]
            && z0 <= box_max[2]
            && z0 + 31 >= box_min[2]
    })
}

#[inline]
fn transition_slab_voxel_bounds(
    lod_origin: [i64; 3],
    lod_level: u8,
    face: TransitionFace,
) -> ([i128; 3], [i128; 3]) {
    let fine_step = 1_i128 << (lod_level - 1);
    let edge_l0 = 64 * fine_step;
    let (uv_lo, uv_hi) = if lod_level == 1 {
        (-2 * fine_step, edge_l0 + 2 * fine_step)
    } else {
        (0, edge_l0)
    };
    let (w_lo, w_hi) = if lod_level == 1 {
        (-fine_step, fine_step)
    } else {
        (0, 0)
    };
    let ox = i128::from(lod_origin[0]);
    let oy = i128::from(lod_origin[1]);
    let oz = i128::from(lod_origin[2]);
    match face {
        TransitionFace::NegX => (
            [ox + w_lo, oy + uv_lo, oz + uv_lo],
            [ox + w_hi, oy + uv_hi, oz + uv_hi],
        ),
        TransitionFace::PosX => (
            [ox + edge_l0 + w_lo, oy + uv_lo, oz + uv_lo],
            [ox + edge_l0 + w_hi, oy + uv_hi, oz + uv_hi],
        ),
        TransitionFace::NegY => (
            [ox + uv_lo, oy + w_lo, oz + uv_lo],
            [ox + uv_hi, oy + w_hi, oz + uv_hi],
        ),
        TransitionFace::PosY => (
            [ox + uv_lo, oy + edge_l0 + w_lo, oz + uv_lo],
            [ox + uv_hi, oy + edge_l0 + w_hi, oz + uv_hi],
        ),
        TransitionFace::NegZ => (
            [ox + uv_lo, oy + uv_lo, oz + w_lo],
            [ox + uv_hi, oy + uv_hi, oz + w_hi],
        ),
        TransitionFace::PosZ => (
            [ox + uv_lo, oy + uv_lo, oz + edge_l0 + w_lo],
            [ox + uv_hi, oy + uv_hi, oz + edge_l0 + w_hi],
        ),
    }
}

struct OverlayL0Sampler<'a> {
    resolved: &'a [(ChunkCoord, Arc<ChunkData>)],
    dirty_min_v: [i128; 3],
    dirty_max_v: [i128; 3],
    last_chunk: Option<(ChunkCoord, Option<&'a ChunkData>)>,
    procedural: ProceduralL0Sampler<'a>,
}

impl<'a> OverlayL0Sampler<'a> {
    #[inline]
    fn new(
        resolved: &'a [(ChunkCoord, Arc<ChunkData>)],
        procedural: ProceduralL0Sampler<'a>,
    ) -> Self {
        let (dirty_min_v, dirty_max_v) = dirty_voxel_bounds(resolved);
        Self {
            resolved,
            dirty_min_v,
            dirty_max_v,
            last_chunk: None,
            procedural,
        }
    }

    #[inline]
    fn sample_procedural_only(&mut self, wx: i128, wy: i128, wz: i128) -> NaturalSample {
        self.procedural.sample_natural(wx, wy, wz)
    }

    #[inline]
    fn sample_natural(&mut self, wx: i128, wy: i128, wz: i128) -> NaturalSample {
        if wx < self.dirty_min_v[0]
            || wx > self.dirty_max_v[0]
            || wy < self.dirty_min_v[1]
            || wy > self.dirty_max_v[1]
            || wz < self.dirty_min_v[2]
            || wz > self.dirty_max_v[2]
        {
            return self.procedural.sample_natural(wx, wy, wz);
        }
        if self.resolved.len() == 1 {
            let local = LocalPos::new(
                (wx - self.dirty_min_v[0]) as u8,
                (wy - self.dirty_min_v[1]) as u8,
                (wz - self.dirty_min_v[2]) as u8,
            )
            .expect("单脏块包围盒内局部体素坐标必合法");
            return self.resolved[0].1.get(local.index()).natural;
        }
        if let (Ok(ix), Ok(iy), Ok(iz)) = (i64::try_from(wx), i64::try_from(wy), i64::try_from(wz))
        {
            let coord = ChunkCoord::from_world_voxel(ix, iy, iz);
            let chunk_opt = match self.last_chunk {
                Some((last_c, cached)) if last_c == coord => cached,
                _ => {
                    let found = find_resolved_chunk(self.resolved, coord);
                    self.last_chunk = Some((coord, found));
                    found
                }
            };
            if let Some(chunk) = chunk_opt {
                let local = LocalPos::from_world_voxel(ix, iy, iz);
                return chunk.get(local.index()).natural;
            }
        }
        self.procedural.sample_natural(wx, wy, wz)
    }
}

fn apply_natural_overlay(
    lod: LodCoord,
    lod_origin: [i64; 3],
    resolved: &[(ChunkCoord, Arc<ChunkData>)],
    densities: &mut [u8],
    materials: &mut [NaturalId],
) {
    if resolved.is_empty() {
        return;
    }
    let step = 1_i128 << lod.level;
    let halo_ox = i128::from(lod_origin[0]) - (HALO as i128) * step;
    let halo_oy = i128::from(lod_origin[1]) - (HALO as i128) * step;
    let halo_oz = i128::from(lod_origin[2]) - (HALO as i128) * step;

    for &(chunk_coord, ref chunk) in resolved {
        let Some(c_origin) = chunk_coord.origin_voxel() else {
            continue;
        };
        let axis_range = |c0: i64, h0: i128| -> (usize, usize) {
            let c0 = i128::from(c0);
            let f_lo = (c0 - h0 + step - 1).div_euclid(step).max(0);
            let f_hi = (c0 + 31 - h0).div_euclid(step).min(FIELD_EDGE as i128 - 1);
            if f_lo > f_hi {
                (1, 0)
            } else {
                (f_lo as usize, f_hi as usize)
            }
        };
        let (fx_lo, fx_hi) = axis_range(c_origin[0], halo_ox);
        let (fy_lo, fy_hi) = axis_range(c_origin[1], halo_oy);
        let (fz_lo, fz_hi) = axis_range(c_origin[2], halo_oz);
        if fx_lo > fx_hi || fy_lo > fy_hi || fz_lo > fz_hi {
            continue;
        }
        let cx0 = i128::from(c_origin[0]);
        let cy0 = i128::from(c_origin[1]);
        let cz0 = i128::from(c_origin[2]);

        for fz in fz_lo..=fz_hi {
            let lz = (halo_oz + fz as i128 * step - cz0) as u8;
            let z_off = fz * FIELD_EDGE * FIELD_EDGE;
            for fy in fy_lo..=fy_hi {
                let ly = (halo_oy + fy as i128 * step - cy0) as u8;
                let row = z_off + fy * FIELD_EDGE;
                for fx in fx_lo..=fx_hi {
                    let lx = (halo_ox + fx as i128 * step - cx0) as u8;
                    let local = LocalPos::new(lx, ly, lz).expect("命中范围内的局部体素坐标必合法");
                    let s = chunk.get(local.index()).natural;
                    let dst = row + fx;
                    densities[dst] = s.density();
                    materials[dst] = if s.is_inside() {
                        s.material()
                    } else {
                        NaturalId(0)
                    };
                }
            }
        }
    }
}

#[inline]
fn brick_cell_overlap(
    base_cell: i128,
    brick_axis: u8,
    cells_per_brick: usize,
    edge: usize,
) -> (i128, usize, usize) {
    let f0 = base_cell + i128::from(brick_axis) * (cells_per_brick as i128);
    let lo = (0_i128).max(-f0) as usize;
    let hi = (cells_per_brick as i128).min(edge as i128 - f0).max(0) as usize;
    (f0, lo, hi)
}

fn fill_transition_slab_with_overlay(
    lod: LodCoord,
    lod_origin: [i64; 3],
    face: TransitionFace,
    sampler: &mut OverlayL0Sampler<'_>,
    surf_scratch: &mut SurfaceScratch,
) {
    if lod.level == 0 {
        return;
    }
    let fine_level = lod.level - 1;
    let fine_step = 1_i128 << fine_level;
    let origin_l0 = [
        i128::from(lod_origin[0]),
        i128::from(lod_origin[1]),
        i128::from(lod_origin[2]),
    ];
    surf_scratch.fill_transition_slab_shared_l0(face, fine_level, |dx, dy, dz| {
        let wx = origin_l0[0] + i128::from(dx) * fine_step;
        let wy = origin_l0[1] + i128::from(dy) * fine_step;
        let wz = origin_l0[2] + i128::from(dz) * fine_step;
        sampler.sample_natural(wx, wy, wz)
    });
}

fn fill_transition_slab_procedural(
    lod: LodCoord,
    lod_origin: [i64; 3],
    face: TransitionFace,
    sampler: &mut OverlayL0Sampler<'_>,
    surf_scratch: &mut SurfaceScratch,
) {
    if lod.level == 0 {
        return;
    }
    let fine_level = lod.level - 1;
    let fine_step = 1_i128 << fine_level;
    let origin_l0 = [
        i128::from(lod_origin[0]),
        i128::from(lod_origin[1]),
        i128::from(lod_origin[2]),
    ];
    surf_scratch.fill_transition_slab_shared_l0(face, fine_level, |dx, dy, dz| {
        let wx = origin_l0[0] + i128::from(dx) * fine_step;
        let wy = origin_l0[1] + i128::from(dy) * fine_step;
        let wz = origin_l0[2] + i128::from(dz) * fine_step;
        sampler.sample_procedural_only(wx, wy, wz)
    });
}

fn apply_block_chunk(
    lod: LodCoord,
    lod_origin: [i64; 3],
    chunk_coord: ChunkCoord,
    chunk: &ChunkData,
    blocks: &mut [BlockId],
    center_has_blocks: &mut bool,
    halo_has_blocks: &mut bool,
) {
    let Some(c_origin) = chunk_coord.origin_voxel() else {
        return;
    };
    let step = 1_usize << lod.level;
    let step_i = step as i128;
    let threshold = block_threshold_for_level(lod.level);

    let base_mx = (i128::from(c_origin[0]) - i128::from(lod_origin[0])).div_euclid(step_i)
        + BLOCK_HALO as i128;
    let base_my = (i128::from(c_origin[1]) - i128::from(lod_origin[1])).div_euclid(step_i)
        + BLOCK_HALO as i128;
    let base_mz = (i128::from(c_origin[2]) - i128::from(lod_origin[2])).div_euclid(step_i)
        + BLOCK_HALO as i128;

    let mut blk_buf = [BlockId(0); BRICK_VOLUME];
    let mut counts = MaterialVoteCounter::default();

    if step > BRICK_EDGE_USIZE {
        let cells_per_chunk = (voxel::CHUNK_EDGE_USIZE / step).max(1);
        let bricks_per_cell = (step / BRICK_EDGE_USIZE) as u8;
        for cz in 0..cells_per_chunk {
            let mz_i = base_mz + cz as i128;
            if !(0..BLOCK_EDGE as i128).contains(&mz_i) {
                continue;
            }
            let mz = mz_i as usize;
            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
            for cy in 0..cells_per_chunk {
                let my_i = base_my + cy as i128;
                if !(0..BLOCK_EDGE as i128).contains(&my_i) {
                    continue;
                }
                let my = my_i as usize;
                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                for cx in 0..cells_per_chunk {
                    let mx_i = base_mx + cx as i128;
                    if !(0..BLOCK_EDGE as i128).contains(&mx_i) {
                        continue;
                    }
                    let mx = mx_i as usize;
                    let mut total = 0_u16;
                    counts.clear();
                    for bz_off in 0..bricks_per_cell {
                        let bz = (cz as u8) * bricks_per_cell + bz_off;
                        for by_off in 0..bricks_per_cell {
                            let by = (cy as u8) * bricks_per_cell + by_off;
                            for bx_off in 0..bricks_per_cell {
                                let bx = (cx as u8) * bricks_per_cell + bx_off;
                                let brick = BrickIndex::from_coords(bx, by, bz)
                                    .expect("Brick 坐标位于 0..4 合法范围内");
                                match chunk.block_brick(brick) {
                                    BrickView::Uniform(BlockId(0)) => {}
                                    BrickView::Uniform(block) => {
                                        total = total.saturating_add(BRICK_VOLUME as u16);
                                        counts.add_weighted(block.0, BRICK_VOLUME as u32);
                                    }
                                    BrickView::Mixed(mixed) => {
                                        if mixed.mask().is_empty() {
                                            continue;
                                        }
                                        mixed.decode_into(&mut blk_buf);
                                        for &b in &blk_buf {
                                            if b.0 != 0 {
                                                total = total.saturating_add(1);
                                                counts.add(b.0);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if total >= threshold {
                        blocks[row + mx] = BlockId(counts.majority_id());
                        *halo_has_blocks = true;
                        if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                            *center_has_blocks = true;
                        }
                    }
                }
            }
        }
        return;
    }

    let cells_per_brick = BRICK_EDGE_USIZE / step;

    for bz in 0..BRICKS_PER_AXIS {
        let (mz0, cz_lo, cz_hi) = brick_cell_overlap(base_mz, bz, cells_per_brick, BLOCK_EDGE);
        if cz_lo >= cz_hi {
            continue;
        }
        for by in 0..BRICKS_PER_AXIS {
            let (my0, cy_lo, cy_hi) = brick_cell_overlap(base_my, by, cells_per_brick, BLOCK_EDGE);
            if cy_lo >= cy_hi {
                continue;
            }
            for bx in 0..BRICKS_PER_AXIS {
                let (mx0, cx_lo, cx_hi) =
                    brick_cell_overlap(base_mx, bx, cells_per_brick, BLOCK_EDGE);
                if cx_lo >= cx_hi {
                    continue;
                }
                let brick =
                    BrickIndex::from_coords(bx, by, bz).expect("Brick 坐标位于 0..4 合法范围内");

                match chunk.block_brick(brick) {
                    BrickView::Uniform(BlockId(0)) => {}
                    BrickView::Uniform(block) => {
                        *halo_has_blocks = true;
                        for cz in cz_lo..cz_hi {
                            let mz = (mz0 + cz as i128) as usize;
                            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
                            for cy in cy_lo..cy_hi {
                                let my = (my0 + cy as i128) as usize;
                                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                                for cx in cx_lo..cx_hi {
                                    let mx = (mx0 + cx as i128) as usize;
                                    blocks[row + mx] = block;
                                    if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                                        *center_has_blocks = true;
                                    }
                                }
                            }
                        }
                    }
                    BrickView::Mixed(mixed) => {
                        if mixed.mask().is_empty() {
                            continue;
                        }
                        mixed.decode_into(&mut blk_buf);
                        for cz in cz_lo..cz_hi {
                            let mz = (mz0 + cz as i128) as usize;
                            let lz0 = cz * step;
                            let z_in = (1..BLOCK_EDGE - 1).contains(&mz);
                            for cy in cy_lo..cy_hi {
                                let my = (my0 + cy as i128) as usize;
                                let ly0 = cy * step;
                                let yz_in = z_in && (1..BLOCK_EDGE - 1).contains(&my);
                                let row = my * BLOCK_EDGE + mz * BLOCK_EDGE2;
                                for cx in cx_lo..cx_hi {
                                    let mx = (mx0 + cx as i128) as usize;
                                    let lx0 = cx * step;

                                    let mut total = 0_u16;
                                    counts.clear();
                                    for sz in lz0..lz0 + step {
                                        let z_off = sz * BRICK_EDGE2_USIZE;
                                        for sy in ly0..ly0 + step {
                                            let s_row = z_off + sy * BRICK_EDGE_USIZE;
                                            for sx in lx0..lx0 + step {
                                                let id = blk_buf[s_row + sx].0;
                                                if id != 0 {
                                                    total += 1;
                                                    counts.add(id);
                                                }
                                            }
                                        }
                                    }

                                    if total >= threshold {
                                        blocks[row + mx] = BlockId(counts.majority_id());
                                        *halo_has_blocks = true;
                                        if yz_in && (1..BLOCK_EDGE - 1).contains(&mx) {
                                            *center_has_blocks = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
