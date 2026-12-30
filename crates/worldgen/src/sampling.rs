use voxel::{
    CHUNK_EDGE, CHUNK_EDGE_USIZE, ChunkCoord, ChunkData, LiquidId, LodCoord, NaturalId,
    NaturalSample, VoxelSample,
};

use super::{
    COARSE_EDGE, COARSE_STEP, FIELD_EDGE, FIELD_EDGE2, LazyVolumeEval, TerrainGenerator,
    TerrainPreset, WATER_ID, WorldgenScratch, classify_material, encode_distance_f32,
    noise::{
        CAVE_MAX_REL_Y, CAVE_MIN_REL_Y, eval_cave_raw, eval_cave_raw_above_neg2,
        sample_coarse_trilinear, sample_l0_cave_grid,
    },
    presets::{
        classify_preset_3d_local, fill_epic_overworld_lod_halo, generate_epic_overworld_chunk,
        sample_preset_3d_natural, sample_preset_3d_voxel, try_classify_preset_3d_analytic,
    },
    water_sample,
};

#[inline]
fn active_box_bubble_cap(
    wx: i128,
    wy: i128,
    wz: i128,
    min_v: [i128; 3],
    max_excl_v: [i128; 3],
) -> f32 {
    let dx = (wx - min_v[0]).min(max_excl_v[0] - 1 - wx);
    let dy = (wy - min_v[1]).min(max_excl_v[1] - 1 - wy);
    let dz = (wz - min_v[2]).min(max_excl_v[2] - 1 - wz);
    dx.min(dy).min(dz) as f32 - 4.0
}

#[inline]
fn simplify_lazy_for_box(
    lazy: Option<LazyVolumeEval>,
    box_min: [i128; 3],
    box_max_incl: [i128; 3],
) -> Option<LazyVolumeEval> {
    let mut eval = lazy?;
    if let Some((active_min, active_max_excl)) = eval.active_box_voxels {
        let mut d_in_min = i128::MAX;
        let mut d_in_max = i128::MAX;
        for a in 0..3 {
            let lo = box_min[a];
            let hi = box_max_incl[a];
            let amin = active_min[a];
            let amax = active_max_excl[a] - 1;
            if amax < amin {
                eval.active_box_voxels = None;
                return Some(eval);
            }
            let axis_min = (lo - amin).min(amax - hi);
            let best_w = (amin + amax).div_euclid(2).clamp(lo, hi);
            let axis_max = (best_w - amin).min(amax - best_w);
            d_in_min = d_in_min.min(axis_min);
            d_in_max = d_in_max.min(axis_max);
        }
        let b_min = d_in_min as f32 - 4.0;
        let b_max = d_in_max as f32 - 4.0;
        if b_min >= 2.0 {
            return None;
        }
        if b_max <= -2.0 {
            eval.active_box_voxels = None;
        }
    }
    Some(eval)
}

#[derive(Clone, Copy)]
struct HeightGridView<'a> {
    heights: &'a [f32; FIELD_EDGE2],
    inv_normals: &'a [f32; FIELD_EDGE2],
    halo_ox: i128,
    halo_oz: i128,
    shift: u8,
}

impl HeightGridView<'_> {
    #[inline]
    fn sample_if_aligned(&self, wx: i128, wz: i128) -> Option<(f32, f32)> {
        let mask = (1_i128 << self.shift) - 1;
        let dx = wx - self.halo_ox;
        let dz = wz - self.halo_oz;
        let span = (FIELD_EDGE as i128) << self.shift;
        if dx < 0 || dz < 0 || dx >= span || dz >= span || (dx & mask) != 0 || (dz & mask) != 0 {
            return None;
        }
        let fx = (dx >> self.shift) as usize;
        let fz = (dz >> self.shift) as usize;
        let col = fx + FIELD_EDGE * fz;
        Some((self.heights[col], self.inv_normals[col]))
    }
}

const HEIGHT_COL_CACHE_SIZE: usize = 64;
const CAVE_CELL_CACHE_SIZE: usize = 32;

#[inline]
fn height_cache_slot(wx: i128, wz: i128) -> usize {
    let x = wx as usize;
    let z = wz as usize;
    let hx = (x >> 1) ^ (x >> 4);
    let hz = (z >> 1) ^ (z >> 4);
    (hx.wrapping_mul(17) ^ hz) & (HEIGHT_COL_CACHE_SIZE - 1)
}

#[inline]
fn cave_cell_cache_slot(gx0: i128, gy0: i128, gz0: i128) -> usize {
    let x = (gx0 >> 2) as usize;
    let y = (gy0 >> 2) as usize;
    let z = (gz0 >> 2) as usize;
    (x ^ (y << 2) ^ (z << 4)) & (CAVE_CELL_CACHE_SIZE - 1)
}

#[derive(Clone, Copy)]
struct CaveGridView<'a> {
    grid: &'a [f32],
    cx0: i128,
    cy0: i128,
    cz0: i128,
    nx: usize,
    ny: usize,
    nz: usize,
}

impl CaveGridView<'_> {
    #[inline]
    fn sample_if_in_bounds(&self, wx: i128, wy: i128, wz: i128) -> Option<f32> {
        let gs = COARSE_STEP as i128;
        let max_x = self.cx0 + (self.nx as i128 - 1) * gs;
        let max_y = self.cy0 + (self.ny as i128 - 1) * gs;
        let max_z = self.cz0 + (self.nz as i128 - 1) * gs;
        if wx >= self.cx0
            && wx < max_x
            && wy >= self.cy0
            && wy < max_y
            && wz >= self.cz0
            && wz < max_z
        {
            Some(sample_l0_cave_grid(
                self.grid, self.cx0, self.cy0, self.cz0, self.nx, self.ny, wx, wy, wz,
            ))
        } else {
            None
        }
    }
}

/// 预计算的 4 格对齐 L0 洞穴缓存切片元信息（供 `ProceduralL0Sampler` 与构网过渡面二分复用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaveGridMeta {
    cx0: i128,
    cy0: i128,
    cz0: i128,
    nx: usize,
    ny: usize,
    nz: usize,
}

/// 轻量栈上程序化 L0 采样器（复用预计算 36×36 高度列与 4×4×4 洞穴格缓存，与 `sample_l0_voxel` 逐位一致）。
pub struct ProceduralL0Sampler<'a> {
    generator: &'a TerrainGenerator,
    height_grid: Option<HeightGridView<'a>>,
    cached_cols: [Option<(i128, i128, f32, f32)>; HEIGHT_COL_CACHE_SIZE],
    cave_grid: Option<CaveGridView<'a>>,
    cached_cave_cells: [Option<([i128; 3], [f32; 8])>; CAVE_CELL_CACHE_SIZE],
    lazy_volume: Option<LazyVolumeEval>,
}

impl<'a> ProceduralL0Sampler<'a> {
    #[inline]
    #[must_use]
    pub fn new(generator: &'a TerrainGenerator) -> Self {
        Self::with_views(generator, None, None)
    }

    /// 绑定 `fill_lod_halo_into` 已预建的 36×36 高度列与 4 格对齐洞穴缓存，避免过渡板条与粗边二分重复求值。
    #[inline]
    #[must_use]
    pub fn with_cave_cache(
        generator: &'a TerrainGenerator,
        scratch: &'a WorldgenScratch,
        cave_meta: Option<CaveGridMeta>,
    ) -> Self {
        let height_view = scratch.height_grid_meta.map(|meta| HeightGridView {
            heights: &scratch.heights,
            inv_normals: &scratch.inv_normals,
            halo_ox: meta.halo_ox,
            halo_oz: meta.halo_oz,
            shift: meta.shift,
        });
        let cave_view = cave_meta.map(|meta| CaveGridView {
            grid: &scratch.cave_l0_grid,
            cx0: meta.cx0,
            cy0: meta.cy0,
            cz0: meta.cz0,
            nx: meta.nx,
            ny: meta.ny,
            nz: meta.nz,
        });
        Self::with_views(generator, height_view, cave_view)
    }

    /// 绑定最近一次 `fill_lod_halo_*` 在 `scratch` 中缓存的高度列与 4 格对齐洞穴缓存。
    #[inline]
    #[must_use]
    pub fn from_scratch(generator: &'a TerrainGenerator, scratch: &'a WorldgenScratch) -> Self {
        Self::with_cave_cache(generator, scratch, scratch.cave_grid_meta)
    }

    /// 配置视觉惰性体积求值包络（与 `generate_chunk_with_lazy_volume` / `fill_lod_halo_with_lazy_volume` 逐位一致）。
    #[inline]
    #[must_use]
    pub const fn with_lazy_volume(mut self, lazy: Option<LazyVolumeEval>) -> Self {
        self.lazy_volume = lazy;
        self
    }

    #[inline]
    fn with_views(
        generator: &'a TerrainGenerator,
        height_grid: Option<HeightGridView<'a>>,
        cave_grid: Option<CaveGridView<'a>>,
    ) -> Self {
        Self {
            generator,
            height_grid,
            cached_cols: [None; HEIGHT_COL_CACHE_SIZE],
            cave_grid,
            cached_cave_cells: [None; CAVE_CELL_CACHE_SIZE],
            lazy_volume: None,
        }
    }

    #[inline]
    pub fn sample_natural(&mut self, wx: i128, wy: i128, wz: i128) -> NaturalSample {
        if self.generator.config.preset != TerrainPreset::ClassicHills {
            return sample_preset_3d_natural(
                self.generator.config.preset,
                self.generator.config.seed,
                self.generator.config.caves,
                &self.generator.nz,
                [wx, wy, wz],
                self.lazy_volume,
            )
            .0;
        }
        let base_i = i128::from(self.generator.config.base_height);
        let rel_y = (wy - base_i) as f32 + 0.5;
        if rel_y >= self.generator.max_relief + 2.5 * self.generator.max_normalizer {
            return NaturalSample::AIR;
        }
        let bubble_cap = self.lazy_volume.and_then(|lazy| {
            lazy.active_box_voxels
                .map(|(min_v, max_excl_v)| active_box_bubble_cap(wx, wy, wz, min_v, max_excl_v))
        });
        let rock_depth_voxels = match self.lazy_volume {
            None => 4.0,
            Some(lazy) => (lazy.surface_band_voxels + 2.0).max(4.0),
        };
        let deep_below =
            rel_y <= -self.generator.max_relief - rock_depth_voxels * self.generator.max_normalizer;
        let in_cave_y =
            self.generator.config.caves && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
        if deep_below
            && (!in_cave_y || (self.lazy_volume.is_some() && bubble_cap.is_none_or(|b| b <= -2.0)))
        {
            return NaturalSample::from_density(0, self.generator.nz.rock);
        }

        let (terrain_dist, inv_norm) = if deep_below {
            (-4.0_f32, 1.0_f32)
        } else {
            let (rel_h, inv_n) = if let Some((h, n)) = self
                .height_grid
                .and_then(|grid| grid.sample_if_aligned(wx, wz))
            {
                (h, n)
            } else {
                let slot = height_cache_slot(wx, wz);
                match self.cached_cols[slot] {
                    Some((cx, cz, ch, cn)) if cx == wx && cz == wz => (ch, cn),
                    _ => {
                        let (ch, cn) = self.generator.eval_height_at_i128(wx, wz);
                        self.cached_cols[slot] = Some((wx, wz, ch, cn));
                        (ch, cn)
                    }
                }
            };
            ((rel_y - rel_h) * inv_n, inv_n)
        };

        if terrain_dist >= 2.0 {
            return NaturalSample::AIR;
        }

        let mut dist = terrain_dist;
        if in_cave_y {
            let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
            let eff_roof_cap = match self.lazy_volume {
                Some(lazy) => {
                    let band_cap = if deep_below {
                        -2.0
                    } else {
                        terrain_dist + lazy.surface_band_voxels
                    };
                    let lazy_cap = match bubble_cap {
                        Some(b) => band_cap.max(b),
                        None => band_cap,
                    };
                    roof_cap.min(lazy_cap)
                }
                None => roof_cap,
            };
            if terrain_dist < eff_roof_cap && eff_roof_cap > -2.0 {
                let cave_dist = self.eval_cave_cached(wx, wy, wz);
                dist = dist.max(cave_dist.min(eff_roof_cap));
            }
        }

        let density = encode_distance_f32(dist);
        if density < NaturalSample::SURFACE {
            let mat = if deep_below || terrain_dist <= -3.5 {
                self.generator.nz.rock
            } else {
                let sea_i = i128::from(self.generator.config.sea_level);
                let rel_sea_y = (wy - sea_i) as f32 + 0.5;
                classify_material(
                    &self.generator.nz,
                    terrain_dist,
                    rel_sea_y,
                    inv_norm,
                    in_cave_y && dist > terrain_dist + 0.01,
                )
            };
            NaturalSample::from_density(density, mat)
        } else {
            NaturalSample::from_density(density, self.generator.nz.rock)
        }
    }

    #[inline]
    fn eval_cave_cached(&mut self, wx: i128, wy: i128, wz: i128) -> f32 {
        if let Some(view) = self.cave_grid
            && let Some(val) = view.sample_if_in_bounds(wx, wy, wz)
        {
            return val;
        }
        let gs = COARSE_STEP as i128;
        let gx0 = wx.div_euclid(gs) * gs;
        let gy0 = wy.div_euclid(gs) * gs;
        let gz0 = wz.div_euclid(gs) * gs;
        let fx = (wx - gx0) as f32 * (1.0 / COARSE_STEP as f32);
        let fy = (wy - gy0) as f32 * (1.0 / COARSE_STEP as f32);
        let fz = (wz - gz0) as f32 * (1.0 / COARSE_STEP as f32);

        let slot = cave_cell_cache_slot(gx0, gy0, gz0);
        let vals = match self.cached_cave_cells[slot] {
            Some((key, cached)) if key == [gx0, gy0, gz0] => cached,
            _ => {
                let seed = self.generator.config.seed;
                let v = [
                    eval_cave_raw(seed, gx0, gy0, gz0),
                    eval_cave_raw(seed, gx0 + gs, gy0, gz0),
                    eval_cave_raw(seed, gx0, gy0 + gs, gz0),
                    eval_cave_raw(seed, gx0 + gs, gy0 + gs, gz0),
                    eval_cave_raw(seed, gx0, gy0, gz0 + gs),
                    eval_cave_raw(seed, gx0 + gs, gy0, gz0 + gs),
                    eval_cave_raw(seed, gx0, gy0 + gs, gz0 + gs),
                    eval_cave_raw(seed, gx0 + gs, gy0 + gs, gz0 + gs),
                ];
                self.cached_cave_cells[slot] = Some(([gx0, gy0, gz0], v));
                v
            }
        };

        let x00 = if fx > 0.0 {
            vals[0] + fx * (vals[1] - vals[0])
        } else {
            vals[0]
        };
        let x10 = if fx > 0.0 {
            vals[2] + fx * (vals[3] - vals[2])
        } else {
            vals[2]
        };
        let x01 = if fx > 0.0 {
            vals[4] + fx * (vals[5] - vals[4])
        } else {
            vals[4]
        };
        let x11 = if fx > 0.0 {
            vals[6] + fx * (vals[7] - vals[6])
        } else {
            vals[6]
        };
        let y0 = if fy > 0.0 {
            x00 + fy * (x10 - x00)
        } else {
            x00
        };
        let y1 = if fy > 0.0 {
            x01 + fy * (x11 - x01)
        } else {
            x01
        };
        if fz > 0.0 { y0 + fz * (y1 - y0) } else { y0 }
    }
}

/// `36³` 有效 L0 边带填充分类结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LodHaloFill {
    /// 纯天空/深岩解析或高度柱早退（当 `fill_uniform == false` 时未写入缓冲）。
    EmptyNoBuffers,
    /// 已写入 `36³` 缓冲但整块无符号穿越；布尔值为粗块侧是否为空气（`true` 为纯空气）。
    EmptyWithBuffers(bool),
    /// 包含表面（存在符号穿越）。
    HasSurface,
}

impl TerrainGenerator {
    #[must_use]
    pub fn generate_chunk(&self, coord: ChunkCoord) -> ChunkData {
        let mut scratch = WorldgenScratch::default();
        self.generate_chunk_with(coord, &mut scratch)
    }

    /// 复用工作缓冲生成确定性 32³ Chunk。
    #[must_use]
    pub fn generate_chunk_with(
        &self,
        coord: ChunkCoord,
        scratch: &mut WorldgenScratch,
    ) -> ChunkData {
        self.generate_chunk_impl(coord, None, scratch)
    }

    /// 复用工作缓冲生成带视觉惰性体积包络（`LazyVolumeEval`）的 32³ 视觉 Chunk，
    /// 与 `fill_lod_halo_with_lazy_volume` 及 `ProceduralL0Sampler::with_lazy_volume` 逐位一致。
    #[must_use]
    pub fn generate_chunk_with_lazy_volume(
        &self,
        coord: ChunkCoord,
        lazy: LazyVolumeEval,
        scratch: &mut WorldgenScratch,
    ) -> ChunkData {
        self.generate_chunk_impl(coord, Some(lazy), scratch)
    }

    fn generate_chunk_impl(
        &self,
        coord: ChunkCoord,
        lazy_volume: Option<LazyVolumeEval>,
        scratch: &mut WorldgenScratch,
    ) -> ChunkData {
        let Some([ox, oy, oz]) = coord.origin_voxel() else {
            return ChunkData::uniform(VoxelSample::AIR);
        };
        let ox_i128 = i128::from(ox);
        let oy_i128 = i128::from(oy);
        let oz_i128 = i128::from(oz);
        let span_m1 = i128::from(CHUNK_EDGE) - 1;
        let eff_lazy = simplify_lazy_for_box(
            lazy_volume,
            [ox_i128, oy_i128, oz_i128],
            [ox_i128 + span_m1, oy_i128 + span_m1, oz_i128 + span_m1],
        );

        if self.config.preset != TerrainPreset::ClassicHills {
            return self.generate_preset_3d_chunk(
                [ox_i128, oy_i128, oz_i128],
                [ox_i128 + span_m1, oy_i128 + span_m1, oz_i128 + span_m1],
                eff_lazy,
            );
        }

        if eff_lazy.is_none()
            && let Some(uniform) = self.coarse_uniform_chunk(oy)
        {
            return ChunkData::uniform(uniform);
        }

        let base_i128 = i128::from(self.config.base_height);
        let sea_i128 = i128::from(self.config.sea_level);
        let max_y_i128 = oy_i128 + span_m1;
        let rel_min_y = (oy_i128 - base_i128) as f32 + 0.5;
        let rel_max_y = (max_y_i128 - base_i128) as f32 + 0.5;

        if rel_min_y >= self.max_relief + 2.5 * self.max_normalizer {
            if oy >= self.config.sea_level {
                return ChunkData::uniform(VoxelSample::AIR);
            }
            if oy_i128 + i128::from(CHUNK_EDGE) <= sea_i128 {
                return ChunkData::uniform(water_sample());
            }
        }

        let rock_depth_voxels = match eff_lazy {
            None => 4.0,
            Some(lazy) => (lazy.surface_band_voxels + 2.0).max(4.0),
        };
        if let Some(lazy) = eff_lazy
            && lazy.active_box_voxels.is_none()
            && rel_max_y <= -self.max_relief - rock_depth_voxels * self.max_normalizer
        {
            return ChunkData::uniform(self.rock_sample());
        }

        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;
        let deep_below_surface =
            rel_max_y <= -self.max_relief - rock_depth_voxels * self.max_normalizer;

        let (min_rel_h, max_rel_h, max_norm) = if deep_below_surface {
            (-self.max_relief, self.max_relief, self.max_normalizer)
        } else {
            self.eval_height_columns(ox, oz, scratch)
        };

        // 局部 32x32 地表完全低于当前块：纯天空或纯海水。
        if !deep_below_surface && rel_min_y >= max_rel_h + 2.5 * max_norm {
            if oy >= self.config.sea_level {
                return ChunkData::uniform(VoxelSample::AIR);
            }
            if oy_i128 + i128::from(CHUNK_EDGE) <= sea_i128 {
                return ChunkData::uniform(water_sample());
            }
        }

        // 局部地表远高于当前块且不与洞穴带或活动壳层/表面细节带相交：O(1) 深岩快路径。
        if let Some(lazy) = eff_lazy {
            if lazy.active_box_voxels.is_none()
                && rel_max_y <= min_rel_h - rock_depth_voxels * self.max_normalizer
            {
                return ChunkData::uniform(self.rock_sample());
            }
        } else if !in_cave_band && (deep_below_surface || rel_max_y <= min_rel_h - 4.0 * max_norm) {
            return ChunkData::uniform(self.rock_sample());
        }

        let mut cave_active = false;
        if in_cave_band {
            let (c_min, c_max) = self.eval_cave_coarse(ox, oy, oz, scratch);
            if deep_below_surface || rel_max_y <= min_rel_h - 4.0 * self.max_normalizer {
                if c_max <= -2.2 {
                    return ChunkData::uniform(self.rock_sample());
                }
                if c_min >= 2.2 && eff_lazy.is_none() {
                    return ChunkData::uniform(VoxelSample::AIR);
                }
            }
            cave_active = c_max > -2.2;
        }

        let sea_i = self.config.sea_level;
        let nz_rock = self.nz.rock;

        if deep_below_surface {
            return ChunkData::from_fn(|index| {
                let [lx, ly, lz] = index.coords();
                let wx = ox_i128 + i128::from(lx);
                let wy = oy + i64::from(ly);
                let wz = oz_i128 + i128::from(lz);
                let rel_y = (i128::from(wy) - base_i128) as f32 + 0.5;
                let dist = if cave_active && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y) {
                    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                    let eff_roof_cap = match eff_lazy {
                        Some(lazy) => {
                            let bubble_cap =
                                lazy.active_box_voxels.map_or(-2.0, |(min_v, max_v)| {
                                    active_box_bubble_cap(wx, i128::from(wy), wz, min_v, max_v)
                                });
                            roof_cap.min((-2.0_f32).max(bubble_cap))
                        }
                        None => roof_cap,
                    };
                    if eff_roof_cap > -2.0 {
                        let cave_dist =
                            sample_coarse_trilinear(&scratch.cave_coarse, COARSE_EDGE, lx, ly, lz);
                        (-4.0_f32).max(cave_dist.min(eff_roof_cap))
                    } else {
                        -4.0
                    }
                } else {
                    -4.0
                };
                VoxelSample {
                    natural: NaturalSample::from_density(encode_distance_f32(dist), nz_rock),
                    ..VoxelSample::AIR
                }
            });
        }

        let nz = self.nz;
        ChunkData::from_fn(|index| {
            let [lx, ly, lz] = index.coords();
            let col = usize::from(lx) + CHUNK_EDGE_USIZE * usize::from(lz);
            let rel_h = scratch.heights[col];
            let inv_norm = scratch.inv_normals[col];
            let wx = ox_i128 + i128::from(lx);
            let wy = oy + i64::from(ly);
            let wy_i128 = i128::from(wy);
            let wz = oz_i128 + i128::from(lz);
            let rel_y = (wy_i128 - base_i128) as f32 + 0.5;
            let terrain_dist = (rel_y - rel_h) * inv_norm;

            let mut dist = terrain_dist;
            if cave_active && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y) {
                let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                let eff_roof_cap = match eff_lazy {
                    Some(lazy) => {
                        let band_cap = terrain_dist + lazy.surface_band_voxels;
                        let lazy_cap = match lazy.active_box_voxels {
                            Some((min_v, max_v)) => {
                                band_cap.max(active_box_bubble_cap(wx, wy_i128, wz, min_v, max_v))
                            }
                            None => band_cap,
                        };
                        roof_cap.min(lazy_cap)
                    }
                    None => roof_cap,
                };
                if terrain_dist < eff_roof_cap && eff_roof_cap > -2.0 {
                    let cave_dist =
                        sample_coarse_trilinear(&scratch.cave_coarse, COARSE_EDGE, lx, ly, lz);
                    dist = dist.max(cave_dist.min(eff_roof_cap));
                }
            }

            let density = encode_distance_f32(dist);
            let rel_sea_y = (wy_i128 - sea_i128) as f32 + 0.5;
            let mat = classify_material(
                &nz,
                terrain_dist,
                rel_sea_y,
                inv_norm,
                cave_active && dist > terrain_dist + 0.01,
            );
            let natural = NaturalSample::from_density(density, mat);
            let liquid = if !natural.is_inside() && wy < sea_i && terrain_dist > -1.0 {
                WATER_ID
            } else {
                LiquidId(0)
            };
            VoxelSample {
                natural,
                liquid,
                ..VoxelSample::AIR
            }
        })
    }

    /// 统一填充 `L0..=L4` 的 `36³` 共享有效 L0 符号边带（供构网层与脏块叠加层直接消费，零 `mesher` 依赖）。
    ///
    /// 每个格点 `(fx, fy, fz)` 直接取世界 L0 整数坐标 `origin + (f - 2) * step` 的精确程序化 L0 样本，
    /// 从源头保证跨层级共享角点逐位同号且与编辑覆写路径同源。
    pub fn fill_lod_halo_into(
        &self,
        lod: LodCoord,
        scratch: &mut WorldgenScratch,
        densities: &mut [u8],
        materials: &mut [NaturalId],
        fill_uniform: bool,
        has_transitions: bool,
    ) -> (LodHaloFill, Option<CaveGridMeta>) {
        self.fill_lod_halo_with_lazy_volume(
            lod,
            None,
            scratch,
            densities,
            materials,
            fill_uniform,
            has_transitions,
        )
    }

    /// 带可选统一连续视觉惰性体积包络（`LazyVolumeEval`）的 `36³` 边带填充入口。
    ///
    /// 保证全 6 个方向、全部粗边二分点与 `1:2` Transvoxel 过渡面板条共享同一处处连续的标量场。
    #[expect(
        clippy::too_many_arguments,
        reason = "统一覆盖全量与惰性体积包络及预填/过渡余量选项，避免重复实现 36³ 边带逻辑"
    )]
    pub fn fill_lod_halo_with_lazy_volume(
        &self,
        lod: LodCoord,
        lazy_volume: Option<LazyVolumeEval>,
        scratch: &mut WorldgenScratch,
        densities: &mut [u8],
        materials: &mut [NaturalId],
        fill_uniform: bool,
        has_transitions: bool,
    ) -> (LodHaloFill, Option<CaveGridMeta>) {
        let vol = FIELD_EDGE2 * FIELD_EDGE;
        assert!(
            densities.len() >= vol && materials.len() >= vol,
            "36³ Halo 缓冲容量不足"
        );
        let mat_rock = self.palette.rock;
        let fill_solid_early = |dens: &mut [u8], mats: &mut [NaturalId]| {
            if fill_uniform {
                dens[..vol].fill(0);
                mats[..vol].fill(mat_rock);
            }
            (LodHaloFill::EmptyNoBuffers, None)
        };
        let fill_air_early = |dens: &mut [u8], mats: &mut [NaturalId]| {
            if fill_uniform {
                dens[..vol].fill(u8::MAX);
                mats[..vol].fill(NaturalId(0));
            }
            (LodHaloFill::EmptyNoBuffers, None)
        };

        scratch.height_grid_meta = None;
        scratch.cave_grid_meta = None;
        let Some([ox, oy, oz]) = lod.origin_voxel() else {
            return fill_air_early(densities, materials);
        };
        let step = i128::from(lod.step());
        let half_voxel = 0.5_f32;
        let halo_ox = i128::from(ox) - 2 * step;
        let halo_oy = i128::from(oy) - 2 * step;
        let halo_oz = i128::from(oz) - 2 * step;
        let max_span_off = (FIELD_EDGE as i128 - 1) * step;
        let eff_lazy = simplify_lazy_for_box(
            lazy_volume,
            [halo_ox, halo_oy, halo_oz],
            [
                halo_ox + max_span_off,
                halo_oy + max_span_off,
                halo_oz + max_span_off,
            ],
        );

        if self.config.preset != TerrainPreset::ClassicHills {
            return self.fill_preset_3d_lod_halo(
                [halo_ox, halo_oy, halo_oz],
                step,
                eff_lazy,
                densities,
                materials,
                fill_uniform,
            );
        }

        let base_i = i128::from(self.config.base_height);
        let sea_i = i128::from(self.config.sea_level);
        let min_y_i = halo_oy;
        let max_y_i = halo_oy + max_span_off;
        let rel_min_y = (min_y_i - base_i) as f32 + half_voxel;
        let rel_max_y = (max_y_i - base_i) as f32 + half_voxel;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let rock_depth_voxels = match eff_lazy {
            None => 4.0,
            Some(lazy) => (lazy.surface_band_voxels + 2.0).max(4.0),
        };
        let rock_margin = rock_depth_voxels * self.max_normalizer;
        let air_margin = 2.5 * self.max_normalizer;

        // 1. 解析全局高度早退：全部采用相对 base_height 的 i128 差值，消除大绝对高度下 f32 舍入失真。
        if rel_min_y >= self.max_relief + air_margin {
            return fill_air_early(densities, materials);
        }
        if let Some(lazy) = eff_lazy
            && lazy.active_box_voxels.is_none()
            && rel_max_y <= -self.max_relief - rock_margin
        {
            return fill_solid_early(densities, materials);
        }
        let deep_below_surface = rel_max_y <= -self.max_relief - rock_margin;
        if !in_cave_band && deep_below_surface {
            return fill_solid_early(densities, materials);
        }

        // 2. 局部 36×36 高度柱早退：统一采用解析全局斜率上界 `self.max_normalizer`，
        //    确保局部网格外推（含 1:2 过渡面半步余量）绝对保守不漏检。
        let sub_margin = if has_transitions && lod.level > 0 {
            let max_slope = (self.max_normalizer * self.max_normalizer - 1.0)
                .max(0.0)
                .sqrt();
            (step as f32) * 0.5 * max_slope
        } else {
            0.0
        };
        let (min_rel_h, max_rel_h, max_norm) = if deep_below_surface {
            (-self.max_relief, self.max_relief, self.max_normalizer)
        } else {
            let (min_rel_h, max_rel_h, _) = self
                .eval_height_columns_grid(halo_ox, halo_oz, step, half_voxel, FIELD_EDGE, scratch);
            scratch.height_grid_meta = Some(super::HeightGridMeta {
                halo_ox,
                halo_oz,
                shift: lod.level,
            });
            if rel_min_y >= max_rel_h + air_margin + sub_margin {
                return fill_air_early(densities, materials);
            }
            if let Some(lazy) = eff_lazy {
                if lazy.active_box_voxels.is_none()
                    && rel_max_y <= min_rel_h - rock_margin - sub_margin
                {
                    return fill_solid_early(densities, materials);
                }
            } else if !in_cave_band && rel_max_y <= min_rel_h - rock_margin - sub_margin {
                return fill_solid_early(densities, materials);
            }
            (min_rel_h, max_rel_h, self.max_normalizer)
        };

        // 3. 洞穴网格预处理：
        //    - 若全块（含过渡面半步余量）在洞穴带最底处仍处于地形 +2.0 空气区以上，洞穴不可能改变任何体素，跳过；
        //    - L0/L1 (step < 4)：预建对齐 4 格的 L0 洞穴子网格，与 `generate_chunk_with` 逐位一致；
        //    - L2..L4 (step >= 4)：每个粗格点天然是 4 的倍数，直接在非均匀区间内精确求值 `eval_cave_raw`。
        let mut cave_active = false;
        let mut cave_meta: Option<CaveGridMeta> = None;
        if in_cave_band {
            let cave_y_lo = base_i + CAVE_MIN_REL_Y.floor() as i128 - 1;
            let cave_y_hi = base_i + CAVE_MAX_REL_Y.ceil() as i128 + 1;
            let eff_y_lo = min_y_i.max(cave_y_lo);
            let eff_y_hi = max_y_i.min(cave_y_hi);
            let cave_below_air = deep_below_surface
                || ((eff_y_lo - base_i) as f32 + half_voxel)
                    < max_rel_h + 2.0 * max_norm + sub_margin;
            if eff_y_lo <= eff_y_hi && cave_below_air {
                if step < COARSE_STEP as i128 {
                    let gs = COARSE_STEP as i128;
                    let max_x_i = halo_ox + max_span_off;
                    let max_z_i = halo_oz + max_span_off;
                    let cx0 = halo_ox.div_euclid(gs) * gs;
                    let cx1 = max_x_i.div_euclid(gs) * gs + gs;
                    let cy0 = eff_y_lo.div_euclid(gs) * gs;
                    let cy1 = eff_y_hi.div_euclid(gs) * gs + gs;
                    let cz0 = halo_oz.div_euclid(gs) * gs;
                    let cz1 = max_z_i.div_euclid(gs) * gs + gs;
                    let nx = ((cx1 - cx0) / gs + 1) as usize;
                    let ny = ((cy1 - cy0) / gs + 1) as usize;
                    let nz = ((cz1 - cz0) / gs + 1) as usize;
                    let needed = nx * ny * nz;
                    if scratch.cave_l0_grid.len() < needed {
                        scratch.cave_l0_grid.resize(needed, -16.0);
                    }
                    let mut c_min = f32::INFINITY;
                    let mut c_max = f32::NEG_INFINITY;
                    for gz in 0..nz {
                        let wz = cz0 + gz as i128 * gs;
                        for gy in 0..ny {
                            let wy = cy0 + gy as i128 * gs;
                            let base_idx = nx * (gy + ny * gz);
                            for gx in 0..nx {
                                let wx = cx0 + gx as i128 * gs;
                                let dist = eval_cave_raw(self.config.seed, wx, wy, wz);
                                c_min = c_min.min(dist);
                                c_max = c_max.max(dist);
                                scratch.cave_l0_grid[base_idx + gx] = dist;
                            }
                        }
                    }
                    if deep_below_surface
                        || rel_max_y <= min_rel_h - 4.0 * self.max_normalizer - sub_margin
                    {
                        if c_max <= -2.2 {
                            return fill_solid_early(densities, materials);
                        }
                        if c_min >= 2.2 && eff_lazy.is_none() {
                            return fill_air_early(densities, materials);
                        }
                    }
                    cave_active = c_max > -2.2;
                    cave_meta = Some(CaveGridMeta {
                        cx0,
                        cy0,
                        cz0,
                        nx,
                        ny,
                        nz,
                    });
                } else {
                    cave_active = true;
                }
            }
        }
        scratch.cave_grid_meta = cave_meta;

        // 预计算垂直层坐标、海平相对高度、洞穴顶部包络与有效洞穴 fy 区间 `[cave_fy_lo, cave_fy_hi)`。
        let mut wys = [0_i128; FIELD_EDGE];
        let mut rel_ys = [0.0_f32; FIELD_EDGE];
        let mut rel_sea_ys = [0.0_f32; FIELD_EDGE];
        let mut roof_caps = [0.0_f32; FIELD_EDGE];
        let mut cave_fy_lo = FIELD_EDGE;
        let mut cave_fy_hi = 0_usize;
        for fy in 0..FIELD_EDGE {
            let wy = halo_oy + fy as i128 * step;
            let rel_y = (wy - base_i) as f32 + half_voxel;
            wys[fy] = wy;
            rel_ys[fy] = rel_y;
            rel_sea_ys[fy] = (wy - sea_i) as f32 + half_voxel;
            if cave_active && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y) {
                roof_caps[fy] = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                cave_fy_lo = cave_fy_lo.min(fy);
                cave_fy_hi = cave_fy_hi.max(fy + 1);
            }
        }

        let seed = self.config.seed;
        let mut or_acc = 0_u8;
        let mut and_acc = u8::MAX;

        if deep_below_surface {
            for fz in 0..FIELD_EDGE {
                let wz = halo_oz + fz as i128 * step;
                let z_off = fz * FIELD_EDGE2;
                for fy in 0..FIELD_EDGE {
                    let row = z_off + fy * FIELD_EDGE;
                    if fy < cave_fy_lo || fy >= cave_fy_hi {
                        and_acc = 0;
                        densities[row..row + FIELD_EDGE].fill(0);
                        materials[row..row + FIELD_EDGE].fill(mat_rock);
                        continue;
                    }
                    let wy = wys[fy];
                    let roof_cap = roof_caps[fy];
                    for fx in 0..FIELD_EDGE {
                        let wx = halo_ox + fx as i128 * step;
                        let eff_roof_cap = match eff_lazy {
                            Some(lazy) => {
                                let bubble_cap =
                                    lazy.active_box_voxels.map_or(-2.0, |(min_v, max_v)| {
                                        active_box_bubble_cap(wx, wy, wz, min_v, max_v)
                                    });
                                roof_cap.min((-2.0_f32).max(bubble_cap))
                            }
                            None => roof_cap,
                        };
                        if eff_roof_cap <= -2.0 {
                            and_acc = 0;
                            densities[row + fx] = 0;
                            materials[row + fx] = mat_rock;
                            continue;
                        }
                        let cave_opt = if let Some(meta) = cave_meta {
                            let val = sample_l0_cave_grid(
                                &scratch.cave_l0_grid,
                                meta.cx0,
                                meta.cy0,
                                meta.cz0,
                                meta.nx,
                                meta.ny,
                                wx,
                                wy,
                                wz,
                            );
                            (val > -2.0).then_some(val)
                        } else {
                            eval_cave_raw_above_neg2(seed, wx, wy, wz).filter(|&v| v > -2.0)
                        };
                        if let Some(cave_dist) = cave_opt {
                            let dist = cave_dist.min(eff_roof_cap);
                            let density = encode_distance_f32(dist);
                            or_acc |= density;
                            and_acc &= density;
                            densities[row + fx] = density;
                            materials[row + fx] = if density < NaturalSample::SURFACE {
                                mat_rock
                            } else {
                                NaturalId(0)
                            };
                        } else {
                            and_acc = 0;
                            densities[row + fx] = 0;
                            materials[row + fx] = mat_rock;
                        }
                    }
                }
            }
        } else {
            let rel_y0 = rel_ys[0];
            let inv_step = 1.0_f32 / (step as f32);
            let pure_band_depth = eff_lazy.and_then(|lazy| {
                lazy.active_box_voxels
                    .is_none()
                    .then_some(lazy.surface_band_voxels)
            });
            for fz in 0..FIELD_EDGE {
                let wz = halo_oz + fz as i128 * step;
                let z_off = fz * FIELD_EDGE2;
                let h_row = &scratch.heights[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
                let n_row = &scratch.inv_normals[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
                for fx in 0..FIELD_EDGE {
                    let wx = halo_ox + fx as i128 * step;
                    let h = h_row[fx];
                    let inv_n = n_row[fx];

                    // 纯 SurfaceBand 模式：terrain_dist <= -(band + 2.0) 且 terrain_dist <= -2.0 必为饱和实心岩。
                    let fy_band_rock_end = if let Some(band) = pure_band_depth {
                        let cutoff = -(band + 2.0).max(2.0);
                        let band_rel_y = h + cutoff / inv_n;
                        let mut end = ((band_rel_y - rel_y0) * inv_step)
                            .ceil()
                            .clamp(0.0, FIELD_EDGE as f32)
                            as usize;
                        while end > 0 && (rel_ys[end - 1] - h) * inv_n > cutoff {
                            end -= 1;
                        }
                        while end < FIELD_EDGE && (rel_ys[end] - h) * inv_n <= cutoff {
                            end += 1;
                        }
                        end
                    } else {
                        0
                    };

                    if fy_band_rock_end > 0 {
                        and_acc = 0;
                        for fy in 0..fy_band_rock_end {
                            let idx = z_off + fy * FIELD_EDGE + fx;
                            densities[idx] = 0;
                            materials[idx] = mat_rock;
                        }
                    }

                    // 按 (x, z) 列精确切分：
                    // - [fy_band_rock_end, fy_rock_end)：terrain_dist <= -3.5（洞穴带外批量填岩石，洞穴带内跳过地形与材质分类）
                    // - [fy_rock_end, fy_air_start)：表面与水陆过渡带精确逐点求值（且 terrain_dist >= eff_roof_cap 跳过洞穴）
                    // - [fy_air_start, FIELD_EDGE)：terrain_dist >= 2.0 纯天/纯水均匀空气场，直接批量写入 255 / 0
                    let air_rel_y = h + 2.0 / inv_n;
                    let mut fy_air_start = ((air_rel_y - rel_y0) * inv_step)
                        .ceil()
                        .clamp(0.0, FIELD_EDGE as f32)
                        as usize;
                    while fy_air_start > 0 && (rel_ys[fy_air_start - 1] - h) * inv_n >= 2.0 {
                        fy_air_start -= 1;
                    }
                    while fy_air_start < FIELD_EDGE && (rel_ys[fy_air_start] - h) * inv_n < 2.0 {
                        fy_air_start += 1;
                    }

                    let rock_rel_y = h - 3.5 / inv_n;
                    let mut fy_rock_end = (((rock_rel_y - rel_y0) * inv_step).floor() + 1.0)
                        .clamp(0.0, fy_air_start as f32)
                        as usize;
                    while fy_rock_end < fy_air_start && (rel_ys[fy_rock_end] - h) * inv_n <= -3.5 {
                        fy_rock_end += 1;
                    }
                    while fy_rock_end > 0 && (rel_ys[fy_rock_end - 1] - h) * inv_n > -3.5 {
                        fy_rock_end -= 1;
                    }

                    // 1) 深岩带 [fy_band_rock_end, fy_rock_end)
                    let rock_start = fy_band_rock_end.min(fy_rock_end);
                    let rock_cave_lo = cave_fy_lo.max(rock_start).min(fy_rock_end);
                    let rock_cave_hi = cave_fy_hi.max(rock_start).min(fy_rock_end);
                    if rock_cave_lo < rock_cave_hi {
                        if rock_cave_lo > rock_start {
                            and_acc = 0;
                            for fy in rock_start..rock_cave_lo {
                                let idx = z_off + fy * FIELD_EDGE + fx;
                                densities[idx] = 0;
                                materials[idx] = mat_rock;
                            }
                        }
                        for fy in rock_cave_lo..rock_cave_hi {
                            let idx = z_off + fy * FIELD_EDGE + fx;
                            let wy = wys[fy];
                            let roof_cap = roof_caps[fy];
                            let eff_roof_cap = match eff_lazy {
                                Some(lazy) => {
                                    let terrain_dist = (rel_ys[fy] - h) * inv_n;
                                    let band_cap = terrain_dist + lazy.surface_band_voxels;
                                    let lazy_cap = match lazy.active_box_voxels {
                                        Some((min_v, max_v)) => band_cap
                                            .max(active_box_bubble_cap(wx, wy, wz, min_v, max_v)),
                                        None => band_cap,
                                    };
                                    roof_cap.min(lazy_cap)
                                }
                                None => roof_cap,
                            };
                            if eff_roof_cap <= -2.0 {
                                and_acc = 0;
                                densities[idx] = 0;
                                materials[idx] = mat_rock;
                                continue;
                            }
                            let cave_opt = if let Some(meta) = cave_meta {
                                let val = sample_l0_cave_grid(
                                    &scratch.cave_l0_grid,
                                    meta.cx0,
                                    meta.cy0,
                                    meta.cz0,
                                    meta.nx,
                                    meta.ny,
                                    wx,
                                    wy,
                                    wz,
                                );
                                (val > -2.0).then_some(val)
                            } else {
                                eval_cave_raw_above_neg2(seed, wx, wy, wz).filter(|&v| v > -2.0)
                            };
                            if let Some(cave_dist) = cave_opt {
                                let dist = cave_dist.min(eff_roof_cap);
                                let density = encode_distance_f32(dist);
                                or_acc |= density;
                                and_acc &= density;
                                densities[idx] = density;
                                materials[idx] = if density < NaturalSample::SURFACE {
                                    mat_rock
                                } else {
                                    NaturalId(0)
                                };
                            } else {
                                and_acc = 0;
                                densities[idx] = 0;
                                materials[idx] = mat_rock;
                            }
                        }
                        if rock_cave_hi < fy_rock_end {
                            and_acc = 0;
                            for fy in rock_cave_hi..fy_rock_end {
                                let idx = z_off + fy * FIELD_EDGE + fx;
                                densities[idx] = 0;
                                materials[idx] = mat_rock;
                            }
                        }
                    } else if fy_rock_end > rock_start {
                        and_acc = 0;
                        for fy in rock_start..fy_rock_end {
                            let idx = z_off + fy * FIELD_EDGE + fx;
                            densities[idx] = 0;
                            materials[idx] = mat_rock;
                        }
                    }

                    // 2) 地表/浅水过渡带 [fy_rock_end.max(fy_band_rock_end), fy_air_start)
                    for fy in fy_rock_end.max(fy_band_rock_end)..fy_air_start {
                        let idx = z_off + fy * FIELD_EDGE + fx;
                        let terrain_dist = (rel_ys[fy] - h) * inv_n;
                        let mut dist = terrain_dist;
                        let in_cave_y = fy >= cave_fy_lo && fy < cave_fy_hi;
                        if in_cave_y {
                            let roof_cap = roof_caps[fy];
                            let eff_roof_cap = match eff_lazy {
                                Some(lazy) => {
                                    let band_cap = terrain_dist + lazy.surface_band_voxels;
                                    let lazy_cap = match lazy.active_box_voxels {
                                        Some((min_v, max_v)) => band_cap.max(
                                            active_box_bubble_cap(wx, wys[fy], wz, min_v, max_v),
                                        ),
                                        None => band_cap,
                                    };
                                    roof_cap.min(lazy_cap)
                                }
                                None => roof_cap,
                            };
                            if terrain_dist < eff_roof_cap && eff_roof_cap > -2.0 {
                                let cave_dist = if let Some(meta) = cave_meta {
                                    sample_l0_cave_grid(
                                        &scratch.cave_l0_grid,
                                        meta.cx0,
                                        meta.cy0,
                                        meta.cz0,
                                        meta.nx,
                                        meta.ny,
                                        wx,
                                        wys[fy],
                                        wz,
                                    )
                                } else {
                                    eval_cave_raw(seed, wx, wys[fy], wz)
                                };
                                dist = dist.max(cave_dist.min(eff_roof_cap));
                            }
                        }
                        let density = encode_distance_f32(dist);
                        or_acc |= density;
                        and_acc &= density;
                        densities[idx] = density;
                        materials[idx] = if density < NaturalSample::SURFACE {
                            let nz = classify_material(
                                &self.nz,
                                terrain_dist,
                                rel_sea_ys[fy],
                                inv_n,
                                in_cave_y && dist > terrain_dist + 0.01,
                            );
                            NaturalId(nz.get())
                        } else {
                            NaturalId(0)
                        };
                    }

                    // 3) 纯天/纯水自然场空气带 [fy_air_start.max(fy_band_rock_end), FIELD_EDGE)
                    let air_start = fy_air_start.max(fy_band_rock_end);
                    if air_start < FIELD_EDGE {
                        or_acc = u8::MAX;
                        for fy in air_start..FIELD_EDGE {
                            let idx = z_off + fy * FIELD_EDGE + fx;
                            densities[idx] = u8::MAX;
                            materials[idx] = NaturalId(0);
                        }
                    }
                }
            }
        }

        let has_inside = (and_acc & 0x80) == 0;
        let has_outside = (or_acc & 0x80) != 0;
        if !(has_inside && has_outside) {
            return (LodHaloFill::EmptyWithBuffers(!has_inside), cave_meta);
        }
        (LodHaloFill::HasSurface, cave_meta)
    }

    /// 采样 L0 精确程序化三列体素（含自然密度/材质与海平面以下水体，与 `generate_chunk_with` 逐比特一致）。
    #[inline]
    #[must_use]
    pub fn sample_l0_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelSample {
        self.sample_l0_voxel_i128(i128::from(wx), i128::from(wy), i128::from(wz))
    }

    #[inline]
    #[must_use]
    pub fn sample_l0_voxel_i128(&self, wx: i128, wy: i128, wz: i128) -> VoxelSample {
        if self.config.preset != TerrainPreset::ClassicHills {
            return sample_preset_3d_voxel(
                self.config.preset,
                self.config.seed,
                self.config.caves,
                &self.nz,
                [wx, wy, wz],
                None,
            );
        }
        let base_i = i128::from(self.config.base_height);
        let sea_i = i128::from(self.config.sea_level);
        let rel_y = (wy - base_i) as f32 + 0.5;
        let (rel_h, inv_norm) = self.eval_height_at_i128(wx, wz);
        let terrain_dist = (rel_y - rel_h) * inv_norm;
        let mut dist = terrain_dist;

        let in_cave_y = self.config.caves && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
        if in_cave_y {
            let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
            let cave_dist = self.eval_cave_at_l0_i128(wx, wy, wz);
            dist = dist.max(cave_dist.min(roof_cap));
        }

        let density = encode_distance_f32(dist);
        let natural = if density < NaturalSample::SURFACE {
            let rel_sea_y = (wy - sea_i) as f32 + 0.5;
            let mat = classify_material(
                &self.nz,
                terrain_dist,
                rel_sea_y,
                inv_norm,
                in_cave_y && dist > terrain_dist + 0.01,
            );
            NaturalSample::from_density(density, mat)
        } else {
            NaturalSample::from_density(density, self.nz.rock)
        };
        let liquid = if !natural.is_inside() && wy < sea_i && terrain_dist > -1.0 {
            WATER_ID
        } else {
            LiquidId(0)
        };
        VoxelSample {
            natural,
            liquid,
            ..VoxelSample::AIR
        }
    }

    fn generate_preset_3d_chunk(
        &self,
        box_min: [i128; 3],
        box_max_incl: [i128; 3],
        eff_lazy: Option<LazyVolumeEval>,
    ) -> ChunkData {
        let preset = self.config.preset;
        let seed = self.config.seed;
        let caves = self.config.caves;
        let include_detail = eff_lazy.is_none_or(|l| l.active_box_voxels.is_some());
        let band_voxels = eff_lazy.map_or(0.0, |l| l.surface_band_voxels);

        let class = try_classify_preset_3d_analytic(
            preset,
            caves,
            box_min[1],
            box_max_incl[1] + 1,
            include_detail,
            band_voxels,
        )
        .unwrap_or_else(|| {
            classify_preset_3d_local(
                preset,
                seed,
                caves,
                box_min,
                box_max_incl,
                include_detail,
                band_voxels,
            )
        });
        if let Some(uniform) = self.uniform_sample_for_class(class) {
            return ChunkData::uniform(uniform);
        }

        let nz = self.nz;
        if preset == TerrainPreset::EpicOverworld {
            return generate_epic_overworld_chunk(seed, caves, &nz, box_min, eff_lazy);
        }
        ChunkData::from_fn(|index| {
            let [lx, ly, lz] = index.coords();
            sample_preset_3d_voxel(
                preset,
                seed,
                caves,
                &nz,
                [
                    box_min[0] + i128::from(lx),
                    box_min[1] + i128::from(ly),
                    box_min[2] + i128::from(lz),
                ],
                eff_lazy,
            )
        })
    }

    fn fill_preset_3d_lod_halo(
        &self,
        halo_origin: [i128; 3],
        step: i128,
        eff_lazy: Option<LazyVolumeEval>,
        densities: &mut [u8],
        materials: &mut [NaturalId],
        fill_uniform: bool,
    ) -> (LodHaloFill, Option<CaveGridMeta>) {
        let vol = FIELD_EDGE2 * FIELD_EDGE;
        let preset = self.config.preset;
        let seed = self.config.seed;
        let caves = self.config.caves;
        let max_off = (FIELD_EDGE as i128 - 1) * step;
        let box_max_incl = [
            halo_origin[0] + max_off,
            halo_origin[1] + max_off,
            halo_origin[2] + max_off,
        ];
        let include_detail = eff_lazy.is_none_or(|l| l.active_box_voxels.is_some());
        let band_voxels = eff_lazy.map_or(0.0, |l| l.surface_band_voxels);

        let class = try_classify_preset_3d_analytic(
            preset,
            caves,
            halo_origin[1],
            box_max_incl[1] + 1,
            include_detail,
            band_voxels,
        )
        .unwrap_or_else(|| {
            classify_preset_3d_local(
                preset,
                seed,
                caves,
                halo_origin,
                box_max_incl,
                include_detail,
                band_voxels,
            )
        });
        match class {
            voxel::RegionClass::AlwaysAir | voxel::RegionClass::AlwaysWater => {
                if fill_uniform {
                    densities[..vol].fill(u8::MAX);
                    materials[..vol].fill(NaturalId(0));
                }
                return (LodHaloFill::EmptyNoBuffers, None);
            }
            voxel::RegionClass::AlwaysSolid => {
                if fill_uniform {
                    densities[..vol].fill(0);
                    materials[..vol].fill(self.palette.rock);
                }
                return (LodHaloFill::EmptyNoBuffers, None);
            }
            voxel::RegionClass::MaybeSurface => {}
        }

        if preset == TerrainPreset::EpicOverworld {
            return (
                fill_epic_overworld_lod_halo(
                    seed,
                    caves,
                    &self.nz,
                    halo_origin,
                    step,
                    eff_lazy,
                    densities,
                    materials,
                ),
                None,
            );
        }

        let mut and_acc = u8::MAX;
        let mut or_acc = 0_u8;
        for fz in 0..FIELD_EDGE {
            let wz = halo_origin[2] + fz as i128 * step;
            let z_off = fz * FIELD_EDGE2;
            for fy in 0..FIELD_EDGE {
                let wy = halo_origin[1] + fy as i128 * step;
                let yz_off = z_off + fy * FIELD_EDGE;
                for fx in 0..FIELD_EDGE {
                    let wx = halo_origin[0] + fx as i128 * step;
                    let (nat, _) = sample_preset_3d_natural(
                        preset,
                        seed,
                        caves,
                        &self.nz,
                        [wx, wy, wz],
                        eff_lazy,
                    );
                    let idx = yz_off + fx;
                    let d = nat.density();
                    densities[idx] = d;
                    materials[idx] = if nat.is_inside() {
                        nat.material()
                    } else {
                        NaturalId(0)
                    };
                    and_acc &= d;
                    or_acc |= d;
                }
            }
        }

        let has_inside = (and_acc & 0x80) == 0;
        let has_outside = (or_acc & 0x80) != 0;
        if !(has_inside && has_outside) {
            return (LodHaloFill::EmptyWithBuffers(!has_inside), None);
        }
        (LodHaloFill::HasSurface, None)
    }
}
