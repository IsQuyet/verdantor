use mesher::{
    FIELD_EDGE, FIELD_EDGE2, SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec,
};
use voxel::{
    CHUNK_EDGE, CHUNK_EDGE_USIZE, ChunkCoord, ChunkData, LiquidId, NaturalId, NaturalSample,
    VoxelSample,
};

use super::{
    COARSE_EDGE, COARSE_STEP, TerrainFieldMode, TerrainGenerator, WATER_ID, WorldgenScratch,
    classify_material, encode_distance_f32,
    macro_shell::cave_cap_for_mode,
    noise::{
        CAVE_MAX_REL_Y, CAVE_MIN_REL_Y, eval_cave_raw, sample_coarse_trilinear, sample_l0_cave_grid,
    },
    water_sample,
};
use crate::lod::LodCoord;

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

#[derive(Clone, Copy)]
struct CaveGridMeta {
    cx0: i128,
    cy0: i128,
    cz0: i128,
    nx: usize,
    ny: usize,
    nz: usize,
}

/// 轻量栈上程序化 L0 采样器（含 1-slot 高度列与 1-slot 4×4×4 洞穴格缓存，与 `sample_l0_voxel_in_mode` 逐位一致）。
pub(crate) struct ProceduralL0Sampler<'a> {
    generator: &'a TerrainGenerator,
    mode: TerrainFieldMode,
    cached_col: Option<(i128, i128, f32, f32)>,
    cave_grid: Option<CaveGridView<'a>>,
    cached_cave_cell: Option<([i128; 3], [f32; 8])>,
}

impl<'a> ProceduralL0Sampler<'a> {
    #[cfg(test)]
    #[inline]
    pub(crate) fn new(generator: &'a TerrainGenerator) -> Self {
        Self::new_in_mode(generator, TerrainFieldMode::Full)
    }

    #[inline]
    pub(crate) fn new_in_mode(generator: &'a TerrainGenerator, mode: TerrainFieldMode) -> Self {
        Self {
            generator,
            mode,
            cached_col: None,
            cave_grid: None,
            cached_cave_cell: None,
        }
    }

    #[inline]
    fn with_cave_grid_in_mode(
        generator: &'a TerrainGenerator,
        mode: TerrainFieldMode,
        cave_grid: Option<CaveGridView<'a>>,
    ) -> Self {
        Self {
            generator,
            mode,
            cached_col: None,
            cave_grid,
            cached_cave_cell: None,
        }
    }

    #[inline]
    pub(crate) fn sample_natural(&mut self, wx: i128, wy: i128, wz: i128) -> NaturalSample {
        let base_i = i128::from(self.generator.config.base_height);
        let sea_i = i128::from(self.generator.config.sea_level);
        let rel_y = (wy - base_i) as f32 + 0.5;
        let deep_rock_margin = match self.mode {
            TerrainFieldMode::Full => 4.0 * self.generator.max_normalizer,
            TerrainFieldMode::MacroShell {
                cave_mouth_depth_voxels,
            } => (f32::from(cave_mouth_depth_voxels) + 4.0) * self.generator.max_normalizer,
        };
        let deep_below = rel_y <= -self.generator.max_relief - deep_rock_margin;

        if deep_below && matches!(self.mode, TerrainFieldMode::MacroShell { .. }) {
            return NaturalSample::from_density(0, self.generator.nz.rock);
        }

        let (terrain_dist, inv_norm) = if deep_below {
            (-4.0_f32, 1.0_f32)
        } else {
            let (rel_h, inv_n) = match self.cached_col {
                Some((cx, cz, ch, cn)) if cx == wx && cz == wz => (ch, cn),
                _ => {
                    let (ch, cn) = self.generator.eval_height_at_i128(wx, wz);
                    self.cached_col = Some((wx, wz, ch, cn));
                    (ch, cn)
                }
            };
            ((rel_y - rel_h) * inv_n, inv_n)
        };

        let mut dist = terrain_dist;
        let in_cave_y =
            self.generator.config.caves && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
        if in_cave_y && let Some(cap) = cave_cap_for_mode(terrain_dist, rel_y, self.mode) {
            let cave_dist = self.eval_cave_cached(wx, wy, wz);
            dist = dist.max(cave_dist.min(cap));
        }

        let density = encode_distance_f32(dist);
        if density < NaturalSample::SURFACE {
            let mat = if deep_below {
                self.generator.nz.rock
            } else {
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

        let vals = match self.cached_cave_cell {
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
                self.cached_cave_cell = Some(([gx0, gy0, gz0], v));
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LodHaloFill {
    EmptyNoBuffers,
    EmptyWithBuffers(bool),
    SunlitSurface,
    EnclosedUnderground,
}

impl TerrainGenerator {
    #[must_use]
    pub fn generate_chunk(&self, coord: ChunkCoord) -> ChunkData {
        let mut scratch = WorldgenScratch::default();
        self.generate_chunk_with(coord, &mut scratch)
    }

    /// 复用工作缓冲生成确定性 32³ Chunk（完整权威场 `TerrainFieldMode::Full`）。
    #[must_use]
    pub fn generate_chunk_with(
        &self,
        coord: ChunkCoord,
        scratch: &mut WorldgenScratch,
    ) -> ChunkData {
        self.generate_chunk_in_mode_with(coord, TerrainFieldMode::Full, scratch)
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）复用工作缓冲生成确定性 32³ Chunk。
    #[must_use]
    pub fn generate_chunk_in_mode_with(
        &self,
        coord: ChunkCoord,
        mode: TerrainFieldMode,
        scratch: &mut WorldgenScratch,
    ) -> ChunkData {
        let Some([ox, oy, oz]) = coord.origin_voxel() else {
            return ChunkData::uniform(VoxelSample::AIR);
        };
        if let Some(uniform) = self.coarse_uniform_chunk(oy) {
            return ChunkData::uniform(uniform);
        }

        let oy_i128 = i128::from(oy);
        let base_i128 = i128::from(self.config.base_height);
        let sea_i128 = i128::from(self.config.sea_level);
        let max_y_i128 = oy_i128 + i128::from(CHUNK_EDGE) - 1;
        let rel_min_y = (oy_i128 - base_i128) as f32 + 0.5;
        let rel_max_y = (max_y_i128 - base_i128) as f32 + 0.5;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let rock_depth_voxels = match mode {
            TerrainFieldMode::Full => 4.0,
            TerrainFieldMode::MacroShell {
                cave_mouth_depth_voxels,
            } => f32::from(cave_mouth_depth_voxels) + 4.0,
        };
        let deep_below_surface =
            rel_max_y <= -self.max_relief - rock_depth_voxels * self.max_normalizer;
        if deep_below_surface && matches!(mode, TerrainFieldMode::MacroShell { .. }) {
            return ChunkData::uniform(self.rock_sample());
        }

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

        // 局部地表远高于当前块：无洞穴或 MacroShell 深腹超过洞口窄带时 O(1) 深岩快路径。
        if (!in_cave_band || matches!(mode, TerrainFieldMode::MacroShell { .. }))
            && (deep_below_surface || rel_max_y <= min_rel_h - rock_depth_voxels * max_norm)
        {
            return ChunkData::uniform(self.rock_sample());
        }

        let mut cave_active = false;
        if in_cave_band {
            let (c_min, c_max) = self.eval_cave_coarse(ox, oy, oz, scratch);
            if deep_below_surface || rel_max_y <= min_rel_h - 4.0 * max_norm {
                if c_max <= -2.2 {
                    return ChunkData::uniform(self.rock_sample());
                }
                if c_min >= 2.2 && matches!(mode, TerrainFieldMode::Full) {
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
                let wy = oy + i64::from(ly);
                let rel_y = (i128::from(wy) - base_i128) as f32 + 0.5;
                let dist = if (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y) {
                    let cave_dist =
                        sample_coarse_trilinear(&scratch.cave_coarse, COARSE_EDGE, lx, ly, lz);
                    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                    (-4.0_f32).max(cave_dist.min(roof_cap))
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
            let wy = oy + i64::from(ly);
            let wy_i128 = i128::from(wy);
            let rel_y = (wy_i128 - base_i128) as f32 + 0.5;
            let terrain_dist = (rel_y - rel_h) * inv_norm;

            let mut dist = terrain_dist;
            if cave_active
                && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y)
                && let Some(cap) = cave_cap_for_mode(terrain_dist, rel_y, mode)
            {
                let cave_dist =
                    sample_coarse_trilinear(&scratch.cave_coarse, COARSE_EDGE, lx, ly, lz);
                dist = dist.max(cave_dist.min(cap));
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

    /// 按 LOD 步长直接填充 `SurfaceScratch` 的 36³ 有效 L0 密度与材料边带（纯天空/深岩 O(1) 早退，零 `ChunkData` 分配）。
    pub fn fill_lod_halo(
        &self,
        lod: LodCoord,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
    ) -> bool {
        !matches!(
            self.fill_lod_halo_impl(
                lod,
                TerrainFieldMode::Full,
                scratch,
                surf_scratch,
                false,
                false
            )
            .0,
            LodHaloFill::EmptyNoBuffers | LodHaloFill::EmptyWithBuffers(_)
        )
    }

    /// 始终将 36³ 密度与材料边带填充为确定性程序化有效 L0 基线（即使处于纯天空/深岩早退区也会写入均匀值，供稀疏脏块覆写）。
    #[cfg(test)]
    pub(crate) fn fill_lod_halo_full(
        &self,
        lod: LodCoord,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
    ) {
        self.fill_lod_halo_full_in_mode(lod, TerrainFieldMode::Full, scratch, surf_scratch);
    }

    pub(crate) fn fill_lod_halo_full_in_mode(
        &self,
        lod: LodCoord,
        mode: TerrainFieldMode,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
    ) {
        let _ = self.fill_lod_halo_impl(lod, mode, scratch, surf_scratch, true, false);
    }

    /// 统一填充 `L0..=L4` 的 `36³` 共享有效 L0 符号边带（彻底移除 27-tap 滤波与 `73³` 半步长滚动缓冲）。
    ///
    /// 每个格点 `(fx, fy, fz)` 直接取世界 L0 整数坐标 `origin + (f - 2) * step` 的精确程序化 L0 样本，
    /// 从源头保证跨层级共享角点逐位同号且与 `LodOverlay` 编辑覆写路径同源。
    fn fill_lod_halo_impl(
        &self,
        lod: LodCoord,
        mode: TerrainFieldMode,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        fill_uniform: bool,
        has_transitions: bool,
    ) -> (LodHaloFill, Option<CaveGridMeta>) {
        let fill_uniform_state = |surf: &mut SurfaceScratch, density: u8, mat: NaturalId| {
            if fill_uniform {
                let (densities, materials) = surf.halo_buffers_mut();
                densities.fill(density);
                materials.fill(mat);
            }
            (LodHaloFill::EmptyNoBuffers, None)
        };

        let Some([ox, oy, oz]) = lod.origin_voxel() else {
            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
        };
        let step = i128::from(lod.step());
        let half_voxel = 0.5_f32;
        let halo_ox = i128::from(ox) - 2 * step;
        let halo_oy = i128::from(oy) - 2 * step;
        let halo_oz = i128::from(oz) - 2 * step;

        let base_i = i128::from(self.config.base_height);
        let sea_i = i128::from(self.config.sea_level);
        let min_y_i = halo_oy;
        let max_y_i = halo_oy + (FIELD_EDGE as i128 - 1) * step;
        let rel_min_y = (min_y_i - base_i) as f32 + half_voxel;
        let rel_max_y = (max_y_i - base_i) as f32 + half_voxel;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let mat_rock = self.palette.rock;
        let rock_depth_voxels = match mode {
            TerrainFieldMode::Full => 4.0,
            TerrainFieldMode::MacroShell {
                cave_mouth_depth_voxels,
            } => f32::from(cave_mouth_depth_voxels) + 4.0,
        };
        let rock_margin = 4.0 * self.max_normalizer;
        let mode_rock_margin = rock_depth_voxels * self.max_normalizer;
        let air_margin = 2.5 * self.max_normalizer;

        // 1. 解析全局高度早退：全部采用相对 base_height 的 i128 差值，消除大绝对高度下 f32 舍入失真。
        if rel_min_y >= self.max_relief + air_margin {
            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
        }
        let deep_below_surface = rel_max_y <= -self.max_relief - mode_rock_margin;
        if (!in_cave_band || matches!(mode, TerrainFieldMode::MacroShell { .. }))
            && deep_below_surface
        {
            return fill_uniform_state(surf_scratch, 0, mat_rock);
        }

        // 2. 局部 36×36 高度柱早退：若激活 1:2 过渡面，额外计入半步长最大斜率余量以防漏检细面中间点。
        let sub_margin = if has_transitions && lod.level > 0 {
            let max_slope = (self.max_normalizer * self.max_normalizer - 1.0)
                .max(0.0)
                .sqrt();
            (step as f32) * 0.5 * max_slope
        } else {
            0.0
        };
        let (min_rel_h, _max_rel_h, local_max_norm) = if deep_below_surface {
            (-self.max_relief, self.max_relief, self.max_normalizer)
        } else {
            let (min_rel_h, max_rel_h, max_norm) = self
                .eval_height_columns_grid(halo_ox, halo_oz, step, half_voxel, FIELD_EDGE, scratch);
            if rel_min_y >= max_rel_h + 2.5 * max_norm + sub_margin {
                return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
            }
            if (!in_cave_band || matches!(mode, TerrainFieldMode::MacroShell { .. }))
                && rel_max_y <= min_rel_h - rock_depth_voxels * max_norm - sub_margin
            {
                return fill_uniform_state(surf_scratch, 0, mat_rock);
            }
            (min_rel_h, max_rel_h, max_norm)
        };

        // 3. 洞穴网格预处理：
        //    - L0/L1 (step < 4)：预建对齐 4 格的 L0 洞穴子网格，与 `generate_chunk_with` 逐位一致；
        //    - L2..L4 (step >= 4)：每个粗格点天然是 4 的倍数，直接在 36³ 循环内精确求值 `eval_cave_raw`。
        let mut cave_active = false;
        let mut cave_meta: Option<CaveGridMeta> = None;
        if in_cave_band {
            let mut cave_y_lo = base_i + CAVE_MIN_REL_Y.floor() as i128 - 1;
            if let TerrainFieldMode::MacroShell {
                cave_mouth_depth_voxels,
            } = mode
            {
                // MacroShell 模式下低于 `min_rel_h - (mouth_depth + 3.0) * local_max_norm` 的体素必为纯实心岩，
                // 跳过其 L0/L1 洞穴子网格采样。
                let shell_floor = base_i
                    + (min_rel_h - (f32::from(cave_mouth_depth_voxels) + 3.0) * local_max_norm)
                        .floor() as i128
                    - 1;
                cave_y_lo = cave_y_lo.max(shell_floor);
            }
            let cave_y_hi = base_i + CAVE_MAX_REL_Y.ceil() as i128 + 1;
            let eff_y_lo = min_y_i.max(cave_y_lo);
            let eff_y_hi = max_y_i.min(cave_y_hi);
            if eff_y_lo <= eff_y_hi {
                if step < COARSE_STEP as i128 {
                    let gs = COARSE_STEP as i128;
                    let max_x_i = halo_ox + (FIELD_EDGE as i128 - 1) * step;
                    let max_z_i = halo_oz + (FIELD_EDGE as i128 - 1) * step;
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
                    if deep_below_surface || rel_max_y <= min_rel_h - rock_margin - sub_margin {
                        if c_max <= -2.2 {
                            return fill_uniform_state(surf_scratch, 0, mat_rock);
                        }
                        if c_min >= 2.2 && matches!(mode, TerrainFieldMode::Full) {
                            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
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

        let (densities, materials) = surf_scratch.halo_buffers_mut();
        let seed = self.config.seed;
        let mut or_acc = 0_u8;
        let mut and_acc = u8::MAX;

        for fz in 0..FIELD_EDGE {
            let wz = halo_oz + fz as i128 * step;
            let z_off = fz * FIELD_EDGE2;
            let h_row = &scratch.heights[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
            let n_row = &scratch.inv_normals[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
            for fy in 0..FIELD_EDGE {
                let wy = halo_oy + fy as i128 * step;
                let rel_y = (wy - base_i) as f32 + half_voxel;
                let rel_sea_y = (wy - sea_i) as f32 + half_voxel;
                let in_cave_y = cave_active && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
                let row = z_off + fy * FIELD_EDGE;

                if deep_below_surface && !in_cave_y {
                    and_acc = 0;
                    densities[row..row + FIELD_EDGE].fill(0);
                    materials[row..row + FIELD_EDGE].fill(mat_rock);
                    continue;
                }

                for fx in 0..FIELD_EDGE {
                    let wx = halo_ox + fx as i128 * step;
                    let terrain_dist = if deep_below_surface {
                        -4.0
                    } else {
                        (rel_y - h_row[fx]) * n_row[fx]
                    };
                    let mut dist = terrain_dist;
                    if in_cave_y && let Some(cap) = cave_cap_for_mode(terrain_dist, rel_y, mode) {
                        let cave_dist = if let Some(meta) = cave_meta {
                            sample_l0_cave_grid(
                                &scratch.cave_l0_grid,
                                meta.cx0,
                                meta.cy0,
                                meta.cz0,
                                meta.nx,
                                meta.ny,
                                wx,
                                wy,
                                wz,
                            )
                        } else {
                            eval_cave_raw(seed, wx, wy, wz)
                        };
                        dist = dist.max(cave_dist.min(cap));
                    }
                    let density = encode_distance_f32(dist);
                    or_acc |= density;
                    and_acc &= density;
                    densities[row + fx] = density;
                    materials[row + fx] = if density < NaturalSample::SURFACE {
                        let nz = if deep_below_surface {
                            self.nz.rock
                        } else {
                            classify_material(
                                &self.nz,
                                terrain_dist,
                                rel_sea_y,
                                n_row[fx],
                                in_cave_y && dist > terrain_dist + 0.01,
                            )
                        };
                        NaturalId(nz.get())
                    } else {
                        NaturalId(0)
                    };
                }
            }
        }

        let has_inside = (and_acc & 0x80) == 0;
        let has_outside = (or_acc & 0x80) != 0;
        if !(has_inside && has_outside) {
            return (LodHaloFill::EmptyWithBuffers(!has_inside), cave_meta);
        }
        let fill = if deep_below_surface || rel_max_y <= min_rel_h - rock_margin {
            LodHaloFill::EnclosedUnderground
        } else {
            LodHaloFill::SunlitSurface
        };
        (fill, cave_meta)
    }

    /// 采样 L0 精确程序化三列体素（含自然密度/材质与海平面以下水体，与 `generate_chunk_with` 逐比特一致）。
    #[inline]
    #[must_use]
    pub fn sample_l0_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelSample {
        self.sample_l0_voxel_in_mode(wx, wy, wz, TerrainFieldMode::Full)
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）采样 L0 精确程序化三列体素。
    #[inline]
    #[must_use]
    pub fn sample_l0_voxel_in_mode(
        &self,
        wx: i64,
        wy: i64,
        wz: i64,
        mode: TerrainFieldMode,
    ) -> VoxelSample {
        self.sample_l0_voxel_i128_in_mode(i128::from(wx), i128::from(wy), i128::from(wz), mode)
    }

    #[inline]
    #[must_use]
    pub(crate) fn sample_l0_voxel_i128(&self, wx: i128, wy: i128, wz: i128) -> VoxelSample {
        self.sample_l0_voxel_i128_in_mode(wx, wy, wz, TerrainFieldMode::Full)
    }

    #[inline]
    #[must_use]
    pub(crate) fn sample_l0_voxel_i128_in_mode(
        &self,
        wx: i128,
        wy: i128,
        wz: i128,
        mode: TerrainFieldMode,
    ) -> VoxelSample {
        let base_i = i128::from(self.config.base_height);
        let sea_i = i128::from(self.config.sea_level);
        let rel_y = (wy - base_i) as f32 + 0.5;
        let (rel_h, inv_norm) = self.eval_height_at_i128(wx, wz);
        let terrain_dist = (rel_y - rel_h) * inv_norm;
        let mut dist = terrain_dist;

        let in_cave_y = self.config.caves && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
        if in_cave_y && let Some(cap) = cave_cap_for_mode(terrain_dist, rel_y, mode) {
            let cave_dist = self.eval_cave_at_l0_i128(wx, wy, wz);
            dist = dist.max(cave_dist.min(cap));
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

    /// 生成指定 LOD 区块的自然曲面网格（完整权威场 `TerrainFieldMode::Full`，共享有效 L0 符号 + 异号粗边 1:2 二分定位）。
    ///
    /// 对完整埋藏于程序化地表高程带以下的未编辑地下粗块（`EnclosedUnderground`），将 `enclosed_underground` 置 `true`，
    /// 使其与 L0 零天光块统一走物理完备的零天光免阴影投射路径。
    pub fn generate_lod_mesh_into(
        &self,
        lod: LodCoord,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) {
        self.generate_lod_mesh_in_mode_into(
            lod,
            TerrainFieldMode::Full,
            gen_scratch,
            surf_scratch,
            spec,
            out,
        );
    }

    /// 按指定场求值域（`Full` 或 `MacroShell`）生成指定 LOD 区块的自然曲面网格。
    pub fn generate_lod_mesh_in_mode_into(
        &self,
        lod: LodCoord,
        mode: TerrainFieldMode,
        gen_scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        spec: TransitionSpec,
        out: &mut SurfaceGeometry,
    ) {
        out.vertices.clear();
        out.indices.clear();
        out.enclosed_underground = false;
        let Some([ox, oy, oz]) = lod.origin_voxel() else {
            return;
        };
        let origin_l0 = [i128::from(ox), i128::from(oy), i128::from(oz)];
        let has_transitions = lod.level > 0 && spec.faces != 0;

        let (fill, cave_meta) =
            self.fill_lod_halo_impl(lod, mode, gen_scratch, surf_scratch, false, has_transitions);
        let cave_view = cave_meta.map(|meta| CaveGridView {
            grid: &gen_scratch.cave_l0_grid,
            cx0: meta.cx0,
            cy0: meta.cy0,
            cz0: meta.cz0,
            nx: meta.nx,
            ny: meta.ny,
            nz: meta.nz,
        });
        let mut sampler = ProceduralL0Sampler::with_cave_grid_in_mode(self, mode, cave_view);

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
                    if surf_scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air)
                    {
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
    }
}
