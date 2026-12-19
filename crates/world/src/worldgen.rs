use std::num::NonZeroU16;

use mesher::{
    FIELD_EDGE, FIELD_EDGE2, SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec,
};
use voxel::{
    CHUNK_EDGE, CHUNK_EDGE_USIZE, ChunkCoord, ChunkData, LiquidId, NaturalId, NaturalSample,
    VoxelSample,
};

use crate::{content::ContentRegistry, lod::LodCoord};

/// 地形生成阶段从 `ContentRegistry` 一次性解析出的紧凑自然材质编号表（热路径零查找开销）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainPalette {
    pub grass: NaturalId,
    pub soil: NaturalId,
    pub rock: NaturalId,
    pub sand: NaturalId,
}

impl TerrainPalette {
    /// 初始化期从只读 [`ContentRegistry`] 解析地形所需的 4 种基础自然材质。
    pub fn from_registry(registry: &ContentRegistry) -> Result<Self, String> {
        let resolve = |name: &str| -> Result<NaturalId, String> {
            registry
                .natural_id_by_name(name)
                .filter(|id| id.0 != 0)
                .ok_or_else(|| format!("内容包缺少地形必需自然材质 '{name}'"))
        };
        Ok(Self {
            grass: resolve("core:grass")?,
            soil: resolve("core:soil")?,
            rock: resolve("core:rock")?,
            sand: resolve("core:sand")?,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct TerrainNz {
    grass: NonZeroU16,
    soil: NonZeroU16,
    rock: NonZeroU16,
    sand: NonZeroU16,
}

impl TerrainNz {
    fn from_palette(palette: TerrainPalette) -> Result<Self, String> {
        let nz = |name: &str, id: NaturalId| {
            NonZeroU16::new(id.0).ok_or_else(|| format!("地形材质 '{name}' 编号不能为 0"))
        };
        Ok(Self {
            grass: nz("grass", palette.grass)?,
            soil: nz("soil", palette.soil)?,
            rock: nz("rock", palette.rock)?,
            sand: nz("sand", palette.sand)?,
        })
    }
}

const WATER_ID: LiquidId = LiquidId(1);
const FIELD_AREA: usize = FIELD_EDGE * FIELD_EDGE;
const COARSE_STEP: usize = 4;
const COARSE_EDGE: usize = CHUNK_EDGE_USIZE / COARSE_STEP + 1; // 9
const LOD_CAVE_EDGE: usize = FIELD_EDGE / COARSE_STEP + 1; // 10
const LOD_CAVE_VOLUME: usize = LOD_CAVE_EDGE * LOD_CAVE_EDGE * LOD_CAVE_EDGE; // 1000

const HEIGHT_DOMAIN: u64 = 0x4845_4947_4854_3031;
const CAVE_DOMAIN_A: u64 = 0x4341_5645_5F41_3031;
const CAVE_DOMAIN_B: u64 = 0x4341_5645_5F42_3032;
const CAVE_DOMAIN_C: u64 = 0x4341_5645_5F43_3033;

const CAVE_MIN_REL_Y: f32 = -128.0;
const CAVE_MAX_REL_Y: f32 = -6.0;
const CAVE_THRESHOLD: f32 = 0.022;
const CAVE_DIST_SCALE: f32 = 52.0;

#[derive(Clone, Copy)]
struct HeightOctave {
    shift: u8,
    weight: f32,
}

const HEIGHT_OCTAVES: [HeightOctave; 3] = [
    HeightOctave {
        shift: 7,
        weight: 16.0 / 21.0,
    },
    HeightOctave {
        shift: 5,
        weight: 4.0 / 21.0,
    },
    HeightOctave {
        shift: 4,
        weight: 1.0 / 21.0,
    },
];

/// 基础地形生成参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainConfig {
    pub seed: u64,
    pub base_height: i64,
    pub sea_level: i64,
    pub relief: f32,
    pub caves: bool,
}

impl Default for TerrainConfig {
    fn default() -> Self {
        Self {
            seed: 0x5645_5244_414E_5431,
            base_height: 6,
            sea_level: 0,
            relief: 20.0,
            caves: true,
        }
    }
}

/// 可跨 Chunk 复用的地形生成工作缓冲（约 19 KiB，常驻 L1 缓存）。
#[derive(Debug)]
pub struct WorldgenScratch {
    heights: [f32; FIELD_AREA],
    inv_normals: [f32; FIELD_AREA],
    grad_x: [f32; FIELD_AREA],
    grad_z: [f32; FIELD_AREA],
    cave_coarse: [f32; LOD_CAVE_VOLUME],
}

impl Default for WorldgenScratch {
    fn default() -> Self {
        Self {
            heights: [0.0; FIELD_AREA],
            inv_normals: [1.0; FIELD_AREA],
            grad_x: [0.0; FIELD_AREA],
            grad_z: [0.0; FIELD_AREA],
            cave_coarse: [-16.0; LOD_CAVE_VOLUME],
        }
    }
}

/// 无状态确定性基础地形生成器（O(1) 均匀折叠 + 4 格粗采样洞穴插值）。
#[derive(Debug, Clone, Copy)]
pub struct TerrainGenerator {
    config: TerrainConfig,
    palette: TerrainPalette,
    nz: TerrainNz,
    max_relief: f32,
    max_normalizer: f32,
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
    pub fn new(config: TerrainConfig) -> Self {
        Self::from_registry(config, ContentRegistry::builtin_core())
            .expect("内置官方 core 内容包必包含地形基础自然材质")
    }

    /// 从指定 [`ContentRegistry`] 一次性解析地形材质调色板并构造生成器。
    pub fn from_registry(
        config: TerrainConfig,
        registry: &ContentRegistry,
    ) -> Result<Self, String> {
        let palette = TerrainPalette::from_registry(registry)?;
        Self::with_palette(config, palette)
    }

    /// 使用显式解析后的 [`TerrainPalette`] 构造生成器（热路径零字符串/哈希查询）。
    pub fn with_palette(config: TerrainConfig, palette: TerrainPalette) -> Result<Self, String> {
        let nz = TerrainNz::from_palette(palette)?;
        let relief = config.relief.abs();
        // 2D 单位梯度 + 五次平滑核，每层缩放 1.4 后单层幅值严格 < 1.0，保守取 1.05。
        let max_relief = relief * 1.05 + 0.5;
        let max_axis_grad = relief
            * 4.2
            * HEIGHT_OCTAVES
                .iter()
                .map(|o| o.weight / f32::from(1_u16 << o.shift))
                .sum::<f32>();
        let max_normalizer = (1.0 + 2.0 * max_axis_grad * max_axis_grad).sqrt();
        Ok(Self {
            config,
            palette,
            nz,
            max_relief,
            max_normalizer,
        })
    }

    #[must_use]
    pub const fn config(&self) -> TerrainConfig {
        self.config
    }

    #[must_use]
    pub const fn palette(&self) -> TerrainPalette {
        self.palette
    }

    #[inline]
    const fn rock_sample(&self) -> VoxelSample {
        rock_sample(self.palette.rock)
    }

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
        let Some([ox, oy, oz]) = coord.origin_voxel() else {
            return ChunkData::uniform(VoxelSample::AIR);
        };
        if let Some(uniform) = self.coarse_uniform_chunk(oy) {
            return ChunkData::uniform(uniform);
        }

        let base_f = self.config.base_height as f32;
        let rel_min_y = (oy - self.config.base_height) as f32 + 0.5;
        let rel_max_y = (oy + i64::from(CHUNK_EDGE) - 1 - self.config.base_height) as f32 + 0.5;
        let min_y_f = oy as f32 + 0.5;
        let max_y_f = (oy + i64::from(CHUNK_EDGE) - 1) as f32 + 0.5;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let deep_below_surface = max_y_f <= base_f - self.max_relief - 4.0 * self.max_normalizer;
        let (min_h, max_h, max_norm) = if deep_below_surface {
            (
                base_f - self.max_relief,
                base_f + self.max_relief,
                self.max_normalizer,
            )
        } else {
            self.eval_height_columns(ox, oz, scratch)
        };

        // 局部 32x32 地表完全低于当前块：纯天空或纯海水。
        if !deep_below_surface && min_y_f >= max_h + 2.5 * max_norm {
            if oy >= self.config.sea_level {
                return ChunkData::uniform(VoxelSample::AIR);
            }
            if oy + i64::from(CHUNK_EDGE) <= self.config.sea_level {
                return ChunkData::uniform(water_sample());
            }
        }

        // 局部地表远高于当前块且不在洞穴层：O(1) 深岩快路径。
        if !in_cave_band && (deep_below_surface || max_y_f <= min_h - 4.0 * max_norm) {
            return ChunkData::uniform(self.rock_sample());
        }

        let mut cave_active = false;
        if in_cave_band {
            let (c_min, c_max) = self.eval_cave_coarse(ox, oy, oz, scratch);
            if deep_below_surface || max_y_f <= min_h - 4.0 * max_norm {
                if c_max <= -2.2 {
                    return ChunkData::uniform(self.rock_sample());
                }
                if c_min >= 2.2 {
                    return ChunkData::uniform(VoxelSample::AIR);
                }
            }
            cave_active = c_max > -2.2;
        }

        let sea_f = self.config.sea_level as f32;
        let sea_i = self.config.sea_level;
        let nz_rock = self.nz.rock;

        if deep_below_surface {
            return ChunkData::from_fn(|index| {
                let [lx, ly, lz] = index.coords();
                let wy = oy + i64::from(ly);
                let rel_y = (wy - self.config.base_height) as f32 + 0.5;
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
            let h = scratch.heights[col];
            let inv_norm = scratch.inv_normals[col];
            let wy = oy + i64::from(ly);
            let wy_f = wy as f32 + 0.5;
            let terrain_dist = (wy_f - h) * inv_norm;

            let mut dist = terrain_dist;
            if cave_active {
                let rel_y = (wy - self.config.base_height) as f32 + 0.5;
                if (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y) {
                    let cave_dist =
                        sample_coarse_trilinear(&scratch.cave_coarse, COARSE_EDGE, lx, ly, lz);
                    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                    dist = dist.max(cave_dist.min(roof_cap));
                }
            }

            let density = encode_distance_f32(dist);
            let mat = classify_material(
                &nz,
                terrain_dist,
                wy_f,
                sea_f,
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

    /// 按 LOD 步长直接填充 `SurfaceScratch` 的 36³ 密度与材料边带（纯天空/深岩 O(1) 早退，零 `ChunkData` 分配）。
    pub fn fill_lod_halo(
        &self,
        lod: LodCoord,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
    ) -> bool {
        !matches!(
            self.fill_lod_halo_impl(lod, scratch, surf_scratch, false),
            LodHaloFill::EmptyNoBuffers | LodHaloFill::EmptyWithBuffers(_)
        )
    }

    /// 始终将 36³ 密度与材料边带填充为确定性程序化基线（即使处于纯天空/深岩早退区也会写入均匀值，供稀疏脏块覆写）。
    pub(crate) fn fill_lod_halo_full(
        &self,
        lod: LodCoord,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
    ) {
        let _ = self.fill_lod_halo_impl(lod, scratch, surf_scratch, true);
    }

    fn fill_lod_halo_impl(
        &self,
        lod: LodCoord,
        scratch: &mut WorldgenScratch,
        surf_scratch: &mut SurfaceScratch,
        fill_uniform: bool,
    ) -> LodHaloFill {
        let fill_uniform_state = |surf: &mut SurfaceScratch, density: u8, mat: NaturalId| {
            if fill_uniform {
                let (densities, materials) = surf.halo_buffers_mut();
                densities.fill(density);
                materials.fill(mat);
            }
            LodHaloFill::EmptyNoBuffers
        };

        let Some([ox, oy, oz]) = lod.origin_voxel() else {
            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
        };
        let step = lod.step();
        let step_f = step as f32;
        let inv_step = 1.0_f32 / step_f;
        let half_voxel = 0.5_f32;

        let halo_ox = ox - 2 * step;
        let halo_oy = oy - 2 * step;
        let halo_oz = oz - 2 * step;

        let base_f = self.config.base_height as f32;
        let min_y_f = halo_oy as f32 + half_voxel;
        let max_y_f = (halo_oy + (FIELD_EDGE as i64 - 1) * step) as f32 + half_voxel;

        // L2 / L3 仅采样地表，屏蔽地下高频细洞穴以防粗网走样与无效内部几何。
        let allow_caves = self.config.caves && lod.level <= 1;
        let rel_min_y = min_y_f - base_f;
        let rel_max_y = max_y_f - base_f;
        let in_cave_band =
            allow_caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let mat_rock = self.palette.rock;
        let rock_margin = 0.5 * step_f * self.max_normalizer;
        if min_y_f >= base_f + self.max_relief + 0.5 {
            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
        }
        let deep_below_surface = max_y_f <= base_f - self.max_relief - rock_margin;
        if !in_cave_band && deep_below_surface {
            return fill_uniform_state(surf_scratch, 0, mat_rock);
        }

        let (min_h, _max_h) = if deep_below_surface {
            (base_f - self.max_relief, base_f + self.max_relief)
        } else {
            let (min_h, max_h, _) = self
                .eval_height_columns_grid(halo_ox, halo_oz, step, half_voxel, FIELD_EDGE, scratch);
            if min_y_f >= max_h + 0.5 {
                return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
            }
            if !in_cave_band && max_y_f <= min_h - rock_margin {
                return fill_uniform_state(surf_scratch, 0, mat_rock);
            }
            (min_h, max_h)
        };

        let mut cave_active = false;
        if in_cave_band {
            let (c_min, c_max) = self.eval_cave_coarse_grid(
                halo_ox,
                halo_oy,
                halo_oz,
                COARSE_STEP as i64 * step,
                LOD_CAVE_EDGE,
                scratch,
            );
            if deep_below_surface || max_y_f <= min_h - rock_margin {
                if c_max <= -2.2 {
                    return fill_uniform_state(surf_scratch, 0, mat_rock);
                }
                if c_min >= 2.2 {
                    return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
                }
            }
            cave_active = c_max > -2.2;
        }

        let (densities, materials) = surf_scratch.halo_buffers_mut();
        let sea_f = self.config.sea_level as f32;
        let mut or_acc = 0_u8;
        let mut and_acc = u8::MAX;

        if deep_below_surface {
            for fz in 0..FIELD_EDGE {
                let z_off = fz * FIELD_EDGE2;
                for fy in 0..FIELD_EDGE {
                    let wy_f = (halo_oy + fy as i64 * step) as f32 + half_voxel;
                    let rel_y = wy_f - base_f;
                    let in_y = (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
                    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                    let row = z_off + fy * FIELD_EDGE;
                    if !in_y {
                        let d = encode_distance_f32(-4.0);
                        or_acc |= d;
                        and_acc &= d;
                        densities[row..row + FIELD_EDGE].fill(d);
                        materials[row..row + FIELD_EDGE].fill(mat_rock);
                        continue;
                    }
                    for fx in 0..FIELD_EDGE {
                        let cave_dist = sample_coarse_trilinear(
                            &scratch.cave_coarse,
                            LOD_CAVE_EDGE,
                            fx as u8,
                            fy as u8,
                            fz as u8,
                        );
                        let dist = (-4.0 * step_f).max(cave_dist.min(roof_cap));
                        let density = encode_distance_f32(dist * inv_step);
                        or_acc |= density;
                        and_acc &= density;
                        densities[row + fx] = density;
                        materials[row + fx] = if density < NaturalSample::SURFACE {
                            mat_rock
                        } else {
                            NaturalId(0)
                        };
                    }
                }
            }
        } else {
            for fz in 0..FIELD_EDGE {
                let z_off = fz * FIELD_EDGE2;
                let h_row = &scratch.heights[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
                let n_row = &scratch.inv_normals[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
                for fy in 0..FIELD_EDGE {
                    let wy_f = (halo_oy + fy as i64 * step) as f32 + half_voxel;
                    let rel_y = wy_f - base_f;
                    let in_cave_y =
                        cave_active && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
                    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                    let row = z_off + fy * FIELD_EDGE;
                    for fx in 0..FIELD_EDGE {
                        let h = h_row[fx];
                        let inv_norm = n_row[fx];
                        let terrain_dist = (wy_f - h) * inv_norm;
                        let mut dist = terrain_dist;
                        if in_cave_y {
                            let cave_dist = sample_coarse_trilinear(
                                &scratch.cave_coarse,
                                LOD_CAVE_EDGE,
                                fx as u8,
                                fy as u8,
                                fz as u8,
                            );
                            dist = dist.max(cave_dist.min(roof_cap));
                        }
                        let density = encode_distance_f32(dist * inv_step);
                        or_acc |= density;
                        and_acc &= density;
                        densities[row + fx] = density;
                        materials[row + fx] = if density < NaturalSample::SURFACE {
                            let nz = classify_material(
                                &self.nz,
                                terrain_dist * inv_step,
                                wy_f,
                                sea_f,
                                inv_norm,
                                in_cave_y && dist > terrain_dist + 0.01,
                            );
                            NaturalId(nz.get())
                        } else {
                            NaturalId(0)
                        };
                    }
                }
            }
        }

        let has_inside = (and_acc & 0x80) == 0;
        let has_outside = (or_acc & 0x80) != 0;
        if !(has_inside && has_outside) {
            return LodHaloFill::EmptyWithBuffers(!has_inside);
        }
        if deep_below_surface || max_y_f <= min_h - rock_margin {
            LodHaloFill::EnclosedUnderground
        } else {
            LodHaloFill::SunlitSurface
        }
    }

    /// 采样指定 `fine_level`（`0..=3`）在世界 L0 体素点 `(wx, wy, wz)` 处的程序化自然体素（精确对齐 `(wx + 0.5, wy + 0.5, wz + 0.5)`）。
    #[must_use]
    pub(crate) fn sample_lod_natural_point(
        &self,
        fine_level: u8,
        wx: i64,
        wy: i64,
        wz: i64,
    ) -> NaturalSample {
        let fine_step = 1_i64 << fine_level;
        let fine_step_f = fine_step as f32;
        let inv_step = 1.0_f32 / fine_step_f;
        let wy_f = wy as f32 + 0.5;
        let base_f = self.config.base_height as f32;
        let (h, inv_norm) = self.eval_height_at(wx, wz);
        let terrain_dist = (wy_f - h) * inv_norm;
        let mut dist = terrain_dist;

        let allow_caves = self.config.caves && fine_level <= 1;
        let rel_y = wy_f - base_f;
        let in_cave_y = allow_caves && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
        if in_cave_y {
            let cave_dist = self.eval_cave_at(wx, wy, wz, fine_level);
            let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
            dist = dist.max(cave_dist.min(roof_cap));
        }

        let density = encode_distance_f32(dist * inv_step);
        let mat = if density < NaturalSample::SURFACE {
            classify_material(
                &self.nz,
                terrain_dist * inv_step,
                wy_f,
                self.config.sea_level as f32,
                inv_norm,
                in_cave_y && dist > terrain_dist + 0.01,
            )
        } else {
            return NaturalSample::from_density(density, self.nz.rock);
        };
        NaturalSample::from_density(density, mat)
    }

    /// 为指定粗 LOD 区块的激活 1:2 过渡面稀疏填充细分辨率板条。
    pub(crate) fn fill_transition_slab_for_face(
        &self,
        lod: LodCoord,
        face: TransitionFace,
        surf_scratch: &mut SurfaceScratch,
    ) {
        if lod.level == 0 {
            return;
        }
        let Some([ox, oy, oz]) = lod.origin_voxel() else {
            return;
        };
        let fine_level = lod.level - 1;
        let fine_step = 1_i64 << fine_level;
        surf_scratch.fill_transition_slab_sparse(face, |dx, dy, dz| {
            let wx = ox + i64::from(dx) * fine_step;
            let wy = oy + i64::from(dy) * fine_step;
            let wz = oz + i64::from(dz) * fine_step;
            self.sample_lod_natural_point(fine_level, wx, wy, wz)
        });
    }

    /// 生成指定 LOD 区块的自然曲面网格（仅在等值面穿越边带或细过渡面存在穿越时写入 `out`）。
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
        out.vertices.clear();
        out.indices.clear();
        out.enclosed_underground = false;
        let fill_slabs = |surf: &mut SurfaceScratch| {
            if lod.level > 0 && spec.faces != 0 {
                for face in TransitionFace::ALL {
                    if (spec.faces & face.bit()) != 0 {
                        self.fill_transition_slab_for_face(lod, face, surf);
                    }
                }
            }
        };
        match self.fill_lod_halo_impl(lod, gen_scratch, surf_scratch, false) {
            LodHaloFill::EmptyNoBuffers => {}
            LodHaloFill::EmptyWithBuffers(coarse_side_is_air) => {
                if lod.level > 0 && spec.faces != 0 {
                    fill_slabs(surf_scratch);
                    if surf_scratch.any_transition_slab_has_surface(spec.faces, coarse_side_is_air)
                    {
                        surf_scratch.extract_mc_transvoxel_decoded(lod.level, spec, out);
                    }
                }
            }
            LodHaloFill::SunlitSurface => {
                fill_slabs(surf_scratch);
                surf_scratch.extract_mc_transvoxel_decoded(lod.level, spec, out);
            }
            LodHaloFill::EnclosedUnderground => {
                fill_slabs(surf_scratch);
                surf_scratch.extract_mc_transvoxel_decoded(lod.level, spec, out);
                out.enclosed_underground = true;
            }
        }
    }

    /// 判断指定 L0 区块按当前地形生成器配置是否严格位于程序化纯空天区域（全空气、无液体、无自然/洞穴地形）。
    #[must_use]
    pub fn is_chunk_uniform_sky(&self, coord: ChunkCoord) -> bool {
        let Some([_, oy, _]) = coord.origin_voxel() else {
            return false;
        };
        self.coarse_uniform_chunk(oy) == Some(VoxelSample::AIR)
    }

    /// 返回程序化地形可能包含非均匀体素（地表、海面或洞穴）的解析世界垂直包围区间（米）。
    /// 严格处于该区间之外的未编辑区域保证为均匀纯空天或均匀深岩。
    #[must_use]
    pub fn non_uniform_y_bounds_m(&self) -> (f32, f32) {
        let base = self.config.base_height as f32;
        let sea = self.config.sea_level as f32;
        let surface_min_v = base - self.max_relief - 4.0 * self.max_normalizer;
        let min_v = if self.config.caves {
            surface_min_v.min(base + CAVE_MIN_REL_Y - 4.0)
        } else {
            surface_min_v
        };
        let surface_max_v = base + self.max_relief + 2.5 * self.max_normalizer;
        let max_v = surface_max_v.max(sea + 1.0);
        (
            min_v * crate::collision::VOXEL_SIZE_METERS,
            max_v * crate::collision::VOXEL_SIZE_METERS,
        )
    }

    /// 基于 3D 局部保守单态汇总（全局 Y 早退 + 宏观倍频 5×5 局部采样 ± 解析 Lipschitz 界 + 高频倍频幅值包络 + 洞穴/海面带）
    /// 判断指定 LOD 节点是否可能包含程序化非均匀地形（地表、海面或洞穴）。
    ///
    /// 即使世界存在高海拔山峰，低洼平原/谷地上方的纯空天节点与山峰深处的纯岩节点也能基于局部高度界提前返回 `false` 避免无意义细分。
    #[must_use]
    pub fn lod_may_be_non_uniform(&self, lod: LodCoord) -> bool {
        let (min_band, max_band) = self.non_uniform_y_bounds_m();
        let size = lod.size_meters();
        let min_y = lod.coord.y as f32 * size;
        let max_y = min_y + size;
        if !(max_y > min_band && min_y < max_band) {
            return false;
        }

        let step = 1_i64 << lod.level;
        let span = i64::from(CHUNK_EDGE) * step;
        let (Some(ox), Some(oy), Some(oz)) = (
            lod.coord.x.checked_mul(span),
            lod.coord.y.checked_mul(span),
            lod.coord.z.checked_mul(span),
        ) else {
            return true;
        };

        // 节点体素垂直包围盒（含 ±step 构网 Halo 边带）
        let halo_min_y = oy.saturating_sub(step);
        let halo_max_y = oy.saturating_add(span).saturating_add(step);
        let node_min_y_v = halo_min_y as f32;
        let node_max_y_v = halo_max_y as f32;

        // 宏观倍频（Octave 0，占总起伏 16/21）在 5×5 均匀格点上采样，高频倍频（Octave 1..）直接用解析幅值包络（<= 0.75 * amp）界定，
        // 避免高频倍频双向加倍；单层 2D 五次平滑梯度噪声在全部 8×8 单位梯度对上满足 |noise| < 0.75 且 |d(noise)/du| < 3.8（单测穷举验证）。
        let relief_abs = self.config.relief.abs();
        let macro_spec = HEIGHT_OCTAVES[0];
        let macro_amp = relief_abs * macro_spec.weight * 1.4;
        let macro_cell = f32::from(1_u16 << macro_spec.shift);
        let detail_amp_bound: f32 = HEIGHT_OCTAVES[1..]
            .iter()
            .map(|o| relief_abs * o.weight * 1.4 * 0.75)
            .sum();

        const GRID_STEPS: i64 = 4; // 5x5 采样点，覆盖 [ox - step, ox + span + step]
        let total_span_x = span.saturating_add(2 * step);
        let hw = total_span_x as f32 / (2.0 * GRID_STEPS as f32) + 1.0;
        let macro_lip = macro_amp * (3.8 * 2.0 * hw / macro_cell).min(1.5);
        let local_half_band = macro_lip + detail_amp_bound;

        let base_f = self.config.base_height as f32;
        let (local_min_h, local_max_h) = if local_half_band < self.max_relief {
            let x0 = ox.saturating_sub(step);
            let z0 = oz.saturating_sub(step);
            let mut s_min = f32::INFINITY;
            let mut s_max = f32::NEG_INFINITY;
            for iz in 0..=GRID_STEPS {
                let wz = z0.saturating_add((total_span_x * iz) / GRID_STEPS);
                for ix in 0..=GRID_STEPS {
                    let wx = x0.saturating_add((total_span_x * ix) / GRID_STEPS);
                    let h0 = base_f + self.eval_height_octave_at(0, wx, wz);
                    s_min = s_min.min(h0);
                    s_max = s_max.max(h0);
                }
            }
            (
                (s_min - local_half_band).max(base_f - self.max_relief),
                (s_max + local_half_band).min(base_f + self.max_relief),
            )
        } else {
            (base_f - self.max_relief, base_f + self.max_relief)
        };

        // 1. 严格高于局部地表：全在海平面以上为纯空天，全在海平面以下为均匀纯水体（均无表面）。
        if node_min_y_v >= local_max_h + 2.5 * self.max_normalizer
            && (halo_min_y >= self.config.sea_level || halo_max_y <= self.config.sea_level)
        {
            return false;
        }

        // 2. 严格低于局部地表且不触及洞穴带：保证为均匀纯实心岩石。
        let in_cave_band = self.config.caves
            && (node_max_y_v - base_f) >= CAVE_MIN_REL_Y - 4.0
            && (node_min_y_v - base_f) <= CAVE_MAX_REL_Y + 4.0;
        if !in_cave_band && node_max_y_v <= local_min_h - 4.0 * self.max_normalizer {
            return false;
        }

        true
    }

    #[inline]
    fn eval_height_octave_at(&self, octave_idx: usize, wx: i64, wz: i64) -> f32 {
        let spec = HEIGHT_OCTAVES[octave_idx];
        let amp = self.config.relief * spec.weight * 1.4;
        let domain = HEIGHT_DOMAIN + octave_idx as u64;
        let shift = spec.shift;
        let cell = 1_i64 << shift;
        let inv_cell = 1.0_f32 / cell as f32;
        let mask = cell - 1;
        let cell_x = wx >> shift;
        let cell_z = wz >> shift;
        let tx = ((wx & mask) as f32 + 0.5) * inv_cell;
        let tz = ((wz & mask) as f32 + 0.5) * inv_cell;
        let g00 = grad2(self.config.seed, domain, cell_x, cell_z);
        let g10 = grad2(self.config.seed, domain, cell_x + 1, cell_z);
        let g01 = grad2(self.config.seed, domain, cell_x, cell_z + 1);
        let g11 = grad2(self.config.seed, domain, cell_x + 1, cell_z + 1);
        let fx = fade(tx);
        let fz = fade(tz);
        let d00 = g00[0] * tx + g00[1] * tz;
        let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
        let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
        let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);
        let nx0 = d00 + fx * (d10 - d00);
        let nx1 = d01 + fx * (d11 - d01);
        (nx0 + fz * (nx1 - nx0)) * amp
    }

    fn coarse_uniform_chunk(&self, oy: i64) -> Option<VoxelSample> {
        let base = self.config.base_height as f32;
        let min_y = oy as f32 + 0.5;
        let max_y = (oy + i64::from(CHUNK_EDGE) - 1) as f32 + 0.5;

        if min_y >= base + self.max_relief + 2.0 * self.max_normalizer {
            if oy >= self.config.sea_level {
                return Some(VoxelSample::AIR);
            }
            if oy + i64::from(CHUNK_EDGE) <= self.config.sea_level {
                return Some(water_sample());
            }
        }

        let rel_min_y = (oy - self.config.base_height) as f32 + 0.5;
        let rel_max_y = (oy + i64::from(CHUNK_EDGE) - 1 - self.config.base_height) as f32 + 0.5;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;
        if !in_cave_band && max_y <= base - self.max_relief - 4.0 * self.max_normalizer {
            return Some(self.rock_sample());
        }
        None
    }

    fn eval_height_columns(
        &self,
        ox: i64,
        oz: i64,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32, f32) {
        self.eval_height_columns_grid(ox, oz, 1, 0.5, CHUNK_EDGE_USIZE, scratch)
    }

    fn eval_height_columns_grid(
        &self,
        ox: i64,
        oz: i64,
        step: i64,
        half_voxel: f32,
        edge: usize,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32, f32) {
        let base = self.config.base_height as f32;
        let relief = self.config.relief;
        let area = edge * edge;
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        let mut max_norm = 1.0_f32;

        // 分层累加高度与梯度，避免每列重新计算大坐标除法。
        scratch.heights[..area].fill(base);
        scratch.grad_x[..area].fill(0.0);
        scratch.grad_z[..area].fill(0.0);

        for (octave_idx, spec) in HEIGHT_OCTAVES.iter().enumerate() {
            let amp = relief * spec.weight * 1.4;
            let domain = HEIGHT_DOMAIN + octave_idx as u64;
            let shift = spec.shift;
            let cell = 1_i64 << shift;
            let inv_cell = 1.0_f32 / cell as f32;
            let mask = cell - 1;

            // 对 shift >= 5，整块在同一晶格内；shift = 4 也只需按列所在晶格求值。
            let mut cached_lx = i64::MIN;
            let mut cached_lz = i64::MIN;
            let mut g00 = [0.0_f32; 2];
            let mut g10 = [0.0_f32; 2];
            let mut g01 = [0.0_f32; 2];
            let mut g11 = [0.0_f32; 2];

            for lz_local in 0..edge {
                let wz = oz + lz_local as i64 * step;
                let cell_z = wz >> shift;
                let tz = ((wz & mask) as f32 + half_voxel) * inv_cell;
                let fz = fade(tz);
                let dfz = fade_deriv(tz);

                for lx_local in 0..edge {
                    let wx = ox + lx_local as i64 * step;
                    let cell_x = wx >> shift;
                    if cell_x != cached_lx || cell_z != cached_lz {
                        cached_lx = cell_x;
                        cached_lz = cell_z;
                        g00 = grad2(self.config.seed, domain, cell_x, cell_z);
                        g10 = grad2(self.config.seed, domain, cell_x + 1, cell_z);
                        g01 = grad2(self.config.seed, domain, cell_x, cell_z + 1);
                        g11 = grad2(self.config.seed, domain, cell_x + 1, cell_z + 1);
                    }

                    let tx = ((wx & mask) as f32 + half_voxel) * inv_cell;
                    let fx = fade(tx);
                    let dfx = fade_deriv(tx);

                    let d00 = g00[0] * tx + g00[1] * tz;
                    let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
                    let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
                    let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);

                    let nx0 = d00 + fx * (d10 - d00);
                    let nx1 = d01 + fx * (d11 - d01);
                    let val = nx0 + fz * (nx1 - nx0);

                    let dnx0_dx = dfx * (d10 - d00) + g00[0] + fx * (g10[0] - g00[0]);
                    let dnx1_dx = dfx * (d11 - d01) + g01[0] + fx * (g11[0] - g01[0]);
                    let gx = (dnx0_dx + fz * (dnx1_dx - dnx0_dx)) * inv_cell;

                    let dnx0_dz = g00[1] + fx * (g10[1] - g00[1]);
                    let dnx1_dz = g01[1] + fx * (g11[1] - g01[1]);
                    let gz = (dfz * (nx1 - nx0) + dnx0_dz + fz * (dnx1_dz - dnx0_dz)) * inv_cell;

                    let col = lx_local + edge * lz_local;
                    scratch.heights[col] += val * amp;
                    scratch.grad_x[col] += gx * amp;
                    scratch.grad_z[col] += gz * amp;
                }
            }
        }

        for col in 0..area {
            let h = scratch.heights[col];
            min_h = min_h.min(h);
            max_h = max_h.max(h);
            let gx = scratch.grad_x[col];
            let gz = scratch.grad_z[col];
            let norm = (1.0 + gx * gx + gz * gz).sqrt();
            max_norm = max_norm.max(norm);
            scratch.inv_normals[col] = 1.0 / norm;
        }
        (min_h, max_h, max_norm)
    }

    fn eval_cave_coarse(
        &self,
        ox: i64,
        oy: i64,
        oz: i64,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32) {
        self.eval_cave_coarse_grid(ox, oy, oz, COARSE_STEP as i64, COARSE_EDGE, scratch)
    }

    fn eval_cave_coarse_grid(
        &self,
        ox: i64,
        oy: i64,
        oz: i64,
        coarse_step: i64,
        coarse_edge: usize,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32) {
        let mut c_min = f32::INFINITY;
        let mut c_max = f32::NEG_INFINITY;
        for gz in 0..coarse_edge {
            let wz = oz + gz as i64 * coarse_step;
            for gy in 0..coarse_edge {
                let wy = oy + gy as i64 * coarse_step;
                let base_idx = coarse_edge * (gy + coarse_edge * gz);
                for gx in 0..coarse_edge {
                    let wx = ox + gx as i64 * coarse_step;
                    let dist = eval_cave_raw(self.config.seed, wx, wy, wz);
                    c_min = c_min.min(dist);
                    c_max = c_max.max(dist);
                    scratch.cave_coarse[base_idx + gx] = dist;
                }
            }
        }
        (c_min, c_max)
    }

    fn eval_height_at(&self, wx: i64, wz: i64) -> (f32, f32) {
        let mut h = self.config.base_height as f32;
        let mut grad_x = 0.0_f32;
        let mut grad_z = 0.0_f32;
        let relief = self.config.relief;
        for (octave_idx, spec) in HEIGHT_OCTAVES.iter().enumerate() {
            let amp = relief * spec.weight * 1.4;
            let domain = HEIGHT_DOMAIN + octave_idx as u64;
            let shift = spec.shift;
            let cell = 1_i64 << shift;
            let inv_cell = 1.0_f32 / cell as f32;
            let mask = cell - 1;
            let cell_x = wx >> shift;
            let cell_z = wz >> shift;
            let tx = ((wx & mask) as f32 + 0.5) * inv_cell;
            let tz = ((wz & mask) as f32 + 0.5) * inv_cell;
            let g00 = grad2(self.config.seed, domain, cell_x, cell_z);
            let g10 = grad2(self.config.seed, domain, cell_x + 1, cell_z);
            let g01 = grad2(self.config.seed, domain, cell_x, cell_z + 1);
            let g11 = grad2(self.config.seed, domain, cell_x + 1, cell_z + 1);
            let fx = fade(tx);
            let fz = fade(tz);
            let dfx = fade_deriv(tx);
            let dfz = fade_deriv(tz);
            let d00 = g00[0] * tx + g00[1] * tz;
            let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
            let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
            let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);
            let nx0 = d00 + fx * (d10 - d00);
            let nx1 = d01 + fx * (d11 - d01);
            h += (nx0 + fz * (nx1 - nx0)) * amp;
            let dnx0_dx = dfx * (d10 - d00) + g00[0] + fx * (g10[0] - g00[0]);
            let dnx1_dx = dfx * (d11 - d01) + g01[0] + fx * (g11[0] - g01[0]);
            grad_x += (dnx0_dx + fz * (dnx1_dx - dnx0_dx)) * inv_cell * amp;
            let dnx0_dz = g00[1] + fx * (g10[1] - g00[1]);
            let dnx1_dz = g01[1] + fx * (g11[1] - g01[1]);
            grad_z += (dfz * (nx1 - nx0) + dnx0_dz + fz * (dnx1_dz - dnx0_dz)) * inv_cell * amp;
        }
        (h, 1.0 / (1.0 + grad_x * grad_x + grad_z * grad_z).sqrt())
    }

    fn eval_cave_at(&self, wx: i64, wy: i64, wz: i64, fine_level: u8) -> f32 {
        let fine_step = 1_i64 << fine_level;
        let gs = COARSE_STEP as i64 * fine_step;
        let offset = if fine_level == 0 { 0 } else { 2 * fine_step };
        let gx0 = (wx - offset).div_euclid(gs) * gs + offset;
        let gy0 = (wy - offset).div_euclid(gs) * gs + offset;
        let gz0 = (wz - offset).div_euclid(gs) * gs + offset;
        let inv_gs = 1.0_f32 / gs as f32;
        let fx = (wx - gx0) as f32 * inv_gs;
        let fy = (wy - gy0) as f32 * inv_gs;
        let fz = (wz - gz0) as f32 * inv_gs;

        let sample = |ox: i64, oy: i64, oz: i64| eval_cave_raw(self.config.seed, ox, oy, oz);
        let c000 = sample(gx0, gy0, gz0);
        let c100 = if fx > 0.0 {
            sample(gx0 + gs, gy0, gz0)
        } else {
            c000
        };
        let c010 = if fy > 0.0 {
            sample(gx0, gy0 + gs, gz0)
        } else {
            c000
        };
        let c110 = if fx > 0.0 && fy > 0.0 {
            sample(gx0 + gs, gy0 + gs, gz0)
        } else if fx > 0.0 {
            c100
        } else {
            c010
        };
        let c001 = if fz > 0.0 {
            sample(gx0, gy0, gz0 + gs)
        } else {
            c000
        };
        let c101 = if fz > 0.0 {
            if fx > 0.0 {
                sample(gx0 + gs, gy0, gz0 + gs)
            } else {
                c001
            }
        } else {
            c100
        };
        let c011 = if fz > 0.0 {
            if fy > 0.0 {
                sample(gx0, gy0 + gs, gz0 + gs)
            } else {
                c001
            }
        } else {
            c010
        };
        let c111 = if fz > 0.0 {
            if fx > 0.0 && fy > 0.0 {
                sample(gx0 + gs, gy0 + gs, gz0 + gs)
            } else if fx > 0.0 {
                c101
            } else {
                c011
            }
        } else {
            c110
        };

        let x00 = c000 + fx * (c100 - c000);
        let x10 = c010 + fx * (c110 - c010);
        let x01 = c001 + fx * (c101 - c001);
        let x11 = c011 + fx * (c111 - c011);
        let y0 = x00 + fy * (x10 - x00);
        let y1 = x01 + fy * (x11 - x01);
        y0 + fz * (y1 - y0)
    }
}

#[inline]
fn eval_cave_raw(seed: u64, wx: i64, wy: i64, wz: i64) -> f32 {
    let (n1, n2) = noise3_pair(seed, CAVE_DOMAIN_A, CAVE_DOMAIN_B, 5, wx, wy, wz);
    let n3 = noise3(seed, CAVE_DOMAIN_C, 4, wx, wy, wz);
    let r2 = n1 * n1 + n2 * n2 + 0.04 * n3;
    (CAVE_THRESHOLD - r2) * CAVE_DIST_SCALE
}

#[inline]
const fn classify_material(
    nz: &TerrainNz,
    terrain_depth: f32,
    wy_f: f32,
    sea_f: f32,
    inv_norm: f32,
    cave_wall: bool,
) -> NonZeroU16 {
    if terrain_depth <= -3.5 || cave_wall {
        nz.rock
    } else if wy_f <= sea_f + 2.0 {
        nz.sand
    } else if inv_norm < 0.64 {
        nz.rock
    } else if terrain_depth <= -1.2 {
        nz.soil
    } else if inv_norm < 0.74 {
        nz.rock
    } else {
        nz.grass
    }
}

#[inline]
fn sample_coarse_trilinear(
    coarse: &[f32; LOD_CAVE_VOLUME],
    stride: usize,
    lx: u8,
    ly: u8,
    lz: u8,
) -> f32 {
    let bx = usize::from(lx >> 2);
    let by = usize::from(ly >> 2);
    let bz = usize::from(lz >> 2);
    let fx = f32::from(lx & 3) * 0.25;
    let fy = f32::from(ly & 3) * 0.25;
    let fz = f32::from(lz & 3) * 0.25;

    let i000 = bx + stride * (by + stride * bz);
    let i010 = i000 + stride;
    let i001 = i000 + stride * stride;
    let i011 = i010 + stride * stride;

    let c00 = coarse[i000] + fx * (coarse[i000 + 1] - coarse[i000]);
    let c10 = coarse[i010] + fx * (coarse[i010 + 1] - coarse[i010]);
    let c01 = coarse[i001] + fx * (coarse[i001 + 1] - coarse[i001]);
    let c11 = coarse[i011] + fx * (coarse[i011 + 1] - coarse[i011]);

    let c0 = c00 + fy * (c10 - c00);
    let c1 = c01 + fy * (c11 - c01);
    c0 + fz * (c1 - c0)
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "显式四舍五入并 clamp 到 u8 值域后量化"
)]
pub(crate) fn encode_distance_f32(dist: f32) -> u8 {
    (f32::from(NaturalSample::SURFACE) + f32::from(NaturalSample::UNITS_PER_VOXEL) * dist)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
const fn rock_sample(rock_id: NaturalId) -> VoxelSample {
    VoxelSample {
        natural: NaturalSample::saturated(rock_id),
        block: voxel::BlockId(0),
        liquid: LiquidId(0),
    }
}

#[inline]
const fn water_sample() -> VoxelSample {
    VoxelSample {
        natural: NaturalSample::AIR,
        block: voxel::BlockId(0),
        liquid: WATER_ID,
    }
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn fade_deriv(t: f32) -> f32 {
    30.0 * t * t * (t - 1.0) * (t - 1.0)
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn grad2(seed: u64, domain: u64, ix: i64, iz: i64) -> [f32; 2] {
    const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const GRADS2: [[f32; 2]; 8] = [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [S, S],
        [-S, S],
        [S, -S],
        [-S, -S],
    ];
    let h = mix64(
        seed ^ domain
            ^ (ix as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (iz as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
    );
    GRADS2[(h & 7) as usize]
}

#[inline]
fn grad3_dot(seed_domain: u64, corner: [i64; 3], delta: [f32; 3]) -> f32 {
    let h = mix64(
        seed_domain
            ^ (corner[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (corner[1] as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (corner[2] as u64).wrapping_mul(0x1656_67B1_9E37_79F9),
    );
    let [dx, dy, dz] = delta;
    match (h & 15) as usize {
        0 => dx + dy,
        1 => -dx + dy,
        2 => dx - dy,
        3 => -dx - dy,
        4 => dx + dz,
        5 => -dx + dz,
        6 => dx - dz,
        7 => -dx - dz,
        8 => dy + dz,
        9 => -dy + dz,
        10 => dy - dz,
        11 => -dy - dz,
        12 => dx + dy,
        13 => -dx + dy,
        14 => -dy + dz,
        _ => -dy - dz,
    }
}

fn noise3_pair(
    seed: u64,
    domain_a: u64,
    domain_b: u64,
    shift: u8,
    wx: i64,
    wy: i64,
    wz: i64,
) -> (f32, f32) {
    let cell = 1_i64 << shift;
    let mask = cell - 1;
    let inv = 1.0_f32 / cell as f32;

    let ix = wx >> shift;
    let iy = wy >> shift;
    let iz = wz >> shift;

    let tx = ((wx & mask) as f32 + 0.5) * inv;
    let ty = ((wy & mask) as f32 + 0.5) * inv;
    let tz = ((wz & mask) as f32 + 0.5) * inv;

    let fx = fade(tx);
    let fy = fade(ty);
    let fz = fade(tz);

    let eval_domain = |domain: u64| {
        let sd = seed ^ domain;
        let c000 = grad3_dot(sd, [ix, iy, iz], [tx, ty, tz]);
        let c100 = grad3_dot(sd, [ix + 1, iy, iz], [tx - 1.0, ty, tz]);
        let c010 = grad3_dot(sd, [ix, iy + 1, iz], [tx, ty - 1.0, tz]);
        let c110 = grad3_dot(sd, [ix + 1, iy + 1, iz], [tx - 1.0, ty - 1.0, tz]);
        let c001 = grad3_dot(sd, [ix, iy, iz + 1], [tx, ty, tz - 1.0]);
        let c101 = grad3_dot(sd, [ix + 1, iy, iz + 1], [tx - 1.0, ty, tz - 1.0]);
        let c011 = grad3_dot(sd, [ix, iy + 1, iz + 1], [tx, ty - 1.0, tz - 1.0]);
        let c111 = grad3_dot(sd, [ix + 1, iy + 1, iz + 1], [tx - 1.0, ty - 1.0, tz - 1.0]);

        let x00 = c000 + fx * (c100 - c000);
        let x10 = c010 + fx * (c110 - c010);
        let x01 = c001 + fx * (c101 - c001);
        let x11 = c011 + fx * (c111 - c011);

        let y0 = x00 + fy * (x10 - x00);
        let y1 = x01 + fy * (x11 - x01);
        (y0 + fz * (y1 - y0)) * 0.85
    };

    (eval_domain(domain_a), eval_domain(domain_b))
}

fn noise3(seed: u64, domain: u64, shift: u8, wx: i64, wy: i64, wz: i64) -> f32 {
    let cell = 1_i64 << shift;
    let mask = cell - 1;
    let inv = 1.0_f32 / cell as f32;

    let ix = wx >> shift;
    let iy = wy >> shift;
    let iz = wz >> shift;

    let tx = ((wx & mask) as f32 + 0.5) * inv;
    let ty = ((wy & mask) as f32 + 0.5) * inv;
    let tz = ((wz & mask) as f32 + 0.5) * inv;

    let fx = fade(tx);
    let fy = fade(ty);
    let fz = fade(tz);

    let sd = seed ^ domain;
    let c000 = grad3_dot(sd, [ix, iy, iz], [tx, ty, tz]);
    let c100 = grad3_dot(sd, [ix + 1, iy, iz], [tx - 1.0, ty, tz]);
    let c010 = grad3_dot(sd, [ix, iy + 1, iz], [tx, ty - 1.0, tz]);
    let c110 = grad3_dot(sd, [ix + 1, iy + 1, iz], [tx - 1.0, ty - 1.0, tz]);
    let c001 = grad3_dot(sd, [ix, iy, iz + 1], [tx, ty, tz - 1.0]);
    let c101 = grad3_dot(sd, [ix + 1, iy, iz + 1], [tx - 1.0, ty, tz - 1.0]);
    let c011 = grad3_dot(sd, [ix, iy + 1, iz + 1], [tx, ty - 1.0, tz - 1.0]);
    let c111 = grad3_dot(sd, [ix + 1, iy + 1, iz + 1], [tx - 1.0, ty - 1.0, tz - 1.0]);

    let x00 = c000 + fx * (c100 - c000);
    let x10 = c010 + fx * (c110 - c010);
    let x01 = c001 + fx * (c101 - c001);
    let x11 = c011 + fx * (c111 - c011);

    let y0 = x00 + fy * (x10 - x00);
    let y1 = x01 + fy * (x11 - x01);

    (y0 + fz * (y1 - y0)) * 0.85
}

#[cfg(test)]
mod tests {
    use voxel::ChunkIndex;

    use super::*;

    #[test]
    fn generator_is_deterministic_and_folds_uniform_sky_and_rock() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let surface_a = generator.generate_chunk(ChunkCoord::new(1, 0, -2));
        let surface_b = generator.generate_chunk(ChunkCoord::new(1, 0, -2));
        for idx in ChunkIndex::all() {
            assert_eq!(surface_a.get(idx), surface_b.get(idx));
        }

        let sky = generator.generate_chunk(ChunkCoord::new(0, 4, 0));
        assert_eq!(sky.uniform_value(), Some(VoxelSample::AIR));
        assert_eq!(sky.memory_usage().heap_bytes, 0);

        let rock = generator.generate_chunk(ChunkCoord::new(0, -6, 0));
        assert_eq!(rock.uniform_value(), Some(generator.rock_sample()));
        assert_eq!(rock.memory_usage().heap_bytes, 0);
    }

    #[test]
    fn surface_contains_multiple_materials_and_handles_far_coords() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut seen = [false; 5];
        for cz in -2..=2 {
            for cx in -2..=2 {
                let chunk = generator.generate_chunk(ChunkCoord::new(cx, 0, cz));
                for idx in ChunkIndex::all() {
                    let mat = chunk.get(idx).natural.material().0 as usize;
                    if mat < seen.len() {
                        seen[mat] = true;
                    }
                }
            }
        }
        assert!(seen[1..=4].iter().all(|&present| present));

        let far = generator.generate_chunk(ChunkCoord::new(3_000_000, 0, -3_000_000));
        assert!(far.memory_usage().total_bytes() > 0);
    }

    #[test]
    fn lod_halo_folds_sky_and_disables_l2_l3_caves() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gen_scratch = WorldgenScratch::default();
        let mut surf_scratch = SurfaceScratch::default();

        // L1..L3 天空与深岩 O(1) 早退，不触发 SurfaceScratch 分配。
        for level in 1..=3 {
            assert!(!generator.fill_lod_halo(
                LodCoord::new(level, ChunkCoord::new(0, 4, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
            ));
            assert!(!generator.fill_lod_halo(
                LodCoord::new(level, ChunkCoord::new(0, -6, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
            ));
        }
        assert_eq!(surf_scratch.memory_bytes(), 0);

        // L2 / L3 关闭地下高频洞穴（完全位于洞穴带内的地下块折叠为纯岩，且地表块与关闭洞穴配置完全一致）。
        assert!(!generator.fill_lod_halo(
            LodCoord::new(2, ChunkCoord::new(0, -2, 0)),
            &mut gen_scratch,
            &mut surf_scratch,
        ));
        let no_caves = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let mut geom_caves = SurfaceGeometry::default();
        let mut geom_no_caves = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            LodCoord::new(2, ChunkCoord::new(0, -1, 0)),
            &mut gen_scratch,
            &mut surf_scratch,
            TransitionSpec::NONE,
            &mut geom_caves,
        );
        no_caves.generate_lod_mesh_into(
            LodCoord::new(2, ChunkCoord::new(0, -1, 0)),
            &mut gen_scratch,
            &mut surf_scratch,
            TransitionSpec::NONE,
            &mut geom_no_caves,
        );
        assert_eq!(geom_caves, geom_no_caves);

        // L1..L3 地表块均能直接生成有效网格，且地表块顶点保留天光。
        let mut geom = SurfaceGeometry::default();
        for level in 0..=3 {
            generator.generate_lod_mesh_into(
                LodCoord::new(level, ChunkCoord::new(0, 0, 0)),
                &mut gen_scratch,
                &mut surf_scratch,
                TransitionSpec::NONE,
                &mut geom,
            );
            assert!(!geom.is_empty(), "L{level} 地表块应产出非空自然曲面");
            assert!(
                !geom.enclosed_underground,
                "L{level} 地表块不应标记为地下封闭零天光块"
            );
        }

        // 完整埋藏于地表以下的未编辑 L1 洞穴块应标记 enclosed_underground=true（用于物理免阴影投射）。
        let mut found_dark_l1 = false;
        'search: for cy in -4..=-2 {
            for cz in -3..=3 {
                for cx in -3..=3 {
                    generator.generate_lod_mesh_into(
                        LodCoord::new(1, ChunkCoord::new(cx, cy, cz)),
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom,
                    );
                    if !geom.is_empty() {
                        assert!(
                            geom.enclosed_underground,
                            "深层地下封闭 L1 洞穴块 ({cx},{cy},{cz}) 必须标记 enclosed_underground"
                        );
                        found_dark_l1 = true;
                        break 'search;
                    }
                }
            }
        }
        assert!(
            found_dark_l1,
            "应能定位至少一个非空深层地下 L1 洞穴块用于回归验证"
        );
    }

    #[test]
    fn procedural_l1_transition_slab_aligns_bit_exact_with_l0_boundary() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let l1 = LodCoord::new(1, ChunkCoord::new(-1, 0, 0));
        let mut l1_geom = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            l1,
            &mut gs,
            &mut ss,
            TransitionSpec::uniform(TransitionFace::PosX.bit()),
            &mut l1_geom,
        );
        assert!(!l1_geom.is_empty());

        // 验证 sample_lod_natural_point(0, ...) 与 generate_chunk_with(...) 在 L0 边界 x=0 面逐体素位级一致
        let l0_chunk = generator.generate_chunk_with(ChunkCoord::new(0, 0, 0), &mut gs);
        for z in 0..32_u8 {
            for y in 0..32_u8 {
                let expected = l0_chunk
                    .get(voxel::LocalPos::new(0, y, z).unwrap().index())
                    .natural;
                let sampled = generator.sample_lod_natural_point(0, 0, i64::from(y), i64::from(z));
                assert_eq!(
                    sampled.density(),
                    expected.density(),
                    "L1 TransitionSlab (0,{y},{z}) 密度必须与 L0 块逐位一致"
                );
                assert_eq!(
                    sampled.material(),
                    expected.material(),
                    "L1 TransitionSlab (0,{y},{z}) 材质必须与 L0 块逐位一致"
                );
            }
        }
    }

    #[test]
    fn height_octave_lipschitz_constant_is_strictly_bounded_below_3_8() {
        const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
        const GRADS: [[f32; 2]; 8] = [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [S, S],
            [-S, S],
            [S, -S],
            [-S, -S],
        ];
        let mut max_abs_val = 0.0_f32;
        let mut max_abs_deriv = 0.0_f32;
        for &g00 in &GRADS {
            for &g10 in &GRADS {
                for &g01 in &GRADS {
                    for &g11 in &GRADS {
                        for iu in 0..=20 {
                            let tx = iu as f32 / 20.0;
                            let fx = fade(tx);
                            let dfx = fade_deriv(tx);
                            for iv in 0..=20 {
                                let tz = iv as f32 / 20.0;
                                let fz = fade(tz);
                                let d00 = g00[0] * tx + g00[1] * tz;
                                let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
                                let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
                                let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);
                                let nx0 = d00 + fx * (d10 - d00);
                                let nx1 = d01 + fx * (d11 - d01);
                                let val = nx0 + fz * (nx1 - nx0);
                                let dnx0_dx = dfx * (d10 - d00) + g00[0] + fx * (g10[0] - g00[0]);
                                let dnx1_dx = dfx * (d11 - d01) + g01[0] + fx * (g11[0] - g01[0]);
                                let d_dx = dnx0_dx + fz * (dnx1_dx - dnx0_dx);
                                max_abs_val = max_abs_val.max(val.abs());
                                max_abs_deriv = max_abs_deriv.max(d_dx.abs());
                            }
                        }
                    }
                }
            }
        }
        assert!(
            max_abs_val < 0.75,
            "单倍频噪声幅值上界应严格小于 0.75，实得 {max_abs_val}"
        );
        assert!(
            max_abs_deriv < 3.8,
            "单倍频轴向导数上界应严格小于 3.8，实得 {max_abs_deriv}"
        );
    }

    #[test]
    fn high_relief_3d_lipschitz_pruning_has_zero_false_negatives_and_prunes_valley_sky() {
        let generator = TerrainGenerator::new(TerrainConfig {
            seed: 0x5645_5244_414E_5431,
            base_height: 0,
            sea_level: -400,
            relief: 400.0,
            caves: false,
        });
        let mut scratch = WorldgenScratch::default();
        let (min_band_m, max_band_m) = generator.non_uniform_y_bounds_m();
        assert!(
            max_band_m > 180.0 && min_band_m < -180.0,
            "高起伏山脉全局垂直带应超过 ±180m，实得 [{min_band_m}, {max_band_m}]"
        );

        let mut pruned_inside_global_band = 0_usize;
        let mut non_uniform_checked = 0_usize;
        for cz in -3..=3_i64 {
            for cx in -3..=3_i64 {
                for cy in -10..=10_i64 {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    let lod = LodCoord::l0(coord);
                    let min_y_m = cy as f32 * 16.0;
                    let max_y_m = min_y_m + 16.0;
                    let in_global = max_y_m > min_band_m && min_y_m < max_band_m;
                    let predicted = generator.lod_may_be_non_uniform(lod);
                    let chunk = generator.generate_chunk_with(coord, &mut scratch);
                    if chunk.uniform_value().is_none() {
                        non_uniform_checked += 1;
                        assert!(
                            predicted,
                            "零漏剪不变量违反：非均匀高起伏块 {coord:?} 被 lod_may_be_non_uniform 误判为均匀"
                        );
                    } else if in_global && !predicted {
                        pruned_inside_global_band += 1;
                    }
                }
            }
        }
        assert!(non_uniform_checked > 0);
        assert!(
            pruned_inside_global_band > 0,
            "高起伏山脉场景中，谷地上空与山峰深底位于全局垂直带内的纯空/纯岩块应被 3D 局部 Lipschitz 界成功剪除"
        );
    }
}
