use std::num::NonZeroU16;

use mesher::{
    FIELD_EDGE, FIELD_EDGE2, SurfaceGeometry, SurfaceScratch, TransitionFace, TransitionSpec,
};
use voxel::{
    CHUNK_EDGE, CHUNK_EDGE_USIZE, ChunkCoord, ChunkData, LiquidId, NaturalId, NaturalSample,
    VoxelSample,
};

use crate::{
    content::ContentRegistry,
    lod::LodCoord,
    lod_tree::{LodContentBounds, RegionClass},
};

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

pub(crate) const WATER_ID: LiquidId = LiquidId(1);
const FIELD_AREA: usize = FIELD_EDGE * FIELD_EDGE;
const HALF_EDGE: usize = 2 * FIELD_EDGE + 1; // 73：覆盖 36 粗格中心对齐 [-half, 0, +half] 的半步长网格
const HALF_AREA: usize = HALF_EDGE * HALF_EDGE;
const COARSE_STEP: usize = 4;
const COARSE_EDGE: usize = CHUNK_EDGE_USIZE / COARSE_STEP + 1; // 9
const LOD_CAVE_EDGE: usize = FIELD_EDGE / COARSE_STEP + 1; // 10
const LOD_CAVE_VOLUME: usize = LOD_CAVE_EDGE * LOD_CAVE_EDGE * LOD_CAVE_EDGE; // 1000

/// 统一多尺度 3×3×3 中心对齐二项式滤波核权重（`[1, 2, 1]³`，总权重 `64`，零相位偏移）。
const FILTER_WEIGHTS_27: [u32; 27] = [
    1, 2, 1, 2, 4, 2, 1, 2, 1, // dz = -1
    2, 4, 2, 4, 8, 4, 2, 4, 2, // dz = 0
    1, 2, 1, 2, 4, 2, 1, 2, 1, // dz = +1
];

/// 支持超过 16 种材质且与遍历顺序无关的确定性材质计票器（供程序化与编辑滤波金字塔共用）。
#[derive(Default)]
pub(crate) struct MaterialVoteCounter {
    inline: [(u16, u32); 16],
    inline_len: usize,
    overflow: Vec<(u16, u32)>,
}

impl MaterialVoteCounter {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.inline_len = 0;
        self.overflow.clear();
    }

    #[inline]
    pub(crate) fn add_weighted(&mut self, id: u16, weight: u32) {
        if id == 0 || weight == 0 {
            return;
        }
        for entry in &mut self.inline[..self.inline_len] {
            if entry.0 == id {
                entry.1 = entry.1.saturating_add(weight);
                return;
            }
        }
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = (id, weight);
            self.inline_len += 1;
            return;
        }
        for entry in &mut self.overflow {
            if entry.0 == id {
                entry.1 = entry.1.saturating_add(weight);
                return;
            }
        }
        self.overflow.push((id, weight));
    }

    #[inline]
    pub(crate) fn add(&mut self, id: u16) {
        self.add_weighted(id, 1);
    }

    #[inline]
    pub(crate) fn majority_id(&self) -> u16 {
        let mut best_id = 0_u16;
        let mut best_cnt = 0_u32;
        for &(id, cnt) in self.inline[..self.inline_len]
            .iter()
            .chain(self.overflow.iter())
        {
            if cnt > best_cnt || (cnt == best_cnt && id < best_id) {
                best_id = id;
                best_cnt = cnt;
            }
        }
        best_id
    }
}

/// 统一多尺度 3×3×3 中心对齐二项式滤波算子（零相位偏移体积密度均值 + 表层实体材质覆盖率优先投票）。
///
/// 无论样本来自程序化生成器还是手工编辑的 `ChunkData`，在同一滤波核下产出完全一致的 L1–L4
/// 远景密度与表层材质（消除 `L3` 禁洞、`L4` 粗格地层加厚、`L5` 仅编辑保细柱与 `N1` 双标）。
#[inline]
pub(crate) fn filter_natural_27tap(
    step_f: f32,
    samples: &[NaturalSample; 27],
    surface_votes: &mut MaterialVoteCounter,
    solid_votes: &mut MaterialVoteCounter,
) -> (u8, NaturalId) {
    let mut weighted_d = 0_u32;
    let mut all_air = true;
    let mut all_sat_solid = true;
    for (&s, &w) in samples.iter().zip(FILTER_WEIGHTS_27.iter()) {
        let d = s.density();
        weighted_d += w * u32::from(d);
        all_air &= d == u8::MAX;
        all_sat_solid &= d == 0;
    }

    if all_air {
        let cd = encode_distance_f32((127.0 / 64.0) / step_f);
        return (cd, NaturalId(0));
    }

    let avg_dist_l0 = (weighted_d as f32 * (1.0 / 64.0) - 128.0) * (1.0 / 64.0);
    let cd = encode_distance_f32(avg_dist_l0 / step_f);
    if cd >= NaturalSample::SURFACE {
        return (cd, NaturalId(0));
    }

    if all_sat_solid {
        let first_mat = samples[13].material();
        if samples.iter().all(|s| s.material() == first_mat) {
            return (cd, first_mat);
        }
    }

    surface_votes.clear();
    solid_votes.clear();
    for (&s, &w) in samples.iter().zip(FILTER_WEIGHTS_27.iter()) {
        let d = s.density();
        if d < NaturalSample::SURFACE {
            let m = s.material().0;
            if m != 0 {
                if d > 0 {
                    surface_votes.add_weighted(m, w);
                }
                solid_votes.add_weighted(m, w);
            }
        }
    }
    let mat_id = surface_votes.majority_id();
    let winner = if mat_id != 0 {
        mat_id
    } else {
        solid_votes.majority_id()
    };
    (cd, NaturalId(winner))
}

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

/// 可跨 Chunk 复用的地形生成工作缓冲（热路径零重复堆分配）。
#[derive(Debug)]
pub struct WorldgenScratch {
    heights: [f32; FIELD_AREA],
    inv_normals: [f32; FIELD_AREA],
    grad_x: [f32; FIELD_AREA],
    grad_z: [f32; FIELD_AREA],
    cave_coarse: [f32; LOD_CAVE_VOLUME],
    /// 统一多尺度滤波金字塔使用的半步长（`73×73`）2D 高度列与 3 层滚动 Z 平面缓冲（按需懒初始化）。
    half_heights: Vec<f32>,
    half_inv_normals: Vec<f32>,
    half_grad_x: Vec<f32>,
    half_grad_z: Vec<f32>,
    half_planes: Vec<NaturalSample>,
    /// L0 对齐 4 格洞穴缓存（供 L1/L2 半步长过滤复用，按需扩容）。
    cave_l0_grid: Vec<f32>,
}

impl Default for WorldgenScratch {
    fn default() -> Self {
        Self {
            heights: [0.0; FIELD_AREA],
            inv_normals: [1.0; FIELD_AREA],
            grad_x: [0.0; FIELD_AREA],
            grad_z: [0.0; FIELD_AREA],
            cave_coarse: [-16.0; LOD_CAVE_VOLUME],
            half_heights: Vec::new(),
            half_inv_normals: Vec::new(),
            half_grad_x: Vec::new(),
            half_grad_z: Vec::new(),
            half_planes: Vec::new(),
            cave_l0_grid: Vec::new(),
        }
    }
}

impl WorldgenScratch {
    fn ensure_half_buffers(&mut self) {
        if self.half_heights.len() < HALF_AREA {
            self.half_heights.resize(HALF_AREA, 0.0);
            self.half_inv_normals.resize(HALF_AREA, 1.0);
            self.half_grad_x.resize(HALF_AREA, 0.0);
            self.half_grad_z.resize(HALF_AREA, 0.0);
            self.half_planes.resize(3 * HALF_AREA, NaturalSample::AIR);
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
    pub(crate) const fn rock_sample(&self) -> VoxelSample {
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
        let oy_i128 = i128::from(oy);
        let base_i128 = i128::from(self.config.base_height);
        let max_y_i128 = oy_i128 + i128::from(CHUNK_EDGE) - 1;
        let rel_min_y = (oy_i128 - base_i128) as f32 + 0.5;
        let rel_max_y = (max_y_i128 - base_i128) as f32 + 0.5;
        let min_y_f = oy as f32 + 0.5;
        let max_y_f = max_y_i128 as f32 + 0.5;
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
            if oy_i128 + i128::from(CHUNK_EDGE) <= i128::from(self.config.sea_level) {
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
            let h = scratch.heights[col];
            let inv_norm = scratch.inv_normals[col];
            let wy = oy + i64::from(ly);
            let wy_f = wy as f32 + 0.5;
            let terrain_dist = (wy_f - h) * inv_norm;

            let mut dist = terrain_dist;
            if cave_active {
                let rel_y = (i128::from(wy) - base_i128) as f32 + 0.5;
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
        let step = i128::from(lod.step());
        let step_f = step as f32;
        let half_voxel = 0.5_f32;
        let halo_ox = i128::from(ox) - 2 * step;
        let halo_oy = i128::from(oy) - 2 * step;
        let halo_oz = i128::from(oz) - 2 * step;

        if lod.level == 0 {
            return self.fill_l0_halo_impl(
                halo_ox,
                halo_oy,
                halo_oz,
                scratch,
                surf_scratch,
                fill_uniform,
            );
        }

        let half = step >> 1;
        let half_ox = halo_ox - half;
        let half_oy = halo_oy - half;
        let half_oz = halo_oz - half;

        let base_i = i128::from(self.config.base_height);
        let base_f = self.config.base_height as f32;
        let min_y_i = half_oy;
        let max_y_i = half_oy + (HALF_EDGE as i128 - 1) * half;
        let min_y_f = min_y_i as f32 + half_voxel;
        let max_y_f = max_y_i as f32 + half_voxel;

        // 彻底移除 L3（粗层按级禁洞）：L1..L4 统一保留原生洞穴场，小细洞由统一 27 点低通滤波自然消隐，大溶洞与石拱自然保留。
        let rel_min_y = (min_y_i - base_i) as f32 + half_voxel;
        let rel_max_y = (max_y_i - base_i) as f32 + half_voxel;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let mat_rock = self.palette.rock;
        let rock_margin = 4.0 * self.max_normalizer;
        let air_margin = 2.5 * self.max_normalizer;
        let sat_solid_coarse = encode_distance_f32(-2.0 / step_f);
        let sat_air_coarse = encode_distance_f32((127.0 / 64.0) / step_f);

        if min_y_f >= base_f + self.max_relief + air_margin {
            return fill_uniform_state(surf_scratch, sat_air_coarse, NaturalId(0));
        }
        let deep_below_surface = max_y_f <= base_f - self.max_relief - rock_margin;
        if !in_cave_band && deep_below_surface {
            return fill_uniform_state(surf_scratch, sat_solid_coarse, mat_rock);
        }

        scratch.ensure_half_buffers();
        let (min_h, _max_h) = if deep_below_surface {
            (base_f - self.max_relief, base_f + self.max_relief)
        } else {
            let (min_h, max_h, max_norm) = self.eval_height_columns_into(
                half_ox,
                half_oz,
                half,
                half_voxel,
                HALF_EDGE,
                &mut scratch.half_heights,
                &mut scratch.half_inv_normals,
                &mut scratch.half_grad_x,
                &mut scratch.half_grad_z,
            );
            if min_y_f >= max_h + 2.5 * max_norm {
                return fill_uniform_state(surf_scratch, sat_air_coarse, NaturalId(0));
            }
            if !in_cave_band && max_y_f <= min_h - 4.0 * max_norm {
                return fill_uniform_state(surf_scratch, sat_solid_coarse, mat_rock);
            }
            (min_h, max_h)
        };

        // 为 L1/L2 (half < 4) 预建对齐 4 格的 L0 洞穴子网格，确保与 L0 generate_chunk_with 逐比特一致；
        // L3/L4 (half >= 4) 每个半步长格点本身即为 4 的倍数，可直接精确求值 eval_cave_raw。
        let mut cave_active = false;
        let mut cave_grid_info = (0_i128, 0_i128, 0_i128, 0_usize, 0_usize);
        if in_cave_band {
            let cave_y_lo = base_i + CAVE_MIN_REL_Y.floor() as i128 - 1;
            let cave_y_hi = base_i + CAVE_MAX_REL_Y.ceil() as i128 + 1;
            let eff_y_lo = min_y_i.max(cave_y_lo);
            let eff_y_hi = max_y_i.min(cave_y_hi);
            if eff_y_lo <= eff_y_hi {
                if half < COARSE_STEP as i128 {
                    let gs = COARSE_STEP as i128;
                    let max_x_i = half_ox + (HALF_EDGE as i128 - 1) * half;
                    let max_z_i = half_oz + (HALF_EDGE as i128 - 1) * half;
                    let cx0 = half_ox.div_euclid(gs) * gs;
                    let cx1 = max_x_i.div_euclid(gs) * gs + gs;
                    let cy0 = eff_y_lo.div_euclid(gs) * gs;
                    let cy1 = eff_y_hi.div_euclid(gs) * gs + gs;
                    let cz0 = half_oz.div_euclid(gs) * gs;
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
                    if deep_below_surface || max_y_f <= min_h - rock_margin {
                        if c_max <= -2.2 {
                            return fill_uniform_state(surf_scratch, sat_solid_coarse, mat_rock);
                        }
                        if c_min >= 2.2 {
                            return fill_uniform_state(surf_scratch, sat_air_coarse, NaturalId(0));
                        }
                    }
                    cave_active = c_max > -2.2;
                    cave_grid_info = (cx0, cy0, cz0, nx, ny);
                } else {
                    // L3/L4：半步长格点已是 4 的倍数，按需逐层精确采样。
                    cave_active = true;
                }
            }
        }

        let (densities, materials) = surf_scratch.halo_buffers_mut();
        let sea_f = self.config.sea_level as f32;
        let seed = self.config.seed;
        let nz_palette = self.nz;
        let half_heights = &scratch.half_heights[..HALF_AREA];
        let half_inv_normals = &scratch.half_inv_normals[..HALF_AREA];
        let cave_l0_grid = &scratch.cave_l0_grid;
        let (cx0, cy0, cz0, c_nx, c_ny) = cave_grid_info;
        let use_cave_grid = cave_active && half < COARSE_STEP as i128;

        let fill_half_z_plane = |hz: usize, dst_plane: &mut [NaturalSample]| {
            let wz = half_oz + hz as i128 * half;
            let h_row = &half_heights[hz * HALF_EDGE..(hz + 1) * HALF_EDGE];
            let n_row = &half_inv_normals[hz * HALF_EDGE..(hz + 1) * HALF_EDGE];
            for hy in 0..HALF_EDGE {
                let wy = half_oy + hy as i128 * half;
                let wy_f = wy as f32 + half_voxel;
                let rel_y = (wy - base_i) as f32 + half_voxel;
                let in_cave_y = cave_active && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
                let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                let row_off = hy * HALF_EDGE;

                if deep_below_surface && !in_cave_y {
                    dst_plane[row_off..row_off + HALF_EDGE]
                        .fill(NaturalSample::saturated(mat_rock));
                    continue;
                }

                for hx in 0..HALF_EDGE {
                    let wx = half_ox + hx as i128 * half;
                    let terrain_dist = if deep_below_surface {
                        -4.0
                    } else {
                        (wy_f - h_row[hx]) * n_row[hx]
                    };
                    let mut dist = terrain_dist;
                    if in_cave_y {
                        let cave_dist = if use_cave_grid {
                            sample_l0_cave_grid(cave_l0_grid, cx0, cy0, cz0, c_nx, c_ny, wx, wy, wz)
                        } else {
                            eval_cave_raw(seed, wx, wy, wz)
                        };
                        dist = dist.max(cave_dist.min(roof_cap));
                    }
                    let d = encode_distance_f32(dist);
                    dst_plane[row_off + hx] = if d < NaturalSample::SURFACE {
                        // 彻底移除 L4（粗格地层加厚）：始终使用真实 L0 物理深度 terrain_dist 分类材质。
                        let mat = if deep_below_surface {
                            nz_palette.rock
                        } else {
                            classify_material(
                                &nz_palette,
                                terrain_dist,
                                wy_f,
                                sea_f,
                                n_row[hx],
                                in_cave_y && dist > terrain_dist + 0.01,
                            )
                        };
                        NaturalSample::from_density(d, mat)
                    } else {
                        NaturalSample::from_density(d, nz_palette.rock)
                    };
                }
            }
        };

        let planes = &mut scratch.half_planes[..3 * HALF_AREA];
        let (p0, rest) = planes.split_at_mut(HALF_AREA);
        let (p1, p2) = rest.split_at_mut(HALF_AREA);
        let plane_slots = [p0, p1, p2];
        fill_half_z_plane(0, plane_slots[0]);

        let mut surface_votes = MaterialVoteCounter::default();
        let mut solid_votes = MaterialVoteCounter::default();
        let mut or_acc = 0_u8;
        let mut and_acc = u8::MAX;

        for fz in 0..FIELD_EDGE {
            let hz_mid = 2 * fz + 1;
            let hz_hi = hz_mid + 1;
            let slot_lo = (hz_mid - 1) % 3;
            let slot_mid = hz_mid % 3;
            let slot_hi = hz_hi % 3;
            fill_half_z_plane(hz_mid, plane_slots[slot_mid]);
            fill_half_z_plane(hz_hi, plane_slots[slot_hi]);

            let z_off = fz * FIELD_EDGE2;
            let pl_lo = &*plane_slots[slot_lo];
            let pl_mid = &*plane_slots[slot_mid];
            let pl_hi = &*plane_slots[slot_hi];

            for fy in 0..FIELD_EDGE {
                let hy0 = 2 * fy;
                let y_lo = hy0 * HALF_EDGE;
                let y_mid = (hy0 + 1) * HALF_EDGE;
                let y_hi = (hy0 + 2) * HALF_EDGE;
                let row = z_off + fy * FIELD_EDGE;

                for fx in 0..FIELD_EDGE {
                    let hx0 = 2 * fx;
                    let samples = [
                        pl_lo[y_lo + hx0],
                        pl_lo[y_lo + hx0 + 1],
                        pl_lo[y_lo + hx0 + 2],
                        pl_lo[y_mid + hx0],
                        pl_lo[y_mid + hx0 + 1],
                        pl_lo[y_mid + hx0 + 2],
                        pl_lo[y_hi + hx0],
                        pl_lo[y_hi + hx0 + 1],
                        pl_lo[y_hi + hx0 + 2],
                        pl_mid[y_lo + hx0],
                        pl_mid[y_lo + hx0 + 1],
                        pl_mid[y_lo + hx0 + 2],
                        pl_mid[y_mid + hx0],
                        pl_mid[y_mid + hx0 + 1],
                        pl_mid[y_mid + hx0 + 2],
                        pl_mid[y_hi + hx0],
                        pl_mid[y_hi + hx0 + 1],
                        pl_mid[y_hi + hx0 + 2],
                        pl_hi[y_lo + hx0],
                        pl_hi[y_lo + hx0 + 1],
                        pl_hi[y_lo + hx0 + 2],
                        pl_hi[y_mid + hx0],
                        pl_hi[y_mid + hx0 + 1],
                        pl_hi[y_mid + hx0 + 2],
                        pl_hi[y_hi + hx0],
                        pl_hi[y_hi + hx0 + 1],
                        pl_hi[y_hi + hx0 + 2],
                    ];
                    let (density, mat) = filter_natural_27tap(
                        step_f,
                        &samples,
                        &mut surface_votes,
                        &mut solid_votes,
                    );
                    or_acc |= density;
                    and_acc &= density;
                    densities[row + fx] = density;
                    materials[row + fx] = mat;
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

    fn fill_l0_halo_impl(
        &self,
        halo_ox: i128,
        halo_oy: i128,
        halo_oz: i128,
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

        let half_voxel = 0.5_f32;
        let base_i = i128::from(self.config.base_height);
        let base_f = self.config.base_height as f32;
        let min_y_f = halo_oy as f32 + half_voxel;
        let max_y_f = (halo_oy + (FIELD_EDGE as i128 - 1)) as f32 + half_voxel;
        let rel_min_y = (halo_oy - base_i) as f32 + half_voxel;
        let rel_max_y = (halo_oy + (FIELD_EDGE as i128 - 1) - base_i) as f32 + half_voxel;
        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;

        let mat_rock = self.palette.rock;
        let rock_margin = 4.0 * self.max_normalizer;
        if min_y_f >= base_f + self.max_relief + 2.5 * self.max_normalizer {
            return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
        }
        let deep_below_surface = max_y_f <= base_f - self.max_relief - rock_margin;
        if !in_cave_band && deep_below_surface {
            return fill_uniform_state(surf_scratch, 0, mat_rock);
        }

        let (min_h, _max_h) = if deep_below_surface {
            (base_f - self.max_relief, base_f + self.max_relief)
        } else {
            let (min_h, max_h, max_norm) =
                self.eval_height_columns_grid(halo_ox, halo_oz, 1, half_voxel, FIELD_EDGE, scratch);
            if min_y_f >= max_h + 2.5 * max_norm {
                return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
            }
            if !in_cave_band && max_y_f <= min_h - 4.0 * max_norm {
                return fill_uniform_state(surf_scratch, 0, mat_rock);
            }
            (min_h, max_h)
        };

        let mut cave_active = false;
        let mut cave_grid_info = (0_i128, 0_i128, 0_i128, 0_usize, 0_usize);
        if in_cave_band {
            let gs = COARSE_STEP as i128;
            let cx0 = halo_ox.div_euclid(gs) * gs;
            let cx1 = (halo_ox + (FIELD_EDGE as i128 - 1) + (gs - 1)).div_euclid(gs) * gs;
            let cy0 = halo_oy.div_euclid(gs) * gs;
            let cy1 = (halo_oy + (FIELD_EDGE as i128 - 1) + (gs - 1)).div_euclid(gs) * gs;
            let cz0 = halo_oz.div_euclid(gs) * gs;
            let cz1 = (halo_oz + (FIELD_EDGE as i128 - 1) + (gs - 1)).div_euclid(gs) * gs;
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
            if deep_below_surface || max_y_f <= min_h - rock_margin {
                if c_max <= -2.2 {
                    return fill_uniform_state(surf_scratch, 0, mat_rock);
                }
                if c_min >= 2.2 {
                    return fill_uniform_state(surf_scratch, u8::MAX, NaturalId(0));
                }
            }
            cave_active = c_max > -2.2;
            cave_grid_info = (cx0, cy0, cz0, nx, ny);
        }

        let (densities, materials) = surf_scratch.halo_buffers_mut();
        let sea_f = self.config.sea_level as f32;
        let (cx0, cy0, cz0, c_nx, c_ny) = cave_grid_info;
        let mut or_acc = 0_u8;
        let mut and_acc = u8::MAX;

        for fz in 0..FIELD_EDGE {
            let wz = halo_oz + fz as i128;
            let z_off = fz * FIELD_EDGE2;
            let h_row = &scratch.heights[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
            let n_row = &scratch.inv_normals[fz * FIELD_EDGE..(fz + 1) * FIELD_EDGE];
            for fy in 0..FIELD_EDGE {
                let wy = halo_oy + fy as i128;
                let wy_f = wy as f32 + half_voxel;
                let rel_y = (wy - base_i) as f32 + half_voxel;
                let in_cave_y = cave_active && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
                let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                let row = z_off + fy * FIELD_EDGE;
                for fx in 0..FIELD_EDGE {
                    let wx = halo_ox + fx as i128;
                    let terrain_dist = if deep_below_surface {
                        -4.0
                    } else {
                        (wy_f - h_row[fx]) * n_row[fx]
                    };
                    let mut dist = terrain_dist;
                    if in_cave_y {
                        let cave_dist = sample_l0_cave_grid(
                            &scratch.cave_l0_grid,
                            cx0,
                            cy0,
                            cz0,
                            c_nx,
                            c_ny,
                            wx,
                            wy,
                            wz,
                        );
                        dist = dist.max(cave_dist.min(roof_cap));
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
                                wy_f,
                                sea_f,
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
            return LodHaloFill::EmptyWithBuffers(!has_inside);
        }
        if deep_below_surface || max_y_f <= min_h - rock_margin {
            LodHaloFill::EnclosedUnderground
        } else {
            LodHaloFill::SunlitSurface
        }
    }

    /// 采样 L0 精确程序化自然体素（与 `generate_chunk_with` 逐比特一致，支持扩展 `i128` 边带坐标）。
    #[inline]
    #[must_use]
    pub(crate) fn sample_l0_natural_point_i128(
        &self,
        wx: i128,
        wy: i128,
        wz: i128,
    ) -> NaturalSample {
        self.sample_l0_voxel_i128(wx, wy, wz).natural
    }

    /// 采样 L0 精确程序化三列体素（含自然密度/材质与海平面以下水体，与 `generate_chunk_with` 逐比特一致）。
    #[inline]
    #[must_use]
    pub fn sample_l0_voxel(&self, wx: i64, wy: i64, wz: i64) -> VoxelSample {
        self.sample_l0_voxel_i128(i128::from(wx), i128::from(wy), i128::from(wz))
    }

    #[inline]
    #[must_use]
    pub(crate) fn sample_l0_voxel_i128(&self, wx: i128, wy: i128, wz: i128) -> VoxelSample {
        let wy_f = wy as f32 + 0.5;
        let (h, inv_norm) = self.eval_height_at_i128(wx, wz);
        let terrain_dist = (wy_f - h) * inv_norm;
        let mut dist = terrain_dist;

        let rel_y = (wy - i128::from(self.config.base_height)) as f32 + 0.5;
        let in_cave_y = self.config.caves && (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y);
        if in_cave_y {
            let cave_dist = self.eval_cave_at_l0_i128(wx, wy, wz);
            let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
            dist = dist.max(cave_dist.min(roof_cap));
        }

        let density = encode_distance_f32(dist);
        let natural = if density < NaturalSample::SURFACE {
            let mat = classify_material(
                &self.nz,
                terrain_dist,
                wy_f,
                self.config.sea_level as f32,
                inv_norm,
                in_cave_y && dist > terrain_dist + 0.01,
            );
            NaturalSample::from_density(density, mat)
        } else {
            NaturalSample::from_density(density, self.nz.rock)
        };
        let liquid = if !natural.is_inside()
            && wy < i128::from(self.config.sea_level)
            && terrain_dist > -1.0
        {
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

    /// 采样指定 `fine_level`（`0..=3`）在世界 L0 体素点 `(wx, wy, wz)` 处的统一多尺度滤波自然体素
    ///（与 `fill_lod_halo_impl` 严格逐比特一致，确保所有 `L0↔L1..L3↔L4` 过渡板条水密对齐）。
    #[cfg(test)]
    #[must_use]
    pub(crate) fn sample_lod_natural_point(
        &self,
        fine_level: u8,
        wx: i64,
        wy: i64,
        wz: i64,
    ) -> NaturalSample {
        self.sample_lod_natural_point_i128(
            fine_level,
            i128::from(wx),
            i128::from(wy),
            i128::from(wz),
        )
    }

    #[must_use]
    pub(crate) fn sample_lod_natural_point_i128(
        &self,
        fine_level: u8,
        wx: i128,
        wy: i128,
        wz: i128,
    ) -> NaturalSample {
        if fine_level == 0 {
            return self.sample_l0_natural_point_i128(wx, wy, wz);
        }
        let step = 1_i128 << fine_level;
        let half = step >> 1;
        let mut samples = [NaturalSample::AIR; 27];
        let mut idx = 0_usize;
        for dz in -1_i128..=1 {
            for dy in -1_i128..=1 {
                for dx in -1_i128..=1 {
                    samples[idx] = self.sample_l0_natural_point_i128(
                        wx + dx * half,
                        wy + dy * half,
                        wz + dz * half,
                    );
                    idx += 1;
                }
            }
        }
        let mut surface_votes = MaterialVoteCounter::default();
        let mut solid_votes = MaterialVoteCounter::default();
        let (density, mat) =
            filter_natural_27tap(step as f32, &samples, &mut surface_votes, &mut solid_votes);
        if density < NaturalSample::SURFACE
            && let Some(nz) = NonZeroU16::new(mat.0)
        {
            NaturalSample::from_density(density, nz)
        } else {
            NaturalSample::from_density(density, self.nz.rock)
        }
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
        let fine_step = 1_i128 << fine_level;
        surf_scratch.fill_transition_slab_sparse(face, |dx, dy, dz| {
            let wx = i128::from(ox) + i128::from(dx) * fine_step;
            let wy = i128::from(oy) + i128::from(dy) * fine_step;
            let wz = i128::from(oz) + i128::from(dz) * fine_step;
            self.sample_lod_natural_point_i128(fine_level, wx, wy, wz)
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

    /// 返回当前程序化地形生成器的 3D 每轴内容边界（水平 X/Z 无界，垂直 Y 收缩到解析非均匀带）。
    #[must_use]
    pub fn content_bounds(&self) -> LodContentBounds {
        let (min_y, max_y) = self.non_uniform_y_bounds_m();
        LodContentBounds::y_band(min_y, max_y)
    }

    /// 将单态分类结果映射为对应的确定性均匀体素样本；[`RegionClass::MaybeSurface`] 返回 `None`。
    #[inline]
    #[must_use]
    pub const fn uniform_sample_for_class(&self, class: RegionClass) -> Option<VoxelSample> {
        match class {
            RegionClass::AlwaysAir => Some(VoxelSample::AIR),
            RegionClass::AlwaysWater => Some(water_sample()),
            RegionClass::AlwaysSolid => Some(self.rock_sample()),
            RegionClass::MaybeSurface => None,
        }
    }

    /// 保守判定单个 32³ L0 区块按程序化基线是否保证为均匀单态（纯空天、纯水体或深岩），
    /// 命中时返回对应的确定性均匀体素样本，否则返回 `None`。
    #[must_use]
    pub fn classify_chunk_uniform(&self, coord: ChunkCoord) -> Option<VoxelSample> {
        let [_, oy, _] = coord.origin_voxel()?;
        if let Some(sample) = self.coarse_uniform_chunk(oy) {
            return Some(sample);
        }
        let chunk_m = crate::collision::CHUNK_SIZE_METERS;
        let min_m = [
            coord.x as f32 * chunk_m,
            coord.y as f32 * chunk_m,
            coord.z as f32 * chunk_m,
        ];
        let max_m = [min_m[0] + chunk_m, min_m[1] + chunk_m, min_m[2] + chunk_m];
        self.uniform_sample_for_class(self.classify_region(min_m, max_m))
    }

    /// 对任意 3D 世界空间包围盒 `[min_m, max_m)`（米）执行保守单态/表面分类。
    ///
    /// 复用 O(1) 全局高度早退 + 宏观倍频 5×5 局部采样 ± 解析 Lipschitz 斜率界 +
    /// 高频倍频幅值包络 + 洞穴/海面带判定：
    /// - [`RegionClass::AlwaysAir`]：区域内（含构网边带）保证全为均匀空气；
    /// - [`RegionClass::AlwaysWater`]：区域内（含构网边带）保证全为均匀纯水体（非实心岩）；
    /// - [`RegionClass::AlwaysSolid`]：区域内（含构网边带）保证全为均匀实心岩石；
    /// - [`RegionClass::MaybeSurface`]：可能包含地表、海面、洞穴等非均匀几何。
    #[must_use]
    pub fn classify_region(&self, min_m: [f32; 3], max_m: [f32; 3]) -> RegionClass {
        if !min_m.iter().chain(max_m.iter()).all(|v| v.is_finite()) {
            return RegionClass::MaybeSurface;
        }
        let lo_m = [
            min_m[0].min(max_m[0]),
            min_m[1].min(max_m[1]),
            min_m[2].min(max_m[2]),
        ];
        let hi_m = [
            min_m[0].max(max_m[0]),
            min_m[1].max(max_m[1]),
            min_m[2].max(max_m[2]),
        ];

        let inv_voxel = 1.0_f32 / crate::collision::VOXEL_SIZE_METERS;
        let vx0_f = (lo_m[0] * inv_voxel).floor();
        let vx1_f = (hi_m[0] * inv_voxel).ceil();
        let vy0_f = (lo_m[1] * inv_voxel).floor();
        let vy1_f = (hi_m[1] * inv_voxel).ceil();
        let vz0_f = (lo_m[2] * inv_voxel).floor();
        let vz1_f = (hi_m[2] * inv_voxel).ceil();
        const MAX_SAFE_VOXEL_F: f32 = 1.0e15;
        if [vx0_f, vx1_f, vy0_f, vy1_f, vz0_f, vz1_f]
            .iter()
            .any(|v| v.abs() > MAX_SAFE_VOXEL_F)
        {
            return RegionClass::MaybeSurface;
        }

        let ox = vx0_f as i64;
        let oy = vy0_f as i64;
        let oz = vz0_f as i64;
        let span_x = (vx1_f as i64).saturating_sub(ox).max(0);
        let span_y = (vy1_f as i64).saturating_sub(oy).max(0);
        let span_z = (vz1_f as i64).saturating_sub(oz).max(0);

        // 与 `fill_l0_halo_impl` / `fill_lod_halo_impl` 实际采样范围严格对齐的构网 Halo 边带（体素）：
        // - L0 (`step == 1`)：`oy - 2 ..= oy + 33`（中心 `+0.5`），覆盖 `(-2, +2)`；
        // - L1..=L4 (`step > 1`)：`half = step >> 1`，采样 `[oy - 2*step - half, oy + 32*step + step + half]`
        //   （体素中心 `+0.5`），覆盖 `(-(2*step + half), +(step + half + 1))`。
        let max_span = span_x.max(span_y).max(span_z);
        let step = (max_span / i64::from(CHUNK_EDGE)).max(1);
        let (halo_neg, halo_pos) = if step == 1 {
            (2_i64, 2_i64)
        } else {
            let half = step >> 1;
            (2 * step + half, step + half + 1)
        };
        let halo_min_y = oy.saturating_sub(halo_neg);
        let halo_max_y = oy.saturating_add(span_y).saturating_add(halo_pos);
        let node_min_y_v = halo_min_y as f32;
        let node_max_y_v = halo_max_y as f32;

        // O(1) 全局高度早退仅在 Halo 扩充之后执行，确保低估 Halo 不会误剪真实含表面粗块。
        let halo_min_y_m = node_min_y_v * crate::collision::VOXEL_SIZE_METERS;
        let halo_max_y_m = node_max_y_v * crate::collision::VOXEL_SIZE_METERS;
        let (min_band, max_band) = self.non_uniform_y_bounds_m();
        if halo_min_y_m >= max_band {
            return RegionClass::AlwaysAir;
        }
        if halo_max_y_m <= min_band {
            return RegionClass::AlwaysSolid;
        }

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

        const GRID_STEPS: i64 = 4; // 5x5 采样点，覆盖含 Halo 的 X/Z 包围范围
        let total_span_x = span_x.saturating_add(halo_neg).saturating_add(halo_pos);
        let total_span_z = span_z.saturating_add(halo_neg).saturating_add(halo_pos);
        let hw_x = total_span_x as f32 / (2.0 * GRID_STEPS as f32) + 1.0;
        let hw_z = total_span_z as f32 / (2.0 * GRID_STEPS as f32) + 1.0;
        let macro_lip = macro_amp * (3.8 * (hw_x + hw_z) / macro_cell).min(1.5);
        let local_half_band = macro_lip + detail_amp_bound;

        let base_f = self.config.base_height as f32;
        let (local_min_h, local_max_h) = if local_half_band < self.max_relief {
            let x0 = ox.saturating_sub(halo_neg);
            let z0 = oz.saturating_sub(halo_neg);
            let mut s_min = f32::INFINITY;
            let mut s_max = f32::NEG_INFINITY;
            for iz in 0..=GRID_STEPS {
                let dz = (i128::from(total_span_z) * i128::from(iz)) / i128::from(GRID_STEPS);
                let wz =
                    (i128::from(z0) + dz).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
                for ix in 0..=GRID_STEPS {
                    let dx = (i128::from(total_span_x) * i128::from(ix)) / i128::from(GRID_STEPS);
                    let wx = (i128::from(x0) + dx).clamp(i128::from(i64::MIN), i128::from(i64::MAX))
                        as i64;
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

        // 1. 严格高于局部地表：全在海平面以上为纯空天，全在海平面以下为均匀纯水体（均无实体表面，但语义严格区分）。
        if node_min_y_v >= local_max_h + 2.5 * self.max_normalizer {
            if halo_min_y >= self.config.sea_level {
                return RegionClass::AlwaysAir;
            }
            if halo_max_y <= self.config.sea_level {
                return RegionClass::AlwaysWater;
            }
        }

        // 2. 严格低于局部地表且不触及洞穴带：保证为均匀纯实心岩石。
        let in_cave_band = self.config.caves
            && (node_max_y_v - base_f) >= CAVE_MIN_REL_Y - 4.0
            && (node_min_y_v - base_f) <= CAVE_MAX_REL_Y + 4.0;
        if !in_cave_band && node_max_y_v <= local_min_h - 4.0 * self.max_normalizer {
            return RegionClass::AlwaysSolid;
        }

        RegionClass::MaybeSurface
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
        let g10 = grad2(self.config.seed, domain, cell_x.wrapping_add(1), cell_z);
        let g01 = grad2(self.config.seed, domain, cell_x, cell_z.wrapping_add(1));
        let g11 = grad2(
            self.config.seed,
            domain,
            cell_x.wrapping_add(1),
            cell_z.wrapping_add(1),
        );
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

    /// 无边带 O(1) 全局高度区间均匀单态快检：仅在 `[min_y, max_incl_y]` 保证全为纯空、纯水或深岩时返回确定性样本。
    #[inline]
    pub(crate) fn coarse_uniform_y_range(
        &self,
        min_y: i64,
        max_incl_y: i64,
    ) -> Option<VoxelSample> {
        if min_y > max_incl_y {
            return None;
        }
        let rel_min_y = (i128::from(min_y) - i128::from(self.config.base_height)) as f32 + 0.5;
        let rel_max_y = (i128::from(max_incl_y) - i128::from(self.config.base_height)) as f32 + 0.5;

        if rel_min_y >= self.max_relief + 2.0 * self.max_normalizer {
            if min_y >= self.config.sea_level {
                return Some(VoxelSample::AIR);
            }
            if max_incl_y < self.config.sea_level {
                return Some(water_sample());
            }
        }

        let in_cave_band =
            self.config.caves && rel_max_y >= CAVE_MIN_REL_Y && rel_min_y <= CAVE_MAX_REL_Y;
        if !in_cave_band && rel_max_y <= -self.max_relief - 4.0 * self.max_normalizer {
            return Some(self.rock_sample());
        }
        None
    }

    fn coarse_uniform_chunk(&self, oy: i64) -> Option<VoxelSample> {
        let max_incl = oy.checked_add(i64::from(CHUNK_EDGE) - 1)?;
        self.coarse_uniform_y_range(oy, max_incl)
    }

    fn eval_height_columns(
        &self,
        ox: i64,
        oz: i64,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32, f32) {
        self.eval_height_columns_grid(
            i128::from(ox),
            i128::from(oz),
            1,
            0.5,
            CHUNK_EDGE_USIZE,
            scratch,
        )
    }

    fn eval_height_columns_grid(
        &self,
        ox: i128,
        oz: i128,
        step: i128,
        half_voxel: f32,
        edge: usize,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32, f32) {
        self.eval_height_columns_into(
            ox,
            oz,
            step,
            half_voxel,
            edge,
            &mut scratch.heights,
            &mut scratch.inv_normals,
            &mut scratch.grad_x,
            &mut scratch.grad_z,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "通用 2D 高度与法向网格求值，供 32/36/73 三种网格复用缓冲"
    )]
    fn eval_height_columns_into(
        &self,
        ox: i128,
        oz: i128,
        step: i128,
        half_voxel: f32,
        edge: usize,
        heights: &mut [f32],
        inv_normals: &mut [f32],
        grad_x: &mut [f32],
        grad_z: &mut [f32],
    ) -> (f32, f32, f32) {
        let base = self.config.base_height as f32;
        let relief = self.config.relief;
        let area = edge * edge;
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        let mut max_norm = 1.0_f32;

        // 分层累加高度与梯度，避免每列重新计算大坐标除法。
        heights[..area].fill(base);
        grad_x[..area].fill(0.0);
        grad_z[..area].fill(0.0);

        for (octave_idx, spec) in HEIGHT_OCTAVES.iter().enumerate() {
            let amp = relief * spec.weight * 1.4;
            let domain = HEIGHT_DOMAIN + octave_idx as u64;
            let shift = spec.shift;
            let cell = 1_i128 << shift;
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
                let wz = oz + lz_local as i128 * step;
                let cell_z = (wz >> shift) as i64;
                let tz = ((wz & mask) as f32 + half_voxel) * inv_cell;
                let fz = fade(tz);
                let dfz = fade_deriv(tz);

                for lx_local in 0..edge {
                    let wx = ox + lx_local as i128 * step;
                    let cell_x = (wx >> shift) as i64;
                    if cell_x != cached_lx || cell_z != cached_lz {
                        cached_lx = cell_x;
                        cached_lz = cell_z;
                        g00 = grad2(self.config.seed, domain, cell_x, cell_z);
                        g10 = grad2(self.config.seed, domain, cell_x.wrapping_add(1), cell_z);
                        g01 = grad2(self.config.seed, domain, cell_x, cell_z.wrapping_add(1));
                        g11 = grad2(
                            self.config.seed,
                            domain,
                            cell_x.wrapping_add(1),
                            cell_z.wrapping_add(1),
                        );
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
                    heights[col] += val * amp;
                    grad_x[col] += gx * amp;
                    grad_z[col] += gz * amp;
                }
            }
        }

        for col in 0..area {
            let h = heights[col];
            min_h = min_h.min(h);
            max_h = max_h.max(h);
            let gx = grad_x[col];
            let gz = grad_z[col];
            let norm = (1.0 + gx * gx + gz * gz).sqrt();
            max_norm = max_norm.max(norm);
            inv_normals[col] = 1.0 / norm;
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
        let ox = i128::from(ox);
        let oy = i128::from(oy);
        let oz = i128::from(oz);
        let step = i128::from(coarse_step);
        for gz in 0..coarse_edge {
            let wz = oz + gz as i128 * step;
            for gy in 0..coarse_edge {
                let wy = oy + gy as i128 * step;
                let base_idx = coarse_edge * (gy + coarse_edge * gz);
                for gx in 0..coarse_edge {
                    let wx = ox + gx as i128 * step;
                    let dist = eval_cave_raw(self.config.seed, wx, wy, wz);
                    c_min = c_min.min(dist);
                    c_max = c_max.max(dist);
                    scratch.cave_coarse[base_idx + gx] = dist;
                }
            }
        }
        (c_min, c_max)
    }

    fn eval_height_at_i128(&self, wx: i128, wz: i128) -> (f32, f32) {
        let mut h = self.config.base_height as f32;
        let mut grad_x = 0.0_f32;
        let mut grad_z = 0.0_f32;
        let relief = self.config.relief;
        for (octave_idx, spec) in HEIGHT_OCTAVES.iter().enumerate() {
            let amp = relief * spec.weight * 1.4;
            let domain = HEIGHT_DOMAIN + octave_idx as u64;
            let shift = spec.shift;
            let cell = 1_i128 << shift;
            let inv_cell = 1.0_f32 / cell as f32;
            let mask = cell - 1;
            let cell_x = (wx >> shift) as i64;
            let cell_z = (wz >> shift) as i64;
            let tx = ((wx & mask) as f32 + 0.5) * inv_cell;
            let tz = ((wz & mask) as f32 + 0.5) * inv_cell;
            let g00 = grad2(self.config.seed, domain, cell_x, cell_z);
            let g10 = grad2(self.config.seed, domain, cell_x.wrapping_add(1), cell_z);
            let g01 = grad2(self.config.seed, domain, cell_x, cell_z.wrapping_add(1));
            let g11 = grad2(
                self.config.seed,
                domain,
                cell_x.wrapping_add(1),
                cell_z.wrapping_add(1),
            );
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

    fn eval_cave_at_l0_i128(&self, wx: i128, wy: i128, wz: i128) -> f32 {
        let gs = COARSE_STEP as i128;
        let gx0 = wx.div_euclid(gs) * gs;
        let gy0 = wy.div_euclid(gs) * gs;
        let gz0 = wz.div_euclid(gs) * gs;
        let inv_gs = 1.0_f32 / gs as f32;
        let fx = (wx - gx0) as f32 * inv_gs;
        let fy = (wy - gy0) as f32 * inv_gs;
        let fz = (wz - gz0) as f32 * inv_gs;

        let sample = |ox: i128, oy: i128, oz: i128| eval_cave_raw(self.config.seed, ox, oy, oz);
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
fn eval_cave_raw(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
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
#[expect(
    clippy::too_many_arguments,
    reason = "热路径 4-格对齐 L0 洞穴缓存三线性插值"
)]
fn sample_l0_cave_grid(
    grid: &[f32],
    cx0: i128,
    cy0: i128,
    cz0: i128,
    nx: usize,
    ny: usize,
    wx: i128,
    wy: i128,
    wz: i128,
) -> f32 {
    let rx = (wx - cx0) as usize;
    let ry = (wy - cy0) as usize;
    let rz = (wz - cz0) as usize;
    let bx = rx >> 2;
    let by = ry >> 2;
    let bz = rz >> 2;
    let fx = f32::from((rx & 3) as u8) * 0.25;
    let fy = f32::from((ry & 3) as u8) * 0.25;
    let fz = f32::from((rz & 3) as u8) * 0.25;

    let plane = nx * ny;
    let i000 = bx + nx * by + plane * bz;
    let i010 = i000 + nx;
    let i001 = i000 + plane;
    let i011 = i010 + plane;

    let c00 = grid[i000] + fx * (grid[i000 + 1] - grid[i000]);
    let c10 = grid[i010] + fx * (grid[i010 + 1] - grid[i010]);
    let c01 = grid[i001] + fx * (grid[i001 + 1] - grid[i001]);
    let c11 = grid[i011] + fx * (grid[i011 + 1] - grid[i011]);

    let c0 = c00 + fy * (c10 - c00);
    let c1 = c01 + fy * (c11 - c01);
    c0 + fz * (c1 - c0)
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
    wx: i128,
    wy: i128,
    wz: i128,
) -> (f32, f32) {
    let cell = 1_i128 << shift;
    let mask = cell - 1;
    let inv = 1.0_f32 / cell as f32;

    let ix = (wx >> shift) as i64;
    let iy = (wy >> shift) as i64;
    let iz = (wz >> shift) as i64;
    let ix1 = ix.wrapping_add(1);
    let iy1 = iy.wrapping_add(1);
    let iz1 = iz.wrapping_add(1);

    let tx = ((wx & mask) as f32 + 0.5) * inv;
    let ty = ((wy & mask) as f32 + 0.5) * inv;
    let tz = ((wz & mask) as f32 + 0.5) * inv;

    let fx = fade(tx);
    let fy = fade(ty);
    let fz = fade(tz);

    let eval_domain = |domain: u64| {
        let sd = seed ^ domain;
        let c000 = grad3_dot(sd, [ix, iy, iz], [tx, ty, tz]);
        let c100 = grad3_dot(sd, [ix1, iy, iz], [tx - 1.0, ty, tz]);
        let c010 = grad3_dot(sd, [ix, iy1, iz], [tx, ty - 1.0, tz]);
        let c110 = grad3_dot(sd, [ix1, iy1, iz], [tx - 1.0, ty - 1.0, tz]);
        let c001 = grad3_dot(sd, [ix, iy, iz1], [tx, ty, tz - 1.0]);
        let c101 = grad3_dot(sd, [ix1, iy, iz1], [tx - 1.0, ty, tz - 1.0]);
        let c011 = grad3_dot(sd, [ix, iy1, iz1], [tx, ty - 1.0, tz - 1.0]);
        let c111 = grad3_dot(sd, [ix1, iy1, iz1], [tx - 1.0, ty - 1.0, tz - 1.0]);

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

fn noise3(seed: u64, domain: u64, shift: u8, wx: i128, wy: i128, wz: i128) -> f32 {
    let cell = 1_i128 << shift;
    let mask = cell - 1;
    let inv = 1.0_f32 / cell as f32;

    let ix = (wx >> shift) as i64;
    let iy = (wy >> shift) as i64;
    let iz = (wz >> shift) as i64;
    let ix1 = ix.wrapping_add(1);
    let iy1 = iy.wrapping_add(1);
    let iz1 = iz.wrapping_add(1);

    let tx = ((wx & mask) as f32 + 0.5) * inv;
    let ty = ((wy & mask) as f32 + 0.5) * inv;
    let tz = ((wz & mask) as f32 + 0.5) * inv;

    let fx = fade(tx);
    let fy = fade(ty);
    let fz = fade(tz);

    let sd = seed ^ domain;
    let c000 = grad3_dot(sd, [ix, iy, iz], [tx, ty, tz]);
    let c100 = grad3_dot(sd, [ix1, iy, iz], [tx - 1.0, ty, tz]);
    let c010 = grad3_dot(sd, [ix, iy1, iz], [tx, ty - 1.0, tz]);
    let c110 = grad3_dot(sd, [ix1, iy1, iz], [tx - 1.0, ty - 1.0, tz]);
    let c001 = grad3_dot(sd, [ix, iy, iz1], [tx, ty, tz - 1.0]);
    let c101 = grad3_dot(sd, [ix1, iy, iz1], [tx - 1.0, ty, tz - 1.0]);
    let c011 = grad3_dot(sd, [ix, iy1, iz1], [tx, ty - 1.0, tz - 1.0]);
    let c111 = grad3_dot(sd, [ix1, iy1, iz1], [tx - 1.0, ty - 1.0, tz - 1.0]);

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
    fn lod_halo_folds_sky_and_filters_caves_across_levels() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let mut gen_scratch = WorldgenScratch::default();
        let mut surf_scratch = SurfaceScratch::default();

        // L1..L4 天空与深岩 O(1) 早退，不触发 SurfaceScratch 分配。
        for level in 1..=4 {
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

        // 移除 L3（按层关洞）后：L2 不再强制关闭洞穴，大洞穴在粗尺度通过 27 点滤波自然保留，
        // 同时完整埋藏于地表以下的深层 L2 洞穴块仍标记 enclosed_underground=true。
        let no_caves = TerrainGenerator::new(TerrainConfig {
            caves: false,
            ..TerrainConfig::default()
        });
        let mut geom = SurfaceGeometry::default();
        let mut geom_no_caves = SurfaceGeometry::default();
        let mut found_l2_cave = false;
        for cy in -1..=0 {
            for cz in -2..=2 {
                for cx in -2..=2 {
                    let coord = LodCoord::new(2, ChunkCoord::new(cx, cy, cz));
                    generator.generate_lod_mesh_into(
                        coord,
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom,
                    );
                    no_caves.generate_lod_mesh_into(
                        coord,
                        &mut gen_scratch,
                        &mut surf_scratch,
                        TransitionSpec::NONE,
                        &mut geom_no_caves,
                    );
                    if geom != geom_no_caves {
                        found_l2_cave = true;
                    }
                }
            }
        }
        assert!(
            found_l2_cave,
            "移除 L3 后，L2 粗尺度必须自然保留经过统一滤波的大洞穴几何，不再与 caves=false 完全等同"
        );
        // 高海拔高原场景（地表约 y=180 体素，L2 cy=0 覆盖 y∈[0,128) 完全位于地表之下）验证深层 L2 洞穴块标记 enclosed_underground。
        let plateau_gen = TerrainGenerator::new(TerrainConfig {
            base_height: 180,
            ..TerrainConfig::default()
        });
        let mut found_dark_l2 = false;
        'search_l2: for cz in -2..=2 {
            for cx in -2..=2 {
                plateau_gen.generate_lod_mesh_into(
                    LodCoord::new(2, ChunkCoord::new(cx, 0, cz)),
                    &mut gen_scratch,
                    &mut surf_scratch,
                    TransitionSpec::NONE,
                    &mut geom,
                );
                if !geom.is_empty() {
                    assert!(
                        geom.enclosed_underground,
                        "完全埋藏于地表以下的 L2 深层洞穴块 ({cx},0,{cz}) 必须标记 enclosed_underground"
                    );
                    found_dark_l2 = true;
                    break 'search_l2;
                }
            }
        }
        assert!(
            found_dark_l2,
            "移除 L3 后，高原地表之下的 L2 深层洞穴块应产出非空洞穴几何并标记 enclosed_underground"
        );

        // L0..L4 地表块均能直接生成有效网格，且地表块顶点保留天光。
        for level in 0..=4 {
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

        // 验证 sample_lod_natural_point(level) 与 fill_lod_halo_full(level) 在 L1/L2 逐格位级一致，
        // 保证 Transvoxel 1:2 过渡板条与细邻块体素域零缝对齐。
        for level in 1..=2_u8 {
            let lod = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
            let origin = lod.origin_voxel().unwrap();
            let step = 1_i64 << level;
            generator.fill_lod_halo_full(lod, &mut gen_scratch, &mut surf_scratch);
            let (densities, materials) = surf_scratch.halo_buffers_mut();
            for fz in [2_usize, 10, 20, 33] {
                for fy in [2_usize, 10, 20, 33] {
                    for fx in [2_usize, 10, 20, 33] {
                        let idx = fx + FIELD_EDGE * (fy + FIELD_EDGE * fz);
                        let halo = mesher::HALO as i64;
                        let wx = origin[0] + (fx as i64 - halo) * step;
                        let wy = origin[1] + (fy as i64 - halo) * step;
                        let wz = origin[2] + (fz as i64 - halo) * step;
                        let sampled = generator.sample_lod_natural_point(level, wx, wy, wz);
                        assert_eq!(
                            sampled.density(),
                            densities[idx],
                            "L{level} sample_lod_natural_point 与 fill_lod_halo_full 密度失配 ({fx},{fy},{fz})"
                        );
                        let expected_mat = if sampled.is_inside() {
                            sampled.material()
                        } else {
                            NaturalId(0)
                        };
                        assert_eq!(
                            expected_mat, materials[idx],
                            "L{level} sample_lod_natural_point 与 fill_lod_halo_full 材质失配 ({fx},{fy},{fz})"
                        );
                    }
                }
            }
        }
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

        let mut pruned_air_inside_global = 0_usize;
        let mut pruned_solid_inside_global = 0_usize;
        let mut non_uniform_checked = 0_usize;
        for cz in -3..=3_i64 {
            for cx in -3..=3_i64 {
                for cy in -10..=10_i64 {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    let min_m = [cx as f32 * 16.0, cy as f32 * 16.0, cz as f32 * 16.0];
                    let max_m = [min_m[0] + 16.0, min_m[1] + 16.0, min_m[2] + 16.0];
                    let in_global = max_m[1] > min_band_m && min_m[1] < max_band_m;
                    let class = generator.classify_region(min_m, max_m);
                    let chunk = generator.generate_chunk_with(coord, &mut scratch);
                    match chunk.uniform_value() {
                        None => {
                            non_uniform_checked += 1;
                            assert_eq!(
                                class,
                                RegionClass::MaybeSurface,
                                "零漏剪不变量违反：非均匀高起伏块 {coord:?} 被 classify_region 误判为 {class:?}"
                            );
                        }
                        Some(uniform) => {
                            if uniform == VoxelSample::AIR {
                                assert_ne!(
                                    class,
                                    RegionClass::AlwaysSolid,
                                    "纯空块 {coord:?} 不得被误判为 AlwaysSolid"
                                );
                                if in_global && class == RegionClass::AlwaysAir {
                                    pruned_air_inside_global += 1;
                                }
                            } else {
                                assert_ne!(
                                    class,
                                    RegionClass::AlwaysAir,
                                    "实心块 {coord:?} 不得被误判为 AlwaysAir"
                                );
                                if in_global && class == RegionClass::AlwaysSolid {
                                    pruned_solid_inside_global += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(non_uniform_checked > 0);
        assert!(
            pruned_air_inside_global > 0,
            "高起伏山脉场景中，谷地上空位于全局垂直带内的纯空块应被 classify_region 判为 AlwaysAir"
        );
        assert!(
            pruned_solid_inside_global > 0,
            "高起伏山脉场景中，山峰深底位于全局垂直带内的纯岩块应被 classify_region 判为 AlwaysSolid"
        );
    }

    #[test]
    fn default_classify_region_matches_uniform_sky_and_rock_with_zero_false_negatives() {
        let generator = TerrainGenerator::new(TerrainConfig::default());
        let (min_band_m, max_band_m) = generator.non_uniform_y_bounds_m();
        assert_eq!(
            generator.content_bounds(),
            LodContentBounds::y_band(min_band_m, max_band_m)
        );

        let mut scratch = WorldgenScratch::default();
        let mut saw_air = 0_usize;
        let mut saw_solid = 0_usize;
        let mut saw_surface = 0_usize;

        for cz in -3..=3_i64 {
            for cx in -3..=3_i64 {
                for cy in -8..=4_i64 {
                    let coord = ChunkCoord::new(cx, cy, cz);
                    let min_m = [cx as f32 * 16.0, cy as f32 * 16.0, cz as f32 * 16.0];
                    let max_m = [min_m[0] + 16.0, min_m[1] + 16.0, min_m[2] + 16.0];
                    let class = generator.classify_region(min_m, max_m);
                    let chunk = generator.generate_chunk_with(coord, &mut scratch);

                    match class {
                        RegionClass::AlwaysAir => {
                            saw_air += 1;
                            assert_eq!(
                                chunk.uniform_value(),
                                Some(VoxelSample::AIR),
                                "AlwaysAir 块 {coord:?} 实际生成必须严格为均匀空气"
                            );
                        }
                        RegionClass::AlwaysWater => {
                            assert_eq!(
                                chunk.uniform_value(),
                                Some(water_sample()),
                                "AlwaysWater 块 {coord:?} 实际生成必须严格为均匀纯水"
                            );
                        }
                        RegionClass::AlwaysSolid => {
                            saw_solid += 1;
                            let uniform = chunk.uniform_value().unwrap_or_else(|| {
                                panic!("AlwaysSolid 块 {coord:?} 实际生成不得包含表面")
                            });
                            assert!(
                                uniform.natural.is_inside() && uniform.liquid == LiquidId(0),
                                "AlwaysSolid 块 {coord:?} 必须为均匀实心岩而非空气或水: {uniform:?}"
                            );
                        }
                        RegionClass::MaybeSurface => {
                            saw_surface += 1;
                        }
                    }

                    if chunk.uniform_value().is_none() {
                        assert_eq!(
                            class,
                            RegionClass::MaybeSurface,
                            "非均匀块 {coord:?} 不得被 classify_region 漏剪"
                        );
                    }
                    // is_chunk_uniform_sky 仅检查 32³ 本体，classify_region 需额外覆盖 L0 -2 体素（1.0m）构网 Halo；
                    // 当本体下沿扣去 1.0m Halo 后仍高于全局非均匀带上沿时，必须归类为 AlwaysAir。
                    if generator.is_chunk_uniform_sky(coord) && min_m[1] - 1.0 >= max_band_m {
                        assert_eq!(
                            class,
                            RegionClass::AlwaysAir,
                            "连同 L0 Halo 均位于纯空天的块 {coord:?} 应归类为 AlwaysAir"
                        );
                    }
                }
            }
        }

        assert!(saw_air > 0 && saw_solid > 0 && saw_surface > 0);
        // 极端/非有限输入必须保守返回 MaybeSurface，绝不误剪。
        assert_eq!(
            generator.classify_region([f32::NAN, 100.0, 0.0], [16.0, 116.0, 16.0]),
            RegionClass::MaybeSurface
        );
        assert_eq!(
            generator.classify_region([0.0, f32::NEG_INFINITY, 0.0], [16.0, 16.0, 16.0]),
            RegionClass::MaybeSurface
        );
        // 反向传参 (max < min) 与非立方长条盒同样保持正确分类。
        assert_eq!(
            generator.classify_region([128.0, 200.0, 64.0], [0.0, 100.0, 0.0]),
            RegionClass::AlwaysAir
        );
        assert_eq!(
            generator.classify_region([0.0, -300.0, 0.0], [128.0, -200.0, 32.0]),
            RegionClass::AlwaysSolid
        );
    }

    #[test]
    fn classify_region_covers_l1_to_l4_halo_footprint_and_counterexample() {
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();

        // 审计反例：base_height=-4, relief=0, sea_level=-64, caves=false 下，
        // L4(0,0,0) ([0, 256)³) 本体虽在 max_band (-0.75m) 之上，但其 -40 体素 (-20m) 负侧 Halo 穿过地表。
        let counter_gen = TerrainGenerator::new(TerrainConfig {
            seed: 42,
            base_height: -4,
            relief: 0.0,
            sea_level: -64,
            caves: false,
        });
        let l4_zero = LodCoord::new(4, ChunkCoord::new(0, 0, 0));
        assert!(
            counter_gen.fill_lod_halo(l4_zero, &mut gs, &mut ss),
            "前置条件：反例配置下 L4(0,0,0) 的构网 Halo 确实穿过地表表面"
        );
        assert_eq!(
            counter_gen.classify_region([0.0, 0.0, 0.0], [256.0, 256.0, 256.0]),
            RegionClass::MaybeSurface,
            "Halo 扩充后执行早退，反例 L4(0,0,0) 必须保守返回 MaybeSurface"
        );

        // 覆盖 L1..=L4 负侧 (-2.5*step) 与正侧 (+1.5*step) Halo 边界：
        // 只要 fill_lod_halo 存在表面，classify_region 绝不可返回 AlwaysAir / AlwaysSolid；
        // 安全退离 Halo 范围外则正确剪枝为 AlwaysAir / AlwaysSolid。
        for level in 1..=4_u8 {
            let step = 1_i64 << level;
            let half = step >> 1;
            let size_m = crate::collision::CHUNK_SIZE_METERS * step as f32;

            // (a) 负侧 Halo：节点 [0, size_m)³ 下沿位于 y=0，经 27-tap 滤波后最低格中心位于 -2*step，
            // 半步采样下探至 -(2*step + half)。
            let neg_inside_gen = TerrainGenerator::new(TerrainConfig {
                seed: 7,
                base_height: -(2 * step) + 1,
                relief: 0.0,
                sea_level: -2048,
                caves: false,
            });
            let node_above = LodCoord::new(level, ChunkCoord::new(0, 0, 0));
            assert!(
                neg_inside_gen.fill_lod_halo(node_above, &mut gs, &mut ss),
                "L{level} 负侧 Halo 内地表必须产生表面"
            );
            assert_eq!(
                neg_inside_gen.classify_region([0.0, 0.0, 0.0], [size_m, size_m, size_m]),
                RegionClass::MaybeSurface,
                "L{level} 负侧 Halo 触及地表时不得误判为 AlwaysAir"
            );

            let neg_outside_gen = TerrainGenerator::new(TerrainConfig {
                seed: 7,
                base_height: -(2 * step + half) - 8,
                relief: 0.0,
                sea_level: -2048,
                caves: false,
            });
            assert!(!neg_outside_gen.fill_lod_halo(node_above, &mut gs, &mut ss));
            assert_eq!(
                neg_outside_gen.classify_region([0.0, 0.0, 0.0], [size_m, size_m, size_m]),
                RegionClass::AlwaysAir,
                "L{level} 负侧 Halo 安全脱离地表上方后应正确判为 AlwaysAir"
            );

            // (b) 正侧 Halo：节点 [-size_m, 0) 上沿位于 y=0，经 27-tap 滤波后最高格中心位于 +step，
            // 半步采样上探至 +(step + half)。
            let pos_inside_gen = TerrainGenerator::new(TerrainConfig {
                seed: 7,
                base_height: step,
                relief: 0.0,
                sea_level: -2048,
                caves: false,
            });
            let node_below = LodCoord::new(level, ChunkCoord::new(0, -1, 0));
            assert!(
                pos_inside_gen.fill_lod_halo(node_below, &mut gs, &mut ss),
                "L{level} 正侧 Halo 内地表必须产生表面"
            );
            assert_eq!(
                pos_inside_gen.classify_region([0.0, -size_m, 0.0], [size_m, 0.0, size_m]),
                RegionClass::MaybeSurface,
                "L{level} 正侧 Halo 触及地表时不得误判为 AlwaysSolid"
            );

            let pos_outside_gen = TerrainGenerator::new(TerrainConfig {
                seed: 7,
                base_height: (step + half) + 12,
                relief: 0.0,
                sea_level: -2048,
                caves: false,
            });
            assert!(!pos_outside_gen.fill_lod_halo(node_below, &mut gs, &mut ss));
            assert_eq!(
                pos_outside_gen.classify_region([0.0, -size_m, 0.0], [size_m, 0.0, size_m]),
                RegionClass::AlwaysSolid,
                "L{level} 正侧 Halo 安全位于地表下方深岩时应正确判为 AlwaysSolid"
            );
        }
    }

    #[test]
    fn classify_region_distinguishes_air_water_and_solid_and_sample_l0_voxel_matches_chunk() {
        let ocean_gen = TerrainGenerator::new(TerrainConfig {
            seed: 19,
            base_height: -80,
            relief: 8.0,
            sea_level: 80,
            caves: false,
        });
        assert_eq!(
            ocean_gen.classify_region([0.0, 64.0, 0.0], [16.0, 80.0, 16.0]),
            RegionClass::AlwaysAir
        );
        assert_eq!(
            ocean_gen.classify_region([0.0, 0.0, 0.0], [16.0, 16.0, 16.0]),
            RegionClass::AlwaysWater,
            "海平面以下且严格高于海底地表的均匀纯水区必须分类为 AlwaysWater，严禁与 AlwaysSolid 混淆"
        );
        assert_eq!(
            ocean_gen.classify_region([0.0, -96.0, 0.0], [16.0, -80.0, 16.0]),
            RegionClass::AlwaysSolid
        );
        assert_eq!(
            ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, 4, 0)),
            Some(VoxelSample::AIR)
        );
        assert_eq!(
            ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, 0, 0)),
            Some(water_sample())
        );
        assert_eq!(
            ocean_gen.classify_chunk_uniform(ChunkCoord::new(0, -6, 0)),
            Some(ocean_gen.rock_sample())
        );

        let default_gen = TerrainGenerator::new(TerrainConfig::default());
        let mut scratch = WorldgenScratch::default();
        for coord in [
            ChunkCoord::new(0, 0, 0),
            ChunkCoord::new(0, -1, 0),
            ChunkCoord::new(0, -4, 0),
            ChunkCoord::new(0, 4, 0),
            ChunkCoord::new(-2, 0, 3),
        ] {
            let chunk = default_gen.generate_chunk_with(coord, &mut scratch);
            let [ox, oy, oz] = coord.origin_voxel().unwrap();
            for z in (0..CHUNK_EDGE).step_by(5) {
                for y in (0..CHUNK_EDGE).step_by(5) {
                    for x in (0..CHUNK_EDGE).step_by(5) {
                        let idx = voxel::ChunkIndex::from_coords(x, y, z).unwrap();
                        let from_chunk = chunk.get(idx);
                        let from_point = default_gen.sample_l0_voxel(
                            ox + i64::from(x),
                            oy + i64::from(y),
                            oz + i64::from(z),
                        );
                        assert_eq!(
                            from_point, from_chunk,
                            "sample_l0_voxel 与 generate_chunk_with 在 {coord:?} local=({x},{y},{z}) 不一致"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn extreme_base_height_lod_cave_grid_never_panics_out_of_bounds() {
        let generator = TerrainGenerator::new(TerrainConfig {
            base_height: 100_663_296,
            relief: 0.0,
            caves: true,
            ..TerrainConfig::default()
        });
        let mut gs = WorldgenScratch::default();
        let mut ss = SurfaceScratch::default();
        let mut geom = SurfaceGeometry::default();
        generator.generate_lod_mesh_into(
            LodCoord::new(1, ChunkCoord::new(0, 1_572_863, 0)),
            &mut gs,
            &mut ss,
            TransitionSpec::NONE,
            &mut geom,
        );
        let _ = generator.sample_lod_natural_point(1, -5, 100_663_288, 64);
    }
}
