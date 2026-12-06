use std::num::NonZeroU16;

use voxel::{
    CHUNK_EDGE, CHUNK_EDGE_USIZE, ChunkCoord, ChunkData, LiquidId, NaturalId, NaturalSample,
    VoxelSample,
};

pub const MAT_GRASS: NaturalId = NaturalId(1);
pub const MAT_SOIL: NaturalId = NaturalId(2);
pub const MAT_ROCK: NaturalId = NaturalId(3);
pub const MAT_SAND: NaturalId = NaturalId(4);

const NZ_GRASS: NonZeroU16 = NonZeroU16::new(1).expect("非零材料 ID");
const NZ_SOIL: NonZeroU16 = NonZeroU16::new(2).expect("非零材料 ID");
const NZ_ROCK: NonZeroU16 = NonZeroU16::new(3).expect("非零材料 ID");
const NZ_SAND: NonZeroU16 = NonZeroU16::new(4).expect("非零材料 ID");

const WATER_ID: LiquidId = LiquidId(1);
const CHUNK_AREA: usize = CHUNK_EDGE_USIZE * CHUNK_EDGE_USIZE;
const COARSE_STEP: usize = 4;
const COARSE_EDGE: usize = CHUNK_EDGE_USIZE / COARSE_STEP + 1; // 9
const COARSE_VOLUME: usize = COARSE_EDGE * COARSE_EDGE * COARSE_EDGE; // 729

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

/// 可跨 Chunk 复用的地形生成工作缓冲（约 11 KiB，常驻 L1 缓存）。
#[derive(Debug)]
pub struct WorldgenScratch {
    heights: [f32; CHUNK_AREA],
    inv_normals: [f32; CHUNK_AREA],
    cave_coarse: [f32; COARSE_VOLUME],
}

impl Default for WorldgenScratch {
    fn default() -> Self {
        Self {
            heights: [0.0; CHUNK_AREA],
            inv_normals: [1.0; CHUNK_AREA],
            cave_coarse: [-16.0; COARSE_VOLUME],
        }
    }
}

/// 无状态确定性基础地形生成器（O(1) 均匀折叠 + 4 格粗采样洞穴插值）。
#[derive(Debug, Clone, Copy)]
pub struct TerrainGenerator {
    config: TerrainConfig,
    max_relief: f32,
    max_normalizer: f32,
}

impl TerrainGenerator {
    #[must_use]
    pub fn new(config: TerrainConfig) -> Self {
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
        Self {
            config,
            max_relief,
            max_normalizer,
        }
    }

    #[must_use]
    pub const fn config(&self) -> TerrainConfig {
        self.config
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
            return ChunkData::uniform(rock_sample());
        }

        let mut cave_active = false;
        if in_cave_band {
            let (c_min, c_max) = self.eval_cave_coarse(ox, oy, oz, scratch);
            if deep_below_surface || max_y_f <= min_h - 4.0 * max_norm {
                if c_max <= -2.2 {
                    return ChunkData::uniform(rock_sample());
                }
                if c_min >= 2.2 {
                    return ChunkData::uniform(VoxelSample::AIR);
                }
            }
            cave_active = c_max > -2.2;
        }

        let sea_f = self.config.sea_level as f32;
        let sea_i = self.config.sea_level;

        if deep_below_surface {
            return ChunkData::from_fn(|index| {
                let [lx, ly, lz] = index.coords();
                let wy = oy + i64::from(ly);
                let rel_y = (wy - self.config.base_height) as f32 + 0.5;
                let dist = if (CAVE_MIN_REL_Y..=CAVE_MAX_REL_Y).contains(&rel_y) {
                    let cave_dist = sample_coarse_trilinear(&scratch.cave_coarse, lx, ly, lz);
                    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                    (-4.0_f32).max(cave_dist.min(roof_cap))
                } else {
                    -4.0
                };
                VoxelSample {
                    natural: NaturalSample::from_density(encode_distance_f32(dist), NZ_ROCK),
                    ..VoxelSample::AIR
                }
            });
        }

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
                    let cave_dist = sample_coarse_trilinear(&scratch.cave_coarse, lx, ly, lz);
                    let roof_cap = (CAVE_MAX_REL_Y - rel_y).min(rel_y - CAVE_MIN_REL_Y);
                    dist = dist.max(cave_dist.min(roof_cap));
                }
            }

            let density = encode_distance_f32(dist);
            let mat = if terrain_dist <= -3.5 || (cave_active && dist > terrain_dist + 0.01) {
                NZ_ROCK
            } else if wy_f <= sea_f + 2.0 {
                NZ_SAND
            } else if inv_norm < 0.64 {
                NZ_ROCK
            } else if terrain_dist <= -1.2 {
                NZ_SOIL
            } else if inv_norm < 0.74 {
                NZ_ROCK
            } else {
                NZ_GRASS
            };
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
            return Some(rock_sample());
        }
        None
    }

    fn eval_height_columns(
        &self,
        ox: i64,
        oz: i64,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32, f32) {
        let base = self.config.base_height as f32;
        let relief = self.config.relief;
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        let mut max_norm = 1.0_f32;

        // 分层累加高度与梯度，避免每列重新计算大坐标除法。
        scratch.heights.fill(base);
        let mut grad_x = [0.0_f32; CHUNK_AREA];
        let mut grad_z = [0.0_f32; CHUNK_AREA];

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

            for lz_local in 0..CHUNK_EDGE_USIZE {
                let wz = oz + lz_local as i64;
                let cell_z = wz >> shift;
                let tz = ((wz & mask) as f32 + 0.5) * inv_cell;
                let fz = fade(tz);
                let dfz = fade_deriv(tz);

                for lx_local in 0..CHUNK_EDGE_USIZE {
                    let wx = ox + lx_local as i64;
                    let cell_x = wx >> shift;
                    if cell_x != cached_lx || cell_z != cached_lz {
                        cached_lx = cell_x;
                        cached_lz = cell_z;
                        g00 = grad2(self.config.seed, domain, cell_x, cell_z);
                        g10 = grad2(self.config.seed, domain, cell_x + 1, cell_z);
                        g01 = grad2(self.config.seed, domain, cell_x, cell_z + 1);
                        g11 = grad2(self.config.seed, domain, cell_x + 1, cell_z + 1);
                    }

                    let tx = ((wx & mask) as f32 + 0.5) * inv_cell;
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

                    let col = lx_local + CHUNK_EDGE_USIZE * lz_local;
                    scratch.heights[col] += val * amp;
                    grad_x[col] += gx * amp;
                    grad_z[col] += gz * amp;
                }
            }
        }

        for col in 0..CHUNK_AREA {
            let h = scratch.heights[col];
            min_h = min_h.min(h);
            max_h = max_h.max(h);
            let norm = (1.0 + grad_x[col] * grad_x[col] + grad_z[col] * grad_z[col]).sqrt();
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
        let mut c_min = f32::INFINITY;
        let mut c_max = f32::NEG_INFINITY;
        for gz in 0..COARSE_EDGE {
            let wz = oz + (gz * COARSE_STEP) as i64;
            for gy in 0..COARSE_EDGE {
                let wy = oy + (gy * COARSE_STEP) as i64;
                let base_idx = COARSE_EDGE * (gy + COARSE_EDGE * gz);
                for gx in 0..COARSE_EDGE {
                    let wx = ox + (gx * COARSE_STEP) as i64;
                    let (n1, n2) = noise3_pair(
                        self.config.seed,
                        CAVE_DOMAIN_A,
                        CAVE_DOMAIN_B,
                        5,
                        wx,
                        wy,
                        wz,
                    );
                    let n3 = noise3(self.config.seed, CAVE_DOMAIN_C, 4, wx, wy, wz);
                    let r2 = n1 * n1 + n2 * n2 + 0.04 * n3;
                    let dist = (CAVE_THRESHOLD - r2) * CAVE_DIST_SCALE;
                    c_min = c_min.min(dist);
                    c_max = c_max.max(dist);
                    scratch.cave_coarse[base_idx + gx] = dist;
                }
            }
        }
        (c_min, c_max)
    }
}

#[inline]
fn sample_coarse_trilinear(coarse: &[f32; COARSE_VOLUME], lx: u8, ly: u8, lz: u8) -> f32 {
    let bx = usize::from(lx >> 2);
    let by = usize::from(ly >> 2);
    let bz = usize::from(lz >> 2);
    let fx = f32::from(lx & 3) * 0.25;
    let fy = f32::from(ly & 3) * 0.25;
    let fz = f32::from(lz & 3) * 0.25;

    let i000 = bx + COARSE_EDGE * (by + COARSE_EDGE * bz);
    let i010 = i000 + COARSE_EDGE;
    let i001 = i000 + COARSE_EDGE * COARSE_EDGE;
    let i011 = i010 + COARSE_EDGE * COARSE_EDGE;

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
fn encode_distance_f32(dist: f32) -> u8 {
    (f32::from(NaturalSample::SURFACE) + f32::from(NaturalSample::UNITS_PER_VOXEL) * dist)
        .round()
        .clamp(0.0, 255.0) as u8
}

#[inline]
const fn rock_sample() -> VoxelSample {
    VoxelSample {
        natural: NaturalSample::saturated(MAT_ROCK),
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
        assert_eq!(rock.uniform_value(), Some(rock_sample()));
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
}
