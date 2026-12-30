use voxel::CHUNK_EDGE_USIZE;

use super::{COARSE_EDGE, COARSE_STEP, LOD_CAVE_VOLUME, TerrainGenerator, WorldgenScratch};

pub(super) const HEIGHT_DOMAIN: u64 = 0x4845_4947_4854_3031;
pub(super) const CAVE_DOMAIN_A: u64 = 0x4341_5645_5F41_3031;
pub(super) const CAVE_DOMAIN_B: u64 = 0x4341_5645_5F42_3032;
pub(super) const CAVE_DOMAIN_C: u64 = 0x4341_5645_5F43_3033;

pub(super) const CAVE_MIN_REL_Y: f32 = -128.0;
pub(super) const CAVE_MAX_REL_Y: f32 = -6.0;
pub(super) const CAVE_THRESHOLD: f32 = 0.022;
pub(super) const CAVE_DIST_SCALE: f32 = 52.0;

#[derive(Clone, Copy)]
pub(super) struct HeightOctave {
    pub(super) shift: u8,
    pub(super) weight: f32,
}

pub(super) const HEIGHT_OCTAVES: [HeightOctave; 3] = [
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

impl TerrainGenerator {
    #[inline]
    pub(super) fn eval_height_octave_at(&self, octave_idx: usize, wx: i64, wz: i64) -> f32 {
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

    pub(super) fn eval_height_columns(
        &self,
        ox: i64,
        oz: i64,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32, f32) {
        scratch.height_grid_meta = None;
        self.eval_height_columns_grid(
            i128::from(ox),
            i128::from(oz),
            1,
            0.5,
            CHUNK_EDGE_USIZE,
            scratch,
        )
    }

    pub(super) fn eval_height_columns_grid(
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
        reason = "通用 2D 高度与法向网格求值，供 32/36 两种网格复用缓冲"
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
        let relief = self.config.relief;
        let area = edge * edge;
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        let mut max_norm = 1.0_f32;

        // 分层累加相对 base_height 的高度偏移与梯度，消除大绝对高度下 f32 尾数吞噬。
        heights[..area].fill(0.0);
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

    pub(super) fn eval_cave_coarse(
        &self,
        ox: i64,
        oy: i64,
        oz: i64,
        scratch: &mut WorldgenScratch,
    ) -> (f32, f32) {
        self.eval_cave_coarse_grid(ox, oy, oz, COARSE_STEP as i64, COARSE_EDGE, scratch)
    }

    pub(super) fn eval_cave_coarse_grid(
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

    pub(super) fn eval_height_at_i128(&self, wx: i128, wz: i128) -> (f32, f32) {
        let mut rel_h = 0.0_f32;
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
            rel_h += (nx0 + fz * (nx1 - nx0)) * amp;
            let dnx0_dx = dfx * (d10 - d00) + g00[0] + fx * (g10[0] - g00[0]);
            let dnx1_dx = dfx * (d11 - d01) + g01[0] + fx * (g11[0] - g01[0]);
            grad_x += (dnx0_dx + fz * (dnx1_dx - dnx0_dx)) * inv_cell * amp;
            let dnx0_dz = g00[1] + fx * (g10[1] - g00[1]);
            let dnx1_dz = g01[1] + fx * (g11[1] - g01[1]);
            grad_z += (dfz * (nx1 - nx0) + dnx0_dz + fz * (dnx1_dz - dnx0_dz)) * inv_cell * amp;
        }
        (
            rel_h,
            1.0 / (1.0 + grad_x * grad_x + grad_z * grad_z).sqrt(),
        )
    }

    pub(super) fn eval_cave_at_l0_i128(&self, wx: i128, wy: i128, wz: i128) -> f32 {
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
pub(super) fn eval_cave_raw(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let (n1, n2) = noise3_pair(seed, CAVE_DOMAIN_A, CAVE_DOMAIN_B, 5, wx, wy, wz);
    let n3 = noise3(seed, CAVE_DOMAIN_C, 4, wx, wy, wz);
    let r2 = n1 * n1 + n2 * n2 + 0.04 * n3;
    (CAVE_THRESHOLD - r2) * CAVE_DIST_SCALE
}

/// 仅当洞穴距离可能超过 `-2.0`（即可能使深岩密度脱离 `0` 饱和态）时完整求值 `noise3` 并返回 `Some(dist)`；
/// 若前两维旋度项 `n1² + n2²` 已保证洞穴距离严格小于 `-2.0`，跳过 `noise3` 直接返回 `None`。
#[inline]
pub(super) fn eval_cave_raw_above_neg2(seed: u64, wx: i128, wy: i128, wz: i128) -> Option<f32> {
    let (n1, n2) = noise3_pair(seed, CAVE_DOMAIN_A, CAVE_DOMAIN_B, 5, wx, wy, wz);
    let base_r2 = n1 * n1 + n2 * n2;
    // |grad3_dot| <= 2.0 => |noise3| <= 1.7 => |0.04 * n3| <= 0.068；
    // 当 base_r2 > 0.13 时，r2 > 0.062，(0.022 - r2) * 52.0 < -2.08。
    if base_r2 > 0.13 {
        return None;
    }
    let n3 = noise3(seed, CAVE_DOMAIN_C, 4, wx, wy, wz);
    let r2 = base_r2 + 0.04 * n3;
    Some((CAVE_THRESHOLD - r2) * CAVE_DIST_SCALE)
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "热路径 4-格对齐 L0 洞穴缓存三线性插值"
)]
pub(super) fn sample_l0_cave_grid(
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
pub(super) fn sample_coarse_trilinear(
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
pub(super) fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
pub(super) fn fade_deriv(t: f32) -> f32 {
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

/// 带显式相位偏移的 2D 五次平滑梯度噪声（严格满足 `|n| <= 0.75` 且每轴 Lipschitz `<= 3.8 / cell`）。
#[inline]
pub(super) fn noise2_shifted(
    seed: u64,
    domain: u64,
    shift: u8,
    offset_x: i128,
    offset_z: i128,
    wx: i128,
    wz: i128,
) -> f32 {
    let sx = wx + offset_x;
    let sz = wz + offset_z;
    let cell = 1_i128 << shift;
    let mask = cell - 1;
    let inv = 1.0_f32 / cell as f32;

    let ix = (sx >> shift) as i64;
    let iz = (sz >> shift) as i64;
    let ix1 = ix.wrapping_add(1);
    let iz1 = iz.wrapping_add(1);

    let tx = ((sx & mask) as f32 + 0.5) * inv;
    let tz = ((sz & mask) as f32 + 0.5) * inv;
    let fx = fade(tx);
    let fz = fade(tz);

    let g00 = grad2(seed, domain, ix, iz);
    let g10 = grad2(seed, domain, ix1, iz);
    let g01 = grad2(seed, domain, ix, iz1);
    let g11 = grad2(seed, domain, ix1, iz1);

    let d00 = g00[0] * tx + g00[1] * tz;
    let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
    let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
    let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);

    let nx0 = d00 + fx * (d10 - d00);
    let nx1 = d01 + fx * (d11 - d01);
    nx0 + fz * (nx1 - nx0)
}

/// 带显式三维素数相位偏移的 3D 五次平滑梯度噪声（避免多通道零相位晶格角点气泡；`|n| <= 0.90`，每轴 Lipschitz `<= 4.2 / cell`）。
#[inline]
pub(super) fn noise3_shifted(
    seed: u64,
    domain: u64,
    shift: u8,
    offset: [i128; 3],
    wx: i128,
    wy: i128,
    wz: i128,
) -> f32 {
    noise3(
        seed,
        domain,
        shift,
        wx + offset[0],
        wy + offset[1],
        wz + offset[2],
    )
}

/// 连续浮点坐标 2D 五次平滑梯度噪声（支持任意旋转与域扭曲且无整数阶梯伪影；`|n| <= 0.75`，每轴 Lipschitz `<= 3.8 * inv_cell`）。
#[inline]
pub(super) fn noise2_f64(seed: u64, domain: u64, inv_cell: f64, x: f64, z: f64) -> f32 {
    let sx = x * inv_cell;
    let sz = z * inv_cell;
    let fx_floor = sx.floor();
    let fz_floor = sz.floor();
    let ix = fx_floor as i64;
    let iz = fz_floor as i64;
    let ix1 = ix.wrapping_add(1);
    let iz1 = iz.wrapping_add(1);

    let tx = (sx - fx_floor) as f32;
    let tz = (sz - fz_floor) as f32;
    let fx = fade(tx);
    let fz = fade(tz);

    let g00 = grad2(seed, domain, ix, iz);
    let g10 = grad2(seed, domain, ix1, iz);
    let g01 = grad2(seed, domain, ix, iz1);
    let g11 = grad2(seed, domain, ix1, iz1);

    let d00 = g00[0] * tx + g00[1] * tz;
    let d10 = g10[0] * (tx - 1.0) + g10[1] * tz;
    let d01 = g01[0] * tx + g01[1] * (tz - 1.0);
    let d11 = g11[0] * (tx - 1.0) + g11[1] * (tz - 1.0);

    let nx0 = d00 + fx * (d10 - d00);
    let nx1 = d01 + fx * (d11 - d01);
    nx0 + fz * (nx1 - nx0)
}

/// 各向异性 3D 五次平滑梯度噪声（水平与垂直分别使用 `shift_xz` / `shift_y`，用于陡崖挑檐与岩层结构；`|n| <= 0.90`）。
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "三维坐标与水平/垂直双尺度底层噪声核函数，零堆分配内联调用"
)]
pub(super) fn noise3_aniso(
    seed: u64,
    domain: u64,
    shift_xz: u8,
    shift_y: u8,
    offset: [i128; 3],
    wx: i128,
    wy: i128,
    wz: i128,
) -> f32 {
    let sx = wx + offset[0];
    let sy = wy + offset[1];
    let sz = wz + offset[2];

    let cell_xz = 1_i128 << shift_xz;
    let mask_xz = cell_xz - 1;
    let inv_xz = 1.0_f32 / cell_xz as f32;

    let cell_y = 1_i128 << shift_y;
    let mask_y = cell_y - 1;
    let inv_y = 1.0_f32 / cell_y as f32;

    let ix = (sx >> shift_xz) as i64;
    let iy = (sy >> shift_y) as i64;
    let iz = (sz >> shift_xz) as i64;
    let ix1 = ix.wrapping_add(1);
    let iy1 = iy.wrapping_add(1);
    let iz1 = iz.wrapping_add(1);

    let tx = ((sx & mask_xz) as f32 + 0.5) * inv_xz;
    let ty = ((sy & mask_y) as f32 + 0.5) * inv_y;
    let tz = ((sz & mask_xz) as f32 + 0.5) * inv_xz;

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
