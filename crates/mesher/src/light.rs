//! 1.0m 粗粒度光照采样网格与法线外推防穿墙平滑插值（纯数据结构，零 Trait）。

pub const LIGHT_CELL_EDGE: usize = 16;
pub const LIGHT_CELL_EDGE2: usize = LIGHT_CELL_EDGE * LIGHT_CELL_EDGE;
pub const LIGHT_CELL_VOLUME: usize = LIGHT_CELL_EDGE * LIGHT_CELL_EDGE * LIGHT_CELL_EDGE;

pub const LIGHT_HALO_EDGE: usize = LIGHT_CELL_EDGE + 2;
pub const LIGHT_HALO_EDGE2: usize = LIGHT_HALO_EDGE * LIGHT_HALO_EDGE;
pub const LIGHT_HALO_VOLUME: usize = LIGHT_HALO_EDGE * LIGHT_HALO_EDGE * LIGHT_HALO_EDGE;
pub const LIGHT_HALO_OPAQUE_WORDS: usize = LIGHT_HALO_VOLUME.div_ceil(64);

/// 默认顶点光照：`[r=0, g=0, b=0, sky=15]`（L1–L4 远景或无光照网格时的满天光默认值）。
pub const DEFAULT_VERTEX_LIGHT: [u8; 4] = [0, 0, 0, 15];
pub const PACKED_FULL_SKY: u16 = pack_light_u16(0, 0, 0, 15);

/// 将 `[r, g, b, sky]`（每通道 `0..=15`）紧凑打包为 16 位 `(sky << 12) | (r << 8) | (g << 4) | b`。
#[inline]
#[must_use]
pub const fn pack_light_u16(r: u8, g: u8, b: u8, sky: u8) -> u16 {
    (((sky & 15) as u16) << 12)
        | (((r & 15) as u16) << 8)
        | (((g & 15) as u16) << 4)
        | ((b & 15) as u16)
}

/// 从 16 位紧凑光照解包为 `[r, g, b, sky]`（每通道 `0..=15`）。
#[inline]
#[must_use]
pub const fn unpack_light_u16(packed: u16) -> [u8; 4] {
    [
        ((packed >> 8) & 15) as u8,
        ((packed >> 4) & 15) as u8,
        (packed & 15) as u8,
        ((packed >> 12) & 15) as u8,
    ]
}

/// 单个 Chunk 及 ±1m 边带（共 `18×18×18` 格，覆盖局部格心 `[-1..=16]`）的光照与不透明掩码。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LightSampleGrid {
    pub cells: Box<[u16; LIGHT_HALO_VOLUME]>,
    pub opaque: Box<[u64; LIGHT_HALO_OPAQUE_WORDS]>,
    pub has_rgb: bool,
}

impl LightSampleGrid {
    #[must_use]
    pub fn uniform(packed: u16) -> Self {
        Self {
            cells: vec![packed; LIGHT_HALO_VOLUME]
                .into_boxed_slice()
                .try_into()
                .expect("长度与 LIGHT_HALO_VOLUME 严格相等"),
            opaque: vec![0_u64; LIGHT_HALO_OPAQUE_WORDS]
                .into_boxed_slice()
                .try_into()
                .expect("长度与 LIGHT_HALO_OPAQUE_WORDS 严格相等"),
            has_rgb: (packed & 0x0FFF) != 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn index(gx: usize, gy: usize, gz: usize) -> usize {
        gx + LIGHT_HALO_EDGE * (gy + LIGHT_HALO_EDGE * gz)
    }

    #[inline]
    pub fn set_cell(&mut self, gx: usize, gy: usize, gz: usize, packed: u16, is_opaque: bool) {
        let idx = Self::index(gx, gy, gz);
        self.cells[idx] = packed;
        if (packed & 0x0FFF) != 0 {
            self.has_rgb = true;
        }
        let word = &mut self.opaque[idx >> 6];
        let bit = 1_u64 << (idx & 63);
        if is_opaque {
            *word |= bit;
        } else {
            *word &= !bit;
        }
    }

    #[inline]
    #[must_use]
    pub fn cell(&self, gx: usize, gy: usize, gz: usize) -> (u16, bool) {
        let idx = Self::index(gx, gy, gz);
        let packed = self.cells[idx];
        let is_opaque = ((self.opaque[idx >> 6] >> (idx & 63)) & 1) != 0;
        (packed, is_opaque)
    }

    /// 沿法线外推 `1.0` 体素（`0.5m`）到空气侧后执行遮挡感知三线性平滑采样，返回 `[r, g, b, sky]`。
    #[must_use]
    pub fn sample_smooth(&self, voxel_pos: [f32; 3], normal: [f32; 3]) -> [u8; 4] {
        let n_len_sq = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        let (nx, ny, nz) = if n_len_sq > 1e-8 {
            let inv = 1.0 / n_len_sq.sqrt();
            (normal[0] * inv, normal[1] * inv, normal[2] * inv)
        } else {
            (0.0, 1.0, 0.0)
        };

        let px = voxel_pos[0] + nx;
        let py = voxel_pos[1] + ny;
        let pz = voxel_pos[2] + nz;

        let max_g = (LIGHT_HALO_EDGE - 1) as f32 - 1e-4;
        let gx = (px * 0.5 + 0.5).clamp(0.0, max_g);
        let gy = (py * 0.5 + 0.5).clamp(0.0, max_g);
        let gz = (pz * 0.5 + 0.5).clamp(0.0, max_g);

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "gx/gy/gz 已 clamp 到 [0.0, LIGHT_HALO_EDGE - 1) 有限区间"
        )]
        let (x0, y0, z0) = (gx as usize, gy as usize, gz as usize);
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;
        let fz = gz - z0 as f32;

        let wx = [1.0 - fx, fx];
        let wy = [1.0 - fy, fy];
        let wz = [1.0 - fz, fz];

        let base = x0 + LIGHT_HALO_EDGE * y0 + LIGHT_HALO_EDGE2 * z0;
        let i000 = base;
        let i100 = base + 1;
        let i010 = base + LIGHT_HALO_EDGE;
        let i110 = i010 + 1;
        let i001 = base + LIGHT_HALO_EDGE2;
        let i101 = i001 + 1;
        let i011 = i001 + LIGHT_HALO_EDGE;
        let i111 = i011 + 1;

        let c000 = self.cells[i000];
        let c100 = self.cells[i100];
        let c010 = self.cells[i010];
        let c110 = self.cells[i110];
        let c001 = self.cells[i001];
        let c101 = self.cells[i101];
        let c011 = self.cells[i011];
        let c111 = self.cells[i111];
        if ((c000 ^ c100)
            | (c010 ^ c110)
            | (c001 ^ c101)
            | (c011 ^ c111)
            | (c000 ^ c010)
            | (c000 ^ c001)
            | (c000 ^ c011))
            == 0
        {
            return unpack_light_u16(c000);
        }

        if !self.has_rgb {
            let corner_idx = [i000, i100, i010, i110, i001, i101, i011, i111];
            let corner_val = [c000, c100, c010, c110, c001, c101, c011, c111];
            let mut sum_s = 0.0_f32;
            let mut w_sum = 0.0_f32;
            let mut fb_s = 0.0_f32;
            let mut fb_w = 0.0_f32;
            let mut k = 0_usize;
            for &wz_v in &wz {
                for &wy_v in &wy {
                    let wyz_v = wy_v * wz_v;
                    for &wx_v in &wx {
                        let w = wx_v * wyz_v;
                        let idx = corner_idx[k];
                        let packed = corner_val[k];
                        k += 1;
                        let sky = f32::from(((packed >> 12) & 15) as u8);
                        fb_s += w * sky;
                        fb_w += w;
                        let is_opaque = ((self.opaque[idx >> 6] >> (idx & 63)) & 1) != 0;
                        if is_opaque && packed == 0 {
                            continue;
                        }
                        sum_s += w * sky;
                        w_sum += w;
                    }
                }
            }
            let (acc_s, total_w) = if w_sum > 1e-6 {
                (sum_s, w_sum)
            } else {
                (fb_s, fb_w)
            };
            if total_w <= 1e-6 {
                return [0, 0, 0, 0];
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "结果已 round 并 clamp 到 0.0..=15.0"
            )]
            let sky_out = (acc_s / total_w).round().clamp(0.0, 15.0) as u8;
            return [0, 0, 0, sky_out];
        }

        let mut sum = [0.0_f32; 4];
        let mut w_sum = 0.0_f32;
        let mut fallback_sum = [0.0_f32; 4];
        let mut fallback_w = 0.0_f32;

        for (dz, &wz_v) in wz.iter().enumerate() {
            let z_base = (z0 + dz) * LIGHT_HALO_EDGE2;
            for (dy, &wy_v) in wy.iter().enumerate() {
                let wyz_v = wy_v * wz_v;
                let yz_base = (y0 + dy) * LIGHT_HALO_EDGE + z_base;
                for (dx, &wx_v) in wx.iter().enumerate() {
                    let w = wx_v * wyz_v;
                    let idx = (x0 + dx) + yz_base;
                    let packed = self.cells[idx];
                    let [r, g, b, sky] = unpack_light_u16(packed);
                    let is_opaque = ((self.opaque[idx >> 6] >> (idx & 63)) & 1) != 0;

                    fallback_sum[0] += w * f32::from(r);
                    fallback_sum[1] += w * f32::from(g);
                    fallback_sum[2] += w * f32::from(b);
                    fallback_sum[3] += w * f32::from(sky);
                    fallback_w += w;

                    if is_opaque && packed == 0 {
                        continue;
                    }
                    sum[0] += w * f32::from(r);
                    sum[1] += w * f32::from(g);
                    sum[2] += w * f32::from(b);
                    sum[3] += w * f32::from(sky);
                    w_sum += w;
                }
            }
        }

        let (acc, total_w) = if w_sum > 1e-6 {
            (sum, w_sum)
        } else {
            (fallback_sum, fallback_w)
        };
        if total_w <= 1e-6 {
            return [0, 0, 0, 0];
        }
        let inv = 1.0 / total_w;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "结果已 round 并 clamp 到 0.0..=15.0"
        )]
        [
            (acc[0] * inv).round().clamp(0.0, 15.0) as u8,
            (acc[1] * inv).round().clamp(0.0, 15.0) as u8,
            (acc[2] * inv).round().clamp(0.0, 15.0) as u8,
            (acc[3] * inv).round().clamp(0.0, 15.0) as u8,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_light_roundtrips_all_nibble_levels() {
        for level in 0_u8..=15 {
            let packed = pack_light_u16(level, 15 - level, (level * 3) & 15, (level + 7) & 15);
            assert_eq!(
                unpack_light_u16(packed),
                [level, 15 - level, (level * 3) & 15, (level + 7) & 15]
            );
        }
    }

    #[test]
    fn sample_smooth_skips_opaque_zero_wall_cells_so_adjacent_surface_stays_lit() {
        let mut grid = LightSampleGrid::uniform(0);
        // 墙体内部 cell gx <= 4 设为不透明且无光 (0)，空气侧 gx >= 5 为明亮天光+暖火把光。
        for gz in 0..LIGHT_HALO_EDGE {
            for gy in 0..LIGHT_HALO_EDGE {
                for gx in 0..=4 {
                    grid.set_cell(gx, gy, gz, 0, true);
                }
                for gx in 5..LIGHT_HALO_EDGE {
                    grid.set_cell(gx, gy, gz, pack_light_u16(12, 8, 4, 14), false);
                }
            }
        }
        // 墙面在 voxel x = 8.0（cell gx=4 右边界），法线朝 +X：外推 1 voxel 至 9.0 -> gx=5.0，但若轻微偏移靠近 gx=4..5 边界也不应被实心 0 格压暗。
        let sampled = grid.sample_smooth([7.5, 10.0, 10.0], [1.0, 0.0, 0.0]);
        assert_eq!(sampled, [12, 8, 4, 14]);
    }
}
