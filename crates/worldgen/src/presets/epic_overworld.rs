//! 综合史诗默认游玩世界（`TerrainPreset::EpicOverworld`）：
//! 多生态大尺度宏观地貌、真 3D 陡崖挑檐与天然石拱、受盆沿严格包裹的高山湖（非单一海平面水体）以及惰性多层洞系。

use voxel::{
    CHUNK_EDGE_USIZE, ChunkData, LiquidId, NaturalId, NaturalSample, RegionClass, VoxelSample,
};

use super::{Preset3DBounds, Preset3DSample, active_box_bubble_cap_3d};
use crate::{
    FIELD_EDGE, FIELD_EDGE2, LazyVolumeEval, LodHaloFill, TerrainNz, WATER_ID, encode_distance_f32,
    noise::{noise2_shifted, noise3_shifted},
};

/// 全局海平面高度（体素，0.5m/格 => 0.0m）。
pub(super) const EPIC_SEA_LEVEL: i64 = 0;
/// 高原高山湖水面高度（体素，+76 格 = +38.0m）。
pub(super) const ALPINE_LAKE_WATER_Y: i64 = 76;
/// 高山湖外沿最低实心坝顶高度（体素，+88 格 = +44.0m，严格高于水面 12 格 = 6.0m，杜绝悬空水墙）。
const ALPINE_LAKE_RIM_Y: f32 = 88.0;
/// 高山湖盆地掩码起始阈值（高于此值时外沿坝体已完成 100% 抬升，开始向内凹陷蓄水）。
const LAKE_BOWL_START: f32 = 0.50;
/// 高山湖及外沿坝体下方允许洞穴到达的最高安全高度（体素，严格低于最深湖底 60.0 共 12 格 = 6m）。
const ALPINE_LAKE_SAFE_CAVE_Y: f32 = 48.0;

// EpicOverworld 独立域标签（各通道素数错相，杜绝晶格共振与角点气泡）。
const EPIC_CONT_A: u64 = 0xE91C_1001_C0A7_0001;
const EPIC_CONT_B: u64 = 0xE91C_1002_C0A7_0002;
const EPIC_EROS_A: u64 = 0xE91C_1003_E805_0003;
const EPIC_EROS_B: u64 = 0xE91C_1004_E805_0004;
const EPIC_RIDGE_A: u64 = 0xE91C_1005_81D9_0005;
const EPIC_RIDGE_B: u64 = 0xE91C_1006_81D9_0006;
const EPIC_HILL: u64 = 0xE91C_1007_4111_0007;
const EPIC_RIVER_A: u64 = 0xE91C_1008_817E_0008;
const EPIC_RIVER_B: u64 = 0xE91C_1009_817E_0009;
const EPIC_LAKE: u64 = 0xE91C_100A_1A4E_000A;
const EPIC_TEMP: u64 = 0xE91C_100B_7E49_000B;
const EPIC_MOIST: u64 = 0xE91C_100C_4015_000C;
const EPIC_OVERHANG: u64 = 0xE91C_2001_07E8_0001;
const EPIC_ARCH: u64 = 0xE91C_2002_A8C4_0002;
const EPIC_CAVE_S1: u64 = 0xE91C_3001_CA7E_0001;
const EPIC_CAVE_S2: u64 = 0xE91C_3002_CA7E_0002;
const EPIC_CAVE_CH: u64 = 0xE91C_3003_CA7E_0003;

/// 7 通道原始 2D 噪声采样（`eval_epic_column` 与区间算术局部分类器共用同一单一事实来源）。
#[derive(Debug, Clone, Copy)]
struct EpicRaw2D {
    c_raw: f32,
    e_raw: f32,
    r0_n: f32,
    r1_n: f32,
    hill_n: f32,
    river_n: f32,
    basin_n: f32,
}

/// 预计算的 2D 列宏观气候、地貌高度、高山湖掩码与悬挑权重（每 `(wx, wz)` 仅求值一次）。
#[derive(Debug, Clone, Copy)]
pub(super) struct EpicColumn {
    pub(super) h_final: f32,
    pub(super) arch_weight: f32,
    pub(super) arch_ramp: f32,
    pub(super) lake_mask: f32,
    pub(super) local_water_y: i128,
    pub(super) temp: f32,
    pub(super) moist: f32,
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn continental_height_from_c(c: f32) -> f32 {
    let land = smoothstep(-0.35, 0.25, c);
    -44.0 * (1.0 - land) + land * (14.0 + c.max(0.0) * 86.0)
}

#[inline]
fn abs_interval(lo: f32, hi: f32) -> (f32, f32) {
    if lo <= 0.0 && hi >= 0.0 {
        (0.0, lo.abs().max(hi.abs()))
    } else {
        let a = lo.abs();
        let b = hi.abs();
        (a.min(b), a.max(b))
    }
}

#[inline]
pub(super) const fn epic_overworld_bounds(caves: bool) -> Preset3DBounds {
    Preset3DBounds {
        // h_final ∈ [-59, +394]，3D 挑檐/石拱包络 ±56 格 => 宏观非均匀带 [-140, +528]（[-70m, +264m]）
        // 多层地下洞系 [-256, +160] => 全量下界 -272（-136m）
        full_min_y: if caves { -272 } else { -140 },
        full_max_y: 528,
        macro_min_y: -140,
        macro_max_y: 528,
        below_min_is_solid: true,
        sea_level: Some(EPIC_SEA_LEVEL),
        detail_y_range: if caves { Some((-256.0, 160.0)) } else { None },
        // 采用精确 2D 原始通道单调区间算术局部分类器，不走通用 3×3×3 常量 Lipschitz 分支。
        macro_lipschitz: None,
    }
}

#[inline]
fn eval_epic_raw_2d(seed: u64, wx: i128, wz: i128) -> EpicRaw2D {
    let c_raw = noise2_shifted(seed, EPIC_CONT_A, 11, 131, 257, wx, wz) * 0.95
        + noise2_shifted(seed, EPIC_CONT_B, 9, 59, 173, wx, wz) * 0.35;
    let e_raw = noise2_shifted(seed, EPIC_EROS_A, 10, 311, 89, wx, wz) * 0.80
        + noise2_shifted(seed, EPIC_EROS_B, 9, 19, 149, wx, wz) * 0.25;
    let r0_n = noise2_shifted(seed, EPIC_RIDGE_A, 9, 41, 197, wx, wz);
    let r1_n = noise2_shifted(seed, EPIC_RIDGE_B, 8, 83, 29, wx, wz);
    let hill_n = noise2_shifted(seed, EPIC_HILL, 8, 17, 103, wx, wz);
    let river_n = noise2_shifted(seed, EPIC_RIVER_A, 10, 223, 67, wx, wz)
        + noise2_shifted(seed, EPIC_RIVER_B, 8, 37, 139, wx, wz) * 0.20;
    let basin_n = noise2_shifted(seed, EPIC_LAKE, 9, 157, 271, wx, wz);
    EpicRaw2D {
        c_raw,
        e_raw,
        r0_n,
        r1_n,
        hill_n,
        river_n,
        basin_n,
    }
}

/// 统一求值 `(wx, wz)` 处的 2D 大尺度地貌、气候与局部水面信息（所有采样路径单一事实来源）。
#[inline]
pub(super) fn eval_epic_column(seed: u64, wx: i128, wz: i128) -> EpicColumn {
    let raw = eval_epic_raw_2d(seed, wx, wz);
    let c = raw.c_raw.clamp(-1.0, 1.0);
    let land = smoothstep(-0.35, 0.25, c);
    let e = (raw.e_raw * 0.65 + 0.5).clamp(0.0, 1.0);

    let ridge0 = (1.0 - (raw.r0_n * (4.0 / 3.0)).abs()).clamp(0.0, 1.0);
    let ridge0_sq = ridge0 * ridge0;
    let ridge1 = (1.0 - (raw.r1_n * (4.0 / 3.0)).abs()).clamp(0.0, 1.0);
    let gorge_w = smoothstep(0.16, 0.0, raw.river_n.abs());

    // 1. 大陆基底 + 山脊山脉 + 缓坡丘陵
    let continental_h = continental_height_from_c(c);
    let mtn_strength = land * (1.0 - e) * (1.0 - e);
    let mountain_h = mtn_strength * (ridge0_sq * 240.0 + ridge1 * 40.0);
    let rolling_h = (1.0 - 0.5 * mtn_strength) * (raw.hill_n * 20.0 + ridge1 * 12.0);
    let h_pre_canyon = continental_h + mountain_h + rolling_h;

    // 2. 蜿蜒河谷与深峡谷切槽（贴海口自动汇入海平面）
    let canyon_mask = land * gorge_w;
    let canyon_cut = canyon_mask * (h_pre_canyon + 8.0).clamp(0.0, 88.0) * 0.72;
    let h_pre_lake = h_pre_canyon - canyon_cut;

    // 3. 高原封闭盆地与高山湖：先将外沿环带（lake_mask ∈ [0, 0.45]）抬升至 >= RIM_Y，
    //    仅在完全被实心坝体包裹的核心区（lake_mask > 0.50）下挖湖盆并启用高山湖水面。
    let plateau_core =
        smoothstep(0.28, 0.56, c) * smoothstep(0.38, 0.66, e) * (1.0 - gorge_w).max(0.0);
    let lake_mask = smoothstep(0.08, 0.36, raw.basin_n) * plateau_core;
    let rim_lift_w = smoothstep(0.0, 0.45, lake_mask);
    let h_with_rim = h_pre_lake + rim_lift_w * (ALPINE_LAKE_RIM_Y - h_pre_lake).max(0.0);
    let bowl = smoothstep(LAKE_BOWL_START, 0.92, lake_mask);
    let h_final = h_with_rim - bowl * 28.0;

    let local_water_y = if lake_mask > LAKE_BOWL_START {
        i128::from(ALPINE_LAKE_WATER_Y)
    } else {
        i128::from(EPIC_SEA_LEVEL)
    };

    // 4. 真 3D 陡崖挑檐与天然石拱权重（连续平滑斜坡，严格远离水面与高山湖坝体，确保湖盆 100% 水密）
    let arch_weight =
        land * (1.0 - e).max(gorge_w * 0.85) * smoothstep(18.0, 68.0, h_final) * (1.0 - rim_lift_w);
    let arch_ramp = smoothstep(0.18, 0.36, arch_weight);

    // 5. 生态气候场（温度 / 湿度，[-0.75, +0.75]）
    let temp = noise2_shifted(seed, EPIC_TEMP, 10, 193, 47, wx, wz);
    let moist = noise2_shifted(seed, EPIC_MOIST, 10, 61, 229, wx, wz);

    EpicColumn {
        h_final,
        arch_weight,
        arch_ramp,
        lake_mask,
        local_water_y,
        temp,
        moist,
    }
}

/// 基于预计算 2D 列求值单点宏观 3D 距离（体素，`< 0` 实心，`>= 0` 空气/水体）。
#[inline]
pub(super) fn eval_epic_macro_from_col(
    seed: u64,
    col: &EpicColumn,
    wx: i128,
    wy: i128,
    wz: i128,
) -> f32 {
    let wy_f = wy as f32 + 0.5;
    let dy = wy_f - col.h_final;
    if col.arch_weight <= 0.0 || dy.abs() >= 56.0 {
        return dy * 0.25;
    }
    let att = (1.0 - (dy / 56.0).abs()).clamp(0.0, 1.0);
    let ov_n = noise3_shifted(seed, EPIC_OVERHANG, 7, [29, 61, 97], wx, wy, wz);
    let overhang = ov_n * 38.0 * col.arch_weight * att;

    // 陡崖中下部连续镂空天然石拱/穿山洞口（归入宏观场，2km 远景全可见，C¹ 连续零刀切阶跃）
    let arch_carve = if col.arch_ramp > 0.0 && (-46.0..=-6.0).contains(&dy) {
        let arch_att = (1.0 - ((dy + 26.0) / 20.0).abs()).clamp(0.0, 1.0);
        let arch_n = noise3_shifted(seed, EPIC_ARCH, 6, [71, 13, 43], wx, wy, wz);
        (arch_n - 0.34).max(0.0) * 44.0 * col.arch_ramp * arch_att
    } else {
        0.0
    };

    (dy - overhang + arch_carve) * 0.25
}

#[inline]
pub(super) fn eval_epic_overworld_macro(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let col = eval_epic_column(seed, wx, wz);
    eval_epic_macro_from_col(seed, &col, wx, wy, wz)
}

#[inline]
fn eval_epic_detail(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let wy_f = wy as f32 + 0.5;
    let s1 = noise3_shifted(seed, EPIC_CAVE_S1, 5, [17, 37, 67], wx, wy, wz);
    let s2 = noise3_shifted(seed, EPIC_CAVE_S2, 5, [83, 19, 41], wx, wy, wz);
    let spag = (0.036 - (s1 * s1 + s2 * s2)) * 42.0;

    let deep_w = smoothstep(-24.0, -56.0, wy_f);
    if deep_w > 0.0 {
        let cheese = (noise3_shifted(seed, EPIC_CAVE_CH, 6, [53, 11, 89], wx, wy, wz) - 0.34)
            * 34.0
            * deep_w
            - (1.0 - deep_w) * 16.0;
        spag.max(cheese)
    } else {
        spag
    }
}

/// 基于预计算 2D 列求值 `EpicOverworld` 单点完整标量场（含惰性体积连续封口与高山湖/海岸水密洞穴护层）。
#[inline]
pub(super) fn eval_epic_point_from_col(
    seed: u64,
    caves: bool,
    col: &EpicColumn,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> Preset3DSample {
    let [wx, wy, wz] = pos;
    let macro_dist = eval_epic_macro_from_col(seed, col, wx, wy, wz);
    let mut final_dist = macro_dist;
    let mut detail_carved = false;

    if caves {
        let wy_f = wy as f32 + 0.5;
        if (-256.0..=160.0).contains(&wy_f) && macro_dist < 2.0 {
            let mut roof_cap = (160.0 - wy_f).min(wy_f - (-256.0));
            // 1. 高山湖及周边实心湖坝环带（lake_mask >= 0.20 宽于湖岸 > 3 格实心岩）：
            //    将洞穴顶盖平滑压至 ALPINE_LAKE_SAFE_CAVE_Y (48.0，低于最深湖底 60.0 共 12 格)，
            //    杜绝地下洞穴从湖底或湖坝侧壁横向击穿蓄水盆地。
            if col.lake_mask > 0.0 {
                let lake_w = smoothstep(0.0, 0.20, col.lake_mask);
                let lake_ceil = 160.0 + (ALPINE_LAKE_SAFE_CAVE_Y - 160.0) * lake_w;
                roof_cap = roof_cap.min(lake_ceil - wy_f);
            }
            // 2. 海洋与陡峭海岸带（非湖区最大水平坡度 <= 18 格/格）：
            //    凡地表高度 <= 22.0 格的陆侧/海床列将洞穴顶盖平滑压至 h_final - 22.0 以下，
            //    严格低于相邻列海床，杜绝洞穴从海岸崖壁横向穿透至海平面以下海水。
            if col.h_final < 40.0 {
                let coast_w = smoothstep(40.0, 22.0, col.h_final);
                let target_ceil = col.h_final - 22.0;
                let coast_ceil = 160.0 + (target_ceil - 160.0) * coast_w;
                roof_cap = roof_cap.min(coast_ceil - wy_f);
            }

            let eff_roof_cap = match lazy_volume {
                Some(lazy) => {
                    let band_cap = macro_dist + lazy.surface_band_voxels;
                    let lazy_cap = match lazy.active_box_voxels {
                        Some((min_v, max_v)) => {
                            band_cap.max(active_box_bubble_cap_3d(wx, wy, wz, min_v, max_v))
                        }
                        None => band_cap,
                    };
                    roof_cap.min(lazy_cap)
                }
                None => roof_cap,
            };
            if macro_dist < eff_roof_cap && eff_roof_cap > -2.0 {
                let cave_dist = eval_epic_detail(seed, wx, wy, wz);
                let carved = cave_dist.min(eff_roof_cap);
                if carved > final_dist {
                    final_dist = carved;
                    detail_carved = carved > macro_dist + 0.01;
                }
            }
        }
    }

    Preset3DSample {
        macro_dist,
        final_dist,
        detail_carved,
        sea_level: Some(col.local_water_y),
    }
}

/// 基于预计算 2D 列分类多生态地表自然材质（雪峰/草原/旱漠/海岸沙滩/陡崖裸岩，深洞统一纯岩石）。
#[inline]
pub(super) fn sample_epic_natural_from_col(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    col: &EpicColumn,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> (NaturalSample, Preset3DSample) {
    let [wx, wy, wz] = pos;
    let s = eval_epic_point_from_col(seed, caves, col, pos, lazy_volume);
    let density = encode_distance_f32(s.final_dist);
    if density >= NaturalSample::SURFACE {
        return (NaturalSample::from_density(density, nz.rock), s);
    }

    let mat = if s.detail_carved || s.macro_dist <= -3.5 {
        nz.rock
    } else {
        let up_dist = eval_epic_macro_from_col(seed, col, wx, wy + 2, wz);
        let dy_slope = (up_dist - s.macro_dist) * 0.5;
        let is_top_face = dy_slope > 0.16;
        let is_gentle = dy_slope > 0.20;
        let wy_f = wy as f32 + 0.5;

        if wy <= col.local_water_y + 3 {
            if is_top_face { nz.sand } else { nz.rock }
        } else if !is_top_face {
            nz.rock
        } else if s.macro_dist <= -1.2 {
            if col.temp > 0.16 && col.moist < -0.04 && wy_f < 145.0 {
                nz.sand
            } else {
                nz.soil
            }
        } else {
            let snowline_y = 185.0 + col.temp * 110.0;
            if wy_f >= snowline_y {
                if is_gentle { nz.snow } else { nz.rock }
            } else if col.temp > 0.16 && col.moist < -0.04 && wy_f < 150.0 {
                nz.sand
            } else {
                nz.grass
            }
        }
    };

    (NaturalSample::from_density(density, mat), s)
}

#[inline]
pub(super) fn sample_epic_overworld_natural(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> (NaturalSample, Preset3DSample) {
    let col = eval_epic_column(seed, pos[0], pos[2]);
    sample_epic_natural_from_col(seed, caves, nz, &col, pos, lazy_volume)
}

#[inline]
pub(super) fn sample_epic_overworld_voxel(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> VoxelSample {
    let col = eval_epic_column(seed, pos[0], pos[2]);
    sample_epic_voxel_from_col(seed, caves, nz, &col, pos, lazy_volume)
}

#[inline]
fn sample_epic_voxel_from_col(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    col: &EpicColumn,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> VoxelSample {
    let wy = pos[1];
    let (natural, s) = sample_epic_natural_from_col(seed, caves, nz, col, pos, lazy_volume);
    let liquid = if !natural.is_inside() && wy < col.local_water_y && s.macro_dist > -1.0 {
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

/// `EpicOverworld` 专用保守局部区间分类：
/// 基于 5×5 XZ 格点上的 7 通道原始 2D 噪声与精确每通道 Lipschitz 扩张，经单调区间算术推导
/// `[h_final_lo, h_final_hi]`、`[lake_lo, lake_hi]` 与 `[0, arch_weight_hi]`，严格零漏判且在 `L0..=L4` 均有效剪枝。
pub(super) fn classify_epic_overworld_local(
    seed: u64,
    caves: bool,
    box_min: [i128; 3],
    box_max_incl: [i128; 3],
    include_detail: bool,
    band_voxels: f32,
) -> RegionClass {
    let span_x = (box_max_incl[0] - box_min[0]).max(0);
    let span_z = (box_max_incl[2] - box_min[2]).max(0);

    let burial_threshold = if include_detail || !caves {
        4.0
    } else {
        band_voxels.max(0.0) + 4.0
    };
    let in_detail_band = include_detail
        && caves
        && (box_max_incl[1] as f32 + 0.5) >= -260.0
        && (box_min[1] as f32 + 0.5) <= 164.0;

    // 1. 5×5 XZ 采样 7 条原始 2D 噪声通道的最小/最大值。
    const STEPS_XZ: i128 = 4;
    let hx = span_x as f32 / (2.0 * STEPS_XZ as f32) + 0.5;
    let hz = span_z as f32 / (2.0 * STEPS_XZ as f32) + 0.5;
    let r_xz = hx + hz;

    let mut c_min = f32::INFINITY;
    let mut c_max = f32::NEG_INFINITY;
    let mut e_min = f32::INFINITY;
    let mut e_max = f32::NEG_INFINITY;
    let mut r0_min = f32::INFINITY;
    let mut r0_max = f32::NEG_INFINITY;
    let mut r1_min = f32::INFINITY;
    let mut r1_max = f32::NEG_INFINITY;
    let mut hill_min = f32::INFINITY;
    let mut hill_max = f32::NEG_INFINITY;
    let mut river_min = f32::INFINITY;
    let mut river_max = f32::NEG_INFINITY;
    let mut basin_min = f32::INFINITY;
    let mut basin_max = f32::NEG_INFINITY;

    for iz in 0..=STEPS_XZ {
        let wz = box_min[2] + (span_z * iz) / STEPS_XZ;
        for ix in 0..=STEPS_XZ {
            let wx = box_min[0] + (span_x * ix) / STEPS_XZ;
            let raw = eval_epic_raw_2d(seed, wx, wz);
            c_min = c_min.min(raw.c_raw);
            c_max = c_max.max(raw.c_raw);
            e_min = e_min.min(raw.e_raw);
            e_max = e_max.max(raw.e_raw);
            r0_min = r0_min.min(raw.r0_n);
            r0_max = r0_max.max(raw.r0_n);
            r1_min = r1_min.min(raw.r1_n);
            r1_max = r1_max.max(raw.r1_n);
            hill_min = hill_min.min(raw.hill_n);
            hill_max = hill_max.max(raw.hill_n);
            river_min = river_min.min(raw.river_n);
            river_max = river_max.max(raw.river_n);
            basin_min = basin_min.min(raw.basin_n);
            basin_max = basin_max.max(raw.basin_n);
        }
    }

    // 2. 按各通道解析 L1 Lipschitz 上界外扩并钳制至理论幅值范围（严格包容盒子内每一点）。
    //    `noise2_shifted(shift)` 严格满足 |n| <= 0.75 且每轴 Lipschitz <= 3.8 / 2^shift。
    let expand = |lo: f32, hi: f32, lip: f32, abs_cap: f32| -> (f32, f32) {
        let pad = lip * r_xz + 1e-4;
        ((lo - pad).max(-abs_cap), (hi + pad).min(abs_cap))
    };
    let (c_raw_lo, c_raw_hi) = expand(c_min, c_max, 0.0045, 0.975);
    let (e_raw_lo, e_raw_hi) = expand(e_min, e_max, 0.0050, 0.7875);
    let (r0_lo, r0_hi) = expand(r0_min, r0_max, 0.0076, 0.75);
    let (r1_lo, r1_hi) = expand(r1_min, r1_max, 0.0152, 0.75);
    let (hill_lo, hill_hi) = expand(hill_min, hill_max, 0.0152, 0.75);
    let (river_lo, river_hi) = expand(river_min, river_max, 0.0069, 0.90);
    let (basin_lo, basin_hi) = expand(basin_min, basin_max, 0.0076, 0.75);

    // 3. 单调区间算术传播（与 eval_epic_column 逐项代数同构）。
    let c_lo = c_raw_lo.clamp(-1.0, 1.0);
    let c_hi = c_raw_hi.clamp(-1.0, 1.0);
    let land_lo = smoothstep(-0.35, 0.25, c_lo);
    let land_hi = smoothstep(-0.35, 0.25, c_hi);

    let e_lo = (e_raw_lo * 0.65 + 0.5).clamp(0.0, 1.0);
    let e_hi = (e_raw_hi * 0.65 + 0.5).clamp(0.0, 1.0);
    let one_m_e_lo = 1.0 - e_hi;
    let one_m_e_hi = 1.0 - e_lo;

    let (abs_r0_lo, abs_r0_hi) = abs_interval(r0_lo, r0_hi);
    let ridge0_lo = (1.0 - abs_r0_hi * (4.0 / 3.0)).clamp(0.0, 1.0);
    let ridge0_hi = (1.0 - abs_r0_lo * (4.0 / 3.0)).clamp(0.0, 1.0);

    let (abs_r1_lo, abs_r1_hi) = abs_interval(r1_lo, r1_hi);
    let ridge1_lo = (1.0 - abs_r1_hi * (4.0 / 3.0)).clamp(0.0, 1.0);
    let ridge1_hi = (1.0 - abs_r1_lo * (4.0 / 3.0)).clamp(0.0, 1.0);

    let (abs_riv_lo, abs_riv_hi) = abs_interval(river_lo, river_hi);
    let gorge_lo = smoothstep(0.16, 0.0, abs_riv_hi);
    let gorge_hi = smoothstep(0.16, 0.0, abs_riv_lo);

    // continental_height_from_c 严格单调递增于 c
    let cont_lo = continental_height_from_c(c_lo);
    let cont_hi = continental_height_from_c(c_hi);

    let mtn_lo = land_lo * one_m_e_lo * one_m_e_lo;
    let mtn_hi = land_hi * one_m_e_hi * one_m_e_hi;
    let mountain_lo = mtn_lo * (ridge0_lo * ridge0_lo * 240.0 + ridge1_lo * 40.0);
    let mountain_hi = mtn_hi * (ridge0_hi * ridge0_hi * 240.0 + ridge1_hi * 40.0);

    let roll_base_lo = hill_lo * 20.0 + ridge1_lo * 12.0;
    let roll_base_hi = hill_hi * 20.0 + ridge1_hi * 12.0;
    let roll_fac_lo = 1.0 - 0.5 * mtn_hi;
    let roll_fac_hi = 1.0 - 0.5 * mtn_lo;
    let rolling_lo = if roll_base_lo >= 0.0 {
        roll_fac_lo * roll_base_lo
    } else {
        roll_fac_hi * roll_base_lo
    };
    let rolling_hi = if roll_base_hi >= 0.0 {
        roll_fac_hi * roll_base_hi
    } else {
        roll_fac_lo * roll_base_hi
    };

    let h_pre_canyon_lo = cont_lo + mountain_lo + rolling_lo;
    let h_pre_canyon_hi = cont_hi + mountain_hi + rolling_hi;

    // h - m * clamp(h + 8, 0, 88) * 0.72 对 h 单调增（斜率 >= 0.28）、对 m 单调减
    let canyon_lo = land_lo * gorge_lo;
    let canyon_hi = land_hi * gorge_hi;
    let h_pre_lake_lo =
        h_pre_canyon_lo - canyon_hi * (h_pre_canyon_lo + 8.0).clamp(0.0, 88.0) * 0.72;
    let h_pre_lake_hi =
        h_pre_canyon_hi - canyon_lo * (h_pre_canyon_hi + 8.0).clamp(0.0, 88.0) * 0.72;

    let pcore_lo =
        smoothstep(0.28, 0.56, c_lo) * smoothstep(0.38, 0.66, e_lo) * (1.0 - gorge_hi).max(0.0);
    let pcore_hi =
        smoothstep(0.28, 0.56, c_hi) * smoothstep(0.38, 0.66, e_hi) * (1.0 - gorge_lo).max(0.0);
    let lake_lo = smoothstep(0.08, 0.36, basin_lo) * pcore_lo;
    let lake_hi = smoothstep(0.08, 0.36, basin_hi) * pcore_hi;

    let rim_lo = smoothstep(0.0, 0.45, lake_lo);
    let rim_hi = smoothstep(0.0, 0.45, lake_hi);
    // h + r * max(RIM - h, 0) 对 h 与 r 均单调非减
    let h_rim_lo = h_pre_lake_lo + rim_lo * (ALPINE_LAKE_RIM_Y - h_pre_lake_lo).max(0.0);
    let h_rim_hi = h_pre_lake_hi + rim_hi * (ALPINE_LAKE_RIM_Y - h_pre_lake_hi).max(0.0);

    let bowl_lo = smoothstep(LAKE_BOWL_START, 0.92, lake_lo);
    let bowl_hi = smoothstep(LAKE_BOWL_START, 0.92, lake_hi);
    let h_final_lo = h_rim_lo - bowl_hi * 28.0;
    let h_final_hi = h_rim_hi - bowl_lo * 28.0;

    let arch_w_hi = land_hi
        * one_m_e_hi.max(gorge_hi * 0.85)
        * smoothstep(18.0, 68.0, h_final_hi)
        * (1.0 - rim_lo);
    let arch_ramp_hi = smoothstep(0.18, 0.36, arch_w_hi);

    // 4. 由精确高度区间与 3D 挑檐/石拱上界直接判定天空、水体或深岩。
    let min_y_f = box_min[1] as f32 + 0.5;
    let max_y_f = box_max_incl[1] as f32 + 0.5;

    let min_dy = min_y_f - h_final_hi;
    let overhang_up_pad = if min_dy >= 56.0 {
        0.0
    } else {
        34.5 * arch_w_hi
    };
    if min_dy - overhang_up_pad >= 10.5 {
        let lake_water_possible = lake_hi > LAKE_BOWL_START;
        let lake_water_guaranteed = lake_lo > LAKE_BOWL_START;
        let max_water_y = if lake_water_possible {
            i128::from(ALPINE_LAKE_WATER_Y)
        } else {
            i128::from(EPIC_SEA_LEVEL)
        };
        if box_min[1] >= max_water_y {
            return RegionClass::AlwaysAir;
        }
        if box_max_incl[1] < i128::from(EPIC_SEA_LEVEL)
            || (lake_water_guaranteed && box_max_incl[1] < i128::from(ALPINE_LAKE_WATER_Y))
        {
            return RegionClass::AlwaysWater;
        }
        return RegionClass::MaybeSurface;
    }

    let max_dy = max_y_f - h_final_lo;
    let carve_down_pad = if max_dy <= -56.0 {
        0.0
    } else {
        34.5 * arch_w_hi + 25.0 * arch_ramp_hi
    };
    if !in_detail_band && max_dy + carve_down_pad <= -burial_threshold * 4.0 - 0.5 {
        return RegionClass::AlwaysSolid;
    }

    RegionClass::MaybeSurface
}

/// 按 32×32 预计算列加速生成 `EpicOverworld` L0 区块（与逐点 `sample_l0_voxel` 逐位一致）。
pub(crate) fn generate_epic_overworld_chunk(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    box_min: [i128; 3],
    eff_lazy: Option<LazyVolumeEval>,
) -> ChunkData {
    let mut cols = [EpicColumn {
        h_final: 0.0,
        arch_weight: 0.0,
        arch_ramp: 0.0,
        lake_mask: 0.0,
        local_water_y: 0,
        temp: 0.0,
        moist: 0.0,
    }; CHUNK_EDGE_USIZE * CHUNK_EDGE_USIZE];
    for lz in 0..CHUNK_EDGE_USIZE {
        let wz = box_min[2] + lz as i128;
        let row = lz * CHUNK_EDGE_USIZE;
        for lx in 0..CHUNK_EDGE_USIZE {
            cols[row + lx] = eval_epic_column(seed, box_min[0] + lx as i128, wz);
        }
    }

    ChunkData::from_fn(|index| {
        let [lx, ly, lz] = index.coords();
        let col = &cols[usize::from(lz) * CHUNK_EDGE_USIZE + usize::from(lx)];
        sample_epic_voxel_from_col(
            seed,
            caves,
            nz,
            col,
            [
                box_min[0] + i128::from(lx),
                box_min[1] + i128::from(ly),
                box_min[2] + i128::from(lz),
            ],
            eff_lazy,
        )
    })
}

/// 按 36×36 预计算列加速填充 `EpicOverworld` LOD 边带（与逐点 `ProceduralL0Sampler` 逐位一致）。
#[expect(
    clippy::too_many_arguments,
    reason = "与通用 3D 边带填充入口保持同参对齐，零额外封装开销"
)]
pub(crate) fn fill_epic_overworld_lod_halo(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    halo_origin: [i128; 3],
    step: i128,
    eff_lazy: Option<LazyVolumeEval>,
    densities: &mut [u8],
    materials: &mut [NaturalId],
) -> LodHaloFill {
    let mut cols = [EpicColumn {
        h_final: 0.0,
        arch_weight: 0.0,
        arch_ramp: 0.0,
        lake_mask: 0.0,
        local_water_y: 0,
        temp: 0.0,
        moist: 0.0,
    }; FIELD_EDGE2];
    for fz in 0..FIELD_EDGE {
        let wz = halo_origin[2] + fz as i128 * step;
        let row = fz * FIELD_EDGE;
        for fx in 0..FIELD_EDGE {
            cols[row + fx] = eval_epic_column(seed, halo_origin[0] + fx as i128 * step, wz);
        }
    }

    let mut and_acc = u8::MAX;
    let mut or_acc = 0_u8;
    for fz in 0..FIELD_EDGE {
        let wz = halo_origin[2] + fz as i128 * step;
        let col_row = fz * FIELD_EDGE;
        let z_off = fz * FIELD_EDGE2;
        for fx in 0..FIELD_EDGE {
            let wx = halo_origin[0] + fx as i128 * step;
            let col = &cols[col_row + fx];
            for fy in 0..FIELD_EDGE {
                let wy = halo_origin[1] + fy as i128 * step;
                let (nat, _) =
                    sample_epic_natural_from_col(seed, caves, nz, col, [wx, wy, wz], eff_lazy);
                let idx = z_off + fy * FIELD_EDGE + fx;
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
        return LodHaloFill::EmptyWithBuffers(!has_inside);
    }
    LodHaloFill::HasSurface
}
