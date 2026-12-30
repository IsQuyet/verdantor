//! 综合史诗默认游玩世界（`TerrainPreset::EpicOverworld`）：
//! 域扭曲旋转多倍频高山雪峰、真实 3D 法向陡崖裸岩、真 3D 陡崖挑檐与天然石拱、
//! 受盆沿严格包裹的高山湖（非单一海平面水体）以及地表洁净稀疏洞口+深层惰性洞系。

use voxel::{
    CHUNK_EDGE_USIZE, ChunkData, LiquidId, NaturalId, NaturalSample, RegionClass, VoxelSample,
};

use super::{Preset3DBounds, Preset3DSample, active_box_bubble_cap_3d};
use crate::{
    FIELD_EDGE, FIELD_EDGE2, LazyVolumeEval, LodHaloFill, TerrainNz, WATER_ID, encode_distance_f32,
    noise::{noise2_f64, noise2_shifted, noise3_aniso, noise3_shifted},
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

// EpicOverworld 独立域标签（各通道素数错相 + 正交旋转，杜绝晶格共振与直线山脊折痕）。
const EPIC_CONT_A: u64 = 0xE91C_1001_C0A7_0001;
const EPIC_CONT_B: u64 = 0xE91C_1002_C0A7_0002;
const EPIC_EROS_A: u64 = 0xE91C_1003_E805_0003;
const EPIC_EROS_B: u64 = 0xE91C_1004_E805_0004;
const EPIC_WARP_X: u64 = 0xE91C_100D_7A89_000D;
const EPIC_WARP_Z: u64 = 0xE91C_100E_7A89_000E;
const EPIC_RIDGE_A: u64 = 0xE91C_1005_81D9_0005;
const EPIC_RIDGE_B: u64 = 0xE91C_1006_81D9_0006;
const EPIC_RIDGE_C: u64 = 0xE91C_100F_81D9_000F;
const EPIC_CRAG: u64 = 0xE91C_1010_C8A9_0010;
const EPIC_HILL: u64 = 0xE91C_1007_4111_0007;
const EPIC_RIVER_A: u64 = 0xE91C_1008_817E_0008;
const EPIC_RIVER_B: u64 = 0xE91C_1009_817E_0009;
const EPIC_LAKE: u64 = 0xE91C_100A_1A4E_000A;
const EPIC_TEMP: u64 = 0xE91C_100B_7E49_000B;
const EPIC_MOIST: u64 = 0xE91C_100C_4015_000C;
const EPIC_PORTAL: u64 = 0xE91C_1011_9087_0011;
const EPIC_OVERHANG: u64 = 0xE91C_2001_07E8_0001;
const EPIC_ARCH: u64 = 0xE91C_2002_A8C4_0002;
const EPIC_CAVE_S1: u64 = 0xE91C_3001_CA7E_0001;
const EPIC_CAVE_S2: u64 = 0xE91C_3002_CA7E_0002;
const EPIC_CAVE_CH: u64 = 0xE91C_3003_CA7E_0003;

/// 9 通道原始 2D 噪声采样（`eval_epic_column` 与区间算术局部分类器共用同一单一事实来源）。
#[derive(Debug, Clone, Copy)]
struct EpicRaw2D {
    c_raw: f32,
    e_raw: f32,
    r0_n: f32,
    r1_n: f32,
    r2_n: f32,
    crag_n: f32,
    hill_n: f32,
    river_n: f32,
    basin_n: f32,
}

/// 预计算的 2D 列宏观气候、地貌高度、高山湖掩码、雪线扰动与悬挑权重（每 `(wx, wz)` 仅求值一次）。
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct EpicColumn {
    pub(super) h_final: f32,
    pub(super) arch_weight: f32,
    pub(super) arch_ramp: f32,
    pub(super) lake_mask: f32,
    pub(super) local_water_y: i128,
    pub(super) temp: f32,
    pub(super) moist: f32,
    pub(super) snow_var: f32,
    pub(super) portal_open: f32,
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

/// 正交旋转 `(0.8, 0.6; -0.6, 0.8)`（精确保长 36.87°，打破坐标轴向折痕，L1 扩张因子严格 `<= 1.4`）。
#[inline]
fn rot37(x: f64, z: f64) -> (f64, f64) {
    (0.8 * x - 0.6 * z, 0.6 * x + 0.8 * z)
}

#[inline]
pub(super) const fn epic_overworld_bounds(caves: bool) -> Preset3DBounds {
    Preset3DBounds {
        // h_final ∈ [-76, +515]，3D 挑檐/石拱包络 ±56 格 => 宏观非均匀带 [-140, +576]（[-70m, +288m]）
        // 多层地下洞系 [-256, +160] => 全量下界 -272（-136m）
        full_min_y: if caves { -272 } else { -140 },
        full_max_y: 576,
        macro_min_y: -140,
        macro_max_y: 576,
        below_min_is_solid: true,
        sea_level: Some(EPIC_SEA_LEVEL),
        detail_y_range: if caves { Some((-256.0, 160.0)) } else { None },
        // 采用精确 2D 原始通道单调区间算术局部分类器，不走通用 3×3×3 常量 Lipschitz 分支。
        macro_lipschitz: None,
    }
}

#[inline]
fn eval_epic_raw_2d(seed: u64, wx: i128, wz: i128) -> EpicRaw2D {
    let fx = wx as f64 + 0.5;
    let fz = wz as f64 + 0.5;

    let c_raw = noise2_shifted(seed, EPIC_CONT_A, 11, 131, 257, wx, wz) * 0.95
        + noise2_shifted(seed, EPIC_CONT_B, 9, 59, 173, wx, wz) * 0.35;
    let e_raw = noise2_shifted(seed, EPIC_EROS_A, 10, 311, 89, wx, wz) * 0.80
        + noise2_shifted(seed, EPIC_EROS_B, 9, 19, 149, wx, wz) * 0.25;

    // 大尺度平滑域扭曲（±42 格 = ±21m，Jacobian L1 <= 1 + 2 * 56 * 3.8 / 512 = 1.83），彻底消除直线山脊与网格感。
    let warp_x = f64::from(noise2_shifted(seed, EPIC_WARP_X, 9, 97, 211, wx, wz)) * 56.0;
    let warp_z = f64::from(noise2_shifted(seed, EPIC_WARP_Z, 9, 181, 43, wx, wz)) * 56.0;
    let wwx = fx + warp_x;
    let wwz = fz + warp_z;

    let (rx1, rz1) = rot37(wwx, wwz);
    let (rx2, rz2) = rot37(rx1, rz1);
    let (rx3, rz3) = rot37(fx, fz);
    let (rx4, rz4) = rot37(rx3, rz3);

    // 4 级旋转/域扭曲山脊与碎岩细节（256m -> 112m -> 48m -> 22m）
    let r0_n = noise2_f64(seed, EPIC_RIDGE_A, 1.0 / 512.0, rx1 + 41.0, rz1 + 197.0);
    let r1_n = noise2_f64(seed, EPIC_RIDGE_B, 1.0 / 224.0, rx2 + 83.0, rz2 + 29.0);
    let r2_n = noise2_f64(seed, EPIC_RIDGE_C, 1.0 / 96.0, rx3 + 127.0, rz3 + 53.0);
    let crag_n = noise2_f64(seed, EPIC_CRAG, 1.0 / 44.0, rx4 + 19.0, rz4 + 163.0);

    let hill_n = noise2_shifted(seed, EPIC_HILL, 8, 17, 103, wx, wz);
    let river_n = noise2_f64(seed, EPIC_RIVER_A, 1.0 / 1024.0, rx3 + 223.0, rz3 + 67.0)
        + noise2_f64(seed, EPIC_RIVER_B, 1.0 / 256.0, rx4 + 37.0, rz4 + 139.0) * 0.16;
    let basin_n = noise2_shifted(seed, EPIC_LAKE, 9, 157, 271, wx, wz);

    EpicRaw2D {
        c_raw,
        e_raw,
        r0_n,
        r1_n,
        r2_n,
        crag_n,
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
    let ridge2 = (1.0 - (raw.r2_n * (4.0 / 3.0)).abs()).clamp(0.0, 1.0);
    let gorge_w = smoothstep(0.16, 0.0, raw.river_n.abs());

    // 1. 大陆基底 + 乘法调制多倍频雪峰主脊/次脊/陡岩 + 丘陵微起伏
    let continental_h = continental_height_from_c(c);
    let mtn_strength = land * (1.0 - e) * (1.0 - e);
    let mountain_h =
        mtn_strength * (ridge0_sq * 250.0 + ridge1 * (32.0 + ridge0 * 74.0) + ridge2 * 30.0);
    let rolling_h = (1.0 - 0.5 * mtn_strength) * (raw.hill_n * 18.0 + ridge1 * 12.0 + ridge2 * 9.0);
    let detail_h = raw.crag_n * (4.0 + mtn_strength * 12.0);
    let h_pre_canyon = continental_h + mountain_h + rolling_h + detail_h;

    // 2. 蜿蜒河谷与深峡谷切槽（贴海口自动汇入海平面）
    let canyon_mask = land * gorge_w;
    let canyon_cut = canyon_mask * (h_pre_canyon + 8.0).clamp(0.0, 96.0) * 0.74;
    let h_pre_lake = h_pre_canyon - canyon_cut;

    // 3. 高原封闭盆地与高山湖：先将外沿环带（lake_mask ∈ [0, 0.45]）抬升至 >= RIM_Y，
    //    仅在完全被实心坝体包裹的核心区（lake_mask > 0.50）下挖湖盆并启用高山湖水面。
    let plateau_core =
        smoothstep(0.24, 0.52, c) * smoothstep(0.36, 0.64, e) * (1.0 - gorge_w).max(0.0);
    let lake_mask = smoothstep(0.05, 0.32, raw.basin_n) * plateau_core;
    let rim_lift_w = smoothstep(0.0, 0.45, lake_mask);
    let h_with_rim = h_pre_lake + rim_lift_w * (ALPINE_LAKE_RIM_Y - h_pre_lake).max(0.0);
    let bowl = smoothstep(LAKE_BOWL_START, 0.92, lake_mask);
    let h_final = h_with_rim - bowl * 28.0;

    let local_water_y = if lake_mask > LAKE_BOWL_START {
        i128::from(ALPINE_LAKE_WATER_Y)
    } else {
        i128::from(EPIC_SEA_LEVEL)
    };

    // 4. 真 3D 陡崖挑檐与天然石拱权重（仅作用于高山崖壁与峡谷壁，远离低矮缓丘、水面与高山湖坝体）
    let mtn_arch = (1.0 - e) * smoothstep(68.0, 136.0, h_final);
    let canyon_arch = gorge_w * 0.85 * smoothstep(28.0, 72.0, h_final);
    let arch_weight = land * mtn_arch.max(canyon_arch) * (1.0 - rim_lift_w);
    let arch_ramp = smoothstep(0.18, 0.36, arch_weight);

    // 5. 生态气候场、自然雪线微扰动与稀疏洞口开启掩码
    let temp = noise2_shifted(seed, EPIC_TEMP, 10, 193, 47, wx, wz);
    let moist = noise2_shifted(seed, EPIC_MOIST, 10, 61, 229, wx, wz);
    let snow_var = raw.r2_n * 22.0 + raw.crag_n * 10.0;
    let portal_n = noise2_shifted(seed, EPIC_PORTAL, 8, 137, 293, wx, wz);
    let portal_open = smoothstep(0.24, 0.42, portal_n);

    EpicColumn {
        h_final,
        arch_weight,
        arch_ramp,
        lake_mask,
        local_water_y,
        temp,
        moist,
        snow_var,
        portal_open,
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
    // 各向异性 3D 崖面挑檐（32m 水平 / 16m 垂直，垂直梯度 > 1，真实产生岩壁内凹挑檐与阶梯岩层）
    let ov_n = noise3_aniso(seed, EPIC_OVERHANG, 6, 5, [29, 61, 97], wx, wy, wz);
    let overhang = ov_n * 46.0 * col.arch_weight * att;

    // 陡崖中下部连续镂空天然石拱/穿山洞口（归入宏观场，2km 远景全可见，C¹ 连续零刀切阶跃）
    let arch_carve = if col.arch_ramp > 0.0 && (-46.0..=-6.0).contains(&dy) {
        let arch_att = (1.0 - ((dy + 26.0) / 20.0).abs()).clamp(0.0, 1.0);
        let arch_n = noise3_aniso(seed, EPIC_ARCH, 6, 5, [71, 13, 43], wx, wy, wz);
        (arch_n - 0.22).max(0.0) * 84.0 * col.arch_ramp * arch_att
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

/// 基于预计算 2D 列求值 `EpicOverworld` 单点完整标量场（含惰性体积连续封口、稀疏表层洞口与高山湖/海岸水密洞穴护层）。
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
            // 2. 海洋与陡峭海岸带：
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
                // 地表薄壳防孔洞保护：深层（macro_dist <= -10）全量开放洞系，
                // 浅层（-10..+2）仅在稀疏洞口区（portal_open > 0）向地表自然开口，避免草坡密集麻点孔洞。
                let crust_w = smoothstep(-10.0, -2.0, macro_dist);
                let surface_seal = crust_w * (1.0 - col.portal_open) * 18.0;
                let cave_dist = eval_epic_detail(seed, wx, wy, wz) - surface_seal;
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

/// 基于预计算 2D 列与真实 3D 宏观法向分类多生态地表自然材质（雪峰/裸岩陡崖/草原/旱漠/海岸沙滩）。
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "热点体素采样函数，按需传入预缓存邻列以避免 2D 重复求值"
)]
pub(super) fn sample_epic_natural_from_col(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    col: &EpicColumn,
    col_px: Option<&EpicColumn>,
    col_pz: Option<&EpicColumn>,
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
        // 仅在薄地表壳层（-3.5 < macro_dist < 0）计算真实 3D 宏观表面法向 ny：
        // 陡崖、峡谷壁、山脊险坡与挑檐底面全部暴露裸岩，缓坡与平台自然附着草被/积雪/沙滩。
        let px_owned;
        let px = match col_px {
            Some(c) => c,
            None => {
                px_owned = eval_epic_column(seed, wx + 2, wz);
                &px_owned
            }
        };
        let pz_owned;
        let pz = match col_pz {
            Some(c) => c,
            None => {
                pz_owned = eval_epic_column(seed, wx, wz + 2);
                &pz_owned
            }
        };
        let gx = eval_epic_macro_from_col(seed, px, wx + 2, wy, wz) - s.macro_dist;
        let gy = eval_epic_macro_from_col(seed, col, wx, wy + 2, wz) - s.macro_dist;
        let gz = eval_epic_macro_from_col(seed, pz, wx, wy, wz + 2) - s.macro_dist;
        let grad_len = (gx * gx + gy * gy + gz * gz).sqrt().max(1e-4);
        let ny = gy / grad_len;

        let wy_f = wy as f32 + 0.5;
        let snowline_y = 148.0 + col.temp * 72.0 + col.snow_var;
        let is_desert = col.temp > 0.16 && col.moist < -0.04 && wy_f < 145.0;

        if wy <= col.local_water_y + 3 {
            if ny >= 0.74 { nz.sand } else { nz.rock }
        } else if ny < 0.64 || (wy_f > 140.0 && ny < 0.72 && wy_f < snowline_y) {
            nz.rock
        } else if s.macro_dist <= -1.2 {
            if is_desert { nz.sand } else { nz.soil }
        } else if wy_f >= snowline_y {
            if ny >= 0.70 { nz.snow } else { nz.rock }
        } else if is_desert {
            nz.sand
        } else {
            nz.grass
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
    sample_epic_natural_from_col(seed, caves, nz, &col, None, None, pos, lazy_volume)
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
    sample_epic_voxel_from_col(seed, caves, nz, &col, None, None, pos, lazy_volume)
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "与 sample_epic_natural_from_col 对齐的列缓存快捷采样入口"
)]
fn sample_epic_voxel_from_col(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    col: &EpicColumn,
    col_px: Option<&EpicColumn>,
    col_pz: Option<&EpicColumn>,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> VoxelSample {
    let wy = pos[1];
    let (natural, s) =
        sample_epic_natural_from_col(seed, caves, nz, col, col_px, col_pz, pos, lazy_volume);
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
/// 基于 5×5 XZ 格点上的 9 通道原始 2D 噪声与精确每通道（含域扭曲与旋转雅可比）Lipschitz 扩张，
/// 经单调区间算术推导 `[h_final_lo, h_final_hi]`、`[lake_lo, lake_hi]` 与 `[0, arch_weight_hi]`，
/// 严格零漏判且在 `L0..=L4` 均有效剪枝。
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

    // 1. 5×5 XZ 采样 9 条原始 2D 噪声通道的最小/最大值。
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
    let mut r2_min = f32::INFINITY;
    let mut r2_max = f32::NEG_INFINITY;
    let mut crag_min = f32::INFINITY;
    let mut crag_max = f32::NEG_INFINITY;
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
            r2_min = r2_min.min(raw.r2_n);
            r2_max = r2_max.max(raw.r2_n);
            crag_min = crag_min.min(raw.crag_n);
            crag_max = crag_max.max(raw.crag_n);
            hill_min = hill_min.min(raw.hill_n);
            hill_max = hill_max.max(raw.hill_n);
            river_min = river_min.min(raw.river_n);
            river_max = river_max.max(raw.river_n);
            basin_min = basin_min.min(raw.basin_n);
            basin_max = basin_max.max(raw.basin_n);
        }
    }

    // 2. 按各通道解析 L1 Lipschitz 上界（含域扭曲 Jacobian <= 1.83 与正交旋转 L1 <= 1.4）外扩并钳制至理论幅值。
    let expand = |lo: f32, hi: f32, lip: f32, abs_cap: f32| -> (f32, f32) {
        let pad = lip * r_xz + 1e-4;
        ((lo - pad).max(-abs_cap), (hi + pad).min(abs_cap))
    };
    let (c_raw_lo, c_raw_hi) = expand(c_min, c_max, 0.0045, 0.975);
    let (e_raw_lo, e_raw_hi) = expand(e_min, e_max, 0.0050, 0.7875);
    // r0: warp(1.83) * rot37(1.4) * 3.8 / 512 = 0.0190 -> 0.020
    let (r0_lo, r0_hi) = expand(r0_min, r0_max, 0.020, 0.75);
    // r1: warp(1.83) * rot74(1.4) * 3.8 / 224 = 0.0435 -> 0.045
    let (r1_lo, r1_hi) = expand(r1_min, r1_max, 0.045, 0.75);
    // r2: rot37(1.4) * 3.8 / 96 = 0.0554 -> 0.058
    let (r2_lo, r2_hi) = expand(r2_min, r2_max, 0.058, 0.75);
    // crag: rot74(1.4) * 3.8 / 44 = 0.121 -> 0.125
    let (crag_lo, crag_hi) = expand(crag_min, crag_max, 0.125, 0.75);
    let (hill_lo, hill_hi) = expand(hill_min, hill_max, 0.0152, 0.75);
    // river: rot37(1.4)*3.8/1024 + 0.16*rot74(1.4)*3.8/256 = 0.0052 + 0.0033 = 0.0085 -> 0.0092
    let (river_lo, river_hi) = expand(river_min, river_max, 0.0092, 0.87);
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

    let (abs_r2_lo, abs_r2_hi) = abs_interval(r2_lo, r2_hi);
    let ridge2_lo = (1.0 - abs_r2_hi * (4.0 / 3.0)).clamp(0.0, 1.0);
    let ridge2_hi = (1.0 - abs_r2_lo * (4.0 / 3.0)).clamp(0.0, 1.0);

    let (abs_riv_lo, abs_riv_hi) = abs_interval(river_lo, river_hi);
    let gorge_lo = smoothstep(0.16, 0.0, abs_riv_hi);
    let gorge_hi = smoothstep(0.16, 0.0, abs_riv_lo);

    // continental_height_from_c 严格单调递增于 c
    let cont_lo = continental_height_from_c(c_lo);
    let cont_hi = continental_height_from_c(c_hi);

    let mtn_lo = land_lo * one_m_e_lo * one_m_e_lo;
    let mtn_hi = land_hi * one_m_e_hi * one_m_e_hi;
    let mountain_lo = mtn_lo
        * (ridge0_lo * ridge0_lo * 250.0
            + ridge1_lo * (32.0 + ridge0_lo * 74.0)
            + ridge2_lo * 30.0);
    let mountain_hi = mtn_hi
        * (ridge0_hi * ridge0_hi * 250.0
            + ridge1_hi * (32.0 + ridge0_hi * 74.0)
            + ridge2_hi * 30.0);

    let roll_base_lo = hill_lo * 18.0 + ridge1_lo * 12.0 + ridge2_lo * 9.0;
    let roll_base_hi = hill_hi * 18.0 + ridge1_hi * 12.0 + ridge2_hi * 9.0;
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

    let det_fac_lo = 4.0 + mtn_lo * 12.0;
    let det_fac_hi = 4.0 + mtn_hi * 12.0;
    let detail_lo = if crag_lo >= 0.0 {
        crag_lo * det_fac_lo
    } else {
        crag_lo * det_fac_hi
    };
    let detail_hi = if crag_hi >= 0.0 {
        crag_hi * det_fac_hi
    } else {
        crag_hi * det_fac_lo
    };

    let h_pre_canyon_lo = cont_lo + mountain_lo + rolling_lo + detail_lo;
    let h_pre_canyon_hi = cont_hi + mountain_hi + rolling_hi + detail_hi;

    // h - m * clamp(h + 8, 0, 96) * 0.74 对 h 单调增（斜率 >= 0.26）、对 m 单调减
    let canyon_lo = land_lo * gorge_lo;
    let canyon_hi = land_hi * gorge_hi;
    let h_pre_lake_lo =
        h_pre_canyon_lo - canyon_hi * (h_pre_canyon_lo + 8.0).clamp(0.0, 96.0) * 0.74;
    let h_pre_lake_hi =
        h_pre_canyon_hi - canyon_lo * (h_pre_canyon_hi + 8.0).clamp(0.0, 96.0) * 0.74;

    let pcore_lo =
        smoothstep(0.24, 0.52, c_lo) * smoothstep(0.36, 0.64, e_lo) * (1.0 - gorge_hi).max(0.0);
    let pcore_hi =
        smoothstep(0.24, 0.52, c_hi) * smoothstep(0.36, 0.64, e_hi) * (1.0 - gorge_lo).max(0.0);
    let lake_lo = smoothstep(0.05, 0.32, basin_lo) * pcore_lo;
    let lake_hi = smoothstep(0.05, 0.32, basin_hi) * pcore_hi;

    let rim_lo = smoothstep(0.0, 0.45, lake_lo);
    let rim_hi = smoothstep(0.0, 0.45, lake_hi);
    // h + r * max(RIM - h, 0) 对 h 与 r 均单调非减
    let h_rim_lo = h_pre_lake_lo + rim_lo * (ALPINE_LAKE_RIM_Y - h_pre_lake_lo).max(0.0);
    let h_rim_hi = h_pre_lake_hi + rim_hi * (ALPINE_LAKE_RIM_Y - h_pre_lake_hi).max(0.0);

    let bowl_lo = smoothstep(LAKE_BOWL_START, 0.92, lake_lo);
    let bowl_hi = smoothstep(LAKE_BOWL_START, 0.92, lake_hi);
    let h_final_lo = h_rim_lo - bowl_hi * 28.0;
    let h_final_hi = h_rim_hi - bowl_lo * 28.0;

    let mtn_arch_hi = one_m_e_hi * smoothstep(68.0, 136.0, h_final_hi);
    let canyon_arch_hi = gorge_hi * 0.85 * smoothstep(28.0, 72.0, h_final_hi);
    let arch_w_hi = land_hi * mtn_arch_hi.max(canyon_arch_hi) * (1.0 - rim_lo);
    let arch_ramp_hi = smoothstep(0.18, 0.36, arch_w_hi);

    // 4. 由精确高度区间与 3D 挑檐/石拱上界直接判定天空、水体或深岩。
    let min_y_f = box_min[1] as f32 + 0.5;
    let max_y_f = box_max_incl[1] as f32 + 0.5;

    let min_dy = min_y_f - h_final_hi;
    let overhang_up_pad = if min_dy >= 56.0 {
        0.0
    } else if min_dy >= 0.0 {
        (1.0 - min_dy / 56.0).clamp(0.0, 1.0) * 42.0 * arch_w_hi
    } else {
        42.0 * arch_w_hi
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
        // 对 dy <= 0：dy 与 att(dy)=clamp(1 + dy/56, 0, 1) 均单调增；对 dy <= -26：arch_att(dy) 亦单调增，
        // 故在 (-∞, max_dy] 上严格于 dy = max_dy 处取到上界。
        let att_hi = if max_dy <= 0.0 {
            (1.0 + max_dy / 56.0).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let arch_att_hi = if max_dy <= -26.0 {
            ((max_dy + 46.0) / 20.0).clamp(0.0, 1.0)
        } else {
            1.0
        };
        42.0 * arch_w_hi * att_hi + 58.0 * arch_ramp_hi * arch_att_hi
    };
    if !in_detail_band && max_dy + carve_down_pad <= -burial_threshold * 4.0 - 0.5 {
        return RegionClass::AlwaysSolid;
    }

    RegionClass::MaybeSurface
}

/// 按 34×34 预计算列加速生成 `EpicOverworld` L0 区块（O(1) 邻列法向，与逐点 `sample_l0_voxel` 逐位一致）。
pub(crate) fn generate_epic_overworld_chunk(
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    box_min: [i128; 3],
    eff_lazy: Option<LazyVolumeEval>,
) -> ChunkData {
    const PAD_EDGE: usize = CHUNK_EDGE_USIZE + 2;
    let mut cols = [EpicColumn::default(); PAD_EDGE * PAD_EDGE];
    for lz in 0..PAD_EDGE {
        let wz = box_min[2] + lz as i128;
        let row = lz * PAD_EDGE;
        for lx in 0..PAD_EDGE {
            cols[row + lx] = eval_epic_column(seed, box_min[0] + lx as i128, wz);
        }
    }

    ChunkData::from_fn(|index| {
        let [lx, ly, lz] = index.coords();
        let lxu = usize::from(lx);
        let lzu = usize::from(lz);
        let col = &cols[lzu * PAD_EDGE + lxu];
        let col_px = &cols[lzu * PAD_EDGE + lxu + 2];
        let col_pz = &cols[(lzu + 2) * PAD_EDGE + lxu];
        sample_epic_voxel_from_col(
            seed,
            caves,
            nz,
            col,
            Some(col_px),
            Some(col_pz),
            [
                box_min[0] + i128::from(lx),
                box_min[1] + i128::from(ly),
                box_min[2] + i128::from(lz),
            ],
            eff_lazy,
        )
    })
}

/// 按预计算列加速填充 `EpicOverworld` LOD 边带（与逐点 `ProceduralL0Sampler` 逐位一致）。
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
    const PAD_EDGE: usize = FIELD_EDGE + 2;
    let pad = if step == 1 {
        2
    } else if step == 2 {
        1
    } else {
        0
    };
    let grid_edge = FIELD_EDGE + pad;
    let mut cols = [EpicColumn::default(); PAD_EDGE * PAD_EDGE];
    for fz in 0..grid_edge {
        let wz = halo_origin[2] + fz as i128 * step;
        let row = fz * grid_edge;
        for fx in 0..grid_edge {
            cols[row + fx] = eval_epic_column(seed, halo_origin[0] + fx as i128 * step, wz);
        }
    }

    let mut and_acc = u8::MAX;
    let mut or_acc = 0_u8;
    for fz in 0..FIELD_EDGE {
        let wz = halo_origin[2] + fz as i128 * step;
        let col_row = fz * grid_edge;
        let z_off = fz * FIELD_EDGE2;
        for fx in 0..FIELD_EDGE {
            let wx = halo_origin[0] + fx as i128 * step;
            let col = &cols[col_row + fx];
            let (col_px, col_pz) = if step == 1 {
                (
                    Some(&cols[col_row + fx + 2]),
                    Some(&cols[(fz + 2) * grid_edge + fx]),
                )
            } else if step == 2 {
                (
                    Some(&cols[col_row + fx + 1]),
                    Some(&cols[(fz + 1) * grid_edge + fx]),
                )
            } else {
                (None, None)
            };
            for fy in 0..FIELD_EDGE {
                let wy = halo_origin[1] + fy as i128 * step;
                let (nat, _) = sample_epic_natural_from_col(
                    seed,
                    caves,
                    nz,
                    col,
                    col_px,
                    col_pz,
                    [wx, wy, wz],
                    eff_lazy,
                );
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
