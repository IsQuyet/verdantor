//! 真 3D 正交地形预设（闭集枚举静态分发、连续 3D 标量场与严格保守 Lipschitz 区间分类）。

mod epic_overworld;

use std::{fmt, str::FromStr};

use voxel::{LiquidId, NaturalSample, RegionClass, VoxelSample};

use self::epic_overworld::{
    classify_epic_overworld_local, epic_overworld_bounds, eval_epic_column,
    eval_epic_overworld_macro, eval_epic_point_from_col, sample_epic_overworld_natural,
    sample_epic_overworld_voxel,
};
pub(super) use self::epic_overworld::{
    fill_epic_overworld_lod_halo, generate_epic_overworld_chunk,
};
use super::{
    LazyVolumeEval, TerrainNz, WATER_ID, encode_distance_f32,
    noise::{noise2_shifted, noise3_shifted},
};

/// 地形生成器算法契约版本号（写入存档 `WorldMeta`，用于识别地形语义演化）。
pub const GENERATOR_VERSION: u32 = 1;

/// 正交世界地形预设（按块/边带级静态分发，体素内循环零虚调用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TerrainPreset {
    /// 既有 2D 缓坡 + 浅洞基线（与历史基准保持逐位一致）。
    #[default]
    ClassicHills,
    /// 综合史诗默认游玩世界：大尺度大陆/雪峰/峡谷/旱漠多生态、真 3D 挑檐与石拱、高山湖非单一水体与惰性多层洞系。
    EpicOverworld,
    /// 250m+ 大高差山脉、陡崖与反斜坡峡谷（无浮空岛、无深洞，专测山体遮挡与大高差边界）。
    AlpineCanyons,
    /// 多层分离 3D 浮空岛群（上下均纯空、无岩床底板，专破 2D 高度图与单层天光假设）。
    SkyIslands,
    /// 多层地下巨型溶洞、错相通道与地表天坑（专测深洞可见性与惰性体积裁剪）。
    CavernLabyrinth,
    /// 高密垂直巨柱、天然拱桥与镂空冠层连廊（专测高频零碎遮挡与微多边形压力）。
    CanopyPillars,
}

impl TerrainPreset {
    /// 全部内置预设的有序清单。
    pub const ALL: [Self; 6] = [
        Self::EpicOverworld,
        Self::ClassicHills,
        Self::AlpineCanyons,
        Self::SkyIslands,
        Self::CavernLabyrinth,
        Self::CanopyPillars,
    ];

    /// 返回持久化与 CLI 使用的规范短标识符。
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClassicHills => "classic_hills",
            Self::EpicOverworld => "epic_overworld",
            Self::AlpineCanyons => "alpine_canyons",
            Self::SkyIslands => "sky_islands",
            Self::CavernLabyrinth => "cavern_labyrinth",
            Self::CanopyPillars => "canopy_pillars",
        }
    }

    /// 返回面向界面的可读名称。
    #[inline]
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ClassicHills => "Classic Hills",
            Self::EpicOverworld => "Epic Overworld",
            Self::AlpineCanyons => "Alpine Canyons",
            Self::SkyIslands => "Sky Islands",
            Self::CavernLabyrinth => "Cavern Labyrinth",
            Self::CanopyPillars => "Canopy Pillars",
        }
    }

    /// 严格按持久化规范短标识符（与 [`Self::as_str`] 逐字一致）解析预设，不接受别名或大小写变体。
    #[inline]
    #[must_use]
    pub fn from_canonical_str(s: &str) -> Option<Self> {
        match s {
            "classic_hills" => Some(Self::ClassicHills),
            "epic_overworld" => Some(Self::EpicOverworld),
            "alpine_canyons" => Some(Self::AlpineCanyons),
            "sky_islands" => Some(Self::SkyIslands),
            "cavern_labyrinth" => Some(Self::CavernLabyrinth),
            "canopy_pillars" => Some(Self::CanopyPillars),
            _ => None,
        }
    }

    /// 按 CLI 宽容短标识符（忽略大小写、连字符/下划线与常用短别名）解析预设。
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        let norm = s.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "classic_hills" | "classic" => Some(Self::ClassicHills),
            "epic_overworld" | "epic" => Some(Self::EpicOverworld),
            "alpine_canyons" | "alpine" => Some(Self::AlpineCanyons),
            "sky_islands" | "sky" => Some(Self::SkyIslands),
            "cavern_labyrinth" | "cavern" | "caverns" => Some(Self::CavernLabyrinth),
            "canopy_pillars" | "canopy" | "pillars" => Some(Self::CanopyPillars),
            _ => None,
        }
    }

    /// 返回在列表中的下一个预设（供 UI 循环切换）。
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::EpicOverworld => Self::ClassicHills,
            Self::ClassicHills => Self::AlpineCanyons,
            Self::AlpineCanyons => Self::SkyIslands,
            Self::SkyIslands => Self::CavernLabyrinth,
            Self::CavernLabyrinth => Self::CanopyPillars,
            Self::CanopyPillars => Self::EpicOverworld,
        }
    }
}

impl fmt::Display for TerrainPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TerrainPreset {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| {
            format!(
                "未知地形预设 '{s}'（可选: epic_overworld, classic_hills, alpine_canyons, sky_islands, cavern_labyrinth, canopy_pillars）"
            )
        })
    }
}

/// 3D 预设在单点处的求值输出（距离单位：体素，`< 0` 为实心， `>= 0` 为空气/水体）。
#[derive(Debug, Clone, Copy)]
pub(super) struct Preset3DSample {
    pub(super) macro_dist: f32,
    pub(super) final_dist: f32,
    pub(super) detail_carved: bool,
    pub(super) sea_level: Option<i128>,
}

/// 3D 预设的全局垂直与水体几何描述（体素单位，供 O(1) 解析剪枝与八叉树根栈使用）。
#[derive(Debug, Clone, Copy)]
pub(super) struct Preset3DBounds {
    pub(super) full_min_y: i64,
    pub(super) full_max_y: i64,
    pub(super) macro_min_y: i64,
    pub(super) macro_max_y: i64,
    pub(super) below_min_is_solid: bool,
    pub(super) sea_level: Option<i64>,
    pub(super) detail_y_range: Option<(f32, f32)>,
    /// 宏观标量场三轴保守 L1 Lipschitz 上界 `(Lx, Ly, Lz)`（`None` 表示该预设采用专用区间算术局部分类器）。
    pub(super) macro_lipschitz: Option<[f32; 3]>,
}

// 各 3D 预设独立域标签（避免不同预设/通道间哈希碰撞）。
const ALPINE_D0: u64 = 0xA1B0_1001_51E0_0001;
const ALPINE_D1: u64 = 0xA1B0_1002_51E0_0002;
const ALPINE_D2: u64 = 0xA1B0_1003_51E0_0003;
const ALPINE_D3: u64 = 0xA1B0_1004_51E0_0004;

const SKY_LO_A: u64 = 0x5C11_2001_F10A_0001;
const SKY_LO_B: u64 = 0x5C11_2002_F10A_0002;
const SKY_HI_A: u64 = 0x5C11_2003_F10A_0003;
const SKY_HI_B: u64 = 0x5C11_2004_F10A_0004;

const CAVERN_D0: u64 = 0xCA7E_3001_D3E9_0001;
const CAVERN_D1: u64 = 0xCA7E_3002_D3E9_0002;
const CAVERN_D2: u64 = 0xCA7E_3003_D3E9_0003;
const CAVERN_D3: u64 = 0xCA7E_3004_D3E9_0004;
const CAVERN_D4: u64 = 0xCA7E_3005_D3E9_0005;

const CANOPY_D0: u64 = 0xCA90_4001_911A_0001;
const CANOPY_D1: u64 = 0xCA90_4002_911A_0002;
const CANOPY_D2: u64 = 0xCA90_4003_911A_0003;
const CANOPY_D3: u64 = 0xCA90_4004_911A_0004;
const CANOPY_D4: u64 = 0xCA90_4005_911A_0005;

#[inline]
pub(super) const fn preset_3d_bounds(preset: TerrainPreset, caves: bool) -> Preset3DBounds {
    match preset {
        TerrainPreset::ClassicHills => panic!("ClassicHills 走专用经典生成器路径"),
        TerrainPreset::EpicOverworld => epic_overworld_bounds(caves),
        TerrainPreset::AlpineCanyons => Preset3DBounds {
            // h ∈ [-122.5, +486.5]，挑檐带 ±72 格 => 非均匀带 [-196, +560]（y ∈ [-98m, +280m]）
            full_min_y: -204,
            full_max_y: 568,
            macro_min_y: -204,
            macro_max_y: 568,
            below_min_is_solid: true,
            sea_level: Some(0),
            detail_y_range: None,
            // raw * 0.25: Lx = Lz <= 5.23, Ly <= 0.92
            macro_lipschitz: Some([5.5, 1.0, 5.5]),
        },
        TerrainPreset::SkyIslands => Preset3DBounds {
            // 下层岛 [-55, +64]，上层岛 [+152, +284]，上下均为纯空天
            full_min_y: -64,
            full_max_y: 292,
            macro_min_y: -64,
            macro_max_y: 292,
            below_min_is_solid: false,
            sea_level: None,
            detail_y_range: None,
            // Lx = Lz <= 1.89, Ly <= 4.72
            macro_lipschitz: Some([2.0, 4.8, 2.0]),
        },
        TerrainPreset::CavernLabyrinth => Preset3DBounds {
            // 宏观台地 + 天坑 [-116, +88]，多层深洞 [-336, +24]
            full_min_y: if caves { -352 } else { -124 },
            full_max_y: 92,
            macro_min_y: -124,
            macro_max_y: 92,
            below_min_is_solid: true,
            sea_level: None,
            detail_y_range: if caves { Some((-336.0, 24.0)) } else { None },
            // max(d_surface, pit_dist): Lx = Lz <= 1.45, Ly <= 1.05
            macro_lipschitz: Some([1.5, 1.05, 1.5]),
        },
        TerrainPreset::CanopyPillars => Preset3DBounds {
            // 地面 [-4, +28]，柱群最高 +276，冠层连廊 [+172, +260]
            full_min_y: -20,
            full_max_y: 288,
            macro_min_y: -20,
            macro_max_y: 288,
            below_min_is_solid: true,
            sea_level: None,
            detail_y_range: None,
            // min(d_floor, d_pillar, d_canopy): Lx = Lz <= 2.85, Ly <= 5.03
            macro_lipschitz: Some([3.0, 5.2, 3.0]),
        },
    }
}

#[inline]
fn active_box_bubble_cap_3d(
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
fn eval_alpine_canyons_macro(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let wy_f = wy as f32 + 0.5;
    let n0 = noise2_shifted(seed, ALPINE_D0, 9, 13, 29, wx, wz);
    let ridge0 = (1.0 - (n0 * (4.0 / 3.0)).abs()).clamp(0.0, 1.0);
    let r0 = ridge0 * ridge0;
    let c0 = noise2_shifted(seed, ALPINE_D1, 8, 71, 47, wx, wz);
    let n1 = noise2_shifted(seed, ALPINE_D2, 7, 19, 83, wx, wz);
    let ridge1 = (1.0 - (n1 * (4.0 / 3.0)).abs()).clamp(0.0, 1.0);
    let h = -40.0 + r0 * 380.0 + c0 * 110.0 + ridge1 * 64.0;
    let dy = wy_f - h;
    let att = (1.0 - (dy / 72.0).abs()).clamp(0.0, 1.0);
    let overhang = if att > 0.0 {
        noise3_shifted(seed, ALPINE_D3, 7, [31, 59, 97], wx, wy, wz) * 44.0 * att
    } else {
        0.0
    };
    (dy - overhang) * 0.25
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "双层浮空岛共用紧凑内联标量核，避免重复结构体拷贝"
)]
fn eval_sky_island_layer(
    seed: u64,
    wx: i128,
    wy: i128,
    wz: i128,
    y_center: f32,
    half_top: f32,
    half_bot: f32,
    domain_a: u64,
    domain_b: u64,
    off_a: [i128; 3],
    off_b: [i128; 3],
) -> f32 {
    let dy = (wy as f32 + 0.5) - y_center;
    let vn = if dy >= 0.0 {
        dy / half_top
    } else {
        -dy / half_bot
    };
    let v_pen = (vn * vn).min(4.0);
    let shape = noise3_shifted(seed, domain_a, 7, off_a, wx, wy, wz) * 0.72
        + noise3_shifted(seed, domain_b, 5, off_b, wx, wy, wz) * 0.24;
    (v_pen + 0.20 - shape) * 24.0
}

#[inline]
fn eval_sky_islands_macro(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let d_lo = eval_sky_island_layer(
        seed,
        wx,
        wy,
        wz,
        24.0,
        34.0,
        68.0,
        SKY_LO_A,
        SKY_LO_B,
        [17, 37, 61],
        [43, 19, 89],
    );
    let d_hi = eval_sky_island_layer(
        seed,
        wx,
        wy,
        wz,
        240.0,
        38.0,
        76.0,
        SKY_HI_A,
        SKY_HI_B,
        [73, 11, 53],
        [29, 83, 41],
    );
    d_lo.min(d_hi)
}

#[inline]
fn eval_cavern_labyrinth_macro(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let wy_f = wy as f32 + 0.5;
    let h = 48.0 + noise2_shifted(seed, CAVERN_D0, 8, 11, 23, wx, wz) * 32.0;
    let d_surface = (wy_f - h) * 0.8;
    let pit_n = noise2_shifted(seed, CAVERN_D1, 7, 43, 67, wx, wz);
    let pit_cap = (wy_f - (-104.0)).min(96.0 - wy_f);
    let pit_dist = ((pit_n - 0.46) * 48.0).min(pit_cap);
    d_surface.max(pit_dist)
}

#[inline]
fn eval_cavern_labyrinth_detail(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let cheese = (noise3_shifted(seed, CAVERN_D2, 6, [17, 31, 53], wx, wy, wz) - 0.36) * 36.0;
    let s1 = noise3_shifted(seed, CAVERN_D3, 5, [13, 29, 47], wx, wy, wz);
    let s2 = noise3_shifted(seed, CAVERN_D4, 5, [71, 17, 83], wx, wy, wz);
    let spag = (0.045 - (s1 * s1 + s2 * s2)) * 45.0;
    cheese.max(spag)
}

#[inline]
fn eval_canopy_pillars_macro(seed: u64, wx: i128, wy: i128, wz: i128) -> f32 {
    let wy_f = wy as f32 + 0.5;
    let h_floor = 12.0 + noise2_shifted(seed, CANOPY_D0, 7, 5, 19, wx, wz) * 20.0;
    let d_floor = (wy_f - h_floor) * 0.8;

    let p_val = noise2_shifted(seed, CANOPY_D1, 5, 37, 61, wx, wz)
        + noise3_shifted(seed, CANOPY_D2, 6, [11, 23, 41], wx, wy, wz) * 0.25;
    let top_pen = ((wy_f - 236.0) * 0.04).max(0.0);
    let d_pillar = (0.28 + top_pen - p_val) * 20.0;

    let vn = ((wy_f - 216.0) / 36.0).abs().min(2.0);
    let c_n = noise3_shifted(seed, CANOPY_D3, 6, [73, 13, 29], wx, wy, wz) * 0.75
        - noise3_shifted(seed, CANOPY_D4, 5, [53, 89, 17], wx, wy, wz) * 0.25;
    let d_canopy = (vn * vn + 0.15 - c_n) * 22.0;

    d_floor.min(d_pillar).min(d_canopy)
}

#[inline]
pub(super) fn eval_preset_3d_macro(
    preset: TerrainPreset,
    seed: u64,
    wx: i128,
    wy: i128,
    wz: i128,
) -> f32 {
    match preset {
        TerrainPreset::ClassicHills => unreachable!(),
        TerrainPreset::EpicOverworld => eval_epic_overworld_macro(seed, wx, wy, wz),
        TerrainPreset::AlpineCanyons => eval_alpine_canyons_macro(seed, wx, wy, wz),
        TerrainPreset::SkyIslands => eval_sky_islands_macro(seed, wx, wy, wz),
        TerrainPreset::CavernLabyrinth => eval_cavern_labyrinth_macro(seed, wx, wy, wz),
        TerrainPreset::CanopyPillars => eval_canopy_pillars_macro(seed, wx, wy, wz),
    }
}

/// 统一求值真 3D 预设单点标量距离（含可选 `LazyVolumeEval` 连续封口包络），所有生成/边带/采样路径共用此单一事实来源。
#[inline]
pub(super) fn eval_preset_3d_point(
    preset: TerrainPreset,
    seed: u64,
    caves: bool,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> Preset3DSample {
    if preset == TerrainPreset::EpicOverworld {
        let col = eval_epic_column(seed, pos[0], pos[2]);
        return eval_epic_point_from_col(seed, caves, &col, pos, lazy_volume);
    }
    let [wx, wy, wz] = pos;
    let bounds = preset_3d_bounds(preset, caves);
    let macro_dist = eval_preset_3d_macro(preset, seed, wx, wy, wz);
    let mut final_dist = macro_dist;
    let mut detail_carved = false;

    if let Some((c_min, c_max)) = bounds.detail_y_range {
        let wy_f = wy as f32 + 0.5;
        if wy_f >= c_min && wy_f <= c_max && macro_dist < 2.0 {
            let roof_cap = (c_max - wy_f).min(wy_f - c_min);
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
                let cave_dist = eval_cavern_labyrinth_detail(seed, wx, wy, wz);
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
        sea_level: bounds.sea_level.map(i128::from),
    }
}

/// 根据 3D 预设局部几何特征分配自然材质（坡度通过轻量化纵/横差分估计，保证跨路径逐位一致）。
#[inline]
pub(super) fn sample_preset_3d_natural(
    preset: TerrainPreset,
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> (NaturalSample, Preset3DSample) {
    if preset == TerrainPreset::EpicOverworld {
        return sample_epic_overworld_natural(seed, caves, nz, pos, lazy_volume);
    }
    let [wx, wy, wz] = pos;
    let s = eval_preset_3d_point(preset, seed, caves, pos, lazy_volume);
    let density = encode_distance_f32(s.final_dist);
    if density >= NaturalSample::SURFACE {
        return (NaturalSample::from_density(density, nz.rock), s);
    }
    let mat = if s.detail_carved || s.macro_dist <= -3.5 {
        nz.rock
    } else {
        // 以 +Y 方向 2 格差分判断是否为朝上外露顶面（悬崖侧壁/倒悬底面自动归为岩石）。
        let up_dist = eval_preset_3d_macro(preset, seed, wx, wy + 2, wz);
        let dy_slope = (up_dist - s.macro_dist) * 0.5;
        let is_top_face = dy_slope > 0.18;
        if let Some(sea_i) = s.sea_level
            && wy <= sea_i + 2
        {
            nz.sand
        } else if !is_top_face {
            nz.rock
        } else if s.macro_dist <= -1.2 {
            nz.soil
        } else if matches!(preset, TerrainPreset::AlpineCanyons) && wy > 340 {
            // 高海拔山脊裸岩带
            nz.rock
        } else {
            nz.grass
        }
    };
    (NaturalSample::from_density(density, mat), s)
}

#[inline]
pub(super) fn sample_preset_3d_voxel(
    preset: TerrainPreset,
    seed: u64,
    caves: bool,
    nz: &TerrainNz,
    pos: [i128; 3],
    lazy_volume: Option<LazyVolumeEval>,
) -> VoxelSample {
    if preset == TerrainPreset::EpicOverworld {
        return sample_epic_overworld_voxel(seed, caves, nz, pos, lazy_volume);
    }
    let wy = pos[1];
    let (natural, s) = sample_preset_3d_natural(preset, seed, caves, nz, pos, lazy_volume);
    let liquid = match s.sea_level {
        Some(sea_i) if !natural.is_inside() && wy < sea_i && s.macro_dist > -1.0 => WATER_ID,
        _ => LiquidId(0),
    };
    VoxelSample {
        natural,
        liquid,
        ..VoxelSample::AIR
    }
}

/// 计算真 3D 预设在给定细节模式与表面带余量下的保守有效下界（体素坐标，单一事实来源）。
///
/// 当预设无独立细节洞穴层（`detail_y_range.is_none()`）或请求全量求值时，宏观与全量共享 `full_min_y`；
/// 仅在含独立细节层且请求宏观带时按 `band_voxels` 下延并严格以 `full_min_y` 钳制，杜绝非有限/超大余量溢出。
#[inline]
pub(super) fn preset_3d_effective_min_y(
    preset: TerrainPreset,
    caves: bool,
    include_detail: bool,
    band_voxels: f32,
) -> i128 {
    let bounds = preset_3d_bounds(preset, caves);
    let full_min = i128::from(bounds.full_min_y);
    if include_detail || bounds.detail_y_range.is_none() {
        return full_min;
    }
    if !band_voxels.is_finite() || band_voxels >= 1_000_000.0 {
        return full_min;
    }
    let band_pad = (band_voxels.max(0.0).ceil() as i128)
        .saturating_mul(4)
        .saturating_add(8);
    i128::from(bounds.macro_min_y)
        .saturating_sub(band_pad)
        .max(full_min)
}

/// 真 3D 预设 O(1) 全局解析分类（零噪声采样，严格保守不漏判）。
#[inline]
pub(super) fn try_classify_preset_3d_analytic(
    preset: TerrainPreset,
    caves: bool,
    halo_min_y: i128,
    halo_max_y: i128,
    include_detail: bool,
    band_voxels: f32,
) -> Option<RegionClass> {
    let bounds = preset_3d_bounds(preset, caves);
    let min_y = preset_3d_effective_min_y(preset, caves, include_detail, band_voxels);
    let max_y = i128::from(bounds.macro_max_y);

    // 1. 严格高于最高可能实心体素
    if halo_min_y >= max_y {
        return match bounds.sea_level {
            Some(sea) if halo_max_y <= i128::from(sea) => Some(RegionClass::AlwaysWater),
            Some(sea) if halo_min_y < i128::from(sea) => None,
            _ => Some(RegionClass::AlwaysAir),
        };
    }

    // 2. SkyIslands 层间纯空走廊 O(1) 早退（下层岛 <= 64，上层岛 >= 152）
    if matches!(preset, TerrainPreset::SkyIslands) && halo_min_y >= 68 && halo_max_y <= 148 {
        return Some(RegionClass::AlwaysAir);
    }

    // 3. 严格低于最低可能表面/洞穴带
    if halo_max_y <= min_y {
        if bounds.below_min_is_solid {
            return Some(RegionClass::AlwaysSolid);
        }
        return Some(RegionClass::AlwaysAir);
    }

    None
}

/// 真 3D 预设局部 3×3×3 保守 Lipschitz 区间分类（严格零漏判）。
pub(super) fn classify_preset_3d_local(
    preset: TerrainPreset,
    seed: u64,
    caves: bool,
    box_min: [i128; 3],
    box_max_incl: [i128; 3],
    include_detail: bool,
    band_voxels: f32,
) -> RegionClass {
    if preset == TerrainPreset::EpicOverworld {
        return classify_epic_overworld_local(
            seed,
            caves,
            box_min,
            box_max_incl,
            include_detail,
            band_voxels,
        );
    }
    let bounds = preset_3d_bounds(preset, caves);
    let span_x = (box_max_incl[0] - box_min[0]).max(0);
    let span_y = (box_max_incl[1] - box_min[1]).max(0);
    let span_z = (box_max_incl[2] - box_min[2]).max(0);

    // 仅在 3×3×3 采样半步裕量有实际剪枝收益时执行局部求界，大块直接保守返回 MaybeSurface。
    const STEPS: i128 = 2; // 3×3×3 = 27 点
    let hx = span_x as f32 / (2.0 * STEPS as f32) + 0.5;
    let hy = span_y as f32 / (2.0 * STEPS as f32) + 0.5;
    let hz = span_z as f32 / (2.0 * STEPS as f32) + 0.5;
    let Some([lx, ly, lz]) = bounds.macro_lipschitz else {
        return RegionClass::MaybeSurface;
    };
    let lip = lx * hx + ly * hy + lz * hz;

    let burial_threshold = if include_detail || bounds.detail_y_range.is_none() {
        4.0
    } else {
        band_voxels.max(0.0) + 4.0
    };
    let in_detail_band = include_detail
        && bounds.detail_y_range.is_some_and(|(c_min, c_max)| {
            (box_max_incl[1] as f32 + 0.5) >= c_min - 4.0
                && (box_min[1] as f32 + 0.5) <= c_max + 4.0
        });

    // 若 Lipschitz 裕量本身大于合理距离幅度（大粗节点），无剪枝可能，直接快速返回 MaybeSurface。
    if lip > 180.0 {
        return RegionClass::MaybeSurface;
    }

    let mut s_min = f32::INFINITY;
    let mut s_max = f32::NEG_INFINITY;
    for iz in 0..=STEPS {
        let wz = box_min[2] + (span_z * iz) / STEPS;
        for iy in 0..=STEPS {
            let wy = box_min[1] + (span_y * iy) / STEPS;
            for ix in 0..=STEPS {
                let wx = box_min[0] + (span_x * ix) / STEPS;
                let d = eval_preset_3d_macro(preset, seed, wx, wy, wz);
                s_min = s_min.min(d);
                s_max = s_max.max(d);
            }
        }
    }

    if s_min - lip >= 2.5 {
        return match bounds.sea_level {
            Some(sea) if box_min[1] >= i128::from(sea) => RegionClass::AlwaysAir,
            Some(sea) if box_max_incl[1] < i128::from(sea) => RegionClass::AlwaysWater,
            Some(_) => RegionClass::MaybeSurface,
            None => RegionClass::AlwaysAir,
        };
    }

    if !in_detail_band && s_max + lip <= -burial_threshold {
        return RegionClass::AlwaysSolid;
    }

    RegionClass::MaybeSurface
}

/// 真 3D 预设 `coarse_uniform_y_range` 快速解析单态判定（供 `VoxelWorld` 与流式器 O(1) 折叠使用）。
#[inline]
pub(super) fn preset_3d_coarse_uniform_y_range(
    preset: TerrainPreset,
    caves: bool,
    rock: VoxelSample,
    min_y: i64,
    max_incl_y: i64,
) -> Option<VoxelSample> {
    if min_y > max_incl_y {
        return None;
    }
    match try_classify_preset_3d_analytic(
        preset,
        caves,
        i128::from(min_y),
        i128::from(max_incl_y) + 1,
        true,
        0.0,
    )? {
        RegionClass::AlwaysAir => Some(VoxelSample::AIR),
        RegionClass::AlwaysWater => Some(super::water_sample()),
        RegionClass::AlwaysSolid => Some(rock),
        RegionClass::MaybeSurface => None,
    }
}
