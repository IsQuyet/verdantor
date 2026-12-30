//! 确定性安全出生点查询：按体素支撑、干燥净空与两级优先级（露天干地优先、洞穴降级、终极悬停兜底）定位玩家位姿。

use std::ops::ControlFlow;

use physics::{CHARACTER_EYE_HEIGHT, CHARACTER_HEIGHT, CHARACTER_RADIUS};
use voxel::{NaturalSample, RegionClass, VOXEL_SIZE_METERS, VoxelSample};
use world::BLOCK_AIR;
use worldgen::TerrainGenerator;

const DEFAULT_ORIGIN_XZ_M: [f32; 2] = [8.0, 8.0];
const DEFAULT_MAX_SEARCH_RADIUS_M: f32 = 512.0;
/// 允许查询的参考原点水平坐标硬上界（米）：保证 `f32` 与 `i64` 体素运算全程具备充足防溢出裕量。
const MAX_ORIGIN_COORD_M: f32 = 16_777_216.0;
/// 允许单次螺旋搜索的最大半径硬上界（米）：配合远圈分级步长保证最坏情况（全海/全空）耗时严格有界。
const MAX_SEARCH_RADIUS_M: f32 = 2_048.0;
/// 竖向体素扫描安全钳制范围（避免极端 `base_height` 导致 `i64` 边界溢出）。
const SAFE_Y_VOXEL_LIMIT: i64 = 1_000_000_000;

/// 角色脚底安全抬头余量（米），避免精确落在 MC/体素表面上产生初始穿透。
const FEET_SURFACE_CLEARANCE_M: f32 = 0.05;
/// 终极兜底悬停在最高非空气体素之上的安全高度余量（米）。
const FALLBACK_HOVER_CLEARANCE_M: f32 = 2.0;
/// 竖向空间二分剪枝的叶子区间高度（体素）。
const VERTICAL_LEAF_SPAN_VOXELS: i64 = 8;

/// 安全出生点查询参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafeSpawnQuery {
    /// 参考水平原点（世界米坐标 `[x, z]`）。
    pub origin_xz_m: [f32; 2],
    /// 最大螺旋搜索半径（米）。
    pub max_search_radius_m: f32,
}

impl Default for SafeSpawnQuery {
    fn default() -> Self {
        Self {
            origin_xz_m: DEFAULT_ORIGIN_XZ_M,
            max_search_radius_m: DEFAULT_MAX_SEARCH_RADIUS_M,
        }
    }
}

/// 安全出生点查询结果（满足 `eye_pos[1] == feet_pos[1] + CHARACTER_EYE_HEIGHT`）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafeSpawnResult {
    /// 玩家相机/眼部世界坐标（米）。
    pub eye_pos: [f32; 3],
    /// 玩家角色胶囊脚底世界坐标（米）。
    pub feet_pos: [f32; 3],
    /// 出生点正上方是否直通露天空气（无顶盖遮挡）。
    pub open_sky: bool,
    /// 是否触发了极端无地可站时的安全悬停终极兜底。
    pub fallback: bool,
}

/// 在给定地形生成器上按确定性螺旋搜索安全出生点。
///
/// 搜索优先级：
/// 1. **露天干地优先**：由近及远采样水平格柱，自顶向下定位最高非液体实心表面，要求覆盖
///    `±CHARACTER_RADIUS` 足迹存在稳固支撑（相邻高差 `<= 1` 格即 `0.5m`）且上方完整
///    `CHARACTER_HEIGHT` 净空干燥无固体/液体；
/// 2. **封闭空腔降级**：若搜索半径内无露天干地（如全顶盖洞穴或水下空腔），在同半径内自上而下
///    扫描垂直空气空腔底面，返回最近的安全站立点（`open_sky = false`）；
/// 3. **终极安全兜底**：若全空或全海世界均无站立点，返回参考列最高非空气表面上方的确定性安全悬停位姿
///    （`fallback = true`，非卡岩、非水下、无 `NaN`）。
#[must_use]
pub fn find_safe_spawn(generator: &TerrainGenerator, query: SafeSpawnQuery) -> SafeSpawnResult {
    let origin_x = if query.origin_xz_m[0].is_finite() {
        query.origin_xz_m[0].clamp(-MAX_ORIGIN_COORD_M, MAX_ORIGIN_COORD_M)
    } else {
        DEFAULT_ORIGIN_XZ_M[0]
    };
    let origin_z = if query.origin_xz_m[1].is_finite() {
        query.origin_xz_m[1].clamp(-MAX_ORIGIN_COORD_M, MAX_ORIGIN_COORD_M)
    } else {
        DEFAULT_ORIGIN_XZ_M[1]
    };
    let max_radius_m = if query.max_search_radius_m.is_finite() && query.max_search_radius_m >= 0.0
    {
        query.max_search_radius_m.min(MAX_SEARCH_RADIUS_M)
    } else {
        0.0
    };

    let ox = (f64::from(origin_x) / f64::from(VOXEL_SIZE_METERS)).floor() as i64;
    let oz = (f64::from(origin_z) / f64::from(VOXEL_SIZE_METERS)).floor() as i64;
    let max_r_vox = (f64::from(max_radius_m) / f64::from(VOXEL_SIZE_METERS)).floor() as i64;
    let max_r_vox_sq = i128::from(max_r_vox) * i128::from(max_r_vox);

    let (y_min_v, y_max_v) = search_y_voxel_bounds(generator);
    let required_headroom_voxels = required_headroom_layers();

    // 第 1 级：露天干地优先
    if let Some(found) =
        for_each_spiral_column(
            ox,
            oz,
            max_r_vox,
            max_r_vox_sq,
            |wx, wz| match scan_column_open_sky(
                generator,
                wx,
                wz,
                y_min_v,
                y_max_v,
                required_headroom_voxels,
            ) {
                Some(result) => ControlFlow::Break(result),
                None => ControlFlow::Continue(()),
            },
        )
    {
        return found;
    }

    // 第 2 级：封闭空腔底面优雅降级
    if let Some(found) =
        for_each_spiral_column(
            ox,
            oz,
            max_r_vox,
            max_r_vox_sq,
            |wx, wz| match scan_column_enclosed(
                generator,
                wx,
                wz,
                y_min_v,
                y_max_v,
                required_headroom_voxels,
            ) {
                Some(result) => ControlFlow::Break(result),
                None => ControlFlow::Continue(()),
            },
        )
    {
        return found;
    }

    // 第 3 级：极端全空/全海世界终极安全悬停兜底
    fallback_hover_pose(
        generator,
        ox,
        oz,
        y_min_v,
        y_max_v,
        required_headroom_voxels,
    )
}

#[inline]
fn required_headroom_layers() -> i64 {
    // 脚底最大插值抬高不超过 0.30m（0.6 格）+ 角色身高 1.75m（3.5 格）= 4.1 格，向上取整 5 格（2.5m）。
    let max_height_voxels =
        (CHARACTER_HEIGHT + 0.5 * VOXEL_SIZE_METERS + FEET_SURFACE_CLEARANCE_M) / VOXEL_SIZE_METERS;
    (max_height_voxels.ceil() as i64).max(4)
}

#[inline]
fn radius_footprint_voxels() -> i64 {
    // 体素中心偏移 0.25m + CHARACTER_RADIUS (0.35m) = 0.60m => 覆盖中心格 ±1 格（共 3×3）。
    ((0.5 * VOXEL_SIZE_METERS + CHARACTER_RADIUS) / VOXEL_SIZE_METERS).floor() as i64
}

#[inline]
fn search_y_voxel_bounds(generator: &TerrainGenerator) -> (i64, i64) {
    let (min_m, max_m) = generator.non_uniform_y_bounds_m();
    let y_min = if min_m.is_finite() {
        ((f64::from(min_m) / f64::from(VOXEL_SIZE_METERS)).floor() as i64)
            .clamp(-SAFE_Y_VOXEL_LIMIT, SAFE_Y_VOXEL_LIMIT)
            .saturating_sub(2)
    } else {
        -512
    };
    let y_max = if max_m.is_finite() {
        ((f64::from(max_m) / f64::from(VOXEL_SIZE_METERS)).ceil() as i64)
            .clamp(-SAFE_Y_VOXEL_LIMIT, SAFE_Y_VOXEL_LIMIT)
            .saturating_add(6)
    } else {
        1024
    };
    if y_min < y_max {
        (y_min, y_max)
    } else {
        (y_min, y_min.saturating_add(32))
    }
}

#[inline]
const fn is_solid(sample: VoxelSample) -> bool {
    sample.natural.is_inside() || sample.block.0 != BLOCK_AIR.0
}

#[inline]
const fn is_clear_dry(sample: VoxelSample) -> bool {
    !is_solid(sample) && sample.liquid.0 == 0
}

#[inline]
fn voxel_center_xz_m(wx: i64, wz: i64) -> [f32; 2] {
    [
        (wx as f32 + 0.5) * VOXEL_SIZE_METERS,
        (wz as f32 + 0.5) * VOXEL_SIZE_METERS,
    ]
}

#[inline]
fn build_spawn_result(
    wx: i64,
    wz: i64,
    feet_y: f32,
    open_sky: bool,
    fallback: bool,
) -> SafeSpawnResult {
    let [x_m, z_m] = voxel_center_xz_m(wx, wz);
    let feet_pos = [x_m, feet_y, z_m];
    let eye_pos = [x_m, feet_y + CHARACTER_EYE_HEIGHT, z_m];
    SafeSpawnResult {
        eye_pos,
        feet_pos,
        open_sky,
        fallback,
    }
}

/// 分级步长确定性方环螺旋遍历：近处 1m 精搜，中距 2m/4m，远距 8m，严格受 `max_r_vox_sq` 约束。
fn for_each_spiral_column<T>(
    ox: i64,
    oz: i64,
    max_r_vox: i64,
    max_r_vox_sq: i128,
    mut visit: impl FnMut(i64, i64) -> ControlFlow<T>,
) -> Option<T> {
    if let ControlFlow::Break(hit) = visit(ox, oz) {
        return Some(hit);
    }
    if max_r_vox < 2 {
        return None;
    }

    let mut r = 2_i64;
    while r <= max_r_vox {
        let step = if r <= 16 {
            2
        } else if r <= 64 {
            4
        } else if r <= 256 {
            8
        } else if r <= 1024 {
            32
        } else {
            128
        };

        // 从轴向正中点向四角推进，优先命中欧氏距离更近的候选列。
        let mut t = 0_i64;
        while t <= r {
            let r_sq = i128::from(r) * i128::from(r) + i128::from(t) * i128::from(t);
            if r_sq <= max_r_vox_sq {
                if t == 0 {
                    for (dx, dz) in [(0, r), (r, 0), (0, -r), (-r, 0)] {
                        if let ControlFlow::Break(hit) =
                            visit(ox.saturating_add(dx), oz.saturating_add(dz))
                        {
                            return Some(hit);
                        }
                    }
                } else if t < r {
                    for (dx, dz) in [
                        (t, r),
                        (-t, r),
                        (t, -r),
                        (-t, -r),
                        (r, t),
                        (r, -t),
                        (-r, t),
                        (-r, -t),
                    ] {
                        if let ControlFlow::Break(hit) =
                            visit(ox.saturating_add(dx), oz.saturating_add(dz))
                        {
                            return Some(hit);
                        }
                    }
                } else {
                    for (dx, dz) in [(r, r), (-r, r), (r, -r), (-r, -r)] {
                        if let ControlFlow::Break(hit) =
                            visit(ox.saturating_add(dx), oz.saturating_add(dz))
                        {
                            return Some(hit);
                        }
                    }
                }
            }
            match t.checked_add(step) {
                Some(next_t) => t = next_t,
                None => break,
            }
        }

        let next_step = if r < 16 {
            2
        } else if r < 64 {
            4
        } else if r < 256 {
            8
        } else if r < 1024 {
            32
        } else {
            128
        };
        match r.checked_add(next_step) {
            Some(next_r) => r = next_r,
            None => break,
        }
    }

    None
}

enum OpenSkyOutcome {
    AllClear,
    Found(SafeSpawnResult),
    Stop,
}

fn scan_column_open_sky(
    generator: &TerrainGenerator,
    wx: i64,
    wz: i64,
    y_min_v: i64,
    y_max_v: i64,
    headroom_layers: i64,
) -> Option<SafeSpawnResult> {
    let rad = radius_footprint_voxels();
    match scan_open_sky_interval(generator, wx, wz, rad, y_min_v, y_max_v, headroom_layers) {
        OpenSkyOutcome::Found(res) => Some(res),
        OpenSkyOutcome::AllClear | OpenSkyOutcome::Stop => None,
    }
}

fn scan_open_sky_interval(
    generator: &TerrainGenerator,
    wx: i64,
    wz: i64,
    rad: i64,
    y_lo: i64,
    y_hi: i64,
    headroom_layers: i64,
) -> OpenSkyOutcome {
    if y_lo >= y_hi {
        return OpenSkyOutcome::AllClear;
    }
    let class = generator.classify_voxel_box(
        [i128::from(wx - rad), i128::from(y_lo), i128::from(wz - rad)],
        [
            i128::from(wx + rad + 1),
            i128::from(y_hi),
            i128::from(wz + rad + 1),
        ],
    );
    match class {
        RegionClass::AlwaysAir => return OpenSkyOutcome::AllClear,
        RegionClass::AlwaysWater | RegionClass::AlwaysSolid => return OpenSkyOutcome::Stop,
        RegionClass::MaybeSurface => {}
    }

    if y_hi - y_lo > VERTICAL_LEAF_SPAN_VOXELS {
        let mid = y_lo + (y_hi - y_lo) / 2;
        match scan_open_sky_interval(generator, wx, wz, rad, mid, y_hi, headroom_layers) {
            OpenSkyOutcome::AllClear => {
                return scan_open_sky_interval(generator, wx, wz, rad, y_lo, mid, headroom_layers);
            }
            outcome @ (OpenSkyOutcome::Found(_) | OpenSkyOutcome::Stop) => return outcome,
        }
    }

    for wy in (y_lo..y_hi).rev() {
        let sample = generator.sample_l0_voxel(wx, wy, wz);
        if sample.liquid.0 != 0 {
            return OpenSkyOutcome::Stop;
        }
        if is_solid(sample) {
            if let Some(feet_y) =
                validate_standing_spot(generator, wx, wy, wz, rad, headroom_layers)
            {
                return OpenSkyOutcome::Found(build_spawn_result(wx, wz, feet_y, true, false));
            }
            return OpenSkyOutcome::Stop;
        }
    }

    OpenSkyOutcome::AllClear
}

fn scan_column_enclosed(
    generator: &TerrainGenerator,
    wx: i64,
    wz: i64,
    y_min_v: i64,
    y_max_v: i64,
    headroom_layers: i64,
) -> Option<SafeSpawnResult> {
    let rad = radius_footprint_voxels();
    let mut air_run = 0_i64;
    let mut saw_ceiling = false;
    scan_enclosed_interval(
        generator,
        wx,
        wz,
        rad,
        y_min_v,
        y_max_v,
        headroom_layers,
        &mut air_run,
        &mut saw_ceiling,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "递归竖向空腔扫描需要携带区间与累计净空计数"
)]
fn scan_enclosed_interval(
    generator: &TerrainGenerator,
    wx: i64,
    wz: i64,
    rad: i64,
    y_lo: i64,
    y_hi: i64,
    headroom_layers: i64,
    air_run: &mut i64,
    saw_ceiling: &mut bool,
) -> Option<SafeSpawnResult> {
    if y_lo >= y_hi {
        return None;
    }
    let class = generator.classify_voxel_box(
        [i128::from(wx - rad), i128::from(y_lo), i128::from(wz - rad)],
        [
            i128::from(wx + rad + 1),
            i128::from(y_hi),
            i128::from(wz + rad + 1),
        ],
    );
    match class {
        RegionClass::AlwaysAir => {
            *air_run = air_run.saturating_add(y_hi - y_lo);
            return None;
        }
        RegionClass::AlwaysWater | RegionClass::AlwaysSolid => {
            *air_run = 0;
            *saw_ceiling = true;
            return None;
        }
        RegionClass::MaybeSurface => {}
    }

    if y_hi - y_lo > VERTICAL_LEAF_SPAN_VOXELS {
        let mid = y_lo + (y_hi - y_lo) / 2;
        if let Some(res) = scan_enclosed_interval(
            generator,
            wx,
            wz,
            rad,
            mid,
            y_hi,
            headroom_layers,
            air_run,
            saw_ceiling,
        ) {
            return Some(res);
        }
        return scan_enclosed_interval(
            generator,
            wx,
            wz,
            rad,
            y_lo,
            mid,
            headroom_layers,
            air_run,
            saw_ceiling,
        );
    }

    for wy in (y_lo..y_hi).rev() {
        let sample = generator.sample_l0_voxel(wx, wy, wz);
        if sample.liquid.0 != 0 {
            *air_run = 0;
            *saw_ceiling = true;
        } else if !is_solid(sample) {
            *air_run = air_run.saturating_add(1);
        } else {
            if *air_run >= headroom_layers
                && let Some(feet_y) =
                    validate_standing_spot(generator, wx, wy, wz, rad, headroom_layers)
            {
                return Some(build_spawn_result(wx, wz, feet_y, !*saw_ceiling, false));
            }
            *air_run = 0;
            *saw_ceiling = true;
        }
    }

    None
}

/// 校核 `(wx, wy_solid, wz)` 顶面是否满足 3×3 稳固支撑（高差 `<= 1` 格）与 `headroom_layers` 干燥净空，
/// 并返回精确定位在最高表面之上的脚底高度 `feet_y`。
fn validate_standing_spot(
    generator: &TerrainGenerator,
    wx: i64,
    wy_solid: i64,
    wz: i64,
    rad: i64,
    headroom_layers: i64,
) -> Option<f32> {
    let mut max_surface_y = (wy_solid + 1) as f32 * VOXEL_SIZE_METERS;

    for dz in -rad..=rad {
        for dx in -rad..=rad {
            let cx = wx + dx;
            let cz = wz + dz;

            let s_foot = generator.sample_l0_voxel(cx, wy_solid + 1, cz);
            if !is_clear_dry(s_foot) {
                return None;
            }
            for dy in 2..=headroom_layers {
                let s_head = generator.sample_l0_voxel(cx, wy_solid + dy, cz);
                if !is_clear_dry(s_head) {
                    return None;
                }
            }

            let s_cur = generator.sample_l0_voxel(cx, wy_solid, cz);
            if s_cur.liquid.0 != 0 {
                return None;
            }
            if is_solid(s_cur) {
                if s_cur.block.0 == BLOCK_AIR.0 && s_cur.natural.is_inside() {
                    let d0 = f32::from(s_cur.natural.density());
                    let d1 = f32::from(s_foot.natural.density());
                    let t = if d1 > d0 {
                        ((f32::from(NaturalSample::SURFACE) - d0) / (d1 - d0)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let surf_y = (wy_solid as f32 + 0.5 + t) * VOXEL_SIZE_METERS;
                    max_surface_y = max_surface_y.max(surf_y);
                }
            } else {
                // 中心柱脚底正下方必须为实心；周缘邻格允许低 1 格（0.5m）台阶，但必须有干地支撑。
                if dx == 0 && dz == 0 {
                    return None;
                }
                let s_below = generator.sample_l0_voxel(cx, wy_solid - 1, cz);
                if !is_solid(s_below) || s_below.liquid.0 != 0 {
                    return None;
                }
            }
        }
    }

    Some(max_surface_y + FEET_SURFACE_CLEARANCE_M)
}

fn fallback_hover_pose(
    generator: &TerrainGenerator,
    ox: i64,
    oz: i64,
    y_min_v: i64,
    y_max_v: i64,
    headroom_layers: i64,
) -> SafeSpawnResult {
    let rad = radius_footprint_voxels();
    let highest_non_air =
        find_highest_non_air_in_footprint(generator, ox, oz, rad, y_min_v, y_max_v);
    let mut base_y_v = match highest_non_air {
        Some(y_top) => y_top + 1 + (FALLBACK_HOVER_CLEARANCE_M / VOXEL_SIZE_METERS).ceil() as i64,
        None => ((15.5 - CHARACTER_EYE_HEIGHT) / VOXEL_SIZE_METERS).round() as i64,
    };

    // 确保兜底悬停高度之上整个胶囊包络均为纯空气无液体。
    let max_hover_y = y_max_v.saturating_add(64);
    while !is_footprint_clear_dry(generator, ox, base_y_v, oz, rad, headroom_layers) {
        base_y_v = base_y_v.saturating_add(4);
        if base_y_v > max_hover_y {
            break;
        }
    }

    let feet_y = base_y_v as f32 * VOXEL_SIZE_METERS + FEET_SURFACE_CLEARANCE_M;
    build_spawn_result(ox, oz, feet_y, true, true)
}

fn find_highest_non_air_in_footprint(
    generator: &TerrainGenerator,
    wx: i64,
    wz: i64,
    rad: i64,
    y_lo: i64,
    y_hi: i64,
) -> Option<i64> {
    if y_lo >= y_hi {
        return None;
    }
    let class = generator.classify_voxel_box(
        [i128::from(wx - rad), i128::from(y_lo), i128::from(wz - rad)],
        [
            i128::from(wx + rad + 1),
            i128::from(y_hi),
            i128::from(wz + rad + 1),
        ],
    );
    if matches!(class, RegionClass::AlwaysAir) {
        return None;
    }
    if y_hi - y_lo > VERTICAL_LEAF_SPAN_VOXELS {
        let mid = y_lo + (y_hi - y_lo) / 2;
        if let Some(top) = find_highest_non_air_in_footprint(generator, wx, wz, rad, mid, y_hi) {
            return Some(top);
        }
        return find_highest_non_air_in_footprint(generator, wx, wz, rad, y_lo, mid);
    }

    for wy in (y_lo..y_hi).rev() {
        for dz in -rad..=rad {
            for dx in -rad..=rad {
                let s = generator.sample_l0_voxel(wx + dx, wy, wz + dz);
                if !is_clear_dry(s) {
                    return Some(wy);
                }
            }
        }
    }
    None
}

fn is_footprint_clear_dry(
    generator: &TerrainGenerator,
    wx: i64,
    foot_wy: i64,
    wz: i64,
    rad: i64,
    headroom_layers: i64,
) -> bool {
    for dz in -rad..=rad {
        for dx in -rad..=rad {
            for dy in 0..=headroom_layers {
                let s = generator.sample_l0_voxel(wx + dx, foot_wy + dy, wz + dz);
                if !is_clear_dry(s) {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use worldgen::{TerrainConfig, TerrainPreset};

    use super::*;

    fn assert_spawn_geometrically_safe(
        generator: &TerrainGenerator,
        result: SafeSpawnResult,
        label: &str,
    ) {
        assert!(
            result.eye_pos.iter().all(|v| v.is_finite())
                && result.feet_pos.iter().all(|v| v.is_finite()),
            "{label}: 非有限出生点坐标: {result:?}"
        );
        assert!(
            (result.eye_pos[1] - (result.feet_pos[1] + CHARACTER_EYE_HEIGHT)).abs() < 1e-6,
            "{label}: eye_pos[1] 与 feet_pos[1] + CHARACTER_EYE_HEIGHT 不一致: {result:?}"
        );

        let x_min_v = ((result.feet_pos[0] - CHARACTER_RADIUS) / VOXEL_SIZE_METERS).floor() as i64;
        let x_max_v = ((result.feet_pos[0] + CHARACTER_RADIUS) / VOXEL_SIZE_METERS).floor() as i64;
        let z_min_v = ((result.feet_pos[2] - CHARACTER_RADIUS) / VOXEL_SIZE_METERS).floor() as i64;
        let z_max_v = ((result.feet_pos[2] + CHARACTER_RADIUS) / VOXEL_SIZE_METERS).floor() as i64;
        let y_min_v = (result.feet_pos[1] / VOXEL_SIZE_METERS).floor() as i64;
        let y_max_v = ((result.feet_pos[1] + CHARACTER_HEIGHT) / VOXEL_SIZE_METERS).floor() as i64;

        for wz in z_min_v..=z_max_v {
            for wy in y_min_v..=y_max_v {
                for wx in x_min_v..=x_max_v {
                    let s = generator.sample_l0_voxel(wx, wy, wz);
                    assert!(
                        !is_solid(s) && s.liquid.0 == 0,
                        "{label}: 角色胶囊包络体素 ({wx}, {wy}, {wz}) 存在固体或液体: {s:?}, result={result:?}"
                    );
                }
            }
        }

        if !result.fallback {
            let center_wx = (result.feet_pos[0] / VOXEL_SIZE_METERS).floor() as i64;
            let center_wz = (result.feet_pos[2] / VOXEL_SIZE_METERS).floor() as i64;
            let support_wy = y_min_v - 1;
            let under_foot = generator.sample_l0_voxel(center_wx, support_wy, center_wz);
            assert!(
                is_solid(under_foot) && under_foot.liquid.0 == 0,
                "{label}: 脚底正下方 ({center_wx}, {support_wy}, {center_wz}) 必须为实心非液体: {under_foot:?}"
            );

            for wz in z_min_v..=z_max_v {
                for wx in x_min_v..=x_max_v {
                    let s_same = generator.sample_l0_voxel(wx, support_wy, wz);
                    let s_below = generator.sample_l0_voxel(wx, support_wy - 1, wz);
                    let supported = (is_solid(s_same) && s_same.liquid.0 == 0)
                        || (s_same.liquid.0 == 0 && is_solid(s_below) && s_below.liquid.0 == 0);
                    assert!(
                        supported,
                        "{label}: 足迹 ({wx}, {wz}) 在 {support_wy}/{0} 缺乏稳固干地支撑",
                        support_wy - 1
                    );
                }
            }
        }
    }

    #[test]
    fn all_six_presets_find_deterministic_safe_non_fallback_spawn_fast() {
        for preset in TerrainPreset::ALL {
            let generator = TerrainGenerator::new(TerrainConfig::with_preset(
                TerrainConfig::default().seed,
                preset,
            ));
            let t0 = Instant::now();
            let first = find_safe_spawn(&generator, SafeSpawnQuery::default());
            let elapsed = t0.elapsed();
            let second = find_safe_spawn(&generator, SafeSpawnQuery::default());

            assert_eq!(
                first.eye_pos.map(f32::to_bits),
                second.eye_pos.map(f32::to_bits),
                "{preset:?}: eye_pos 必须逐位确定性一致"
            );
            assert_eq!(
                first.feet_pos.map(f32::to_bits),
                second.feet_pos.map(f32::to_bits),
                "{preset:?}: feet_pos 必须逐位确定性一致"
            );
            assert_eq!(first.open_sky, second.open_sky);
            assert_eq!(first.fallback, second.fallback);
            assert!(
                !first.fallback,
                "{preset:?}: 默认种子必须在搜索半径内找到非兜底安全出生点，耗时={elapsed:?}, result={first:?}"
            );
            assert_spawn_geometrically_safe(&generator, first, preset.as_str());
        }
    }

    #[test]
    fn spiral_search_escapes_ocean_and_sky_void_origins() {
        // 1. EpicOverworld 多处远海/山地/裂谷测试原点，确保总能沿螺旋逃离深海并安全落地。
        let epic = TerrainGenerator::new(TerrainConfig::with_preset(
            0x1234_5678,
            TerrainPreset::EpicOverworld,
        ));
        for origin in [[0.0_f32, 0.0], [512.0, -512.0], [-1024.0, 768.0]] {
            let res = find_safe_spawn(
                &epic,
                SafeSpawnQuery {
                    origin_xz_m: origin,
                    max_search_radius_m: 512.0,
                },
            );
            assert!(
                !res.fallback,
                "EpicOverworld origin={origin:?} result={res:?}"
            );
            assert_spawn_geometrically_safe(&epic, res, "epic_escape");
        }

        // 2. SkyIslands 即使参考原点落在岛间虚空，也必须沿螺旋找到浮空岛安全地表。
        let sky = TerrainGenerator::new(TerrainConfig::with_preset(
            0xCAFE_BABE,
            TerrainPreset::SkyIslands,
        ));
        for origin in [[8.0_f32, 8.0], [200.0, 200.0], [-300.0, 150.0]] {
            let res = find_safe_spawn(
                &sky,
                SafeSpawnQuery {
                    origin_xz_m: origin,
                    max_search_radius_m: 512.0,
                },
            );
            assert!(!res.fallback, "SkyIslands origin={origin:?} result={res:?}");
            assert_spawn_geometrically_safe(&sky, res, "sky_escape");
        }
    }

    #[test]
    fn enclosed_cavity_fallback_and_extreme_ocean_hover_fallback_are_safe() {
        // 1. 全海世界（海平面远高于无起伏平坦基底）：无陆地可站时必须安全悬停于水面上方且无 NaN。
        let all_ocean = TerrainGenerator::new(TerrainConfig {
            seed: 42,
            preset: TerrainPreset::ClassicHills,
            base_height: -80,
            sea_level: 20,
            relief: 0.0,
            caves: false,
        });
        let ocean_res = find_safe_spawn(
            &all_ocean,
            SafeSpawnQuery {
                origin_xz_m: [8.0, 8.0],
                max_search_radius_m: 32.0,
            },
        );
        assert!(ocean_res.fallback, "全海世界应触发安全兜底: {ocean_res:?}");
        assert!(
            ocean_res.feet_pos[1] > 20.0 * VOXEL_SIZE_METERS,
            "全海兜底必须高于海平面: {ocean_res:?}"
        );
        assert_spawn_geometrically_safe(&all_ocean, ocean_res, "all_ocean");

        // 2. 地下封闭空腔降级：顶面完全处于海平面以下但深层存在干燥洞穴空腔时，
        //    第 1 级露天干地无法命中，第 2 级必须优雅降级返回 open_sky = false, fallback = false。
        let submerged_caves = TerrainGenerator::new(TerrainConfig {
            seed: 77,
            preset: TerrainPreset::ClassicHills,
            base_height: 40,
            sea_level: 60,
            relief: 0.0,
            caves: true,
        });
        let cave_res = find_safe_spawn(
            &submerged_caves,
            SafeSpawnQuery {
                origin_xz_m: [8.0, 8.0],
                max_search_radius_m: 128.0,
            },
        );
        assert!(
            !cave_res.open_sky && !cave_res.fallback,
            "全淹没地表下的干燥洞穴应走第 2 级降级（open_sky=false, fallback=false）: {cave_res:?}"
        );
        assert_spawn_geometrically_safe(&submerged_caves, cave_res, "submerged_caves");

        // 3. CavernLabyrinth 多原点覆盖（含坑洞/地下空腔世界）。
        let cavern = TerrainGenerator::new(TerrainConfig::with_preset(
            0xDEAD_BEEF,
            TerrainPreset::CavernLabyrinth,
        ));
        for origin in [[8.0_f32, 8.0], [96.0, -96.0], [-140.0, 120.0]] {
            let res = find_safe_spawn(
                &cavern,
                SafeSpawnQuery {
                    origin_xz_m: origin,
                    max_search_radius_m: 512.0,
                },
            );
            assert!(
                !res.fallback,
                "CavernLabyrinth origin={origin:?} result={res:?}"
            );
            assert_spawn_geometrically_safe(&cavern, res, "cavern");
        }

        // 4. 非有限输入与极端大有限输入防御：NaN / 负半径 / f32::MAX / 1e20 / 全海极大半径均不溢出、快速返回安全结果。
        let classic = TerrainGenerator::new(TerrainConfig::default());
        let bad_query_res = find_safe_spawn(
            &classic,
            SafeSpawnQuery {
                origin_xz_m: [f32::NAN, f32::INFINITY],
                max_search_radius_m: -10.0,
            },
        );
        assert_spawn_geometrically_safe(&classic, bad_query_res, "nan_query");

        for (label, origin, radius) in [
            ("f32_max_origin", [f32::MAX, -f32::MAX], 128.0_f32),
            ("huge_origin", [1e20_f32, -1e20_f32], 128.0_f32),
            ("f32_max_radius", [8.0_f32, 8.0_f32], f32::MAX),
            ("huge_radius_1e9", [8.0_f32, 8.0_f32], 1e9_f32),
        ] {
            let t0 = Instant::now();
            let res = find_safe_spawn(
                &all_ocean,
                SafeSpawnQuery {
                    origin_xz_m: origin,
                    max_search_radius_m: radius,
                },
            );
            assert!(
                t0.elapsed().as_secs() < 5,
                "{label}: 极端参数下全海最坏搜索必须在有界时间内完成，实得 {:?}",
                t0.elapsed()
            );
            assert!(res.fallback, "{label}: 全海世界应走兜底，实得 {res:?}");
            assert_spawn_geometrically_safe(&all_ocean, res, label);
        }
    }
}
