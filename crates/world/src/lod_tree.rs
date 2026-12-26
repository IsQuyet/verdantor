use std::collections::{HashMap, HashSet};

use mesher::{TransitionFace, TransitionFaceMask, TransitionSpec};
use serde::{Deserialize, Serialize};
use voxel::ChunkCoord;

use crate::{
    collision::{CHUNK_SIZE_METERS, VOXEL_SIZE_METERS},
    lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL},
};

pub const DEFAULT_FOV_Y_RAD: f32 = std::f32::consts::FRAC_PI_4;
pub const DEFAULT_SSE_VIEWPORT_HEIGHT_PX: f32 = 720.0;
pub const DEFAULT_ASPECT_RATIO: f32 = 16.0 / 9.0;
pub const NEAR_OMNI_RADIUS_M: f32 = 48.0;
pub const FRUSTUM_GUARD_ANGLE_RAD: f32 = 15.0_f32.to_radians();
pub const OFFSCREEN_TAU_MULTIPLIER: f32 = 4.0;
pub const MIN_GEOM_ERROR_SCALE: f32 = 0.30;
const MAX_FRUSTUM_HALF_ANGLE_RAD: f32 = 85.0_f32.to_radians();

/// 3D 轴对齐盒 `[min_m, max_m)` 的保守单态/表面分类结果。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegionClass {
    /// 区域内（含构网边带）保证全为均匀空气，绝无表面几何。
    AlwaysAir,
    /// 区域内（含构网边带）保证全为均匀纯水体（非实心岩，含液体活跃语义），绝无实体表面几何。
    AlwaysWater,
    /// 区域内（含构网边带）保证全为均匀实心岩体（无液体），绝无表面几何。
    AlwaysSolid,
    /// 区域内可能包含等值面、材质边界、液体表面、洞穴或玩家编辑。
    MaybeSurface,
}

impl RegionClass {
    #[inline]
    #[must_use]
    pub const fn may_have_surface(self) -> bool {
        matches!(self, Self::MaybeSurface)
    }

    #[inline]
    #[must_use]
    pub const fn is_air(self) -> bool {
        matches!(self, Self::AlwaysAir)
    }

    #[inline]
    #[must_use]
    pub const fn is_water(self) -> bool {
        matches!(self, Self::AlwaysWater)
    }

    #[inline]
    #[must_use]
    pub const fn is_solid(self) -> bool {
        matches!(self, Self::AlwaysSolid)
    }
}

/// 驱动 `LodTree` 3D 对称根范围的每轴可选内容边界（零硬编码海拔带与轴向特权）。
///
/// 每个轴相互独立：
/// - `Some((min_m, max_m))`：将根网格沿该轴严格裁剪到该有限区间与相机视窗的交集，区外零粗根；
/// - `None`：该轴无界，根网格沿该轴随相机视窗滑动。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LodContentBounds {
    pub x: Option<(f32, f32)>,
    pub y: Option<(f32, f32)>,
    pub z: Option<(f32, f32)>,
}

impl LodContentBounds {
    /// 构造三轴全无界内容边界（所有轴均随相机视窗滑动）。
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            x: None,
            y: None,
            z: None,
        }
    }

    /// 构造经典水平无限、垂直有限内容带（`x = None, y = Some((min_y, max_y)), z = None`）。
    #[must_use]
    pub const fn y_band(min_y_m: f32, max_y_m: f32) -> Self {
        Self {
            x: None,
            y: Some((min_y_m, max_y_m)),
            z: None,
        }
    }

    /// 显式按三轴可选有限区间构造内容边界。
    #[must_use]
    pub const fn from_axes(
        x: Option<(f32, f32)>,
        y: Option<(f32, f32)>,
        z: Option<(f32, f32)>,
    ) -> Self {
        Self { x, y, z }
    }

    /// 按轴索引返回对应可选边界（`0 = X, 1 = Y, 2 = Z`）。
    #[inline]
    #[must_use]
    pub const fn axis(self, axis: usize) -> Option<(f32, f32)> {
        match axis {
            0 => self.x,
            1 => self.y,
            2 => self.z,
            _ => None,
        }
    }

    /// 将额外有限半开区间 `[lo, hi)`（如视窗内脏块/编辑包围盒）安全合并到指定有限轴上；
    /// 已无界（`None`）或含非有限端点的轴保持无界（返回 `None`），空/反向/非有限额外区间被忽略。
    #[must_use]
    pub fn merge_axis(self, axis: usize, extra: Option<(f32, f32)>) -> Self {
        let merge = |cur: Option<(f32, f32)>| -> Option<(f32, f32)> {
            let (c0, c1) = cur?;
            if !c0.is_finite() || !c1.is_finite() {
                return None;
            }
            let Some((a, b)) = extra else {
                return Some((c0, c1));
            };
            if !a.is_finite() || !b.is_finite() || b <= a {
                return Some((c0, c1));
            }
            if c1 <= c0 {
                return Some((a, b));
            }
            Some((c0.min(a), c1.max(b)))
        };
        match axis {
            0 => Self {
                x: merge(self.x),
                ..self
            },
            1 => Self {
                y: merge(self.y),
                ..self
            },
            2 => Self {
                z: merge(self.z),
                ..self
            },
            _ => self,
        }
    }

    /// 将 3D 有限半开包围盒 `[min_m, max_m)` 安全并入所有有限轴（无界轴保持 `None`）。
    #[must_use]
    pub fn merge_box(self, min_m: [f32; 3], max_m: [f32; 3]) -> Self {
        self.merge_axis(0, Some((min_m[0], max_m[0])))
            .merge_axis(1, Some((min_m[1], max_m[1])))
            .merge_axis(2, Some((min_m[2], max_m[2])))
    }

    /// 将多个可选有限半开区间 `[lo, hi)` 按相机视图半开窗口 `[w_lo, w_hi)` 过滤后求并集。
    /// 任何 `hi <= lo` 或非有限区间视为空集跳过；落在视窗之外的远方区间不会拉长根栈。
    #[must_use]
    pub fn union_intervals_in_window(
        window: (f32, f32),
        intervals: impl IntoIterator<Item = Option<(f32, f32)>>,
    ) -> Option<(f32, f32)> {
        if !window.0.is_finite() || !window.1.is_finite() || window.1 <= window.0 {
            return None;
        }
        let (w_lo, w_hi) = window;
        let mut acc: Option<(f32, f32)> = None;
        for (lo, hi) in intervals.into_iter().flatten() {
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                continue;
            }
            if hi <= w_lo || lo >= w_hi {
                continue;
            }
            acc = Some(match acc {
                Some((c_lo, c_hi)) => (c_lo.min(lo), c_hi.max(hi)),
                None => (lo, hi),
            });
        }
        acc
    }
}

/// LOD 屏幕空间细分质量档位。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LodQuality {
    Low,
    #[default]
    Medium,
    High,
}

impl LodQuality {
    /// 真实屏幕空间像素细分阈值（超过该值且存在子节点时裂开）。
    #[must_use]
    pub const fn tau_split_px(self) -> f32 {
        match self {
            Self::Low => 5.5,
            Self::Medium => 3.5,
            Self::High => 2.5,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Low => Self::Medium,
            Self::Medium => Self::High,
            Self::High => Self::Low,
        }
    }
}

/// 八叉树节点细分与可见性评估结果。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeEval {
    pub class: RegionClass,
    pub error_scale: f32,
    pub suppress_subdivision: bool,
}

impl NodeEval {
    #[inline]
    #[must_use]
    pub const fn from_class(class: RegionClass) -> Self {
        Self {
            class,
            error_scale: 1.0,
            suppress_subdivision: false,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_error_scale(class: RegionClass, error_scale: f32) -> Self {
        Self {
            class,
            error_scale,
            suppress_subdivision: false,
        }
    }
}

/// 驱动自顶向下八叉树 SSE Cut 的相机视图参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodViewParams {
    pub camera_pos: [f32; 3],
    pub camera_forward: [f32; 3],
    pub camera_up: [f32; 3],
    pub fov_y_rad: f32,
    pub aspect_ratio: f32,
    /// 实际 3D 渲染视口高度（像素）；无主窗口无头路径回退 [`DEFAULT_SSE_VIEWPORT_HEIGHT_PX`]。
    pub viewport_height_px: f32,
    pub max_lod: u8,
    pub quality: LodQuality,
    pub root_radius: i64,
}

impl Default for LodViewParams {
    fn default() -> Self {
        Self {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, 0.0],
            camera_up: [0.0, 1.0, 0.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            aspect_ratio: DEFAULT_ASPECT_RATIO,
            viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            max_lod: MAX_LOD_LEVEL,
            quality: LodQuality::Medium,
            root_radius: 8,
        }
    }
}

impl LodViewParams {
    /// 基于焦点块坐标与显式观察投影参数构造全向（`camera_forward = 0`）视图参数。
    #[must_use]
    pub fn from_focus(
        center: ChunkCoord,
        root_radius: i64,
        fov_y_rad: f32,
        viewport_height_px: f32,
        max_lod: u8,
        quality: LodQuality,
    ) -> Self {
        Self {
            camera_pos: [
                (center.x as f32 + 0.5) * CHUNK_SIZE_METERS,
                (center.y as f32 + 0.5) * CHUNK_SIZE_METERS,
                (center.z as f32 + 0.5) * CHUNK_SIZE_METERS,
            ],
            camera_forward: [0.0, 0.0, 0.0],
            camera_up: [0.0, 1.0, 0.0],
            fov_y_rad,
            aspect_ratio: DEFAULT_ASPECT_RATIO,
            viewport_height_px,
            max_lod: max_lod.min(MAX_LOD_LEVEL),
            quality,
            root_radius: root_radius.max(0),
        }
    }

    #[must_use]
    pub fn focus_chunk(self) -> ChunkCoord {
        ChunkCoord::new(
            (self.camera_pos[0] / CHUNK_SIZE_METERS).floor() as i64,
            (self.camera_pos[1] / CHUNK_SIZE_METERS).floor() as i64,
            (self.camera_pos[2] / CHUNK_SIZE_METERS).floor() as i64,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RootGridBounds {
    min: [i64; 3],
    max: [i64; 3],
    level: u8,
}

impl RootGridBounds {
    #[inline]
    fn contains_coord(self, coord: ChunkCoord) -> bool {
        coord.x >= self.min[0]
            && coord.x <= self.max[0]
            && coord.y >= self.min[1]
            && coord.y <= self.max[1]
            && coord.z >= self.min[2]
            && coord.z <= self.max[2]
    }

    #[inline]
    pub(crate) fn overlaps_lod_with_l0_margin(self, lod: LodCoord, margin_l0: i128) -> bool {
        let root_shift = u32::from(self.level);
        let node_shift = u32::from(lod.level);
        for (axis, node_c) in [lod.coord.x, lod.coord.y, lod.coord.z]
            .into_iter()
            .enumerate()
        {
            let r_lo = (i128::from(self.min[axis]) << root_shift) - margin_l0;
            let r_hi = ((i128::from(self.max[axis]) + 1) << root_shift) - 1 + margin_l0;
            let n_lo = i128::from(node_c) << node_shift;
            let n_hi = ((i128::from(node_c) + 1) << node_shift) - 1;
            if n_lo > r_hi || n_hi < r_lo {
                return false;
            }
        }
        true
    }

    #[inline]
    fn overlaps_from_above(self, lod: LodCoord) -> bool {
        debug_assert!(lod.level > self.level);
        let factor = 1_i64 << (lod.level - self.level);
        let min_x = lod.coord.x * factor;
        let max_x = (lod.coord.x + 1) * factor - 1;
        let min_y = lod.coord.y * factor;
        let max_y = (lod.coord.y + 1) * factor - 1;
        let min_z = lod.coord.z * factor;
        let max_z = (lod.coord.z + 1) * factor - 1;
        self.min[0] <= max_x
            && self.max[0] >= min_x
            && self.min[1] <= max_y
            && self.max[1] >= min_y
            && self.min[2] <= max_z
            && self.max[2] >= min_z
    }
}

#[derive(Default)]
pub(crate) struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z ^ (z >> 27)
    }
}

pub(crate) type FastHashSet<T> = HashSet<T, std::hash::BuildHasherDefault<FastHasher>>;
pub(crate) type FastHashMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<FastHasher>>;

#[derive(Debug, Clone, Copy)]
struct LodFrustum {
    origin: [f32; 3],
    planes: [[f32; 3]; 5],
    plane_count: u8,
    always_inside: bool,
}

impl LodFrustum {
    fn from_view(view: LodViewParams) -> Self {
        if !view.camera_pos.iter().all(|v| v.is_finite()) {
            return Self {
                origin: [0.0; 3],
                planes: [[0.0; 3]; 5],
                plane_count: 0,
                always_inside: true,
            };
        }
        let Some(f) = normalize_finite3(view.camera_forward) else {
            return Self {
                origin: view.camera_pos,
                planes: [[0.0; 3]; 5],
                plane_count: 0,
                always_inside: true,
            };
        };

        let up_cand = normalize_finite3(view.camera_up).unwrap_or([0.0, 1.0, 0.0]);
        let r_raw = cross3(f, up_cand);
        let r = if dot3(r_raw, r_raw) >= 1e-6 {
            normalize3_unchecked(r_raw)
        } else {
            let fallback = if f[1].abs() < 0.9 {
                [0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            normalize3_unchecked(cross3(f, fallback))
        };
        let u = normalize3_unchecked(cross3(r, f));

        let fov_y = if view.fov_y_rad.is_finite() {
            view.fov_y_rad.clamp(0.1, 2.8)
        } else {
            DEFAULT_FOV_Y_RAD
        };
        let aspect = if view.aspect_ratio.is_finite() {
            view.aspect_ratio.clamp(0.25, 8.0)
        } else {
            DEFAULT_ASPECT_RATIO
        };
        let half_y = fov_y * 0.5;
        let half_x = (half_y.tan() * aspect).atan();

        let mut planes = [[0.0; 3]; 5];
        // 第 5 个平面：相机前方半空间平面，严格剔除完全位于相机背后的 AABB，
        // 即使双轴含护边后半角均 >= 85° 也绝不退化为全向。
        planes[0] = f;
        let mut plane_count = 1_u8;

        let guard_half_x = half_x + FRUSTUM_GUARD_ANGLE_RAD;
        if guard_half_x.is_finite() && guard_half_x < MAX_FRUSTUM_HALF_ANGLE_RAD {
            let (sx, cx) = guard_half_x.sin_cos();
            planes[plane_count as usize] = [
                f[0] * sx + r[0] * cx,
                f[1] * sx + r[1] * cx,
                f[2] * sx + r[2] * cx,
            ];
            plane_count += 1;
            planes[plane_count as usize] = [
                f[0] * sx - r[0] * cx,
                f[1] * sx - r[1] * cx,
                f[2] * sx - r[2] * cx,
            ];
            plane_count += 1;
        }

        let guard_half_y = half_y + FRUSTUM_GUARD_ANGLE_RAD;
        if guard_half_y.is_finite() && guard_half_y < MAX_FRUSTUM_HALF_ANGLE_RAD {
            let (sy, cy) = guard_half_y.sin_cos();
            planes[plane_count as usize] = [
                f[0] * sy + u[0] * cy,
                f[1] * sy + u[1] * cy,
                f[2] * sy + u[2] * cy,
            ];
            plane_count += 1;
            planes[plane_count as usize] = [
                f[0] * sy - u[0] * cy,
                f[1] * sy - u[1] * cy,
                f[2] * sy - u[2] * cy,
            ];
            plane_count += 1;
        }

        Self {
            origin: view.camera_pos,
            planes,
            plane_count,
            always_inside: false,
        }
    }

    #[inline]
    fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        if self.always_inside {
            return true;
        }
        for n in &self.planes[..usize::from(self.plane_count)] {
            let px = if n[0] >= 0.0 { max[0] } else { min[0] };
            let py = if n[1] >= 0.0 { max[1] } else { min[1] };
            let pz = if n[2] >= 0.0 { max[2] } else { min[2] };
            let dot = n[0] * (px - self.origin[0])
                + n[1] * (py - self.origin[1])
                + n[2] * (pz - self.origin[2]);
            if dot < 0.0 {
                return false;
            }
        }
        true
    }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize_finite3(v: [f32; 3]) -> Option<[f32; 3]> {
    if !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    let len_sq = dot3(v, v);
    if len_sq < 1e-8 {
        return None;
    }
    let inv = len_sq.sqrt().recip();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[inline]
fn normalize3_unchecked(v: [f32; 3]) -> [f32; 3] {
    let inv = dot3(v, v).sqrt().recip();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

struct EvalContext<F> {
    camera_pos: [f32; 3],
    focal_px: f32,
    tau_split: f32,
    frustum: LodFrustum,
    evaluate: F,
}

/// `LodTree::update` 产出的精确增量叶子变化集。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LodCutDiff {
    pub added: Vec<LodCoord>,
    pub removed: Vec<LodCoord>,
}

impl LodCutDiff {
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty()
    }
}

/// 自顶向下八叉树屏幕空间误差（SSE）规范 Render Cut 选择器。
///
/// 维护严格完备空间划分的叶子集合 `desired`（零重叠、零空洞）。
/// 采用无滞回规范切分（同一视角永远对应唯一最小网格集合，消除逛图 `+40%` 膨胀），
/// 边界踱步防抖交由下游固定预算 LRU 驻留缓存（CPU `MeshLruCache` + 客户端 GPU 缓存）承接。
#[derive(Default)]
struct DiffAccumulator {
    added: FastHashSet<LodCoord>,
    removed: FastHashSet<LodCoord>,
}

impl DiffAccumulator {
    #[inline]
    fn record_added(&mut self, node: LodCoord) {
        if !self.removed.remove(&node) {
            self.added.insert(node);
        }
    }

    #[inline]
    fn record_removed(&mut self, node: LodCoord) {
        if !self.added.remove(&node) {
            self.removed.insert(node);
        }
    }

    fn finish_into(
        &mut self,
        added_scratch: &mut FastHashSet<LodCoord>,
        removed_scratch: &mut FastHashSet<LodCoord>,
    ) -> LodCutDiff {
        let diff = LodCutDiff {
            added: self.added.drain().collect(),
            removed: self.removed.drain().collect(),
        };
        *added_scratch = std::mem::take(&mut self.added);
        *removed_scratch = std::mem::take(&mut self.removed);
        diff
    }
}

#[derive(Default)]
pub struct LodTree {
    desired: HashSet<LodCoord>,
    desired_l0: HashSet<ChunkCoord>,
    /// 按 LOD 层级分桶存储已裂开内部节点，使 2:1 平衡协调零全表扫描、零临时分配。
    split_nodes: [FastHashSet<ChunkCoord>; LOD_LEVEL_COUNT],
    balance_forced: FastHashSet<LodCoord>,
    cascade_down: Vec<LodCoord>,
    cascade_up: Vec<LodCoord>,
    collapse_scratch: Vec<LodCoord>,
    diff_added_scratch: FastHashSet<LodCoord>,
    diff_removed_scratch: FastHashSet<LodCoord>,
    roots: Option<RootGridBounds>,
}

impl LodTree {
    /// 基于 3D 每轴可选内容边界与纯 3D 盒子评估器增量更新规范 Render Cut（真实视口 SSE + 视锥外粗壳 + 内容误差缩放/可见性抑制入口），
    /// 支持任意轴有限裁剪与任意方向空气/实体夹层裁剪，并返回精确增量变化集。
    pub fn update(
        &mut self,
        view: LodViewParams,
        content: LodContentBounds,
        evaluate: impl FnMut(LodCoord, [f32; 3], [f32; 3]) -> NodeEval,
    ) -> LodCutDiff {
        let max_lod = view.max_lod.min(MAX_LOD_LEVEL);

        let bounds = compute_root_bounds(view, max_lod, content);
        let prev_roots = self.roots;
        self.roots = bounds;

        let Some(bounds) = bounds else {
            let mut diff = LodCutDiff::default();
            diff.removed.extend(self.desired.drain());
            self.desired_l0.clear();
            self.clear_split_nodes();
            self.balance_forced.clear();
            return diff;
        };

        if max_lod == 0 {
            return self.update_l0_only(prev_roots, bounds);
        }

        let fov_y = if view.fov_y_rad.is_finite() {
            view.fov_y_rad.clamp(0.1, 2.8)
        } else {
            DEFAULT_FOV_Y_RAD
        };
        let half_fov_y = fov_y * 0.5;
        let tan_half_y = half_fov_y.tan().max(1e-4);
        let vp_h = if view.viewport_height_px.is_finite() {
            view.viewport_height_px.max(1.0)
        } else {
            DEFAULT_SSE_VIEWPORT_HEIGHT_PX
        };
        let focal_px = vp_h / (2.0 * tan_half_y);
        let frustum = LodFrustum::from_view(view);
        let mut ctx = EvalContext {
            camera_pos: view.camera_pos,
            focal_px,
            tau_split: view.quality.tau_split_px(),
            frustum,
            evaluate,
        };

        let mut prev_balance = std::mem::take(&mut self.balance_forced);
        match prev_roots {
            Some(prev) if prev.level == max_lod => {
                let mut diff_acc = DiffAccumulator {
                    added: std::mem::take(&mut self.diff_added_scratch),
                    removed: std::mem::take(&mut self.diff_removed_scratch),
                };
                diff_acc.added.clear();
                diff_acc.removed.clear();
                if prev != bounds {
                    for rz in prev.min[2]..=prev.max[2] {
                        for ry in prev.min[1]..=prev.max[1] {
                            for rx in prev.min[0]..=prev.max[0] {
                                let c = ChunkCoord::new(rx, ry, rz);
                                if !bounds.contains_coord(c) {
                                    self.remove_existing_subtree(
                                        LodCoord::new(max_lod, c),
                                        &mut prev_balance,
                                        &mut diff_acc,
                                    );
                                }
                            }
                        }
                    }
                }
                for rz in bounds.min[2]..=bounds.max[2] {
                    for ry in bounds.min[1]..=bounds.max[1] {
                        for rx in bounds.min[0]..=bounds.max[0] {
                            let c = ChunkCoord::new(rx, ry, rz);
                            let root = LodCoord::new(max_lod, c);
                            if prev.contains_coord(c) {
                                self.update_existing_node(
                                    root,
                                    &mut ctx,
                                    &mut prev_balance,
                                    &mut diff_acc,
                                );
                            } else {
                                self.insert_fresh_node(root, &mut ctx, Some(&mut diff_acc));
                            }
                        }
                    }
                }
                self.reconcile_2_to_1_balance(
                    max_lod,
                    &mut ctx,
                    &mut prev_balance,
                    Some(&mut diff_acc),
                );
                diff_acc.finish_into(&mut self.diff_added_scratch, &mut self.diff_removed_scratch)
            }
            _ => {
                prev_balance.clear();
                let mut prev_desired = std::mem::take(&mut self.desired);
                self.desired_l0.clear();
                self.clear_split_nodes();
                for rz in bounds.min[2]..=bounds.max[2] {
                    for ry in bounds.min[1]..=bounds.max[1] {
                        for rx in bounds.min[0]..=bounds.max[0] {
                            self.insert_fresh_node(
                                LodCoord::new(max_lod, ChunkCoord::new(rx, ry, rz)),
                                &mut ctx,
                                None,
                            );
                        }
                    }
                }
                self.reconcile_2_to_1_balance(max_lod, &mut ctx, &mut prev_balance, None);
                let mut diff = LodCutDiff::default();
                for &lod in &self.desired {
                    if !prev_desired.remove(&lod) {
                        diff.added.push(lod);
                    }
                }
                diff.removed.extend(prev_desired.drain());
                diff
            }
        }
    }

    #[inline]
    fn clear_split_nodes(&mut self) {
        for bucket in &mut self.split_nodes {
            bucket.clear();
        }
    }

    fn update_l0_only(
        &mut self,
        prev_roots: Option<RootGridBounds>,
        bounds: RootGridBounds,
    ) -> LodCutDiff {
        self.clear_split_nodes();
        self.balance_forced.clear();
        let mut diff = LodCutDiff::default();
        if let Some(prev) = prev_roots
            && prev.level == 0
        {
            if prev == bounds {
                return diff;
            }
            for rz in prev.min[2]..=prev.max[2] {
                for ry in prev.min[1]..=prev.max[1] {
                    for rx in prev.min[0]..=prev.max[0] {
                        let c = ChunkCoord::new(rx, ry, rz);
                        if !bounds.contains_coord(c) {
                            let lod = LodCoord::l0(c);
                            if self.desired.remove(&lod) {
                                self.desired_l0.remove(&c);
                                diff.removed.push(lod);
                            }
                        }
                    }
                }
            }
            for rz in bounds.min[2]..=bounds.max[2] {
                for ry in bounds.min[1]..=bounds.max[1] {
                    for rx in bounds.min[0]..=bounds.max[0] {
                        let c = ChunkCoord::new(rx, ry, rz);
                        if !prev.contains_coord(c) {
                            let lod = LodCoord::l0(c);
                            if self.desired.insert(lod) {
                                self.desired_l0.insert(c);
                                diff.added.push(lod);
                            }
                        }
                    }
                }
            }
            return diff;
        }

        let mut prev_desired = std::mem::take(&mut self.desired);
        self.desired_l0.clear();
        for rz in bounds.min[2]..=bounds.max[2] {
            for ry in bounds.min[1]..=bounds.max[1] {
                for rx in bounds.min[0]..=bounds.max[0] {
                    let c = ChunkCoord::new(rx, ry, rz);
                    let lod = LodCoord::l0(c);
                    self.desired.insert(lod);
                    self.desired_l0.insert(c);
                    if !prev_desired.remove(&lod) {
                        diff.added.push(lod);
                    }
                }
            }
        }
        diff.removed.extend(prev_desired.drain());
        diff
    }

    fn update_existing_node<F: FnMut(LodCoord, [f32; 3], [f32; 3]) -> NodeEval>(
        &mut self,
        node: LodCoord,
        ctx: &mut EvalContext<F>,
        prev_balance: &mut FastHashSet<LodCoord>,
        diff: &mut DiffAccumulator,
    ) {
        if node.level == 0 {
            return;
        }
        let level_idx = node.level as usize;
        let was_split = self.split_nodes[level_idx].contains(&node.coord);
        let should_split = node_should_split(node, ctx);
        match (was_split, should_split) {
            (false, false) => {}
            (true, true) => {
                prev_balance.remove(&node);
                for child in node.children() {
                    self.update_existing_node(child, ctx, prev_balance, diff);
                }
            }
            (false, true) => {
                if self.desired.remove(&node) {
                    diff.record_removed(node);
                }
                self.split_nodes[level_idx].insert(node.coord);
                for child in node.children() {
                    self.insert_fresh_node(child, ctx, Some(diff));
                }
            }
            (true, false) => {
                let single_level_balance = !prev_balance.is_empty()
                    && prev_balance.contains(&node)
                    && !is_clean_uniform(node, ctx)
                    && !node
                        .children()
                        .iter()
                        .any(|c| self.split_nodes[c.level as usize].contains(&c.coord));
                if single_level_balance {
                    // 单层 2:1 强拆节点留待 reconcile_2_to_1_balance 裁定；
                    // 严禁对未主动细分的子节点运行自顶向下 SSE 细分，守住冷启动等价与 2:1 水密。
                } else {
                    prev_balance.remove(&node);
                    self.split_nodes[level_idx].remove(&node.coord);
                    for child in node.children() {
                        self.remove_existing_subtree(child, prev_balance, diff);
                    }
                    if self.desired.insert(node) {
                        diff.record_added(node);
                    }
                }
            }
        }
    }

    fn reconcile_2_to_1_balance<F: FnMut(LodCoord, [f32; 3], [f32; 3]) -> NodeEval>(
        &mut self,
        max_lod: u8,
        ctx: &mut EvalContext<F>,
        prev_balance: &mut FastHashSet<LodCoord>,
        mut diff: Option<&mut DiffAccumulator>,
    ) {
        let mut cascade_down = std::mem::take(&mut self.cascade_down);
        let mut cascade_up = std::mem::take(&mut self.cascade_up);
        cascade_down.clear();
        cascade_up.clear();

        for level in 2..=max_lod {
            let level_idx = level as usize;
            let (lo, hi) = self.split_nodes.split_at_mut(level_idx);
            let split_children = &lo[level_idx - 1];
            let cur_level_splits = &mut hi[0];
            for &m_coord in split_children {
                let m = LodCoord::new(level - 1, m_coord);
                // 尚未确认仍受平衡约束的上一帧节点不主动触发邻居，避免失衡消退时互相保活。
                if !prev_balance.is_empty() && prev_balance.contains(&m) {
                    continue;
                }
                for nb_c in external_face_neighbors(m).into_iter().flatten() {
                    let nb = LodCoord::new(level, nb_c);
                    if self.desired.contains(&nb) {
                        if !is_clean_uniform(nb, ctx) {
                            self.desired.remove(&nb);
                            cur_level_splits.insert(nb_c);
                            self.balance_forced.insert(nb);
                            prev_balance.remove(&nb);
                            if let Some(d) = diff.as_deref_mut() {
                                d.record_removed(nb);
                            }
                            for child in nb.children() {
                                self.desired.insert(child);
                                if let Some(d) = diff.as_deref_mut() {
                                    d.record_added(child);
                                }
                            }
                            if level >= 3 {
                                cascade_down.push(nb);
                            }
                            if level < max_lod {
                                let mut anc = nb.parent();
                                loop {
                                    if !prev_balance.is_empty() && prev_balance.remove(&anc) {
                                        self.balance_forced.insert(anc);
                                        if anc.level < max_lod {
                                            cascade_up.push(anc);
                                            anc = anc.parent();
                                            continue;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    } else if !prev_balance.is_empty()
                        && prev_balance.contains(&nb)
                        && !is_clean_uniform(nb, ctx)
                    {
                        prev_balance.remove(&nb);
                        self.balance_forced.insert(nb);
                    }
                }
            }
        }

        // 粗节点拆分出的新子节点可能贴邻已拆分的更细节点（如 L4->L3->L2->L1），
        // 且子级新拆分又可能跨角触发相邻粗节点，沿前沿双向收敛至严格 2:1 平衡不动点。
        while !cascade_down.is_empty() || !cascade_up.is_empty() {
            while let Some(parent) = cascade_down.pop() {
                debug_assert!(parent.level >= 3);
                for child in parent.children() {
                    if !self.desired.contains(&child) {
                        continue;
                    }
                    if self.child_needs_balance_split(child, prev_balance)
                        && !is_clean_uniform(child, ctx)
                    {
                        self.split_node_for_balance(child, prev_balance, diff.as_deref_mut());
                        if !prev_balance.is_empty()
                            && prev_balance.contains(&parent)
                            && !is_clean_uniform(parent, ctx)
                        {
                            prev_balance.remove(&parent);
                            self.balance_forced.insert(parent);
                            if parent.level < max_lod {
                                cascade_up.push(parent);
                            }
                        }
                        if child.level < max_lod {
                            cascade_up.push(child);
                        }
                        if child.level >= 3 {
                            cascade_down.push(child);
                        }
                    }
                }
            }
            while let Some(m) = cascade_up.pop() {
                if m.level >= max_lod {
                    continue;
                }
                let next_level = m.level + 1;
                for nb_c in external_face_neighbors(m).into_iter().flatten() {
                    let nb = LodCoord::new(next_level, nb_c);
                    if self.desired.contains(&nb) {
                        if !is_clean_uniform(nb, ctx) {
                            self.split_node_for_balance(nb, prev_balance, diff.as_deref_mut());
                            if next_level < max_lod {
                                cascade_up.push(nb);
                            }
                            if next_level >= 3 {
                                cascade_down.push(nb);
                            }
                            if next_level < max_lod {
                                let mut anc = nb.parent();
                                loop {
                                    if !prev_balance.is_empty() && prev_balance.remove(&anc) {
                                        self.balance_forced.insert(anc);
                                        if anc.level < max_lod {
                                            cascade_up.push(anc);
                                            anc = anc.parent();
                                            continue;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    } else if !prev_balance.is_empty()
                        && prev_balance.contains(&nb)
                        && !is_clean_uniform(nb, ctx)
                    {
                        prev_balance.remove(&nb);
                        self.balance_forced.insert(nb);
                        if next_level < max_lod {
                            cascade_up.push(nb);
                        }
                    }
                }
            }
        }

        self.cascade_down = cascade_down;
        self.cascade_up = cascade_up;

        if !prev_balance.is_empty() {
            let mut to_collapse = std::mem::take(&mut self.collapse_scratch);
            to_collapse.clear();
            to_collapse.extend(prev_balance.drain());
            // 必须由细到粗折叠：先收起不再受约束的子节点，外层父节点才能观察到无子级拆分并同步收起。
            to_collapse.sort_unstable_by_key(|n| n.level);
            for &node in &to_collapse {
                if node
                    .children()
                    .iter()
                    .any(|c| self.split_nodes[c.level as usize].contains(&c.coord))
                {
                    self.balance_forced.insert(node);
                    continue;
                }
                if self.split_nodes[node.level as usize].remove(&node.coord) {
                    for child in node.children() {
                        if self.desired.remove(&child)
                            && let Some(d) = diff.as_deref_mut()
                        {
                            d.record_removed(child);
                        }
                    }
                    if self.desired.insert(node)
                        && let Some(d) = diff.as_deref_mut()
                    {
                        d.record_added(node);
                    }
                }
            }
            to_collapse.clear();
            self.collapse_scratch = to_collapse;
        }
    }

    fn split_node_for_balance(
        &mut self,
        node: LodCoord,
        prev_balance: &mut FastHashSet<LodCoord>,
        mut diff: Option<&mut DiffAccumulator>,
    ) {
        self.desired.remove(&node);
        self.split_nodes[node.level as usize].insert(node.coord);
        self.balance_forced.insert(node);
        prev_balance.remove(&node);
        if let Some(d) = diff.as_deref_mut() {
            d.record_removed(node);
        }
        for child in node.children() {
            self.desired.insert(child);
            if let Some(d) = diff.as_deref_mut() {
                d.record_added(child);
            }
        }
    }

    fn child_needs_balance_split(
        &self,
        node: LodCoord,
        prev_balance: &FastHashSet<LodCoord>,
    ) -> bool {
        debug_assert!(node.level >= 2);
        let level_idx = node.level as usize;
        let same_level_splits = &self.split_nodes[level_idx];
        let child_level_splits = &self.split_nodes[level_idx - 1];
        for &(_, dir) in &TRANSITION_FACE_DIRS {
            let Some(nb_c) = node.coord.offset(dir[0], dir[1], dir[2]) else {
                continue;
            };
            if !same_level_splits.contains(&nb_c) {
                continue;
            }
            let nb = LodCoord::new(node.level, nb_c);
            for grandchild in nb.children() {
                let touches_node = (dir[0] == 0
                    || (grandchild.coord.x & 1) == i64::from(dir[0] < 0))
                    && (dir[1] == 0 || (grandchild.coord.y & 1) == i64::from(dir[1] < 0))
                    && (dir[2] == 0 || (grandchild.coord.z & 1) == i64::from(dir[2] < 0));
                if touches_node
                    && child_level_splits.contains(&grandchild.coord)
                    && (prev_balance.is_empty() || !prev_balance.contains(&grandchild))
                {
                    return true;
                }
            }
        }
        false
    }

    fn insert_fresh_node<F: FnMut(LodCoord, [f32; 3], [f32; 3]) -> NodeEval>(
        &mut self,
        node: LodCoord,
        ctx: &mut EvalContext<F>,
        mut diff: Option<&mut DiffAccumulator>,
    ) {
        if node.level == 0 {
            self.desired.insert(node);
            self.desired_l0.insert(node.coord);
            if let Some(out) = diff.as_deref_mut() {
                out.record_added(node);
            }
            return;
        }
        if node_should_split(node, ctx) {
            self.split_nodes[node.level as usize].insert(node.coord);
            for child in node.children() {
                self.insert_fresh_node(child, ctx, diff.as_deref_mut());
            }
        } else {
            self.desired.insert(node);
            if let Some(out) = diff {
                out.record_added(node);
            }
        }
    }

    fn remove_existing_subtree(
        &mut self,
        node: LodCoord,
        prev_balance: &mut FastHashSet<LodCoord>,
        diff: &mut DiffAccumulator,
    ) {
        self.balance_forced.remove(&node);
        prev_balance.remove(&node);
        if node.level > 0 && self.split_nodes[node.level as usize].remove(&node.coord) {
            for child in node.children() {
                self.remove_existing_subtree(child, prev_balance, diff);
            }
        } else if self.desired.remove(&node) {
            if node.level == 0 {
                self.desired_l0.remove(&node.coord);
            }
            diff.record_removed(node);
        }
    }

    pub fn clear(&mut self) {
        self.desired.clear();
        self.desired_l0.clear();
        self.clear_split_nodes();
        self.balance_forced.clear();
        self.cascade_down.clear();
        self.cascade_up.clear();
        self.collapse_scratch.clear();
        self.diff_added_scratch.clear();
        self.diff_removed_scratch.clear();
        self.roots = None;
    }

    /// 计算粗块（`level > 0`）在当前 2:1 平衡切面下邻接更细（`level - 1`）子块的标准 [`TransitionSpec`]。
    #[must_use]
    pub fn transition_spec(&self, lod: LodCoord) -> TransitionSpec {
        if lod.level == 0 || !self.desired.contains(&lod) {
            return TransitionSpec::NONE;
        }
        let faces = self.transition_faces_for(lod);
        if faces == 0 {
            return TransitionSpec::NONE;
        }
        let mut neighbor_faces = [0_u8; 6];
        for (face, dir) in TRANSITION_FACE_DIRS {
            if let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2]) {
                let nb_lod = LodCoord::new(lod.level, nb_c);
                if self.desired.contains(&nb_lod) {
                    neighbor_faces[face.index()] = self.transition_faces_for(nb_lod) & faces;
                }
            }
        }
        TransitionSpec::with_neighbors(faces, neighbor_faces)
    }

    #[inline]
    fn transition_faces_for(&self, lod: LodCoord) -> TransitionFaceMask {
        let level_splits = &self.split_nodes[lod.level as usize];
        let mut faces = 0_u8;
        for (face, dir) in TRANSITION_FACE_DIRS {
            if let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2])
                && level_splits.contains(&nb_c)
            {
                faces |= face.bit();
            }
        }
        faces
    }

    #[inline]
    #[must_use]
    pub fn is_desired(&self, lod: LodCoord) -> bool {
        self.desired.contains(&lod)
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_split(&self, lod: LodCoord) -> bool {
        self.split_nodes
            .get(lod.level as usize)
            .is_some_and(|bucket| bucket.contains(&lod.coord))
    }

    #[inline]
    #[must_use]
    pub(crate) fn root_bounds(&self) -> Option<RootGridBounds> {
        self.roots
    }

    #[inline]
    #[must_use]
    pub fn contains_l0(&self, coord: ChunkCoord) -> bool {
        self.desired_l0.contains(&coord)
    }

    #[inline]
    #[must_use]
    pub fn desired(&self) -> &HashSet<LodCoord> {
        &self.desired
    }

    #[inline]
    #[must_use]
    pub fn desired_l0(&self) -> &HashSet<ChunkCoord> {
        &self.desired_l0
    }

    #[inline]
    #[must_use]
    pub fn find_desired_ancestor(&self, lod: LodCoord, max_lod: u8) -> Option<LodCoord> {
        let mut cur = lod;
        while cur.level < max_lod {
            cur = cur.parent();
            if self.desired.contains(&cur) {
                return Some(cur);
            }
        }
        None
    }

    /// 判断比当前任意目标叶子或同级分支更粗的 `lod` 是否与当前期望空间有交集。
    #[inline]
    #[must_use]
    pub fn overlaps_desired_space(&self, lod: LodCoord) -> bool {
        let Some(roots) = self.roots else {
            return false;
        };
        if lod.level <= roots.level {
            self.desired.contains(&lod) || self.split_nodes[lod.level as usize].contains(&lod.coord)
        } else {
            roots.overlaps_from_above(lod)
        }
    }

    /// 返回当前活跃根网格的总根节点数（用于观测高空/深地垂直根栈是否膨胀）。
    #[must_use]
    pub fn root_count(&self) -> usize {
        let Some(roots) = self.roots else {
            return 0;
        };
        let sx = (roots.max[0] - roots.min[0] + 1).max(0) as usize;
        let sy = (roots.max[1] - roots.min[1] + 1).max(0) as usize;
        let sz = (roots.max[2] - roots.min[2] + 1).max(0) as usize;
        sx * sy * sz
    }

    /// 返回当前根网格沿指定轴（`0 = X, 1 = Y, 2 = Z`）的根坐标闭区间 `(min_r, max_r)`。
    #[must_use]
    pub fn root_axis_span(&self, axis: usize) -> Option<(i64, i64)> {
        let roots = self.roots?;
        let min = *roots.min.get(axis)?;
        let max = *roots.max.get(axis)?;
        Some((min, max))
    }

    /// 返回当前根网格的垂直根坐标闭区间 `(min_ry, max_ry)`。
    #[must_use]
    pub fn root_y_span(&self) -> Option<(i64, i64)> {
        self.root_axis_span(1)
    }
}

pub(crate) const TRANSITION_FACE_DIRS: [(TransitionFace, [i64; 3]); 6] = [
    (TransitionFace::NegX, [-1, 0, 0]),
    (TransitionFace::PosX, [1, 0, 0]),
    (TransitionFace::NegY, [0, -1, 0]),
    (TransitionFace::PosY, [0, 1, 0]),
    (TransitionFace::NegZ, [0, 0, -1]),
    (TransitionFace::PosZ, [0, 0, 1]),
];

#[inline]
fn external_face_neighbors(node: LodCoord) -> [Option<ChunkCoord>; 3] {
    let p = node.parent();
    let dx = if (node.coord.x & 1) == 0 { -1 } else { 1 };
    let dy = if (node.coord.y & 1) == 0 { -1 } else { 1 };
    let dz = if (node.coord.z & 1) == 0 { -1 } else { 1 };
    [
        p.coord.offset(dx, 0, 0),
        p.coord.offset(0, dy, 0),
        p.coord.offset(0, 0, dz),
    ]
}

#[inline]
fn node_bounds_m(node: LodCoord) -> ([f32; 3], [f32; 3]) {
    let size = node.size_meters();
    let min = [
        node.coord.x as f32 * size,
        node.coord.y as f32 * size,
        node.coord.z as f32 * size,
    ];
    (min, [min[0] + size, min[1] + size, min[2] + size])
}

#[inline]
fn is_clean_uniform<F: FnMut(LodCoord, [f32; 3], [f32; 3]) -> NodeEval>(
    node: LodCoord,
    ctx: &mut EvalContext<F>,
) -> bool {
    let (min, max) = node_bounds_m(node);
    !(ctx.evaluate)(node, min, max).class.may_have_surface()
}

#[inline]
fn node_should_split<F: FnMut(LodCoord, [f32; 3], [f32; 3]) -> NodeEval>(
    node: LodCoord,
    ctx: &mut EvalContext<F>,
) -> bool {
    let (min, max) = node_bounds_m(node);
    let d_min = distance_point_to_aabb(ctx.camera_pos, min, max).max(0.5);
    let in_view = d_min <= NEAR_OMNI_RADIUS_M || ctx.frustum.intersects_aabb(min, max);
    let eff_tau = if in_view {
        ctx.tau_split
    } else {
        ctx.tau_split * OFFSCREEN_TAU_MULTIPLIER
    };
    let step_m = VOXEL_SIZE_METERS * (1_u32 << node.level) as f32;
    let base_sse_px = (step_m * ctx.focal_px) / d_min;
    if base_sse_px <= eff_tau {
        return false;
    }
    let eval = (ctx.evaluate)(node, min, max);
    if !eval.class.may_have_surface() || eval.suppress_subdivision {
        return false;
    }
    let scale = if eval.error_scale.is_finite() {
        eval.error_scale.clamp(MIN_GEOM_ERROR_SCALE, 1.0)
    } else {
        1.0
    };
    (base_sse_px * scale) > eff_tau
}

fn compute_root_bounds(
    view: LodViewParams,
    max_lod: u8,
    content: LodContentBounds,
) -> Option<RootGridBounds> {
    let root_size_m = CHUNK_SIZE_METERS * (1_u32 << max_lod) as f32;
    let r = view.root_radius.max(0);
    let mut min = [0_i64; 3];
    let mut max = [0_i64; 3];
    for axis in 0..3 {
        let rc = (view.camera_pos[axis] / root_size_m).floor() as i64;
        let view_min = rc.saturating_sub(r);
        let view_max = rc.saturating_add(r);
        let (ax_min, ax_max) = match content.axis(axis) {
            Some((lo, hi)) if lo.is_finite() && hi.is_finite() => {
                if hi <= lo {
                    return None;
                }
                let b_min = (lo / root_size_m).floor() as i64;
                let b_max = ((hi / root_size_m).ceil() as i64)
                    .saturating_sub(1)
                    .max(b_min);
                let lo_r = b_min.max(view_min);
                let hi_r = b_max.min(view_max);
                if lo_r > hi_r {
                    return None;
                }
                (lo_r, hi_r)
            }
            _ => (view_min, view_max),
        };
        min[axis] = ax_min;
        max[axis] = ax_max;
    }
    Some(RootGridBounds {
        min,
        max,
        level: max_lod,
    })
}

#[inline]
fn distance_point_to_aabb(p: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
    let dx = (min[0] - p[0]).max(0.0).max(p[0] - max[0]);
    let dy = (min[1] - p[1]).max(0.0).max(p[1] - max[1]);
    let dz = (min[2] - p[2]).max(0.0).max(p[2] - max[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[cfg(test)]
mod tests;
