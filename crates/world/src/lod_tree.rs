use std::collections::HashSet;

use mesher::{TransitionFace, TransitionFaceMask, TransitionSpec};
use serde::{Deserialize, Serialize};
use voxel::ChunkCoord;

use crate::{
    collision::{CHUNK_SIZE_METERS, VOXEL_SIZE_METERS},
    lod::{LodCoord, MAX_LOD_LEVEL},
};

pub const DEFAULT_FOV_Y_RAD: f32 = std::f32::consts::FRAC_PI_4;
pub const DEFAULT_SSE_VIEWPORT_HEIGHT_PX: f32 = 720.0;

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
    /// 像素细分阈值（超过该值且存在子节点时裂开）。
    /// 按客户端默认 `45°` 垂直视场角、360° 旋转不变 SSE 标定，`Medium` 在 720p 下约等价 `124m/248m/497m/993m` 各向同性细化半径。
    #[must_use]
    pub const fn tau_split_px(self) -> f32 {
        match self {
            Self::Low => 10.0,
            Self::Medium => 7.0,
            Self::High => 4.5,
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

/// 驱动自顶向下八叉树 SSE Cut 的相机视图参数。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LodViewParams {
    pub camera_pos: [f32; 3],
    pub camera_forward: [f32; 3],
    pub fov_y_rad: f32,
    /// 归一化 SSE 参考视口高度（像素）。
    /// 客户端固定传入 `720.0`（而非实时窗口像素高度），确保世界空间 LOD 切分半径、
    /// 活跃区块数量与 GPU 几何显存在 720p / 1080p / 2K / 4K 及窗口缩放、无边框全屏切换间保持不变。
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
            fov_y_rad: DEFAULT_FOV_Y_RAD,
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
            fov_y_rad,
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
struct RootGridBounds {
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
struct FastHasher(u64);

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

type FastHashSet<T> = HashSet<T, std::hash::BuildHasherDefault<FastHasher>>;

struct EvalContext<F> {
    camera_pos: [f32; 3],
    focal_px: f32,
    tau_split: f32,
    classify: F,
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
pub struct LodTree {
    desired: HashSet<LodCoord>,
    desired_l0: HashSet<ChunkCoord>,
    split_nodes: FastHashSet<LodCoord>,
    balance_forced: FastHashSet<LodCoord>,
    roots: Option<RootGridBounds>,
}

impl LodTree {
    /// 基于 3D 每轴可选内容边界与纯 3D 盒子保守分类器增量更新 360° 旋转不变规范 Render Cut，
    /// 支持任意轴有限裁剪与任意方向空气/实体夹层裁剪，并返回精确增量变化集。
    pub fn update(
        &mut self,
        view: LodViewParams,
        content: LodContentBounds,
        classify: impl Fn(LodCoord, [f32; 3], [f32; 3]) -> RegionClass,
    ) -> LodCutDiff {
        let max_lod = view.max_lod.min(MAX_LOD_LEVEL);

        let bounds = compute_root_bounds(view, max_lod, content);
        let prev_roots = self.roots;
        self.roots = bounds;

        let Some(bounds) = bounds else {
            let mut diff = LodCutDiff::default();
            diff.removed.extend(self.desired.drain());
            self.desired_l0.clear();
            self.split_nodes.clear();
            self.balance_forced.clear();
            return diff;
        };

        if max_lod == 0 {
            return self.update_l0_only(prev_roots, bounds);
        }

        let half_fov_y = view.fov_y_rad.clamp(0.1, 2.8) * 0.5;
        let tan_half_y = half_fov_y.tan().max(1e-4);
        let focal_px = view.viewport_height_px.max(1.0) / (2.0 * tan_half_y);
        let ctx = EvalContext {
            camera_pos: view.camera_pos,
            focal_px,
            tau_split: view.quality.tau_split_px(),
            classify,
        };

        let mut diff = LodCutDiff::default();
        let mut prev_balance = std::mem::take(&mut self.balance_forced);
        let emit_diff;
        match prev_roots {
            Some(prev) if prev.level == max_lod => {
                emit_diff = true;
                if prev != bounds {
                    for rz in prev.min[2]..=prev.max[2] {
                        for ry in prev.min[1]..=prev.max[1] {
                            for rx in prev.min[0]..=prev.max[0] {
                                let c = ChunkCoord::new(rx, ry, rz);
                                if !bounds.contains_coord(c) {
                                    self.remove_existing_subtree(
                                        LodCoord::new(max_lod, c),
                                        &mut diff.removed,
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
                                self.update_existing_node(root, &ctx, &prev_balance, &mut diff);
                            } else {
                                self.insert_fresh_node(root, &ctx, Some(&mut diff.added));
                            }
                        }
                    }
                }
                self.reconcile_2_to_1_balance(max_lod, &ctx, &mut prev_balance, &mut diff, true);
            }
            _ => {
                emit_diff = false;
                prev_balance.clear();
                let mut prev_desired = std::mem::take(&mut self.desired);
                self.desired_l0.clear();
                self.split_nodes.clear();
                for rz in bounds.min[2]..=bounds.max[2] {
                    for ry in bounds.min[1]..=bounds.max[1] {
                        for rx in bounds.min[0]..=bounds.max[0] {
                            self.insert_fresh_node(
                                LodCoord::new(max_lod, ChunkCoord::new(rx, ry, rz)),
                                &ctx,
                                None,
                            );
                        }
                    }
                }
                self.reconcile_2_to_1_balance(max_lod, &ctx, &mut prev_balance, &mut diff, false);
                for &lod in &self.desired {
                    if !prev_desired.remove(&lod) {
                        diff.added.push(lod);
                    }
                }
                diff.removed.extend(prev_desired.drain());
            }
        }
        let _ = emit_diff;
        diff
    }

    fn update_l0_only(
        &mut self,
        prev_roots: Option<RootGridBounds>,
        bounds: RootGridBounds,
    ) -> LodCutDiff {
        self.split_nodes.clear();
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

    fn update_existing_node<F: Fn(LodCoord, [f32; 3], [f32; 3]) -> RegionClass>(
        &mut self,
        node: LodCoord,
        ctx: &EvalContext<F>,
        prev_balance: &FastHashSet<LodCoord>,
        diff: &mut LodCutDiff,
    ) {
        if node.level == 0 {
            return;
        }
        let was_split = self.split_nodes.contains(&node);
        let should_split = node_should_split(node, ctx);
        match (was_split, should_split) {
            (false, false) => {}
            (true, true) => {
                for child in node.children() {
                    self.update_existing_node(child, ctx, prev_balance, diff);
                }
            }
            (false, true) => {
                if self.desired.remove(&node) {
                    diff.removed.push(node);
                }
                self.split_nodes.insert(node);
                for child in node.children() {
                    self.insert_fresh_node(child, ctx, Some(&mut diff.added));
                }
            }
            (true, false) => {
                if prev_balance.contains(&node) {
                    for child in node.children() {
                        self.update_existing_node(child, ctx, prev_balance, diff);
                    }
                } else {
                    self.split_nodes.remove(&node);
                    for child in node.children() {
                        self.remove_existing_subtree(child, &mut diff.removed);
                    }
                    if self.desired.insert(node) {
                        diff.added.push(node);
                    }
                }
            }
        }
    }

    fn reconcile_2_to_1_balance<F: Fn(LodCoord, [f32; 3], [f32; 3]) -> RegionClass>(
        &mut self,
        max_lod: u8,
        ctx: &EvalContext<F>,
        prev_balance: &mut FastHashSet<LodCoord>,
        diff: &mut LodCutDiff,
        emit_diff: bool,
    ) {
        for level in 2..=max_lod {
            let split_children: Vec<LodCoord> = self
                .split_nodes
                .iter()
                .copied()
                .filter(|n| n.level == level - 1)
                .collect();
            for m in split_children {
                let p = m.parent();
                let dx = if (m.coord.x & 1) == 0 { -1 } else { 1 };
                let dy = if (m.coord.y & 1) == 0 { -1 } else { 1 };
                let dz = if (m.coord.z & 1) == 0 { -1 } else { 1 };
                let neighbors = [
                    p.coord.offset(dx, 0, 0),
                    p.coord.offset(0, dy, 0),
                    p.coord.offset(0, 0, dz),
                ];
                for nb_c in neighbors.into_iter().flatten() {
                    let nb = LodCoord::new(level, nb_c);
                    if self.desired.contains(&nb) {
                        if !is_clean_uniform(nb, ctx) {
                            self.desired.remove(&nb);
                            self.split_nodes.insert(nb);
                            self.balance_forced.insert(nb);
                            prev_balance.remove(&nb);
                            if emit_diff {
                                diff_record_removed(diff, nb);
                            }
                            for child in nb.children() {
                                self.desired.insert(child);
                                if emit_diff {
                                    diff_record_added(diff, child);
                                }
                            }
                        }
                    } else if prev_balance.remove(&nb) {
                        self.balance_forced.insert(nb);
                    }
                }
            }
        }

        if !prev_balance.is_empty() {
            let mut to_collapse: Vec<LodCoord> = prev_balance.drain().collect();
            to_collapse.sort_unstable_by_key(|n| std::cmp::Reverse(n.level));
            for node in to_collapse {
                if node.children().iter().any(|c| self.split_nodes.contains(c)) {
                    self.balance_forced.insert(node);
                    continue;
                }
                if self.split_nodes.remove(&node) {
                    for child in node.children() {
                        if self.desired.remove(&child) && emit_diff {
                            diff_record_removed(diff, child);
                        }
                    }
                    if self.desired.insert(node) && emit_diff {
                        diff_record_added(diff, node);
                    }
                }
            }
        }
    }

    fn insert_fresh_node<F: Fn(LodCoord, [f32; 3], [f32; 3]) -> RegionClass>(
        &mut self,
        node: LodCoord,
        ctx: &EvalContext<F>,
        mut added: Option<&mut Vec<LodCoord>>,
    ) {
        if node.level == 0 {
            self.desired.insert(node);
            self.desired_l0.insert(node.coord);
            if let Some(out) = added.as_deref_mut() {
                out.push(node);
            }
            return;
        }
        if node_should_split(node, ctx) {
            self.split_nodes.insert(node);
            for child in node.children() {
                self.insert_fresh_node(child, ctx, added.as_deref_mut());
            }
        } else {
            self.desired.insert(node);
            if let Some(out) = added {
                out.push(node);
            }
        }
    }

    fn remove_existing_subtree(&mut self, node: LodCoord, removed: &mut Vec<LodCoord>) {
        self.balance_forced.remove(&node);
        if node.level > 0 && self.split_nodes.remove(&node) {
            for child in node.children() {
                self.remove_existing_subtree(child, removed);
            }
        } else if self.desired.remove(&node) {
            if node.level == 0 {
                self.desired_l0.remove(&node.coord);
            }
            removed.push(node);
        }
    }

    pub fn clear(&mut self) {
        self.desired.clear();
        self.desired_l0.clear();
        self.split_nodes.clear();
        self.balance_forced.clear();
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
        let mut faces = 0_u8;
        for (face, dir) in TRANSITION_FACE_DIRS {
            if let Some(nb_c) = lod.coord.offset(dir[0], dir[1], dir[2])
                && self.split_nodes.contains(&LodCoord::new(lod.level, nb_c))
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
        self.split_nodes.contains(&lod)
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
            self.desired.contains(&lod) || self.split_nodes.contains(&lod)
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
fn diff_record_added(diff: &mut LodCutDiff, node: LodCoord) {
    if let Some(pos) = diff.removed.iter().position(|&n| n == node) {
        diff.removed.swap_remove(pos);
    } else {
        diff.added.push(node);
    }
}

#[inline]
fn diff_record_removed(diff: &mut LodCutDiff, node: LodCoord) {
    if let Some(pos) = diff.added.iter().position(|&n| n == node) {
        diff.added.swap_remove(pos);
    } else {
        diff.removed.push(node);
    }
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
fn is_clean_uniform<F: Fn(LodCoord, [f32; 3], [f32; 3]) -> RegionClass>(
    node: LodCoord,
    ctx: &EvalContext<F>,
) -> bool {
    let (min, max) = node_bounds_m(node);
    !(ctx.classify)(node, min, max).may_have_surface()
}

#[inline]
fn node_should_split<F: Fn(LodCoord, [f32; 3], [f32; 3]) -> RegionClass>(
    node: LodCoord,
    ctx: &EvalContext<F>,
) -> bool {
    let (min, max) = node_bounds_m(node);
    let d_min = distance_point_to_aabb(ctx.camera_pos, min, max).max(0.5);
    let step_m = VOXEL_SIZE_METERS * (1_u32 << node.level) as f32;
    let sse_px = (step_m * ctx.focal_px) / d_min;
    if sse_px <= ctx.tau_split {
        return false;
    }
    (ctx.classify)(node, min, max).may_have_surface()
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
mod tests {
    use std::collections::HashMap;

    use super::*;

    fn assert_strict_partition(tree: &LodTree) {
        let roots = tree.roots.expect("roots must exist after update");
        let desired = tree.desired();
        assert!(!desired.is_empty(), "desired cut cannot be empty");

        // 1. 任意两叶互不为祖先或后代（0 重叠）。
        for &leaf in desired {
            let mut p = leaf;
            while p.level < roots.level {
                p = p.parent();
                assert!(
                    !desired.contains(&p),
                    "leaf {leaf:?} overlaps ancestor {p:?}"
                );
            }
        }

        // 2. 所有叶子体积并集严格等于全部根节点体积并集（0 空洞）。
        let top_vol_units = (roots.max[0] - roots.min[0] + 1) as i128
            * (roots.max[1] - roots.min[1] + 1) as i128
            * (roots.max[2] - roots.min[2] + 1) as i128;
        let expected_l0_units = top_vol_units * (1_i128 << (3 * roots.level));

        let mut actual_l0_units = 0_i128;
        for &leaf in desired {
            let span = 1_i64 << leaf.level;
            let root_anc = {
                let mut cur = leaf;
                while cur.level < roots.level {
                    cur = cur.parent();
                }
                cur
            };
            assert!(
                root_anc.coord.x >= roots.min[0]
                    && root_anc.coord.x <= roots.max[0]
                    && root_anc.coord.y >= roots.min[1]
                    && root_anc.coord.y <= roots.max[1]
                    && root_anc.coord.z >= roots.min[2]
                    && root_anc.coord.z <= roots.max[2],
                "leaf {leaf:?} escaped root bounds {roots:?}"
            );
            actual_l0_units += (span as i128).pow(3);
        }
        assert_eq!(
            actual_l0_units, expected_l0_units,
            "leaf volume sum must equal root volume sum"
        );

        // 对小视距额外逐 L0 体素格穷举确认精确覆盖 1 次（0 重叠、0 空洞）。
        if expected_l0_units <= 64_000 {
            let mut counts: HashMap<ChunkCoord, usize> = HashMap::new();
            for &leaf in desired {
                let factor = 1_i64 << leaf.level;
                for dz in 0..factor {
                    for dy in 0..factor {
                        for dx in 0..factor {
                            let c = ChunkCoord::new(
                                leaf.coord.x * factor + dx,
                                leaf.coord.y * factor + dy,
                                leaf.coord.z * factor + dz,
                            );
                            *counts.entry(c).or_insert(0) += 1;
                        }
                    }
                }
            }
            assert_eq!(counts.len() as i128, expected_l0_units);
            assert!(counts.values().all(|&n| n == 1));
        }
    }

    fn boxes_overlap(a_min: [f32; 3], a_max: [f32; 3], b_min: [f32; 3], b_max: [f32; 3]) -> bool {
        a_min[0] < b_max[0]
            && a_max[0] > b_min[0]
            && a_min[1] < b_max[1]
            && a_max[1] > b_min[1]
            && a_min[2] < b_max[2]
            && a_max[2] > b_min[2]
    }

    #[test]
    fn octree_cut_partitions_root_grid_with_zero_overlaps_and_zero_holes() {
        let mut tree = LodTree::default();
        for quality in [LodQuality::Low, LodQuality::Medium, LodQuality::High] {
            for max_lod in 0..=MAX_LOD_LEVEL {
                let r = if max_lod == 0 { 2 } else { 3 };
                for (pos, fwd) in [
                    ([8.0, 15.5, 8.0], [0.0, 0.0, -1.0]),
                    ([312.0, 42.0, -240.0], [0.7, -0.3, 0.6]),
                    ([-120.0, -40.0, 515.0], [0.0, 1.0, 0.0]),
                ] {
                    let view = LodViewParams {
                        camera_pos: pos,
                        camera_forward: fwd,
                        fov_y_rad: 70.0_f32.to_radians(),
                        viewport_height_px: 720.0,
                        max_lod,
                        quality,
                        root_radius: r,
                    };
                    tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
                        RegionClass::MaybeSurface
                    });
                    assert_strict_partition(&tree);
                }
            }
        }

        // 真机 2048m (L4, r=8) 多朝向体积和严格一致且包含 L0..=L4。
        let mut full_tree = LodTree::default();
        let full_view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.25, -0.22, -0.94],
            fov_y_rad: 70.0_f32.to_radians(),
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        full_tree.update(full_view, LodContentBounds::unbounded(), |_, _, _| {
            RegionClass::MaybeSurface
        });
        assert_strict_partition(&full_tree);
        for lvl in 0..=4 {
            assert!(
                full_tree.desired().iter().any(|l| l.level == lvl),
                "2048m Cut 应包含 L{lvl} 叶子"
            );
        }
    }

    #[test]
    fn canonical_render_cut_has_zero_roaming_inflation() {
        // 复现用户 F10 场景坐标周边 48m 闭环漫游：移除 0.75x 滞回后，回到原坐标时
        // desired 与 desired_l0 必须与冷启动初始 Cut 100% 逐项一致（0% 膨胀）。
        let make_view = |pos: [f32; 3]| LodViewParams {
            camera_pos: pos,
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        let origin = [-9.10, 6.64, -71.00];
        let mut tree = LodTree::default();
        tree.update(
            make_view(origin),
            LodContentBounds::unbounded(),
            |_, _, _| RegionClass::MaybeSurface,
        );
        assert_strict_partition(&tree);
        let baseline_desired = tree.desired().clone();
        let baseline_l0 = tree.desired_l0().clone();

        let loop_path = [
            [-9.10 + 48.0, 6.64, -71.00],
            [-9.10 + 48.0, 6.64, -71.00 + 48.0],
            [-9.10 - 48.0, 6.64, -71.00 + 48.0],
            [-9.10 - 48.0, 6.64, -71.00 - 48.0],
            origin,
        ];
        for pos in loop_path {
            tree.update(make_view(pos), LodContentBounds::unbounded(), |_, _, _| {
                RegionClass::MaybeSurface
            });
            assert_strict_partition(&tree);
        }

        assert_eq!(
            *tree.desired(),
            baseline_desired,
            "漫游回到原位后 Render Cut 不得残留任何滞回膨胀节点"
        );
        assert_eq!(*tree.desired_l0(), baseline_l0);
    }

    #[test]
    fn rotation_360_invariance_and_l0_floor_protection() {
        let mut tree = LodTree::default();
        let dirs = [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.577, 0.577, 0.577],
            [-0.707, -0.408, 0.577],
        ];
        let mut view = LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: dirs[0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        let initial = tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
            RegionClass::MaybeSurface
        });
        assert!(!initial.is_empty());
        assert_strict_partition(&tree);

        // 原地任意 90°/180°/360° 转动朝向，Cut 必须完全零变更。
        for fwd in dirs {
            view.camera_forward = fwd;
            let diff = tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
                RegionClass::MaybeSurface
            });
            assert!(
                diff.is_empty(),
                "原地转向 {fwd:?} 不得产生 added/removed: {diff:?}"
            );
        }

        // 纯 SSE 360° 各向同性下，默认 720p 视角在脚下周边自然满足细分判据，前后同距处细节完全对称。
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    tree.contains_l0(ChunkCoord::new(cx, 0, cz)),
                    "脚下周边 ({cx}, 0, {cz}) 在正常 SSE 下自然保持 L0"
                );
            }
        }
        assert_eq!(
            tree.contains_l0(ChunkCoord::new(0, 0, -7)),
            tree.contains_l0(ChunkCoord::new(0, 0, 7))
        );
    }

    #[test]
    fn subdivision_strictly_obeys_unified_sse_without_forced_near_l0_ring() {
        // 验证拆除强制近身 L0 圈特权后，近距节点仅在满足 SSE 判据时细分（Low 档 + 较宽 FOV 同样满足站立脚下 L0，
        // 而小参考视口下 SSE 不足的邻近节点不再被强制拉入 L0）。
        let mut wide_low_tree = LodTree::default();
        let wide_low_view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 1.0, 0.0],
            fov_y_rad: 110.0_f32.to_radians(),
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Low,
            root_radius: 8,
        };
        wide_low_tree.update(wide_low_view, LodContentBounds::unbounded(), |_, _, _| {
            RegionClass::MaybeSurface
        });
        assert_strict_partition(&wide_low_tree);
        assert!(wide_low_tree.contains_l0(ChunkCoord::new(0, 0, 0)));
        assert!(wide_low_tree.contains_l0(ChunkCoord::new(0, 0, 1)));

        // 小参考视口（viewport_height_px = 45.0, Low => focal ≈ 54.3px, split 距离 ~5.4m）：
        // 距相机 8m 的 L1(-1, 0, 0) 不满足 SSE > 10.0，不再受强制 L0 圈特权影响。
        let mut strict_sse_tree = LodTree::default();
        let strict_view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 45.0,
            max_lod: 4,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        strict_sse_tree.update(strict_view, LodContentBounds::unbounded(), |_, _, _| {
            RegionClass::MaybeSurface
        });
        assert_strict_partition(&strict_sse_tree);
        assert!(
            strict_sse_tree.contains_l0(ChunkCoord::new(0, 0, 0)),
            "相机所在块仍因极近距离自然细分为 L0"
        );
        assert!(
            !strict_sse_tree.contains_l0(ChunkCoord::new(-1, 0, 0)),
            "SSE 未达阈值时不得存在强制近身 L0 圈特权"
        );
    }

    #[test]
    fn incremental_diff_matches_desired_across_multi_step_moves() {
        let mut tree = LodTree::default();
        let mut incremental = HashSet::new();
        let steps = [
            ([8.0, 15.5, 8.0], [0.0, 0.0, -1.0], 4_u8, LodQuality::Medium),
            ([24.0, 15.5, -16.0], [1.0, 0.0, 0.0], 4, LodQuality::Medium),
            (
                [128.0, 48.0, -190.0],
                [-0.5, 0.5, 0.7],
                4,
                LodQuality::Medium,
            ),
            ([128.0, 48.0, -190.0], [0.0, 1.0, 0.0], 4, LodQuality::High),
            ([140.0, 48.0, -210.0], [0.0, -1.0, 0.0], 3, LodQuality::Low),
            ([-80.0, 10.0, 320.0], [0.0, 0.0, 1.0], 0, LodQuality::Medium),
            (
                [8.0, 15.5, 8.0],
                [0.25, -0.22, -0.94],
                4,
                LodQuality::Medium,
            ),
        ];

        for (pos, fwd, max_lod, quality) in steps {
            let view = LodViewParams {
                camera_pos: pos,
                camera_forward: fwd,
                fov_y_rad: std::f32::consts::FRAC_PI_4,
                viewport_height_px: 720.0,
                max_lod,
                quality,
                root_radius: 4,
            };
            let diff = tree.update(view, LodContentBounds::unbounded(), |_, _, _| {
                RegionClass::MaybeSurface
            });
            assert_strict_partition(&tree);

            let added_set: HashSet<LodCoord> = diff.added.iter().copied().collect();
            let removed_set: HashSet<LodCoord> = diff.removed.iter().copied().collect();
            assert_eq!(added_set.len(), diff.added.len(), "added 不得重复");
            assert_eq!(removed_set.len(), diff.removed.len(), "removed 不得重复");
            assert!(
                added_set.is_disjoint(&removed_set),
                "added/removed 必须互斥"
            );

            for lod in diff.removed {
                assert!(
                    incremental.remove(&lod),
                    "removed 节点 {lod:?} 原本必须存在"
                );
            }
            for lod in diff.added {
                assert!(incremental.insert(lod), "added 节点 {lod:?} 原本不得存在");
            }
            assert_eq!(
                incremental,
                *tree.desired(),
                "增量集合必须与 desired 100% 一致"
            );
            assert_eq!(
                tree.desired()
                    .iter()
                    .filter(|l| l.level == 0)
                    .map(|l| l.coord)
                    .collect::<HashSet<_>>(),
                *tree.desired_l0()
            );
        }
    }

    #[test]
    fn terrain_band_pruning_stops_deep_rock_subdivision_at_l4() {
        let generator =
            crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
        let (gen_min_y, gen_max_y) = generator.non_uniform_y_bounds_m();
        let content = LodContentBounds::y_band(gen_min_y, gen_max_y);
        let view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        let mut clean_tree = LodTree::default();
        clean_tree.update(view, content, |_, min_m, max_m| {
            generator.classify_region(min_m, max_m)
        });
        assert_strict_partition(&clean_tree);

        // 严格位于生成器非均匀带之下（扣除粗块正侧 Halo 后仍深埋纯岩区）且无脏块时，绝不能继续细分。
        let dirty_l3 = LodCoord::new(3, ChunkCoord::new(0, -2, 0));
        assert!(
            clean_tree.is_desired(dirty_l3),
            "深岩带外 L3(0,-2,0) (y∈[-256,-128)) 必须停留在 L3 不细分"
        );
        for &leaf in clean_tree.desired() {
            let max_y = (leaf.coord.y + 1) as f32 * leaf.size_meters();
            if max_y <= -128.0 {
                assert!(
                    leaf.level >= 3,
                    "深岩带外节点 {leaf:?} (max_y={max_y} <= -128.0) 不得细化到 L3 以下"
                );
            }
        }

        // 若该深岩带内存在脏块，则必须允许继续细分以承载玩家编辑。
        let dirty_l2 = LodCoord::new(2, ChunkCoord::new(0, -3, 0));
        let mut dirty_tree = LodTree::default();
        dirty_tree.update(view, content, |node, min_m, max_m| {
            if dirty_l2.has_ancestor(node) || node == dirty_l2 {
                RegionClass::MaybeSurface
            } else {
                generator.classify_region(min_m, max_m)
            }
        });
        assert!(!dirty_tree.is_desired(dirty_l3));
    }

    #[test]
    fn dirty_chunks_use_uniform_1x_sse_and_bypass_terrain_band_pruning() {
        let generator =
            crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
        let content = generator.content_bounds();
        // (a) 生成器非均匀带内：节点 L1(0, 0, -7) 在 z ∈ [-224, -192]，距相机 z=8 为 d=200m；
        // 无论干净还是含脏块均按统一 1.0x SSE (≈ 4.35 < 7.0) 保持 L1；近距节点也遵循同一 1.0x 阈值。
        let far_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -7));
        let view = LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 8,
        };

        let mut clean_tree = LodTree::default();
        clean_tree.update(view, content, |_, min_m, max_m| {
            generator.classify_region(min_m, max_m)
        });
        assert!(clean_tree.is_desired(far_l1), "200m 处干净节点应停留在 L1");

        let mut dirty_tree = LodTree::default();
        dirty_tree.update(view, content, |node, min_m, max_m| {
            if far_l1.has_ancestor(node) || node == far_l1 {
                RegionClass::MaybeSurface
            } else {
                generator.classify_region(min_m, max_m)
            }
        });
        assert_strict_partition(&dirty_tree);
        assert!(
            dirty_tree.is_desired(far_l1),
            "200m 处含脏块节点应与干净节点使用相同 1.0x SSE 阈值停留在 L1"
        );
        assert_eq!(clean_tree.desired(), dirty_tree.desired());

        // (b) 生成器带外（高空塔楼 & 深岩矿井）：纯有限边界下区外零 L4 粗根；
        // 边界扩展纳入高空区时，干净高空节点由 AlwaysAir 停留在 L4，含脏块时绕过裁剪继续细分。
        let sky_view = LodViewParams {
            camera_pos: [8.0, 220.0, 8.0],
            camera_forward: [0.0, 1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        let sky_l4 = LodCoord::new(4, ChunkCoord::new(0, 1, 0)); // y ∈ [256, 512)
        let sky_l3 = LodCoord::new(3, ChunkCoord::new(0, 2, 0)); // y ∈ [256, 384)

        let mut strict_sky = LodTree::default();
        strict_sky.update(sky_view, content, |_, min_m, max_m| {
            generator.classify_region(min_m, max_m)
        });
        assert_strict_partition(&strict_sky);
        assert!(
            !strict_sky.is_desired(sky_l4),
            "严格有限 Y 边界外的高空 L4(0,1,0) 不得生成多余区外粗根"
        );

        let expanded_sky_content = content.merge_axis(1, Some((256.0, 384.0)));
        let mut clean_sky = LodTree::default();
        clean_sky.update(sky_view, expanded_sky_content, |_, min_m, max_m| {
            generator.classify_region(min_m, max_m)
        });
        assert_strict_partition(&clean_sky);
        assert!(
            clean_sky.is_desired(sky_l4),
            "已纳入边界的干净高空 L4(0,1,0) 应由 AlwaysAir 裁剪停留在 L4"
        );

        let mut dirty_sky = LodTree::default();
        dirty_sky.update(sky_view, expanded_sky_content, |node, min_m, max_m| {
            if sky_l3.has_ancestor(node) || node == sky_l3 {
                RegionClass::MaybeSurface
            } else {
                generator.classify_region(min_m, max_m)
            }
        });
        assert_strict_partition(&dirty_sky);
        assert!(
            !dirty_sky.is_desired(sky_l4) && !dirty_sky.is_desired(sky_l3),
            "高空带外含脏块节点必须绕过 AlwaysAir 裁剪并继续细分"
        );

        let deep_l3 = LodCoord::new(3, ChunkCoord::new(0, -2, 0)); // y ∈ [-256, -128)
        let deep_l2 = LodCoord::new(2, ChunkCoord::new(0, -3, 0));
        let mut clean_deep = LodTree::default();
        clean_deep.update(view, content, |_, min_m, max_m| {
            generator.classify_region(min_m, max_m)
        });
        assert!(clean_deep.is_desired(deep_l3));

        let mut dirty_deep = LodTree::default();
        dirty_deep.update(
            view,
            content.merge_axis(1, Some((-256.0, -128.0))),
            |node, min_m, max_m| {
                if deep_l2.has_ancestor(node) || node == deep_l2 {
                    RegionClass::MaybeSurface
                } else {
                    generator.classify_region(min_m, max_m)
                }
            },
        );
        assert_strict_partition(&dirty_deep);
        assert!(
            !dirty_deep.is_desired(deep_l3),
            "深岩带外含脏块节点必须绕过 AlwaysSolid 裁剪并继续细分"
        );
    }

    #[test]
    fn from_focus_preserves_explicit_projection_without_fabricating_from_radius() {
        let small = LodViewParams::from_focus(
            ChunkCoord::new(1, 2, -3),
            0,
            DEFAULT_FOV_Y_RAD,
            DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            4,
            LodQuality::Medium,
        );
        let large = LodViewParams::from_focus(
            ChunkCoord::new(1, 2, -3),
            12,
            DEFAULT_FOV_Y_RAD,
            DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            4,
            LodQuality::Medium,
        );
        assert_eq!(small.viewport_height_px, DEFAULT_SSE_VIEWPORT_HEIGHT_PX);
        assert_eq!(large.viewport_height_px, DEFAULT_SSE_VIEWPORT_HEIGHT_PX);
        assert_eq!(small.fov_y_rad, DEFAULT_FOV_Y_RAD);
        assert_eq!(small.root_radius, 0);
        assert_eq!(large.root_radius, 12);
    }

    #[test]
    fn wide_fov_maintains_2_to_1_balance_and_transition_spec_matches_finer_neighbors() {
        let generator =
            crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
        let content = generator.content_bounds();
        let mut tree = LodTree::default();
        let view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: 110.0_f32.to_radians(),
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Low,
            root_radius: 4,
        };
        tree.update(view, content, |_, min_m, max_m| {
            generator.classify_region(min_m, max_m)
        });
        assert_strict_partition(&tree);

        // 所有非均匀节点与同级/父级邻接面均满足 2:1 平衡且 transition_spec 一致。
        for &leaf in tree.desired() {
            let (min_m, max_m) = node_bounds_m(leaf);
            if leaf.level == 0 || !generator.classify_region(min_m, max_m).may_have_surface() {
                continue;
            }
            let spec = tree.transition_spec(leaf);
            for (face, dir) in TRANSITION_FACE_DIRS {
                let Some(nb_c) = leaf.coord.offset(dir[0], dir[1], dir[2]) else {
                    continue;
                };
                let nb_same = LodCoord::new(leaf.level, nb_c);
                let has_finer = (spec.faces & face.bit()) != 0;
                assert_eq!(
                    has_finer,
                    tree.split_nodes.contains(&nb_same),
                    "leaf {leaf:?} face {face:?} transition bit mismatch"
                );
                if has_finer {
                    // 邻接细面上的 4 个子块必须停在 level - 1，绝不允许跳到 level - 2
                    for child in nb_same.children() {
                        let touches_leaf = (dir[0] == 0
                            || (child.coord.x & 1) == i64::from(dir[0] < 0))
                            && (dir[1] == 0 || (child.coord.y & 1) == i64::from(dir[1] < 0))
                            && (dir[2] == 0 || (child.coord.z & 1) == i64::from(dir[2] < 0));
                        if touches_leaf {
                            assert!(
                                !tree.split_nodes.contains(&child),
                                "2:1 balance violated: {leaf:?} borders split child {child:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn o1_altitude_parity_at_4000m_and_minus_1000m_matches_ground_without_root_bloat() {
        let base_view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        // L4 根边长 256m（16 个 L0 块）：+16 根 (+4096m ≈ +4000m 浮空岛) 与 -4 根 (-1024m ≈ -1000m 深地)
        // 保持精确八叉树对齐，验证相对 LOD Cut 与根数 100% 一致。
        let normalize_cut = |tree: &LodTree, root_shift_y: i64| -> HashSet<LodCoord> {
            tree.desired()
                .iter()
                .map(|&lod| {
                    let level_shift = root_shift_y << (4 - lod.level);
                    LodCoord::new(
                        lod.level,
                        ChunkCoord::new(lod.coord.x, lod.coord.y - level_shift, lod.coord.z),
                    )
                })
                .collect()
        };

        // 1. 相同编辑浮岛/地堡结构分别置于 y=+15.5m、y=+4111.5m（默认地表在 0m 之外）、y=-1008.5m：
        let default_gen =
            crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
        let island_l0_base = [
            ChunkCoord::new(0, 0, 0),
            ChunkCoord::new(1, 0, 0),
            ChunkCoord::new(0, 1, 0),
        ];
        let build_island_tree = |root_shift_y: i64, gen_band: Option<(f32, f32)>| {
            let y_shift_m = root_shift_y as f32 * 256.0;
            let l0_shift_y = root_shift_y * 16;
            let edited_boxes: Vec<([f32; 3], [f32; 3])> = island_l0_base
                .iter()
                .map(|c| node_bounds_m(LodCoord::l0(ChunkCoord::new(c.x, c.y + l0_shift_y, c.z))))
                .collect();
            let view = LodViewParams {
                camera_pos: [
                    base_view.camera_pos[0],
                    base_view.camera_pos[1] + y_shift_m,
                    base_view.camera_pos[2],
                ],
                ..base_view
            };
            let root_size_m = CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
            let rcy = (view.camera_pos[1] / root_size_m).floor() as i64;
            let win = (
                rcy.saturating_sub(view.root_radius) as f32 * root_size_m,
                (rcy.saturating_add(view.root_radius) + 1) as f32 * root_size_m,
            );
            let active_y = LodContentBounds::union_intervals_in_window(
                win,
                [gen_band, Some((0.0 + y_shift_m, 32.0 + y_shift_m))],
            );
            let content = LodContentBounds::from_axes(None, active_y, None);
            let mut tree = LodTree::default();
            tree.update(view, content, |_, min_m, max_m| {
                if edited_boxes
                    .iter()
                    .any(|&(bmin, bmax)| boxes_overlap(min_m, max_m, bmin, bmax))
                {
                    RegionClass::MaybeSurface
                } else {
                    RegionClass::AlwaysAir
                }
            });
            assert_strict_partition(&tree);
            tree
        };

        let ground_island = build_island_tree(0, None);
        // 高空 +4111.5m 即使同时带有默认地表 generator_y([-63m, +16.3m])，由于超出 2048m 垂直视窗，
        // 也绝不膨胀成 18 层根栈，而是与地面基准完全一致的 1 层根栈（289 根 vs 旧版 5202 根）。
        let sky_island = build_island_tree(16, Some(default_gen.non_uniform_y_bounds_m()));
        let deep_bunker = build_island_tree(-4, None);

        assert_eq!(ground_island.root_y_span(), Some((0, 0)));
        assert_eq!(sky_island.root_y_span(), Some((16, 16)));
        assert_eq!(deep_bunker.root_y_span(), Some((-4, -4)));
        assert_eq!(ground_island.root_count(), sky_island.root_count());
        assert_eq!(ground_island.root_count(), deep_bunker.root_count());
        assert_eq!(
            normalize_cut(&ground_island, 0),
            normalize_cut(&sky_island, 16)
        );
        assert_eq!(
            normalize_cut(&ground_island, 0),
            normalize_cut(&deep_bunker, -4)
        );

        // 2. 精确非对齐坐标 y=+4,000.0m 与 y=-1,000.0m 同样满足严格 3D 划分且垂直根栈紧致（<= 2 层）。
        for exact_y in [4_000.0_f32, -1_000.0_f32] {
            let cy = (exact_y / 16.0).floor() as i64;
            let (ed_min, ed_max) = node_bounds_m(LodCoord::l0(ChunkCoord::new(0, cy, 0)));
            let view = LodViewParams {
                camera_pos: [8.0, exact_y, 8.0],
                ..base_view
            };
            let root_size_m = CHUNK_SIZE_METERS * (1_u32 << view.max_lod) as f32;
            let rcy = (view.camera_pos[1] / root_size_m).floor() as i64;
            let win = (
                rcy.saturating_sub(view.root_radius) as f32 * root_size_m,
                (rcy.saturating_add(view.root_radius) + 1) as f32 * root_size_m,
            );
            let active_y = LodContentBounds::union_intervals_in_window(
                win,
                [
                    (exact_y > 0.0).then(|| default_gen.non_uniform_y_bounds_m()),
                    Some((cy as f32 * 16.0, (cy + 1) as f32 * 16.0)),
                ],
            );
            let mut tree = LodTree::default();
            tree.update(
                view,
                LodContentBounds::from_axes(None, active_y, None),
                |_, min_m, max_m| {
                    if boxes_overlap(min_m, max_m, ed_min, ed_max) {
                        RegionClass::MaybeSurface
                    } else {
                        RegionClass::AlwaysAir
                    }
                },
            );
            assert_strict_partition(&tree);
            let (ry_min, ry_max) = tree.root_y_span().unwrap();
            assert!(
                ry_max - ry_min < 2,
                "y={exact_y}m 垂直根栈不得膨胀，实得 ry={ry_min}..={ry_max}"
            );
            assert!(
                tree.contains_l0(ChunkCoord::new(0, cy, 0)),
                "y={exact_y}m 相机处编辑块必须正常细分至 L0"
            );
        }
    }

    #[test]
    fn vertical_infinite_tower_clamps_xz_roots_and_slides_vertically() {
        // 无尽垂直高塔：X ∈ [0, 256), Z ∈ [0, 256) 严格有界，Y = None 垂直无界随相机滑动。
        let content = LodContentBounds::from_axes(Some((0.0, 256.0)), None, Some((0.0, 256.0)));
        let r = 4_i64;
        let mut tree = LodTree::default();

        for &(cam_x, cam_y, cam_z) in &[
            (2.0_f32, 16.0_f32, 2.0_f32),
            (128.0, 2_048.0, 128.0),
            (250.0, -1_536.0, 250.0),
        ] {
            let view = LodViewParams {
                camera_pos: [cam_x, cam_y, cam_z],
                camera_forward: [0.0, 1.0, 0.0],
                fov_y_rad: DEFAULT_FOV_Y_RAD,
                viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
                max_lod: 4,
                quality: LodQuality::Medium,
                root_radius: r,
            };
            tree.update(view, content, |_, _, _| RegionClass::MaybeSurface);
            assert_strict_partition(&tree);

            let rcy = (cam_y / 256.0).floor() as i64;
            assert_eq!(
                tree.root_axis_span(0),
                Some((0, 0)),
                "X 有限边界 [0, 256) 外不得生成任何 L4 粗根"
            );
            assert_eq!(
                tree.root_axis_span(2),
                Some((0, 0)),
                "Z 有限边界 [0, 256) 外不得生成任何 L4 粗根"
            );
            assert_eq!(
                tree.root_axis_span(1),
                Some((rcy - r, rcy + r)),
                "Y 无界轴必须随相机垂直视窗滑动"
            );
            assert_eq!(tree.root_count(), (2 * r + 1) as usize);

            for &leaf in tree.desired() {
                let (min_m, max_m) = node_bounds_m(leaf);
                assert!(
                    min_m[0] >= 0.0 && max_m[0] <= 256.0 && min_m[2] >= 0.0 && max_m[2] <= 256.0,
                    "叶子 {leaf:?} 越出塔身 X/Z 有限边界: min={min_m:?}, max={max_m:?}"
                );
            }
            let cam_chunk = view.focus_chunk();
            assert!(
                tree.contains_l0(cam_chunk),
                "相机所在塔身区块 {cam_chunk:?} 必须正常细分至 L0"
            );
        }

        // 相机飞离塔身水平视窗之外后，根网格清空且增量 diff 精确移除全部旧叶。
        let far_view = LodViewParams {
            camera_pos: [10_000.0, 16.0, 10_000.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: r,
        };
        let prev_len = tree.desired().len();
        let diff = tree.update(far_view, content, |_, _, _| RegionClass::MaybeSurface);
        assert_eq!(tree.root_count(), 0);
        assert!(tree.desired().is_empty());
        assert!(tree.desired_l0().is_empty());
        assert!(diff.added.is_empty());
        assert_eq!(diff.removed.len(), prev_len);
    }

    #[test]
    fn single_axis_infinite_train_clamps_yz_and_slides_along_x() {
        // 单轴无尽列车：X = None 沿铁轨无界滑动，Y ∈ [0, 64)、Z ∈ [-64, 64) 严格有限。
        let base_content =
            LodContentBounds::from_axes(None, Some((0.0, 64.0)), Some((-64.0, 64.0)));
        // merge_box 应保留 X = None 无界，同时将有限轴扩展至额外编辑盒（跨越 ry=0..=1 两层 L4 根）。
        let merged = base_content.merge_box([-500.0, 0.0, -32.0], [500.0, 300.0, 32.0]);
        assert_eq!(merged.x, None);
        assert_eq!(merged.y, Some((0.0, 300.0)));
        assert_eq!(merged.z, Some((-64.0, 64.0)));

        let r = 4_i64;
        let mut base_tree = LodTree::default();
        let mut merged_tree = LodTree::default();
        for &cam_x in &[16.0_f32, 3_072.0_f32, -2_560.0_f32] {
            let view = LodViewParams {
                camera_pos: [cam_x, 16.0, 8.0],
                camera_forward: [1.0, 0.0, 0.0],
                fov_y_rad: DEFAULT_FOV_Y_RAD,
                viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
                max_lod: 4,
                quality: LodQuality::Medium,
                root_radius: r,
            };
            let rcx = (cam_x / 256.0).floor() as i64;

            base_tree.update(view, base_content, |_, _, _| RegionClass::MaybeSurface);
            assert_strict_partition(&base_tree);
            assert_eq!(base_tree.root_axis_span(0), Some((rcx - r, rcx + r)));
            assert_eq!(base_tree.root_axis_span(1), Some((0, 0)));
            assert_eq!(base_tree.root_axis_span(2), Some((-1, 0)));
            assert_eq!(base_tree.root_count(), (2 * r + 1) as usize * 2);
            assert!(base_tree.contains_l0(view.focus_chunk()));

            merged_tree.update(view, merged, |_, _, _| RegionClass::MaybeSurface);
            assert_strict_partition(&merged_tree);
            assert_eq!(merged_tree.root_axis_span(0), Some((rcx - r, rcx + r)));
            assert_eq!(merged_tree.root_axis_span(1), Some((0, 1)));
            assert_eq!(merged_tree.root_axis_span(2), Some((-1, 0)));
            assert_eq!(merged_tree.root_count(), (2 * r + 1) as usize * 4);
            assert!(merged_tree.contains_l0(view.focus_chunk()));
        }
    }

    #[test]
    fn horizontal_gap_pruning_eliminates_exterior_roots_and_gap_subdivision() {
        // 场景：有限水平塔楼 x ∈ [0, 64), y ∈ [0, 128), z ∈ [0, 64)
        // + 外侧浮空岛平台 x ∈ [320, 448), y ∈ [32, 96), z ∈ [0, 64)，
        // 两者之间存在宽达 256m 的水平空气夹层 x ∈ [64, 320)，另设实心内核验证 AlwaysSolid 同样剪枝。
        let tower_min = [0.0_f32, 0.0, 0.0];
        let tower_max = [64.0_f32, 128.0, 64.0];
        let solid_core_min = [0.0_f32, 0.0, 0.0];
        let solid_core_max = [32.0_f32, 32.0, 32.0];
        let island_min = [320.0_f32, 32.0, 0.0];
        let island_max = [448.0_f32, 96.0, 64.0];

        let outer_bounds =
            LodContentBounds::from_axes(Some((0.0, 448.0)), Some((0.0, 128.0)), Some((0.0, 64.0)));
        let classify = |_node: LodCoord, min_m: [f32; 3], max_m: [f32; 3]| -> RegionClass {
            // 严格位于实心核内部的节点返回 AlwaysSolid（不细分）。
            if min_m[0] >= solid_core_min[0]
                && max_m[0] <= solid_core_max[0]
                && min_m[1] >= solid_core_min[1]
                && max_m[1] <= solid_core_max[1]
                && min_m[2] >= solid_core_min[2]
                && max_m[2] <= solid_core_max[2]
            {
                return RegionClass::AlwaysSolid;
            }
            if boxes_overlap(min_m, max_m, tower_min, tower_max)
                || boxes_overlap(min_m, max_m, island_min, island_max)
            {
                RegionClass::MaybeSurface
            } else {
                RegionClass::AlwaysAir
            }
        };

        for &(cam_pos, expect_tower_l0, expect_island_l0) in &[
            ([56.0_f32, 64.0, 32.0], true, false),
            ([192.0_f32, 64.0, 32.0], false, false),
            ([328.0_f32, 64.0, 32.0], false, true),
        ] {
            let view = LodViewParams {
                camera_pos: cam_pos,
                camera_forward: [1.0, 0.0, 0.0],
                fov_y_rad: DEFAULT_FOV_Y_RAD,
                viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
                max_lod: 4,
                quality: LodQuality::Medium,
                root_radius: 8,
            };
            let mut tree = LodTree::default();
            tree.update(view, outer_bounds, classify);
            assert_strict_partition(&tree);

            // 1. 外边界外零多余 L4 粗根（外包围盒 [0, 448)×[0, 128)×[0, 64) 严格只占 rx=0..=1, ry=0, rz=0 共 2 根）。
            assert_eq!(tree.root_axis_span(0), Some((0, 1)));
            assert_eq!(tree.root_axis_span(1), Some((0, 0)));
            assert_eq!(tree.root_axis_span(2), Some((0, 0)));
            assert_eq!(tree.root_count(), 2);

            // 2. 塔楼与浮空岛之间的水平空气夹层 x ∈ [64, 320) 内绝不得出现任何 L0 细分！
            for &l0 in tree.desired_l0() {
                let min_x = l0.x as f32 * CHUNK_SIZE_METERS;
                let max_x = min_x + CHUNK_SIZE_METERS;
                assert!(
                    !(min_x >= 64.0 && max_x <= 320.0),
                    "相机 {cam_pos:?} 下水平空气夹层 [64, 320) 内不得细分出 L0 块 {l0:?} (x=[{min_x}, {max_x}))"
                );
            }

            // 3. 实心核 L1(0, 0, 0) ([0, 32)³) 由 AlwaysSolid 剪枝，即使近距满足 SSE 也不得细分为 L0。
            assert!(
                !tree.contains_l0(ChunkCoord::new(0, 0, 0)),
                "AlwaysSolid 实心核 L1(0,0,0) 内部不得细分为 L0"
            );
            if expect_tower_l0 {
                assert!(
                    tree.is_desired(LodCoord::new(1, ChunkCoord::new(0, 0, 0))),
                    "近塔楼视角下 AlwaysSolid 实心核应停留在 L1(0,0,0) 不再下分"
                );
            }

            if expect_tower_l0 {
                assert!(
                    tree.contains_l0(ChunkCoord::new(3, 4, 2)),
                    "近塔楼视角下塔身边界块 (3,4,2) 必须正常细分至 L0"
                );
            }
            if expect_island_l0 {
                assert!(
                    tree.contains_l0(ChunkCoord::new(20, 4, 2)),
                    "近浮空岛视角下平台块 (20,4,2) 必须正常细分至 L0"
                );
            }
        }
    }

    #[test]
    fn large_coordinate_dirty_lookup_preserves_exact_lod_coord_without_f32_collapse() {
        // 在 X = 536_870_912.0m (2^29) 处，f32 ULP 为 64m，相邻两个 L1 节点 (宽 32m)
        // L1(16_777_216, 0, 0) 与 L1(16_777_217, 0, 0) 的 min_m[0] 浮点值完全坍缩为同一个 f32。
        // LodTree::update 直接向分类回调透传精确整数 LodCoord，确保脏块查询零精度损失。
        let l1_clean = LodCoord::new(1, ChunkCoord::new(16_777_216, 0, 0));
        let l1_dirty = LodCoord::new(1, ChunkCoord::new(16_777_217, 0, 0));
        let dirty_l0 = LodCoord::l0(ChunkCoord::new(33_554_434, 0, 0));
        assert_eq!(dirty_l0.parent(), l1_dirty);
        assert_ne!(dirty_l0.parent(), l1_clean);
        assert_eq!(
            node_bounds_m(l1_clean).0[0],
            node_bounds_m(l1_dirty).0[0],
            "前置条件：两相邻 L1 节点在 f32 下必须共享同一 min_m[0] 以覆盖浮点坍缩回归"
        );

        let view = LodViewParams {
            camera_pos: [536_870_912.0, 16.0, 8.0],
            camera_forward: [1.0, 0.0, 0.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            max_lod: 2,
            quality: LodQuality::Medium,
            root_radius: 2,
        };
        let mut tree = LodTree::default();
        tree.update(view, LodContentBounds::unbounded(), |node, _, _| {
            if dirty_l0.has_ancestor(node) {
                RegionClass::MaybeSurface
            } else {
                RegionClass::AlwaysAir
            }
        });
        assert_strict_partition(&tree);
        assert!(
            tree.contains_l0(dirty_l0.coord),
            "精确整数 LodCoord 必须命中脏 L1(16_777_217,0,0) 并细分出 L0(33_554_434,0,0)"
        );
        assert!(
            tree.is_desired(l1_clean),
            "相邻干净节点 L1(16_777_216,0,0) 不得因 f32 坐标坍缩被误标为脏块而拆分"
        );
    }

    #[test]
    fn interval_algebra_enforces_half_open_monotonicity_non_finite_unbounded_and_extreme_bounds() {
        let view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: DEFAULT_FOV_Y_RAD,
            viewport_height_px: DEFAULT_SSE_VIEWPORT_HEIGHT_PX,
            max_lod: 4,
            quality: LodQuality::Medium,
            root_radius: 4,
        };

        // 1. 极端负有限区间 (-2e30, -1e30)：saturating_sub(1) 绝不在 debug 下溢出或在 release 回绕为 i64::MAX。
        let extreme = LodContentBounds::from_axes(
            Some((-2.0e30_f32, -1.0e30_f32)),
            Some((0.0, 256.0)),
            Some((0.0, 256.0)),
        );
        let mut tree = LodTree::default();
        tree.update(view, extreme, |_, _, _| RegionClass::MaybeSurface);
        assert_eq!(tree.root_count(), 0);
        assert!(tree.desired().is_empty());

        // 2. 非有限基线轴经 merge_axis 后保持无界（None），与 compute_root_bounds 语义严格一致，绝不静默收窄。
        let non_finite = LodContentBounds::from_axes(
            Some((f32::NEG_INFINITY, 100.0)),
            Some((0.0, f32::INFINITY)),
            Some((f32::NAN, 10.0)),
        );
        let merged_nf = non_finite.merge_box([0.0, 0.0, 0.0], [50.0, 50.0, 50.0]);
        assert_eq!(merged_nf, LodContentBounds::unbounded());
        let mut nf_tree = LodTree::default();
        let mut merged_nf_tree = LodTree::default();
        nf_tree.update(view, non_finite, |_, _, _| RegionClass::MaybeSurface);
        merged_nf_tree.update(view, merged_nf, |_, _, _| RegionClass::MaybeSurface);
        assert_eq!(nf_tree.root_count(), merged_nf_tree.root_count());
        assert_eq!(nf_tree.desired(), merged_nf_tree.desired());

        // 3. 严格半开区间 [lo, hi) 与并集单调性：hi <= lo 视为空集，合并 [256, 256) 与 [0, 256) 永不丢根。
        for empty_interval in [(256.0_f32, 256.0_f32), (100.0, 50.0)] {
            let empty_bounds = LodContentBounds::from_axes(
                Some(empty_interval),
                Some((0.0, 256.0)),
                Some((0.0, 256.0)),
            );
            let mut empty_tree = LodTree::default();
            empty_tree.update(view, empty_bounds, |_, _, _| RegionClass::MaybeSurface);
            assert_eq!(
                empty_tree.root_count(),
                0,
                "空/反向半开区间 {empty_interval:?} 必须产出 0 根"
            );

            assert_eq!(
                LodContentBounds::union_intervals_in_window((0.0, 512.0), [Some(empty_interval)]),
                None,
                "union_intervals_in_window 必须跳过空/反向半开区间 {empty_interval:?}"
            );

            let ab = LodContentBounds::from_axes(Some(empty_interval), None, None)
                .merge_axis(0, Some((0.0, 256.0)));
            let ba = LodContentBounds::from_axes(Some((0.0, 256.0)), None, None)
                .merge_axis(0, Some(empty_interval));
            assert_eq!(ab.x, Some((0.0, 256.0)));
            assert_eq!(ba.x, Some((0.0, 256.0)));
            let mut mono_tree = LodTree::default();
            mono_tree.update(view, ab, |_, _, _| RegionClass::MaybeSurface);
            assert_eq!(mono_tree.root_axis_span(0), Some((0, 0)));
        }
    }
}
