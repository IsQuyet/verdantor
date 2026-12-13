use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use voxel::ChunkCoord;

use crate::{
    collision::{CHUNK_SIZE_METERS, VOXEL_SIZE_METERS},
    lod::{LodCoord, MAX_LOD_LEVEL},
};

const TERRAIN_BAND_MIN_Y_M: f32 = -128.0;
const TERRAIN_BAND_MAX_Y_M: f32 = 255.0;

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

    /// 像素合并滞回阈值（`0.75 * tau_split`，低于该值才合回父节点）。
    #[must_use]
    pub const fn tau_merge_px(self) -> f32 {
        self.tau_split_px() * 0.75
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
    pub min_l0_radius_m: f32,
    pub quality: LodQuality,
    pub root_radius: i64,
}

impl Default for LodViewParams {
    fn default() -> Self {
        Self {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: MAX_LOD_LEVEL,
            min_l0_radius_m: 64.0,
            quality: LodQuality::Medium,
            root_radius: 8,
        }
    }
}

impl LodViewParams {
    /// 无显式相机朝向/视口时的兼容焦点构造（全向视锥权重 1.0，供 CPU 基准与单测使用）。
    #[must_use]
    pub fn from_focus(
        center: ChunkCoord,
        load_radius: i64,
        max_lod: u8,
        quality: LodQuality,
    ) -> Self {
        let r = load_radius.max(0);
        let r_eff = r.max(1) as f32;
        let viewport_height_px = if r >= 6 { r_eff * 90.0 } else { r_eff * 45.0 };
        let min_l0_radius_m = if r == 0 {
            0.0
        } else {
            (r_eff * 16.0).min(80.0)
        };
        Self {
            camera_pos: [
                (center.x as f32 + 0.5) * CHUNK_SIZE_METERS,
                (center.y as f32 + 0.5) * CHUNK_SIZE_METERS,
                (center.z as f32 + 0.5) * CHUNK_SIZE_METERS,
            ],
            camera_forward: [0.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px,
            max_lod: max_lod.min(MAX_LOD_LEVEL),
            min_l0_radius_m,
            quality,
            root_radius: r,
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
    min_l0_radius_m: f32,
    tau_split: f32,
    tau_merge: f32,
    use_hysteresis: bool,
    has_dirty: F,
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

/// 自顶向下八叉树屏幕空间误差（SSE）LOD Cut 选择器。
///
/// 维护严格完备空间划分的叶子集合 `desired`（零重叠、零空洞）与双阈值滞回内部裂开节点集合。
#[derive(Default)]
pub struct LodTree {
    desired: HashSet<LodCoord>,
    desired_l0: HashSet<ChunkCoord>,
    split_nodes: FastHashSet<LodCoord>,
    roots: Option<RootGridBounds>,
    last_mode: Option<(u8, LodQuality)>,
}

impl LodTree {
    /// 根据最新相机视图与脏块查询增量更新 360° 旋转不变八叉树 Cut，并返回精确增量变化集。
    pub fn update(
        &mut self,
        view: LodViewParams,
        has_dirty: impl Fn(LodCoord) -> bool,
        force_reset_hysteresis: bool,
    ) -> LodCutDiff {
        let max_lod = view.max_lod.min(MAX_LOD_LEVEL);
        let mode_key = (max_lod, view.quality);
        let mode_changed = self.last_mode != Some(mode_key);
        let use_hysteresis = !force_reset_hysteresis && !mode_changed;
        self.last_mode = Some(mode_key);

        let bounds = compute_root_bounds(view, max_lod);
        let prev_roots = self.roots;
        self.roots = Some(bounds);

        if max_lod == 0 {
            return self.update_l0_only(prev_roots, bounds);
        }

        let half_fov_y = view.fov_y_rad.clamp(0.1, 2.8) * 0.5;
        let tan_half_y = half_fov_y.tan().max(1e-4);
        let focal_px = view.viewport_height_px.max(1.0) / (2.0 * tan_half_y);
        let ctx = EvalContext {
            camera_pos: view.camera_pos,
            focal_px,
            min_l0_radius_m: view.min_l0_radius_m.max(0.0),
            tau_split: view.quality.tau_split_px(),
            tau_merge: view.quality.tau_merge_px(),
            use_hysteresis,
            has_dirty,
        };

        let mut diff = LodCutDiff::default();
        match prev_roots {
            Some(prev) if prev.level == max_lod => {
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
                                self.update_existing_node(root, &ctx, &mut diff);
                            } else {
                                self.insert_fresh_node(root, &ctx, Some(&mut diff.added));
                            }
                        }
                    }
                }
            }
            _ => {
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
                for &lod in &self.desired {
                    if !prev_desired.remove(&lod) {
                        diff.added.push(lod);
                    }
                }
                diff.removed.extend(prev_desired.drain());
            }
        }
        diff
    }

    fn update_l0_only(
        &mut self,
        prev_roots: Option<RootGridBounds>,
        bounds: RootGridBounds,
    ) -> LodCutDiff {
        self.split_nodes.clear();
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

    fn update_existing_node<F: Fn(LodCoord) -> bool>(
        &mut self,
        node: LodCoord,
        ctx: &EvalContext<F>,
        diff: &mut LodCutDiff,
    ) {
        if node.level == 0 {
            return;
        }
        let was_split = self.split_nodes.contains(&node);
        let should_split = node_should_split(node, was_split, ctx);
        match (was_split, should_split) {
            (false, false) => {}
            (true, true) => {
                for child in node.children() {
                    self.update_existing_node(child, ctx, diff);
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

    fn insert_fresh_node<F: Fn(LodCoord) -> bool>(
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
        if node_should_split(node, false, ctx) {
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
        self.roots = None;
        self.last_mode = None;
    }

    #[inline]
    #[must_use]
    pub fn is_desired(&self, lod: LodCoord) -> bool {
        self.desired.contains(&lod)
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
}

#[inline]
fn node_should_split<F: Fn(LodCoord) -> bool>(
    node: LodCoord,
    was_split: bool,
    ctx: &EvalContext<F>,
) -> bool {
    let size = node.size_meters();
    let min = [
        node.coord.x as f32 * size,
        node.coord.y as f32 * size,
        node.coord.z as f32 * size,
    ];
    let max = [min[0] + size, min[1] + size, min[2] + size];
    let d_min_raw = distance_point_to_aabb(ctx.camera_pos, min, max);
    if d_min_raw <= ctx.min_l0_radius_m {
        return true;
    }
    let is_dirty = (ctx.has_dirty)(node);
    if !is_dirty && (max[1] <= TERRAIN_BAND_MIN_Y_M || min[1] >= TERRAIN_BAND_MAX_Y_M) {
        return false;
    }
    let d_min = d_min_raw.max(0.5);
    let step_m = VOXEL_SIZE_METERS * (1_u32 << node.level) as f32;
    let sse_px = (step_m * ctx.focal_px) / d_min;
    if ctx.use_hysteresis && was_split {
        sse_px >= ctx.tau_merge
    } else {
        sse_px > ctx.tau_split
    }
}

fn compute_root_bounds(view: LodViewParams, max_lod: u8) -> RootGridBounds {
    let root_size_m = CHUNK_SIZE_METERS * (1_u32 << max_lod) as f32;
    let r = view.root_radius.max(0);
    let rcx = (view.camera_pos[0] / root_size_m).floor() as i64;
    let rcz = (view.camera_pos[2] / root_size_m).floor() as i64;
    let (ry_min, ry_max) = if max_lod == 0 {
        let rcy = (view.camera_pos[1] / root_size_m).floor() as i64;
        (rcy.saturating_sub(r), rcy.saturating_add(r))
    } else {
        let vert_pad = view.min_l0_radius_m.max(64.0);
        let min_y_m = TERRAIN_BAND_MIN_Y_M.min(view.camera_pos[1] - vert_pad);
        let max_y_m = TERRAIN_BAND_MAX_Y_M.max(view.camera_pos[1] + vert_pad);
        (
            (min_y_m / root_size_m).floor() as i64,
            (max_y_m / root_size_m).floor() as i64,
        )
    };
    RootGridBounds {
        min: [rcx.saturating_sub(r), ry_min, rcz.saturating_sub(r)],
        max: [rcx.saturating_add(r), ry_max, rcz.saturating_add(r)],
        level: max_lod,
    }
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
                        min_l0_radius_m: 48.0,
                        quality,
                        root_radius: r,
                    };
                    tree.update(view, |_| false, false);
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
            min_l0_radius_m: 64.0,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        full_tree.update(full_view, |_| false, false);
        assert_strict_partition(&full_tree);
        for lvl in 0..=4 {
            assert!(
                full_tree.desired().iter().any(|l| l.level == lvl),
                "2048m Cut 应包含 L{lvl} 叶子"
            );
        }
    }

    #[test]
    fn hysteresis_deadband_prevents_split_merge_oscillation() {
        // 目标节点 L1(1, 0, 0) 的 AABB 在 x ∈ [32, 64], y ∈ [0, 32], z ∈ [0, 32]。
        // 720p, 45° FOV 下 f_px ≈ 869.12。Medium: tau_split = 7.0, tau_merge = 5.25。
        // L1 step_m = 1.0 => split 边界 d ≈ 124.2m, merge 边界 d ≈ 165.5m。
        let node = LodCoord::new(1, ChunkCoord::new(1, 0, 0));
        let mut tree = LodTree::default();
        let make_view = |cam_x: f32| LodViewParams {
            camera_pos: [cam_x, 16.0, 16.0],
            camera_forward: [-1.0, 0.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 2,
            min_l0_radius_m: 32.0,
            quality: LodQuality::Medium,
            root_radius: 6,
        };

        // d = 140m (64 + 140 = 204m): sse ≈ 6.21 ∈ [5.25, 7.0]，初次未裂开 -> 保持 L1。
        tree.update(make_view(204.0), |_| false, false);
        assert!(tree.is_desired(node), "滞回带内初次应保持未裂开 L1");

        // 向前跨入 d = 110m (174m): sse ≈ 7.90 > 7.0 -> 裂开为 L0。
        tree.update(make_view(174.0), |_| false, false);
        assert!(!tree.is_desired(node), "越过 tau_split 后必须裂开");
        assert!(tree.split_nodes.contains(&node));

        // 退回滞回带内部 d = 140m (204m) 并小幅抖动到 155m (219m, sse ≈ 5.61 >= 5.25): 保持细分！
        tree.update(make_view(204.0), |_| false, false);
        assert!(!tree.is_desired(node), "退回滞回带内不得立刻合并");
        tree.update(make_view(219.0), |_| false, false);
        assert!(!tree.is_desired(node), "仍在 tau_merge 上方应维持细分");

        // 继续远离至 d = 180m (244m, sse ≈ 4.83 < 5.25): 跌破 tau_merge 才合并回 L1！
        tree.update(make_view(244.0), |_| false, false);
        assert!(tree.is_desired(node), "跌破 tau_merge 后应合并回 L1");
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
            min_l0_radius_m: 72.0,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        let initial = tree.update(view, |_| false, false);
        assert!(!initial.is_empty());
        assert_strict_partition(&tree);

        // 原地任意 90°/180°/360° 转动朝向，Cut 必须完全零变更。
        for fwd in dirs {
            view.camera_forward = fwd;
            let diff = tree.update(view, |_| false, false);
            assert!(
                diff.is_empty(),
                "原地转向 {fwd:?} 不得产生 added/removed: {diff:?}"
            );
        }

        // 脚下 72m 内保底 L0，前后同距处细节完全对称（各向同性）。
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    tree.contains_l0(ChunkCoord::new(cx, 0, cz)),
                    "脚下周边 ({cx}, 0, {cz}) 必须保持 L0"
                );
            }
        }
        assert_eq!(
            tree.contains_l0(ChunkCoord::new(0, 0, -7)),
            tree.contains_l0(ChunkCoord::new(0, 0, 7))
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
                min_l0_radius_m: 64.0,
                quality,
                root_radius: 4,
            };
            let diff = tree.update(view, |_| false, false);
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
        let view = LodViewParams {
            camera_pos: [8.0, 15.5, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            min_l0_radius_m: 72.0,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        let mut clean_tree = LodTree::default();
        clean_tree.update(view, |_| false, false);
        assert_strict_partition(&clean_tree);

        // y ∈ [-256, -128] 处于有效地形带之下且无脏块时，绝不能继续拆出 L0/L1/L2 深岩空块。
        for &leaf in clean_tree.desired() {
            let max_y = (leaf.coord.y + 1) as f32 * leaf.size_meters();
            if max_y <= TERRAIN_BAND_MIN_Y_M {
                assert!(
                    leaf.level >= 3,
                    "深岩带外节点 {leaf:?} (max_y={max_y}) 不得细化到 L2 以下"
                );
            }
        }

        // 若该深岩带内存在脏块，则必须允许继续细分以承载玩家编辑。
        let dirty_l3 = LodCoord::new(3, ChunkCoord::new(0, -2, 0));
        let dirty_l2 = LodCoord::new(2, ChunkCoord::new(0, -3, 0));
        let mut dirty_tree = LodTree::default();
        dirty_tree.update(
            view,
            |c| c == dirty_l3 || c == dirty_l2 || dirty_l2.has_ancestor(c),
            false,
        );
        assert!(!dirty_tree.is_desired(dirty_l3));
    }

    #[test]
    fn dirty_chunks_use_uniform_1x_sse_and_bypass_terrain_band_pruning() {
        // (a) 地形带 [-128m, +255m] 内：节点 L1(0, 0, -7) 在 z ∈ [-224, -192]，距相机 z=8 为 d=200m；
        // 无论干净还是含脏块均按统一 1.0x SSE (≈ 4.35 < 7.0) 保持 L1；近距节点也遵循同一 1.0x 阈值。
        let far_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -7));
        let view = LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            min_l0_radius_m: 72.0,
            quality: LodQuality::Medium,
            root_radius: 8,
        };

        let mut clean_tree = LodTree::default();
        clean_tree.update(view, |_| false, false);
        assert!(clean_tree.is_desired(far_l1), "200m 处干净节点应停留在 L1");

        let mut dirty_tree = LodTree::default();
        dirty_tree.update(
            view,
            |coord| far_l1.has_ancestor(coord) || coord == far_l1,
            false,
        );
        assert_strict_partition(&dirty_tree);
        assert!(
            dirty_tree.is_desired(far_l1),
            "200m 处含脏块节点应与干净节点使用相同 1.0x SSE 阈值停留在 L1"
        );
        assert_eq!(clean_tree.desired(), dirty_tree.desired());

        // (b) 地形带外（y > +255m 高空塔楼 & y < -128m 深岩矿井）含脏块时必须绕过带外裁剪并继续细分。
        let sky_view = LodViewParams {
            camera_pos: [8.0, 220.0, 8.0],
            camera_forward: [0.0, 1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            min_l0_radius_m: 32.0,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        let sky_l4 = LodCoord::new(4, ChunkCoord::new(0, 1, 0)); // y ∈ [256, 512)
        let sky_l3 = LodCoord::new(3, ChunkCoord::new(0, 2, 0)); // y ∈ [256, 384)
        let mut clean_sky = LodTree::default();
        clean_sky.update(sky_view, |_| false, false);
        assert_strict_partition(&clean_sky);
        assert!(
            clean_sky.is_desired(sky_l4),
            "高空带外无脏块 L4(0,1,0) 应被地形带裁剪停留在 L4"
        );

        let mut dirty_sky = LodTree::default();
        dirty_sky.update(
            sky_view,
            |c| c == sky_l4 || c == sky_l3 || sky_l3.has_ancestor(c),
            false,
        );
        assert_strict_partition(&dirty_sky);
        assert!(
            !dirty_sky.is_desired(sky_l4) && !dirty_sky.is_desired(sky_l3),
            "高空带外含脏块节点必须绕过地形带裁剪并继续细分"
        );

        let deep_l3 = LodCoord::new(3, ChunkCoord::new(0, -2, 0)); // y ∈ [-256, -128)
        let deep_l2 = LodCoord::new(2, ChunkCoord::new(0, -3, 0));
        let mut clean_deep = LodTree::default();
        clean_deep.update(view, |_| false, false);
        assert!(clean_deep.is_desired(deep_l3));

        let mut dirty_deep = LodTree::default();
        dirty_deep.update(
            view,
            |c| c == deep_l3 || c == deep_l2 || deep_l2.has_ancestor(c),
            false,
        );
        assert_strict_partition(&dirty_deep);
        assert!(
            !dirty_deep.is_desired(deep_l3),
            "深岩带外含脏块节点必须绕过地形带裁剪并继续细分"
        );
    }
}
