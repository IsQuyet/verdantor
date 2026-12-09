use std::collections::HashSet;

use voxel::ChunkCoord;

use crate::{
    collision::{CHUNK_SIZE_METERS, VOXEL_SIZE_METERS},
    lod::{LodCoord, MAX_LOD_LEVEL},
};

const DIRTY_NODE_WEIGHT: f32 = 1.75;
const OUT_FRUSTUM_WEIGHT: f32 = 0.5;
const SQRT_3: f32 = 1.732_050_8;
const TERRAIN_BAND_MIN_Y_M: f32 = -128.0;
const TERRAIN_BAND_MAX_Y_M: f32 = 255.0;

/// LOD 屏幕空间细分质量档位。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum LodQuality {
    Low,
    #[default]
    Medium,
    High,
}

impl LodQuality {
    /// 像素细分阈值（超过该值且存在子节点时裂开）。
    /// 按客户端默认 `45°` 垂直视场角（~`73°` 横向 FOV）标定，`Medium` 在 720p 正前方约等价 `151m/302m/605m/1209m` 清晰度。
    #[must_use]
    pub const fn tau_split_px(self) -> f32 {
        match self {
            Self::Low => 8.5,
            Self::Medium => 5.75,
            Self::High => 3.5,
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

#[derive(Debug, Clone, Copy)]
struct RootGridBounds {
    min: [i64; 3],
    max: [i64; 3],
    level: u8,
}

impl RootGridBounds {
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

struct EvalContext<'a, F> {
    camera_pos: [f32; 3],
    fwd: Option<[f32; 3]>,
    cos_cone: f32,
    focal_px: f32,
    min_l0_radius_m: f32,
    tau_split: f32,
    tau_merge: f32,
    prev_split: &'a HashSet<LodCoord>,
    has_dirty: F,
}

/// 自顶向下八叉树屏幕空间误差（SSE）LOD Cut 选择器。
///
/// 维护严格完备空间划分的叶子集合 `desired`（零重叠、零空洞）与双阈值滞回内部裂开节点集合。
#[derive(Default)]
pub struct LodTree {
    desired: HashSet<LodCoord>,
    desired_l0: HashSet<ChunkCoord>,
    split_nodes: HashSet<LodCoord>,
    scratch_desired: HashSet<LodCoord>,
    scratch_split: HashSet<LodCoord>,
    roots: Option<RootGridBounds>,
    last_mode: Option<(u8, LodQuality)>,
}

impl LodTree {
    /// 根据最新相机视图与脏块查询重新计算八叉树 Cut，返回目标叶子集合是否发生变更。
    pub fn update(
        &mut self,
        view: LodViewParams,
        has_dirty: impl Fn(LodCoord) -> bool,
        force_reset_hysteresis: bool,
    ) -> bool {
        let max_lod = view.max_lod.min(MAX_LOD_LEVEL);
        let mode_key = (max_lod, view.quality);
        if force_reset_hysteresis || self.last_mode != Some(mode_key) {
            self.split_nodes.clear();
            self.last_mode = Some(mode_key);
        }

        let bounds = compute_root_bounds(view, max_lod);
        self.roots = Some(bounds);

        self.scratch_desired.clear();
        self.scratch_split.clear();

        if max_lod == 0 {
            for rz in bounds.min[2]..=bounds.max[2] {
                for ry in bounds.min[1]..=bounds.max[1] {
                    for rx in bounds.min[0]..=bounds.max[0] {
                        self.scratch_desired
                            .insert(LodCoord::l0(ChunkCoord::new(rx, ry, rz)));
                    }
                }
            }
        } else {
            let half_fov_y = view.fov_y_rad.clamp(0.1, 2.8) * 0.5;
            let tan_half_y = half_fov_y.tan().max(1e-4);
            let focal_px = view.viewport_height_px.max(1.0) / (2.0 * tan_half_y);
            let cone_half_angle = (tan_half_y * 1.85).atan() + 0.14;
            let cos_cone = cone_half_angle
                .clamp(0.05, std::f32::consts::FRAC_PI_2)
                .cos();

            let ctx = EvalContext {
                camera_pos: view.camera_pos,
                fwd: normalize_dir(view.camera_forward),
                cos_cone,
                focal_px,
                min_l0_radius_m: view.min_l0_radius_m.max(0.0),
                tau_split: view.quality.tau_split_px(),
                tau_merge: view.quality.tau_merge_px(),
                prev_split: &self.split_nodes,
                has_dirty,
            };

            for rz in bounds.min[2]..=bounds.max[2] {
                for ry in bounds.min[1]..=bounds.max[1] {
                    for rx in bounds.min[0]..=bounds.max[0] {
                        cut_node(
                            LodCoord::new(max_lod, ChunkCoord::new(rx, ry, rz)),
                            &ctx,
                            &mut self.scratch_desired,
                            &mut self.scratch_split,
                        );
                    }
                }
            }
        }

        std::mem::swap(&mut self.split_nodes, &mut self.scratch_split);
        let changed = self.scratch_desired != self.desired;
        if changed {
            std::mem::swap(&mut self.desired, &mut self.scratch_desired);
            self.desired_l0.clear();
            self.desired_l0.extend(
                self.desired
                    .iter()
                    .filter(|l| l.level == 0)
                    .map(|l| l.coord),
            );
        }
        changed
    }

    pub fn clear(&mut self) {
        self.desired.clear();
        self.desired_l0.clear();
        self.split_nodes.clear();
        self.scratch_desired.clear();
        self.scratch_split.clear();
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

fn cut_node<F: Fn(LodCoord) -> bool>(
    node: LodCoord,
    ctx: &EvalContext<'_, F>,
    desired: &mut HashSet<LodCoord>,
    split_nodes: &mut HashSet<LodCoord>,
) {
    if node.level == 0 {
        desired.insert(node);
        return;
    }

    let size = node.size_meters();
    let min = [
        node.coord.x as f32 * size,
        node.coord.y as f32 * size,
        node.coord.z as f32 * size,
    ];
    let max = [min[0] + size, min[1] + size, min[2] + size];
    let d_min_raw = distance_point_to_aabb(ctx.camera_pos, min, max);

    let should_split = if d_min_raw <= ctx.min_l0_radius_m {
        true
    } else {
        let d_min = d_min_raw.max(0.5);
        let step_m = VOXEL_SIZE_METERS * (1_u32 << node.level) as f32;
        let dirty_weight = if (ctx.has_dirty)(node) {
            DIRTY_NODE_WEIGHT
        } else {
            1.0
        };
        let frustum_weight = node_frustum_weight(ctx, min, size);
        let sse_px = (step_m * dirty_weight * frustum_weight * ctx.focal_px) / d_min;
        if ctx.prev_split.contains(&node) {
            sse_px >= ctx.tau_merge
        } else {
            sse_px > ctx.tau_split
        }
    };

    if should_split {
        split_nodes.insert(node);
        for child in node.children() {
            cut_node(child, ctx, desired, split_nodes);
        }
    } else {
        desired.insert(node);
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

#[inline]
fn normalize_dir(v: [f32; 3]) -> Option<[f32; 3]> {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq < 1e-8 {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

#[inline]
fn node_frustum_weight<F>(ctx: &EvalContext<'_, F>, min: [f32; 3], size: f32) -> f32 {
    let Some(fwd) = ctx.fwd else {
        return 1.0;
    };
    let half = size * 0.5;
    let dx = (min[0] + half) - ctx.camera_pos[0];
    let dy = (min[1] + half) - ctx.camera_pos[1];
    let dz = (min[2] + half) - ctx.camera_pos[2];
    let dist_sq = dx * dx + dy * dy + dz * dz;
    let sphere_r = half * SQRT_3;
    let r_pad = sphere_r + 1.0;
    if dist_sq <= r_pad * r_pad {
        return 1.0;
    }
    let dist = dist_sq.sqrt();
    let cos_center = ((dx * fwd[0] + dy * fwd[1] + dz * fwd[2]) / dist).clamp(-1.0, 1.0);
    if cos_center >= ctx.cos_cone {
        return 1.0;
    }
    let sin_alpha = (sphere_r / dist).min(1.0);
    let cos_alpha = (1.0 - sin_alpha * sin_alpha).sqrt();
    let sin_center = (1.0 - cos_center * cos_center).max(0.0).sqrt();
    let cos_min_edge = cos_center * cos_alpha + sin_center * sin_alpha;
    if cos_min_edge >= ctx.cos_cone {
        1.0
    } else {
        OUT_FRUSTUM_WEIGHT
    }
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
        // 720p, 45° FOV 下 f_px ≈ 869.12。Medium: tau_split = 5.75, tau_merge = 4.3125。
        // L1 step_m = 1.0 => split 边界 d ≈ 151.2m, merge 边界 d ≈ 201.5m。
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

        // d = 170m (64 + 170 = 234m): sse ≈ 5.11 ∈ [4.3125, 5.75]，初次未裂开 -> 保持 L1。
        tree.update(make_view(234.0), |_| false, false);
        assert!(tree.is_desired(node), "滞回带内初次应保持未裂开 L1");

        // 向前跨入 d = 140m (204m): sse ≈ 6.21 > 5.75 -> 裂开为 L0。
        tree.update(make_view(204.0), |_| false, false);
        assert!(!tree.is_desired(node), "越过 tau_split 后必须裂开");
        assert!(tree.split_nodes.contains(&node));

        // 退回滞回带内部 d = 170m (234m) 并小幅抖动到 185m (249m, sse ≈ 4.70 >= 4.3125): 保持细分！
        tree.update(make_view(234.0), |_| false, false);
        assert!(!tree.is_desired(node), "退回滞回带内不得立刻合并");
        tree.update(make_view(249.0), |_| false, false);
        assert!(!tree.is_desired(node), "仍在 tau_merge 上方应维持细分");

        // 继续远离至 d = 215m (279m, sse ≈ 4.04 < 4.3125): 跌破 tau_merge 才合并回 L1！
        tree.update(make_view(279.0), |_| false, false);
        assert!(tree.is_desired(node), "跌破 tau_merge 后应合并回 L1");
    }

    #[test]
    fn frustum_relaxes_behind_camera_while_l0_floor_protects_feet_looking_up() {
        let mut tree = LodTree::default();
        // 玩家在 [8, 16, 8] 垂直抬头看天 (+Y)，前方正上方较远与脚下/背后对比。
        let up_view = LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 1.0, 0.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            min_l0_radius_m: 72.0,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        tree.update(up_view, |_| false, false);
        assert_strict_partition(&tree);

        // 抬头看天时脚下与身边 72m 内强制保底 L0。
        for cz in -2..=2 {
            for cx in -2..=2 {
                assert!(
                    tree.contains_l0(ChunkCoord::new(cx, 0, cz)),
                    "抬头看天时脚下周边 ({cx}, 0, {cz}) 必须保持 L0"
                );
            }
        }

        // 水平面朝 -Z 看，比较正前方 100m 与正背后 120m 的细致程度。
        let horiz_view = LodViewParams {
            camera_pos: [8.0, 16.0, 8.0],
            camera_forward: [0.0, 0.0, -1.0],
            fov_y_rad: std::f32::consts::FRAC_PI_4,
            viewport_height_px: 720.0,
            max_lod: 4,
            min_l0_radius_m: 72.0,
            quality: LodQuality::Medium,
            root_radius: 8,
        };
        tree.update(horiz_view, |_| false, false);
        // 前方 z ∈ [-112, -96] (d ≈ 104m < 151m): 应精细至 L0。
        assert!(tree.contains_l0(ChunkCoord::new(0, 0, -7)));
        // 背后 z ∈ [+128, +144] (d_min = 120m > 72m, 背后 0.5x -> sse ≈ 3.62 < 5.75): 不再保留 L0，由 L1 覆盖。
        assert!(!tree.contains_l0(ChunkCoord::new(0, 0, 8)));
        assert!(tree.is_desired(LodCoord::new(1, ChunkCoord::new(0, 0, 4))));
    }

    #[test]
    fn dirty_chunks_receive_175x_sse_weight_for_higher_detail_at_distance() {
        // 节点 L1(0, 0, -7) 在 z ∈ [-224, -192]。距相机 z=8 为 d = 200m -> 对干净节点 sse ≈ 4.35 < 5.75（保持 L1）；
        // 若该节点含脏块则加权 1.75x => sse ≈ 7.60 > 5.75（细分为 L0）！
        let target_l1 = LodCoord::new(1, ChunkCoord::new(0, 0, -7));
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
        assert!(
            clean_tree.is_desired(target_l1),
            "168m 处干净节点应停留在 L1"
        );

        let mut dirty_tree = LodTree::default();
        dirty_tree.update(
            view,
            |coord| target_l1.has_ancestor(coord) || coord == target_l1,
            false,
        );
        assert!(
            !dirty_tree.is_desired(target_l1),
            "168m 处含脏块节点经 1.75x 加权后必须继续细分"
        );
        for child in target_l1.children() {
            assert!(dirty_tree.is_desired(child));
        }
    }
}
