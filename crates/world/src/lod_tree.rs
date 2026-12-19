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

const CAMERA_ROOT_VERT_MARGIN_M: f32 = 64.0;

/// 驱动 `LodTree` 动态垂直根范围的内容/生成器汇总边界（零硬编码海拔带）。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LodContentBounds {
    /// 程序化地形生成器解析非均匀垂直区间 `[min_y_m, max_y_m)`（米）；`None` 表示纯均匀程序化背景。
    pub generator_y_m: Option<(f32, f32)>,
    /// 相机垂直视窗内稀疏编辑内容覆盖的垂直区间 `[min_y_m, max_y_m)`（米）；`None` 表示无编辑。
    pub edited_y_m: Option<(f32, f32)>,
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
    is_non_uniform: F,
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
    /// 根据最新相机视图更新相机局部 360° 旋转不变规范 Render Cut（无硬编码海拔带裁剪）。
    pub fn update(
        &mut self,
        view: LodViewParams,
        _has_dirty: impl Fn(LodCoord) -> bool,
    ) -> LodCutDiff {
        self.update_with_summary(view, LodContentBounds::default(), |_| true)
    }

    /// 基于生成器解析汇总与稀疏编辑内容汇总增量更新 360° 旋转不变规范 Render Cut，
    /// 消除硬编码海拔带限制与高空/深地垂直根栈膨胀，并返回精确增量变化集。
    pub fn update_with_summary(
        &mut self,
        view: LodViewParams,
        content: LodContentBounds,
        is_non_uniform: impl Fn(LodCoord) -> bool,
    ) -> LodCutDiff {
        let max_lod = view.max_lod.min(MAX_LOD_LEVEL);

        let bounds = compute_root_bounds(view, max_lod, content);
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
            tau_split: view.quality.tau_split_px(),
            is_non_uniform,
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

    fn update_existing_node<F: Fn(LodCoord) -> bool>(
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

    fn reconcile_2_to_1_balance<F: Fn(LodCoord) -> bool>(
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

    /// 返回当前根网格的垂直根坐标闭区间 `(min_ry, max_ry)`。
    #[must_use]
    pub fn root_y_span(&self) -> Option<(i64, i64)> {
        self.roots.map(|r| (r.min[1], r.max[1]))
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
fn is_clean_uniform<F: Fn(LodCoord) -> bool>(node: LodCoord, ctx: &EvalContext<F>) -> bool {
    !(ctx.is_non_uniform)(node)
}

#[inline]
fn node_should_split<F: Fn(LodCoord) -> bool>(node: LodCoord, ctx: &EvalContext<F>) -> bool {
    if !(ctx.is_non_uniform)(node) {
        return false;
    }
    let size = node.size_meters();
    let min = [
        node.coord.x as f32 * size,
        node.coord.y as f32 * size,
        node.coord.z as f32 * size,
    ];
    let max = [min[0] + size, min[1] + size, min[2] + size];
    let d_min = distance_point_to_aabb(ctx.camera_pos, min, max).max(0.5);
    let step_m = VOXEL_SIZE_METERS * (1_u32 << node.level) as f32;
    let sse_px = (step_m * ctx.focal_px) / d_min;
    sse_px > ctx.tau_split
}

fn compute_root_bounds(
    view: LodViewParams,
    max_lod: u8,
    content: LodContentBounds,
) -> RootGridBounds {
    let root_size_m = CHUNK_SIZE_METERS * (1_u32 << max_lod) as f32;
    let r = view.root_radius.max(0);
    let rcx = (view.camera_pos[0] / root_size_m).floor() as i64;
    let rcy = (view.camera_pos[1] / root_size_m).floor() as i64;
    let rcz = (view.camera_pos[2] / root_size_m).floor() as i64;
    let view_ry_min = rcy.saturating_sub(r);
    let view_ry_max = rcy.saturating_add(r);
    let (ry_min, ry_max) = if max_lod == 0 {
        (view_ry_min, view_ry_max)
    } else {
        let mut ry_min =
            ((view.camera_pos[1] - CAMERA_ROOT_VERT_MARGIN_M) / root_size_m).floor() as i64;
        let mut ry_max =
            (((view.camera_pos[1] + CAMERA_ROOT_VERT_MARGIN_M) / root_size_m).ceil() as i64 - 1)
                .max(ry_min);
        for (band_min_m, band_max_m) in [content.generator_y_m, content.edited_y_m]
            .into_iter()
            .flatten()
        {
            if !band_min_m.is_finite() || !band_max_m.is_finite() {
                continue;
            }
            let lo = band_min_m.min(band_max_m);
            let hi = band_min_m.max(band_max_m);
            let b_min = (lo / root_size_m).floor() as i64;
            let b_max = ((hi / root_size_m).ceil() as i64 - 1).max(b_min);
            if b_max >= view_ry_min && b_min <= view_ry_max {
                ry_min = ry_min.min(b_min.max(view_ry_min));
                ry_max = ry_max.max(b_max.min(view_ry_max));
            }
        }
        (
            ry_min.clamp(view_ry_min, view_ry_max),
            ry_max.clamp(view_ry_min, view_ry_max),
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
                        quality,
                        root_radius: r,
                    };
                    tree.update(view, |_| false);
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
        full_tree.update(full_view, |_| false);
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
        tree.update(make_view(origin), |_| false);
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
            tree.update(make_view(pos), |_| false);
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
        let initial = tree.update(view, |_| false);
        assert!(!initial.is_empty());
        assert_strict_partition(&tree);

        // 原地任意 90°/180°/360° 转动朝向，Cut 必须完全零变更。
        for fwd in dirs {
            view.camera_forward = fwd;
            let diff = tree.update(view, |_| false);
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
        wide_low_tree.update(wide_low_view, |_| false);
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
        strict_sse_tree.update(strict_view, |_| false);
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
            let diff = tree.update(view, |_| false);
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
        let content = LodContentBounds {
            generator_y_m: Some((gen_min_y, gen_max_y)),
            edited_y_m: None,
        };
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
        clean_tree.update_with_summary(view, content, |c| generator.lod_may_be_non_uniform(c));
        assert_strict_partition(&clean_tree);

        // 严格位于生成器非均匀带之下且无脏块时，绝不能继续拆出 L0/L1/L2 深岩空块。
        for &leaf in clean_tree.desired() {
            let max_y = (leaf.coord.y + 1) as f32 * leaf.size_meters();
            if max_y <= gen_min_y {
                assert!(
                    leaf.level >= 2,
                    "深岩带外节点 {leaf:?} (max_y={max_y} <= gen_min_y={gen_min_y}) 不得细化到 L1 以下"
                );
            }
        }

        // 若该深岩带内存在脏块，则必须允许继续细分以承载玩家编辑。
        let dirty_l3 = LodCoord::new(3, ChunkCoord::new(0, -2, 0));
        let dirty_l2 = LodCoord::new(2, ChunkCoord::new(0, -3, 0));
        let mut dirty_tree = LodTree::default();
        dirty_tree.update_with_summary(view, content, |c| {
            generator.lod_may_be_non_uniform(c)
                || c == dirty_l3
                || c == dirty_l2
                || dirty_l2.has_ancestor(c)
        });
        assert!(!dirty_tree.is_desired(dirty_l3));
    }

    #[test]
    fn dirty_chunks_use_uniform_1x_sse_and_bypass_terrain_band_pruning() {
        let generator =
            crate::worldgen::TerrainGenerator::new(crate::worldgen::TerrainConfig::default());
        let content = LodContentBounds {
            generator_y_m: Some(generator.non_uniform_y_bounds_m()),
            edited_y_m: None,
        };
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
        clean_tree.update_with_summary(view, content, |c| generator.lod_may_be_non_uniform(c));
        assert!(clean_tree.is_desired(far_l1), "200m 处干净节点应停留在 L1");

        let mut dirty_tree = LodTree::default();
        dirty_tree.update_with_summary(view, content, |coord| {
            generator.lod_may_be_non_uniform(coord) || far_l1.has_ancestor(coord) || coord == far_l1
        });
        assert_strict_partition(&dirty_tree);
        assert!(
            dirty_tree.is_desired(far_l1),
            "200m 处含脏块节点应与干净节点使用相同 1.0x SSE 阈值停留在 L1"
        );
        assert_eq!(clean_tree.desired(), dirty_tree.desired());

        // (b) 生成器带外（高空塔楼 & 深岩矿井）含脏块时必须绕过带外裁剪并继续细分。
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
        let mut clean_sky = LodTree::default();
        clean_sky.update_with_summary(sky_view, content, |c| generator.lod_may_be_non_uniform(c));
        assert_strict_partition(&clean_sky);
        assert!(
            clean_sky.is_desired(sky_l4),
            "高空带外无脏块 L4(0,1,0) 应被均匀汇总裁剪停留在 L4"
        );

        let mut dirty_sky = LodTree::default();
        dirty_sky.update_with_summary(
            sky_view,
            LodContentBounds {
                generator_y_m: content.generator_y_m,
                edited_y_m: Some((256.0, 384.0)),
            },
            |c| {
                generator.lod_may_be_non_uniform(c)
                    || c == sky_l4
                    || c == sky_l3
                    || sky_l3.has_ancestor(c)
            },
        );
        assert_strict_partition(&dirty_sky);
        assert!(
            !dirty_sky.is_desired(sky_l4) && !dirty_sky.is_desired(sky_l3),
            "高空带外含脏块节点必须绕过均匀汇总裁剪并继续细分"
        );

        let deep_l3 = LodCoord::new(3, ChunkCoord::new(0, -2, 0)); // y ∈ [-256, -128)
        let deep_l2 = LodCoord::new(2, ChunkCoord::new(0, -3, 0));
        let mut clean_deep = LodTree::default();
        clean_deep.update_with_summary(view, content, |c| generator.lod_may_be_non_uniform(c));
        assert!(clean_deep.is_desired(deep_l3));

        let mut dirty_deep = LodTree::default();
        dirty_deep.update_with_summary(
            view,
            LodContentBounds {
                generator_y_m: content.generator_y_m,
                edited_y_m: Some((-256.0, -128.0)),
            },
            |c| {
                generator.lod_may_be_non_uniform(c)
                    || c == deep_l3
                    || c == deep_l2
                    || deep_l2.has_ancestor(c)
            },
        );
        assert_strict_partition(&dirty_deep);
        assert!(
            !dirty_deep.is_desired(deep_l3),
            "深岩带外含脏块节点必须绕过均匀汇总裁剪并继续细分"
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
        let content = LodContentBounds {
            generator_y_m: Some(generator.non_uniform_y_bounds_m()),
            edited_y_m: None,
        };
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
        tree.update_with_summary(view, content, |c| generator.lod_may_be_non_uniform(c));
        assert_strict_partition(&tree);

        // 所有非均匀节点与同级/父级邻接面均满足 2:1 平衡且 transition_spec 一致。
        for &leaf in tree.desired() {
            if leaf.level == 0 || !generator.lod_may_be_non_uniform(leaf) {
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
            let edited_chunks: Vec<LodCoord> = island_l0_base
                .iter()
                .map(|c| LodCoord::l0(ChunkCoord::new(c.x, c.y + l0_shift_y, c.z)))
                .collect();
            let view = LodViewParams {
                camera_pos: [
                    base_view.camera_pos[0],
                    base_view.camera_pos[1] + y_shift_m,
                    base_view.camera_pos[2],
                ],
                ..base_view
            };
            let content = LodContentBounds {
                generator_y_m: gen_band,
                edited_y_m: Some((0.0 + y_shift_m, 32.0 + y_shift_m)),
            };
            let mut tree = LodTree::default();
            tree.update_with_summary(view, content, |node| {
                edited_chunks.iter().any(|l0| l0.has_ancestor(node))
            });
            assert_strict_partition(&tree);
            tree
        };

        let ground_island = build_island_tree(0, None);
        // 高空 +4111.5m 即使同时带有默认地表 generator_y_m([-63m, +16.3m])，由于超出 2048m 垂直视窗，
        // 也绝不膨胀成 18 层根栈，而是与地面基准完全一致的 2 层根栈（578 根 vs 旧版 5202 根）。
        let sky_island = build_island_tree(16, Some(default_gen.non_uniform_y_bounds_m()));
        let deep_bunker = build_island_tree(-4, None);

        assert_eq!(ground_island.root_y_span(), Some((-1, 0)));
        assert_eq!(sky_island.root_y_span(), Some((15, 16)));
        assert_eq!(deep_bunker.root_y_span(), Some((-5, -4)));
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
            let edited = LodCoord::l0(ChunkCoord::new(0, cy, 0));
            let view = LodViewParams {
                camera_pos: [8.0, exact_y, 8.0],
                ..base_view
            };
            let mut tree = LodTree::default();
            tree.update_with_summary(
                view,
                LodContentBounds {
                    generator_y_m: (exact_y > 0.0).then(|| default_gen.non_uniform_y_bounds_m()),
                    edited_y_m: Some((cy as f32 * 16.0, (cy + 1) as f32 * 16.0)),
                },
                |node| edited.has_ancestor(node),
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
}
