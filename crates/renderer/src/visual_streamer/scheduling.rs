//! 视图与后台任务调度子系统：独占管理视图参数、`LodTree`、区域分类缓存、生成/构网队列、在途凭证与网格 LRU 缓存。

use std::{cell::RefCell, sync::Arc};

use bevy::math::{Quat, Vec3};
use bevy::platform::collections::{HashMap, HashSet};

use mesher::TransitionSpec;
use voxel::{CHUNK_SIZE_METERS, ChunkCoord, LodCoord, RegionClass};
use worldgen::TerrainGenerator;

use super::{
    delivery::CoarsenPriority,
    delivery_key::DeliveryKey,
    distance_sq,
    scheduler::PendingLodQueue,
    volume_state::{ActiveBox, NodeVolumeTag, VISUAL_SURFACE_DETAIL_BAND_VOXELS},
};
use crate::{
    lod_tree::{
        FastHashMap, LodContentBounds, LodCutDiff, LodQuality, LodSplitPolicy, LodTree,
        LodViewParams, MIN_ADAPTIVE_ERROR_SCALE, RootGridBounds,
    },
    mesh_cache::{
        CachedMesh, DEFAULT_MESH_LRU_MAX_BYTES, DEFAULT_MESH_LRU_MAX_ENTRIES, L0GeometryStamp,
        MeshLruCache,
    },
    mesh_pack::PackedTerrainMesh,
};

/// 调度优先级排序使用的轻量级视锥体（与 `LodTree` 360° 规范切面完全正交）。
///
/// 由 6 个相对 `origin_chunk` 原点的归一化内向平面 `[nx, ny, nz, d]` 构成，
/// 节点判定时按节点 AABB 投影半径额外外扩 1 个节点边长，确保贴近视锥边缘的过渡邻居同处高优层。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulingFrustum {
    /// 平面方程与相机局部坐标所属的区块原点锚点（对应浮动原点 `rebase_origin`）。
    pub origin_chunk: ChunkCoord,
    /// 相机在 `origin_chunk` 局部空间下的米制位置。
    pub camera_pos_rel: [f32; 3],
    /// 相机归一化前向向量。
    pub forward: [f32; 3],
    /// 6 个归一化内向视锥平面 `[nx, ny, nz, d]`（左、右、下、上、近、远）。
    pub planes: [[f32; 4]; 6],
}

/// 视锥朝向变化阈值（`5°` 余弦值，超过则触发调度优先级重排）。
const FRUSTUM_ROT_COS_THRESHOLD: f32 = 0.996_194_7;
/// 视锥位置与裁剪面截距变化阈值（`1.5m`）。
const FRUSTUM_POS_THRESHOLD_M: f32 = 1.5;
/// 视锥位置变化阈值平方（`1.5m^2`）。
const FRUSTUM_POS_THRESHOLD_SQ: f32 = FRUSTUM_POS_THRESHOLD_M * FRUSTUM_POS_THRESHOLD_M;

impl SchedulingFrustum {
    /// 基于浮动原点锚点、相对位置、旋转与透视参数构造轻量调度视锥。
    #[must_use]
    pub fn from_perspective(
        origin_chunk: ChunkCoord,
        camera_pos_rel: [f32; 3],
        rotation: Quat,
        fov_y_rad: f32,
        aspect_ratio: f32,
        near: f32,
        far: f32,
    ) -> Option<Self> {
        if !camera_pos_rel.iter().all(|v| v.is_finite())
            || !rotation.is_finite()
            || !fov_y_rad.is_finite()
            || fov_y_rad <= 0.0
            || fov_y_rad >= std::f32::consts::PI
            || !aspect_ratio.is_finite()
            || aspect_ratio <= 0.0
            || !near.is_finite()
            || !far.is_finite()
            || near <= 0.0
            || far <= near
        {
            return None;
        }
        let rot = rotation.normalize();
        let pos = Vec3::from_array(camera_pos_rel);
        let forward = (rot * -Vec3::Z).normalize_or_zero();
        let right = (rot * Vec3::X).normalize_or_zero();
        let up = (rot * Vec3::Y).normalize_or_zero();
        if forward == Vec3::ZERO || right == Vec3::ZERO || up == Vec3::ZERO {
            return None;
        }
        let tan_half_y = (0.5 * fov_y_rad).tan();
        let tan_half_x = tan_half_y * aspect_ratio;

        let make_plane = |normal: Vec3, point: Vec3| -> [f32; 4] {
            let n = normal.normalize();
            [n.x, n.y, n.z, -n.dot(point)]
        };

        let planes = [
            make_plane(forward * tan_half_x + right, pos),
            make_plane(forward * tan_half_x - right, pos),
            make_plane(forward * tan_half_y + up, pos),
            make_plane(forward * tan_half_y - up, pos),
            make_plane(forward, pos + forward * near),
            make_plane(-forward, pos + forward * far),
        ];

        Some(Self {
            origin_chunk,
            camera_pos_rel,
            forward: forward.to_array(),
            planes,
        })
    }

    /// 判定 LOD 节点是否命中外扩后的调度视锥（按节点 AABB 投影半径额外放宽 1 个节点边长）。
    #[inline]
    #[must_use]
    pub fn contains_lod(&self, lod: LodCoord) -> bool {
        let shift = u32::from(lod.level);
        let scale_chunks = 1_i128 << shift;
        let half_m = 0.5 * CHUNK_SIZE_METERS * scale_chunks as f32;
        let edge_m = 2.0 * half_m;
        let min_cx = (i128::from(lod.coord.x) << shift) - i128::from(self.origin_chunk.x);
        let min_cy = (i128::from(lod.coord.y) << shift) - i128::from(self.origin_chunk.y);
        let min_cz = (i128::from(lod.coord.z) << shift) - i128::from(self.origin_chunk.z);
        let cx = min_cx as f32 * CHUNK_SIZE_METERS + half_m;
        let cy = min_cy as f32 * CHUNK_SIZE_METERS + half_m;
        let cz = min_cz as f32 * CHUNK_SIZE_METERS + half_m;
        for &[nx, ny, nz, d] in &self.planes {
            let support = half_m * (nx.abs() + ny.abs() + nz.abs()) + edge_m;
            if nx * cx + ny * cy + nz * cz + d < -support {
                return false;
            }
        }
        true
    }

    /// 返回 LOD 节点对应的视锥优先级分层：`0` = 命中外扩视锥，`1` = 视锥外。
    #[inline]
    #[must_use]
    pub fn tier_for_lod(&self, lod: LodCoord) -> u8 {
        u8::from(!self.contains_lod(lod))
    }

    /// 返回 L0 区块对应的视锥优先级分层：`0` = 命中外扩视锥，`1` = 视锥外。
    #[inline]
    #[must_use]
    pub fn tier_for_chunk(&self, coord: ChunkCoord) -> u8 {
        self.tier_for_lod(LodCoord::l0(coord))
    }

    /// 判断新视锥相对当前视锥是否超过朝向（`> 5°`）、裁剪面截距或焦点位移阈值。
    #[inline]
    #[must_use]
    pub(super) fn exceeds_update_threshold(&self, next: &Self) -> bool {
        let origin_dx = (i128::from(next.origin_chunk.x) - i128::from(self.origin_chunk.x)) as f32
            * CHUNK_SIZE_METERS;
        let origin_dy = (i128::from(next.origin_chunk.y) - i128::from(self.origin_chunk.y)) as f32
            * CHUNK_SIZE_METERS;
        let origin_dz = (i128::from(next.origin_chunk.z) - i128::from(self.origin_chunk.z)) as f32
            * CHUNK_SIZE_METERS;
        let dx = next.camera_pos_rel[0] + origin_dx - self.camera_pos_rel[0];
        let dy = next.camera_pos_rel[1] + origin_dy - self.camera_pos_rel[1];
        let dz = next.camera_pos_rel[2] + origin_dz - self.camera_pos_rel[2];
        let move_dist_sq = dx * dx + dy * dy + dz * dz;
        if move_dist_sq >= FRUSTUM_POS_THRESHOLD_SQ {
            return true;
        }
        let world_focus = |f: &Self| -> [i128; 3] {
            [
                i128::from(f.origin_chunk.x)
                    + (f.camera_pos_rel[0] / CHUNK_SIZE_METERS).floor() as i128,
                i128::from(f.origin_chunk.y)
                    + (f.camera_pos_rel[1] / CHUNK_SIZE_METERS).floor() as i128,
                i128::from(f.origin_chunk.z)
                    + (f.camera_pos_rel[2] / CHUNK_SIZE_METERS).floor() as i128,
            ]
        };
        if world_focus(self) != world_focus(next) {
            return true;
        }
        let mut min_dot = self.forward[0] * next.forward[0]
            + self.forward[1] * next.forward[1]
            + self.forward[2] * next.forward[2];
        // 以各自相机局部位置为参考点计算平面截距（即对 near/far 为 -near / -far），
        // 避免大距离或浮动原点重基准下因微旋转杠杆放大造成误判，同时精确捕获 near/far 变化。
        let plane_cam_intercept = |p: &[f32; 4], cam: &[f32; 3]| -> f32 {
            p[3] + p[0] * cam[0] + p[1] * cam[1] + p[2] * cam[2]
        };
        for (p, n) in self.planes.iter().zip(next.planes.iter()) {
            let d = p[0] * n[0] + p[1] * n[1] + p[2] * n[2];
            if d < min_dot {
                min_dot = d;
            }
            let self_d = plane_cam_intercept(p, &self.camera_pos_rel);
            let next_d = plane_cam_intercept(n, &next.camera_pos_rel);
            if (self_d - next_d).abs() > FRUSTUM_POS_THRESHOLD_M {
                return true;
            }
        }
        min_dot < FRUSTUM_ROT_COS_THRESHOLD
    }
}

/// 正在后台执行的视觉 `L0` 单飞构网任务凭证。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct InFlightL0Mesh {
    pub(super) ticket: u64,
    pub(super) key: DeliveryKey,
}

/// 正在后台执行的粗尺度（`L1..=L4`）构网任务凭证。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct InFlightLodMesh {
    pub(super) ticket: u64,
    pub(super) key: DeliveryKey,
    pub(super) is_coarsening: bool,
}

const NODE_CLASS_CACHE_HALF_CAP: usize = 65_536;

#[derive(Default)]
struct NodeClassCache {
    hot: FastHashMap<LodCoord, RegionClass>,
    warm: FastHashMap<LodCoord, RegionClass>,
    macro_hot: FastHashMap<LodCoord, (u32, RegionClass)>,
    macro_warm: FastHashMap<LodCoord, (u32, RegionClass)>,
    last_roots: Option<RootGridBounds>,
}

impl NodeClassCache {
    #[inline]
    fn classify_lod_node(&mut self, generator: &TerrainGenerator, node: LodCoord) -> RegionClass {
        if let Some(&class) = self.hot.get(&node) {
            return class;
        }
        if let Some(class) = generator.try_classify_lod_node_analytic(node) {
            return class;
        }
        if let Some(class) = self.warm.remove(&node) {
            self.insert(node, class);
            return class;
        }
        let class = generator.classify_lod_node_local(node);
        self.insert(node, class);
        class
    }

    #[inline]
    fn classify_macro_lod_node_with_band(
        &mut self,
        generator: &TerrainGenerator,
        node: LodCoord,
        band_voxels: f32,
    ) -> RegionClass {
        let band_bits = band_voxels.to_bits();
        if let Some(&(b, class)) = self.macro_hot.get(&node)
            && b == band_bits
        {
            return class;
        }
        if let Some(class) =
            generator.try_classify_macro_lod_node_analytic_with_band(node, band_voxels)
        {
            return class;
        }
        if let Some(&(b, class)) = self.macro_warm.get(&node)
            && b == band_bits
        {
            self.macro_warm.remove(&node);
            self.insert_macro(node, band_bits, class);
            return class;
        }
        let class = generator.classify_macro_lod_node_local_with_band(node, band_voxels);
        self.insert_macro(node, band_bits, class);
        class
    }

    #[inline]
    fn insert(&mut self, node: LodCoord, class: RegionClass) {
        if self.hot.len() >= NODE_CLASS_CACHE_HALF_CAP {
            self.warm = std::mem::take(&mut self.hot);
        }
        self.hot.insert(node, class);
    }

    #[inline]
    fn insert_macro(&mut self, node: LodCoord, band_bits: u32, class: RegionClass) {
        if self.macro_hot.len() >= NODE_CLASS_CACHE_HALF_CAP {
            self.macro_warm = std::mem::take(&mut self.macro_hot);
        }
        self.macro_hot.insert(node, (band_bits, class));
    }

    fn sync_roots(&mut self, roots: Option<RootGridBounds>) {
        if self.last_roots == roots {
            return;
        }
        self.last_roots = roots;
        match roots {
            None => {
                self.hot.clear();
                self.warm.clear();
                self.macro_hot.clear();
                self.macro_warm.clear();
            }
            Some(bounds) => {
                self.hot
                    .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
                self.warm
                    .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
                self.macro_hot
                    .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
                self.macro_warm
                    .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
            }
        }
    }

    fn clear(&mut self) {
        self.hot.clear();
        self.warm.clear();
        self.macro_hot.clear();
        self.macro_warm.clear();
        self.last_roots = None;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingGenEntry {
    frustum_tier: u8,
    dist2: i128,
    coord: ChunkCoord,
}

impl Ord for PendingGenEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .frustum_tier
            .cmp(&self.frustum_tier)
            .then_with(|| other.dist2.cmp(&self.dist2))
    }
}

impl PartialOrd for PendingGenEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn gen_sift_up(
    heap: &mut [PendingGenEntry],
    pos: &mut HashMap<ChunkCoord, usize>,
    mut idx: usize,
) -> bool {
    let mut moved = false;
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        if heap[idx] > heap[parent] {
            heap.swap(idx, parent);
            pos.insert(heap[idx].coord, idx);
            idx = parent;
            moved = true;
        } else {
            break;
        }
    }
    pos.insert(heap[idx].coord, idx);
    moved
}

fn gen_sift_down(
    heap: &mut [PendingGenEntry],
    pos: &mut HashMap<ChunkCoord, usize>,
    mut idx: usize,
) {
    let len = heap.len();
    loop {
        let left = idx * 2 + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let best = if right < len && heap[right] > heap[left] {
            right
        } else {
            left
        };
        if heap[best] > heap[idx] {
            heap.swap(idx, best);
            pos.insert(heap[idx].coord, idx);
            idx = best;
        } else {
            break;
        }
    }
    pos.insert(heap[idx].coord, idx);
}

fn gen_heapify(heap: &mut [PendingGenEntry], pos: &mut HashMap<ChunkCoord, usize>) {
    for (i, entry) in heap.iter().enumerate() {
        pos.insert(entry.coord, i);
    }
    if heap.len() > 1 {
        for i in (0..heap.len() / 2).rev() {
            gen_sift_down(heap, pos, i);
        }
    }
}

/// 索引化 L0 加载/生成最小距离优先堆（零墓碑、O(log N) 入队与删除）。
#[derive(Default)]
struct PendingGenQueue {
    heap: Vec<PendingGenEntry>,
    pos: HashMap<ChunkCoord, usize>,
    heap_focus: ChunkCoord,
    heap_dirty: bool,
}

impl PendingGenQueue {
    #[inline]
    fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.pos.len()
    }

    fn clear(&mut self, focus: ChunkCoord) {
        self.heap.clear();
        self.pos.clear();
        self.heap_focus = focus;
        self.heap_dirty = false;
    }

    fn push(
        &mut self,
        coord: ChunkCoord,
        focus: ChunkCoord,
        frustum: Option<&SchedulingFrustum>,
    ) -> bool {
        if self.pos.contains_key(&coord) {
            return false;
        }
        if self.heap.is_empty() {
            self.heap_focus = focus;
            self.heap_dirty = false;
        } else if self.heap_focus != focus {
            self.heap_dirty = true;
        }
        let idx = self.heap.len();
        self.heap.push(PendingGenEntry {
            frustum_tier: frustum.map_or(0, |f| f.tier_for_chunk(coord)),
            dist2: distance_sq(focus, coord),
            coord,
        });
        if self.heap_dirty {
            self.pos.insert(coord, idx);
        } else {
            gen_sift_up(&mut self.heap, &mut self.pos, idx);
        }
        true
    }

    fn remove(&mut self, coord: ChunkCoord) -> bool {
        let Some(idx) = self.pos.remove(&coord) else {
            return false;
        };
        let _ = self.heap.swap_remove(idx);
        if idx < self.heap.len() {
            if self.heap_dirty {
                self.pos.insert(self.heap[idx].coord, idx);
            } else if !gen_sift_up(&mut self.heap, &mut self.pos, idx) {
                gen_sift_down(&mut self.heap, &mut self.pos, idx);
            }
        }
        if self.heap.is_empty() {
            self.heap_dirty = false;
        }
        true
    }

    #[inline]
    fn mark_dirty(&mut self) {
        if !self.heap.is_empty() {
            self.heap_dirty = true;
        }
    }

    #[inline]
    fn note_focus(&mut self, focus: ChunkCoord) {
        if !self.heap.is_empty() && self.heap_focus != focus {
            self.heap_dirty = true;
        }
    }

    fn pop(
        &mut self,
        focus: ChunkCoord,
        frustum: Option<&SchedulingFrustum>,
    ) -> Option<ChunkCoord> {
        if self.heap.is_empty() {
            self.heap_focus = focus;
            self.heap_dirty = false;
            return None;
        }
        if self.heap_dirty || self.heap_focus != focus {
            for entry in &mut self.heap {
                entry.frustum_tier = frustum.map_or(0, |f| f.tier_for_chunk(entry.coord));
                entry.dist2 = distance_sq(focus, entry.coord);
            }
            gen_heapify(&mut self.heap, &mut self.pos);
            self.heap_focus = focus;
            self.heap_dirty = false;
        }
        let root = self.heap.swap_remove(0);
        self.pos.remove(&root.coord);
        if !self.heap.is_empty() {
            gen_sift_down(&mut self.heap, &mut self.pos, 0);
        }
        Some(root.coord)
    }

    fn retain(
        &mut self,
        focus: ChunkCoord,
        frustum: Option<&SchedulingFrustum>,
        mut keep: impl FnMut(ChunkCoord) -> bool,
    ) {
        if self.heap.is_empty() {
            self.heap_focus = focus;
            self.heap_dirty = false;
            return;
        }
        let pos = &mut self.pos;
        self.heap.retain_mut(|entry| {
            let c = entry.coord;
            if keep(c) {
                entry.frustum_tier = frustum.map_or(0, |f| f.tier_for_chunk(c));
                entry.dist2 = distance_sq(focus, c);
                true
            } else {
                pos.remove(&c);
                false
            }
        });
        gen_heapify(&mut self.heap, &mut self.pos);
        self.heap_focus = focus;
        self.heap_dirty = false;
    }
}

/// 粗节点自适应误差缩放缓存条目上限（防止极端长途漫游无界增长）。
const COARSE_ERROR_SCALE_MAX_ENTRIES: usize = 32_768;

/// 视图参数、后台异步队列与网格 LRU 缓存状态机（全部字段严格私有）。
pub(super) struct ViewScheduler {
    view: Option<LodViewParams>,
    frustum: Option<SchedulingFrustum>,
    focus_chunk: ChunkCoord,
    active_box: Option<ActiveBox>,
    lod_quality: LodQuality,
    lod_tree: LodTree,
    node_class_cache: RefCell<NodeClassCache>,
    coarse_error_scales: HashMap<LodCoord, f32>,
    hiz_suppressed_coarse: HashSet<LodCoord>,
    hiz_policy_dirty: bool,
    hiz_cleared_on_edit: Vec<LodCoord>,
    hysteresis_l0: HashSet<ChunkCoord>,
    pending_gen: PendingGenQueue,
    in_flight_gen: HashMap<ChunkCoord, (u64, NodeVolumeTag)>,
    needs_mesh: HashSet<ChunkCoord>,
    ready_mesh: HashSet<ChunkCoord>,
    ready_mesh_scratch: Vec<(u8, i128, ChunkCoord)>,
    in_flight_mesh: HashMap<ChunkCoord, InFlightL0Mesh>,
    pending_lod: PendingLodQueue,
    pending_lod_sorted_focus: Option<ChunkCoord>,
    pending_lod_reclassify_dirty: bool,
    in_flight_lod: HashMap<LodCoord, InFlightLodMesh>,
    next_ticket: u64,
    next_lod_prefer_coarsen: bool,
    mesh_cache: MeshLruCache,
}

impl ViewScheduler {
    pub(super) fn new() -> Self {
        Self {
            view: None,
            frustum: None,
            focus_chunk: ChunkCoord::default(),
            active_box: None,
            lod_quality: LodQuality::default(),
            lod_tree: LodTree::default(),
            node_class_cache: RefCell::new(NodeClassCache::default()),
            coarse_error_scales: HashMap::new(),
            hiz_suppressed_coarse: HashSet::new(),
            hiz_policy_dirty: false,
            hiz_cleared_on_edit: Vec::new(),
            hysteresis_l0: HashSet::new(),
            pending_gen: PendingGenQueue::default(),
            in_flight_gen: HashMap::new(),
            needs_mesh: HashSet::new(),
            ready_mesh: HashSet::new(),
            ready_mesh_scratch: Vec::new(),
            in_flight_mesh: HashMap::new(),
            pending_lod: PendingLodQueue::default(),
            pending_lod_sorted_focus: None,
            pending_lod_reclassify_dirty: false,
            in_flight_lod: HashMap::new(),
            next_ticket: 0,
            next_lod_prefer_coarsen: true,
            mesh_cache: MeshLruCache::new(DEFAULT_MESH_LRU_MAX_ENTRIES, DEFAULT_MESH_LRU_MAX_BYTES),
        }
    }

    pub(super) fn clear(&mut self) {
        self.view = None;
        self.frustum = None;
        self.active_box = None;
        self.lod_tree.clear();
        self.node_class_cache.borrow_mut().clear();
        self.coarse_error_scales.clear();
        self.hiz_suppressed_coarse.clear();
        self.hiz_policy_dirty = false;
        self.hiz_cleared_on_edit.clear();
        self.hysteresis_l0.clear();
        self.pending_gen.clear(self.focus_chunk);
        self.in_flight_gen.clear();
        self.needs_mesh.clear();
        self.ready_mesh.clear();
        self.ready_mesh_scratch.clear();
        self.in_flight_mesh.clear();
        self.pending_lod.clear();
        self.pending_lod_sorted_focus = None;
        self.pending_lod_reclassify_dirty = false;
        self.in_flight_lod.clear();
        self.next_lod_prefer_coarsen = true;
        self.mesh_cache.clear();
    }

    #[inline]
    pub(super) fn view(&self) -> Option<LodViewParams> {
        self.view
    }

    #[inline]
    pub(super) fn set_view(&mut self, view: LodViewParams) {
        self.view = Some(view);
    }

    #[inline]
    pub(super) const fn frustum(&self) -> Option<SchedulingFrustum> {
        self.frustum
    }

    #[inline]
    pub(super) fn set_frustum(&mut self, frustum: Option<SchedulingFrustum>) {
        self.frustum = frustum;
    }

    #[inline]
    pub(super) fn mark_frustum_dirty(&mut self) {
        self.pending_gen.mark_dirty();
        if !self.pending_lod.is_empty() {
            self.pending_lod_reclassify_dirty = true;
        }
    }

    #[inline]
    pub(super) fn mark_pending_lod_reclassify_dirty(&mut self) {
        if !self.pending_lod.is_empty() {
            self.pending_lod_reclassify_dirty = true;
        }
    }

    #[inline]
    pub(super) fn focus_chunk(&self) -> ChunkCoord {
        self.focus_chunk
    }

    #[inline]
    pub(super) fn set_focus_chunk(&mut self, focus: ChunkCoord) {
        self.focus_chunk = focus;
    }

    #[inline]
    pub(super) const fn active_box(&self) -> Option<ActiveBox> {
        self.active_box
    }

    #[inline]
    pub(super) fn set_active_box(&mut self, active_box: ActiveBox) {
        self.active_box = Some(active_box);
    }

    #[inline]
    pub(super) const fn lod_quality(&self) -> LodQuality {
        self.lod_quality
    }

    #[inline]
    pub(super) fn set_lod_quality(&mut self, quality: LodQuality) {
        self.lod_quality = quality;
    }

    #[inline]
    pub(super) fn lod_tree(&self) -> &LodTree {
        &self.lod_tree
    }

    #[inline]
    pub(super) fn classify_lod_node(
        &self,
        generator: &TerrainGenerator,
        node: LodCoord,
    ) -> RegionClass {
        self.node_class_cache
            .borrow_mut()
            .classify_lod_node(generator, node)
    }

    #[inline]
    pub(super) fn classify_macro_lod_node_with_band(
        &self,
        generator: &TerrainGenerator,
        node: LodCoord,
        band_voxels: f32,
    ) -> RegionClass {
        self.node_class_cache
            .borrow_mut()
            .classify_macro_lod_node_with_band(generator, node, band_voxels)
    }

    #[inline]
    pub(super) fn coarse_error_scale(&self, lod: LodCoord) -> f32 {
        self.coarse_error_scales.get(&lod).copied().unwrap_or(1.0)
    }

    pub(super) fn record_coarse_error_scale(&mut self, lod: LodCoord, scale: f32) {
        if lod.level == 0 || !scale.is_finite() || scale >= 1.0 {
            self.coarse_error_scales.remove(&lod);
            return;
        }
        let clamped = scale.clamp(MIN_ADAPTIVE_ERROR_SCALE, 1.0);
        if clamped >= 1.0 {
            self.coarse_error_scales.remove(&lod);
            return;
        }
        if self.coarse_error_scales.len() >= COARSE_ERROR_SCALE_MAX_ENTRIES
            && !self.coarse_error_scales.contains_key(&lod)
        {
            if let Some(roots) = self.lod_tree.root_bounds() {
                self.coarse_error_scales
                    .retain(|&n, _| roots.overlaps_lod_with_l0_margin(n, 1));
            }
            if self.coarse_error_scales.len() >= COARSE_ERROR_SCALE_MAX_ENTRIES {
                self.coarse_error_scales.clear();
            }
        }
        self.coarse_error_scales.insert(lod, clamped);
    }

    pub(super) fn invalidate_coarse_error_scale_and_ancestors(&mut self, lod: LodCoord) {
        let mut cur = lod;
        loop {
            if cur.level > 0 {
                self.coarse_error_scales.remove(&cur);
            }
            if cur.level >= voxel::MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
    }

    pub(super) fn set_hiz_suppressed_coarse(
        &mut self,
        suppressed: &std::collections::HashSet<LodCoord>,
    ) {
        if self.hiz_suppressed_coarse.len() == suppressed.len()
            && suppressed
                .iter()
                .all(|node| self.hiz_suppressed_coarse.contains(node))
        {
            return;
        }
        self.hiz_suppressed_coarse.clear();
        self.hiz_suppressed_coarse
            .extend(suppressed.iter().copied());
        self.hiz_policy_dirty = true;
    }

    #[inline]
    pub(super) fn take_hiz_policy_dirty(&mut self) -> bool {
        std::mem::take(&mut self.hiz_policy_dirty)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_hiz_suppressed(&self, node: LodCoord) -> bool {
        node.level > 0 && self.hiz_suppressed_coarse.contains(&node)
    }

    pub(super) fn clear_hiz_suppressed_and_ancestors(&mut self, lod: LodCoord) {
        let mut cur = lod;
        loop {
            if cur.level > 0 && self.hiz_suppressed_coarse.remove(&cur) {
                self.hiz_policy_dirty = true;
                self.hiz_cleared_on_edit.push(cur);
            }
            if cur.level >= voxel::MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
        }
    }

    #[inline]
    pub(super) fn take_hiz_cleared_on_edit(&mut self) -> Vec<LodCoord> {
        std::mem::take(&mut self.hiz_cleared_on_edit)
    }

    pub(super) fn update_lod_tree(
        &mut self,
        view: LodViewParams,
        content: LodContentBounds,
        generator: &TerrainGenerator,
        has_dirty: impl Fn(LodCoord) -> bool,
    ) -> LodCutDiff {
        let prev_roots = self.lod_tree.root_bounds();
        let mut class_cache = self.node_class_cache.borrow_mut();
        let coarse_error_scales = &self.coarse_error_scales;
        let hiz_suppressed_coarse = &self.hiz_suppressed_coarse;
        let active_box = self
            .active_box
            .unwrap_or_else(|| ActiveBox::from_anchor(view.focus_chunk()));
        let diff = self.lod_tree.update_with_policy(
            view,
            content,
            |node, _, _| {
                if has_dirty(node) {
                    RegionClass::MaybeSurface
                } else if active_box.intersects_lod(node) {
                    class_cache.classify_lod_node(generator, node)
                } else {
                    class_cache.classify_macro_lod_node_with_band(
                        generator,
                        node,
                        VISUAL_SURFACE_DETAIL_BAND_VOXELS,
                    )
                }
            },
            LodSplitPolicy {
                error_scale: |node: LodCoord| {
                    if node.level == 0 {
                        1.0
                    } else {
                        coarse_error_scales.get(&node).copied().unwrap_or(1.0)
                    }
                },
                suppress_refine: |node: LodCoord| {
                    node.level > 0 && hiz_suppressed_coarse.contains(&node)
                },
            },
        );
        let next_roots = self.lod_tree.root_bounds();
        class_cache.sync_roots(next_roots);
        if prev_roots != next_roots {
            match next_roots {
                None => self.coarse_error_scales.clear(),
                Some(bounds) => {
                    self.coarse_error_scales
                        .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
                }
            }
        }
        diff
    }

    #[inline]
    pub(super) fn hysteresis_contains(&self, coord: ChunkCoord) -> bool {
        self.hysteresis_l0.contains(&coord)
    }

    #[inline]
    pub(super) fn insert_hysteresis(&mut self, coord: ChunkCoord) {
        self.hysteresis_l0.insert(coord);
    }

    #[inline]
    pub(super) fn remove_hysteresis(&mut self, coord: ChunkCoord) -> bool {
        self.hysteresis_l0.remove(&coord)
    }

    pub(super) fn take_expired_hysteresis(
        &mut self,
        mut is_expired: impl FnMut(&LodTree, ChunkCoord) -> bool,
    ) -> Vec<ChunkCoord> {
        if self.hysteresis_l0.is_empty() {
            return Vec::new();
        }
        let lod_tree = &self.lod_tree;
        let expired: Vec<ChunkCoord> = self
            .hysteresis_l0
            .iter()
            .copied()
            .filter(|&c| is_expired(lod_tree, c))
            .collect();
        for &c in &expired {
            self.hysteresis_l0.remove(&c);
        }
        expired
    }

    #[inline]
    pub(super) fn alloc_ticket(&mut self) -> u64 {
        self.next_ticket += 1;
        self.next_ticket
    }

    #[inline]
    pub(super) fn enqueue_gen(&mut self, coord: ChunkCoord) -> bool {
        self.pending_gen
            .push(coord, self.focus_chunk, self.frustum.as_ref())
    }

    #[inline]
    pub(super) fn sort_pending_gen(&mut self) {
        self.pending_gen.note_focus(self.focus_chunk);
    }

    #[inline]
    pub(super) fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        self.pending_gen
            .pop(self.focus_chunk, self.frustum.as_ref())
    }

    #[inline]
    pub(super) fn remove_pending_gen_fast(&mut self, coord: ChunkCoord) {
        self.pending_gen.remove(coord);
    }

    pub(super) fn retain_pending_gen(
        &mut self,
        focus_chunk: ChunkCoord,
        mut keep: impl FnMut(&LodTree, ChunkCoord) -> bool,
    ) {
        let lod_tree = &self.lod_tree;
        let in_flight_gen = &self.in_flight_gen;
        let frustum = self.frustum;
        self.pending_gen.retain(focus_chunk, frustum.as_ref(), |c| {
            !in_flight_gen.contains_key(&c) && keep(lod_tree, c)
        });
    }

    #[inline]
    pub(super) fn has_in_flight_gen(&self, coord: ChunkCoord) -> bool {
        self.in_flight_gen.contains_key(&coord)
    }

    #[inline]
    pub(super) fn in_flight_gen_tag(&self, coord: ChunkCoord) -> Option<NodeVolumeTag> {
        self.in_flight_gen.get(&coord).map(|&(_, tag)| tag)
    }

    #[inline]
    pub(super) fn in_flight_gen_len(&self) -> usize {
        self.in_flight_gen.len()
    }

    #[inline]
    pub(super) fn insert_in_flight_gen(
        &mut self,
        coord: ChunkCoord,
        ticket: u64,
        tag: NodeVolumeTag,
    ) {
        self.in_flight_gen.insert(coord, (ticket, tag));
    }

    #[inline]
    pub(super) fn remove_in_flight_gen(&mut self, coord: ChunkCoord) {
        self.in_flight_gen.remove(&coord);
    }

    #[inline]
    pub(super) fn take_in_flight_gen_if_ticket(&mut self, coord: ChunkCoord, ticket: u64) -> bool {
        if self
            .in_flight_gen
            .get(&coord)
            .is_some_and(|&(t, _)| t == ticket)
        {
            self.in_flight_gen.remove(&coord);
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn pending_gen_is_empty(&self) -> bool {
        self.pending_gen.is_empty()
    }

    #[inline]
    pub(super) fn mark_mesh_ready(&mut self, coord: ChunkCoord) {
        self.needs_mesh.remove(&coord);
        self.ready_mesh.insert(coord);
    }

    #[inline]
    pub(super) fn mark_mesh_needs(&mut self, coord: ChunkCoord) {
        self.ready_mesh.remove(&coord);
        self.needs_mesh.insert(coord);
    }

    #[inline]
    pub(super) fn remove_pending_mesh(&mut self, coord: ChunkCoord) {
        self.needs_mesh.remove(&coord);
        self.ready_mesh.remove(&coord);
    }

    #[inline]
    pub(super) fn needs_mesh_contains(&self, coord: ChunkCoord) -> bool {
        self.needs_mesh.contains(&coord)
    }

    #[inline]
    pub(super) fn needs_mesh_is_empty(&self) -> bool {
        self.needs_mesh.is_empty()
    }

    #[inline]
    pub(super) fn ready_mesh_is_empty(&self) -> bool {
        self.ready_mesh.is_empty()
    }

    #[inline]
    pub(super) fn ready_mesh_len(&self) -> usize {
        self.ready_mesh.len()
    }

    #[inline]
    pub(super) fn has_pending_l0_mesh(&self, coord: ChunkCoord) -> bool {
        self.needs_mesh.contains(&coord)
            || self.ready_mesh.contains(&coord)
            || self.in_flight_mesh.contains_key(&coord)
    }

    pub(super) fn take_sorted_ready_mesh_scratch(
        &mut self,
        center: ChunkCoord,
    ) -> Vec<(u8, i128, ChunkCoord)> {
        let mut ready = std::mem::take(&mut self.ready_mesh_scratch);
        ready.clear();
        let frustum = self.frustum.as_ref();
        ready.extend(self.ready_mesh.iter().copied().map(|coord| {
            (
                frustum.map_or(0, |f| f.tier_for_chunk(coord)),
                distance_sq(center, coord),
                coord,
            )
        }));
        ready.sort_unstable_by_key(|&(tier, dist2, _)| (tier, dist2));
        ready
    }

    #[inline]
    pub(super) fn restore_ready_mesh_scratch(&mut self, mut scratch: Vec<(u8, i128, ChunkCoord)>) {
        scratch.clear();
        self.ready_mesh_scratch = scratch;
    }

    #[inline]
    pub(super) fn in_flight_mesh_len(&self) -> usize {
        self.in_flight_mesh.len()
    }

    #[inline]
    pub(super) fn has_in_flight_mesh(&self, coord: ChunkCoord) -> bool {
        self.in_flight_mesh.contains_key(&coord)
    }

    #[inline]
    pub(super) fn insert_in_flight_mesh(&mut self, coord: ChunkCoord, meta: InFlightL0Mesh) {
        self.in_flight_mesh.insert(coord, meta);
    }

    #[inline]
    pub(super) fn remove_in_flight_mesh(&mut self, coord: ChunkCoord) {
        self.in_flight_mesh.remove(&coord);
    }

    #[inline]
    pub(super) fn take_in_flight_mesh_if_matches(
        &mut self,
        coord: ChunkCoord,
        ticket: u64,
        key: DeliveryKey,
    ) -> bool {
        let Some(&in_flight) = self.in_flight_mesh.get(&coord) else {
            return false;
        };
        if in_flight.ticket == ticket && in_flight.key == key {
            self.in_flight_mesh.remove(&coord);
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn in_flight_mesh_key(&self, coord: ChunkCoord) -> Option<DeliveryKey> {
        self.in_flight_mesh.get(&coord).map(|m| m.key)
    }

    #[inline]
    pub(super) fn total_mesh_in_flight(&self) -> usize {
        self.in_flight_mesh.len() + self.in_flight_lod.len()
    }

    #[inline]
    pub(super) fn has_in_flight_lod(&self, lod: LodCoord) -> bool {
        self.in_flight_lod.contains_key(&lod)
    }

    #[inline]
    pub(super) fn in_flight_lod_len(&self) -> usize {
        self.in_flight_lod.len()
    }

    #[inline]
    pub(super) fn in_flight_lod_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        self.in_flight_lod.get(&lod).map(|m| m.key)
    }

    #[inline]
    pub(super) fn insert_in_flight_lod(&mut self, lod: LodCoord, meta: InFlightLodMesh) {
        self.in_flight_lod.insert(lod, meta);
    }

    #[inline]
    pub(super) fn remove_in_flight_lod(&mut self, lod: LodCoord) {
        self.in_flight_lod.remove(&lod);
    }

    #[inline]
    pub(super) fn take_in_flight_lod_if_matches(
        &mut self,
        lod: LodCoord,
        ticket: u64,
        key: DeliveryKey,
    ) -> bool {
        let Some(&in_flight) = self.in_flight_lod.get(&lod) else {
            return false;
        };
        if in_flight.ticket == ticket && in_flight.key == key {
            self.in_flight_lod.remove(&lod);
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn in_flight_lod_keys(&self) -> Vec<LodCoord> {
        self.in_flight_lod.keys().copied().collect()
    }

    #[inline]
    pub(super) fn count_in_flight_coarsen(&self) -> usize {
        self.in_flight_lod
            .values()
            .filter(|meta| meta.is_coarsening)
            .count()
    }

    #[inline]
    pub(super) fn pending_lod_is_empty(&self) -> bool {
        self.pending_lod.is_empty()
    }

    #[inline]
    pub(super) fn pending_lod_len(&self) -> usize {
        self.pending_lod.len()
    }

    #[inline]
    pub(super) fn has_pending_blank_lod(&self) -> bool {
        self.pending_lod.has_blank()
    }

    #[inline]
    pub(super) fn pending_lod_contains(&self, lod: LodCoord) -> bool {
        self.pending_lod.contains(lod)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_lod_in_coarsen(&self, lod: LodCoord) -> bool {
        self.pending_lod.is_in_coarsen(lod)
    }

    #[cfg(test)]
    #[inline]
    pub(super) const fn pending_lod_reclassify_dirty(&self) -> bool {
        self.pending_lod_reclassify_dirty
    }

    fn note_pending_lod_push_focus(&mut self, focus_chunk: ChunkCoord) {
        if self.pending_lod.is_empty() {
            self.pending_lod_sorted_focus = Some(focus_chunk);
            self.pending_lod_reclassify_dirty = false;
        } else if self.pending_lod_sorted_focus != Some(focus_chunk) {
            self.pending_lod_reclassify_dirty = true;
        }
    }

    #[inline]
    pub(super) fn push_pending_lod_coarsen(
        &mut self,
        prio: CoarsenPriority,
        dist2: i128,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
    ) -> bool {
        if self.pending_lod.contains(lod) {
            return false;
        }
        self.note_pending_lod_push_focus(focus_chunk);
        self.pending_lod.push_coarsen(prio, dist2, lod)
    }

    #[inline]
    pub(super) fn push_pending_lod_regular(
        &mut self,
        is_backed: bool,
        frustum_tier: u8,
        dist2: i128,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
    ) -> bool {
        if self.pending_lod.contains(lod) {
            return false;
        }
        self.note_pending_lod_push_focus(focus_chunk);
        self.pending_lod
            .push_regular(is_backed, frustum_tier, dist2, lod)
    }

    #[inline]
    pub(super) fn remove_pending_lod(&mut self, lod: LodCoord) -> bool {
        let removed = self.pending_lod.remove(lod);
        if removed && self.pending_lod.is_empty() {
            self.pending_lod_sorted_focus = None;
            self.pending_lod_reclassify_dirty = false;
        }
        removed
    }

    #[inline]
    pub(super) fn reclassify_pending_lod_single(
        &mut self,
        lod: LodCoord,
        new_coarsen: Option<CoarsenPriority>,
        is_backed: bool,
        frustum_tier: u8,
    ) {
        self.pending_lod
            .reclassify_single(lod, new_coarsen, is_backed, frustum_tier);
    }

    pub(super) fn reclassify_pending_lod_coarsen_entries(
        &mut self,
        mut new_entry_fn: impl FnMut(LodCoord) -> (Option<CoarsenPriority>, bool, u8),
    ) {
        for lod in self.pending_lod.coarsen_coords() {
            let (new_coarsen, is_backed, frustum_tier) = new_entry_fn(lod);
            self.pending_lod
                .reclassify_single(lod, new_coarsen, is_backed, frustum_tier);
        }
    }

    #[inline]
    pub(super) fn clear_pending_lod_reclassify(&mut self, focus_chunk: ChunkCoord) {
        self.pending_lod_sorted_focus = Some(focus_chunk);
        self.pending_lod_reclassify_dirty = false;
    }

    #[inline]
    pub(super) fn pending_lod_needs_reclassify(&self, focus_chunk: ChunkCoord) -> bool {
        !self.pending_lod.is_empty()
            && (self.pending_lod_reclassify_dirty
                || self.pending_lod_sorted_focus != Some(focus_chunk))
    }

    pub(super) fn retain_pending_lod(&mut self, mut keep: impl FnMut(&LodTree, LodCoord) -> bool) {
        let lod_tree = &self.lod_tree;
        self.pending_lod.retain(|lod| keep(lod_tree, lod));
    }

    pub(super) fn reclassify_and_sort_pending_lod(
        &mut self,
        focus_chunk: ChunkCoord,
        classify: impl FnMut(LodCoord) -> (Option<CoarsenPriority>, bool, u8, i128),
    ) {
        self.pending_lod.reclassify_and_sort(classify);
        self.pending_lod_sorted_focus = Some(focus_chunk);
        self.pending_lod_reclassify_dirty = false;
    }

    #[inline]
    pub(super) fn pop_pending_lod_fair(
        &mut self,
        in_flight_coarsen: usize,
        in_flight_regular: usize,
    ) -> Option<LodCoord> {
        let prefer_coarsen = if in_flight_coarsen != in_flight_regular {
            in_flight_coarsen < in_flight_regular
        } else {
            self.next_lod_prefer_coarsen
        };
        self.pending_lod.pop_fair(prefer_coarsen)
    }

    #[inline]
    pub(super) fn note_dispatched_lod(&mut self, is_coarsening: bool) {
        self.next_lod_prefer_coarsen = !is_coarsening;
    }

    #[inline]
    pub(super) fn has_in_flight_work(&self) -> bool {
        !self.in_flight_gen.is_empty()
            || !self.in_flight_mesh.is_empty()
            || !self.in_flight_lod.is_empty()
    }

    #[inline]
    pub(super) fn is_idle(&self) -> bool {
        self.pending_gen.is_empty()
            && self.in_flight_gen.is_empty()
            && self.needs_mesh.is_empty()
            && self.ready_mesh.is_empty()
            && self.in_flight_mesh.is_empty()
            && self.pending_lod.is_empty()
            && self.in_flight_lod.is_empty()
    }

    #[inline]
    pub(super) fn idle_progress_counts(&self) -> (usize, usize, usize, usize) {
        (
            self.pending_gen.len(),
            self.needs_mesh.len(),
            self.ready_mesh.len(),
            self.pending_lod.len(),
        )
    }

    #[inline]
    pub(super) fn queue_stats(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.pending_gen.len(),
            self.in_flight_gen.len(),
            self.needs_mesh.len() + self.ready_mesh.len() + self.pending_lod.len(),
            self.in_flight_mesh.len() + self.in_flight_lod.len(),
            self.mesh_cache.total_bytes(),
        )
    }

    #[inline]
    pub(super) fn cache_get_l0(&mut self, coord: ChunkCoord, stamp: L0GeometryStamp) -> CachedMesh {
        self.mesh_cache.get_l0(coord, stamp)
    }

    #[inline]
    pub(super) fn cache_insert_l0(
        &mut self,
        coord: ChunkCoord,
        stamp: L0GeometryStamp,
        mesh: Option<Arc<PackedTerrainMesh>>,
    ) {
        self.mesh_cache.insert_l0(coord, stamp, mesh);
    }

    #[inline]
    pub(super) fn cache_get(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        volume_tag: NodeVolumeTag,
    ) -> CachedMesh {
        self.mesh_cache.get(lod, spec, volume_tag)
    }

    #[inline]
    pub(super) fn cache_insert(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        volume_tag: NodeVolumeTag,
        mesh: Option<Arc<PackedTerrainMesh>>,
    ) {
        self.mesh_cache.insert(lod, spec, volume_tag, mesh);
    }

    #[inline]
    pub(super) fn cache_invalidate(&mut self, lod: LodCoord) {
        self.mesh_cache.invalidate(lod);
    }
}
