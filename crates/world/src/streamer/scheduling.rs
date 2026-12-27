//! 视图与后台任务调度子系统：独占管理视图参数、`LodTree`、区域分类缓存、生成/构网队列、在途凭证与网格 LRU 缓存。

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use mesher::{SurfaceGeometry, TransitionSpec};
use voxel::ChunkCoord;

use super::{delivery_key::DeliveryKey, distance_sq, scheduler::PendingLodQueue};
use crate::{
    lod::LodCoord,
    lod_tree::{
        LodContentBounds, LodCutDiff, LodQuality, LodTree, LodViewParams, NodeEval, RegionClass,
        RootGridBounds,
    },
    mesh_cache::{
        DEFAULT_MESH_LRU_MAX_BYTES, DEFAULT_MESH_LRU_MAX_ENTRIES, L0GeometryStamp, MeshLruCache,
    },
    worldgen::TerrainGenerator,
};

/// 正在后台执行的 `L0` 单飞构网任务凭证（纯计算，数据闭包在派发前已由 `Gen` 层完整齐备）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct InFlightL0Mesh {
    pub(super) ticket: u64,
    pub(super) key: DeliveryKey,
    /// 该在途生产者是否已占用物理/交互保底构网槽位；持续占用至回包到达或因过期/故障显式移除，
    /// 绝不因消费者提前释放成为孤儿就返还配额，确保持续视觉背压下在途物理生产者严格有界。
    pub(super) physics_producer: bool,
}

/// 正在后台执行的粗尺度（`L1..=L4`）构网任务凭证。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct InFlightLodMesh {
    pub(super) ticket: u64,
    pub(super) key: DeliveryKey,
    /// 该在途任务是否服务于远景粗化或阻滞粗化的邻块 `TransitionSpec` 更新，用于粗化/细化公平槽位配比。
    pub(super) is_coarsening: bool,
}

/// 单个世代（`hot` 或 `warm`）的条目上限；双世代总上限为 `2 * NODE_CLASS_CACHE_HALF_CAP`。
///
/// 正常 `Medium` 质量（`max_lod = 4, root_radius = 8`）的活跃节点远低于 `half_cap`，
/// `warm` 保持空表零分配；在极端大视距或 `High` 质量下仍严格保证总条目不超过 `65_536`。
const NODE_CLASS_CACHE_HALF_CAP: usize = 32_768;

/// 双世代有界程序化节点区域分类缓存。
///
/// - 缓存不可变 `TerrainGenerator` 配置下的非平凡 `RegionClass`；
/// - 全局空天/极深地下在 O(1) 解析早退处直接返回而不占缓存槽位；
/// - `LodTree` 根网格变化或清空时同步按活跃根范围（外扩 `L0` 余量）回收离窗条目，
///   确保长距离单向移动与极端视距下总条目严格有界。
#[derive(Default)]
struct NodeClassCache {
    hot: crate::lod_tree::FastHashMap<LodCoord, RegionClass>,
    warm: crate::lod_tree::FastHashMap<LodCoord, RegionClass>,
    last_roots: Option<RootGridBounds>,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
    #[cfg(test)]
    analytic_shortcuts: u64,
}

impl NodeClassCache {
    #[inline]
    fn evaluate_lod_node(&mut self, generator: &TerrainGenerator, node: LodCoord) -> NodeEval {
        NodeEval::from_class(self.classify_lod_node(generator, node))
    }

    #[inline]
    fn classify_lod_node(&mut self, generator: &TerrainGenerator, node: LodCoord) -> RegionClass {
        if let Some(&class) = self.hot.get(&node) {
            #[cfg(test)]
            {
                self.hits += 1;
            }
            return class;
        }
        if let Some(class) = generator.try_classify_lod_node_analytic(node) {
            #[cfg(test)]
            {
                self.analytic_shortcuts += 1;
            }
            return class;
        }
        if let Some(class) = self.warm.remove(&node) {
            #[cfg(test)]
            {
                self.hits += 1;
            }
            self.insert(node, class);
            return class;
        }
        #[cfg(test)]
        {
            self.misses += 1;
        }
        let class = generator.classify_lod_node_local(node);
        self.insert(node, class);
        class
    }

    #[inline]
    fn insert(&mut self, node: LodCoord, class: RegionClass) {
        if self.hot.len() >= NODE_CLASS_CACHE_HALF_CAP {
            self.warm = std::mem::take(&mut self.hot);
        }
        self.hot.insert(node, class);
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
            }
            Some(bounds) => {
                self.hot
                    .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
                self.warm
                    .retain(|&node, _| bounds.overlaps_lod_with_l0_margin(node, 1));
            }
        }
    }

    fn clear(&mut self) {
        self.hot.clear();
        self.warm.clear();
        self.last_roots = None;
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.hot.len() + self.warm.len()
    }

    #[cfg(test)]
    fn reset_counters(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.analytic_shortcuts = 0;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingGenEntry {
    prio: bool,
    dist2: i128,
    coord: ChunkCoord,
}

impl Ord for PendingGenEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.prio
            .cmp(&other.prio)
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

/// 索引化 L0 生成优先堆（`heap.len() == pos.len()`）：
/// 支持 O(log N) 入队、提优与精确删除，消除惰性墓碑导致的堆膨胀与旧高优冒领。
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

    #[cfg(test)]
    #[inline]
    fn contains(&self, coord: ChunkCoord) -> bool {
        self.pos.contains_key(&coord)
    }

    fn clear(&mut self, focus: ChunkCoord) {
        self.heap.clear();
        self.pos.clear();
        self.heap_focus = focus;
        self.heap_dirty = false;
    }

    fn push(&mut self, coord: ChunkCoord, prio: bool, focus: ChunkCoord) -> bool {
        if let Some(&idx) = self.pos.get(&coord) {
            if prio && !self.heap[idx].prio {
                self.heap[idx].prio = true;
                if !self.heap_dirty {
                    if self.heap_focus == focus {
                        gen_sift_up(&mut self.heap, &mut self.pos, idx);
                    } else {
                        self.heap_dirty = true;
                    }
                }
                return true;
            }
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
            prio,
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
    fn note_focus(&mut self, focus: ChunkCoord) {
        if !self.heap.is_empty() && self.heap_focus != focus {
            self.heap_dirty = true;
        }
    }

    fn pop(
        &mut self,
        focus: ChunkCoord,
        priority_gen: &HashSet<ChunkCoord>,
    ) -> (Option<ChunkCoord>, bool) {
        if self.heap.is_empty() {
            self.heap_focus = focus;
            self.heap_dirty = false;
            return (None, false);
        }
        let mut reheapified = false;
        if self.heap_dirty || self.heap_focus != focus {
            for entry in &mut self.heap {
                entry.prio = priority_gen.contains(&entry.coord);
                entry.dist2 = distance_sq(focus, entry.coord);
            }
            gen_heapify(&mut self.heap, &mut self.pos);
            self.heap_focus = focus;
            self.heap_dirty = false;
            reheapified = true;
        }
        let root = self.heap.swap_remove(0);
        self.pos.remove(&root.coord);
        if !self.heap.is_empty() {
            gen_sift_down(&mut self.heap, &mut self.pos, 0);
        }
        (Some(root.coord), reheapified)
    }

    fn retain(
        &mut self,
        focus: ChunkCoord,
        priority_gen: &mut HashSet<ChunkCoord>,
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
                entry.prio = priority_gen.contains(&c);
                entry.dist2 = distance_sq(focus, c);
                true
            } else {
                pos.remove(&c);
                priority_gen.remove(&c);
                false
            }
        });
        gen_heapify(&mut self.heap, &mut self.pos);
        self.heap_focus = focus;
        self.heap_dirty = false;
    }

    #[cfg(test)]
    fn push_raw(&mut self, prio: bool, dist2: i128, coord: ChunkCoord, focus: ChunkCoord) {
        if self.heap.is_empty() {
            self.heap_focus = focus;
            self.heap_dirty = false;
        }
        if let Some(&idx) = self.pos.get(&coord) {
            self.heap[idx] = PendingGenEntry { prio, dist2, coord };
            gen_heapify(&mut self.heap, &mut self.pos);
            return;
        }
        let idx = self.heap.len();
        self.heap.push(PendingGenEntry { prio, dist2, coord });
        gen_sift_up(&mut self.heap, &mut self.pos, idx);
    }

    #[cfg(test)]
    fn assert_consistent(&self) {
        assert_eq!(
            self.heap.len(),
            self.pos.len(),
            "PendingGenQueue 长度与索引不一致"
        );
        for (i, entry) in self.heap.iter().enumerate() {
            assert_eq!(
                self.pos.get(&entry.coord).copied(),
                Some(i),
                "PendingGenQueue 坐标 {:?} 索引不一致",
                entry.coord
            );
            if !self.heap_dirty && i > 0 {
                let parent = (i - 1) >> 1;
                assert!(
                    self.heap[parent] >= *entry,
                    "PendingGenQueue 堆序违反 at {parent} -> {i}"
                );
            }
        }
    }
}

/// 视图参数、后台异步队列与网格 LRU 缓存状态机（全部字段严格私有）。
pub(super) struct ViewScheduler {
    view: Option<LodViewParams>,
    focus_chunk: ChunkCoord,
    lod_quality: LodQuality,
    lod_tree: LodTree,
    node_class_cache: RefCell<NodeClassCache>,
    hysteresis_l0: HashSet<ChunkCoord>,
    pending_gen: PendingGenQueue,
    priority_gen: HashSet<ChunkCoord>,
    in_flight_gen: HashMap<ChunkCoord, u64>,
    needs_mesh: HashSet<ChunkCoord>,
    ready_mesh: HashSet<ChunkCoord>,
    in_flight_mesh: HashMap<ChunkCoord, InFlightL0Mesh>,
    pending_lod: PendingLodQueue,
    pending_lod_sorted_focus: Option<ChunkCoord>,
    pending_lod_reclassify_dirty: bool,
    in_flight_lod: HashMap<LodCoord, InFlightLodMesh>,
    next_ticket: u64,
    /// `coarsen` 与 `regular` 在途数相等时的轮转偏好位，确保单槽/小并发下双队列交替推进不饿死任一侧。
    next_lod_prefer_coarsen: bool,
    mesh_cache: MeshLruCache,
    #[cfg(test)]
    last_cut_diff: LodCutDiff,
    #[cfg(test)]
    pending_gen_reheapifies: usize,
    #[cfg(test)]
    pending_gen_full_retains: usize,
    #[cfg(test)]
    pending_lod_reclassifies: usize,
    #[cfg(test)]
    pending_lod_full_retains: usize,
    #[cfg(test)]
    valid_worker_completions: usize,
}

impl ViewScheduler {
    pub(super) fn new() -> Self {
        Self {
            view: None,
            focus_chunk: ChunkCoord::default(),
            lod_quality: LodQuality::default(),
            lod_tree: LodTree::default(),
            node_class_cache: RefCell::new(NodeClassCache::default()),
            hysteresis_l0: HashSet::new(),
            pending_gen: PendingGenQueue::default(),
            priority_gen: HashSet::new(),
            in_flight_gen: HashMap::new(),
            needs_mesh: HashSet::new(),
            ready_mesh: HashSet::new(),
            in_flight_mesh: HashMap::new(),
            pending_lod: PendingLodQueue::default(),
            pending_lod_sorted_focus: None,
            pending_lod_reclassify_dirty: false,
            in_flight_lod: HashMap::new(),
            next_ticket: 0,
            next_lod_prefer_coarsen: true,
            mesh_cache: MeshLruCache::new(DEFAULT_MESH_LRU_MAX_ENTRIES, DEFAULT_MESH_LRU_MAX_BYTES),
            #[cfg(test)]
            last_cut_diff: LodCutDiff::default(),
            #[cfg(test)]
            pending_gen_reheapifies: 0,
            #[cfg(test)]
            pending_gen_full_retains: 0,
            #[cfg(test)]
            pending_lod_reclassifies: 0,
            #[cfg(test)]
            pending_lod_full_retains: 0,
            #[cfg(test)]
            valid_worker_completions: 0,
        }
    }

    pub(super) fn clear(&mut self) {
        self.view = None;
        self.lod_tree.clear();
        self.node_class_cache.borrow_mut().clear();
        self.hysteresis_l0.clear();
        self.pending_gen.clear(self.focus_chunk);
        self.priority_gen.clear();
        self.in_flight_gen.clear();
        self.needs_mesh.clear();
        self.ready_mesh.clear();
        self.in_flight_mesh.clear();
        self.pending_lod.clear();
        self.pending_lod_sorted_focus = None;
        self.pending_lod_reclassify_dirty = false;
        self.in_flight_lod.clear();
        #[cfg(test)]
        {
            self.last_cut_diff = LodCutDiff::default();
        }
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
    pub(super) fn focus_chunk(&self) -> ChunkCoord {
        self.focus_chunk
    }

    #[inline]
    pub(super) fn set_focus_chunk(&mut self, focus: ChunkCoord) {
        self.focus_chunk = focus;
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

    pub(super) fn update_lod_tree(
        &mut self,
        view: LodViewParams,
        content: LodContentBounds,
        generator: &TerrainGenerator,
        mut eval_override: impl FnMut(LodCoord, [f32; 3], [f32; 3]) -> Option<NodeEval>,
    ) -> LodCutDiff {
        let mut class_cache = self.node_class_cache.borrow_mut();
        let diff = self.lod_tree.update(view, content, |node, min_m, max_m| {
            eval_override(node, min_m, max_m)
                .unwrap_or_else(|| class_cache.evaluate_lod_node(generator, node))
        });
        class_cache.sync_roots(self.lod_tree.root_bounds());
        drop(class_cache);
        #[cfg(test)]
        {
            self.last_cut_diff = diff.clone();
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

    /// O(log N) 入队待生成区块（索引堆零墓碑、零重复、零旧高优残留）。
    pub(super) fn enqueue_gen(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        if high_priority {
            self.priority_gen.insert(coord);
        }
        let prio = self.priority_gen.contains(&coord);
        self.pending_gen.push(coord, prio, self.focus_chunk)
    }

    #[inline]
    pub(super) fn sort_pending_gen(&mut self) {
        self.pending_gen.note_focus(self.focus_chunk);
    }

    pub(super) fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        let (coord, reheapified) = self.pending_gen.pop(self.focus_chunk, &self.priority_gen);
        #[cfg(test)]
        if reheapified {
            self.pending_gen_reheapifies += 1;
        }
        #[cfg(not(test))]
        let _ = reheapified;
        coord
    }

    #[inline]
    pub(super) fn remove_pending_gen_fast(&mut self, coord: ChunkCoord) {
        self.pending_gen.remove(coord);
        self.priority_gen.remove(&coord);
    }

    #[cfg(test)]
    pub(super) fn remove_pending_gen(&mut self, coord: ChunkCoord) {
        self.remove_pending_gen_fast(coord);
    }

    pub(super) fn retain_pending_gen(
        &mut self,
        focus_chunk: ChunkCoord,
        mut keep: impl FnMut(&LodTree, ChunkCoord) -> bool,
    ) {
        #[cfg(test)]
        {
            self.pending_gen_full_retains += 1;
        }
        let lod_tree = &self.lod_tree;
        let in_flight_gen = &self.in_flight_gen;
        self.pending_gen
            .retain(focus_chunk, &mut self.priority_gen, |c| {
                !in_flight_gen.contains_key(&c) && keep(lod_tree, c)
            });
    }

    #[inline]
    pub(super) fn clear_priority_gen(&mut self, coord: ChunkCoord) {
        self.priority_gen.remove(&coord);
    }

    #[inline]
    pub(super) fn has_in_flight_gen(&self, coord: ChunkCoord) -> bool {
        self.in_flight_gen.contains_key(&coord)
    }

    #[inline]
    pub(super) fn in_flight_gen_len(&self) -> usize {
        self.in_flight_gen.len()
    }

    #[inline]
    pub(super) fn insert_in_flight_gen(&mut self, coord: ChunkCoord, ticket: u64) {
        self.in_flight_gen.insert(coord, ticket);
    }

    #[inline]
    pub(super) fn remove_in_flight_gen(&mut self, coord: ChunkCoord) {
        self.in_flight_gen.remove(&coord);
    }

    #[inline]
    pub(super) fn take_in_flight_gen_if_ticket(&mut self, coord: ChunkCoord, ticket: u64) -> bool {
        if self.in_flight_gen.get(&coord) == Some(&ticket) {
            self.in_flight_gen.remove(&coord);
            self.priority_gen.remove(&coord);
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn pending_gen_is_empty(&self) -> bool {
        self.pending_gen.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_gen_len(&self) -> usize {
        self.pending_gen.len()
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
    pub(super) fn ready_mesh_contains(&self, coord: ChunkCoord) -> bool {
        self.ready_mesh.contains(&coord)
    }

    #[inline]
    pub(super) fn ready_mesh_is_empty(&self) -> bool {
        self.ready_mesh.is_empty()
    }

    #[inline]
    pub(super) fn has_pending_l0_mesh(&self, coord: ChunkCoord) -> bool {
        self.needs_mesh.contains(&coord)
            || self.ready_mesh.contains(&coord)
            || self.in_flight_mesh.contains_key(&coord)
    }

    #[inline]
    pub(super) fn ready_mesh_has_any(&self, pred: impl FnMut(ChunkCoord) -> bool) -> bool {
        self.ready_mesh.iter().copied().any(pred)
    }

    pub(super) fn collect_sorted_ready_mesh(
        &self,
        center: ChunkCoord,
        is_priority: impl Fn(ChunkCoord) -> bool,
    ) -> Vec<ChunkCoord> {
        let mut ready: Vec<(bool, i128, ChunkCoord)> = self
            .ready_mesh
            .iter()
            .copied()
            .map(|coord| (is_priority(coord), distance_sq(center, coord), coord))
            .collect();
        ready.sort_unstable_by_key(|&(prio, dist2, _)| (std::cmp::Reverse(prio), dist2));
        ready.into_iter().map(|(_, _, coord)| coord).collect()
    }

    #[inline]
    pub(super) fn in_flight_mesh_get(&self, coord: ChunkCoord) -> Option<InFlightL0Mesh> {
        self.in_flight_mesh.get(&coord).copied()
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
    pub(super) fn physics_in_flight_count(&self, has_demand: impl Fn(ChunkCoord) -> bool) -> usize {
        self.in_flight_mesh
            .iter()
            .filter(|&(&coord, meta)| meta.physics_producer || has_demand(coord))
            .count()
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
    pub(super) fn pending_lod_contains(&self, lod: LodCoord) -> bool {
        self.pending_lod.contains(lod)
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
        level: u8,
        dist2: i128,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
    ) -> bool {
        if self.pending_lod.contains(lod) {
            return false;
        }
        self.note_pending_lod_push_focus(focus_chunk);
        self.pending_lod.push_coarsen(level, dist2, lod)
    }

    #[inline]
    pub(super) fn push_pending_lod_regular(
        &mut self,
        dist2: i128,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
    ) -> bool {
        if self.pending_lod.contains(lod) {
            return false;
        }
        self.note_pending_lod_push_focus(focus_chunk);
        self.pending_lod.push_regular(dist2, lod)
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
    pub(super) fn reclassify_pending_lod_single(&mut self, lod: LodCoord, new_level: Option<u8>) {
        self.pending_lod.reclassify_single(lod, new_level);
    }

    pub(super) fn reclassify_pending_lod_coarsen_entries(
        &mut self,
        mut new_level_fn: impl FnMut(LodCoord) -> Option<u8>,
    ) {
        for lod in self.pending_lod.coarsen_coords() {
            let new_level = new_level_fn(lod);
            self.pending_lod.reclassify_single(lod, new_level);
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

    #[cfg(test)]
    #[inline]
    pub(super) fn sort_pending_lod_all(&mut self) {
        self.pending_lod.sort_all();
    }

    pub(super) fn retain_pending_lod(&mut self, mut keep: impl FnMut(&LodTree, LodCoord) -> bool) {
        #[cfg(test)]
        {
            self.pending_lod_full_retains += 1;
        }
        let lod_tree = &self.lod_tree;
        self.pending_lod.retain(|lod| keep(lod_tree, lod));
    }

    pub(super) fn reclassify_and_sort_pending_lod(
        &mut self,
        focus_chunk: ChunkCoord,
        classify: impl FnMut(LodCoord) -> (Option<u8>, i128),
    ) {
        #[cfg(test)]
        {
            self.pending_lod_reclassifies += 1;
        }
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
    pub(super) fn cache_get_l0(
        &mut self,
        coord: ChunkCoord,
        stamp: L0GeometryStamp,
    ) -> Option<Arc<SurfaceGeometry>> {
        self.mesh_cache.get_l0(coord, stamp)
    }

    #[inline]
    pub(super) fn cache_insert_l0(
        &mut self,
        coord: ChunkCoord,
        stamp: L0GeometryStamp,
        geometry: Arc<SurfaceGeometry>,
    ) {
        self.mesh_cache.insert_l0(coord, stamp, geometry);
    }

    #[inline]
    pub(super) fn cache_get(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
    ) -> Option<Arc<SurfaceGeometry>> {
        self.mesh_cache.get(lod, spec)
    }

    #[inline]
    pub(super) fn cache_insert(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        geometry: Arc<SurfaceGeometry>,
    ) {
        self.mesh_cache.insert(lod, spec, geometry);
    }

    #[inline]
    pub(super) fn cache_invalidate(&mut self, lod: LodCoord) {
        self.mesh_cache.invalidate(lod);
    }

    #[cfg(test)]
    pub(super) fn clear_pending_gen(&mut self) {
        self.pending_gen.clear(self.focus_chunk);
        self.priority_gen.clear();
    }

    #[cfg(test)]
    pub(super) fn assert_pending_gen_consistent(&self) {
        self.pending_gen.assert_consistent();
    }

    #[cfg(test)]
    pub(super) fn assert_in_flight_keys_valid(&self) {
        for (&coord, meta) in &self.in_flight_mesh {
            assert!(
                matches!(meta.key, DeliveryKey::L0Full { .. }),
                "in_flight_mesh 节点 {coord:?} 交付键非法: {:?}",
                meta.key
            );
        }
        for (&lod, meta) in &self.in_flight_lod {
            assert!(
                lod.level > 0 && matches!(meta.key, DeliveryKey::Coarse { .. }),
                "in_flight_lod 节点 {lod:?} 必须携带 Coarse 交付键"
            );
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn assert_pending_lod_consistent(&self) {
        self.pending_lod.assert_consistent();
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn mesh_cache(&self) -> &MeshLruCache {
        &self.mesh_cache
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn mesh_cache_mut(&mut self) -> &mut MeshLruCache {
        &mut self.mesh_cache
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_lod(&self) -> &PendingLodQueue {
        &self.pending_lod
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn peek_next_ticket(&self) -> u64 {
        self.next_ticket
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_gen_coords(&self) -> Vec<ChunkCoord> {
        self.in_flight_gen.keys().copied().collect()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_lod_coords(&self) -> Vec<LodCoord> {
        self.in_flight_lod.keys().copied().collect()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_gen_clear_for_test(&mut self) {
        self.in_flight_gen.clear();
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_gen_set_contains(&self, coord: ChunkCoord) -> bool {
        self.pending_gen.contains(coord)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn last_cut_diff(&self) -> &LodCutDiff {
        &self.last_cut_diff
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn node_class_cache_stats(&self) -> (usize, u64, u64, u64) {
        let c = self.node_class_cache.borrow();
        (c.len(), c.hits, c.misses, c.analytic_shortcuts)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn reset_node_class_cache_counters(&self) {
        self.node_class_cache.borrow_mut().reset_counters();
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn node_class_cache_len(&self) -> usize {
        self.node_class_cache.borrow().len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_lod_is_empty(&self) -> bool {
        self.in_flight_lod.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_mesh_is_empty(&self) -> bool {
        self.in_flight_mesh.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_mesh_len(&self) -> usize {
        self.in_flight_mesh.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_lod_get(&self, lod: LodCoord) -> Option<InFlightLodMesh> {
        self.in_flight_lod.get(&lod).copied()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn ready_mesh_len(&self) -> usize {
        self.ready_mesh.len()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn clear_pending_lod_for_test(&mut self) {
        self.pending_lod.clear();
        self.pending_lod_sorted_focus = None;
        self.pending_lod_reclassify_dirty = false;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn push_pending_gen_for_test(&mut self, prio: bool, dist2: i128, coord: ChunkCoord) {
        if prio {
            self.priority_gen.insert(coord);
        }
        self.pending_gen
            .push_raw(prio, dist2, coord, self.focus_chunk);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_in_flight_gen_empty(&self) -> bool {
        self.in_flight_gen.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn needs_mesh_is_empty(&self) -> bool {
        self.needs_mesh.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn clear_ready_mesh_for_test(&mut self) {
        self.ready_mesh.clear();
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn insert_raw_needs_mesh_for_test(&mut self, coord: ChunkCoord) {
        self.needs_mesh.insert(coord);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_mesh_ticket(&self, coord: ChunkCoord) -> u64 {
        self.in_flight_mesh[&coord].ticket
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn in_flight_lod_first_for_test(&self) -> (LodCoord, InFlightLodMesh) {
        self.in_flight_lod
            .iter()
            .map(|(&c, &m)| (c, m))
            .next()
            .unwrap()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn node_class_cache_contains(&self, node: LodCoord) -> bool {
        let c = self.node_class_cache.borrow();
        c.hot.contains_key(&node) || c.warm.contains_key(&node)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn node_class_cache_hot_contains(&self, node: LodCoord) -> bool {
        self.node_class_cache.borrow().hot.contains_key(&node)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn node_class_cache_last_roots_is_none(&self) -> bool {
        self.node_class_cache.borrow().last_roots.is_none()
    }

    #[cfg(test)]
    pub(super) fn verify_node_class_cache_cap_for_test() {
        let mut cache = NodeClassCache::default();
        let node_cap = 2 * NODE_CLASS_CACHE_HALF_CAP;
        for i in 0..(node_cap + 256) as i64 {
            cache.insert(
                LodCoord::l0(ChunkCoord::new(i, 0, 0)),
                RegionClass::MaybeSurface,
            );
        }
        assert!(cache.len() <= node_cap);
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn lod_tree_mut_for_test(&mut self) -> &mut LodTree {
        &mut self.lod_tree
    }

    #[cfg(test)]
    pub(super) fn reset_backlog_scan_counters(&mut self) {
        self.pending_gen_reheapifies = 0;
        self.pending_gen_full_retains = 0;
        self.pending_lod_reclassifies = 0;
        self.pending_lod_full_retains = 0;
        self.valid_worker_completions = 0;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn record_valid_worker_completion(&mut self) {
        self.valid_worker_completions += 1;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn valid_worker_completions(&self) -> usize {
        self.valid_worker_completions
    }

    #[cfg(test)]
    pub(super) fn backlog_scan_counters(&self) -> (usize, usize, usize, usize) {
        (
            self.pending_gen_reheapifies,
            self.pending_gen_full_retains,
            self.pending_lod_reclassifies,
            self.pending_lod_full_retains,
        )
    }

    #[cfg(test)]
    pub(super) const NODE_CLASS_CACHE_CAP: usize = 2 * NODE_CLASS_CACHE_HALF_CAP;
}
