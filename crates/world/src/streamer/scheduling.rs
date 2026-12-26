//! 视图与后台任务调度子系统：独占管理视图参数、`LodTree`、区域分类缓存、生成/构网队列、在途凭证与网格 LRU 缓存。

use std::{
    cell::RefCell,
    collections::{BinaryHeap, HashMap, HashSet},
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

/// 视图参数、后台异步队列与网格 LRU 缓存状态机（全部字段严格私有）。
pub(super) struct ViewScheduler {
    view: Option<LodViewParams>,
    focus_chunk: ChunkCoord,
    lod_quality: LodQuality,
    lod_tree: LodTree,
    node_class_cache: RefCell<NodeClassCache>,
    hysteresis_l0: HashSet<ChunkCoord>,
    pending_gen: BinaryHeap<PendingGenEntry>,
    pending_gen_set: HashSet<ChunkCoord>,
    priority_gen: HashSet<ChunkCoord>,
    pending_gen_heap_focus: ChunkCoord,
    pending_gen_heap_dirty: bool,
    pending_gen_needs_dedup: bool,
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
            pending_gen: BinaryHeap::new(),
            pending_gen_set: HashSet::new(),
            priority_gen: HashSet::new(),
            pending_gen_heap_focus: ChunkCoord::default(),
            pending_gen_heap_dirty: false,
            pending_gen_needs_dedup: false,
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
        }
    }

    pub(super) fn clear(&mut self) {
        self.view = None;
        self.lod_tree.clear();
        self.node_class_cache.borrow_mut().clear();
        self.hysteresis_l0.clear();
        self.pending_gen.clear();
        self.pending_gen_set.clear();
        self.priority_gen.clear();
        self.pending_gen_heap_focus = self.focus_chunk;
        self.pending_gen_heap_dirty = false;
        self.pending_gen_needs_dedup = false;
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

    /// O(log N) 入队待生成区块，仅在必要时由 `pop_pending_gen` 惰性 O(N) 重建堆。
    pub(super) fn enqueue_gen(&mut self, coord: ChunkCoord, high_priority: bool) -> bool {
        let newly_prio = if high_priority {
            self.priority_gen.insert(coord)
        } else {
            false
        };
        if self.pending_gen_set.insert(coord) {
            let prio = self.priority_gen.contains(&coord);
            self.pending_gen.push(PendingGenEntry {
                prio,
                dist2: distance_sq(self.focus_chunk, coord),
                coord,
            });
            if self.pending_gen_heap_focus != self.focus_chunk {
                self.pending_gen_heap_dirty = true;
            }
            return true;
        }
        if newly_prio {
            self.pending_gen.push(PendingGenEntry {
                prio: true,
                dist2: distance_sq(self.focus_chunk, coord),
                coord,
            });
            self.pending_gen_needs_dedup = true;
            if self.pending_gen_heap_focus != self.focus_chunk {
                self.pending_gen_heap_dirty = true;
            }
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn sort_pending_gen(&mut self) {
        if self.pending_gen_heap_focus != self.focus_chunk {
            self.pending_gen_heap_dirty = true;
        }
    }

    fn ensure_pending_gen_heap_fresh(&mut self) {
        if self.pending_gen_set.is_empty() {
            self.pending_gen.clear();
            self.pending_gen_heap_dirty = false;
            self.pending_gen_needs_dedup = false;
            self.pending_gen_heap_focus = self.focus_chunk;
            return;
        }
        let bloated = self.pending_gen.len() > self.pending_gen_set.len() * 2 + 128;
        if !self.pending_gen_heap_dirty
            && self.pending_gen_heap_focus == self.focus_chunk
            && !bloated
        {
            return;
        }
        let focus = self.focus_chunk;
        let pending_gen_set = &self.pending_gen_set;
        let priority_gen = &self.priority_gen;
        let mut vec = std::mem::take(&mut self.pending_gen).into_vec();
        if self.pending_gen_needs_dedup {
            let mut seen = HashSet::with_capacity(pending_gen_set.len());
            vec.retain_mut(|entry| {
                if pending_gen_set.contains(&entry.coord) && seen.insert(entry.coord) {
                    entry.prio = priority_gen.contains(&entry.coord);
                    entry.dist2 = distance_sq(focus, entry.coord);
                    true
                } else {
                    false
                }
            });
            self.pending_gen_needs_dedup = false;
        } else {
            vec.retain_mut(|entry| {
                if pending_gen_set.contains(&entry.coord) {
                    entry.prio = priority_gen.contains(&entry.coord);
                    entry.dist2 = distance_sq(focus, entry.coord);
                    true
                } else {
                    false
                }
            });
        }
        self.pending_gen = BinaryHeap::from(vec);
        self.pending_gen_heap_focus = focus;
        self.pending_gen_heap_dirty = false;
        #[cfg(test)]
        {
            self.pending_gen_reheapifies += 1;
        }
    }

    pub(super) fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        self.ensure_pending_gen_heap_fresh();
        while let Some(entry) = self.pending_gen.pop() {
            if self.pending_gen_set.remove(&entry.coord) {
                return Some(entry.coord);
            }
        }
        None
    }

    #[inline]
    pub(super) fn remove_pending_gen_fast(&mut self, coord: ChunkCoord) {
        if self.pending_gen_set.remove(&coord) && self.pending_gen_set.is_empty() {
            self.pending_gen.clear();
            self.pending_gen_heap_dirty = false;
            self.pending_gen_needs_dedup = false;
        }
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
        if self.pending_gen_set.is_empty() {
            self.pending_gen.clear();
            self.pending_gen_heap_focus = focus_chunk;
            self.pending_gen_heap_dirty = false;
            self.pending_gen_needs_dedup = false;
            return;
        }
        let lod_tree = &self.lod_tree;
        let pending_gen_set = &mut self.pending_gen_set;
        let priority_gen = &mut self.priority_gen;
        let in_flight_gen = &self.in_flight_gen;
        let mut vec = std::mem::take(&mut self.pending_gen).into_vec();
        let mut seen = HashSet::with_capacity(pending_gen_set.len());
        vec.retain_mut(|entry| {
            let c = entry.coord;
            if !pending_gen_set.contains(&c) || !seen.insert(c) {
                return false;
            }
            if !in_flight_gen.contains_key(&c) && keep(lod_tree, c) {
                entry.prio = priority_gen.contains(&c);
                entry.dist2 = distance_sq(focus_chunk, c);
                true
            } else {
                pending_gen_set.remove(&c);
                priority_gen.remove(&c);
                false
            }
        });
        self.pending_gen = BinaryHeap::from(vec);
        self.pending_gen_heap_focus = focus_chunk;
        self.pending_gen_heap_dirty = false;
        self.pending_gen_needs_dedup = false;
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
        self.pending_gen_set.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_gen_len(&self) -> usize {
        self.pending_gen_set.len()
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

    #[inline]
    pub(super) fn push_pending_lod_coarsen(
        &mut self,
        level: u8,
        dist2: i128,
        lod: LodCoord,
    ) -> bool {
        self.pending_lod.push_coarsen(level, dist2, lod)
    }

    #[inline]
    pub(super) fn push_pending_lod_regular(&mut self, dist2: i128, lod: LodCoord) -> bool {
        self.pending_lod.push_regular(dist2, lod)
    }

    #[inline]
    pub(super) fn remove_pending_lod(&mut self, lod: LodCoord) -> bool {
        self.pending_lod.remove(lod)
    }

    #[inline]
    pub(super) fn mark_pending_lod_reclassify_dirty(&mut self) {
        self.pending_lod_reclassify_dirty = true;
    }

    #[inline]
    pub(super) fn clear_pending_lod_reclassify(&mut self, focus_chunk: ChunkCoord) {
        self.pending_lod_sorted_focus = Some(focus_chunk);
        self.pending_lod_reclassify_dirty = false;
    }

    #[inline]
    pub(super) fn ensure_pending_lod_sorted_focus(&mut self, focus_chunk: ChunkCoord) {
        if self.pending_lod_sorted_focus.is_none() {
            self.pending_lod_sorted_focus = Some(focus_chunk);
        }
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
        self.pending_gen_set.is_empty()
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
            self.pending_gen_set.len(),
            self.needs_mesh.len(),
            self.ready_mesh.len(),
            self.pending_lod.len(),
        )
    }

    #[inline]
    pub(super) fn queue_stats(&self) -> (usize, usize, usize, usize, usize) {
        (
            self.pending_gen_set.len(),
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
        self.pending_gen.clear();
        self.pending_gen_set.clear();
        self.priority_gen.clear();
        self.pending_gen_heap_dirty = false;
        self.pending_gen_needs_dedup = false;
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
    pub(super) fn in_flight_gen_clear_for_test(&mut self) {
        self.in_flight_gen.clear();
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_gen_set_contains(&self, coord: ChunkCoord) -> bool {
        self.pending_gen_set.contains(&coord)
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
        self.pending_lod_reclassify_dirty = false;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn push_pending_gen_for_test(&mut self, prio: bool, dist2: i128, coord: ChunkCoord) {
        if prio {
            self.priority_gen.insert(coord);
        }
        self.pending_gen
            .push(PendingGenEntry { prio, dist2, coord });
        self.pending_gen_set.insert(coord);
        self.pending_gen_heap_focus = self.focus_chunk;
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
