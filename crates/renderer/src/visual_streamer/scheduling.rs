//! 视图与后台任务调度子系统：独占管理视图参数、`LodTree`、区域分类缓存、生成/构网队列、在途凭证与网格 LRU 缓存。

use std::{cell::RefCell, sync::Arc};

use bevy::platform::collections::{HashMap, HashSet};

use mesher::TransitionSpec;
use voxel::{ChunkCoord, LodCoord, RegionClass};
use worldgen::TerrainGenerator;

use super::{delivery_key::DeliveryKey, distance_sq, scheduler::PendingLodQueue};
use crate::{
    lod_tree::{
        FastHashMap, LodContentBounds, LodCutDiff, LodQuality, LodTree, LodViewParams,
        RootGridBounds,
    },
    mesh_cache::{
        CachedMesh, DEFAULT_MESH_LRU_MAX_BYTES, DEFAULT_MESH_LRU_MAX_ENTRIES, L0GeometryStamp,
        MeshLruCache,
    },
    mesh_pack::PackedTerrainMesh,
};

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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PendingGenEntry {
    dist2: i128,
    coord: ChunkCoord,
}

impl Ord for PendingGenEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.dist2.cmp(&self.dist2)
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

    fn push(&mut self, coord: ChunkCoord, focus: ChunkCoord) -> bool {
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

    fn pop(&mut self, focus: ChunkCoord) -> Option<ChunkCoord> {
        if self.heap.is_empty() {
            self.heap_focus = focus;
            self.heap_dirty = false;
            return None;
        }
        if self.heap_dirty || self.heap_focus != focus {
            for entry in &mut self.heap {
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

    fn retain(&mut self, focus: ChunkCoord, mut keep: impl FnMut(ChunkCoord) -> bool) {
        if self.heap.is_empty() {
            self.heap_focus = focus;
            self.heap_dirty = false;
            return;
        }
        let pos = &mut self.pos;
        self.heap.retain_mut(|entry| {
            let c = entry.coord;
            if keep(c) {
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

/// 视图参数、后台异步队列与网格 LRU 缓存状态机（全部字段严格私有）。
pub(super) struct ViewScheduler {
    view: Option<LodViewParams>,
    focus_chunk: ChunkCoord,
    lod_quality: LodQuality,
    lod_tree: LodTree,
    node_class_cache: RefCell<NodeClassCache>,
    hysteresis_l0: HashSet<ChunkCoord>,
    pending_gen: PendingGenQueue,
    in_flight_gen: HashMap<ChunkCoord, u64>,
    needs_mesh: HashSet<ChunkCoord>,
    ready_mesh: HashSet<ChunkCoord>,
    ready_mesh_scratch: Vec<(i128, ChunkCoord)>,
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
            focus_chunk: ChunkCoord::default(),
            lod_quality: LodQuality::default(),
            lod_tree: LodTree::default(),
            node_class_cache: RefCell::new(NodeClassCache::default()),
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
        self.lod_tree.clear();
        self.node_class_cache.borrow_mut().clear();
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
        has_dirty: impl Fn(LodCoord) -> bool,
    ) -> LodCutDiff {
        let mut class_cache = self.node_class_cache.borrow_mut();
        let diff = self.lod_tree.update(view, content, |node, _, _| {
            if has_dirty(node) {
                RegionClass::MaybeSurface
            } else {
                class_cache.classify_lod_node(generator, node)
            }
        });
        class_cache.sync_roots(self.lod_tree.root_bounds());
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
        self.pending_gen.push(coord, self.focus_chunk)
    }

    #[inline]
    pub(super) fn sort_pending_gen(&mut self) {
        self.pending_gen.note_focus(self.focus_chunk);
    }

    #[inline]
    pub(super) fn pop_pending_gen(&mut self) -> Option<ChunkCoord> {
        self.pending_gen.pop(self.focus_chunk)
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
        self.pending_gen.retain(focus_chunk, |c| {
            !in_flight_gen.contains_key(&c) && keep(lod_tree, c)
        });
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
    pub(super) fn has_pending_l0_mesh(&self, coord: ChunkCoord) -> bool {
        self.needs_mesh.contains(&coord)
            || self.ready_mesh.contains(&coord)
            || self.in_flight_mesh.contains_key(&coord)
    }

    pub(super) fn take_sorted_ready_mesh_scratch(
        &mut self,
        center: ChunkCoord,
    ) -> Vec<(i128, ChunkCoord)> {
        let mut ready = std::mem::take(&mut self.ready_mesh_scratch);
        ready.clear();
        ready.extend(
            self.ready_mesh
                .iter()
                .copied()
                .map(|coord| (distance_sq(center, coord), coord)),
        );
        ready.sort_unstable_by_key(|&(dist2, _)| dist2);
        ready
    }

    #[inline]
    pub(super) fn restore_ready_mesh_scratch(&mut self, mut scratch: Vec<(i128, ChunkCoord)>) {
        scratch.clear();
        self.ready_mesh_scratch = scratch;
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

    pub(super) fn retain_pending_lod(&mut self, mut keep: impl FnMut(&LodTree, LodCoord) -> bool) {
        let lod_tree = &self.lod_tree;
        self.pending_lod.retain(|lod| keep(lod_tree, lod));
    }

    pub(super) fn reclassify_and_sort_pending_lod(
        &mut self,
        focus_chunk: ChunkCoord,
        classify: impl FnMut(LodCoord) -> (Option<u8>, i128),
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
    pub(super) fn cache_get(&mut self, lod: LodCoord, spec: TransitionSpec) -> CachedMesh {
        self.mesh_cache.get(lod, spec)
    }

    #[inline]
    pub(super) fn cache_insert(
        &mut self,
        lod: LodCoord,
        spec: TransitionSpec,
        mesh: Option<Arc<PackedTerrainMesh>>,
    ) {
        self.mesh_cache.insert(lod, spec, mesh);
    }

    #[inline]
    pub(super) fn cache_invalidate(&mut self, lod: LodCoord) {
        self.mesh_cache.invalidate(lod);
    }
}
