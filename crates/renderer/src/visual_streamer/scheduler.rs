//! 流式调度核心：待建 LOD 队列、主循环 poll/光照预算与优先调度入口。

mod dispatch;
mod l0_residency;
mod view;

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use rayon::prelude::*;
use voxel::{ChunkCoord, LodCoord};
use world::VoxelWorld;

use super::{
    DEFAULT_INTERACTIVE_LIGHT_BUDGET, INTERACTIVE_GEN_LIMIT_THRESHOLD, LIGHT_MICRO_BATCH_SEEDS,
    VisualEvent, VisualStreamer, streamer_pool, transition::TransitionAction, world_distance_sq,
};
use crate::{lighting::ChunkLightSummary, lod_tree::FastHashMap};

/// 粗节点 `TransitionSpec` 依赖半径（同层曼哈顿距离 `<= 2`）的全部 25 个偏移量。
const MANHATTAN_2_OFFSETS: [[i64; 3]; 25] = [
    [0, 0, 0],
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
    [-2, 0, 0],
    [2, 0, 0],
    [0, -2, 0],
    [0, 2, 0],
    [0, 0, -2],
    [0, 0, 2],
    [-1, -1, 0],
    [-1, 1, 0],
    [1, -1, 0],
    [1, 1, 0],
    [-1, 0, -1],
    [-1, 0, 1],
    [1, 0, -1],
    [1, 0, 1],
    [0, -1, -1],
    [0, -1, 1],
    [0, 1, -1],
    [0, 1, 1],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CoarsenEntry {
    level: u8,
    dist2: i128,
    lod: LodCoord,
}

impl Ord for CoarsenEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.level
            .cmp(&other.level)
            .then_with(|| other.dist2.cmp(&self.dist2))
    }
}

impl PartialOrd for CoarsenEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RegularEntry {
    dist2: i128,
    lod: LodCoord,
}

impl Ord for RegularEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.dist2.cmp(&self.dist2)
    }
}

impl PartialOrd for RegularEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn coarsen_coord(entry: &CoarsenEntry) -> LodCoord {
    entry.lod
}

#[inline]
fn regular_coord(entry: &RegularEntry) -> LodCoord {
    entry.lod
}

fn heap_sift_up<T: Ord>(
    heap: &mut [T],
    pos: &mut HashMap<LodCoord, (bool, usize)>,
    is_coarsen: bool,
    mut idx: usize,
    coord_of: fn(&T) -> LodCoord,
) -> bool {
    let mut moved = false;
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        if heap[idx] > heap[parent] {
            heap.swap(idx, parent);
            pos.insert(coord_of(&heap[idx]), (is_coarsen, idx));
            idx = parent;
            moved = true;
        } else {
            break;
        }
    }
    pos.insert(coord_of(&heap[idx]), (is_coarsen, idx));
    moved
}

fn heap_sift_down<T: Ord>(
    heap: &mut [T],
    pos: &mut HashMap<LodCoord, (bool, usize)>,
    is_coarsen: bool,
    mut idx: usize,
    coord_of: fn(&T) -> LodCoord,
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
            pos.insert(coord_of(&heap[idx]), (is_coarsen, idx));
            idx = best;
        } else {
            break;
        }
    }
    pos.insert(coord_of(&heap[idx]), (is_coarsen, idx));
}

fn heapify<T: Ord>(
    heap: &mut [T],
    pos: &mut HashMap<LodCoord, (bool, usize)>,
    is_coarsen: bool,
    coord_of: fn(&T) -> LodCoord,
) {
    for (i, item) in heap.iter().enumerate() {
        pos.insert(coord_of(item), (is_coarsen, i));
    }
    if heap.len() > 1 {
        for i in (0..heap.len() / 2).rev() {
            heap_sift_down(heap, pos, is_coarsen, i, coord_of);
        }
    }
}

fn heap_pop<T: Ord>(
    heap: &mut Vec<T>,
    pos: &mut HashMap<LodCoord, (bool, usize)>,
    is_coarsen: bool,
    coord_of: fn(&T) -> LodCoord,
) -> Option<LodCoord> {
    if heap.is_empty() {
        return None;
    }
    let root = heap.swap_remove(0);
    let coord = coord_of(&root);
    pos.remove(&coord);
    if !heap.is_empty() {
        heap_sift_down(heap, pos, is_coarsen, 0, coord_of);
    }
    Some(coord)
}

fn heap_remove_at<T: Ord>(
    heap: &mut Vec<T>,
    pos: &mut HashMap<LodCoord, (bool, usize)>,
    is_coarsen: bool,
    idx: usize,
    coord_of: fn(&T) -> LodCoord,
) {
    let _ = heap.swap_remove(idx);
    if idx < heap.len() {
        let moved_up = heap_sift_up(heap, pos, is_coarsen, idx, coord_of);
        if !moved_up {
            heap_sift_down(heap, pos, is_coarsen, idx, coord_of);
        }
    }
}

/// 粗尺度（`L1..=L4`）待构网双索引二叉堆（消除远景粗化饥饿与每帧全表重排）。
#[derive(Default, Clone)]
pub(super) struct PendingLodQueue {
    coarsen: Vec<CoarsenEntry>,
    regular: Vec<RegularEntry>,
    pos: HashMap<LodCoord, (bool, usize)>,
}

impl PendingLodQueue {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.pos.len()
    }

    #[inline]
    pub(super) fn contains(&self, lod: LodCoord) -> bool {
        self.pos.contains_key(&lod)
    }

    pub(super) fn clear(&mut self) {
        self.coarsen.clear();
        self.regular.clear();
        self.pos.clear();
    }

    pub(super) fn push_coarsen(&mut self, level: u8, dist2: i128, lod: LodCoord) -> bool {
        if self.pos.contains_key(&lod) {
            return false;
        }
        let idx = self.coarsen.len();
        self.coarsen.push(CoarsenEntry { level, dist2, lod });
        heap_sift_up(&mut self.coarsen, &mut self.pos, true, idx, coarsen_coord);
        true
    }

    pub(super) fn push_regular(&mut self, dist2: i128, lod: LodCoord) -> bool {
        if self.pos.contains_key(&lod) {
            return false;
        }
        let idx = self.regular.len();
        self.regular.push(RegularEntry { dist2, lod });
        heap_sift_up(&mut self.regular, &mut self.pos, false, idx, regular_coord);
        true
    }

    pub(super) fn remove(&mut self, lod: LodCoord) -> bool {
        let Some((is_coarsen, idx)) = self.pos.remove(&lod) else {
            return false;
        };
        if is_coarsen {
            heap_remove_at(&mut self.coarsen, &mut self.pos, true, idx, coarsen_coord);
        } else {
            heap_remove_at(&mut self.regular, &mut self.pos, false, idx, regular_coord);
        }
        true
    }

    pub(super) fn pop_fair(&mut self, prefer_coarsen: bool) -> Option<LodCoord> {
        if prefer_coarsen {
            heap_pop(&mut self.coarsen, &mut self.pos, true, coarsen_coord)
                .or_else(|| heap_pop(&mut self.regular, &mut self.pos, false, regular_coord))
        } else {
            heap_pop(&mut self.regular, &mut self.pos, false, regular_coord)
                .or_else(|| heap_pop(&mut self.coarsen, &mut self.pos, true, coarsen_coord))
        }
    }

    pub(super) fn sort_all(&mut self) {
        heapify(&mut self.coarsen, &mut self.pos, true, coarsen_coord);
        heapify(&mut self.regular, &mut self.pos, false, regular_coord);
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(LodCoord) -> bool) {
        let pos = &mut self.pos;
        let mut coarsen_changed = false;
        self.coarsen.retain(|entry| {
            if keep(entry.lod) {
                true
            } else {
                pos.remove(&entry.lod);
                coarsen_changed = true;
                false
            }
        });
        let mut regular_changed = false;
        self.regular.retain(|entry| {
            if keep(entry.lod) {
                true
            } else {
                pos.remove(&entry.lod);
                regular_changed = true;
                false
            }
        });
        if coarsen_changed {
            heapify(&mut self.coarsen, &mut self.pos, true, coarsen_coord);
        }
        if regular_changed {
            heapify(&mut self.regular, &mut self.pos, false, regular_coord);
        }
    }

    pub(super) fn reclassify_and_sort(
        &mut self,
        mut classify: impl FnMut(LodCoord) -> (Option<u8>, i128),
    ) {
        if self.pos.is_empty() {
            return;
        }
        let mut prev_coarsen = std::mem::take(&mut self.coarsen);
        let mut prev_regular = std::mem::take(&mut self.regular);
        for entry in prev_coarsen.drain(..) {
            let (coarsen_lvl, dist2) = classify(entry.lod);
            if let Some(level) = coarsen_lvl {
                self.coarsen.push(CoarsenEntry {
                    level,
                    dist2,
                    lod: entry.lod,
                });
            } else {
                self.regular.push(RegularEntry {
                    dist2,
                    lod: entry.lod,
                });
            }
        }
        for entry in prev_regular.drain(..) {
            let (coarsen_lvl, dist2) = classify(entry.lod);
            if let Some(level) = coarsen_lvl {
                self.coarsen.push(CoarsenEntry {
                    level,
                    dist2,
                    lod: entry.lod,
                });
            } else {
                self.regular.push(RegularEntry {
                    dist2,
                    lod: entry.lod,
                });
            }
        }
        self.sort_all();
    }

    pub(super) fn coarsen_coords(&self) -> Vec<LodCoord> {
        self.coarsen.iter().map(|entry| entry.lod).collect()
    }

    pub(super) fn reclassify_single(&mut self, lod: LodCoord, new_level: Option<u8>) {
        let Some(&(is_coarsen, idx)) = self.pos.get(&lod) else {
            return;
        };
        let dist2 = if is_coarsen {
            self.coarsen[idx].dist2
        } else {
            self.regular[idx].dist2
        };
        if is_coarsen
            && let Some(lvl) = new_level
            && self.coarsen[idx].level == lvl
        {
            return;
        }
        if !is_coarsen && new_level.is_none() {
            return;
        }
        self.remove(lod);
        if let Some(lvl) = new_level {
            self.push_coarsen(lvl, dist2, lod);
        } else {
            self.push_regular(dist2, lod);
        }
    }
}

impl VisualStreamer {
    /// 非阻塞收集已完成区块与视觉网格事件，并按默认时间预算消化光照与补齐后台在途任务。
    pub fn poll(&mut self, world: &VoxelWorld, out_events: &mut Vec<VisualEvent>) {
        let light_budget = if self.config.max_in_flight_gen <= INTERACTIVE_GEN_LIMIT_THRESHOLD {
            DEFAULT_INTERACTIVE_LIGHT_BUDGET
        } else {
            Duration::MAX
        };
        self.poll_with_budget(world, light_budget, out_events);
    }

    /// 按显式墙钟时间预算非阻塞推进流式收集、光照求解与后台派发（`Duration::MAX` 表示不限时全量消化）。
    pub fn poll_with_budget(
        &mut self,
        world: &VoxelWorld,
        light_budget: Duration,
        out_events: &mut Vec<VisualEvent>,
    ) {
        while let Ok(done) = self.done_rx.try_recv() {
            self.handle_done(world, done);
        }
        self.flush_ready_transitions(world, out_events);
        let budget = (light_budget != Duration::MAX).then_some(light_budget);
        self.flush_pending_light(world, out_events, budget);
        self.dispatch_pending(world);
        if self.delivery.has_pending_transitions() {
            self.flush_ready_transitions(world, out_events);
        }
        let residency = &self.residency;
        self.lighting
            .flush_pending_unloads(out_events, |c| residency.has_chunk(c));
    }

    fn flush_pending_light(
        &mut self,
        world: &VoxelWorld,
        events: &mut Vec<VisualEvent>,
        budget: Option<Duration>,
    ) {
        if self.lighting.pending_dirty_is_empty()
            && self.lighting.pending_summary_extract_is_empty()
        {
            self.lighting.drain_unpushed_tile_events(events);
            return;
        }
        if budget.is_none() {
            if !self.lighting.pending_summary_extract_is_empty() {
                let residency = &self.residency;
                let pending = self
                    .lighting
                    .take_all_pending_summary_extract(|c| residency.has_chunk(c));
                if !pending.is_empty() {
                    let content = &self.content;
                    let extracted: Vec<(ChunkCoord, ChunkLightSummary)> = if pending.len() > 1 {
                        streamer_pool().install(|| {
                            pending
                                .into_par_iter()
                                .map(|(c, data)| (c, ChunkLightSummary::extract(&data, content)))
                                .collect()
                        })
                    } else {
                        pending
                            .into_iter()
                            .map(|(c, data)| (c, ChunkLightSummary::extract(&data, content)))
                            .collect()
                    };
                    for (c, summary) in extracted {
                        self.lighting.upsert_summary_and_mark_dirty(c, summary);
                    }
                }
            }
            let residency = &self.residency;
            let seeds = self
                .lighting
                .take_active_pending_dirty(|c| residency.has_chunk(c));
            if !seeds.is_empty() {
                let changed = self.relight_dirty_chunks(world, &seeds);
                for tile in self.lighting.collect_tile_updates(&seeds, &changed) {
                    events.push(VisualEvent::LightUpdated(tile));
                }
            }
            self.lighting.drain_unpushed_tile_events(events);
            return;
        }

        let max_dur = budget.unwrap_or(DEFAULT_INTERACTIVE_LIGHT_BUDGET);
        let summary_budget = max_dur / 2;
        let start = Instant::now();
        let focus_chunk = self.scheduling.focus_chunk();
        if !self.lighting.pending_summary_extract_is_empty() {
            loop {
                let residency = &self.residency;
                let Some((coord, data)) = self
                    .lighting
                    .pop_nearest_pending_summary(focus_chunk, |c| residency.has_chunk(c))
                else {
                    break;
                };
                let summary = ChunkLightSummary::extract(&data, &self.content);
                self.lighting.upsert_summary_and_mark_dirty(coord, summary);
                if self.lighting.pending_summary_extract_is_empty()
                    || start.elapsed() >= summary_budget
                {
                    break;
                }
            }
        }

        let residency = &self.residency;
        if !self
            .lighting
            .prepare_interactive_dirty(focus_chunk, |c| residency.has_chunk(c))
        {
            self.lighting.drain_unpushed_tile_events(events);
            return;
        }
        let mut batch = Vec::with_capacity(LIGHT_MICRO_BATCH_SEEDS);
        loop {
            batch.clear();
            let residency = &self.residency;
            self.lighting
                .pop_interactive_batch(&mut batch, |c| residency.has_chunk(c));
            if batch.is_empty() {
                break;
            }
            let changed = self.relight_dirty_chunks(world, &batch);
            for tile in self.lighting.collect_tile_updates(&batch, &changed) {
                events.push(VisualEvent::LightUpdated(tile));
            }
            if self.lighting.pending_dirty_is_empty() || start.elapsed() >= max_dur {
                break;
            }
        }
    }

    #[inline]
    fn has_in_flight_work(&self) -> bool {
        self.scheduling.has_in_flight_work()
    }

    #[inline]
    fn local_idle_progress_snapshot(
        &self,
        events_len: usize,
    ) -> (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        bool,
        bool,
    ) {
        let (pending_gen_len, needs_mesh_len, ready_mesh_len, pending_lod_len) =
            self.scheduling.idle_progress_counts();
        let (light_dirty_len, light_unloads_len, light_unpushed) =
            self.lighting.idle_progress_counts();
        (
            events_len,
            pending_gen_len,
            needs_mesh_len,
            ready_mesh_len,
            pending_lod_len,
            light_dirty_len,
            light_unloads_len,
            self.delivery.staged_len(),
            light_unpushed,
            self.delivery.has_pending_transitions(),
        )
    }

    /// 阻塞等待所有待生成与待构网视觉任务收敛到稳态。
    pub fn wait_until_idle(&mut self, world: &VoxelWorld, out_events: &mut Vec<VisualEvent>) {
        self.poll_with_budget(world, Duration::MAX, out_events);
        while !self.is_idle() {
            if !self.has_in_flight_work() {
                let before = self.local_idle_progress_snapshot(out_events.len());
                self.poll_with_budget(world, Duration::MAX, out_events);
                if self.is_idle() {
                    break;
                }
                if !self.has_in_flight_work() {
                    let after = self.local_idle_progress_snapshot(out_events.len());
                    if after != before {
                        continue;
                    }
                    debug_assert!(false, "调度队列非空且本地零进展时必须存在可等待的后台任务");
                    break;
                }
            }
            let Ok(done) = self.done_rx.recv() else {
                break;
            };
            self.handle_done(world, done);
            while let Ok(more) = self.done_rx.try_recv() {
                self.handle_done(world, more);
            }
            self.poll_with_budget(world, Duration::MAX, out_events);
        }
    }

    /// 仅限单元测试：若有在途后台任务，则按通道事件阻塞等待至少一个回包到达（带安全超时防死锁），
    /// 随后排空已就绪回包并执行一次不限时 `poll_with_budget`。
    #[cfg(test)]
    pub(crate) fn wait_one_done_and_poll(
        &mut self,
        world: &VoxelWorld,
        out_events: &mut Vec<VisualEvent>,
    ) {
        if self.has_in_flight_work() {
            let done = self
                .done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("等待后台视觉任务回包超时（可能发生死锁）");
            self.handle_done(world, done);
            while let Ok(more) = self.done_rx.try_recv() {
                self.handle_done(world, more);
            }
        }
        self.poll_with_budget(world, Duration::MAX, out_events);
    }

    /// 仅限单元测试：移除指定 `L0` 块的待构网登记，用于确定性停在“兄弟已就绪、仅缺目标块”的中间态。
    #[cfg(test)]
    pub(crate) fn defer_pending_l0_mesh_for_test(&mut self, coord: ChunkCoord) {
        self.scheduling.remove_pending_mesh(coord);
    }

    /// 仅限单元测试：返回当前是否仍有在途后台生成或构网任务。
    #[cfg(test)]
    pub(crate) fn has_in_flight_work_for_test(&self) -> bool {
        self.has_in_flight_work()
    }

    pub(super) fn refresh_coarsening_priorities(&mut self) {
        let mut best_act: FastHashMap<TransitionAction, u8> = FastHashMap::default();
        let mut buckets: [Vec<TransitionAction>; voxel::LOD_LEVEL_COUNT] = Default::default();
        for anc in self.delivery.stale_ancestor_counts_iter() {
            if anc.level > 0 && self.is_desired(anc) && !self.is_delivered(anc) {
                let root = TransitionAction::Deliver(anc);
                best_act.insert(root, anc.level);
                buckets[anc.level as usize].push(root);
            }
        }
        if best_act.is_empty() {
            let scheduling = &self.scheduling;
            let mut changed_lods = Vec::new();
            let had_ancestor_flip = self.delivery.clear_coarsening_priorities_collecting(
                |lod| scheduling.pending_lod_contains(lod),
                &mut changed_lods,
            );
            self.apply_coarsening_priority_updates(&changed_lods, had_ancestor_flip);
            return;
        }
        let include_l0_leaves = !self.delivery.pending_spec_updates_is_empty();
        let mut memo = super::transition::PriorityDepMemo::default();
        let mut priorities: HashMap<LodCoord, u8> = HashMap::new();
        for prio in (1..voxel::LOD_LEVEL_COUNT).rev() {
            let prio_u8 = prio as u8;
            while let Some(act) = buckets[prio].pop() {
                if best_act.get(&act).copied().unwrap_or(0) > prio_u8 {
                    continue;
                }
                match act {
                    TransitionAction::Deliver(lod) | TransitionAction::UpdateSpec(lod) => {
                        if lod.level > 0 {
                            priorities
                                .entry(lod)
                                .and_modify(|p| *p = (*p).max(prio_u8))
                                .or_insert(prio_u8);
                        }
                        self.push_action_dependencies_memoized(act, &mut memo, &mut |dep| {
                            if prio_u8 > best_act.get(&dep).copied().unwrap_or(0) {
                                best_act.insert(dep, prio_u8);
                                buckets[prio].push(dep);
                            }
                        });
                    }
                    TransitionAction::Refine(anc) => {
                        self.for_each_desired_leaf_for_priority(
                            anc,
                            include_l0_leaves,
                            &mut |leaf| {
                                if leaf.level > 0 && !self.is_delivered(leaf) {
                                    priorities
                                        .entry(leaf)
                                        .and_modify(|p| *p = (*p).max(prio_u8))
                                        .or_insert(prio_u8);
                                }
                                self.push_leaf_boundary_deps_memoized(
                                    leaf,
                                    &mut memo,
                                    &mut |dep| {
                                        if prio_u8 > best_act.get(&dep).copied().unwrap_or(0) {
                                            best_act.insert(dep, prio_u8);
                                            buckets[prio].push(dep);
                                        }
                                    },
                                );
                            },
                        );
                    }
                }
            }
        }
        let scheduling = &self.scheduling;
        let mut changed_lods = Vec::new();
        let had_ancestor_flip = self.delivery.replace_coarsening_priorities_collecting(
            priorities,
            |lod| scheduling.pending_lod_contains(lod),
            &mut changed_lods,
        );
        self.apply_coarsening_priority_updates(&changed_lods, had_ancestor_flip);
    }

    fn apply_coarsening_priority_updates(
        &mut self,
        changed_lods: &[LodCoord],
        had_ancestor_flip: bool,
    ) {
        if changed_lods.is_empty() && !had_ancestor_flip {
            return;
        }
        let focus = self.scheduling.focus_chunk();
        if self.scheduling.pending_lod_needs_reclassify(focus) {
            return;
        }
        for &lod in changed_lods {
            let new_level = self.delivery.coarsening_priority_level(lod);
            self.scheduling
                .reclassify_pending_lod_single(lod, new_level);
        }
        if had_ancestor_flip {
            let delivery = &self.delivery;
            self.scheduling
                .reclassify_pending_lod_coarsen_entries(|lod| {
                    delivery.coarsening_priority_level(lod)
                });
        }
    }

    #[inline]
    fn refresh_coarsening_priorities_if_dirty(&mut self) {
        if self.delivery.coarsening_priorities_dirty() {
            self.refresh_coarsening_priorities();
        }
    }

    pub(super) fn coarsening_priority_level(&self, lod: LodCoord) -> Option<u8> {
        self.delivery.coarsening_priority_level(lod)
    }

    pub(super) fn enqueue_pending_lod(
        &mut self,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
        sort_immediately: bool,
    ) {
        if self.scheduling.pending_lod_contains(lod) {
            return;
        }
        let dist2 = world_distance_sq(focus_chunk, lod);
        if !sort_immediately {
            if let Some(lvl) = self.coarsening_priority_level(lod) {
                self.scheduling
                    .push_pending_lod_coarsen(lvl, dist2, lod, focus_chunk);
            } else {
                self.scheduling
                    .push_pending_lod_regular(dist2, lod, focus_chunk);
            }
            return;
        }
        if self.delivery.coarsening_priorities_dirty() {
            self.scheduling
                .push_pending_lod_regular(dist2, lod, focus_chunk);
            self.reclassify_and_sort_pending_lod(focus_chunk);
            return;
        }
        if let Some(lvl) = self.coarsening_priority_level(lod) {
            let _ = self
                .scheduling
                .push_pending_lod_coarsen(lvl, dist2, lod, focus_chunk);
        } else {
            let _ = self
                .scheduling
                .push_pending_lod_regular(dist2, lod, focus_chunk);
        }
    }

    pub(super) fn reclassify_and_sort_pending_lod(&mut self, focus_chunk: ChunkCoord) {
        self.refresh_coarsening_priorities_if_dirty();
        if self.scheduling.pending_lod_is_empty() {
            self.scheduling.clear_pending_lod_reclassify(focus_chunk);
            return;
        }
        if !self.scheduling.pending_lod_needs_reclassify(focus_chunk) {
            return;
        }
        let delivery = &self.delivery;
        self.scheduling
            .reclassify_and_sort_pending_lod(focus_chunk, |lod| {
                (
                    delivery.coarsening_priority_level(lod),
                    world_distance_sq(focus_chunk, lod),
                )
            });
    }
}
