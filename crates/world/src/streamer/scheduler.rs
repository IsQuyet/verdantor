//! 流式调度核心：待建 LOD 队列、主循环 poll/光照预算与优先调度入口。

mod dispatch;
mod l0_residency;
mod view;

use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use voxel::ChunkCoord;

use super::{
    DEFAULT_INTERACTIVE_LIGHT_BUDGET, INTERACTIVE_GEN_LIMIT_THRESHOLD, WorldEvent, WorldStreamer,
    lighting_state::SkyOcclusionContext, transition::TransitionAction, world_distance_sq,
};
use crate::lod::LodCoord;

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

/// 粗尺度（`L1..=L4`）待构网双队列（消除远景粗化饥饿与 O(N) 线性去重）。
///
/// - `coarsen`：承载解除 `stale_delivered` 细块滞留的粗化替换及其阻滞 `UpdateSpec` 邻块，
///   按 `(level ASC, Reverse(dist2))` 排列，使 `pop()` 优先派发高收益远景粗化（L4 → L3 → L2 → L1）；
/// - `regular`：承载细化、编辑刷新与新进入视窗的远景任务，按 `Reverse(dist2)` 排列保持近景优先；
/// - `set`：O(1) 成员去重索引。
#[derive(Default, Clone)]
pub(super) struct PendingLodQueue {
    coarsen: Vec<(u8, i128, LodCoord)>,
    regular: Vec<(i128, LodCoord)>,
    set: HashSet<LodCoord>,
}

impl PendingLodQueue {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.set.is_empty()
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.set.len()
    }

    #[inline]
    pub(super) fn contains(&self, lod: LodCoord) -> bool {
        self.set.contains(&lod)
    }

    pub(super) fn clear(&mut self) {
        self.coarsen.clear();
        self.regular.clear();
        self.set.clear();
    }

    pub(super) fn push_coarsen(&mut self, level: u8, dist2: i128, lod: LodCoord) -> bool {
        if !self.set.insert(lod) {
            return false;
        }
        self.coarsen.push((level, dist2, lod));
        true
    }

    pub(super) fn push_regular(&mut self, dist2: i128, lod: LodCoord) -> bool {
        if !self.set.insert(lod) {
            return false;
        }
        self.regular.push((dist2, lod));
        true
    }

    pub(super) fn pop_fair(&mut self, prefer_coarsen: bool) -> Option<LodCoord> {
        let coord = if prefer_coarsen {
            self.coarsen
                .pop()
                .map(|(_, _, c)| c)
                .or_else(|| self.regular.pop().map(|(_, c)| c))
        } else {
            self.regular
                .pop()
                .map(|(_, c)| c)
                .or_else(|| self.coarsen.pop().map(|(_, _, c)| c))
        }?;
        self.set.remove(&coord);
        Some(coord)
    }

    pub(super) fn sort_coarsen(&mut self) {
        self.coarsen
            .sort_unstable_by_key(|&(lvl, dist2, _)| (lvl, std::cmp::Reverse(dist2)));
    }

    pub(super) fn sort_regular(&mut self) {
        self.regular
            .sort_unstable_by_key(|&(dist2, _)| std::cmp::Reverse(dist2));
    }

    pub(super) fn sort_all(&mut self) {
        self.sort_coarsen();
        self.sort_regular();
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(LodCoord) -> bool) {
        let set = &mut self.set;
        self.coarsen.retain(|&(_, _, lod)| {
            if keep(lod) {
                true
            } else {
                set.remove(&lod);
                false
            }
        });
        self.regular.retain(|&(_, lod)| {
            if keep(lod) {
                true
            } else {
                set.remove(&lod);
                false
            }
        });
    }

    pub(super) fn reclassify_and_sort(
        &mut self,
        mut classify: impl FnMut(LodCoord) -> (Option<u8>, i128),
    ) {
        if self.set.is_empty() {
            return;
        }
        let mut prev_coarsen = std::mem::take(&mut self.coarsen);
        let mut prev_regular = std::mem::take(&mut self.regular);
        for (_, _, lod) in prev_coarsen.drain(..) {
            let (coarsen_lvl, dist2) = classify(lod);
            if let Some(lvl) = coarsen_lvl {
                self.coarsen.push((lvl, dist2, lod));
            } else {
                self.regular.push((dist2, lod));
            }
        }
        for (_, lod) in prev_regular.drain(..) {
            let (coarsen_lvl, dist2) = classify(lod);
            if let Some(lvl) = coarsen_lvl {
                self.coarsen.push((lvl, dist2, lod));
            } else {
                self.regular.push((dist2, lod));
            }
        }
        self.sort_coarsen();
        self.sort_regular();
    }

    #[cfg(test)]
    pub(super) fn coarsen_len(&self) -> usize {
        self.coarsen.len()
    }

    #[cfg(test)]
    pub(super) fn regular_len(&self) -> usize {
        self.regular.len()
    }

    #[cfg(test)]
    pub(super) fn assert_consistent(&self) {
        assert_eq!(
            self.coarsen.len() + self.regular.len(),
            self.set.len(),
            "PendingLodQueue 队列长度与去重集合必须一致"
        );
        let mut seen = HashSet::with_capacity(self.set.len());
        for &(_, _, c) in &self.coarsen {
            assert!(self.set.contains(&c), "coarsen 成员 {c:?} 缺失于 set");
            assert!(seen.insert(c), "PendingLodQueue 存在重复成员 {c:?}");
        }
        for &(_, c) in &self.regular {
            assert!(self.set.contains(&c), "regular 成员 {c:?} 缺失于 set");
            assert!(seen.insert(c), "PendingLodQueue 存在重复成员 {c:?}");
        }
    }
}

impl WorldStreamer {
    /// 非阻塞收集已完成区块与网格事件，并按默认时间预算消化光照与补齐后台在途任务。
    pub fn poll(&mut self, events: &mut Vec<WorldEvent>) {
        let light_budget = if self.config.max_in_flight_gen <= INTERACTIVE_GEN_LIMIT_THRESHOLD {
            Some(DEFAULT_INTERACTIVE_LIGHT_BUDGET)
        } else {
            None
        };
        self.poll_with_budget(events, light_budget);
    }

    /// 按显式墙钟毫秒预算非阻塞推进流式收集、光照求解与后台派发（`None` 表示不限时全量消化）。
    ///
    /// 本入口与 [`Self::poll`] 是全部流式视觉与光照事件的唯一对外出口：
    /// 先同步存储故障并消化后台回包、结算已就绪过渡与离场卸载，再按预算推进光照与派发后台任务，
    /// 最后收口派发期短路产生的过渡与待发 `LightUnloaded`。
    pub fn poll_with_budget(
        &mut self,
        events: &mut Vec<WorldEvent>,
        light_budget: Option<Duration>,
    ) {
        let _ = self.sync_storage_faults();
        while let Ok(done) = self.done_rx.try_recv() {
            self.handle_done(done);
        }
        self.flush_ready_transitions(events);
        let newly_faulted = self.lighting.flush_pending(
            light_budget,
            self.focus_chunk,
            SkyOcclusionContext {
                generator: self.generator,
                vdb: &self.vdb,
                vdb_present: &self.vdb_present,
                chunks: &self.chunks,
                supply: &self.l0_supply_chunks,
                faulted_chunks: &self.faulted_chunks,
                storage: self.storage.as_deref(),
                overlay: &self.lod_overlay,
            },
            events,
        );
        for (fc, reason) in newly_faulted {
            self.record_faulted_chunk_and_refresh_neighbors(fc, reason);
        }
        self.dispatch_pending();
        if self.transitions.has_pending_work() {
            self.flush_ready_transitions(events);
        }
        let chunks = &self.chunks;
        self.lighting
            .flush_pending_unloads(events, |c| chunks.contains_key(&c));
        if let Some(storage) = self.storage.as_deref() {
            let flushed_seq = storage.flushed_seq();
            if flushed_seq != self.last_evict_flushed_seq {
                self.last_evict_flushed_seq = flushed_seq;
                self.lod_overlay.evict_persisted_cold(&self.chunks, storage);
                self.evict_persisted_cold_vdb();
            }
        }
    }

    #[inline]
    fn has_in_flight_work(&self) -> bool {
        !self.in_flight_gen.is_empty()
            || !self.in_flight_mesh.is_empty()
            || !self.in_flight_lod.is_empty()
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
        bool,
    ) {
        let (light_dirty_len, light_unloads_len, light_unpushed) =
            self.lighting.idle_progress_counts();
        (
            events_len,
            self.pending_gen.len(),
            self.needs_mesh.len(),
            self.ready_mesh.len(),
            self.pending_lod.len(),
            light_dirty_len,
            light_unloads_len,
            self.staged_meshes.len(),
            light_unpushed,
            self.transitions.has_pending_work(),
            self.has_unsynced_storage_faults(),
        )
    }

    /// 阻塞等待所有待生成与待构网任务收敛到稳态（供基准与测试使用）。
    pub fn wait_until_idle(&mut self, events: &mut Vec<WorldEvent>) {
        self.poll_with_budget(events, None);
        while !self.is_idle() {
            if !self.has_in_flight_work() {
                let before = self.local_idle_progress_snapshot(events.len());
                self.poll_with_budget(events, None);
                if self.is_idle() {
                    break;
                }
                if !self.has_in_flight_work() {
                    let after = self.local_idle_progress_snapshot(events.len());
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
            self.handle_done(done);
            while let Ok(more) = self.done_rx.try_recv() {
                self.handle_done(more);
            }
            self.poll_with_budget(events, None);
        }
    }

    /// 沿真实换挡依赖图（`push_action_dependencies`）从所有待交付粗化根节点前向传播粗化优先级，
    /// 覆盖直接粗化节点与多跳传递 `UpdateSpec`/`Refine` 粗尺度依赖，消除持续近景积压下的整批粗化饿死。
    pub(super) fn refresh_coarsening_priorities(&mut self) {
        self.coarsening_priorities.clear();
        self.coarsening_priorities_dirty = false;
        if self.stale_ancestor_counts.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            self.coarsening_priority_rebuilds += 1;
        }
        let mut best_act: crate::lod_tree::FastHashMap<TransitionAction, u8> =
            crate::lod_tree::FastHashMap::default();
        // 按层级从高到低分桶出队，保证每个动作至多被最高优先级展开一次（消除跨层级重复回访）。
        let mut buckets: [Vec<TransitionAction>; crate::lod::LOD_LEVEL_COUNT] = Default::default();
        for &anc in self.stale_ancestor_counts.keys() {
            if anc.level > 0 && self.is_desired(anc) && !self.is_delivered(anc) {
                let root = TransitionAction::Deliver(anc);
                let prio = anc.level;
                if prio > best_act.get(&root).copied().unwrap_or(0) {
                    best_act.insert(root, prio);
                    buckets[prio as usize].push(root);
                }
            }
        }
        let mut memo = super::transition::PriorityDepMemo::default();
        let mut priorities: HashMap<LodCoord, u8> = HashMap::new();
        for prio in (1..crate::lod::LOD_LEVEL_COUNT).rev() {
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
                        self.for_each_desired_leaf(anc, &mut |leaf| {
                            if leaf.level > 0 && !self.is_delivered(leaf) {
                                priorities
                                    .entry(leaf)
                                    .and_modify(|p| *p = (*p).max(prio_u8))
                                    .or_insert(prio_u8);
                            }
                            self.push_leaf_boundary_deps_memoized(leaf, &mut memo, &mut |dep| {
                                if prio_u8 > best_act.get(&dep).copied().unwrap_or(0) {
                                    best_act.insert(dep, prio_u8);
                                    buckets[prio].push(dep);
                                }
                            });
                        });
                    }
                }
            }
        }
        self.coarsening_priorities = priorities;
    }

    #[inline]
    fn refresh_coarsening_priorities_if_dirty(&mut self) {
        if self.coarsening_priorities_dirty {
            self.refresh_coarsening_priorities();
        }
    }

    /// 判定粗节点 `lod` 当前是否服务于远景粗化（直接覆盖 `stale_delivered` 细块，或沿真实换挡依赖图
    /// 被粗化节点传递依赖的 `UpdateSpec`/`Refine` 粗尺度节点），若是则返回对应最高粗化层级。
    pub(super) fn coarsening_priority_level(&self, lod: LodCoord) -> Option<u8> {
        if lod.level == 0 {
            return None;
        }
        if self.stale_ancestor_count(lod) > 0 {
            return Some(lod.level);
        }
        self.coarsening_priorities.get(&lod).copied()
    }

    pub(super) fn enqueue_pending_lod(
        &mut self,
        lod: LodCoord,
        focus_chunk: ChunkCoord,
        sort_immediately: bool,
    ) {
        if self.pending_lod.contains(lod) {
            return;
        }
        let dist2 = world_distance_sq(focus_chunk, lod);
        if !sort_immediately {
            // 批量入队路径仅做去重入队，绝不在循环内抢先清脏并重建整张粗化依赖图；
            // 统一由批末 `reclassify_and_sort_pending_lod` 或 `dispatch_pending` 按脏标单次传播分类。
            if let Some(lvl) = self.coarsening_priority_level(lod) {
                self.pending_lod.push_coarsen(lvl, dist2, lod);
            } else {
                self.pending_lod.push_regular(dist2, lod);
            }
            return;
        }
        if self.coarsening_priorities_dirty {
            self.pending_lod.push_regular(dist2, lod);
            self.reclassify_and_sort_pending_lod(focus_chunk);
            return;
        }
        if let Some(lvl) = self.coarsening_priority_level(lod) {
            if self.pending_lod.push_coarsen(lvl, dist2, lod) {
                self.pending_lod.sort_coarsen();
            }
        } else if self.pending_lod.push_regular(dist2, lod) {
            self.pending_lod.sort_regular();
        }
    }

    pub(super) fn reclassify_and_sort_pending_lod(&mut self, focus_chunk: ChunkCoord) {
        self.refresh_coarsening_priorities_if_dirty();
        if self.pending_lod.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut self.pending_lod);
        pending.reclassify_and_sort(|lod| {
            (
                self.coarsening_priority_level(lod),
                world_distance_sq(focus_chunk, lod),
            )
        });
        self.pending_lod = pending;
    }
}
