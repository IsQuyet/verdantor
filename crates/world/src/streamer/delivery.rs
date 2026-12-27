//! 视觉交付与原子换挡子系统：独占管理 `delivered`、`staged_meshes`、`stale_*`、粗化优先级与增量过渡脏索引。

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use mesher::{SurfaceGeometry, TransitionSpec};
use voxel::ChunkCoord;

use super::{
    delivery_key::{DeliveredNode, DeliveryKey, StagedNode},
    transition::{ClusterAttempt, ClusterScratch, TransitionAction, TransitionDirtyState},
};
use crate::lod::{LOD_LEVEL_COUNT, LodCoord, MAX_LOD_LEVEL};

/// 视觉交付表、暂存换挡表与增量过渡状态机（全部字段严格私有）。
pub(super) struct VisualDelivery {
    /// 按 LOD 层级分桶的唯一权威已交付节点表（统一封装 `DeliveryKey` 与 `non_empty` 标记）。
    delivered: [HashMap<ChunkCoord, DeliveredNode>; LOD_LEVEL_COUNT],
    /// 等待原子换挡栅栏的唯一权威暂存网格表（网格与完整 `DeliveryKey` 不可分割）。
    staged_meshes: HashMap<LodCoord, StagedNode>,
    stale_delivered: HashSet<LodCoord>,
    /// 每个粗祖先当前覆盖的 `stale_delivered` 严格后代计数（替代每帧全表重建 `stale_ancestors`）。
    stale_ancestor_counts: HashMap<LodCoord, u32>,
    /// `stale_delivered` 中当前处于空覆盖（`!delivered_non_empty`）的粗节点候选子集，供空祖先退场增量检查。
    empty_stale_refine_candidates: HashSet<LodCoord>,
    /// 当前在屏且期望 `TransitionSpec` 与已交付 `DeliveryKey` 不一致的粗节点增量集合。
    pending_spec_updates: HashSet<LodCoord>,
    /// 由真实换挡依赖图前向传播得到的粗化优先级映射（覆盖直接粗化节点及多跳传递 `UpdateSpec` 依赖）。
    coarsening_priorities: HashMap<LodCoord, u8>,
    /// 粗化优先级映射脏标志；仅在 `stale_ancestor_counts` 或 `pending_spec_updates` 变化时按需重算。
    coarsening_priorities_dirty: bool,
    /// `stale_ancestor_counts` 自上次队列重分类以来是否发生 0<->1 支撑变化（有界布尔脏标）。
    stale_ancestor_classification_dirty: bool,
    #[cfg(test)]
    coarsening_priority_rebuilds: usize,
    #[cfg(test)]
    stale_full_scans: usize,
    /// 增量过渡脏队列与单跳阻塞等待索引（替代 `flush_ready_transitions` 每帧全表重扫）。
    transitions: TransitionDirtyState,
}

impl VisualDelivery {
    pub(super) fn new() -> Self {
        Self {
            delivered: std::array::from_fn(|_| HashMap::new()),
            staged_meshes: HashMap::new(),
            stale_delivered: HashSet::new(),
            stale_ancestor_counts: HashMap::new(),
            empty_stale_refine_candidates: HashSet::new(),
            pending_spec_updates: HashSet::new(),
            coarsening_priorities: HashMap::new(),
            coarsening_priorities_dirty: false,
            stale_ancestor_classification_dirty: false,
            #[cfg(test)]
            coarsening_priority_rebuilds: 0,
            #[cfg(test)]
            stale_full_scans: 0,
            transitions: TransitionDirtyState::default(),
        }
    }

    pub(super) fn clear(&mut self) {
        for bucket in &mut self.delivered {
            bucket.clear();
        }
        self.staged_meshes.clear();
        self.stale_delivered.clear();
        self.stale_ancestor_counts.clear();
        self.empty_stale_refine_candidates.clear();
        self.pending_spec_updates.clear();
        self.coarsening_priorities.clear();
        self.coarsening_priorities_dirty = false;
        self.stale_ancestor_classification_dirty = false;
        #[cfg(test)]
        {
            self.coarsening_priority_rebuilds = 0;
            self.stale_full_scans = 0;
        }
        self.transitions.clear();
    }

    #[inline]
    pub(super) fn is_delivered(&self, lod: LodCoord) -> bool {
        self.delivered[lod.level as usize].contains_key(&lod.coord)
    }

    #[inline]
    pub(super) fn delivered_node(&self, lod: LodCoord) -> Option<DeliveredNode> {
        self.delivered[lod.level as usize].get(&lod.coord).copied()
    }

    #[inline]
    pub(super) fn delivered_non_empty(&self, lod: LodCoord) -> bool {
        self.delivered_node(lod).is_some_and(|n| n.non_empty)
    }

    #[inline]
    pub(super) fn highest_delivered_lod(&self) -> u8 {
        (1..=MAX_LOD_LEVEL)
            .rev()
            .find(|&lvl| !self.delivered[lvl as usize].is_empty())
            .unwrap_or(0)
    }

    #[inline]
    pub(super) fn lod_delivered_counts(&self) -> [usize; LOD_LEVEL_COUNT] {
        std::array::from_fn(|i| self.delivered[i].len())
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn delivered_bucket(&self, level: u8) -> &HashMap<ChunkCoord, DeliveredNode> {
        &self.delivered[level as usize]
    }

    /// 写入在屏交付表并同步 `empty_stale_refine_candidates`；若为首次交付则返回 `true`。
    pub(super) fn insert_delivered(
        &mut self,
        lod: LodCoord,
        node: DeliveredNode,
    ) -> Option<DeliveredNode> {
        debug_assert!(
            (lod.level == 0) == !matches!(node.key, DeliveryKey::Coarse { .. }),
            "DeliveryKey 变体必须与 LodCoord 层级一致: {lod:?} vs {:?}",
            node.key
        );
        if lod.level > 0 {
            if node.non_empty {
                self.empty_stale_refine_candidates.remove(&lod);
            } else if self.stale_delivered.contains(&lod) {
                self.empty_stale_refine_candidates.insert(lod);
                self.transitions.empty_retire_dirty = true;
            }
        }
        self.delivered[lod.level as usize].insert(lod.coord, node)
    }

    /// 从在屏交付表移除并同步清理 `pending_spec_updates` 与 `empty_stale_refine_candidates`。
    pub(super) fn remove_delivered(&mut self, lod: LodCoord) -> Option<DeliveredNode> {
        if lod.level > 0 {
            if self.pending_spec_updates.remove(&lod) {
                self.coarsening_priorities_dirty = true;
            }
            self.empty_stale_refine_candidates.remove(&lod);
        }
        self.delivered[lod.level as usize].remove(&lod.coord)
    }

    #[inline]
    pub(super) fn staged_contains(&self, lod: LodCoord) -> bool {
        self.staged_meshes.contains_key(&lod)
    }

    #[inline]
    pub(super) fn staged_key(&self, lod: LodCoord) -> Option<DeliveryKey> {
        self.staged_meshes.get(&lod).map(|s| s.key)
    }

    #[inline]
    pub(super) fn staged_is_empty(&self) -> bool {
        self.staged_meshes.is_empty()
    }

    #[inline]
    pub(super) fn staged_len(&self) -> usize {
        self.staged_meshes.len()
    }

    #[inline]
    pub(super) fn staged_keys(&self) -> Vec<LodCoord> {
        self.staged_meshes.keys().copied().collect()
    }

    #[inline]
    pub(super) fn insert_staged(
        &mut self,
        lod: LodCoord,
        key: DeliveryKey,
        geometry: Arc<SurfaceGeometry>,
    ) {
        debug_assert!(
            (lod.level == 0) == !matches!(key, DeliveryKey::Coarse { .. }),
            "暂存节点 DeliveryKey 变体必须与层级一致: {lod:?} vs {key:?}"
        );
        self.staged_meshes.insert(lod, StagedNode { geometry, key });
    }

    #[inline]
    pub(super) fn remove_staged(&mut self, lod: LodCoord) -> Option<StagedNode> {
        self.staged_meshes.remove(&lod)
    }

    #[inline]
    pub(super) fn mark_staged_l0_invalidated(&mut self, coord: ChunkCoord) {
        let lod = LodCoord::l0(coord);
        if self.staged_meshes.contains_key(&lod) {
            self.transitions.mark_staged_cleanup_dirty(lod);
        }
    }

    #[inline]
    pub(super) fn is_stale(&self, lod: LodCoord) -> bool {
        self.stale_delivered.contains(&lod)
    }

    #[inline]
    pub(super) fn stale_is_empty(&self) -> bool {
        self.stale_delivered.is_empty()
    }

    #[inline]
    pub(super) fn stale_keys(&self) -> Vec<LodCoord> {
        self.stale_delivered.iter().copied().collect()
    }

    #[inline]
    pub(super) fn stale_ancestor_count(&self, lod: LodCoord) -> u32 {
        self.stale_ancestor_counts.get(&lod).copied().unwrap_or(0)
    }

    #[inline]
    pub(super) fn stale_ancestor_counts_is_empty(&self) -> bool {
        self.stale_ancestor_counts.is_empty()
    }

    #[inline]
    pub(super) fn stale_ancestor_counts_iter(&self) -> impl Iterator<Item = LodCoord> + '_ {
        self.stale_ancestor_counts.keys().copied()
    }

    pub(super) fn insert_stale_raw(&mut self, lod: LodCoord) -> bool {
        if !self.stale_delivered.insert(lod) {
            return false;
        }
        let mut ancestor_support_changed = false;
        if lod.level > 0 && !self.delivered_non_empty(lod) {
            self.empty_stale_refine_candidates.insert(lod);
            self.transitions.empty_retire_dirty = true;
        }
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            let entry = self.stale_ancestor_counts.entry(cur).or_insert(0);
            if *entry == 0 {
                ancestor_support_changed = true;
            }
            *entry += 1;
        }
        if lod.level > 0 || ancestor_support_changed {
            self.coarsening_priorities_dirty = true;
        }
        if ancestor_support_changed {
            self.stale_ancestor_classification_dirty = true;
        }
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        true
    }

    /// 移除 `stale_delivered` 条目并递减祖先计数；唤醒计数归零祖先的邻块 `UpdateSpec`。
    pub(super) fn remove_stale(&mut self, lod: LodCoord) -> bool {
        if !self.stale_delivered.remove(&lod) {
            return false;
        }
        let mut ancestor_support_changed = false;
        self.empty_stale_refine_candidates.remove(&lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Refine(lod));
        let mut cur = lod;
        while cur.level < MAX_LOD_LEVEL {
            cur = cur.parent();
            let mut became_zero = false;
            if let Some(count) = self.stale_ancestor_counts.get_mut(&cur) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    became_zero = true;
                }
            }
            if became_zero {
                ancestor_support_changed = true;
                self.stale_ancestor_counts.remove(&cur);
                for (_, dir) in crate::lod_tree::TRANSITION_FACE_DIRS {
                    if let Some(nb_c) = cur.coord.offset(dir[0], dir[1], dir[2]) {
                        let nb = LodCoord::new(cur.level, nb_c);
                        if self.pending_spec_updates.contains(&nb) {
                            self.transitions
                                .mark_action_dirty(TransitionAction::UpdateSpec(nb));
                        }
                    }
                }
            }
        }
        if lod.level > 0 || ancestor_support_changed {
            self.coarsening_priorities_dirty = true;
        }
        if ancestor_support_changed {
            self.stale_ancestor_classification_dirty = true;
        }
        true
    }

    #[inline]
    pub(super) fn has_empty_stale_candidates(&self) -> bool {
        !self.empty_stale_refine_candidates.is_empty()
    }

    #[inline]
    pub(super) fn empty_stale_candidates_copied(&self) -> Vec<LodCoord> {
        self.empty_stale_refine_candidates.iter().copied().collect()
    }

    #[inline]
    pub(super) fn pending_spec_contains(&self, lod: LodCoord) -> bool {
        self.pending_spec_updates.contains(&lod)
    }

    #[inline]
    pub(super) fn pending_spec_updates_is_empty(&self) -> bool {
        self.pending_spec_updates.is_empty()
    }

    #[inline]
    pub(super) fn pending_spec_remove(&mut self, lod: LodCoord) -> bool {
        if self.pending_spec_updates.remove(&lod) {
            self.coarsening_priorities_dirty = true;
            true
        } else {
            false
        }
    }

    #[inline]
    pub(super) fn pending_spec_keys(&self) -> Vec<LodCoord> {
        self.pending_spec_updates.iter().copied().collect()
    }

    pub(super) fn apply_pending_spec_update(&mut self, lod: LodCoord, needs: bool) -> bool {
        if needs {
            if self.pending_spec_updates.insert(lod) {
                self.coarsening_priorities_dirty = true;
            }
        } else if self.pending_spec_updates.remove(&lod) {
            self.coarsening_priorities_dirty = true;
            self.transitions
                .wake_action_waiters(TransitionAction::UpdateSpec(lod));
            if !self.empty_stale_refine_candidates.is_empty() {
                self.transitions.empty_retire_dirty = true;
            }
        }
        needs
    }

    pub(super) fn rebuild_pending_spec_updates_full(
        &mut self,
        mut needs_spec_update: impl FnMut(LodCoord, Option<TransitionSpec>) -> bool,
    ) {
        let prev = std::mem::take(&mut self.pending_spec_updates);
        for lvl in 1..=MAX_LOD_LEVEL {
            for (&coord, node) in &self.delivered[lvl as usize] {
                let lod = LodCoord::new(lvl, coord);
                if needs_spec_update(lod, node.key.coarse_spec()) {
                    self.pending_spec_updates.insert(lod);
                }
            }
        }
        let had_prev = !prev.is_empty();
        for lod in prev {
            if !self.pending_spec_updates.contains(&lod) {
                self.transitions
                    .wake_action_waiters(TransitionAction::UpdateSpec(lod));
            }
        }
        if had_prev
            || !self.pending_spec_updates.is_empty()
            || !self.stale_ancestor_counts.is_empty()
            || !self.coarsening_priorities.is_empty()
        {
            self.coarsening_priorities_dirty = true;
        }
    }

    #[inline]
    pub(super) fn coarsening_priorities_dirty(&self) -> bool {
        self.coarsening_priorities_dirty
    }

    #[inline]
    pub(super) fn mark_coarsening_priorities_dirty(&mut self) {
        self.coarsening_priorities_dirty = true;
    }

    pub(super) fn clear_coarsening_priorities_collecting(
        &mut self,
        mut affects_pending: impl FnMut(LodCoord) -> bool,
        changed_lods: &mut Vec<LodCoord>,
    ) -> bool {
        let had_ancestor_flip = self.stale_ancestor_classification_dirty;
        for &lod in self.coarsening_priorities.keys() {
            if affects_pending(lod) {
                changed_lods.push(lod);
            }
        }
        self.coarsening_priorities.clear();
        self.coarsening_priorities_dirty = false;
        self.stale_ancestor_classification_dirty = false;
        had_ancestor_flip
    }

    pub(super) fn replace_coarsening_priorities_collecting(
        &mut self,
        priorities: HashMap<LodCoord, u8>,
        mut affects_pending: impl FnMut(LodCoord) -> bool,
        changed_lods: &mut Vec<LodCoord>,
    ) -> bool {
        let had_ancestor_flip = self.stale_ancestor_classification_dirty;
        for (&lod, &new_lvl) in &priorities {
            if self.coarsening_priorities.get(&lod).copied() != Some(new_lvl)
                && affects_pending(lod)
            {
                changed_lods.push(lod);
            }
        }
        for &lod in self.coarsening_priorities.keys() {
            if !priorities.contains_key(&lod) && affects_pending(lod) {
                changed_lods.push(lod);
            }
        }
        self.coarsening_priorities = priorities;
        self.coarsening_priorities_dirty = false;
        self.stale_ancestor_classification_dirty = false;
        #[cfg(test)]
        {
            self.coarsening_priority_rebuilds += 1;
        }
        had_ancestor_flip
    }

    #[cfg(test)]
    pub(super) fn dirty_state_summary(
        &self,
    ) -> (usize, usize, usize, usize, usize, bool, bool, bool) {
        (
            self.stale_delivered.len(),
            self.stale_ancestor_counts.len(),
            self.empty_stale_refine_candidates.len(),
            self.pending_spec_updates.len(),
            self.coarsening_priorities.len(),
            self.coarsening_priorities_dirty,
            self.stale_ancestor_classification_dirty,
            self.transitions.has_pending_work(),
        )
    }

    #[cfg(test)]
    pub(super) fn has_zero_pending_or_dirty_state(&self) -> bool {
        self.stale_delivered.is_empty()
            && self.stale_ancestor_counts.is_empty()
            && self.empty_stale_refine_candidates.is_empty()
            && self.pending_spec_updates.is_empty()
            && self.coarsening_priorities.is_empty()
            && !self.coarsening_priorities_dirty
            && !self.stale_ancestor_classification_dirty
            && !self.transitions.has_pending_work()
    }

    #[inline]
    pub(super) fn coarsening_priority_in_map(&self, lod: LodCoord) -> bool {
        self.coarsening_priorities.contains_key(&lod)
    }

    #[inline]
    pub(super) fn coarsening_priority_level(&self, lod: LodCoord) -> Option<u8> {
        if lod.level == 0 {
            return None;
        }
        if self.stale_ancestor_count(lod) > 0 {
            return Some(lod.level);
        }
        self.coarsening_priorities.get(&lod).copied()
    }

    #[inline]
    pub(super) fn has_pending_transitions(&self) -> bool {
        self.transitions.has_pending_work()
    }

    #[inline]
    pub(super) fn clear_transitions_when_idle(&mut self) {
        self.transitions.clear_when_idle();
        if self.stale_ancestor_counts.is_empty() && self.coarsening_priorities.is_empty() {
            self.coarsening_priorities_dirty = false;
            self.stale_ancestor_classification_dirty = false;
        }
    }

    #[inline]
    pub(super) fn mark_empty_retire_dirty(&mut self) {
        self.transitions.empty_retire_dirty = true;
    }

    #[inline]
    pub(super) fn take_empty_retire_dirty(&mut self) -> bool {
        let was = self.transitions.empty_retire_dirty;
        self.transitions.empty_retire_dirty = false;
        was
    }

    #[inline]
    pub(super) fn mark_action_dirty(&mut self, act: TransitionAction) {
        self.transitions.mark_action_dirty(act);
    }

    #[inline]
    pub(super) fn pop_action(&mut self) -> Option<TransitionAction> {
        self.transitions.pop_action()
    }

    #[inline]
    pub(super) fn mark_stale_cleanup_dirty(&mut self, lod: LodCoord) {
        self.transitions.mark_stale_cleanup_dirty(lod);
    }

    #[inline]
    pub(super) fn pop_stale_cleanup(&mut self) -> Option<LodCoord> {
        self.transitions.pop_stale_cleanup()
    }

    #[inline]
    pub(super) fn mark_staged_cleanup_dirty(&mut self, lod: LodCoord) {
        self.transitions.mark_staged_cleanup_dirty(lod);
    }

    #[inline]
    pub(super) fn pop_staged_cleanup(&mut self) -> Option<LodCoord> {
        self.transitions.pop_staged_cleanup()
    }

    #[inline]
    pub(super) fn wake_lod(&mut self, lod: LodCoord) {
        self.transitions.wake_lod(lod);
    }

    #[inline]
    pub(super) fn wake_action_waiters(&mut self, act: TransitionAction) {
        self.transitions.wake_action_waiters(act);
    }

    #[inline]
    pub(super) fn wake_lod_and_action(&mut self, lod: LodCoord, act: TransitionAction) {
        self.transitions.wake_lod(lod);
        self.transitions.wake_action_waiters(act);
    }

    #[inline]
    pub(super) fn take_transition_scratch(&mut self) -> ClusterScratch {
        self.transitions.take_scratch()
    }

    #[inline]
    pub(super) fn restore_transition_scratch(&mut self, scratch: ClusterScratch) {
        self.transitions.restore_scratch(scratch);
    }

    #[inline]
    pub(super) fn record_failed_attempt(
        &mut self,
        attempt: ClusterAttempt,
        blocked_waiter_edges: &[(TransitionAction, TransitionAction)],
    ) {
        self.transitions
            .record_failed_attempt(attempt, blocked_waiter_edges);
    }

    fn lod_touches_coarsening_graph(&self, lod: LodCoord) -> bool {
        if self.stale_ancestor_count(lod) > 0
            || self.coarsening_priorities.contains_key(&lod)
            || self.pending_spec_updates.contains(&lod)
            || self.stale_delivered.contains(&lod)
        {
            return true;
        }
        let mut cur = lod;
        loop {
            for (_, dir) in crate::lod_tree::TRANSITION_FACE_DIRS {
                if let Some(c) = cur.coord.offset(dir[0], dir[1], dir[2]) {
                    let nb = LodCoord::new(cur.level, c);
                    if self.stale_ancestor_count(nb) > 0
                        || self.coarsening_priorities.contains_key(&nb)
                        || self.pending_spec_updates.contains(&nb)
                        || self.stale_delivered.contains(&nb)
                    {
                        return true;
                    }
                }
            }
            if cur.level >= MAX_LOD_LEVEL {
                break;
            }
            cur = cur.parent();
            if self.stale_delivered.contains(&cur) || self.coarsening_priorities.contains_key(&cur)
            {
                return true;
            }
        }
        false
    }

    pub(super) fn on_lod_delivered(&mut self, lod: LodCoord) {
        if lod.level > 0
            && !self.stale_ancestor_counts.is_empty()
            && !self.coarsening_priorities_dirty
            && self.lod_touches_coarsening_graph(lod)
        {
            self.coarsening_priorities_dirty = true;
        }
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
    }

    pub(super) fn on_lod_unloaded(&mut self, lod: LodCoord) {
        self.transitions.wake_lod(lod);
        self.transitions
            .wake_action_waiters(TransitionAction::Refine(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::Deliver(lod));
        self.transitions
            .wake_action_waiters(TransitionAction::UpdateSpec(lod));
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
    }

    pub(super) fn on_lod_refresh_completed(&mut self, lod: LodCoord) {
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
        self.transitions.wake_lod(lod);
    }

    pub(super) fn mark_all_transitions_dirty_with(
        &mut self,
        is_eligible_refine: impl Fn(LodCoord) -> bool,
    ) {
        self.transitions.clear_waiters();
        if !self.empty_stale_refine_candidates.is_empty() {
            self.transitions.empty_retire_dirty = true;
        }
        let stale_lods: Vec<LodCoord> = self.stale_delivered.iter().copied().collect();
        for stale in stale_lods {
            if is_eligible_refine(stale) {
                self.transitions
                    .mark_action_dirty(TransitionAction::Refine(stale));
            } else {
                self.transitions.mark_stale_cleanup_dirty(stale);
            }
        }
        let staged_lods: Vec<LodCoord> = self.staged_meshes.keys().copied().collect();
        for lod in staged_lods {
            self.transitions.mark_staged_cleanup_dirty(lod);
        }
    }

    #[cfg(test)]
    pub(super) fn delivered_coarse_specs(&self) -> HashMap<LodCoord, TransitionSpec> {
        let mut out = HashMap::new();
        for (lvl, map) in self.delivered.iter().enumerate().skip(1) {
            for (&coord, node) in map {
                if let Some(spec) = node.key.coarse_spec() {
                    out.insert(LodCoord::new(lvl as u8, coord), spec);
                }
            }
        }
        out
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn note_flush_action_check(&mut self) {
        self.transitions.flush_action_checks += 1;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn note_flush_empty_retire_run(&mut self) {
        self.transitions.flush_empty_retire_runs += 1;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn assert_delivery_indexes(
        &self,
        content_rev_of: impl Fn(LodCoord) -> u64,
        needs_spec_update: impl Fn(LodCoord) -> bool,
    ) {
        for (coord, node) in &self.delivered[0] {
            assert!(
                !matches!(node.key, DeliveryKey::Coarse { .. }),
                "delivered[0] 节点 {coord:?} 不得携带 Coarse 交付键"
            );
        }
        for lvl in 1..=MAX_LOD_LEVEL {
            for (&coord, node) in &self.delivered[lvl as usize] {
                let lod = LodCoord::new(lvl, coord);
                let DeliveryKey::Coarse { content_rev, .. } = node.key else {
                    panic!(
                        "delivered[{lvl}] 节点 {coord:?} 必须携带 Coarse 交付键，实得 {:?}",
                        node.key
                    );
                };
                assert!(
                    content_rev <= content_rev_of(lod),
                    "delivered[{lvl}] 节点 {coord:?} 的 content_rev({content_rev}) 不得超前于权威代次({})",
                    content_rev_of(lod)
                );
            }
        }
        for (&lod, staged) in &self.staged_meshes {
            assert_eq!(
                lod.level == 0,
                !matches!(staged.key, DeliveryKey::Coarse { .. }),
                "staged_meshes 节点 {lod:?} 的 DeliveryKey 变体必须与层级一致"
            );
        }

        let mut expected_anc_counts: HashMap<LodCoord, u32> = HashMap::new();
        let mut expected_empty_candidates: HashSet<LodCoord> = HashSet::new();
        for &d in &self.stale_delivered {
            if d.level > 0 && !self.delivered_non_empty(d) {
                expected_empty_candidates.insert(d);
            }
            let mut cur = d;
            while cur.level < MAX_LOD_LEVEL {
                cur = cur.parent();
                *expected_anc_counts.entry(cur).or_insert(0) += 1;
            }
        }
        assert_eq!(
            self.stale_ancestor_counts, expected_anc_counts,
            "stale_ancestor_counts 必须与 stale_delivered 逐项一致"
        );
        assert_eq!(
            self.empty_stale_refine_candidates, expected_empty_candidates,
            "empty_stale_refine_candidates 必须与空覆盖 stale 粗节点集合一致"
        );

        let mut expected_pending_specs: HashSet<LodCoord> = HashSet::new();
        for lvl in 1..=MAX_LOD_LEVEL {
            for &coord in self.delivered[lvl as usize].keys() {
                let lod = LodCoord::new(lvl, coord);
                if needs_spec_update(lod) {
                    expected_pending_specs.insert(lod);
                }
            }
        }
        assert_eq!(
            self.pending_spec_updates, expected_pending_specs,
            "pending_spec_updates 必须与已交付粗块中 needs_delivered_spec_update 全集逐项一致"
        );
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn staged_geometry(&self, lod: LodCoord) -> Option<&Arc<SurfaceGeometry>> {
        self.staged_meshes.get(&lod).map(|s| &s.geometry)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn staged_node(&self, lod: LodCoord) -> Option<&StagedNode> {
        self.staged_meshes.get(&lod)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn stale_delivered(&self) -> &HashSet<LodCoord> {
        &self.stale_delivered
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn empty_stale_refine_candidates_is_empty(&self) -> bool {
        self.empty_stale_refine_candidates.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pending_spec_updates(&self) -> &HashSet<LodCoord> {
        &self.pending_spec_updates
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn coarsening_priorities(&self) -> &HashMap<LodCoord, u8> {
        &self.coarsening_priorities
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn coarsening_priority_rebuilds(&self) -> usize {
        self.coarsening_priority_rebuilds
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn note_stale_full_scan(&mut self) {
        self.stale_full_scans += 1;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn stale_full_scans(&self) -> usize {
        self.stale_full_scans
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn reset_stale_full_scans(&mut self) {
        self.stale_full_scans = 0;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn reset_coarsening_priority_rebuilds(&mut self) {
        self.coarsening_priority_rebuilds = 0;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn transitions(&self) -> &TransitionDirtyState {
        &self.transitions
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn transitions_mut(&mut self) -> &mut TransitionDirtyState {
        &mut self.transitions
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn delivered_is_empty(&self) -> bool {
        self.delivered.iter().all(HashMap::is_empty)
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn delivered_screen_state(&self) -> HashMap<LodCoord, bool> {
        self.delivered
            .iter()
            .enumerate()
            .flat_map(|(lvl, map)| {
                map.iter()
                    .map(move |(&c, node)| (LodCoord::new(lvl as u8, c), node.non_empty))
            })
            .collect()
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn delivered_all_coords(&self) -> HashSet<LodCoord> {
        self.delivered
            .iter()
            .enumerate()
            .flat_map(|(lvl, map)| map.keys().map(move |&c| LodCoord::new(lvl as u8, c)))
            .collect()
    }
}
