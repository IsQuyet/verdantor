//! LOD 原子换挡依赖闭包、过渡面/棱影响盒、空祖先安全退场与待发换挡回滚。

mod cluster;
mod dirty_index;
mod geometry;
mod surface_free;

use std::collections::{HashMap, HashSet};

pub(super) use self::dirty_index::{is_strict_descendant, pending_l0_lifecycle_state};
pub(super) use self::geometry::compute_lod_edit_impact;
#[cfg(test)]
pub(super) use self::geometry::{
    opposite_face, transition_edge_bit, transition_edge_influence_box,
    transition_face_influence_box,
};
use crate::lod::LodCoord;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum TransitionAction {
    Refine(LodCoord),
    Deliver(LodCoord),
    UpdateSpec(LodCoord),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalReadiness {
    Ready,
    Irrelevant,
    BlockedOnLod(LodCoord),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClusterAttempt {
    Ready,
    AlreadyKnownBlocked,
    Irrelevant(TransitionAction),
    BlockedOnLod {
        lod: LodCoord,
        leaf_act: TransitionAction,
    },
    BlockedOnKnownAction {
        known_dep: TransitionAction,
        blocked_act: TransitionAction,
    },
    BlockedOnKnownChain,
}

#[derive(Default)]
struct ClusterScratch {
    cluster: Vec<TransitionAction>,
    visited: HashSet<TransitionAction>,
    queue: Vec<TransitionAction>,
    /// 单轮（两次状态变更之间）已确证因依赖未就绪而不可释放的动作集合，消除失败巨团的 O(N²) 重复 BFS。
    known_blocked: HashSet<TransitionAction>,
    /// 本次簇搜索记录的反向依赖边 `dep -> [act, ...]`，命中未就绪点时精确回溯标黑全部可达祖先并生成完整唤醒边。
    rev_edges: HashMap<TransitionAction, Vec<TransitionAction>>,
    /// 本次反向标黑新加入 `known_blocked` 的无环单跳唤醒边 `(dep, parent)`，确保每个被标黑跳过的分支动作均有通向真实阻塞点的唤醒链。
    blocked_waiter_edges: Vec<(TransitionAction, TransitionAction)>,
    back_queue: Vec<TransitionAction>,
}

impl ClusterScratch {
    fn clear_all(&mut self) {
        self.cluster.clear();
        self.visited.clear();
        self.queue.clear();
        self.known_blocked.clear();
        self.rev_edges.clear();
        self.blocked_waiter_edges.clear();
        self.back_queue.clear();
    }

    fn mark_blocked_ancestors(&mut self, start: TransitionAction) {
        self.blocked_waiter_edges.clear();
        self.back_queue.clear();
        self.known_blocked.insert(start);
        self.back_queue.push(start);
        while let Some(node) = self.back_queue.pop() {
            if let Some(parents) = self.rev_edges.get(&node) {
                for &parent in parents {
                    if self.known_blocked.insert(parent) {
                        self.blocked_waiter_edges.push((node, parent));
                        self.back_queue.push(parent);
                    }
                }
            }
        }
    }
}

/// 增量过渡脏队列与单跳阻塞等待索引。
///
/// 避免 `flush_ready_transitions` 每帧全表重扫 `staged_meshes`、`stale_delivered` 与 `delivered_lod_specs`：
/// 仅在状态变化时入队受影响的过渡动作/晋升候选/空祖先退场检查；释放失败时沿最小阻塞路径注册 O(1) 单跳等待者，
/// 待对应 `LodCoord` 或下游动作状态推进时精确唤醒，保持与全表扫描语义逐项等价。
#[derive(Default)]
pub(super) struct TransitionDirtyState {
    dirty_actions: Vec<TransitionAction>,
    dirty_actions_set: HashSet<TransitionAction>,
    dirty_stale_cleanup: Vec<LodCoord>,
    dirty_stale_cleanup_set: HashSet<LodCoord>,
    dirty_staged_cleanup: Vec<LodCoord>,
    dirty_staged_cleanup_set: HashSet<LodCoord>,
    dirty_spec_promote: Vec<LodCoord>,
    dirty_spec_promote_set: HashSet<LodCoord>,
    pub(super) empty_retire_dirty: bool,
    lod_waiters: HashMap<LodCoord, Vec<TransitionAction>>,
    action_waiters: HashMap<TransitionAction, Vec<TransitionAction>>,
    scratch: ClusterScratch,
    #[cfg(test)]
    pub(super) flush_action_checks: usize,
    #[cfg(test)]
    pub(super) flush_spec_promote_checks: usize,
    #[cfg(test)]
    pub(super) flush_empty_retire_runs: usize,
}

impl TransitionDirtyState {
    pub(super) fn clear(&mut self) {
        self.dirty_actions.clear();
        self.dirty_actions_set.clear();
        self.dirty_stale_cleanup.clear();
        self.dirty_stale_cleanup_set.clear();
        self.dirty_staged_cleanup.clear();
        self.dirty_staged_cleanup_set.clear();
        self.dirty_spec_promote.clear();
        self.dirty_spec_promote_set.clear();
        self.empty_retire_dirty = false;
        self.lod_waiters.clear();
        self.action_waiters.clear();
        self.scratch.clear_all();
    }

    fn clear_when_idle(&mut self) {
        self.dirty_actions.clear();
        self.dirty_actions_set.clear();
        self.dirty_stale_cleanup.clear();
        self.dirty_stale_cleanup_set.clear();
        self.dirty_staged_cleanup.clear();
        self.dirty_staged_cleanup_set.clear();
        self.dirty_spec_promote.clear();
        self.dirty_spec_promote_set.clear();
        self.empty_retire_dirty = false;
        self.lod_waiters.clear();
        self.action_waiters.clear();
        self.scratch.known_blocked.clear();
    }

    #[inline]
    pub(super) fn has_pending_work(&self) -> bool {
        self.empty_retire_dirty
            || !self.dirty_spec_promote.is_empty()
            || !self.dirty_stale_cleanup.is_empty()
            || !self.dirty_staged_cleanup.is_empty()
            || !self.dirty_actions.is_empty()
    }

    #[inline]
    pub(super) fn mark_action_dirty(&mut self, act: TransitionAction) {
        if self.dirty_actions_set.insert(act) {
            self.dirty_actions.push(act);
        }
    }

    #[inline]
    fn pop_action(&mut self) -> Option<TransitionAction> {
        let act = self.dirty_actions.pop()?;
        self.dirty_actions_set.remove(&act);
        Some(act)
    }

    #[inline]
    pub(super) fn mark_stale_cleanup_dirty(&mut self, lod: LodCoord) {
        if self.dirty_stale_cleanup_set.insert(lod) {
            self.dirty_stale_cleanup.push(lod);
        }
    }

    #[inline]
    fn pop_stale_cleanup(&mut self) -> Option<LodCoord> {
        let lod = self.dirty_stale_cleanup.pop()?;
        self.dirty_stale_cleanup_set.remove(&lod);
        Some(lod)
    }

    #[inline]
    pub(super) fn mark_staged_cleanup_dirty(&mut self, lod: LodCoord) {
        if self.dirty_staged_cleanup_set.insert(lod) {
            self.dirty_staged_cleanup.push(lod);
        }
    }

    #[inline]
    fn pop_staged_cleanup(&mut self) -> Option<LodCoord> {
        let lod = self.dirty_staged_cleanup.pop()?;
        self.dirty_staged_cleanup_set.remove(&lod);
        Some(lod)
    }

    #[inline]
    pub(super) fn mark_spec_promote_dirty(&mut self, lod: LodCoord) {
        if self.dirty_spec_promote_set.insert(lod) {
            self.dirty_spec_promote.push(lod);
        }
    }

    #[inline]
    fn pop_spec_promote(&mut self) -> Option<LodCoord> {
        let lod = self.dirty_spec_promote.pop()?;
        self.dirty_spec_promote_set.remove(&lod);
        Some(lod)
    }

    #[inline]
    fn register_lod_waiter(&mut self, lod: LodCoord, waiter: TransitionAction) {
        let entry = self.lod_waiters.entry(lod).or_default();
        if !entry.contains(&waiter) {
            entry.push(waiter);
        }
    }

    #[inline]
    fn register_action_waiter(&mut self, dep: TransitionAction, waiter: TransitionAction) {
        if dep == waiter {
            return;
        }
        let entry = self.action_waiters.entry(dep).or_default();
        if !entry.contains(&waiter) {
            entry.push(waiter);
        }
    }

    pub(super) fn wake_lod(&mut self, lod: LodCoord) {
        if let Some(waiters) = self.lod_waiters.remove(&lod) {
            for act in waiters {
                self.mark_action_dirty(act);
            }
        }
    }

    pub(super) fn wake_action_waiters(&mut self, act: TransitionAction) {
        if let Some(waiters) = self.action_waiters.remove(&act) {
            for parent in waiters {
                self.mark_action_dirty(parent);
            }
        }
    }

    fn record_failed_attempt(
        &mut self,
        attempt: ClusterAttempt,
        blocked_waiter_edges: &[(TransitionAction, TransitionAction)],
    ) {
        match attempt {
            ClusterAttempt::Ready | ClusterAttempt::AlreadyKnownBlocked => {}
            ClusterAttempt::Irrelevant(act) => {
                self.wake_action_waiters(act);
            }
            ClusterAttempt::BlockedOnLod { lod, leaf_act } => {
                self.register_lod_waiter(lod, leaf_act);
                for &(dep, parent) in blocked_waiter_edges {
                    self.register_action_waiter(dep, parent);
                }
            }
            ClusterAttempt::BlockedOnKnownAction {
                known_dep,
                blocked_act,
            } => {
                self.register_action_waiter(known_dep, blocked_act);
                for &(dep, parent) in blocked_waiter_edges {
                    self.register_action_waiter(dep, parent);
                }
            }
            ClusterAttempt::BlockedOnKnownChain => {
                for &(dep, parent) in blocked_waiter_edges {
                    self.register_action_waiter(dep, parent);
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn reset_test_counters(&mut self) {
        self.flush_action_checks = 0;
        self.flush_spec_promote_checks = 0;
        self.flush_empty_retire_runs = 0;
    }

    #[cfg(test)]
    pub(super) fn waiter_entry_counts(&self) -> (usize, usize) {
        (self.lod_waiters.len(), self.action_waiters.len())
    }
}
