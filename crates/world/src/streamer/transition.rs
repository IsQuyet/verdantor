//! LOD 原子换挡依赖闭包、共享 L0 Halo 影响判定与空祖先安全退场。

mod cluster;
mod dirty_index;

use std::collections::{HashMap, HashSet};

use mesher::TransitionFace;
use voxel::CHUNK_EDGE;

pub(super) use self::cluster::PriorityDepMemo;
use crate::{lod::LodCoord, streamer::EditedVoxels};

#[inline]
pub(super) const fn opposite_face(face: TransitionFace) -> TransitionFace {
    match face {
        TransitionFace::NegX => TransitionFace::PosX,
        TransitionFace::PosX => TransitionFace::NegX,
        TransitionFace::NegY => TransitionFace::PosY,
        TransitionFace::PosY => TransitionFace::NegY,
        TransitionFace::NegZ => TransitionFace::PosZ,
        TransitionFace::PosZ => TransitionFace::NegZ,
    }
}

/// 判定本次体素编辑是否触及粗节点 `lod` 的真实 `36³` 共享 L0 Halo 采样带（`[-2*step, span + step]`）。
///
/// 空输入或体素跨度溢出时保守返回 `true`，避免漏刷；未触及 Halo 的远端编辑返回 `false`，不制造伪刷新。
pub(super) fn edited_voxels_touch_lod_halo(lod: LodCoord, edited: EditedVoxels<'_>) -> bool {
    if lod.level == 0 {
        return false;
    }
    let Some(origin) = lod.origin_voxel() else {
        return true;
    };
    let step = 1_i128 << lod.level;
    let span = i128::from(CHUNK_EDGE) * step;
    let lo = [
        i128::from(origin[0]) - 2 * step,
        i128::from(origin[1]) - 2 * step,
        i128::from(origin[2]) - 2 * step,
    ];
    let hi = [
        i128::from(origin[0]) + span + step,
        i128::from(origin[1]) + span + step,
        i128::from(origin[2]) + span + step,
    ];
    let in_halo = |v: [i64; 3]| {
        let p = [i128::from(v[0]), i128::from(v[1]), i128::from(v[2])];
        p[0] >= lo[0]
            && p[0] <= hi[0]
            && p[1] >= lo[1]
            && p[1] <= hi[1]
            && p[2] >= lo[2]
            && p[2] <= hi[2]
    };
    match edited {
        EditedVoxels::Points(pts) => pts.is_empty() || pts.iter().copied().any(in_halo),
        EditedVoxels::UndoEntries(entries) => {
            entries.is_empty()
                || entries
                    .iter()
                    .any(|e| in_halo([e.world.x, e.world.y, e.world.z]))
        }
    }
}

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
pub(super) enum ClusterAttempt {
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
pub(super) struct ClusterScratch {
    pub(super) cluster: Vec<TransitionAction>,
    visited: HashSet<TransitionAction>,
    queue: Vec<TransitionAction>,
    /// 单轮（两次状态变更之间）已确证因依赖未就绪而不可释放的动作集合，消除失败巨团的 O(N²) 重复 BFS。
    pub(super) known_blocked: HashSet<TransitionAction>,
    /// 本次簇搜索记录的反向依赖边 `dep -> [act, ...]`，命中未就绪点时精确回溯标黑全部可达祖先并生成完整唤醒边。
    rev_edges: HashMap<TransitionAction, Vec<TransitionAction>>,
    /// 本次反向标黑新加入 `known_blocked` 的无环单跳唤醒边 `(dep, parent)`，确保每个被标黑跳过的分支动作均有通向真实阻塞点的唤醒链。
    pub(super) blocked_waiter_edges: Vec<(TransitionAction, TransitionAction)>,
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
/// 仅在状态变化时入队受影响的过渡动作与空祖先退场检查；释放失败时沿最小阻塞路径注册 O(1) 单跳等待者，
/// 待对应 `LodCoord` 或下游动作状态推进时精确唤醒，保持与全表扫描语义逐项等价。
#[derive(Default)]
pub(super) struct TransitionDirtyState {
    dirty_actions: Vec<TransitionAction>,
    dirty_actions_set: HashSet<TransitionAction>,
    dirty_stale_cleanup: Vec<LodCoord>,
    dirty_stale_cleanup_set: HashSet<LodCoord>,
    dirty_staged_cleanup: Vec<LodCoord>,
    dirty_staged_cleanup_set: HashSet<LodCoord>,
    pub(super) empty_retire_dirty: bool,
    lod_waiters: HashMap<LodCoord, Vec<TransitionAction>>,
    action_waiters: HashMap<TransitionAction, Vec<TransitionAction>>,
    scratch: ClusterScratch,
    #[cfg(test)]
    pub(super) flush_action_checks: usize,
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
        self.empty_retire_dirty = false;
        self.lod_waiters.clear();
        self.action_waiters.clear();
        self.scratch.clear_all();
    }

    pub(super) fn clear_when_idle(&mut self) {
        self.dirty_actions.clear();
        self.dirty_actions_set.clear();
        self.dirty_stale_cleanup.clear();
        self.dirty_stale_cleanup_set.clear();
        self.dirty_staged_cleanup.clear();
        self.dirty_staged_cleanup_set.clear();
        self.empty_retire_dirty = false;
        self.lod_waiters.clear();
        self.action_waiters.clear();
        self.scratch.known_blocked.clear();
    }

    pub(super) fn clear_waiters(&mut self) {
        self.lod_waiters.clear();
        self.action_waiters.clear();
    }

    #[inline]
    pub(super) fn take_scratch(&mut self) -> ClusterScratch {
        std::mem::take(&mut self.scratch)
    }

    #[inline]
    pub(super) fn restore_scratch(&mut self, scratch: ClusterScratch) {
        self.scratch = scratch;
    }

    #[inline]
    pub(super) fn has_pending_work(&self) -> bool {
        self.empty_retire_dirty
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
    pub(super) fn pop_action(&mut self) -> Option<TransitionAction> {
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
    pub(super) fn pop_stale_cleanup(&mut self) -> Option<LodCoord> {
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
    pub(super) fn pop_staged_cleanup(&mut self) -> Option<LodCoord> {
        let lod = self.dirty_staged_cleanup.pop()?;
        self.dirty_staged_cleanup_set.remove(&lod);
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

    pub(super) fn record_failed_attempt(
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
        self.flush_empty_retire_runs = 0;
    }

    #[cfg(test)]
    pub(super) fn waiter_entry_counts(&self) -> (usize, usize) {
        (self.lod_waiters.len(), self.action_waiters.len())
    }
}
