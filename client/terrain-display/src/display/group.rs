use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use replica::PresentationView;
use space::ChunkKey;
use world_state::{ContextStatus, SourceManifest};

use crate::{DisplayGroupId, DisplayIssue, DisplayRecord, DisplayTicket};

use super::source;

pub(super) enum WorkState {
    Idle,
    Rebuild,
    Fresh,
    Loading {
        ticket: DisplayTicket,
        keys: HashSet<ChunkKey>,
    },
    Waiting {
        key: ChunkKey,
        keys: HashSet<ChunkKey>,
    },
    BlockedInput {
        keys: HashSet<ChunkKey>,
        issue: DisplayIssue,
    },
    BlockedMesh {
        sources: Arc<SourceManifest>,
        speculative: bool,
        required: Option<usize>,
        issue: DisplayIssue,
    },
}

impl WorkState {
    pub(super) const fn is_queued(&self) -> bool {
        matches!(self, Self::Idle | Self::Rebuild)
    }
}

pub(super) struct Entry {
    pub(super) group: DisplayGroupId,
    pub(super) work: WorkState,
    pub(super) displayed: Option<DisplayRecord>,
}

/// 单个目标对常用统计与安装容量的贡献；旧显示和替换任务共用一个输出槽位。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct EntryContribution {
    pub(super) meshes: usize,
    pub(super) mesh_bytes: usize,
    pub(super) output_slots: usize,
    pub(super) waiting: usize,
    pub(super) blocked: usize,
}

impl EntryContribution {
    pub(super) fn replace(&mut self, old: Self, new: Self) {
        self.meshes = self.meshes - old.meshes + new.meshes;
        self.mesh_bytes = self.mesh_bytes - old.mesh_bytes + new.mesh_bytes;
        self.output_slots = self.output_slots - old.output_slots + new.output_slots;
        self.waiting = self.waiting - old.waiting + new.waiting;
        self.blocked = self.blocked - old.blocked + new.blocked;
    }
}

/// 安装容量重试所依赖的目标自身条件；构建自身超限由输入变化重试。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CapacityCondition {
    required: Option<usize>,
    old_bytes: Option<usize>,
}

impl Entry {
    pub(super) fn capacity_condition(&self) -> Option<CapacityCondition> {
        match self.work {
            WorkState::BlockedMesh {
                required, issue, ..
            } if !matches!(issue, DisplayIssue::BuildBytes { .. }) => Some(CapacityCondition {
                required,
                old_bytes: self
                    .displayed
                    .as_ref()
                    .map(|record| record.memory_usage().total_bytes()),
            }),
            _ => None,
        }
    }

    pub(super) fn contribution(&self) -> EntryContribution {
        EntryContribution {
            meshes: usize::from(self.displayed.is_some()),
            mesh_bytes: self
                .displayed
                .as_ref()
                .map_or(0, |record| record.memory_usage().total_bytes()),
            output_slots: usize::from(
                self.displayed.is_some() || matches!(self.work, WorkState::Loading { .. }),
            ),
            waiting: usize::from(matches!(self.work, WorkState::Waiting { .. })),
            blocked: usize::from(matches!(
                self.work,
                WorkState::BlockedInput { .. } | WorkState::BlockedMesh { .. }
            )),
        }
    }

    // 显示与工作分别保留来源，旧显示仍可因独有来源的上下文变化而撤下。
    pub(super) fn dependencies(&self) -> HashSet<ChunkKey> {
        let mut keys = self.displayed.as_ref().map_or_else(HashSet::new, |record| {
            record.sources().chunk_keys().collect()
        });
        match &self.work {
            WorkState::Loading { keys: work, .. }
            | WorkState::Waiting { keys: work, .. }
            | WorkState::BlockedInput { keys: work, .. } => keys.extend(work),
            WorkState::BlockedMesh { sources, .. } => keys.extend(sources.chunk_keys()),
            WorkState::Idle | WorkState::Rebuild | WorkState::Fresh => {}
        }
        keys
    }

    pub(super) fn refresh(&mut self, view: &PresentationView, free_bytes: usize) {
        let fresh = self.displayed.as_mut().is_some_and(|displayed| {
            match source::check(displayed.sources(), displayed.speculative, view) {
                source::Check::Unchanged => true,
                source::Check::Rebound {
                    sources,
                    speculative,
                } => displayed.rebind_sources(
                    sources,
                    speculative,
                    free_bytes + displayed.memory_usage().total_bytes(),
                ),
                source::Check::Stale => false,
            }
        });
        if !fresh
            && self.displayed.as_ref().is_some_and(|displayed| {
                displayed.speculative
                    || displayed.sources().context_status(|key| view.snapshot(key))
                        == ContextStatus::Changed
            })
        {
            self.displayed = None;
        }
        match &mut self.work {
            WorkState::Loading { .. } => return,
            WorkState::BlockedMesh {
                sources,
                speculative,
                ..
            } => match source::check(sources, *speculative, view) {
                source::Check::Unchanged => return,
                source::Check::Rebound {
                    sources: rebound,
                    speculative: predicted,
                } => {
                    *sources = Arc::new(rebound);
                    *speculative = predicted;
                    return;
                }
                source::Check::Stale => {}
            },
            // 编码载荷压缩不改变 Brick 历史，相关重查仍须重新 gather 与计费。
            WorkState::BlockedInput { .. } => {
                self.work = WorkState::Idle;
                return;
            }
            _ => {}
        }
        self.work = if fresh && matches!(self.work, WorkState::Rebuild) {
            WorkState::Rebuild
        } else if fresh {
            WorkState::Fresh
        } else {
            WorkState::Idle
        };
    }
}

pub(super) struct DisplayGroup {
    pub(super) view: PresentationView,
    pub(super) center: ChunkKey,
    pub(super) keys: HashSet<ChunkKey>,
    pub(super) dependents: HashMap<ChunkKey, HashSet<ChunkKey>>,
}

impl DisplayGroup {
    pub(super) fn targets_using(&self, sources: &HashSet<ChunkKey>) -> HashSet<ChunkKey> {
        sources
            .iter()
            .filter_map(|key| self.dependents.get(key))
            .flatten()
            .copied()
            .collect()
    }

    pub(super) fn reindex(
        &mut self,
        target: ChunkKey,
        old: &HashSet<ChunkKey>,
        new: &HashSet<ChunkKey>,
    ) {
        for source in old.difference(new) {
            if let Some(targets) = self.dependents.get_mut(source) {
                targets.remove(&target);
                if targets.is_empty() {
                    self.dependents.remove(source);
                } else if targets.capacity() > targets.len().saturating_mul(4) {
                    targets.shrink_to_fit();
                }
            }
        }
        // 最后一个桶移除时立即释放，模式切换等非成员变化也不保留空表高水位。
        if self.dependents.is_empty() {
            self.dependents = HashMap::new();
        }
        for source in new.difference(old) {
            self.dependents.entry(*source).or_default().insert(target);
        }
    }

    // 成员批次承担过量容量回收，普通来源刷新只处理实际命中的局部集合差。
    pub(super) fn reclaim_membership_capacity(&mut self) {
        if self.keys.is_empty() {
            self.keys = HashSet::new();
        } else if self.keys.capacity() > self.keys.len().saturating_mul(4) {
            self.keys.shrink_to_fit();
        }
        if self.dependents.is_empty() {
            self.dependents = HashMap::new();
        } else if self.dependents.capacity() > self.dependents.len().saturating_mul(4) {
            self.dependents.shrink_to_fit();
        }
    }
}
