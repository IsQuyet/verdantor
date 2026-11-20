use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use replica::ConfirmedView;
use space::ChunkKey;
use world_state::{ContextStatus, SourceManifest};

use crate::{DisplayGroupId, DisplayIssue, DisplayRecord, DisplayTicket};

pub(super) enum WorkState {
    Idle,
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
        required: Option<usize>,
        issue: DisplayIssue,
    },
}

pub(super) struct Entry {
    pub(super) group: DisplayGroupId,
    pub(super) work: WorkState,
    pub(super) displayed: Option<DisplayRecord>,
}

impl Entry {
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
            WorkState::Idle | WorkState::Fresh => {}
        }
        keys
    }

    pub(super) fn refresh(&mut self, view: &ConfirmedView) {
        if self.displayed.as_ref().is_some_and(|displayed| {
            displayed.sources().context_status(|key| view.snapshot(key)) == ContextStatus::Changed
        }) {
            self.displayed = None;
        }
        match &self.work {
            WorkState::Loading { .. } => return,
            WorkState::BlockedMesh { sources, .. } if sources.matches(|key| view.snapshot(key)) => {
                return;
            }
            // 编码载荷压缩不改变 Brick 历史，相关重查仍须重新 gather 与计费。
            WorkState::BlockedInput { .. } => {
                self.work = WorkState::Idle;
                return;
            }
            _ => {}
        }
        self.work = if self
            .displayed
            .as_ref()
            .is_some_and(|displayed| displayed.sources().matches(|key| view.snapshot(key)))
        {
            WorkState::Fresh
        } else {
            WorkState::Idle
        };
    }
}

pub(super) struct DisplayGroup {
    pub(super) view: Arc<ConfirmedView>,
    pub(super) center: ChunkKey,
    pub(super) keys: HashSet<ChunkKey>,
    pub(super) dependents: HashMap<ChunkKey, HashSet<ChunkKey>>,
}

impl DisplayGroup {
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
