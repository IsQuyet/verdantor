use std::{
    cmp::Ordering,
    collections::{BTreeSet, HashMap, HashSet},
    num::NonZeroU64,
    sync::Arc,
};

use bevy_ecs::prelude::Resource;
use compute::{ComputeExecutor, ComputeShutdown, SubmitError, TaskEvent, TaskInput};
use crossbeam_channel::TryRecvError;
use mesh::MeshError;
use rayon::ThreadPool;
use replica::{ConfirmedView, ViewChangeScope};
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ContextStatus, SourceManifest, WorldRun};

use crate::{
    DisplayBudget, DisplayError, DisplayGroupId, DisplayLimits, DisplayMemoryBreakdown,
    NaturalView,
    task::{DisplayBuild, MeshCompletion, MeshTask, TaskKey},
};

use super::{
    group::{CapacityCondition, DisplayGroup, Entry, EntryContribution, WorkState},
    record::{DisplayRecord, DisplayTicket},
};

/// 本目标当前不能准备或安装新显示的原因，不把它解释为空世界。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayIssue {
    /// 所需合法输入不在这份不可变视图中，只在视图变化后重试。
    MissingInput {
        /// 缺失的区域。
        key: ChunkKey,
    },
    /// 单个输入不能进入当前在途载荷预算。
    InputBytes {
        /// 计费溢出时为 None，不表示零字节。
        required: Option<usize>,
        /// 配置上限。
        limit: usize,
    },
    /// 单任务构建的动态载荷超过自身上限，不因其他区域释放安装容量而自动重算。
    BuildBytes {
        /// 已确认的最低所需字节数，可能包括接触裁剪工作集。
        required: usize,
        /// 单任务的实际构建上限。
        limit: usize,
    },
    /// 安装结果数已达上限。
    MeshCount,
    /// 新网格不能进入安装载荷预算，旧显示仍保留。
    MeshBytes {
        /// 新网格计费字节数。
        required: usize,
        /// 扣除被替换旧结果后可用的字节数。
        available: usize,
    },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
/// 一次推进的完成与派发统计，不以收到回报表示已经安装。
pub struct DisplayProgress {
    /// 已采用的新显示数，包括确认没有三角形的自然结果。
    pub installed: usize,
    /// 来源、生命周期或目标不再适用的回报数。
    pub stale: usize,
    /// 已派发的物理任务数。
    pub submitted: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// 目录、物理任务与当前安装载荷的统计，不计外部旧 Arc。
pub struct DisplayStats {
    /// 当前需要的区域数。
    pub targets: usize,
    /// 尚未消费回报的物理任务数，包括已经不再需要的区域。
    pub in_flight: usize,
    /// 当前安装的显示结果数。
    pub meshes: usize,
    /// 当前在途输入保守字节数。
    pub input_bytes: usize,
    /// 当前安装的显示载荷字节数。
    pub mesh_bytes: usize,
    /// 等待新不可变视图的区域数。
    pub waiting: usize,
    /// 等待容量或输入变化的区域数。
    pub blocked: usize,
}

struct InFlight {
    key: ChunkKey,
    mode: NaturalView,
    input_bytes: usize,
}

// 距离依赖组中心，完整空间与坐标直接从 key 派生，判等和排序对应同一个目标身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ReadyTarget {
    distance: u128,
    key: ChunkKey,
}

impl ReadyTarget {
    fn new(center: ChunkKey, key: ChunkKey) -> Self {
        Self {
            distance: distance(center, key),
            key,
        }
    }

    fn priority(self) -> (u128, u32, [i64; 3]) {
        (self.distance, self.key.space().0, self.key.coords())
    }
}

impl Ord for ReadyTarget {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority().cmp(&other.priority())
    }
}

impl PartialOrd for ReadyTarget {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// 单个世界运行中的自然显示派生所有者，不阻塞客户端线程等待工作。
///
/// 数据来源版本只判等，显示先后用取快照票号。上下文仍适用的新票号结果即使已落后于
/// 最新列版本也可采用，随后补建最新结果，避免连续变化时永远显示不出来。
#[derive(Resource)]
pub struct NaturalDisplay {
    identity: Arc<()>,
    run: WorldRun,
    mode: NaturalView,
    limits: DisplayLimits,
    next_ticket: Option<NonZeroU64>,
    groups: HashMap<DisplayGroupId, DisplayGroup>,
    entries: HashMap<ChunkKey, Entry>,
    in_flight: HashMap<DisplayTicket, InFlight>,
    contribution: EntryContribution,
    in_flight_bytes: usize,
    ready: BTreeSet<ReadyTarget>,
    capacity_blocked: HashSet<ChunkKey>,
    capacity_dirty: HashSet<ChunkKey>,
    capacity_observation: (usize, usize),
    executor: ComputeExecutor<TaskKey, MeshTask>,
    fault: Option<DisplayError>,
    #[cfg(test)]
    refresh_count: usize,
    #[cfg(test)]
    capacity_checks: usize,
    #[cfg(test)]
    dispatch_attempts: Vec<ChunkKey>,
}
impl NaturalDisplay {
    /// 接入宿主共用的 CPU 池，不创建第二份线程预算。
    #[must_use]
    pub fn new(run: WorldRun, pool: Arc<ThreadPool>, limits: DisplayLimits) -> Self {
        Self {
            identity: Arc::new(()),
            run,
            mode: NaturalView::default(),
            limits,
            next_ticket: Some(NonZeroU64::MIN),
            groups: HashMap::new(),
            entries: HashMap::new(),
            in_flight: HashMap::new(),
            contribution: EntryContribution::default(),
            in_flight_bytes: 0,
            ready: BTreeSet::new(),
            capacity_blocked: HashSet::new(),
            capacity_dirty: HashSet::new(),
            capacity_observation: (0, 0),
            executor: ComputeExecutor::new(pool, limits.max_in_flight),
            fault: None,
            #[cfg(test)]
            refresh_count: 0,
            #[cfg(test)]
            capacity_checks: 0,
            #[cfg(test)]
            dispatch_attempts: Vec::new(),
        }
    }

    /// 当前自然列显示采用的真实表示。
    #[must_use]
    pub const fn mode(&self) -> NaturalView {
        self.mode
    }

    /// 切换显示表示，保留确认输入并撤下旧表示的 CPU 结果。
    ///
    /// 旧在途任务仍占物理容量和输入预算，回报消费后才释放，不会作为新方式的结果采用。
    /// 相同方式不改变票号、工作状态或已安装结果。
    ///
    /// # Errors
    ///
    /// 任务域已经失败时保留原方式并返回故障。
    pub fn set_mode(&mut self, mode: NaturalView) -> Result<(), DisplayError> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        if self.mode != mode {
            self.mode = mode;
            let keys: Vec<_> = self.entries.keys().copied().collect();
            for key in keys {
                self.update_entry(key, |entry, _| {
                    entry.displayed = None;
                    entry.work = WorkState::Idle;
                });
            }
        }
        Ok(())
    }

    /// 完整重绑定本组的目标、调度中心与唯一最新确认视图，其他组保持原状。
    ///
    /// 空目标集删除本组。移除目标保留物理在途容量，重订阅仍按单调票号拒收旧回报。
    ///
    /// # Errors
    ///
    /// 总目标超限、组内重复、跨组归属冲突、运行不符或任务域已失败时原子拒绝。
    pub fn set_targets(
        &mut self,
        group: DisplayGroupId,
        center: ChunkKey,
        keys: &[ChunkKey],
        view: Arc<ConfirmedView>,
    ) -> Result<(), DisplayError> {
        self.check_view(&view)?;
        let previous = self.groups.get(&group).map_or(0, |group| group.keys.len());
        if keys.len() > self.limits.max_targets.get() - (self.entries.len() - previous) {
            return Err(DisplayError::TargetLimit {
                limit: self.limits.max_targets.get(),
            });
        }
        let mut unique = HashSet::new();
        for &key in keys {
            if !unique.insert(key) {
                return Err(DisplayError::DuplicateTarget { key });
            }
            if let Some(entry) = self.entries.get(&key)
                && entry.group != group
            {
                return Err(DisplayError::TargetConflict {
                    key,
                    owner: entry.group,
                });
            }
        }
        if unique.is_empty() {
            return self.remove_group(group);
        }
        let removed: Vec<_> = self
            .groups
            .get(&group)
            .into_iter()
            .flat_map(|old| old.keys.difference(&unique).copied())
            .collect();
        for key in removed {
            self.remove_entry(key);
        }
        if let Some(input) = self.groups.get(&group)
            && input.center != center
        {
            for &key in &input.keys {
                if matches!(self.entries[&key].work, WorkState::Idle) {
                    self.ready.remove(&ReadyTarget::new(input.center, key));
                }
            }
        }
        let input = self.groups.entry(group).or_insert_with(|| DisplayGroup {
            view: Arc::clone(&view),
            center,
            keys: HashSet::new(),
            dependents: HashMap::new(),
        });
        input.view = view;
        input.center = center;
        input.keys = unique;
        for &key in keys {
            if let std::collections::hash_map::Entry::Vacant(entry) = self.entries.entry(key) {
                let inserted = entry.insert(Entry {
                    group,
                    work: WorkState::Idle,
                    displayed: None,
                });
                self.contribution
                    .replace(EntryContribution::default(), inserted.contribution());
                self.ready.insert(ReadyTarget::new(center, key));
            } else {
                self.refresh_entry(key);
            }
        }
        if let Some(input) = self.groups.get_mut(&group) {
            input.reclaim_membership_capacity();
        }
        self.retry_capacity();
        Ok(())
    }

    /// 接收本组最新视图，并按来源索引去重重查受影响目标。
    ///
    /// Keys 必须覆盖自本组上次成功交接以来的全部实际变化，包括退出、丢弃与恢复。
    /// 仅观察切点推进且事实未变化时可传空 Keys，此时只替换组视图，后续 gather 与回报
    /// 验收读取最新输入。消费义务丢失或键集合超限时使用 Reset 复核整组。
    ///
    /// # Errors
    ///
    /// 未知组、运行不符或任务域已失败时保持原组与全部工作状态，调用方继续保留重查义务。
    pub fn apply_view_changes(
        &mut self,
        group: DisplayGroupId,
        view: &Arc<ConfirmedView>,
        scope: &ViewChangeScope,
    ) -> Result<(), DisplayError> {
        self.check_view(view)?;
        let input = self
            .groups
            .get_mut(&group)
            .ok_or(DisplayError::UnknownGroup { group })?;
        input.view = Arc::clone(view);
        let candidates: HashSet<_> = match scope {
            ViewChangeScope::Reset => input.keys.clone(),
            ViewChangeScope::Keys(keys) => keys
                .iter()
                .filter_map(|key| input.dependents.get(key))
                .flatten()
                .copied()
                .collect(),
        };
        for key in candidates {
            // 重查义务自身触发输入重试，同一 Arc 的补交与 Reset 也须完成。
            self.refresh_entry(key);
        }
        Ok(())
    }

    /// 删除整组目标与依赖索引，物理任务继续占用容量直至消费回报。
    ///
    /// 未登记的组幂等成功。
    ///
    /// # Errors
    ///
    /// 任务域已经失败时保留全部原状态并返回故障。
    pub fn remove_group(&mut self, group: DisplayGroupId) -> Result<(), DisplayError> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        if let Some(input) = self.groups.get(&group) {
            let keys: Vec<_> = input.keys.iter().copied().collect();
            for key in keys {
                self.remove_entry(key);
            }
            self.groups.remove(&group);
            self.retry_capacity();
        }
        Ok(())
    }

    fn check_view(&self, view: &ConfirmedView) -> Result<(), DisplayError> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        if let Some(point) = view.at()
            && point.run() != self.run
        {
            return Err(DisplayError::WrongRun {
                expected: self.run,
                actual: point.run(),
            });
        }
        Ok(())
    }

    // 所有 Entry 变化在同一独占调用内更新贡献集合差，索引只保存当前真实贡献。
    fn update_entry(
        &mut self,
        key: ChunkKey,
        update: impl FnOnce(&mut Entry, &Arc<ConfirmedView>),
    ) {
        let Some(entry) = self.entries.get_mut(&key) else {
            return;
        };
        let Some(group) = self.groups.get_mut(&entry.group) else {
            return;
        };
        let old = entry.dependencies();
        let old_contribution = entry.contribution();
        let old_capacity = entry.capacity_condition();
        let ready = ReadyTarget::new(group.center, key);
        if matches!(entry.work, WorkState::Idle) {
            self.ready.remove(&ready);
        }
        update(entry, &group.view);
        self.contribution
            .replace(old_contribution, entry.contribution());
        if matches!(entry.work, WorkState::Idle) {
            self.ready.insert(ready);
        }
        let new_capacity = entry.capacity_condition();
        group.reindex(key, &old, &entry.dependencies());
        self.reindex_capacity(key, old_capacity, new_capacity);
    }

    fn refresh_entry(&mut self, key: ChunkKey) {
        #[cfg(test)]
        {
            self.refresh_count += 1;
        }
        self.update_entry(key, |entry, view| entry.refresh(view));
    }

    fn remove_entry(&mut self, key: ChunkKey) {
        if let Some(entry) = self.entries.remove(&key) {
            self.contribution
                .replace(entry.contribution(), EntryContribution::default());
            if let Some(group) = self.groups.get_mut(&entry.group) {
                if matches!(entry.work, WorkState::Idle) {
                    self.ready.remove(&ReadyTarget::new(group.center, key));
                }
                group.reindex(key, &entry.dependencies(), &HashSet::new());
                group.keys.remove(&key);
            }
            self.reindex_capacity(key, entry.capacity_condition(), None);
        }
    }

    fn reindex_capacity(
        &mut self,
        key: ChunkKey,
        old: Option<CapacityCondition>,
        new: Option<CapacityCondition>,
    ) {
        if new.is_some() {
            self.capacity_blocked.insert(key);
            if old != new {
                self.capacity_dirty.insert(key);
            }
        } else {
            self.capacity_blocked.remove(&key);
            self.capacity_dirty.remove(&key);
            if self.capacity_blocked.is_empty() {
                self.capacity_blocked = HashSet::new();
            }
            if self.capacity_dirty.is_empty() {
                self.capacity_dirty = HashSet::new();
            }
        }
    }

    // 物理输入独立于目标生命周期，只随接纳与回报消费增减。
    fn insert_in_flight(&mut self, ticket: DisplayTicket, task: InFlight) {
        let bytes = task.input_bytes;
        if let Some(old) = self.in_flight.insert(ticket, task) {
            self.in_flight_bytes -= old.input_bytes;
        }
        self.in_flight_bytes += bytes;
    }

    fn remove_in_flight(&mut self, ticket: DisplayTicket) -> Option<InFlight> {
        let task = self.in_flight.remove(&ticket)?;
        self.in_flight_bytes -= task.input_bytes;
        Some(task)
    }

    pub(crate) const fn identity(&self) -> &Arc<()> {
        &self.identity
    }

    pub(crate) fn scene_keys(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.entries.keys().copied()
    }

    pub(crate) fn source_status(
        &self,
        key: ChunkKey,
        sources: &SourceManifest,
    ) -> Option<ContextStatus> {
        self.entries.get(&key).and_then(|entry| {
            let view = &self.groups.get(&entry.group)?.view;
            Some({
                // Fresh 已证明当前结果与整份不可变视图匹配。只复用同一来源对象的结论，
                // 旧票号或视图变更后的结果仍走完整上下文检查。
                if matches!(entry.work, WorkState::Fresh)
                    && entry
                        .displayed
                        .as_ref()
                        .is_some_and(|record| std::ptr::eq(record.sources(), sources))
                {
                    ContextStatus::Compatible
                } else {
                    sources.context_status(|key| view.snapshot(key))
                }
            })
        })
    }

    pub(crate) fn priority(&self, key: ChunkKey) -> (u128, u32, [i64; 3]) {
        self.entries
            .get(&key)
            .and_then(|entry| self.groups.get(&entry.group))
            .map_or((u128::MAX, key.space().0, key.coords()), |group| {
                ReadyTarget::new(group.center, key).priority()
            })
    }

    /// 取得已安装显示。`Known` 的零三角形结果与尚未准备好的 `NotResident` 不同。
    #[must_use]
    pub fn displayed(&self, key: ChunkKey) -> Lookup<&DisplayRecord> {
        self.entries
            .get(&key)
            .and_then(|entry| entry.displayed.as_ref())
            .map_or(Lookup::NotResident, Lookup::Known)
    }

    /// 当前目标的等待或容量原因，不输出伪造的空网格。
    #[must_use]
    pub fn issue(&self, key: ChunkKey) -> Option<DisplayIssue> {
        match &self.entries.get(&key)?.work {
            WorkState::Waiting { key, .. } => Some(DisplayIssue::MissingInput { key: *key }),
            WorkState::BlockedInput { issue, .. } | WorkState::BlockedMesh { issue, .. } => {
                Some(*issue)
            }
            _ => None,
        }
    }

    /// 任务域已经观察到的故障，不覆盖旧已安装结果。
    #[must_use]
    pub const fn fault(&self) -> Option<&DisplayError> {
        self.fault.as_ref()
    }

    /// 按当次预算消费结果并派发最新输入，不等待工作线程或消费者。
    ///
    /// 请求预算限制本轮开始时按组中心排序的 Idle 候选尝试数；输入缺失或临时容量不足
    /// 也占用一次尝试。安装容量仅在总量或阻塞目标自身费用条件变化后复核。
    ///
    /// # Errors
    ///
    /// 计算域故障、构建失败、回报身份不一致或票号耗尽时保留已有显示并报告。
    pub fn advance(&mut self, budget: DisplayBudget) -> Result<DisplayProgress, DisplayError> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        let mut progress = DisplayProgress::default();
        let result = self.receive(budget.results, &mut progress).and_then(|()| {
            self.retry_capacity();
            self.dispatch(budget.requests, &mut progress)
        });
        if let Err(error) = result {
            self.fault = Some(error.clone());
            return Err(error);
        }
        Ok(progress)
    }

    fn receive(
        &mut self,
        budget: usize,
        progress: &mut DisplayProgress,
    ) -> Result<(), DisplayError> {
        for _ in 0..budget {
            let event = match self.executor.try_receive() {
                Ok(event) => event,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    return Err(DisplayError::Compute {
                        key: None,
                        message: "显示计算域意外退出".to_owned(),
                    });
                }
            };
            let (tag, output) = match event {
                TaskEvent::Failed { key, message } => {
                    #[cfg(feature = "profiling")]
                    tracing::info!(target: "verdantor::profiling", key = ?key.map(|tag| tag.key), ticket = key.map(|tag| tag.ticket.value()), mode = ?key.map(|tag| tag.mode), error = %message, "render.display.fault");
                    if let Some(tag) = key {
                        self.remove_in_flight(tag.ticket);
                    }
                    return Err(DisplayError::Compute {
                        key: key.map(|tag| tag.key),
                        message,
                    });
                }
                TaskEvent::Completed { key, output } => (key, output),
            };
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.report", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode).entered();
            let Some(physical) = self.remove_in_flight(tag.ticket) else {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_ticket");
                progress.stale += 1;
                continue;
            };
            if physical.key != tag.key || physical.mode != tag.mode {
                #[cfg(feature = "profiling")]
                profile_result(tag, "invalid_identity");
                return Err(DisplayError::ResultSource { key: tag.key });
            }
            if tag.mode != self.mode {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_mode");
                progress.stale += 1;
                continue;
            }
            let Some(entry) = self.entries.get_mut(&tag.key) else {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_target");
                progress.stale += 1;
                continue;
            };
            if !matches!(entry.work, WorkState::Loading { ticket, .. } if ticket == tag.ticket) {
                #[cfg(feature = "profiling")]
                profile_result(tag, "stale_work");
                progress.stale += 1;
                continue;
            }
            self.update_entry(tag.key, |entry, _| entry.work = WorkState::Idle);
            self.complete(tag, output, progress)?;
        }
        Ok(())
    }

    fn complete(
        &mut self,
        tag: TaskKey,
        output: MeshCompletion,
        progress: &mut DisplayProgress,
    ) -> Result<(), DisplayError> {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.validate", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode).entered();
        match output {
            MeshCompletion::Cancelled => {
                #[cfg(feature = "profiling")]
                profile_result(tag, "cancelled");
            }
            MeshCompletion::Oversize {
                sources,
                required,
                limit,
            } => {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, required, limit, "render.display.oversize");
                if sources.run_id() != self.run {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "invalid_identity");
                    return Err(DisplayError::ResultSource { key: tag.key });
                }
                if self.source_status(tag.key, &sources) != Some(ContextStatus::Compatible)
                    || !self
                        .entries
                        .get(&tag.key)
                        .and_then(|entry| self.groups.get(&entry.group))
                        .is_some_and(|group| sources.matches(|key| group.view.snapshot(key)))
                {
                    // 超限只证明旧输入不能构建，不约束已经到达的较新输入。
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "stale_sources");
                    progress.stale += 1;
                    return Ok(());
                }
                if limit < self.limits.max_mesh_bytes.get() {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "blocked_build");
                    self.update_entry(tag.key, |entry, _| {
                        entry.work = WorkState::BlockedMesh {
                            sources: Arc::new(sources),
                            required: Some(required),
                            issue: DisplayIssue::BuildBytes { required, limit },
                        };
                    });
                    return Ok(());
                }
                let usage = self.output_usage();
                let Some(entry) = self.entries.get(&tag.key) else {
                    return Ok(());
                };
                let old = entry
                    .displayed
                    .as_ref()
                    .map(|record| record.memory_usage().total_bytes());
                let Some(issue) = output_issue(self.limits, usage, old, Some(required)) else {
                    return Err(DisplayError::ResultSource { key: tag.key });
                };
                #[cfg(feature = "profiling")]
                profile_result(tag, "blocked_capacity");
                self.update_entry(tag.key, |entry, _| {
                    entry.work = WorkState::BlockedMesh {
                        sources: Arc::new(sources),
                        required: Some(required),
                        issue,
                    };
                });
            }
            MeshCompletion::Built(result) => {
                let build = result.map_err(|error| {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "fault");
                    error.at(tag.key)
                })?;
                if build.mesh.key() != tag.key
                    || build.sources.run_id() != self.run
                    || build.mesh.mode() != tag.mode
                {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "invalid_identity");
                    return Err(DisplayError::ResultSource { key: tag.key });
                }
                if self.source_status(tag.key, &build.sources) != Some(ContextStatus::Compatible)
                    || self
                        .entries
                        .get(&tag.key)
                        .and_then(|entry| entry.displayed.as_ref())
                        .is_some_and(|displayed| displayed.ticket.value() >= tag.ticket.value())
                {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "stale_sources_or_ticket");
                    progress.stale += 1;
                    return Ok(());
                }
                self.install(tag, build, progress);
            }
        }
        Ok(())
    }

    fn install(&mut self, tag: TaskKey, build: DisplayBuild, progress: &mut DisplayProgress) {
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.adopt", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode).entered();
        let usage = self.output_usage();
        let limits = self.limits;
        self.update_entry(tag.key, |entry, view| {
            let old = entry
                .displayed
                .as_ref()
                .map(|record| record.memory_usage().total_bytes());
            let required = build.usage.total_bytes();
            let fresh = build.sources.matches(|key| view.snapshot(key));
            if let Some(issue) = output_issue(limits, usage, old, Some(required)) {
                if !fresh {
                    #[cfg(feature = "profiling")]
                    profile_result(tag, "stale_capacity");
                    progress.stale += 1;
                    return;
                }
                #[cfg(feature = "profiling")]
                profile_result(tag, "blocked_capacity");
                entry.work = WorkState::BlockedMesh {
                    sources: Arc::new(build.sources),
                    required: Some(required),
                    issue,
                };
                return;
            }
            entry.displayed = Some(DisplayRecord {
                ticket: tag.ticket,
                mesh: Arc::new(build.mesh),
                materials: Arc::new(build.materials),
                blocks: Arc::new(build.blocks),
                sources: Arc::new(build.sources),
                usage: build.usage,
            });
            entry.work = if fresh {
                WorkState::Fresh
            } else {
                WorkState::Idle
            };
            progress.installed += 1;
            #[cfg(feature = "profiling")]
            tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, empty = entry.displayed.as_ref().is_some_and(DisplayRecord::is_empty), fresh, bytes = required, "render.display.installed");
        });
    }

    fn dispatch(
        &mut self,
        budget: usize,
        progress: &mut DisplayProgress,
    ) -> Result<(), DisplayError> {
        // 本轮只尝试开始时的前 B 项；临时输入压力同样消耗一次候选预算。
        let candidates: Vec<_> = self
            .ready
            .iter()
            .take(budget)
            .map(|target| target.key)
            .collect();
        for key in candidates {
            if self.executor.remaining() == 0 {
                break;
            }
            #[cfg(test)]
            self.dispatch_attempts.push(key);
            let usage = self.output_usage();
            let input_available = self.limits.max_input_bytes.get() - self.input_bytes();
            let Some(entry) = self.entries.get(&key) else {
                continue;
            };
            let Some(group) = self.groups.get(&entry.group) else {
                continue;
            };
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.prepare", key = ?key, mode = ?self.mode).entered();
            let mut requested = HashSet::new();
            let input = match MeshTask::gather(
                key,
                self.mode,
                self.limits
                    .max_mesh_bytes
                    .get()
                    .min(self.limits.max_build_bytes.get()),
                |source| {
                    // 查询前登记，成功和首次缺失都留下算法实际请求轨迹。
                    requested.insert(source);
                    match group.view.snapshot(source) {
                        Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
                        Lookup::NotResident => Lookup::NotResident,
                    }
                },
            ) {
                Ok(input) => input,
                Err(MeshError::MissingChunk { key: missing }) => {
                    #[cfg(feature = "profiling")]
                    tracing::info!(target: "verdantor::profiling", key = ?key, mode = ?self.mode, missing = ?missing, "render.display.waiting_input");
                    self.update_entry(key, |entry, _| {
                        entry.work = WorkState::Waiting {
                            key: missing,
                            keys: requested,
                        };
                    });
                    continue;
                }
                Err(error) => {
                    #[cfg(feature = "profiling")]
                    tracing::info!(target: "verdantor::profiling", key = ?key, mode = ?self.mode, error = ?error, "render.display.gather_fault");
                    return Err(DisplayError::Build { key, error });
                }
            };
            let charge = input.input_bytes();
            let Some(bytes) = charge.filter(|&bytes| bytes <= self.limits.max_input_bytes.get())
            else {
                let limit = self.limits.max_input_bytes.get();
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", key = ?key, mode = ?self.mode, required = charge, limit, "render.display.blocked_input");
                self.update_entry(key, |entry, _| {
                    entry.work = WorkState::BlockedInput {
                        keys: requested,
                        issue: DisplayIssue::InputBytes {
                            required: charge,
                            limit,
                        },
                    };
                });
                continue;
            };
            let old = entry
                .displayed
                .as_ref()
                .map(|record| record.memory_usage().total_bytes());
            if let Some(issue) = output_issue(self.limits, usage, old, None) {
                #[cfg(feature = "profiling")]
                tracing::info!(target: "verdantor::profiling", key = ?key, mode = ?self.mode, issue = ?issue, "render.display.blocked_capacity");
                self.update_entry(key, |entry, _| {
                    entry.work = WorkState::BlockedMesh {
                        sources: Arc::new(input.wake_sources().clone()),
                        required: None,
                        issue,
                    };
                });
                continue;
            }
            if bytes > input_available {
                continue;
            }
            if self.submit(key, input, requested, bytes)? {
                progress.submitted += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn submit(
        &mut self,
        key: ChunkKey,
        input: MeshTask,
        requested: HashSet<ChunkKey>,
        input_bytes: usize,
    ) -> Result<bool, DisplayError> {
        let serial = self.next_ticket.ok_or(DisplayError::TicketExhausted)?;
        self.next_ticket = serial.checked_add(1);
        let ticket = DisplayTicket(serial);
        let mode = input.mode();
        let tag = TaskKey { key, ticket, mode };
        #[cfg(feature = "profiling")]
        let input = {
            let mut input = input;
            input.profiling_ticket = Some(ticket);
            input
        };
        #[cfg(feature = "profiling")]
        let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.submit", key = ?key, ticket = ticket.value(), mode = ?mode, input_bytes).entered();
        match self.executor.try_submit(TaskInput::new(tag, input)) {
            Ok(()) => {
                #[cfg(feature = "profiling")]
                profile_result(tag, "submitted");
                self.insert_in_flight(
                    ticket,
                    InFlight {
                        key,
                        mode,
                        input_bytes,
                    },
                );
                self.update_entry(key, |entry, _| {
                    entry.work = WorkState::Loading {
                        ticket,
                        keys: requested,
                    };
                });
                Ok(true)
            }
            Err(SubmitError::Full(input) | SubmitError::Failed(input)) => {
                #[cfg(feature = "profiling")]
                profile_result(tag, "submit_rejected");
                drop(input);
                Ok(false)
            }
        }
    }

    fn retry_capacity(&mut self) {
        let usage = self.output_usage();
        let limits = self.limits;
        let changed = self.capacity_observation != usage;
        if !changed && self.capacity_dirty.is_empty() {
            return;
        }
        let keys: Vec<_> = if changed {
            self.capacity_observation = usage;
            self.capacity_dirty = HashSet::new();
            self.capacity_blocked.iter().copied().collect()
        } else {
            std::mem::take(&mut self.capacity_dirty)
                .into_iter()
                .collect()
        };
        for key in keys {
            #[cfg(test)]
            {
                self.capacity_checks += 1;
            }
            #[cfg(feature = "profiling")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "render.display.capacity", key = ?key, mode = ?self.mode).entered();
            self.update_entry(key, |entry, _| {
                if let WorkState::BlockedMesh {
                    required, issue, ..
                } = &mut entry.work
                {
                    if matches!(issue, DisplayIssue::BuildBytes { .. }) {
                        return;
                    }
                    let old = entry
                        .displayed
                        .as_ref()
                        .map(|record| record.memory_usage().total_bytes());
                    if let Some(current) = output_issue(limits, usage, old, *required) {
                        *issue = current;
                    } else {
                        #[cfg(feature = "profiling")]
                        tracing::info!(target: "verdantor::profiling", key = ?key, "render.display.capacity_ready");
                        entry.work = WorkState::Idle;
                    }
                }
            });
        }
    }

    const fn output_usage(&self) -> (usize, usize) {
        (self.contribution.output_slots, self.contribution.mesh_bytes)
    }

    const fn input_bytes(&self) -> usize {
        self.in_flight_bytes
    }

    /// 汇总所有仍被本所有者持有的显示结果，包含暂未展示的旧模式缓存。
    ///
    /// 与 `stats().mesh_bytes` 使用同一组记录，不通过当前可见性或确认范围筛选。
    /// 保持逐结果可达载荷口径，不跨外部共享扣重，不含在途输入及工作线程 scratch。
    #[must_use]
    pub fn memory_breakdown(&self) -> DisplayMemoryBreakdown {
        self.entries
            .values()
            .filter_map(|entry| entry.displayed.as_ref())
            .map(DisplayRecord::memory_breakdown)
            .fold(DisplayMemoryBreakdown::default(), |mut total, part| {
                total += part;
                total
            })
    }

    /// 有界目录和在途载荷统计，不把源数据缺失计为已安装空结果。
    ///
    /// 从目标状态变更及物理任务接纳、消费时维护的汇总读取，查询成本与目录大小无关。
    #[must_use]
    pub fn stats(&self) -> DisplayStats {
        DisplayStats {
            targets: self.entries.len(),
            in_flight: self.in_flight.len(),
            meshes: self.contribution.meshes,
            input_bytes: self.input_bytes(),
            mesh_bytes: self.contribution.mesh_bytes,
            waiting: self.contribution.waiting,
            blocked: self.contribution.blocked,
        }
    }

    /// 结束显示所有者并移交池外等待凭证，不在客户端线程同步等待。
    pub fn shutdown(self) -> DisplayShutdown {
        DisplayShutdown {
            inner: self.executor.shutdown(),
            fault: self.fault.map(Box::new),
        }
    }
}

#[cfg(feature = "profiling")]
fn profile_result(tag: TaskKey, result: &'static str) {
    tracing::info!(target: "verdantor::profiling", key = ?tag.key, ticket = tag.ticket.value(), mode = ?tag.mode, result, "render.display.result");
}

fn output_issue(
    limits: DisplayLimits,
    (count, bytes): (usize, usize),
    old: Option<usize>,
    required: Option<usize>,
) -> Option<DisplayIssue> {
    if count - usize::from(old.is_some()) >= limits.max_meshes.get() {
        return Some(DisplayIssue::MeshCount);
    }
    let available = limits.max_mesh_bytes.get() - (bytes - old.unwrap_or(0));
    required
        .filter(|&required| required > available)
        .map(|required| DisplayIssue::MeshBytes {
            required,
            available,
        })
}

fn distance(center: ChunkKey, key: ChunkKey) -> u128 {
    if center.space() != key.space() {
        return u128::MAX;
    }
    (0..3)
        .map(|axis| {
            let delta = i128::from(center.coords()[axis]) - i128::from(key.coords()[axis]);
            delta.unsigned_abs().pow(2)
        })
        .sum()
}

/// 显示任务域结束后保留的首个故障，不带未发布的网格回报。
#[derive(Debug)]
pub struct DisplayEnd {
    /// 无故障完成时为 None，已有故障不会因关闭而被抹成成功。
    pub fault: Option<DisplayError>,
}
/// 已请求停止的显示任务域，直接析构不等待工作。
#[must_use = "有序结束显示计算需要在共享计算池外等待"]
pub struct DisplayShutdown {
    inner: ComputeShutdown<TaskKey, MeshCompletion>,
    fault: Option<Box<DisplayError>>,
}
impl std::fmt::Debug for DisplayShutdown {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DisplayShutdown")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}
impl DisplayShutdown {
    /// 池外等待并释放全部未消费几何，任务域已结束，不再安装结果。
    ///
    /// # Errors
    ///
    /// 本共享池工作线程调用时返还原凭证，允许移交池外。
    pub fn wait(mut self) -> Result<DisplayEnd, Self> {
        let events = match self.inner.wait() {
            Ok(events) => events,
            Err(inner) => {
                return Err(Self {
                    inner,
                    fault: self.fault,
                });
            }
        };
        for event in events {
            let fault = match event {
                TaskEvent::Failed { key, message } => Some(DisplayError::Compute {
                    key: key.map(|tag| tag.key),
                    message,
                }),
                TaskEvent::Completed {
                    key,
                    output: MeshCompletion::Built(Err(error)),
                } => Some(error.at(key.key)),
                TaskEvent::Completed { .. } => None,
            };
            if self.fault.is_none() {
                self.fault = fault.map(Box::new);
            }
        }
        Ok(DisplayEnd {
            fault: self.fault.map(|fault| *fault),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{NaturalDisplay, WorkState};
    use crate::display::tests::support::{confirmed, confirmed_snapshots, record};
    use crate::{NaturalView, task::MeshTask};
    use content::ContentChunk;
    use space::{ChunkKey, SpaceId};
    use std::sync::Arc;
    use voxel::{ChunkData, Lookup, VoxelSample};
    use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

    fn owner() -> NaturalDisplay {
        use std::num::NonZeroUsize;
        let count = |value| NonZeroUsize::new(value).unwrap();
        NaturalDisplay::new(
            WorldRun {
                world: WorldId::new(uuid::Uuid::from_u128(1)),
                epoch: RunEpoch::FIRST,
            },
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
            ),
            crate::DisplayLimits {
                max_targets: count(8),
                max_in_flight: count(1),
                max_input_bytes: count(8_000_000),
                max_meshes: count(8),
                max_mesh_bytes: count(8_000_000),
                max_build_bytes: count(8_000_000),
            },
        )
    }

    fn recompute_stats(display: &NaturalDisplay) -> super::DisplayStats {
        super::DisplayStats {
            targets: display.entries.len(),
            in_flight: display.in_flight.len(),
            meshes: display
                .entries
                .values()
                .filter(|entry| entry.displayed.is_some())
                .count(),
            input_bytes: display
                .in_flight
                .values()
                .map(|task| task.input_bytes)
                .sum(),
            mesh_bytes: display
                .entries
                .values()
                .filter_map(|entry| entry.displayed.as_ref())
                .map(|record| record.memory_usage().total_bytes())
                .sum(),
            waiting: display
                .entries
                .values()
                .filter(|entry| matches!(entry.work, WorkState::Waiting { .. }))
                .count(),
            blocked: display
                .entries
                .values()
                .filter(|entry| {
                    matches!(
                        entry.work,
                        WorkState::BlockedInput { .. } | WorkState::BlockedMesh { .. }
                    )
                })
                .count(),
        }
    }

    fn assert_index(display: &NaturalDisplay) {
        use std::collections::{HashMap, HashSet};
        let expected = recompute_stats(display);
        assert_eq!(display.stats(), expected);
        let slots = display
            .entries
            .values()
            .filter(|entry| {
                entry.displayed.is_some() || matches!(entry.work, WorkState::Loading { .. })
            })
            .count();
        assert_eq!(display.output_usage(), (slots, expected.mesh_bytes));
        let mut expected_ready: Vec<_> = display
            .entries
            .iter()
            .filter(|(_, entry)| matches!(entry.work, WorkState::Idle))
            .map(|(&key, _)| (display.priority(key), key))
            .collect();
        expected_ready.sort_unstable_by_key(|(priority, _)| *priority);
        let actual_ready: Vec<_> = display
            .ready
            .iter()
            .map(|target| (target.priority(), target.key))
            .collect();
        assert_eq!(actual_ready, expected_ready);
        let expected_blocked: HashSet<_> = display
            .entries
            .iter()
            .filter_map(|(&key, entry)| {
                matches!(entry.work, WorkState::BlockedMesh { issue, .. }
                if !matches!(issue, crate::DisplayIssue::BuildBytes { .. }))
                .then_some(key)
            })
            .collect();
        assert_eq!(display.capacity_blocked, expected_blocked);
        assert!(display.capacity_dirty.is_subset(&expected_blocked));
        for (&id, group) in &display.groups {
            assert!(!group.keys.is_empty());
            let mut expected: HashMap<ChunkKey, HashSet<ChunkKey>> = HashMap::new();
            for &target in &group.keys {
                let entry = &display.entries[&target];
                assert_eq!(entry.group, id);
                for source in entry.dependencies() {
                    expected.entry(source).or_default().insert(target);
                }
            }
            assert_eq!(group.dependents, expected);
        }
        assert!(display.groups.len() <= display.entries.len());
        assert!(display.entries.len() <= display.limits.max_targets.get());
    }

    fn advance_wait_step(
        display: &mut NaturalDisplay,
        key: ChunkKey,
        site: &str,
        started: std::time::Instant,
        history: &std::collections::VecDeque<(std::time::Duration, String)>,
    ) -> crate::DisplayProgress {
        display
            .advance(crate::DisplayBudget {
                results: 1,
                requests: 0,
            })
            .unwrap_or_else(|error| {
                panic!(
                    "等待显示回报时推进失败：site={site}, target={key:?}, elapsed={:?}, stats={:?}, issue={:?}, fault={:?}, error={error:?}, history={history:?}",
                    started.elapsed(),
                    display.stats(),
                    display.issue(key),
                    display.fault(),
                )
            })
    }

    #[track_caller]
    fn assert_wait_guard(
        display: &NaturalDisplay,
        key: ChunkKey,
        site: &str,
        started: std::time::Instant,
        timeout: std::time::Duration,
        history: &mut std::collections::VecDeque<(std::time::Duration, String)>,
    ) {
        let elapsed = started.elapsed();
        assert!(
            display.fault().is_none(),
            "显示域已故障：site={site}, caller={}, target={key:?}, elapsed={elapsed:?}, fault={:?}, history={history:?}",
            std::panic::Location::caller(),
            display.fault(),
        );
        if display.stats().in_flight == 0 {
            return;
        }
        assert!(
            elapsed < timeout,
            "显示回报未及时完成：site={site}, caller={}, target={key:?}, elapsed={elapsed:?}, timeout={timeout:?}, stats={:?}, issue={:?}, history={history:?}",
            std::panic::Location::caller(),
            display.stats(),
            display.issue(key),
        );
        if history
            .back()
            .is_none_or(|(at, _)| elapsed.saturating_sub(*at) >= timeout / 8)
        {
            if history.len() == 8 {
                history.pop_front();
            }
            history.push_back((
                elapsed,
                format!(
                    "stats={:?}, issue={:?}",
                    display.stats(),
                    display.issue(key),
                ),
            ));
        }
    }

    // 已收齐回报的状态优先于执行护栏，调度暂停不会改变完成事实。
    #[test]
    fn completed_reports_pass_even_after_the_guard_expires() {
        let display = owner();
        let timeout = std::time::Duration::from_secs(10);
        let started = std::time::Instant::now().checked_sub(timeout * 2).unwrap();
        assert_wait_guard(
            &display,
            ChunkKey::new(SpaceId(1), [0; 3]).unwrap(),
            "completed_reports",
            started,
            timeout,
            &mut std::collections::VecDeque::new(),
        );
    }

    fn accounting_work_states(
        root: ChunkKey,
        other: ChunkKey,
        old: &crate::DisplayRecord,
    ) -> [WorkState; 8] {
        use super::DisplayTicket;
        use crate::DisplayIssue;
        use std::{collections::HashSet, num::NonZeroU64};
        [
            WorkState::Idle,
            WorkState::Fresh,
            WorkState::Loading {
                ticket: DisplayTicket(NonZeroU64::MIN),
                keys: HashSet::from([root]),
            },
            WorkState::Waiting {
                key: other,
                keys: HashSet::from([root, other]),
            },
            WorkState::BlockedInput {
                keys: HashSet::from([root]),
                issue: DisplayIssue::InputBytes {
                    required: None,
                    limit: 1,
                },
            },
            WorkState::BlockedMesh {
                sources: old.shared_sources(),
                required: None,
                issue: DisplayIssue::MeshCount,
            },
            WorkState::BlockedMesh {
                sources: old.shared_sources(),
                required: Some(20),
                issue: DisplayIssue::MeshBytes {
                    required: 20,
                    available: 10,
                },
            },
            WorkState::BlockedMesh {
                sources: old.shared_sources(),
                required: Some(20),
                issue: DisplayIssue::BuildBytes {
                    required: 20,
                    limit: 10,
                },
            },
        ]
    }

    // Missing 与临时输入不足都消耗前 B 项尝试，跨组排序在中心重绑定后立即精确更新。
    #[test]
    fn ready_snapshot_preserves_attempt_budget_and_rebinds_group_priority() {
        use super::{DisplayTicket, InFlight};
        use crate::{DisplayBudget, DisplayGroupId};
        use std::num::NonZeroU64;
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let middle = root.checked_offset([10, 0, 0]).unwrap();
        let far = root.checked_offset([20, 0, 0]).unwrap();
        let keys: Vec<_> = (-1..=1)
            .flat_map(|z| {
                (-1..=1).flat_map(move |y| {
                    (-1..=1).map(move |x| far.checked_offset([x, y, z]).unwrap())
                })
            })
            .collect();
        let missing = confirmed(&[root], 1);
        let mut display = owner();
        display
            .set_targets(
                DisplayGroupId(0),
                root,
                &[root, middle],
                Arc::clone(&missing),
            )
            .unwrap();
        display
            .set_targets(DisplayGroupId(1), far, &[far], confirmed(&keys, 1))
            .unwrap();
        assert_index(&display);
        let ticket = DisplayTicket(NonZeroU64::MIN);
        display.insert_in_flight(
            ticket,
            InFlight {
                key: root,
                mode: display.mode(),
                input_bytes: display.limits.max_input_bytes.get(),
            },
        );
        let progress = display
            .advance(DisplayBudget {
                results: 0,
                requests: 2,
            })
            .unwrap();
        assert_eq!(progress.submitted, 0);
        assert_eq!(display.dispatch_attempts, [root, far]);
        assert_eq!(display.stats().waiting, 1);
        assert!(matches!(display.entries[&far].work, WorkState::Idle));
        assert!(matches!(display.entries[&middle].work, WorkState::Idle));
        assert_index(&display);
        display
            .set_targets(DisplayGroupId(0), middle, &[root, middle], missing)
            .unwrap();
        assert_index(&display);
        display.dispatch_attempts.clear();
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 2,
            })
            .unwrap();
        assert_eq!(display.dispatch_attempts, [middle, far]);
        assert!(matches!(display.entries[&root].work, WorkState::Idle));
        assert_index(&display);
        display.remove_in_flight(ticket).unwrap();
        display.set_mode(NaturalView::RawCubes).unwrap();
        assert_index(&display);
        display.remove_group(DisplayGroupId(0)).unwrap();
        assert_index(&display);
    }

    // 容量增减刷新全部相关 issue，聚合容量相同时只复核 required 或旧显示费用变化的目标。
    #[test]
    fn capacity_retries_follow_usage_and_local_conditions_without_idle_scans() {
        use crate::{DisplayGroupId, DisplayIssue};
        use std::num::NonZeroUsize;
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let keys: Vec<_> = (0..4)
            .map(|x| root.checked_offset([x, 0, 0]).unwrap())
            .collect();
        let old = record(NaturalView::RawCubes, false);
        let bytes = old.memory_usage().total_bytes();
        let mut display = owner();
        display.limits.max_mesh_bytes = NonZeroUsize::new(bytes * 3).unwrap();
        display
            .set_targets(DisplayGroupId(0), root, &keys, confirmed(&keys, 1))
            .unwrap();
        display.update_entry(keys[2], |entry, _| entry.displayed = Some(old.clone()));
        for &key in &keys[..2] {
            display.update_entry(key, |entry, _| {
                entry.work = WorkState::BlockedMesh {
                    sources: old.shared_sources(),
                    required: Some(bytes * 4),
                    issue: DisplayIssue::MeshCount,
                }
            });
        }
        display.update_entry(keys[3], |entry, _| {
            entry.work = WorkState::BlockedMesh {
                sources: old.shared_sources(),
                required: Some(bytes * 4),
                issue: DisplayIssue::BuildBytes {
                    required: bytes * 4,
                    limit: bytes * 3,
                },
            }
        });
        assert_index(&display);
        display.retry_capacity();
        assert_eq!(display.capacity_checks, 2);
        assert_eq!(
            display.issue(root),
            Some(DisplayIssue::MeshBytes {
                required: bytes * 4,
                available: bytes * 2
            })
        );
        display.retry_capacity();
        assert_eq!(display.capacity_checks, 2);
        display.update_entry(root, |entry, _| {
            if let WorkState::BlockedMesh { required, .. } = &mut entry.work {
                *required = Some(bytes * 5);
            }
        });
        display.retry_capacity();
        assert_eq!(display.capacity_checks, 3);
        display.update_entry(keys[2], |entry, _| entry.displayed = None);
        display.update_entry(root, |entry, _| entry.displayed = Some(old.clone()));
        display.retry_capacity();
        assert_eq!(display.capacity_checks, 4);
        assert_eq!(
            display.issue(root),
            Some(DisplayIssue::MeshBytes {
                required: bytes * 5,
                available: bytes * 3
            })
        );
        display.update_entry(keys[2], |entry, _| entry.displayed = Some(old.clone()));
        display.retry_capacity();
        assert_eq!(display.capacity_checks, 6);
        assert_eq!(
            display.issue(root),
            Some(DisplayIssue::MeshBytes {
                required: bytes * 5,
                available: bytes * 2
            })
        );
        display.update_entry(keys[2], |entry, _| entry.displayed = None);
        display.retry_capacity();
        assert_eq!(display.capacity_checks, 8);
        assert_eq!(
            display.issue(root),
            Some(DisplayIssue::MeshBytes {
                required: bytes * 5,
                available: bytes * 3
            })
        );
        display.retry_capacity();
        assert_eq!(display.capacity_checks, 8);
        assert_index(&display);
    }

    // 无变化且没有 Idle 的推进保持零容量复核，目录增大不增加候选扫描工作。
    #[test]
    #[ignore = "使用优化构建单独采集稳定调度成本"]
    fn indexed_scheduling_local_measurement() {
        use crate::{DisplayBudget, DisplayGroupId, DisplayIssue};
        use std::{hint::black_box, num::NonZeroUsize, time::Instant};
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let old = record(NaturalView::RawCubes, false);
        for count in [8, 4913] {
            let keys: Vec<_> = (0..count)
                .map(|x| root.checked_offset([i64::from(x), 0, 0]).unwrap())
                .collect();
            let mut display = owner();
            display.limits.max_targets = NonZeroUsize::new(keys.len()).unwrap();
            display
                .set_targets(DisplayGroupId(0), root, &keys, confirmed(&[root], 1))
                .unwrap();
            for (i, &key) in keys.iter().enumerate() {
                display.update_entry(key, |entry, _| {
                    entry.displayed = Some(old.clone());
                    entry.work = if i % 4 == 0 {
                        WorkState::BlockedMesh {
                            sources: old.shared_sources(),
                            required: Some(usize::MAX),
                            issue: DisplayIssue::MeshCount,
                        }
                    } else {
                        WorkState::Fresh
                    };
                });
            }
            display.retry_capacity();
            assert_index(&display);
            let checks = display.capacity_checks;
            for sample in 0..7 {
                let start = Instant::now();
                for _ in 0..100_000 {
                    black_box(
                        black_box(&mut display)
                            .advance(DisplayBudget {
                                results: 0,
                                requests: 4,
                            })
                            .unwrap(),
                    );
                }
                let indexed = start.elapsed().as_secs_f64() * 10_000.0;
                let start = Instant::now();
                for _ in 0..1000 {
                    black_box(
                        black_box(&display)
                            .entries
                            .values()
                            .filter(|entry| matches!(entry.work, WorkState::Idle))
                            .count(),
                    );
                }
                let scan = start.elapsed().as_secs_f64() * 1_000_000.0;
                eprintln!(
                    "scheduling targets={count} sample={sample} unchanged_advance_ns={indexed:.2} full_idle_scan_ns={scan:.2} ready={} capacity_blocked={} blocked_capacity={} dirty_capacity={} ready_item_bytes={}",
                    display.ready.len(),
                    display.capacity_blocked.len(),
                    display.capacity_blocked.capacity(),
                    display.capacity_dirty.capacity(),
                    size_of::<super::ReadyTarget>()
                );
            }
            assert_eq!(display.capacity_checks, checks);
            assert!(display.dispatch_attempts.is_empty());
        }
    }

    // 每种工作状态与有无旧显示的组合，统计和槽位始终等于权威目录的完整重算。
    #[test]
    fn incremental_contributions_match_every_work_state_and_display_combination() {
        use crate::DisplayGroupId;
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let other = root.checked_offset([1, 0, 0]).unwrap();
        let first = DisplayGroupId(0);
        let second = DisplayGroupId(1);
        let view = confirmed(&[root, other], 1);
        let old = record(NaturalView::RawCubes, false);
        let mut display = owner();
        display
            .set_targets(first, root, &[root], Arc::clone(&view))
            .unwrap();
        assert_index(&display);
        display
            .set_targets(second, other, &[other], Arc::clone(&view))
            .unwrap();
        assert_index(&display);
        display.update_entry(other, |entry, _| {
            entry.displayed = Some(old.clone());
            entry.work = WorkState::Fresh;
        });
        assert_index(&display);
        for installed in [None, Some(old.clone())] {
            for work in accounting_work_states(root, other, &old) {
                display.update_entry(root, |entry, _| {
                    entry.work = work;
                    entry.displayed = installed.clone();
                });
                assert_index(&display);
            }
        }
        let before = display.stats();
        assert!(
            display
                .set_targets(first, root, &[root, root], Arc::clone(&view))
                .is_err()
        );
        assert_eq!(display.stats(), before);
        assert_index(&display);
        assert!(
            display
                .set_targets(first, root, &[other], Arc::clone(&view))
                .is_err()
        );
        assert_eq!(display.stats(), before);
        assert_index(&display);
        display
            .set_targets(first, other, &[root], Arc::clone(&view))
            .unwrap();
        assert_index(&display);
        display.remove_group(first).unwrap();
        assert_index(&display);
        display.set_targets(second, root, &[], view).unwrap();
        assert_index(&display);
        assert_eq!(display.output_usage(), (0, 0));
    }

    // 物理输入只由票号接纳和消费计费，未知或重复消费保持总量，故障冻结仍保留剩余费用。
    #[test]
    fn physical_input_contributions_are_released_once_per_ticket() {
        use super::DisplayTicket;
        use crate::DisplayError;
        use std::num::NonZeroU64;
        let mut display = owner();
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let first = DisplayTicket(NonZeroU64::MIN);
        let second = DisplayTicket(NonZeroU64::new(2).unwrap());
        let unknown = DisplayTicket(NonZeroU64::new(3).unwrap());
        for (ticket, bytes) in [(first, 20), (second, 30)] {
            display.insert_in_flight(
                ticket,
                super::InFlight {
                    key: root,
                    mode: display.mode(),
                    input_bytes: bytes,
                },
            );
            assert_index(&display);
        }
        assert_eq!(display.stats().input_bytes, 50);
        assert!(display.remove_in_flight(unknown).is_none());
        assert_index(&display);
        assert_eq!(display.remove_in_flight(first).unwrap().input_bytes, 20);
        assert_index(&display);
        assert!(display.remove_in_flight(first).is_none());
        assert_index(&display);
        display.fault = Some(DisplayError::TicketExhausted);
        assert!(
            display
                .advance(crate::DisplayBudget {
                    results: 1,
                    requests: 1
                })
                .is_err()
        );
        assert_eq!(display.stats().input_bytes, 30);
        assert_index(&display);
        assert_eq!(display.remove_in_flight(second).unwrap().input_bytes, 30);
        assert_index(&display);
    }

    // 目标移除、重订阅和换模式只撤逻辑槽位，真实旧任务的费用在迟到回报消费时释放。
    #[test]
    fn target_and_mode_changes_keep_physical_input_until_late_report() {
        use crate::{DisplayBudget, DisplayGroupId};
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let other = root.checked_offset([10, 0, 0]).unwrap();
        let keys: Vec<_> = (-1..=1)
            .flat_map(|z| {
                (-1..=1).flat_map(move |y| {
                    (-1..=1).map(move |x| root.checked_offset([x, y, z]).unwrap())
                })
            })
            .collect();
        let view = confirmed(&keys, 1);
        let mut display = owner();
        let group = DisplayGroupId(0);
        display
            .set_targets(group, root, &[root], Arc::clone(&view))
            .unwrap();
        assert_index(&display);
        display.update_entry(root, |entry, _| {
            entry.displayed = Some(record(NaturalView::RawCubes, false));
        });
        assert_index(&display);
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        assert_index(&display);
        assert_eq!(display.output_usage().0, 1);
        let bytes = display.stats().input_bytes;
        assert!(bytes > 0);
        display
            .set_targets(group, other, &[other], Arc::clone(&view))
            .unwrap();
        assert_index(&display);
        assert_eq!(display.output_usage(), (0, 0));
        assert_eq!(display.stats().input_bytes, bytes);
        display.set_mode(NaturalView::RawCubes).unwrap();
        assert_index(&display);
        display.remove_group(group).unwrap();
        assert_index(&display);
        display.set_targets(group, root, &[root], view).unwrap();
        assert_index(&display);
        assert_eq!(display.stats().input_bytes, bytes);
        let timeout = std::time::Duration::from_secs(10);
        let started = std::time::Instant::now();
        let site = "target_and_mode_changes_keep_physical_input_until_late_report";
        let mut stale = 0;
        let mut history = std::collections::VecDeque::with_capacity(8);
        while display.stats().in_flight != 0 {
            let progress = advance_wait_step(&mut display, root, site, started, &history);
            stale += progress.stale;
            assert_index(&display);
            assert_wait_guard(&display, root, site, started, timeout, &mut history);
            std::thread::yield_now();
        }
        assert_eq!(stale, 1);
        assert_eq!(display.stats().input_bytes, 0);
        assert_eq!(display.output_usage(), (0, 0));
    }

    // 在固定目录上重复比较统计读取与完整重算，构造和验证均放在计时区间外。
    #[test]
    #[ignore = "使用优化构建单独采集局部统计成本"]
    fn incremental_accounting_local_measurement() {
        use super::DisplayTicket;
        use crate::DisplayGroupId;
        use std::{
            hint::black_box,
            num::{NonZeroU64, NonZeroUsize},
            time::Instant,
        };
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let record = record(NaturalView::RawCubes, false);
        for targets in [8, 4913] {
            let keys: Vec<_> = (0..targets)
                .map(|x| root.checked_offset([i64::from(x), 0, 0]).unwrap())
                .collect();
            let mut display = owner();
            display.limits.max_targets = NonZeroUsize::new(keys.len()).unwrap();
            display
                .set_targets(DisplayGroupId(0), root, &keys, confirmed(&[root], 1))
                .unwrap();
            for &key in &keys {
                display.update_entry(key, |entry, _| {
                    entry.displayed = Some(record.clone());
                    entry.work = WorkState::Fresh;
                });
            }
            display.insert_in_flight(
                DisplayTicket(NonZeroU64::MIN),
                super::InFlight {
                    key: root,
                    mode: display.mode(),
                    input_bytes: 1234,
                },
            );
            assert_index(&display);
            for sample in 0..7 {
                let start = Instant::now();
                for _ in 0..1_000_000 {
                    black_box(black_box(&display).stats());
                    black_box(black_box(&display).output_usage());
                    black_box(black_box(&display).input_bytes());
                }
                let incremental = start.elapsed().as_secs_f64() * 1000.0;
                let start = Instant::now();
                for _ in 0..1000 {
                    black_box(recompute_stats(black_box(&display)));
                }
                let full = start.elapsed().as_secs_f64() * 1_000_000.0;
                eprintln!(
                    "accounting targets={targets} physical_tasks=1 sample={sample} incremental_ns={incremental:.2} full_stats_ns={full:.2} fixed_summary_bytes={}",
                    size_of::<super::EntryContribution>() + size_of::<usize>()
                );
            }
        }
    }

    // 多组依次占满剩余额度后缩至一项，来源外表容量随当前贡献收敛，空图通过真实 Waiting 建索引。
    #[test]
    fn membership_shrink_reclaims_group_index_high_watermarks() {
        use crate::{DisplayBudget, DisplayGroupId};
        use std::num::{NonZeroU64, NonZeroUsize};
        let mut display = owner();
        let total = 32;
        display.limits.max_targets = NonZeroUsize::new(total).unwrap();
        let content = Arc::new(content::compile(&[]).unwrap());
        let subscription = net::SubscriptionId::new(
            net::SessionId::new(uuid::Uuid::from_u128(77)),
            NonZeroU64::MIN,
        );
        let replica = replica::Replica::new(
            display.run,
            content,
            subscription,
            replica::ReplicaLimits {
                pending_batches: NonZeroUsize::MIN,
                chunks_per_batch: NonZeroUsize::new(total).unwrap(),
                staged_chunks: NonZeroUsize::new(total).unwrap(),
                staged_bytes: NonZeroUsize::new(8_000_000).unwrap(),
                rebuild_bytes: NonZeroUsize::new(8_000_000).unwrap(),
                confirmed_chunks: NonZeroUsize::new(total).unwrap(),
                confirmed_bytes: NonZeroUsize::new(8_000_000).unwrap(),
                max_wait: std::time::Duration::from_secs(20),
            },
        );
        let empty = Arc::clone(replica.confirmed());
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        for i in 0..total {
            let keys: Vec<_> = (0..(total - i))
                .map(|offset| {
                    root.checked_offset([i64::try_from(i * total + offset).unwrap(), 0, 0])
                        .unwrap()
                })
                .collect();
            let group = DisplayGroupId(u64::try_from(i).unwrap());
            display
                .set_targets(group, root, &keys, Arc::clone(&empty))
                .unwrap();
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: total,
                })
                .unwrap();
            assert_eq!(display.stats().waiting, total);
            display
                .set_targets(group, root, &keys[..1], Arc::clone(&empty))
                .unwrap();
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: total,
                })
                .unwrap();
            assert_index(&display);
        }
        let capacity: usize = display
            .groups
            .values()
            .map(|group| group.dependents.capacity())
            .sum();
        let len: usize = display
            .groups
            .values()
            .map(|group| group.dependents.len())
            .sum();
        assert!(
            capacity <= len * 4 + display.groups.len() * 3,
            "依赖表容量 {capacity}，当前来源 {len}"
        );
        assert!(
            display
                .groups
                .values()
                .all(|group| group.keys.capacity() <= group.keys.len() * 4 + 3)
        );
    }

    // 完整 gather 让同一来源拥有多个目标订阅，成员收缩回收仍非空的内层集合历史容量。
    #[test]
    fn membership_shrink_reclaims_shared_source_bucket_high_watermarks() {
        use crate::{DisplayBudget, DisplayGroupId};
        use std::num::NonZeroUsize;
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let keys: Vec<_> = (-1..=1)
            .flat_map(|z| {
                (-1..=1).flat_map(move |y| {
                    (-1..=1).map(move |x| root.checked_offset([x, y, z]).unwrap())
                })
            })
            .collect();
        let inputs: Vec<_> = (-2..=2)
            .flat_map(|z| {
                (-2..=2).flat_map(move |y| {
                    (-2..=2).map(move |x| root.checked_offset([x, y, z]).unwrap())
                })
            })
            .collect();
        let view = confirmed(&inputs, 1);
        let mut display = owner();
        display.limits.max_targets = NonZeroUsize::new(keys.len() + 1).unwrap();
        display.limits.max_input_bytes = NonZeroUsize::MIN;
        display
            .set_targets(DisplayGroupId(0), root, &keys, Arc::clone(&view))
            .unwrap();
        display
            .advance(DisplayBudget {
                results: 0,
                requests: keys.len(),
            })
            .unwrap();
        let before = display.groups[&DisplayGroupId(0)].dependents[&root].capacity();
        assert!(before > 7);
        let extra = root.checked_offset([10, 0, 0]).unwrap();
        display
            .set_targets(DisplayGroupId(1), root, &[extra], Arc::clone(&view))
            .unwrap();
        display.limits.max_meshes = NonZeroUsize::MIN;
        display.update_entry(extra, |entry, _| {
            entry.displayed = Some(record(NaturalView::RawCubes, false));
        });
        display.update_entry(root, |entry, _| entry.work = WorkState::Idle);
        display.limits.max_input_bytes = NonZeroUsize::new(8_000_000).unwrap();
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        assert!(matches!(
            display.entries[&root].work,
            WorkState::BlockedMesh { .. }
        ));
        display
            .set_targets(DisplayGroupId(0), root, &[root], view)
            .unwrap();
        assert_index(&display);
        let group = &display.groups[&DisplayGroupId(0)];
        assert!(
            group
                .dependents
                .values()
                .all(|targets| targets.capacity() <= targets.len() * 4 + 3),
            "共享来源桶容量未随成员收缩"
        );
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        display.set_mode(NaturalView::RawCubes).unwrap();
        assert_eq!(display.groups[&DisplayGroupId(0)].dependents.capacity(), 0);
    }

    // 无关来源与纯切点都不执行 refresh，多来源候选命中只复核同一目标一次。
    #[test]
    fn indexed_changes_skip_unrelated_keys_and_deduplicate_refreshes() {
        use crate::{DisplayBudget, DisplayGroupId};
        use replica::ViewChangeScope;
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let keys: Vec<_> = (-1..=1)
            .flat_map(|z| {
                (-1..=1).flat_map(move |y| {
                    (-1..=1).map(move |x| root.checked_offset([x, y, z]).unwrap())
                })
            })
            .collect();
        let first = confirmed(&keys, 1);
        let latest = confirmed(&keys, 1);
        let mut display = owner();
        display
            .set_targets(DisplayGroupId(0), root, &[root], first)
            .unwrap();
        assert_eq!(
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: 1
                })
                .unwrap()
                .submitted,
            1
        );
        assert_index(&display);
        let before = display.refresh_count;
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &latest,
                &ViewChangeScope::Keys([root.checked_offset([10, 0, 0]).unwrap()].into()),
            )
            .unwrap();
        assert_eq!(display.refresh_count, before);
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &latest,
                &ViewChangeScope::Keys(std::collections::HashSet::new()),
            )
            .unwrap();
        assert_eq!(display.refresh_count, before);
        assert!(Arc::ptr_eq(
            &display.groups[&DisplayGroupId(0)].view,
            &latest
        ));
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &latest,
                &ViewChangeScope::Keys(keys.iter().copied().collect()),
            )
            .unwrap();
        assert_eq!(display.refresh_count, before + 1);
        assert_index(&display);
        display.remove_group(DisplayGroupId(0)).unwrap();
        assert!(display.groups.is_empty());
        assert!(display.entries.is_empty());
        assert_eq!(display.stats().in_flight, 1);
    }

    // 旧显示来源与正在等待的新输入保持并集，旧独有来源变化仍可撤下显示。
    #[test]
    fn index_keeps_old_display_sources_and_current_work_until_they_retire() {
        use crate::{DisplayBudget, DisplayGroupId};
        use replica::ViewChangeScope;
        let mut display = owner();
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let record = record(NaturalView::RawCubes, true);
        let old_sources: std::collections::HashSet<_> = record.sources().chunk_keys().collect();
        let run = display.run;
        let content = Arc::clone(record.sources().content());
        let original = |key| {
            ChunkSnapshot::baseline(
                run,
                key,
                GenerationId::from_hash(blake3::hash(b"memory-breakdown")),
                ContentChunk::new(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR))
                    .unwrap(),
            )
        };
        let current = confirmed_snapshots(&[original(root)]);
        display
            .set_targets(DisplayGroupId(0), root, &[root], current)
            .unwrap();
        display.update_entry(root, |entry, _| entry.displayed = Some(record.clone()));
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        let WorkState::Waiting { key: missing, keys } = &display.entries[&root].work else {
            panic!("新输入缺失应等待");
        };
        let missing = *missing;
        let work = keys.clone();
        let old_only = old_sources.difference(&work).copied().next().unwrap();
        let expected: std::collections::HashSet<_> = old_sources.union(&work).copied().collect();
        assert_eq!(display.entries[&root].dependencies(), expected);
        assert_index(&display);
        let mut snapshots: Vec<_> = old_sources.iter().copied().map(original).collect();
        let initial = confirmed_snapshots(&snapshots);
        assert_eq!(
            record.sources().context_status(|key| initial.snapshot(key)),
            world_state::ContextStatus::Compatible
        );
        let snapshot = snapshots
            .iter_mut()
            .find(|snapshot| snapshot.key() == old_only)
            .unwrap();
        *snapshot = ChunkSnapshot::baseline(
            snapshot.changed_at().run(),
            old_only,
            GenerationId::from_hash(blake3::hash(b"changed-only-old-source")),
            snapshot.data().clone(),
        );
        let changed = confirmed_snapshots(&snapshots);
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &changed,
                &ViewChangeScope::Keys([old_only].into()),
            )
            .unwrap();
        assert!(display.entries[&root].displayed.is_none());
        assert!(matches!(display.entries[&root].work, WorkState::Idle));
        assert_index(&display);
        assert!(display.groups[&DisplayGroupId(0)].dependents.is_empty());
        assert_ne!(missing, root);
    }

    // 空切点先安装同一 Arc 后，Reset 或补交相关 Keys 仍履行缺失重试义务。
    #[test]
    fn reset_and_same_arc_obligations_wake_waiting_inputs() {
        use crate::{DisplayBudget, DisplayGroupId};
        use replica::ViewChangeScope;
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        for reset in [false, true] {
            let mut display = owner();
            let initial = confirmed(&[root], 1);
            display
                .set_targets(DisplayGroupId(0), root, &[root], initial)
                .unwrap();
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: 1,
                })
                .unwrap();
            let Some(crate::DisplayIssue::MissingInput { key: missing }) = display.issue(root)
            else {
                panic!("应缺失边带");
            };
            let latest = confirmed(&[root, missing], 1);
            display
                .apply_view_changes(
                    DisplayGroupId(0),
                    &latest,
                    &ViewChangeScope::Keys(std::collections::HashSet::new()),
                )
                .unwrap();
            assert_eq!(display.stats().waiting, 1);
            let scope = if reset {
                ViewChangeScope::Reset
            } else {
                ViewChangeScope::Keys([missing].into())
            };
            display
                .apply_view_changes(DisplayGroupId(0), &latest, &scope)
                .unwrap();
            assert_eq!(display.stats().waiting, 0);
            display
                .advance(DisplayBudget {
                    results: 0,
                    requests: 1,
                })
                .unwrap();
            assert!(
                matches!(display.issue(root), Some(crate::DisplayIssue::MissingInput { key }) if key != missing)
            );
            assert_index(&display);
        }
    }

    // gather 的完整轨迹用于输入阻塞和在途，完成后收敛为实际 manifest；模式切换清空贡献。
    #[test]
    fn work_index_tracks_gather_then_actual_sources_and_clears_on_mode_change() {
        use crate::{DisplayBudget, DisplayGroupId};
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let keys: Vec<_> = (-1..=1)
            .flat_map(|z| {
                (-1..=1).flat_map(move |y| {
                    (-1..=1).map(move |x| root.checked_offset([x, y, z]).unwrap())
                })
            })
            .collect();
        let view = confirmed(&keys, 1);
        let mut requested = std::collections::HashSet::new();
        let _input = MeshTask::gather(root, NaturalView::default(), usize::MAX, |key| {
            requested.insert(key);
            match view.snapshot(key) {
                Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
                Lookup::NotResident => Lookup::NotResident,
            }
        })
        .unwrap();
        let mut display = owner();
        display.limits.max_input_bytes = std::num::NonZeroUsize::MIN;
        display
            .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&view))
            .unwrap();
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        let WorkState::BlockedInput { keys: blocked, .. } = &display.entries[&root].work else {
            panic!("输入预算必须阻塞");
        };
        assert_eq!(blocked, &requested);
        assert_index(&display);
        display.limits.max_input_bytes = std::num::NonZeroUsize::new(8_000_000).unwrap();
        display
            .apply_view_changes(
                DisplayGroupId(0),
                &view,
                &replica::ViewChangeScope::Keys([root].into()),
            )
            .unwrap();
        display
            .advance(DisplayBudget {
                results: 0,
                requests: 1,
            })
            .unwrap();
        let WorkState::Loading { keys: loading, .. } = &display.entries[&root].work else {
            panic!("必须提交物理任务");
        };
        assert_eq!(loading, &requested);
        assert_index(&display);
        let timeout = std::time::Duration::from_secs(10);
        let started = std::time::Instant::now();
        let site = "work_index_tracks_gather_then_actual_sources_and_clears_on_mode_change";
        let mut history = std::collections::VecDeque::with_capacity(8);
        while display.stats().in_flight != 0 {
            advance_wait_step(&mut display, root, site, started, &history);
            assert_index(&display);
            assert_wait_guard(&display, root, site, started, timeout, &mut history);
            std::thread::yield_now();
        }
        assert!(matches!(display.entries[&root].work, WorkState::Fresh));
        let actual = display.entries[&root]
            .displayed
            .as_ref()
            .unwrap()
            .sources()
            .chunk_keys()
            .collect();
        assert_eq!(display.entries[&root].dependencies(), actual);
        assert_index(&display);
        display.set_mode(NaturalView::RawCubes).unwrap();
        assert!(display.groups[&DisplayGroupId(0)].dependents.is_empty());
        assert_index(&display);
        display
            .set_targets(DisplayGroupId(0), root, &[], view)
            .unwrap();
        assert!(display.groups.is_empty());
    }

    // 已知容量阻塞的工作贡献来自其 sources，容量唤醒回到 Idle 后同步移除旧贡献。
    #[test]
    fn blocked_mesh_dependencies_retire_when_capacity_wakes_the_target() {
        use crate::{DisplayGroupId, DisplayIssue};
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let view = confirmed(&[root], 1);
        let record = record(NaturalView::RawCubes, false);
        let sources = record.shared_sources();
        let expected: std::collections::HashSet<_> = sources.chunk_keys().collect();
        let mut display = owner();
        display
            .set_targets(DisplayGroupId(0), root, &[root], view)
            .unwrap();
        display.update_entry(root, |entry, _| {
            entry.work = WorkState::BlockedMesh {
                sources,
                required: Some(1),
                issue: DisplayIssue::MeshCount,
            }
        });
        assert_eq!(display.entries[&root].dependencies(), expected);
        assert_index(&display);
        display.retry_capacity();
        assert!(matches!(display.entries[&root].work, WorkState::Idle));
        assert!(display.groups[&DisplayGroupId(0)].dependents.is_empty());
        assert_index(&display);
    }

    // 故障冻结所有组变更入口，重复调用未知删除也保留已有状态与索引。
    #[test]
    fn fault_rejects_all_group_mutations_without_changing_state() {
        use crate::{DisplayError, DisplayGroupId};
        let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let view = confirmed(&[root], 1);
        let mut display = owner();
        display
            .set_targets(DisplayGroupId(0), root, &[root], Arc::clone(&view))
            .unwrap();
        let fault = DisplayError::TicketExhausted;
        display.fault = Some(fault.clone());
        let before = display.stats();
        assert_eq!(
            display.set_targets(DisplayGroupId(0), root, &[], Arc::clone(&view)),
            Err(fault.clone())
        );
        assert_eq!(
            display.apply_view_changes(DisplayGroupId(0), &view, &replica::ViewChangeScope::Reset),
            Err(fault.clone())
        );
        assert_eq!(display.remove_group(DisplayGroupId(0)), Err(fault.clone()));
        assert_eq!(display.remove_group(DisplayGroupId(9)), Err(fault));
        assert_eq!(display.stats(), before);
        assert_index(&display);
    }
}
