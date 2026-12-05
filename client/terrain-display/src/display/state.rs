use std::{
    cmp::Ordering,
    collections::{BTreeSet, HashMap, HashSet},
    num::NonZeroU64,
    sync::Arc,
};

use bevy_ecs::prelude::Resource;
use compute::ComputeExecutor;
use rayon::ThreadPool;
use replica::PresentationView;
use space::ChunkKey;
use voxel::Lookup;
use world_state::{ContextStatus, SourceManifest, WorldRun};

use crate::{
    DisplayBudget, DisplayError, DisplayGroupId, DisplayLimits, DisplayMemoryBreakdown,
    NaturalView,
    config::DownstreamWork,
    identity::DisplayOwner,
    task::{MeshTask, TaskKey},
};

use super::{
    group::{CapacityCondition, DisplayGroup, Entry, EntryContribution, WorkState},
    record::{DisplayRecord, DisplayTicket},
    source,
    types::{DisplayIssue, DisplayProgress, DisplayShutdown, DisplayStats},
};

pub(super) struct InFlight {
    pub(super) key: ChunkKey,
    pub(super) mode: NaturalView,
    pub(super) input_bytes: usize,
    pub(super) speculative: bool,
}

// 距离依赖组中心，完整空间与坐标直接从 key 派生，判等和排序对应同一个目标身份。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ReadyTarget {
    distance: u128,
    pub(super) key: ChunkKey,
}

impl ReadyTarget {
    pub(super) fn new(center: ChunkKey, key: ChunkKey) -> Self {
        Self {
            distance: distance(center, key),
            key,
        }
    }

    pub(super) fn priority(self) -> (u128, u32, [i64; 3]) {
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

// 随显示所有者一次移交的 CPU 目录、网格和工作索引。计算任务域及场景资产各自关闭。
#[derive(Default)]
pub(super) struct DisplayCache {
    pub(super) groups: HashMap<DisplayGroupId, DisplayGroup>,
    pub(super) entries: HashMap<ChunkKey, Entry>,
    pub(super) in_flight: HashMap<DisplayTicket, InFlight>,
    pub(super) contribution: EntryContribution,
    pub(super) in_flight_bytes: usize,
    pub(super) ready: BTreeSet<ReadyTarget>,
    pub(super) capacity_blocked: HashSet<ChunkKey>,
    pub(super) capacity_dirty: HashSet<ChunkKey>,
    pub(super) capacity_observation: (usize, usize),
}

/// 单个世界运行中的自然显示派生所有者，不阻塞客户端线程等待工作。
///
/// 数据来源版本只判等，显示先后用取快照票号。上下文仍适用的新票号结果即使已落后于
/// 最新列版本也可采用，随后补建最新结果，避免连续变化时永远显示不出来。
#[derive(Resource)]
pub struct NaturalDisplay {
    identity: Arc<()>,
    pool: Arc<ThreadPool>,
    pub(super) run: WorldRun,
    pub(super) mode: NaturalView,
    pub(super) limits: DisplayLimits,
    pub(super) next_ticket: Option<NonZeroU64>,
    pub(super) cache: DisplayCache,
    pub(super) executor: ComputeExecutor<TaskKey, MeshTask>,
    pub(super) fault: Option<DisplayError>,
    #[cfg(test)]
    pub(super) refresh_count: usize,
    #[cfg(test)]
    pub(super) capacity_checks: usize,
    #[cfg(test)]
    pub(super) dispatch_attempts: Vec<ChunkKey>,
}

impl NaturalDisplay {
    /// 接入宿主共用的 CPU 池，不创建第二份线程预算。
    #[must_use]
    pub fn new(run: WorldRun, pool: Arc<ThreadPool>, limits: DisplayLimits) -> Self {
        Self {
            identity: Arc::new(()),
            pool: Arc::clone(&pool),
            run,
            mode: NaturalView::default(),
            limits,
            next_ticket: Some(NonZeroU64::MIN),
            cache: DisplayCache::default(),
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

    // 所有 Entry 变化在同一独占调用内更新贡献集合差，索引只保存当前真实贡献。
    pub(super) fn update_entry(
        &mut self,
        key: ChunkKey,
        update: impl FnOnce(&mut Entry, &PresentationView),
    ) {
        let Some(entry) = self.cache.entries.get_mut(&key) else {
            return;
        };
        let Some(group) = self.cache.groups.get_mut(&entry.group) else {
            return;
        };
        let old = entry.dependencies();
        let old_contribution = entry.contribution();
        let old_capacity = entry.capacity_condition();
        let ready = ReadyTarget::new(group.center, key);
        if entry.work.is_queued() {
            self.cache.ready.remove(&ready);
        }
        update(entry, &group.view);
        self.cache
            .contribution
            .replace(old_contribution, entry.contribution());
        if entry.work.is_queued() {
            self.cache.ready.insert(ready);
        }
        let new_capacity = entry.capacity_condition();
        group.reindex(key, &old, &entry.dependencies());
        self.reindex_capacity(key, old_capacity, new_capacity);
    }

    pub(super) fn refresh_entry(&mut self, key: ChunkKey) {
        #[cfg(test)]
        {
            self.refresh_count += 1;
        }
        let free_bytes = self.limits.max_mesh_bytes.get() - self.output_usage().1;
        self.update_entry(key, |entry, view| entry.refresh(view, free_bytes));
    }

    pub(super) fn remove_entry(&mut self, key: ChunkKey) {
        if let Some(entry) = self.cache.entries.remove(&key) {
            self.cache
                .contribution
                .replace(entry.contribution(), EntryContribution::default());
            if let Some(group) = self.cache.groups.get_mut(&entry.group) {
                if entry.work.is_queued() {
                    self.cache
                        .ready
                        .remove(&ReadyTarget::new(group.center, key));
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
            self.cache.capacity_blocked.insert(key);
            if old != new {
                self.cache.capacity_dirty.insert(key);
            }
        } else {
            self.cache.capacity_blocked.remove(&key);
            self.cache.capacity_dirty.remove(&key);
            if self.cache.capacity_blocked.is_empty() {
                self.cache.capacity_blocked = HashSet::new();
            }
            if self.cache.capacity_dirty.is_empty() {
                self.cache.capacity_dirty = HashSet::new();
            }
        }
    }

    // 物理输入独立于目标生命周期，只随接纳与回报消费增减。
    pub(super) fn insert_in_flight(&mut self, ticket: DisplayTicket, task: InFlight) {
        let bytes = task.input_bytes;
        if let Some(old) = self.cache.in_flight.insert(ticket, task) {
            self.cache.in_flight_bytes -= old.input_bytes;
        }
        self.cache.in_flight_bytes += bytes;
    }

    pub(super) fn remove_in_flight(&mut self, ticket: DisplayTicket) -> Option<InFlight> {
        let task = self.cache.in_flight.remove(&ticket)?;
        self.cache.in_flight_bytes -= task.input_bytes;
        Some(task)
    }

    /// 取得用于绑定下游场景的弱身份，不延长本实例生命周期。
    #[must_use]
    pub fn owner(&self) -> DisplayOwner {
        DisplayOwner::new(&self.identity)
    }

    /// 核对下游场景当前是否仍绑定本实例。
    #[must_use]
    pub fn matches_owner(&self, owner: &DisplayOwner) -> bool {
        owner.matches(&self.identity)
    }

    /// 从现有显示配置派生下游 CPU 周转的输入上限和槽位，复用同一计算池。
    #[must_use]
    pub fn downstream_work(&self) -> DownstreamWork {
        DownstreamWork {
            pool: Arc::clone(&self.pool),
            max_in_flight: self.limits.max_in_flight,
            max_input_bytes: self.limits.max_mesh_bytes,
        }
    }

    /// 枚举当前目标，含等待输入的目标。迭代顺序不表示优先级。
    pub fn scene_keys(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        self.cache.entries.keys().copied()
    }

    /// 按当前有效输入复核持有的来源。目标已撤下时返回 `None`。
    #[must_use]
    pub fn source_status(
        &self,
        key: ChunkKey,
        sources: &SourceManifest,
        speculative: bool,
    ) -> Option<ContextStatus> {
        self.cache.entries.get(&key).and_then(|entry| {
            let view = &self.cache.groups.get(&entry.group)?.view;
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
                } else if speculative && !source::matches(sources, true, view) {
                    ContextStatus::Changed
                } else {
                    sources.context_status(|key| view.snapshot(key))
                }
            })
        })
    }

    /// 提供稳定的下游派活顺序，依次比较距离、空间身份与坐标。
    #[must_use]
    pub fn priority(&self, key: ChunkKey) -> (u128, u32, [i64; 3]) {
        self.cache
            .entries
            .get(&key)
            .and_then(|entry| self.cache.groups.get(&entry.group))
            .map_or((u128::MAX, key.space().0, key.coords()), |group| {
                ReadyTarget::new(group.center, key).priority()
            })
    }

    /// 取得已安装显示。`Known` 的零三角形结果与尚未准备好的 `NotResident` 不同。
    #[must_use]
    pub fn displayed(&self, key: ChunkKey) -> Lookup<&DisplayRecord> {
        self.cache
            .entries
            .get(&key)
            .and_then(|entry| entry.displayed.as_ref())
            .map_or(Lookup::NotResident, Lookup::Known)
    }

    /// 场景已接管对应票号时归还 CPU 成品；共享者仍在读取时保持原成品与费用。
    pub fn release_payload(&mut self, owner: &DisplayOwner, key: ChunkKey, ticket: DisplayTicket) {
        if !self.matches_owner(owner) {
            return;
        }
        self.update_entry(key, |entry, _| {
            if let Some(record) = &mut entry.displayed
                && record.ticket() == ticket
            {
                record.release_payload();
            }
        });
    }

    /// 当前票号的非空成品已归还，且尚无替换或重建工作。
    #[must_use]
    pub fn needs_payload(&self, key: ChunkKey, ticket: DisplayTicket) -> bool {
        self.cache.entries.get(&key).is_some_and(|entry| {
            matches!(entry.work, WorkState::Fresh)
                && entry.displayed.as_ref().is_some_and(|record| {
                    record.ticket() == ticket && !record.is_empty() && record.payload().is_none()
                })
        })
    }

    /// 场景缺少已归还的非空成品时，安排从当前输入重建，由后续推进预算派发新票号。
    pub fn request_payload(&mut self, owner: &DisplayOwner, key: ChunkKey, ticket: DisplayTicket) {
        if self.matches_owner(owner) && self.needs_payload(key, ticket) {
            self.update_entry(key, |entry, _| entry.work = WorkState::Rebuild);
        }
    }

    /// 当前目标的等待或容量原因，不输出伪造的空网格。
    #[must_use]
    pub fn issue(&self, key: ChunkKey) -> Option<DisplayIssue> {
        match &self.cache.entries.get(&key)?.work {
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

    pub(super) const fn output_usage(&self) -> (usize, usize) {
        (
            self.cache.contribution.output_slots,
            self.cache.contribution.mesh_bytes,
        )
    }

    pub(super) const fn input_bytes(&self) -> usize {
        self.cache.in_flight_bytes
    }

    /// 汇总所有仍被本所有者持有的显示结果，包含暂未展示的旧模式缓存。
    ///
    /// 与 `stats().mesh_bytes` 使用同一组记录，不通过当前可见性或确认范围筛选。
    /// 保持逐结果可达载荷口径，不跨外部共享扣重，不含在途输入及工作线程 scratch。
    #[must_use]
    pub fn memory_breakdown(&self) -> DisplayMemoryBreakdown {
        self.cache
            .entries
            .values()
            .filter_map(|entry| entry.displayed.as_ref())
            .map(DisplayRecord::memory_breakdown)
            .fold(DisplayMemoryBreakdown::default(), |mut total, part| {
                total += part;
                total
            })
    }

    /// 来访仍缓存的显示记录所持有的来源清单，覆盖当前绑定和产物的构建来源。
    ///
    /// 包含旧模式记录；尚未采用的任务、输入与回报不在此目录中。
    #[cfg(feature = "memory-inventory")]
    pub fn visit_cached_sources<'a>(&'a self, mut visit: impl FnMut(&'a SourceManifest)) {
        for record in self
            .cache
            .entries
            .values()
            .filter_map(|entry| entry.displayed.as_ref())
        {
            visit(record.sources());
            if let Some(payload) = record.payload() {
                visit(payload.mesh().sources());
                visit(payload.blocks().sources());
            }
        }
    }

    /// 有界目录和在途载荷统计，不把源数据缺失计为已安装空结果。
    ///
    /// 从目标状态变更及物理任务接纳、消费时维护的汇总读取，查询成本与目录大小无关。
    #[must_use]
    pub fn stats(&self) -> DisplayStats {
        DisplayStats {
            targets: self.cache.entries.len(),
            in_flight: self.cache.in_flight.len(),
            meshes: self.cache.contribution.meshes,
            input_bytes: self.input_bytes(),
            mesh_bytes: self.cache.contribution.mesh_bytes,
            waiting: self.cache.contribution.waiting,
            blocked: self.cache.contribution.blocked,
        }
    }

    /// 立即请求停止显示计算，将任务结算和 CPU 缓存释放一并移交池外。
    pub fn shutdown(self) -> DisplayShutdown {
        DisplayShutdown {
            inner: self.executor.shutdown(),
            fault: self.fault.map(Box::new),
            cache: Box::new(self.cache),
        }
    }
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
