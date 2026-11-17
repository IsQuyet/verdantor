use std::{
    collections::{HashMap, HashSet},
    num::NonZeroU64,
    sync::{Arc, Weak},
};

use bevy_ecs::prelude::Resource;
use compute::{ComputeExecutor, ComputeShutdown, SubmitError, TaskEvent, TaskInput};
use crossbeam_channel::TryRecvError;
use mesh::{BlockMesh, MeshError};
use rayon::ThreadPool;
use replica::ConfirmedView;
use space::ChunkKey;
use voxel::{Lookup, MemoryUsage};
use world_state::{ContextStatus, SourceManifest, WorldRun};

use crate::{
    DisplayBudget, DisplayError, DisplayLimits, DisplayMesh, MaterialMixtures, NaturalView,
    task::{DisplayBuild, MeshCompletion, MeshTask, TaskKey},
};

/// 一次显示取快照的票号，只在所属运行、区域和用途内比较，不是世界提交号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DisplayTicket(NonZeroU64);
impl DisplayTicket {
    /// 诊断和表现映射使用的数值，不为它提供跨区域的排序语义。
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0.get()
    }
}

/// 一个需要显示的区域及已经绑定的不可变确认输入组。
#[derive(Debug, Clone)]
pub struct DisplayTarget {
    /// 输出几何的归属区域。
    pub key: ChunkKey,
    /// 必须包含本区域及算法边带，尚缺数据时明确等待，不补空气。
    pub view: Arc<ConfirmedView>,
}

/// 已采用的显示版本，不构成新的确认事实或权威交互几何。
#[derive(Debug, Clone)]
pub struct DisplayRecord {
    ticket: DisplayTicket,
    mesh: Arc<DisplayMesh>,
    materials: Arc<MaterialMixtures>,
    blocks: Arc<BlockMesh>,
    sources: Arc<SourceManifest>,
    usage: MemoryUsage,
}
impl DisplayRecord {
    /// 该区域本次显示的取快照票号。
    #[must_use]
    pub const fn ticket(&self) -> DisplayTicket {
        self.ticket
    }
    /// 绑定原内容解释的不可变网格，换相机锚点不重建。
    #[must_use]
    pub const fn mesh(&self) -> &Arc<DisplayMesh> {
        &self.mesh
    }

    /// 从同一冻结输入构建的完整源顶点材料分布。
    #[must_use]
    pub fn materials(&self) -> &MaterialMixtures {
        &self.materials
    }

    /// 与自然表示分离的 Cube 与 Template 硬几何，保留真实部分面覆盖。
    #[must_use]
    pub fn blocks(&self) -> &BlockMesh {
        &self.blocks
    }

    /// 本次 Chunk 显示的完整依赖，包含自然列与方块列，不含液体列。
    #[must_use]
    pub fn sources(&self) -> &SourceManifest {
        &self.sources
    }

    pub(crate) fn shared_sources(&self) -> Arc<SourceManifest> {
        Arc::clone(&self.sources)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.mesh.is_empty() && self.blocks.quads().is_empty()
    }

    /// 本条显示记录的可达 Rust 载荷，不跨外部共享扣重，不含共享内容表。
    #[must_use]
    pub const fn memory_usage(&self) -> MemoryUsage {
        self.usage
    }

    pub(crate) fn layout_usage(
        mesh: MemoryUsage,
        materials: MemoryUsage,
        blocks: MemoryUsage,
        sources: &SourceManifest,
    ) -> Option<MemoryUsage> {
        let heap_bytes = size_of::<[usize; 8]>()
            .checked_add(mesh.inline_bytes)?
            .checked_add(mesh.heap_bytes)?
            .checked_add(materials.inline_bytes)?
            .checked_add(materials.heap_bytes)?
            .checked_add(blocks.total_bytes())?
            .checked_add(sources.memory_usage().total_bytes())?;
        Some(MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes,
        })
    }
}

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

enum WorkState {
    Idle,
    Fresh,
    Loading(DisplayTicket),
    Waiting {
        view: Weak<ConfirmedView>,
        key: ChunkKey,
    },
    BlockedInput {
        view: Weak<ConfirmedView>,
        issue: DisplayIssue,
    },
    BlockedMesh {
        sources: Arc<SourceManifest>,
        required: Option<usize>,
        issue: DisplayIssue,
    },
}
struct Entry {
    view: Arc<ConfirmedView>,
    work: WorkState,
    displayed: Option<DisplayRecord>,
}
struct InFlight {
    key: ChunkKey,
    mode: NaturalView,
    input_bytes: usize,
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
    center: Option<ChunkKey>,
    next_ticket: Option<NonZeroU64>,
    entries: HashMap<ChunkKey, Entry>,
    in_flight: HashMap<DisplayTicket, InFlight>,
    executor: ComputeExecutor<TaskKey, MeshTask>,
    fault: Option<DisplayError>,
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
            center: None,
            next_ticket: Some(NonZeroU64::MIN),
            entries: HashMap::new(),
            in_flight: HashMap::new(),
            executor: ComputeExecutor::new(pool, limits.max_in_flight),
            fault: None,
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
            for entry in self.entries.values_mut() {
                entry.displayed = None;
                entry.work = WorkState::Idle;
            }
        }
        Ok(())
    }

    /// 替换有限目标集，输入预检失败时保留原需求和显示。
    ///
    /// 移除目标不释放其物理在途容量，重订阅同一区域也不会接纳旧票号回报。
    ///
    /// # Errors
    ///
    /// 目标超限、重复、运行不符或任务域已失败时拒绝。
    pub fn set_targets(
        &mut self,
        center: ChunkKey,
        targets: &[DisplayTarget],
    ) -> Result<(), DisplayError> {
        if let Some(fault) = &self.fault {
            return Err(fault.clone());
        }
        if targets.len() > self.limits.max_targets.get() {
            return Err(DisplayError::TargetLimit {
                limit: self.limits.max_targets.get(),
            });
        }
        let mut keys = HashSet::new();
        for target in targets {
            if !keys.insert(target.key) {
                return Err(DisplayError::DuplicateTarget { key: target.key });
            }
            if let Some(point) = target.view.at()
                && point.run() != self.run
            {
                return Err(DisplayError::WrongRun {
                    expected: self.run,
                    actual: point.run(),
                });
            }
        }
        self.entries.retain(|key, _| keys.contains(key));
        self.center = Some(center);
        for target in targets {
            if let Some(entry) = self.entries.get_mut(&target.key) {
                if Arc::ptr_eq(&entry.view, &target.view) {
                    continue;
                }
                entry.view = Arc::clone(&target.view);
                refresh(entry);
            } else {
                self.entries.insert(
                    target.key,
                    Entry {
                        view: Arc::clone(&target.view),
                        work: WorkState::Idle,
                        displayed: None,
                    },
                );
            }
        }
        self.retry_capacity();
        Ok(())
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
        self.entries.get(&key).map(|entry| {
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
                sources.context_status(|key| entry.view.snapshot(key))
            }
        })
    }

    pub(crate) fn priority(&self, key: ChunkKey) -> (u128, u32, [i64; 3]) {
        (
            self.center
                .map_or(u128::MAX, |center| distance(center, key)),
            key.space().0,
            key.coords(),
        )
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
                    if let Some(tag) = key {
                        self.in_flight.remove(&tag.ticket);
                    }
                    return Err(DisplayError::Compute {
                        key: key.map(|tag| tag.key),
                        message,
                    });
                }
                TaskEvent::Completed { key, output } => (key, output),
            };
            let Some(physical) = self.in_flight.remove(&tag.ticket) else {
                progress.stale += 1;
                continue;
            };
            if physical.key != tag.key || physical.mode != tag.mode {
                return Err(DisplayError::ResultSource { key: tag.key });
            }
            if tag.mode != self.mode {
                progress.stale += 1;
                continue;
            }
            let Some(entry) = self.entries.get_mut(&tag.key) else {
                progress.stale += 1;
                continue;
            };
            if !matches!(entry.work, WorkState::Loading(ticket) if ticket == tag.ticket) {
                progress.stale += 1;
                continue;
            }
            entry.work = WorkState::Idle;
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
        match output {
            MeshCompletion::Cancelled => {}
            MeshCompletion::Oversize {
                sources,
                required,
                limit,
            } => {
                if sources.run_id() != self.run {
                    return Err(DisplayError::ResultSource { key: tag.key });
                }
                if self.source_status(tag.key, &sources) != Some(ContextStatus::Compatible)
                    || !self
                        .entries
                        .get(&tag.key)
                        .is_some_and(|entry| sources.matches(|key| entry.view.snapshot(key)))
                {
                    // 超限只证明旧输入不能构建，不约束已经到达的较新输入。
                    progress.stale += 1;
                    return Ok(());
                }
                if limit < self.limits.max_mesh_bytes.get() {
                    if let Some(entry) = self.entries.get_mut(&tag.key) {
                        entry.work = WorkState::BlockedMesh {
                            sources: Arc::new(sources),
                            required: Some(required),
                            issue: DisplayIssue::BuildBytes { required, limit },
                        };
                    }
                    return Ok(());
                }
                let usage = self.output_usage();
                let Some(entry) = self.entries.get_mut(&tag.key) else {
                    return Ok(());
                };
                let old = entry
                    .displayed
                    .as_ref()
                    .map(|record| record.memory_usage().total_bytes());
                let Some(issue) = output_issue(self.limits, usage, old, Some(required)) else {
                    return Err(DisplayError::ResultSource { key: tag.key });
                };
                entry.work = WorkState::BlockedMesh {
                    sources: Arc::new(sources),
                    required: Some(required),
                    issue,
                };
            }
            MeshCompletion::Built(result) => {
                let build = result.map_err(|error| error.at(tag.key))?;
                if build.mesh.key() != tag.key
                    || build.sources.run_id() != self.run
                    || build.mesh.mode() != tag.mode
                {
                    return Err(DisplayError::ResultSource { key: tag.key });
                }
                if self.source_status(tag.key, &build.sources) != Some(ContextStatus::Compatible)
                    || self
                        .entries
                        .get(&tag.key)
                        .and_then(|entry| entry.displayed.as_ref())
                        .is_some_and(|displayed| displayed.ticket.value() >= tag.ticket.value())
                {
                    progress.stale += 1;
                    return Ok(());
                }
                self.install(tag, build, progress);
            }
        }
        Ok(())
    }

    fn install(&mut self, tag: TaskKey, build: DisplayBuild, progress: &mut DisplayProgress) {
        let usage = self.output_usage();
        let Some(entry) = self.entries.get_mut(&tag.key) else {
            return;
        };
        let old = entry
            .displayed
            .as_ref()
            .map(|record| record.memory_usage().total_bytes());
        let required = build.usage.total_bytes();
        let fresh = build.sources.matches(|key| entry.view.snapshot(key));
        if let Some(issue) = output_issue(self.limits, usage, old, Some(required)) {
            if !fresh {
                progress.stale += 1;
                return;
            }
            entry.work = WorkState::BlockedMesh {
                sources: Arc::new(build.sources.clone()),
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
    }

    fn dispatch(
        &mut self,
        budget: usize,
        progress: &mut DisplayProgress,
    ) -> Result<(), DisplayError> {
        if self.center.is_none() {
            return Ok(());
        }
        let mut candidates: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, entry)| matches!(entry.work, WorkState::Idle))
            .map(|(&key, _)| key)
            .collect();
        candidates.sort_unstable_by_key(|key| self.priority(*key));
        for key in candidates.into_iter().take(budget) {
            if self.executor.remaining() == 0 {
                break;
            }
            let usage = self.output_usage();
            let input_available = self.limits.max_input_bytes.get() - self.input_bytes();
            let Some(entry) = self.entries.get_mut(&key) else {
                continue;
            };
            let input = match MeshTask::gather(
                key,
                self.mode,
                self.limits
                    .max_mesh_bytes
                    .get()
                    .min(self.limits.max_build_bytes.get()),
                |key| match entry.view.snapshot(key) {
                    Lookup::Known(snapshot) => Lookup::Known(snapshot.clone()),
                    Lookup::NotResident => Lookup::NotResident,
                },
            ) {
                Ok(input) => input,
                Err(MeshError::MissingChunk { key }) => {
                    entry.work = WorkState::Waiting {
                        view: Arc::downgrade(&entry.view),
                        key,
                    };
                    continue;
                }
                Err(error) => return Err(DisplayError::Build { key, error }),
            };
            let charge = input.input_bytes();
            let Some(bytes) = charge.filter(|&bytes| bytes <= self.limits.max_input_bytes.get())
            else {
                entry.work = WorkState::BlockedInput {
                    view: Arc::downgrade(&entry.view),
                    issue: DisplayIssue::InputBytes {
                        required: charge,
                        limit: self.limits.max_input_bytes.get(),
                    },
                };
                continue;
            };
            let old = entry
                .displayed
                .as_ref()
                .map(|record| record.memory_usage().total_bytes());
            if let Some(issue) = output_issue(self.limits, usage, old, None) {
                entry.work = WorkState::BlockedMesh {
                    sources: Arc::new(input.sources().clone()),
                    required: None,
                    issue,
                };
                continue;
            }
            if bytes > input_available {
                continue;
            }
            let serial = self.next_ticket.ok_or(DisplayError::TicketExhausted)?;
            self.next_ticket = serial.checked_add(1);
            let ticket = DisplayTicket(serial);
            let mode = input.mode();
            let tag = TaskKey { key, ticket, mode };
            match self.executor.try_submit(TaskInput::new(tag, input)) {
                Ok(()) => {
                    self.in_flight.insert(
                        ticket,
                        InFlight {
                            key,
                            mode,
                            input_bytes: bytes,
                        },
                    );
                    if let Some(entry) = self.entries.get_mut(&key) {
                        entry.work = WorkState::Loading(ticket);
                    }
                    progress.submitted += 1;
                }
                Err(SubmitError::Full(input) | SubmitError::Failed(input)) => {
                    drop(input);
                    break;
                }
            }
        }
        Ok(())
    }

    fn retry_capacity(&mut self) {
        let usage = self.output_usage();
        for entry in self.entries.values_mut() {
            if let WorkState::BlockedMesh {
                required, issue, ..
            } = &mut entry.work
            {
                if matches!(issue, DisplayIssue::BuildBytes { .. }) {
                    continue;
                }
                let old = entry
                    .displayed
                    .as_ref()
                    .map(|record| record.memory_usage().total_bytes());
                if let Some(current) = output_issue(self.limits, usage, old, *required) {
                    *issue = current;
                } else {
                    entry.work = WorkState::Idle;
                }
            }
        }
    }

    fn output_usage(&self) -> (usize, usize) {
        let count = self
            .entries
            .values()
            .filter(|entry| {
                entry.displayed.is_some() || matches!(entry.work, WorkState::Loading(_))
            })
            .count();
        (count, self.mesh_bytes())
    }
    fn input_bytes(&self) -> usize {
        self.in_flight.values().map(|task| task.input_bytes).sum()
    }
    fn mesh_bytes(&self) -> usize {
        self.entries
            .values()
            .filter_map(|entry| entry.displayed.as_ref())
            .map(|record| record.memory_usage().total_bytes())
            .sum()
    }

    /// 有界目录和在途载荷统计，不把源数据缺失计为已安装空结果。
    #[must_use]
    pub fn stats(&self) -> DisplayStats {
        DisplayStats {
            targets: self.entries.len(),
            in_flight: self.in_flight.len(),
            meshes: self
                .entries
                .values()
                .filter(|entry| entry.displayed.is_some())
                .count(),
            input_bytes: self.input_bytes(),
            mesh_bytes: self.mesh_bytes(),
            waiting: self
                .entries
                .values()
                .filter(|entry| matches!(entry.work, WorkState::Waiting { .. }))
                .count(),
            blocked: self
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

    /// 结束显示所有者并移交池外等待凭证，不在客户端线程同步等待。
    pub fn shutdown(self) -> DisplayShutdown {
        DisplayShutdown {
            inner: self.executor.shutdown(),
            fault: self.fault.map(Box::new),
        }
    }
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

fn refresh(entry: &mut Entry) {
    if entry.displayed.as_ref().is_some_and(|displayed| {
        displayed
            .sources()
            .context_status(|key| entry.view.snapshot(key))
            == ContextStatus::Changed
    }) {
        entry.displayed = None;
    }
    match &entry.work {
        WorkState::Loading(_) => return,
        WorkState::Waiting { view, .. } | WorkState::BlockedInput { view, .. }
            if Weak::ptr_eq(view, &Arc::downgrade(&entry.view)) =>
        {
            return;
        }
        WorkState::BlockedMesh { sources, .. }
            if sources.matches(|key| entry.view.snapshot(key)) =>
        {
            return;
        }
        _ => {}
    }
    entry.work = if entry
        .displayed
        .as_ref()
        .is_some_and(|displayed| displayed.sources().matches(|key| entry.view.snapshot(key)))
    {
        WorkState::Fresh
    } else {
        WorkState::Idle
    };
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
