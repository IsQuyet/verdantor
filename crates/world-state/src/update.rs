use std::sync::Arc;

use content::{CompiledContent, ContentChunk};
use space::ChunkKey;
use voxel::{
    BrickPosition, ChunkData, ChunkPatch, ColumnKind, MemoryUsage, PatchApplyPlan,
    PreparedPatchApply,
};

use crate::{
    BrickChanges, ChunkContentId, ChunkRevisionId, ChunkSnapshot, ColumnVersion, CommitPoint,
    GenerationId, StateError, UpdateError, fingerprint::chunk_revision_id,
};

#[cfg(test)]
thread_local! {
    static PATCH_FINISH_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PREPARED_CLONE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PREPARED_RESOLVE_ACTIVE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[derive(Debug)]
struct PreparedResolveDropProbe;

#[cfg(test)]
impl PreparedResolveDropProbe {
    fn new() -> Self {
        PREPARED_RESOLVE_ACTIVE.with(|active| active.set(active.get() + 1));
        Self
    }
}

#[cfg(test)]
impl Drop for PreparedResolveDropProbe {
    fn drop(&mut self) {
        PREPARED_RESOLVE_ACTIVE.with(|active| active.set(active.get() - 1));
    }
}

#[cfg(test)]
fn assert_prepared_wrapper_dropped(active_before: usize) {
    assert_eq!(
        PREPARED_RESOLVE_ACTIVE.with(std::cell::Cell::get),
        active_before - 1,
        "consuming materialization must drop this Prepared wrapper before reconstruction",
    );
}

/// 接收方实际确认持有的区域版本及其世界观察切点。
///
/// 观察切点可以晚于区域最近变化，不参与区域版本身份。公开字段便于协议显式映射，
/// 使用方仍须在解析补丁时核对真实快照，不能将声明当作已验证的基底。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkBase {
    /// 已经确认观察到该区域状态的世界切点。
    pub observed: CommitPoint,
    /// 在该切点持有的完整区域版本身份。
    pub revision: ChunkRevisionId,
}

impl ChunkBase {
    /// 从真实快照与已确认观察切点构造基底声明。
    ///
    /// # Errors
    ///
    /// 观察切点与快照运行不同，或早于快照最近变化时拒绝。
    pub fn new(snapshot: &ChunkSnapshot, observed: CommitPoint) -> Result<Self, UpdateError> {
        if snapshot.changed_at().run() != observed.run() {
            return Err(StateError::RunMismatch.into());
        }
        if snapshot.changed_at().seq().value() > observed.seq().value() {
            return Err(UpdateError::ObservationBeforeChange);
        }
        Ok(Self {
            observed,
            revision: snapshot.revision_id(),
        })
    }
}

/// 区域更新承载完整载荷或相对精确基底的自有 Brick 载荷。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkUpdateKind {
    /// 不需要基底即可重建目标。
    Full,
    /// 只能在匹配观察切点和版本的真实基底上重建目标。
    Patch,
}

/// 一个冻结目标的完整或增量更新，不持有源区域快照。
///
/// 目标描述符只有一个私有构造入口。补丁仅保留选中的完整 Brick 编码，
/// 不通过源 Chunk 的共享句柄把未传输载荷留在内存中。
#[derive(Debug, Clone)]
pub struct ChunkUpdate {
    target: ChunkTarget,
    storage: Storage,
}

/// 借用已有快照的更新预检结果，可在同步准备阶段复用已计算的目标身份。
///
/// Plan 不拥有载荷，也不应跨越借用快照的调用阶段存入待处理状态。
#[derive(Debug)]
pub struct ChunkUpdatePlan<'a> {
    snapshot: &'a ChunkSnapshot,
    content_id: ChunkContentId,
    revision: ChunkRevisionId,
}

/// 一个冻结区域目标的完整描述符，不持有逻辑载荷。
///
/// 字段由更新构造入口统一取得。相等性核对全部来源、内容身份与历史，
/// 不代表尚未解析的更新载荷已经验证。解析后可单独保留本描述符用于目标去重，
/// 不必同时保留原始 Full 更新及其完整载荷。
#[derive(Debug, Clone)]
pub struct ChunkTarget {
    content: Arc<CompiledContent>,
    key: ChunkKey,
    generation: GenerationId,
    columns: [ColumnVersion; 3],
    bricks: BrickChanges,
    changed: CommitPoint,
    content_id: ChunkContentId,
    revision: ChunkRevisionId,
}

#[derive(Debug, Clone)]
enum Storage {
    Full(ChunkData),
    Patch {
        base: ChunkBase,
        payload: ChunkPatch,
    },
}

#[derive(Debug)]
enum ResolveInput<'a> {
    Full {
        data: &'a ChunkData,
    },
    Patch {
        base: &'a ChunkSnapshot,
        apply: PatchApplyPlan<'a>,
    },
    Cached {
        data: &'a ChunkData,
    },
}

/// 借用更新与输入快照的受检解析计划，不持有重建输出。
#[derive(Debug)]
pub struct ChunkResolvePlan<'a> {
    target: &'a ChunkTarget,
    input: ResolveInput<'a>,
    domain_layout_peak: usize,
}

/// 已许可布局并准备轻目录的受检候选，尚未克隆重 Brick 或产生 Snapshot。
#[derive(Debug)]
pub struct PreparedChunkResolve<'a> {
    target: &'a ChunkTarget,
    data: &'a ChunkData,
    base: Option<&'a ChunkSnapshot>,
    apply: Option<PreparedPatchApply<'a>>,
    kind: PreparedKind,
    memory_usage: MemoryUsage,
    peak_bytes: usize,
    domain_layout_peak: usize,
    #[cfg(test)]
    _drop_probe: PreparedResolveDropProbe,
}

#[derive(Debug, Clone, Copy)]
enum PreparedKind {
    Full,
    Patch,
    Cached,
}

/// 区域更新完成验证后的解析结果，不修改调用方已有快照。
#[derive(Debug, Clone)]
pub enum UpdateResolution {
    /// 完整逻辑载荷、来源与身份均已验证，可以交给上层原子安装。
    Ready(ChunkSnapshot),
    /// 缺少精确匹配的真实基底，应请求同一目标的完整载荷。
    MissingBase,
}

impl ChunkUpdate {
    /// 从真实快照建立轻量预检，内容身份只计算一次，版本身份复用该结果。
    #[must_use]
    pub fn plan(snapshot: &ChunkSnapshot) -> ChunkUpdatePlan<'_> {
        let content_id = snapshot.content_id();
        let revision = snapshot.revision_with_content_id(content_id);
        ChunkUpdatePlan {
            snapshot,
            content_id,
            revision,
        }
    }

    /// 冻结完整目标，内容身份只计算一次，版本身份复用该结果。
    #[must_use]
    pub fn full(snapshot: ChunkSnapshot) -> Self {
        let plan = Self::plan(&snapshot);
        let target = ChunkTarget::from_snapshot_ids(&snapshot, plan.content_id, plan.revision);
        let data = snapshot.into_data().data().clone();
        Self::from_target_and_data(target, data)
    }

    fn from_target_and_data(target: ChunkTarget, data: ChunkData) -> Self {
        Self {
            target,
            storage: Storage::Full(data),
        }
    }

    /// 建立接收解析计划前要求的暂态预算下界。
    ///
    /// 覆盖目标验证、基底身份核对及内容/版本指纹阶段的显式 Hasher 与编码缓冲区，
    /// 不含调用方最终容器中的计划条目内联费用。接收方须在调用任何计划或目标验证
    /// 前满足此额度；返回的计划布局费用随后单独核验。
    #[must_use]
    pub fn planning_extra_bytes() -> usize {
        crate::fingerprint::planning_extra_bytes()
    }

    /// 预检完整或补丁更新，借用更新与基底直至计划完成。
    ///
    /// 目标合法性和补丁掩码先于缺基底判断。`Ok(None)` 仅表示现有 `MissingBase`
    /// 修复分支；其他来源、历史与费用问题均以错误返回。
    ///
    /// # Errors
    ///
    /// 目标/运行/掩码/历史无效，或计划费用无法表示时返回对应错误。
    pub fn plan_resolve<'a>(
        &'a self,
        base: Option<(&'a ChunkSnapshot, CommitPoint)>,
    ) -> Result<Option<ChunkResolvePlan<'a>>, UpdateError> {
        self.target.validate()?;
        let input = match &self.storage {
            Storage::Full(data) => ResolveInput::Full { data },
            Storage::Patch {
                base: expected,
                payload,
            } => {
                self.target.validate_base_run(*expected)?;
                if payload.masks() != self.target.bricks.since(expected.observed.seq()) {
                    return Err(UpdateError::MasksMismatch);
                }
                let Some((snapshot, observed)) = base else {
                    return Ok(None);
                };
                if observed != expected.observed
                    || ChunkBase::new(snapshot, observed).ok() != Some(*expected)
                {
                    return Ok(None);
                }
                self.target.validate_history(snapshot, *expected)?;
                ResolveInput::Patch {
                    base: snapshot,
                    apply: payload.plan_apply(snapshot.data().data())?,
                }
            }
        };
        Ok(Some(ChunkResolvePlan::new(&self.target, input)?))
    }

    /// 按目标在基底观察切点之后的历史提取自有 Brick 载荷。
    ///
    /// 基底观察切点可以晚于目标最近变化。目标所属批次的观察切点由上层核对。
    ///
    /// # Errors
    ///
    /// 目标与声明基底运行不同时拒绝，精确基底与目标历史在解析时继续验证。
    pub fn patch(target: &ChunkSnapshot, base: ChunkBase) -> Result<Self, UpdateError> {
        Self::full(target.clone()).as_patch(base)
    }

    /// 从同一冻结完整目标提取补丁，无需重新扫描内容，复用冻结目标描述符。
    ///
    /// 新补丁不保留本对象的完整载荷。宿主可以保留完整更新供缺基底修复与重试，
    /// 同时向不同接收方按各自确认切点提取相同目标的补丁。
    ///
    /// # Errors
    ///
    /// 本对象不是完整更新，或声明基底与目标运行不同时拒绝。
    pub fn as_patch(&self, base: ChunkBase) -> Result<Self, UpdateError> {
        let Storage::Full(data) = &self.storage else {
            return Err(UpdateError::ExpectedFull);
        };
        self.target.validate()?;
        self.target.validate_base_run(base)?;
        Ok(Self {
            target: self.target.clone(),
            storage: Storage::Patch {
                base,
                payload: ChunkPatch::from_chunk(
                    data,
                    self.target.bricks.since(base.observed.seq()),
                ),
            },
        })
    }

    /// 借用唯一的完整目标描述符，不包含载荷或基底要求。
    #[must_use]
    pub const fn target(&self) -> &ChunkTarget {
        &self.target
    }

    /// 消费更新并移出目标描述符，不克隆目标历史 owner。
    #[must_use]
    pub fn into_target(self) -> ChunkTarget {
        self.target
    }

    /// 目标区域的精确空间身份。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.target.key
    }

    /// 目标最近持久变化，不是传输批次观察切点。
    #[must_use]
    pub const fn changed_at(&self) -> CommitPoint {
        self.target.changed
    }

    /// 冻结时计算的完整目标版本身份，不重新扫描逻辑载荷。
    #[must_use]
    pub const fn revision(&self) -> ChunkRevisionId {
        self.target.revision
    }

    /// 冻结时计算的规范目标内容身份，不重新扫描逻辑载荷。
    #[must_use]
    pub const fn content_id(&self) -> ChunkContentId {
        self.target.content_id
    }

    /// 目标载荷绑定的不可变内容解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.target.content
    }

    /// 本对象是完整更新还是相对基底的补丁。
    #[must_use]
    pub const fn kind(&self) -> ChunkUpdateKind {
        match &self.storage {
            Storage::Full(_) => ChunkUpdateKind::Full,
            Storage::Patch { .. } => ChunkUpdateKind::Patch,
        }
    }

    /// 补丁要求的精确基底，完整更新没有基底要求。
    #[must_use]
    pub const fn base(&self) -> Option<ChunkBase> {
        match &self.storage {
            Storage::Full(_) => None,
            Storage::Patch { base, .. } => Some(*base),
        }
    }

    /// 实际传输的三列空间 Brick 掩码，完整更新包含全部槽位。
    #[must_use]
    pub const fn masks(&self) -> [u64; 3] {
        match &self.storage {
            Storage::Full(_) => [u64::MAX; 3],
            Storage::Patch { payload, .. } => payload.masks(),
        }
    }

    /// 核对完整目标描述符，不以摘要相同代替元数据与历史核对。
    ///
    /// 不比较载荷，不证明尚未解析的补丁已经通过验证。完整更新和补丁可以具有
    /// 相同目标，完整对象相等性还会继续比较各自的实际载荷及基底要求。
    #[must_use]
    pub fn same_target(&self, other: &Self) -> bool {
        self.target == other.target
    }

    /// 预测从快照构造完整更新的内存，不计算内容身份或构造更新。
    ///
    /// 快照必须是已验证的现有状态。只追加数据载荷与目标历史的堆内存，更新、
    /// 载荷句柄及目标描述符的内联布局统一由 `ChunkUpdate` 自身计费。返回值表示
    /// Full 最终保留的内存，不含构造期间的临时峰值；峰值预算由调用层另行安排。
    #[must_use]
    pub fn full_memory_usage(snapshot: &ChunkSnapshot) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: snapshot.data().data().memory_usage().heap_bytes
                + snapshot.brick_changes().memory_usage().heap_bytes,
        }
    }

    /// 预测从快照提取相对基底补丁的内存，不创建 Full 或补丁载荷。
    ///
    /// 掩码严格来自快照中晚于观察切点的真实 Brick 历史，允许观察切点晚于目标
    /// 最近变化。运行不匹配时拒绝，避免跨运行比较裸提交序号。返回值表示 Patch
    /// 最终保留的内存，不含构造期间的临时峰值；峰值预算由调用层另行安排。
    ///
    /// # Errors
    ///
    /// 基底观察切点与快照不属于同一运行时返回 [`StateError::RunMismatch`]。
    pub fn patch_memory_usage(
        snapshot: &ChunkSnapshot,
        base: ChunkBase,
    ) -> Result<MemoryUsage, UpdateError> {
        if snapshot.changed_at().run() != base.observed.run() {
            return Err(StateError::RunMismatch.into());
        }
        let payload = ChunkPatch::from_chunk_memory_usage(
            snapshot.data().data(),
            snapshot.brick_changes().since(base.observed.seq()),
        );
        Ok(MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: payload.heap_bytes + snapshot.brick_changes().memory_usage().heap_bytes,
        })
    }

    /// 内联对象、实际可达载荷编码与详细 Brick 历史的保守内存计费。
    ///
    /// 不含共享内容表与分配器开销，不跨更新扣除 Arc 共享。嵌套对象已经在内联
    /// 对象或其容器中计费，只追加它们的堆内存，不重复计算内联大小。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        let payload_heap = match &self.storage {
            Storage::Full(data) => data.memory_usage().heap_bytes,
            Storage::Patch { payload, .. } => payload.memory_usage().heap_bytes,
        };
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: payload_heap + self.target.memory_usage().heap_bytes,
        }
    }

    /// 在私有候选中重建目标，校验内容规则、历史与完整目标身份。
    ///
    /// 补丁仅接受真实基底的观察切点与完整版本精确匹配，缺失或不符返回
    /// [`UpdateResolution::MissingBase`]，不修改旧状态。完整更新不依赖基底，
    /// 与已有状态之间的替换历史合同继续由上层安装方验证。
    ///
    /// # Errors
    ///
    /// 可直接判定的非法目标不被缺基底掩盖。基底匹配后若来源、历史、同版本列的
    /// 载荷、内容规则或完整目标摘要不符则返回具体错误，不降格为缺基底。
    pub fn resolve(
        &self,
        base: Option<(&ChunkSnapshot, CommitPoint)>,
    ) -> Result<UpdateResolution, UpdateError> {
        let Some(plan) = self.plan_resolve(base)? else {
            return Ok(UpdateResolution::MissingBase);
        };
        Ok(UpdateResolution::Ready(
            plan.prepare(usize::MAX)?.finish(usize::MAX)?,
        ))
    }
}

impl<'a> ChunkResolvePlan<'a> {
    fn new(target: &'a ChunkTarget, input: ResolveInput<'a>) -> Result<Self, UpdateError> {
        let voxel_layout = match &input {
            ResolveInput::Patch { apply, .. } => apply.layout_peak_bytes(),
            ResolveInput::Full { .. } | ResolveInput::Cached { .. } => 0,
        };
        let nested_plan = match &input {
            ResolveInput::Patch { .. } => size_of::<PatchApplyPlan<'a>>(),
            ResolveInput::Full { .. } | ResolveInput::Cached { .. } => 0,
        };
        let nested_prepared = match &input {
            ResolveInput::Patch { .. } => size_of::<PreparedPatchApply<'a>>(),
            ResolveInput::Full { .. } | ResolveInput::Cached { .. } => 0,
        };
        let plan_overhead = size_of::<Self>()
            .checked_sub(nested_plan)
            .ok_or_else(arithmetic_overflow)?;
        let prepared_overhead = size_of::<PreparedChunkResolve<'a>>()
            .checked_sub(nested_prepared)
            .ok_or_else(arithmetic_overflow)?;
        let outer = checked_add(plan_overhead, prepared_overhead)?;
        let build_layout = checked_add(outer, size_of::<ContentChunk>())?;
        let domain_layout_peak = checked_add(voxel_layout, outer)?.max(build_layout);
        Ok(Self {
            target,
            input,
            domain_layout_peak,
        })
    }

    /// prepare 前要求的域重建许可下界，含外层包装与轻布局暂态。
    #[must_use]
    pub const fn layout_peak_bytes(&self) -> usize {
        self.domain_layout_peak
    }

    /// 在先验布局许可通过后准备候选，并返回最终 Snapshot 与全阶段峰值报价。
    ///
    /// Patch 目录准备服从嵌套 voxel 计划的布局报价；Full/Cached 仅准备受检
    /// Snapshot 构造所需的轻量状态。输入 owner 费用由调用方独立计入。
    ///
    /// # Errors
    ///
    /// 许可不足或费用无法表示时，在重 Brick 克隆及 Snapshot 输出构造前返回错误。
    pub fn prepare(self, max_bytes: usize) -> Result<PreparedChunkResolve<'a>, UpdateError> {
        check_rebuild_budget(self.domain_layout_peak, max_bytes)?;
        let (data, base, apply, kind) = match self.input {
            ResolveInput::Full { data } => (data, None, None, PreparedKind::Full),
            ResolveInput::Cached { data } => (data, None, None, PreparedKind::Cached),
            ResolveInput::Patch { base, apply } => (
                base.data().data(),
                Some(base),
                Some(apply.prepare(max_bytes)?),
                PreparedKind::Patch,
            ),
        };
        let (memory_usage, peak_bytes) = quote_resolution(self.target, data, apply.as_ref(), kind)?;
        let peak_bytes = peak_bytes.max(self.domain_layout_peak);
        Ok(PreparedChunkResolve {
            target: self.target,
            data,
            base,
            apply,
            kind,
            memory_usage,
            peak_bytes,
            domain_layout_peak: self.domain_layout_peak,
            #[cfg(test)]
            _drop_probe: PreparedResolveDropProbe::new(),
        })
    }
}

impl PreparedChunkResolve<'_> {
    /// 完整输出 Snapshot 的留存费用；输入快照和更新 owner 由调用方另计。
    #[must_use]
    pub const fn memory_usage(&self) -> MemoryUsage {
        self.memory_usage
    }

    /// prepare 阶段通过后取得的完整两阶段峰值许可。
    ///
    /// 报价按不同时段分别核算：Patch 完成期间以 `Ev + W_nested` 计费，
    /// 其中 `Ev = Pv - Ov`，外层剩余字段、引用、许可和 nested 调用值计入 `W_nested`；
    /// 列差异核对另计仍存活的 wrapper 与遍历临时值。Full/Cached 克隆期间计入仍存活的
    /// Prepared wrapper 布局。统一校验期间计入 `W_validate`，包括实际哈希 Hasher/缓冲区、
    /// 目标引用和身份临时值。最终为 `max(P_layout, Os + max(各阶段 transient))`，`Os` 是
    /// 最终 Snapshot owner 的完整费用。输入 owners 另由调用方计费。
    #[must_use]
    pub const fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// 最终检查到的受检构造全过程布局峰值。
    #[must_use]
    pub const fn layout_peak_bytes(&self) -> usize {
        self.domain_layout_peak
    }

    /// 核验最终许可并材化快照；失败不会修改任何输入 owner。
    ///
    /// Patch 的重 Brick 克隆前再次核验许可。随后统一执行内容规则、完整内容指纹
    /// 和版本身份校验；同版本列与历史冲突在此之前保持原有错误语义。
    ///
    /// # Errors
    ///
    /// 许可不足、费用溢出、来源/列/内容/版本不符时返回对应错误。
    pub fn finish(self, max_bytes: usize) -> Result<ChunkSnapshot, UpdateError> {
        check_rebuild_budget(self.peak_bytes, max_bytes)?;
        #[cfg(test)]
        let active_before = PREPARED_RESOLVE_ACTIVE.with(std::cell::Cell::get);
        let (target, data) = self.into_rebuild_parts(max_bytes)?;
        #[cfg(test)]
        assert_prepared_wrapper_dropped(active_before);
        target.rebuild(data)
    }
}

impl<'a> PreparedChunkResolve<'a> {
    fn into_rebuild_parts(
        self,
        max_bytes: usize,
    ) -> Result<(&'a ChunkTarget, ChunkData), UpdateError> {
        match self {
            Self {
                target,
                data,
                kind: PreparedKind::Full | PreparedKind::Cached,
                ..
            } => {
                #[cfg(test)]
                PREPARED_CLONE_CALLS.with(|calls| calls.set(calls.get() + 1));
                Ok((target, data.clone()))
            }
            Self {
                target,
                base: Some(base),
                apply: Some(apply),
                kind: PreparedKind::Patch,
                ..
            } => {
                #[cfg(test)]
                PATCH_FINISH_CALLS.with(|calls| calls.set(calls.get() + 1));
                let data = apply.finish(max_bytes)?;
                let differences = base.data().data().differing_bricks(&data);
                for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
                    if target.columns[column.index()] == base.column_versions()[column.index()]
                        && differences[column.index()] != 0
                    {
                        return Err(UpdateError::ColumnConflict { column });
                    }
                }
                Ok((target, data))
            }
            _ => Err(arithmetic_overflow()),
        }
    }
}

fn quote_resolution(
    target: &ChunkTarget,
    data: &ChunkData,
    apply: Option<&PreparedPatchApply<'_>>,
    kind: PreparedKind,
) -> Result<(MemoryUsage, usize), UpdateError> {
    let (data_heap, voxel_peak, voxel_output) = match (kind, apply) {
        (PreparedKind::Patch, Some(apply)) => {
            let usage = apply.memory_usage();
            (usage.heap_bytes, apply.peak_bytes(), usage.total_bytes())
        }
        (PreparedKind::Patch, None) => return Err(arithmetic_overflow()),
        (PreparedKind::Full | PreparedKind::Cached, _) => (data.memory_usage().heap_bytes, 0, 0),
    };
    let history_heap = target.bricks.memory_usage().heap_bytes;
    let memory_usage = MemoryUsage {
        inline_bytes: size_of::<ChunkSnapshot>(),
        heap_bytes: checked_add(data_heap, history_heap)?,
    };
    let output_bytes = checked_add(memory_usage.inline_bytes, memory_usage.heap_bytes)?;
    let ev = voxel_peak
        .checked_sub(voxel_output)
        .ok_or_else(arithmetic_overflow)?;
    let (nested_finish_extra, column_validation_work, clone_work) =
        if matches!(kind, PreparedKind::Patch) {
            let wrapper_residual = prepared_wrapper_residual_bytes()?;
            (
                checked_add(ev, checked_add(wrapper_residual, nested_binding_bytes()?)?)?,
                checked_add(wrapper_residual, column_validation_work_bytes()?)?,
                0,
            )
        } else {
            // 克隆输出期间源 Prepared 仍在消费作用域内；哈希阶段则在 helper 返回后执行。
            (0, 0, size_of::<PreparedChunkResolve<'_>>())
        };
    let validation_work = validation_work_bytes()?;
    let transient = nested_finish_extra
        .max(column_validation_work)
        .max(clone_work)
        .max(validation_work);
    let peak = output_bytes.max(checked_add(output_bytes, transient)?);
    Ok((memory_usage, peak))
}

fn prepared_wrapper_residual_bytes() -> Result<usize, UpdateError> {
    size_of::<PreparedChunkResolve<'_>>()
        .checked_sub(size_of::<PreparedPatchApply<'_>>())
        .ok_or_else(arithmetic_overflow)
}

fn nested_binding_bytes() -> Result<usize, UpdateError> {
    // consuming helper 参数：目标与基底引用，以及嵌套 finish 的许可值。
    checked_sum([
        size_of::<&ChunkTarget>(),
        size_of::<&ChunkSnapshot>(),
        size_of::<usize>(),
    ])
}

fn column_validation_work_bytes() -> Result<usize, UpdateError> {
    // 输出 ChunkData 归 Os；仅计差异核对时的借用和局部结果。
    checked_sum([
        size_of::<&ChunkTarget>(),
        size_of::<&ChunkSnapshot>(),
        size_of::<&ChunkData>(),
        size_of::<[u64; 3]>(),
        size_of::<std::array::IntoIter<ColumnKind, 3>>(),
        size_of::<ColumnKind>(),
        size_of::<std::ops::Range<u8>>(),
        size_of::<BrickPosition>(),
        size_of::<[ColumnVersion; 3]>(),
    ])
}

fn validation_work_bytes() -> Result<usize, UpdateError> {
    // 由 consuming helper 返回后 wrapper 已销毁，hash 阶段只计活动函数帧与输出外值。
    let hash_work = checked_sum([
        crate::fingerprint::validation_work_bytes(),
        size_of::<&ChunkTarget>(),
        size_of::<&ChunkSnapshot>(),
        size_of::<&ContentChunk>(),
        size_of::<&CompiledContent>(),
        size_of::<&ChunkData>(),
        size_of::<ChunkContentId>(),
        size_of::<ChunkContentId>(),
        size_of::<ChunkRevisionId>(),
        size_of::<ChunkKey>(),
        size_of::<GenerationId>(),
        size_of::<CommitPoint>(),
        size_of::<[ColumnVersion; 3]>(),
        size_of::<&BrickChanges>(),
    ])?;
    let content_validation = checked_sum([
        size_of::<&CompiledContent>(),
        size_of::<&ChunkData>(),
        size_of::<voxel::ChunkIndex>(),
        size_of::<content::ContentRuleError>(),
    ])?;
    Ok(hash_work.max(content_validation))
}

fn checked_add(left: usize, right: usize) -> Result<usize, UpdateError> {
    left.checked_add(right).ok_or_else(arithmetic_overflow)
}

fn checked_sum(values: impl IntoIterator<Item = usize>) -> Result<usize, UpdateError> {
    values.into_iter().try_fold(0, checked_add)
}

fn check_rebuild_budget(required_bytes: usize, max_bytes: usize) -> Result<(), UpdateError> {
    if required_bytes <= max_bytes {
        Ok(())
    } else {
        Err(voxel::PatchApplyError::CapacityExceeded {
            required_bytes,
            max_bytes,
        }
        .into())
    }
}

fn arithmetic_overflow() -> UpdateError {
    voxel::PatchApplyError::ArithmeticOverflow.into()
}

impl PartialEq for ChunkUpdate {
    fn eq(&self, other: &Self) -> bool {
        self.same_target(other)
            && match (&self.storage, &other.storage) {
                (Storage::Full(left), Storage::Full(right)) => {
                    left.differing_bricks(right) == [0; 3]
                }
                (
                    Storage::Patch {
                        base: left_base,
                        payload: left,
                    },
                    Storage::Patch {
                        base: right_base,
                        payload: right,
                    },
                ) => left_base == right_base && left == right,
                _ => false,
            }
    }
}

impl Eq for ChunkUpdate {}

impl<'a> ChunkUpdatePlan<'a> {
    /// 借用用于预检的真实快照。
    #[must_use]
    pub const fn snapshot(&self) -> &'a ChunkSnapshot {
        self.snapshot
    }

    /// 此快照逻辑载荷的规范内容身份。
    #[must_use]
    pub const fn content_id(&self) -> ChunkContentId {
        self.content_id
    }

    /// 此快照来源、内容及完整历史的规范版本身份。
    #[must_use]
    pub const fn revision(&self) -> ChunkRevisionId {
        self.revision
    }

    /// 材化完整更新并复用预检阶段计算的身份。
    #[must_use]
    pub fn into_full(self) -> ChunkUpdate {
        let target = ChunkTarget::from_snapshot_ids(self.snapshot, self.content_id, self.revision);
        let data = self.snapshot.data().data().clone();
        ChunkUpdate::from_target_and_data(target, data)
    }
}

impl ChunkTarget {
    /// 目标区域的精确空间身份。
    #[must_use]
    pub const fn key(&self) -> ChunkKey {
        self.key
    }

    /// 目标最近持久变化，不是传输批次观察切点。
    #[must_use]
    pub const fn changed_at(&self) -> CommitPoint {
        self.changed
    }

    /// 冻结时计算的完整目标版本身份，不重新扫描逻辑载荷。
    #[must_use]
    pub const fn revision(&self) -> ChunkRevisionId {
        self.revision
    }

    /// 冻结时计算的规范目标内容身份，不重新扫描逻辑载荷。
    #[must_use]
    pub const fn content_id(&self) -> ChunkContentId {
        self.content_id
    }

    /// 目标载荷绑定的不可变内容解释上下文。
    #[must_use]
    pub const fn content(&self) -> &Arc<CompiledContent> {
        &self.content
    }

    /// 预检缓存载荷与冻结目标的来源关系，供后续受检构造使用。
    ///
    /// 缓存须属于同一世界、区域和内容解释上下文，可以来自其他启动世代。目标的
    /// 生成来源、列版本、Brick 历史与最近变化仍由本描述符决定。
    ///
    /// # Errors
    ///
    /// 目标元数据无效，或缓存定位、世界及内容上下文不匹配时返回错误。
    pub fn plan_rebind_cached<'a>(
        &'a self,
        cached: &'a ChunkSnapshot,
    ) -> Result<ChunkResolvePlan<'a>, UpdateError> {
        self.validate()?;
        if self.changed.run().world != cached.changed_at().run().world
            || self.key != cached.key()
            || self.content.id() != cached.data().content().id()
        {
            return Err(UpdateError::SourceMismatch);
        }
        ChunkResolvePlan::new(
            self,
            ResolveInput::Cached {
                data: cached.data().data(),
            },
        )
    }

    /// 校验缓存的逻辑载荷，并绑定到本冻结目标的来源与历史。
    ///
    /// 缓存须属于同一世界、区域和内容解释上下文，可以来自其他启动世代。
    /// 新快照的生成来源、列版本、Brick 历史与最近变化全部取自本目标，
    /// 载荷经内容规则和完整目标身份验证后仅成为候选，由上层按完整批次采用。
    ///
    /// # Errors
    ///
    /// 目标元数据无效、缓存定位或内容解释不符、载荷违反内容规则，或重建后的
    /// 内容与版本身份不符时返回对应更新错误，保留原缓存及目标不变。
    pub fn rebind_cached(&self, cached: &ChunkSnapshot) -> Result<ChunkSnapshot, UpdateError> {
        self.plan_rebind_cached(cached)?
            .prepare(usize::MAX)?
            .finish(usize::MAX)
    }

    /// 预测从快照构造此目标描述符的内存，不构造描述符或重新计算内容身份。
    ///
    /// 快照必须是已验证的现有状态。描述符内联布局与历史堆内存使用和
    /// [`Self::memory_usage`] 相同的公式。返回值表示目标描述符最终保留的内存，不含
    /// 构造期间的临时峰值；峰值预算由调用层另行安排。
    #[must_use]
    pub fn snapshot_memory_usage(snapshot: &ChunkSnapshot) -> MemoryUsage {
        Self::memory_usage_for(snapshot.brick_changes())
    }

    /// 描述符内联对象及详细 Brick 历史堆内存，不含载荷与共享内容表。
    ///
    /// 不跨描述符扣除 Arc 共享，不含分配器开销。作为其他内联对象的字段计费时，
    /// 只追加本对象的堆内存，避免重复计算内联大小。
    #[must_use]
    pub fn memory_usage(&self) -> MemoryUsage {
        Self::memory_usage_for(&self.bricks)
    }

    fn memory_usage_for(bricks: &BrickChanges) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: bricks.memory_usage().heap_bytes,
        }
    }

    fn from_snapshot_ids(
        snapshot: &ChunkSnapshot,
        content_id: ChunkContentId,
        revision: ChunkRevisionId,
    ) -> Self {
        Self {
            content: Arc::clone(snapshot.data().content()),
            key: snapshot.key(),
            generation: snapshot.generation(),
            columns: snapshot.column_versions(),
            bricks: snapshot.brick_changes().clone(),
            changed: snapshot.changed_at(),
            content_id,
            revision,
        }
    }

    /// 核对描述符的列版本、Brick 历史与声明版本身份。
    ///
    /// 接收方即使尚无缓存载荷，也可先检查冻结目标再决定是否请求 Full。
    /// 逻辑载荷仍由更新解析或缓存重绑定验证后，才能成为可采用候选。
    ///
    /// # Errors
    ///
    /// 列版本或 Brick 历史来自目标变化之后，或元数据与声明版本身份不符时拒绝。
    pub fn validate(&self) -> Result<(), UpdateError> {
        if self
            .columns
            .iter()
            .any(|column| column.value() > self.changed.seq().value())
        {
            return Err(StateError::ColumnFromFuture.into());
        }
        if self.bricks.latest().value() > self.changed.seq().value() {
            return Err(StateError::BrickFromFuture.into());
        }
        if chunk_revision_id(
            self.key,
            self.generation,
            self.changed,
            self.columns,
            &self.bricks,
            self.content_id,
        ) != self.revision
        {
            return Err(UpdateError::RevisionMismatch);
        }
        Ok(())
    }

    fn validate_base_run(&self, base: ChunkBase) -> Result<(), UpdateError> {
        if self.changed.run() != base.observed.run() {
            return Err(StateError::RunMismatch.into());
        }
        Ok(())
    }

    fn validate_history(
        &self,
        base: &ChunkSnapshot,
        expected: ChunkBase,
    ) -> Result<(), UpdateError> {
        if self.key != base.key()
            || self.generation != base.generation()
            || self.content.id() != base.data().content().id()
        {
            return Err(UpdateError::SourceMismatch);
        }
        // 观察切点以前只可能是已确认的同一事实，不能由新描述符追改。
        if self.changed.seq().value() <= expected.observed.seq().value()
            && self.revision != expected.revision
        {
            return Err(UpdateError::ChangeConflict);
        }
        for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
            for position in BrickPosition::all() {
                let after = self.bricks.at(column, position);
                if after.value() <= expected.observed.seq().value()
                    && after != base.brick_changes().at(column, position)
                {
                    return Err(UpdateError::HistoryConflict { column, position });
                }
            }
        }
        Ok(())
    }

    fn rebuild(&self, data: ChunkData) -> Result<ChunkSnapshot, UpdateError> {
        let data = ContentChunk::new(Arc::clone(&self.content), data)
            .map_err(|(index, source)| UpdateError::InvalidContent { index, source })?;
        let snapshot = ChunkSnapshot::new(
            self.key,
            self.generation,
            data,
            self.columns,
            self.changed,
            self.bricks.clone(),
        )?;
        let content_id = snapshot.content_id();
        if content_id != self.content_id {
            return Err(UpdateError::ContentMismatch);
        }
        if snapshot.revision_with_content_id(content_id) != self.revision {
            return Err(UpdateError::RevisionMismatch);
        }
        Ok(snapshot)
    }
}

impl PartialEq for ChunkTarget {
    fn eq(&self, other: &Self) -> bool {
        self.content.id() == other.content.id()
            && self.key == other.key
            && self.generation == other.generation
            && self.columns == other.columns
            && self.bricks == other.bricks
            && self.changed == other.changed
            && self.content_id == other.content_id
            && self.revision == other.revision
    }
}

impl Eq for ChunkTarget {}

#[cfg(test)]
mod tests {
    use std::{mem::size_of, sync::Arc};

    use content::{CompiledContent, ContentChunk, ContentRuleError, compile};
    use voxel::{BlockId, ChunkData, ChunkIndex, ChunkPatch, ColumnKind, VoxelSample};

    use super::{
        ChunkBase, ChunkTarget, ChunkUpdate, PATCH_FINISH_CALLS, PREPARED_CLONE_CALLS,
        PreparedChunkResolve, PreparedPatchApply, Storage, UpdateResolution,
    };
    use crate::{
        ChunkContentId, ChunkRevisionId, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq,
        GenerationId, RunEpoch, StateError, UpdateError, WorldId, WorldRun,
    };

    fn wrapper_residual_oracle() -> usize {
        size_of::<PreparedChunkResolve<'static>>() - size_of::<PreparedPatchApply<'static>>()
    }

    fn nested_finish_work_oracle() -> usize {
        wrapper_residual_oracle()
            + size_of::<&ChunkTarget>()
            + size_of::<&ChunkSnapshot>()
            + size_of::<usize>()
    }

    fn column_validation_work_oracle() -> usize {
        wrapper_residual_oracle()
            + size_of::<&ChunkTarget>()
            + size_of::<&ChunkSnapshot>()
            + size_of::<&ChunkData>()
            + size_of::<[u64; 3]>()
            + size_of::<std::array::IntoIter<ColumnKind, 3>>()
            + size_of::<ColumnKind>()
            + size_of::<std::ops::Range<u8>>()
            + size_of::<voxel::BrickPosition>()
            + size_of::<[ColumnVersion; 3]>()
    }

    fn validation_work_oracle() -> usize {
        let fingerprint_stage = size_of::<blake3::Hasher>()
            + 3 * voxel::BRICK_VOLUME
            + size_of::<&ChunkTarget>()
            + size_of::<&ChunkSnapshot>()
            + size_of::<&ContentChunk>()
            + size_of::<&CompiledContent>()
            + size_of::<&ChunkData>()
            + 2 * size_of::<ChunkContentId>()
            + size_of::<ChunkRevisionId>()
            + size_of::<space::ChunkKey>()
            + size_of::<GenerationId>()
            + size_of::<CommitPoint>()
            + size_of::<[ColumnVersion; 3]>()
            + size_of::<&crate::BrickChanges>();
        let content_validation_stage = size_of::<&CompiledContent>()
            + size_of::<&ChunkData>()
            + size_of::<ChunkIndex>()
            + size_of::<ContentRuleError>();
        fingerprint_stage.max(content_validation_stage)
    }

    fn clone_work_oracle() -> usize {
        size_of::<PreparedChunkResolve<'static>>()
    }

    fn baseline() -> ChunkSnapshot {
        let run = WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        };
        ChunkSnapshot::baseline(
            run,
            space::ChunkKey::new(space::SpaceId(1), [0; 3]).unwrap(),
            GenerationId::from_hash(blake3::hash(b"generator")),
            ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        )
    }

    fn detailed_target(base: &ChunkSnapshot) -> ChunkSnapshot {
        let sequence = CommitSeq::new(5);
        let data = ChunkData::from_fn(|index| {
            if index.split().0.linear() == 0 {
                VoxelSample {
                    natural: voxel::NaturalSample::new(
                        voxel::NaturalId(0),
                        if index.split().1.linear() % 2 == 0 {
                            144
                        } else {
                            255
                        },
                    )
                    .unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        });
        ChunkSnapshot::new(
            base.key(),
            base.generation(),
            ContentChunk::new(Arc::clone(base.data().content()), data).unwrap(),
            [
                ColumnVersion::from_commit(sequence),
                ColumnVersion::BASELINE,
                ColumnVersion::BASELINE,
            ],
            CommitPoint::new(base.changed_at().run(), sequence),
            crate::BrickChanges::BASELINE
                .advanced(sequence, [1, 0, 0])
                .unwrap(),
        )
        .unwrap()
    }

    fn assert_revision_rejected(update: &ChunkUpdate) {
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::RevisionMismatch)
        ));
    }

    // 可直接判定的损坏目标和补丁掩码不能被缺基底降格为修复请求。
    #[test]
    fn invalid_target_and_masks_are_rejected_before_missing_base() {
        let snapshot = baseline();
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();
        let valid = ChunkUpdate::full(snapshot.clone()).as_patch(base).unwrap();
        let mut update = valid.clone();
        update.target.columns[0] = ColumnVersion::from_commit(CommitSeq::new(1));
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::State(StateError::ColumnFromFuture))
        ));
        assert!(matches!(
            update.target().rebind_cached(&snapshot),
            Err(UpdateError::State(StateError::ColumnFromFuture))
        ));
        let mut update = valid.clone();
        update.target.bricks = crate::BrickChanges::uniform(CommitSeq::new(1));
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::State(StateError::BrickFromFuture))
        ));
        assert!(matches!(
            update.target().rebind_cached(&snapshot),
            Err(UpdateError::State(StateError::BrickFromFuture))
        ));
        let mut update = valid.clone();
        update.target.revision = ChunkRevisionId::from_hash(blake3::hash(b"wrong revision"));
        assert_revision_rejected(&update);
        assert!(matches!(
            update.target().rebind_cached(&snapshot),
            Err(UpdateError::RevisionMismatch)
        ));
        let mut update = valid.clone();
        let Storage::Patch { base, .. } = &mut update.storage else {
            unreachable!()
        };
        base.observed = CommitPoint::baseline(WorldRun {
            epoch: RunEpoch::FIRST.next().unwrap(),
            ..base.observed.run()
        });
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::State(StateError::RunMismatch))
        ));
        let mut update = valid;
        let Storage::Patch { payload, .. } = &mut update.storage else {
            unreachable!()
        };
        *payload = ChunkPatch::from_chunk(snapshot.data().data(), [1, 0, 0]);
        assert!(matches!(
            update.resolve(None),
            Err(UpdateError::MasksMismatch)
        ));
    }

    // Full 与匹配基底的 Patch 都核对实际采样及目标摘要，不信任私有存储被篡改后的声明。
    #[test]
    fn full_and_patch_validate_payload_rules_content_and_revision() {
        let snapshot = baseline();
        let full = ChunkUpdate::full(snapshot.clone());
        let mut corrupted = full.clone();
        let invalid = ChunkData::uniform(VoxelSample {
            block: BlockId(99),
            ..VoxelSample::AIR
        });
        corrupted.storage = Storage::Full(invalid);
        assert!(matches!(
            corrupted.resolve(None),
            Err(UpdateError::InvalidContent {
                index,
                source: ContentRuleError::UnknownBlock(BlockId(99))
            }) if index == ChunkIndex::new(0).unwrap()
        ));
        let mut incorrect_content = full.clone();
        incorrect_content.target.content_id =
            ChunkContentId::from_hash(blake3::hash(b"incorrect content"));
        incorrect_content.target.revision = crate::fingerprint::chunk_revision_id(
            incorrect_content.target.key,
            incorrect_content.target.generation,
            incorrect_content.target.changed,
            incorrect_content.target.columns,
            &incorrect_content.target.bricks,
            incorrect_content.target.content_id,
        );
        assert!(matches!(
            incorrect_content.resolve(None),
            Err(UpdateError::ContentMismatch)
        ));
        let mut incorrect_revision = full;
        incorrect_revision.target.revision =
            ChunkRevisionId::from_hash(blake3::hash(b"incorrect revision"));
        assert_revision_rejected(&incorrect_revision);
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();
        let mut patch = ChunkUpdate::full(snapshot.clone()).as_patch(base).unwrap();
        patch.target.content_id = incorrect_content.target.content_id;
        patch.target.revision = incorrect_content.target.revision;
        assert!(matches!(
            patch.resolve(Some((&snapshot, base.observed))),
            Err(UpdateError::ChangeConflict)
        ));
        patch.target.changed = CommitPoint::new(base.observed.run(), CommitSeq::new(1));
        patch.target.revision = crate::fingerprint::chunk_revision_id(
            patch.target.key,
            patch.target.generation,
            patch.target.changed,
            patch.target.columns,
            &patch.target.bricks,
            patch.target.content_id,
        );
        assert!(matches!(
            patch.resolve(Some((&snapshot, base.observed))),
            Err(UpdateError::ContentMismatch)
        ));
    }

    // 匹配基底且掩码与历史合法的补丁，仍须拒绝选中载荷中的非法内容编号。
    #[test]
    fn matching_patch_rejects_invalid_content_in_selected_bricks() {
        let snapshot = baseline();
        let sequence = CommitSeq::new(1);
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();
        let mut patch = ChunkUpdate::full(snapshot.clone()).as_patch(base).unwrap();
        patch.target.changed = CommitPoint::new(base.observed.run(), sequence);
        patch.target.columns[1] = ColumnVersion::from_commit(sequence);
        patch.target.bricks = crate::BrickChanges::BASELINE
            .advanced(sequence, [0, 1, 0])
            .unwrap();
        patch.target.revision = crate::fingerprint::chunk_revision_id(
            patch.target.key,
            patch.target.generation,
            patch.target.changed,
            patch.target.columns,
            &patch.target.bricks,
            patch.target.content_id,
        );
        let Storage::Patch { payload, .. } = &mut patch.storage else {
            unreachable!()
        };
        *payload = ChunkPatch::from_chunk(
            &ChunkData::uniform(VoxelSample {
                block: BlockId(99),
                ..VoxelSample::AIR
            }),
            [0, 1, 0],
        );
        assert!(matches!(
            patch.resolve(Some((&snapshot, base.observed))),
            Err(UpdateError::InvalidContent { index, source: ContentRuleError::UnknownBlock(BlockId(99)) })
                if index == ChunkIndex::new(0).unwrap()
        ));
    }

    // 同一目标摘要不是载荷相等证明，Full 与 Patch 的 Eq 都检查真实逻辑载荷。
    #[test]
    fn equality_compares_payload_even_when_the_target_descriptor_is_equal() {
        let snapshot = baseline();
        let full = ChunkUpdate::full(snapshot.clone());
        let mut different = full.clone();
        different.storage = Storage::Full(ChunkData::uniform(VoxelSample {
            block: BlockId(99),
            ..VoxelSample::AIR
        }));
        assert!(full.same_target(&different));
        assert_ne!(full, different);
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();
        let mut left = full.as_patch(base).unwrap();
        let Storage::Patch { payload, .. } = &mut left.storage else {
            unreachable!()
        };
        *payload = ChunkPatch::from_chunk(snapshot.data().data(), [1, 0, 0]);
        let mut right = left.clone();
        let Storage::Patch { payload, .. } = &mut right.storage else {
            unreachable!()
        };
        *payload = ChunkPatch::from_chunk(
            &ChunkData::uniform(VoxelSample {
                natural: voxel::NaturalSample::new(voxel::NaturalId(0), 144).unwrap(),
                ..VoxelSample::AIR
            }),
            [1, 0, 0],
        );
        assert!(left.same_target(&right));
        assert_ne!(left, right);
        assert!(matches!(
            ChunkUpdate::full(snapshot).resolve(None).unwrap(),
            UpdateResolution::Ready(_)
        ));
    }

    // Plan 在实际内容指纹入口扫描一次，Full 与 Patch 材化及费用报价不重算内容身份。
    #[test]
    fn plan_reuses_single_content_fingerprint_through_full_and_patch_materialization() {
        let snapshot = baseline();
        let expected_content = snapshot.content_id();
        let expected_revision = snapshot.revision_id();
        let base = ChunkBase::new(&snapshot, snapshot.changed_at()).unwrap();

        crate::fingerprint::reset_content_fingerprint_calls();
        let plan = ChunkUpdate::plan(&snapshot);
        assert!(std::ptr::eq(plan.snapshot(), &raw const snapshot));
        assert_eq!(plan.content_id(), expected_content);
        assert_eq!(plan.revision(), expected_revision);
        let full = plan.into_full();
        assert_eq!(full.content_id(), expected_content);
        assert_eq!(full.revision(), expected_revision);
        let patch = full.as_patch(base).unwrap();
        assert_eq!(patch.content_id(), expected_content);
        assert_eq!(patch.revision(), expected_revision);
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 1);

        crate::fingerprint::reset_content_fingerprint_calls();
        let full = ChunkUpdate::full(snapshot.clone());
        assert_eq!(full.content_id(), expected_content);
        assert_eq!(full.revision(), expected_revision);
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 1);

        crate::fingerprint::reset_content_fingerprint_calls();
        let _full = ChunkUpdate::full_memory_usage(&snapshot);
        let _patch = ChunkUpdate::patch_memory_usage(&snapshot, base).unwrap();
        let _target = ChunkTarget::snapshot_memory_usage(&snapshot);
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 0);
    }

    fn resolve_fixture() -> (
        ChunkSnapshot,
        ChunkSnapshot,
        ChunkUpdate,
        ChunkUpdate,
        ChunkSnapshot,
    ) {
        let base = baseline();
        let target = detailed_target(&base);
        let full = ChunkUpdate::full(target.clone());
        let patch = full
            .as_patch(ChunkBase::new(&base, base.changed_at()).unwrap())
            .unwrap();
        let cached = ChunkSnapshot::baseline(
            WorldRun {
                epoch: base.changed_at().run().epoch.next().unwrap(),
                ..base.changed_at().run()
            },
            target.key(),
            GenerationId::from_hash(blake3::hash(b"other generator")),
            ContentChunk::new(
                Arc::clone(target.data().content()),
                target.data().data().clone(),
            )
            .unwrap(),
        );
        (base, target, full, patch, cached)
    }

    fn assert_full_rebuild_budget(target: &ChunkSnapshot, full: &ChunkUpdate) {
        crate::fingerprint::reset_content_fingerprint_calls();
        let plan = full.plan_resolve(None).unwrap().unwrap();
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 0);
        let layout = plan.layout_peak_bytes();
        assert!(matches!(
            full.plan_resolve(None)
                .unwrap()
                .unwrap()
                .prepare(layout.saturating_sub(1)),
            Err(UpdateError::Rebuild(
                voxel::PatchApplyError::CapacityExceeded { .. }
            ))
        ));
        let prepared = plan.prepare(layout).unwrap();
        let usage = prepared.memory_usage();
        let peak = prepared.peak_bytes();
        let validation = validation_work_oracle();
        let transient = clone_work_oracle().max(validation);
        assert!(
            validation > layout,
            "hash validation work should dominate small layout"
        );
        let expected_peak = usage.total_bytes() + transient;
        assert_eq!(peak, expected_peak.max(layout));
        assert_eq!(usage, target.memory_usage());
        PREPARED_CLONE_CALLS.with(|calls| calls.set(0));
        assert!(matches!(
            full.plan_resolve(None)
                .unwrap()
                .unwrap()
                .prepare(usize::MAX)
                .unwrap()
                .finish(peak.saturating_sub(1)),
            Err(UpdateError::Rebuild(
                voxel::PatchApplyError::CapacityExceeded { .. }
            ))
        ));
        PREPARED_CLONE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
        let result = full
            .plan_resolve(None)
            .unwrap()
            .unwrap()
            .prepare(peak)
            .unwrap()
            .finish(peak)
            .unwrap();
        PREPARED_CLONE_CALLS.with(|calls| assert_eq!(calls.get(), 1));
        assert_eq!(result.memory_usage(), usage);
        assert_eq!(result.payload_bytes(), target.payload_bytes());
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 1);
    }

    fn assert_patch_rebuild_budget(
        base: &ChunkSnapshot,
        target: &ChunkSnapshot,
        patch: &ChunkUpdate,
    ) {
        crate::fingerprint::reset_content_fingerprint_calls();
        let observed = base.changed_at();
        let plan = patch.plan_resolve(Some((base, observed))).unwrap().unwrap();
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 1);
        let layout = plan.layout_peak_bytes();
        assert!(matches!(
            patch
                .plan_resolve(Some((base, observed)))
                .unwrap()
                .unwrap()
                .prepare(layout.saturating_sub(1)),
            Err(UpdateError::Rebuild(
                voxel::PatchApplyError::CapacityExceeded { .. }
            ))
        ));
        let nested = match &patch.storage {
            Storage::Patch { payload, .. } => payload
                .plan_apply(base.data().data())
                .unwrap()
                .prepare(usize::MAX)
                .unwrap(),
            Storage::Full(_) => unreachable!(),
        };
        let nested_extra = nested
            .peak_bytes()
            .checked_sub(nested.memory_usage().total_bytes())
            .unwrap();
        let nested_work = nested_finish_work_oracle();
        drop(nested);
        let prepared = plan.prepare(layout).unwrap();
        let usage = prepared.memory_usage();
        let peak = prepared.peak_bytes();
        let nested_transient = nested_extra + nested_work;
        let column_validation = column_validation_work_oracle();
        let validation = validation_work_oracle();
        let expected_peak =
            usage.total_bytes() + nested_transient.max(column_validation).max(validation);
        assert_eq!(peak, expected_peak.max(layout));
        assert!(
            layout >= nested_transient,
            "domain layout should cover nested transient state"
        );
        PATCH_FINISH_CALLS.with(|calls| calls.set(0));
        assert!(matches!(
            patch
                .plan_resolve(Some((base, observed)))
                .unwrap()
                .unwrap()
                .prepare(usize::MAX)
                .unwrap()
                .finish(peak.saturating_sub(1)),
            Err(UpdateError::Rebuild(
                voxel::PatchApplyError::CapacityExceeded { .. }
            ))
        ));
        PATCH_FINISH_CALLS.with(|calls| assert_eq!(calls.get(), 0));
        let result = patch
            .plan_resolve(Some((base, observed)))
            .unwrap()
            .unwrap()
            .prepare(peak)
            .unwrap()
            .finish(peak)
            .unwrap();
        PATCH_FINISH_CALLS.with(|calls| assert_eq!(calls.get(), 1));
        assert_eq!(result.memory_usage(), usage);
        assert_eq!(
            result.payload_bytes(),
            size_of::<ChunkData>() + usage.heap_bytes,
        );
        assert_eq!(
            result.data().data().differing_bricks(target.data().data()),
            [0; 3],
        );
    }

    fn assert_cached_rebuild_budget(
        target: &ChunkSnapshot,
        full: &ChunkUpdate,
        cached: &ChunkSnapshot,
    ) {
        assert_ne!(cached.brick_changes(), target.brick_changes());
        assert_ne!(cached.changed_at().run(), target.changed_at().run());
        let plan = full.target().plan_rebind_cached(cached).unwrap();
        let layout = plan.layout_peak_bytes();
        assert!(matches!(
            full.target()
                .plan_rebind_cached(cached)
                .unwrap()
                .prepare(layout.saturating_sub(1)),
            Err(UpdateError::Rebuild(
                voxel::PatchApplyError::CapacityExceeded { .. }
            ))
        ));
        let prepared = plan.prepare(layout).unwrap();
        let usage = prepared.memory_usage();
        assert_eq!(usage, target.memory_usage());
        let peak = prepared.peak_bytes();
        assert_eq!(
            peak,
            (usage.total_bytes() + clone_work_oracle().max(validation_work_oracle())).max(layout)
        );
        PREPARED_CLONE_CALLS.with(|calls| calls.set(0));
        assert!(matches!(
            full.target()
                .plan_rebind_cached(cached)
                .unwrap()
                .prepare(layout)
                .unwrap()
                .finish(peak.saturating_sub(1)),
            Err(UpdateError::Rebuild(
                voxel::PatchApplyError::CapacityExceeded { .. }
            ))
        ));
        PREPARED_CLONE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
        let result = full
            .target()
            .plan_rebind_cached(cached)
            .unwrap()
            .prepare(peak)
            .unwrap()
            .finish(peak)
            .unwrap();
        PREPARED_CLONE_CALLS.with(|calls| assert_eq!(calls.get(), 1));
        assert_eq!(result.memory_usage(), usage);
        assert_eq!(result.payload_bytes(), target.payload_bytes());
        assert_eq!(result.brick_changes(), target.brick_changes());
        assert_eq!(result.revision_id(), target.revision_id());
    }

    // Full、Patch 与跨运行 Cached 计划以同一 Snapshot owner 公式精确报价并受两阶段许可约束。
    #[test]
    fn resolve_plans_quote_full_patch_and_cached_snapshots_before_finish() {
        let (base, target, full, patch, cached) = resolve_fixture();
        assert_full_rebuild_budget(&target, &full);
        assert_patch_rebuild_budget(&base, &target, &patch);
        assert_cached_rebuild_budget(&target, &full, &cached);
        assert!(patch.plan_resolve(None).unwrap().is_none());
    }

    // 多列全目录重建时 voxel 布局先验占主导，外层引用与完成态不重复搬入 O/T。
    #[test]
    fn patch_apply_layout_floor_is_preserved_as_domain_peak_component() {
        let base = baseline();
        let target = detailed_target(&base);
        let full = ChunkUpdate::full(target.clone());
        let patch = full
            .as_patch(ChunkBase::new(&base, base.changed_at()).unwrap())
            .unwrap();
        let Storage::Patch { payload, .. } = &patch.storage else {
            unreachable!()
        };
        let voxel_plan = payload.plan_apply(base.data().data()).unwrap();
        let voxel_layout = voxel_plan.layout_peak_bytes();
        let voxel_prepared = voxel_plan.prepare(usize::MAX).unwrap();
        assert_eq!(voxel_prepared.peak_bytes(), voxel_layout);
        let voxel_extra = voxel_prepared
            .peak_bytes()
            .checked_sub(voxel_prepared.memory_usage().total_bytes())
            .unwrap();
        assert!(voxel_layout > voxel_extra + nested_finish_work_oracle());
        drop(voxel_prepared);

        let plan = patch
            .plan_resolve(Some((&base, base.changed_at())))
            .unwrap()
            .unwrap();
        assert!(plan.layout_peak_bytes() >= voxel_layout);
        let domain_layout = plan.layout_peak_bytes();
        let prepared = plan.prepare(domain_layout).unwrap();
        let usage = prepared.memory_usage();
        let expected = usage.total_bytes()
            + (voxel_extra + nested_finish_work_oracle())
                .max(column_validation_work_oracle())
                .max(validation_work_oracle());
        let peak = prepared.peak_bytes();
        assert_eq!(peak, expected.max(domain_layout));
        let output = prepared.finish(peak).unwrap();
        assert_eq!(output.memory_usage(), usage);
        assert_eq!(
            output.data().data().differing_bricks(target.data().data()),
            [0; 3],
        );
    }

    // Uniform Full/Cached 的 payload/history heap 为零时，哈希工作区与仍存活身份临时值主导峰值。
    #[test]
    fn uniform_full_and_cached_hash_workspace_dominates_peak_quote() {
        let snapshot = baseline();
        assert_eq!(snapshot.data().data().memory_usage().heap_bytes, 0);
        assert_eq!(snapshot.brick_changes().memory_usage().heap_bytes, 0);
        let full = ChunkUpdate::full(snapshot.clone());
        let validation = validation_work_oracle();

        let plan = full.plan_resolve(None).unwrap().unwrap();
        let layout = plan.layout_peak_bytes();
        let prepared = plan.prepare(layout).unwrap();
        let usage = prepared.memory_usage();
        assert_eq!(usage, snapshot.memory_usage());
        let peak = prepared.peak_bytes();
        assert_eq!(peak, usage.total_bytes() + validation);
        assert!(peak > layout);
        assert!(matches!(
            full.plan_resolve(None)
                .unwrap()
                .unwrap()
                .prepare(layout)
                .unwrap()
                .finish(peak.saturating_sub(1)),
            Err(UpdateError::Rebuild(
                voxel::PatchApplyError::CapacityExceeded { .. }
            ))
        ));
        let resolved = full
            .plan_resolve(None)
            .unwrap()
            .unwrap()
            .prepare(peak)
            .unwrap()
            .finish(peak)
            .unwrap();
        assert_eq!(resolved.memory_usage(), usage);

        let cached_plan = full.target().plan_rebind_cached(&snapshot).unwrap();
        let cached_layout = cached_plan.layout_peak_bytes();
        let cached_prepared = cached_plan.prepare(cached_layout).unwrap();
        let cached_usage = cached_prepared.memory_usage();
        let cached_peak = cached_prepared.peak_bytes();
        assert_eq!(cached_usage, usage);
        assert_eq!(cached_peak, cached_usage.total_bytes() + validation);
        assert!(cached_peak > cached_layout);
        assert!(matches!(
            full.target()
                .plan_rebind_cached(&snapshot)
                .unwrap()
                .prepare(cached_layout)
                .unwrap()
                .finish(cached_peak.saturating_sub(1)),
            Err(UpdateError::Rebuild(
                voxel::PatchApplyError::CapacityExceeded { .. }
            ))
        ));
        let rebound = full
            .target()
            .plan_rebind_cached(&snapshot)
            .unwrap()
            .prepare(cached_peak)
            .unwrap()
            .finish(cached_peak)
            .unwrap();
        assert_eq!(rebound.memory_usage(), usage);
    }

    // planning_extra 与实际哈希工作区使用同一权威常量，覆盖每个计划前的指纹峰值。
    #[test]
    fn planning_extra_tracks_authoritative_fingerprint_work_buffers() {
        assert_eq!(
            ChunkUpdate::planning_extra_bytes(),
            std::mem::size_of::<blake3::Hasher>() + 3 * voxel::BRICK_VOLUME,
        );
        assert_eq!(
            ChunkUpdate::planning_extra_bytes(),
            crate::fingerprint::validation_work_bytes(),
        );
    }

    // Snapshot 费用只计一次内联布局，保留 payload_bytes 的既有载荷口径。
    #[test]
    fn snapshot_memory_usage_counts_nested_inline_once_and_preserves_payload_bytes() {
        let snapshot = detailed_target(&baseline());
        assert_eq!(
            snapshot.memory_usage().inline_bytes,
            std::mem::size_of::<ChunkSnapshot>(),
        );
        assert_eq!(
            snapshot.memory_usage().heap_bytes,
            snapshot.data().data().memory_usage().heap_bytes
                + snapshot.brick_changes().memory_usage().heap_bytes,
        );
        assert_eq!(
            snapshot.payload_bytes(),
            snapshot.data().data().memory_usage().total_bytes()
                + snapshot.brick_changes().memory_usage().heap_bytes,
        );
    }
}
