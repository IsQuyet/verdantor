use content::{CompiledContent, ContentChunk, VerifiedChunkPayload};
use space::ChunkKey;
use voxel::{
    BrickPosition, ChunkData, ColumnKind, MemoryUsage, PatchApplyPlan, PreparedPatchApply,
};

use super::target::ChunkTarget;
use crate::{
    BrickChanges, ChunkContentId, ChunkRevisionId, ChunkSnapshot, ColumnVersion, CommitPoint,
    GenerationId, UpdateError,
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

#[derive(Debug)]
pub(super) enum ResolveInput<'a> {
    Full {
        data: &'a VerifiedChunkPayload,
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
    input: PreparedInput<'a>,
    memory_usage: MemoryUsage,
    peak_bytes: usize,
    domain_layout_peak: usize,
    #[cfg(test)]
    _drop_probe: PreparedResolveDropProbe,
}

#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "Patch 的准备态沿用有界内联工作区，每块重建无需额外堆分配"
)]
enum PreparedInput<'a> {
    Full(&'a VerifiedChunkPayload),
    Patch {
        base: &'a ChunkSnapshot,
        apply: PreparedPatchApply<'a>,
    },
    Cached(&'a ChunkData),
}

enum RebuildData {
    Full(VerifiedChunkPayload),
    Raw(ChunkData),
}

/// 区域更新完成验证后的解析结果，不修改调用方已有快照。
#[derive(Debug, Clone)]
pub enum UpdateResolution {
    /// 完整逻辑载荷、来源与身份均已验证，可以交给上层原子安装。
    Ready(ChunkSnapshot),
    /// 缺少精确匹配的真实基底，应请求同一目标的完整载荷。
    MissingBase,
}

impl<'a> ChunkResolvePlan<'a> {
    pub(super) fn new(
        target: &'a ChunkTarget,
        input: ResolveInput<'a>,
    ) -> Result<Self, UpdateError> {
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
        let input = match self.input {
            ResolveInput::Full { data } => PreparedInput::Full(data),
            ResolveInput::Cached { data } => PreparedInput::Cached(data),
            ResolveInput::Patch { base, apply } => PreparedInput::Patch {
                base,
                apply: apply.prepare(max_bytes)?,
            },
        };
        let (memory_usage, peak_bytes) = quote_resolution(self.target, &input)?;
        // 接收方在解析前已按共同的规划额度预检；完整报价须覆盖这一入口门槛。
        let peak_bytes = peak_bytes
            .max(self.domain_layout_peak)
            .max(crate::fingerprint::planning_extra_bytes());
        Ok(PreparedChunkResolve {
            target: self.target,
            input,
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
    /// 目标引用和身份临时值。Full 已携带同一快照的受检内容，按克隆期间的 Prepared
    /// 布局报价。最终为 `max(P_planning, P_layout, Os + max(各阶段 transient))`，其中
    /// `P_planning` 是解析前的公共额度下界，`Os` 是最终 Snapshot owner 的完整费用。
    /// 输入 owners 另由调用方计费。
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
    /// Full 复用同一不可变快照携带的受检内容。Patch 和 Cached 对实际重建结果
    /// 校验内容规则、完整内容指纹和版本身份；重 Brick 克隆和输出构造前核验许可。
    ///
    /// # Errors
    ///
    /// 许可不足、费用溢出、来源/列/内容/版本不符时返回对应错误。
    pub fn finish(self, max_bytes: usize) -> Result<ChunkSnapshot, UpdateError> {
        check_rebuild_budget(self.peak_bytes, max_bytes)?;
        #[cfg(test)]
        let active_before = PREPARED_RESOLVE_ACTIVE.with(std::cell::Cell::get);
        let (target, data) = {
            #[cfg(feature = "profiling-detailed")]
            let _span = tracing::info_span!(target: "verdantor::profiling", "world_state.update.materialize").entered();
            self.into_rebuild_parts(max_bytes)?
        };
        #[cfg(test)]
        assert_prepared_wrapper_dropped(active_before);
        match data {
            RebuildData::Full(payload) => target.rebuild_full(payload),
            RebuildData::Raw(data) => target.rebuild(data),
        }
    }
}

impl<'a> PreparedChunkResolve<'a> {
    fn into_rebuild_parts(
        self,
        max_bytes: usize,
    ) -> Result<(&'a ChunkTarget, RebuildData), UpdateError> {
        let Self { target, input, .. } = self;
        let data = match input {
            PreparedInput::Full(data) => {
                #[cfg(test)]
                PREPARED_CLONE_CALLS.with(|calls| calls.set(calls.get() + 1));
                RebuildData::Full(data.clone())
            }
            PreparedInput::Cached(data) => {
                #[cfg(test)]
                PREPARED_CLONE_CALLS.with(|calls| calls.set(calls.get() + 1));
                RebuildData::Raw(data.clone())
            }
            PreparedInput::Patch { base, apply } => {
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
                RebuildData::Raw(data)
            }
        };
        Ok((target, data))
    }
}

fn quote_resolution(
    target: &ChunkTarget,
    input: &PreparedInput<'_>,
) -> Result<(MemoryUsage, usize), UpdateError> {
    let clone_work = size_of::<PreparedChunkResolve<'_>>();
    let (data_heap, transient) = match input {
        PreparedInput::Full(data) => (data.data().memory_usage().heap_bytes, clone_work),
        PreparedInput::Cached(data) => (
            data.memory_usage().heap_bytes,
            clone_work.max(validation_work_bytes()?),
        ),
        PreparedInput::Patch { apply, .. } => {
            let usage = apply.memory_usage();
            let voxel_extra = apply
                .peak_bytes()
                .checked_sub(usage.total_bytes())
                .ok_or_else(arithmetic_overflow)?;
            let wrapper = prepared_wrapper_residual_bytes()?;
            let nested_finish = checked_sum([voxel_extra, wrapper, nested_binding_bytes()?])?;
            let column_validation = checked_add(wrapper, column_validation_work_bytes()?)?;
            (
                usage.heap_bytes,
                nested_finish
                    .max(column_validation)
                    .max(validation_work_bytes()?),
            )
        }
    };
    let history_heap = target.bricks.memory_usage().heap_bytes;
    let memory_usage = MemoryUsage {
        inline_bytes: size_of::<ChunkSnapshot>(),
        heap_bytes: checked_add(data_heap, history_heap)?,
    };
    let peak = checked_sum([
        memory_usage.inline_bytes,
        memory_usage.heap_bytes,
        transient,
    ])?;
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

#[cfg(test)]
mod tests {
    use std::{mem::size_of, sync::Arc};

    use content::{CompiledContent, ContentChunk, ContentRuleError, compile};
    use voxel::{ChunkData, ChunkIndex, ColumnKind, PreparedPatchApply, VoxelSample};

    use super::{
        super::chunk_update::{ChunkUpdate, Storage},
        super::target::{ChunkBase, ChunkTarget},
        PATCH_FINISH_CALLS, PREPARED_CLONE_CALLS, PreparedChunkResolve,
    };
    use crate::{
        ChunkContentId, ChunkRevisionId, ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq,
        GenerationId, RunEpoch, UpdateError, WorldId, WorldRun,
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
        let expected_peak = usage.total_bytes() + clone_work_oracle();
        assert_eq!(
            peak,
            expected_peak
                .max(layout)
                .max(ChunkUpdate::planning_extra_bytes())
        );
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
        assert_eq!(
            result.data().data().differing_bricks(target.data().data()),
            [0; 3]
        );
        assert_eq!(crate::fingerprint::content_fingerprint_calls(), 0);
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
        let nested = match patch.storage() {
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
        let Storage::Patch { payload, .. } = patch.storage() else {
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

    // 均匀 Full 复用已绑定内容；Cached 仍需为实际载荷的哈希和规则校验报价。
    #[test]
    fn uniform_full_excludes_hash_workspace_while_cached_keeps_it() {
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
        assert_eq!(
            peak,
            (usage.total_bytes() + clone_work_oracle())
                .max(layout)
                .max(ChunkUpdate::planning_extra_bytes())
        );
        assert!(peak < usage.total_bytes() + validation);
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
}
