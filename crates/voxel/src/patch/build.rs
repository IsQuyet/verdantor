use std::{mem::size_of, sync::Arc};

use crate::{
    BRICKS_PER_CHUNK, BlockId, BrickPosition, ChunkData, LiquidId, MemoryUsage, NaturalBrick,
    PaletteBrick, PatchApplyError,
    chunk::Chunk,
    column::{Brick, Column, Slot},
};

use super::{
    PatchApplyPlan,
    plan::{ApplyOutput, ColumnApplyPlan, ColumnSource, SlotSource, add, check_budget, multiply},
};

/// 已准备最终轻目录、尚未克隆重 Brick 的一次性应用候选。
///
/// [`Self::memory_usage`] 报价最终输出的完整逻辑留存，包含继续共享的列和 Brick。
/// [`Self::peak_bytes`] 给出本次构造所需的总许可；输入 owner 的既有费用另计。
/// 丢弃本对象会释放本次准备的全部目录，输入保持不变。
#[derive(Debug)]
pub struct PreparedPatchApply<'a> {
    plan: PatchApplyPlan<'a>,
    pub(super) columns: PreparedColumns,
    memory_usage: MemoryUsage,
    peak_bytes: usize,
}

#[derive(Debug, Default)]
pub(super) struct PreparedColumns {
    pub(super) natural: Option<Column<NaturalBrick>>,
    pub(super) block: Option<Column<PaletteBrick<BlockId>>>,
    pub(super) liquid: Option<Column<PaletteBrick<LiquidId>>>,
}

impl<'a> PatchApplyPlan<'a> {
    /// 核准布局先验上界后，只分配轻目录；重 Brick 留到 finish 核准后克隆。
    ///
    /// 改变列通过固定数组安全初始化，紧缩后的 Vec 直接用作最终目录。
    /// 本阶段的 `max_bytes` 至少为 [`Self::layout_peak_bytes`]；完成阶段再按
    /// 准备对象的实际 capacity 报价升级许可。
    ///
    /// # Errors
    ///
    /// 许可不足时在目录分配前返回容量错误，费用算术溢出时返回算术错误。
    pub fn prepare(self, max_bytes: usize) -> Result<PreparedPatchApply<'a>, PatchApplyError> {
        check_budget(self.layout_peak, max_bytes)?;
        let columns = if matches!(self.output, ApplyOutput::Mixed) {
            PreparedColumns {
                natural: self.natural.prepare_column(),
                block: self.block.prepare_column(),
                liquid: self.liquid.prepare_column(),
            }
        } else {
            PreparedColumns::default()
        };
        let (memory_usage, peak_bytes) = quote(&self, &columns)?;
        Ok(PreparedPatchApply {
            plan: self,
            columns,
            memory_usage,
            peak_bytes,
        })
    }
}

impl PreparedPatchApply<'_> {
    /// 最终 `ChunkData` 的完整内联和可达留存，与产物 `memory_usage` 相同。
    ///
    /// 未改共享对象按输出 owner 全额计算；新目录按实际 capacity 计算，
    /// 新 Brick 按其 clone 后编码计算。目录和 Brick 堆费用各计一次。
    #[must_use]
    pub const fn memory_usage(&self) -> MemoryUsage {
        self.memory_usage
    }

    /// 全过程许可 `max(P_layout, O + T_build)`，其中 O 为最终完整留存。
    ///
    /// `T_build` 只含 O 之外同时存活的准备状态和内联构造局部值；最终目录、
    /// Brick 与编码堆内存均已进入 O。输入 base/patch 的独立 owner 另计。
    #[must_use]
    pub const fn peak_bytes(&self) -> usize {
        self.peak_bytes
    }

    /// 按真实目录 capacity 重核许可，再一次性填充最终目录并返回快照。
    ///
    /// 许可检查发生于任何重 Brick clone 之前。失败会消费并释放本候选；
    /// 成功沿用已准备目录，无插入、删除或扩容。基底与补丁始终保持不变。
    ///
    /// # Errors
    ///
    /// 许可不足返回容量错误，受检费用算术溢出返回算术错误。
    pub fn finish(self, max_bytes: usize) -> Result<ChunkData, PatchApplyError> {
        let (_, peak_bytes) = quote(&self.plan, &self.columns)?;
        check_budget(peak_bytes, max_bytes)?;
        let Self { plan, columns, .. } = self;
        Ok(match plan.output {
            ApplyOutput::Base => plan.base.clone(),
            ApplyOutput::Uniform(value) => ChunkData::uniform(value),
            ApplyOutput::Mixed => ChunkData::from_chunk(Chunk {
                natural: plan.natural.finish_column(columns.natural),
                block: plan.block.finish_column(columns.block),
                liquid: plan.liquid.finish_column(columns.liquid),
            }),
        })
    }
}

impl<B: Brick> ColumnApplyPlan<'_, B> {
    fn prepare_column(&self) -> Option<Column<B>> {
        if self.changed == 0 {
            return match self.source {
                ColumnSource::Borrowed(_) => None,
                ColumnSource::Uniform(value) => Some(Column::uniform(value)),
            };
        }
        #[cfg(test)]
        DIRECTORIES_PREPARED.with(|count| count.set(count.get() + 1));
        let default = self.source.default_value();
        let fixed: Box<[Slot<B>; BRICKS_PER_CHUNK]> =
            Box::new(std::array::from_fn(|_| Slot::Uniform(default)));
        let slice: Box<[Slot<B>]> = fixed;
        let mut slots = slice.into_vec();
        slots.truncate(self.present.count_ones() as usize);
        // 标准库保证 boxed slice 转回 Vec 后 capacity 等于长度。
        // 紧缩可能同时持有旧分配和新分配，先验界为此另计一份固定槽。
        let slots = slots.into_boxed_slice().into_vec();
        Some(Column {
            default,
            present: self.present,
            slots: Arc::new(slots),
        })
    }

    fn output_heap_bytes(&self, ready: Option<&Column<B>>) -> Result<usize, PatchApplyError> {
        let capacity = if let Some(column) = ready {
            column.slots.capacity()
        } else if let ColumnSource::Borrowed(column) = self.source {
            column.slots.capacity()
        } else {
            unreachable!("Mixed 输出为均匀源的每一列准备目录包装");
        };
        add(
            add(
                Column::<B>::DIRECTORY_OWNER_BYTES,
                multiply(capacity, size_of::<Slot<B>>())?,
            )?,
            self.brick_heap_bytes,
        )
    }

    fn finish_column(self, ready: Option<Column<B>>) -> Column<B> {
        let Some(mut column) = ready else {
            let ColumnSource::Borrowed(source) = self.source else {
                unreachable!("均匀源的目录已经准备");
            };
            return source.clone();
        };
        if self.changed == 0 {
            return column;
        }
        let Some(slots) = Arc::get_mut(&mut column.slots) else {
            unreachable!("准备目录只由当前候选持有");
        };
        let positions =
            BrickPosition::all().filter(|position| self.present & (1 << position.linear()) != 0);
        for (slot, position) in slots.iter_mut().zip(positions) {
            *slot = match self.slot_source(position) {
                SlotSource::Retained(slot) => slot.clone(),
                SlotSource::Replacement(brick) => {
                    if let Some(value) = brick.uniform_value() {
                        Slot::Uniform(value)
                    } else {
                        #[cfg(test)]
                        HEAVY_CLONES.with(|count| count.set(count.get() + 1));
                        Slot::Shared(Arc::new(brick.clone()))
                    }
                }
            };
        }
        column
    }
}

fn quote(
    plan: &PatchApplyPlan<'_>,
    columns: &PreparedColumns,
) -> Result<(MemoryUsage, usize), PatchApplyError> {
    let heap_bytes = match plan.output {
        ApplyOutput::Base => plan.base.memory_usage().heap_bytes,
        ApplyOutput::Uniform(_) => 0,
        ApplyOutput::Mixed => {
            let mut bytes = ChunkData::MIXED_OWNER_BYTES;
            for column_bytes in [
                plan.natural.output_heap_bytes(columns.natural.as_ref())?,
                plan.block.output_heap_bytes(columns.block.as_ref())?,
                plan.liquid.output_heap_bytes(columns.liquid.as_ref())?,
            ] {
                bytes = add(bytes, column_bytes)?;
            }
            bytes
        }
    };
    let memory_usage = MemoryUsage {
        inline_bytes: size_of::<ChunkData>(),
        heap_bytes,
    };
    let total_bytes = add(memory_usage.inline_bytes, heap_bytes)?;
    let mut scratch = size_of::<PreparedPatchApply<'_>>();
    if matches!(plan.output, ApplyOutput::Mixed) {
        // 最终 Arc、目录与编码属于 O。额外的栈上值取组装列与冻结混合 owner 两阶段的峰值。
        let column_scratch = column_build_scratch::<NaturalBrick>()
            .max(column_build_scratch::<PaletteBrick<BlockId>>())
            .max(column_build_scratch::<PaletteBrick<LiquidId>>());
        let build_scratch = add(size_of::<Chunk>(), column_scratch)?;
        scratch = add(
            scratch,
            build_scratch.max(ChunkData::MIXED_FREEZE_TEMP_BYTES),
        )?;
    }
    Ok((
        memory_usage,
        plan.layout_peak.max(add(total_bytes, scratch)?),
    ))
}

const fn column_build_scratch<B: Brick>() -> usize {
    size_of::<B>() + size_of::<Slot<B>>() + size_of::<Column<B>>() + size_of::<Vec<Slot<B>>>()
}

#[cfg(test)]
thread_local! {
    pub(super) static HEAVY_CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static DIRECTORIES_PREPARED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
