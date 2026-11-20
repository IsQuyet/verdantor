use std::mem::size_of;

use crate::{
    BRICKS_PER_CHUNK, BlockId, BrickIndex, BrickPosition, BrickView, ChunkData, LiquidId,
    NaturalBrick, PaletteBrick, PatchApplyError, VoxelSample,
    chunk::Payload,
    column::{Brick, Column, Slot},
};

use super::{ChunkPatch, PreparedPatchApply, payload::SelectedBricks};

/// 借用补丁和真实基底的无分配应用计划。
///
/// 保存实际值比较后的净变化、最终目录范围与载荷费用。借用期间输入保持不变，
/// 下一步由 [`Self::prepare`] 在许可范围内准备轻目录，再取得最终留存和峰值报价。
#[derive(Debug)]
pub struct PatchApplyPlan<'a> {
    pub(super) base: &'a ChunkData,
    pub(super) natural: ColumnApplyPlan<'a, NaturalBrick>,
    pub(super) block: ColumnApplyPlan<'a, PaletteBrick<BlockId>>,
    pub(super) liquid: ColumnApplyPlan<'a, PaletteBrick<LiquidId>>,
    pub(super) output: ApplyOutput,
    pub(super) layout_peak: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ApplyOutput {
    Base,
    Uniform(VoxelSample),
    Mixed,
}

impl ChunkPatch {
    /// 无分配分析实际替换结果，保留原默认值、同值槽位和未改变的共享存储。
    ///
    /// 仅当前编码的均匀证明等于原默认值时删除槽位；分析不会整理死调色板。
    /// 基底与补丁由调用方持有，其费用在本次构造许可之外独立承担。
    ///
    /// # Examples
    ///
    /// ```
    /// use voxel::{BlockId, ChunkData, ChunkPatch, VoxelSample};
    ///
    /// let base = ChunkData::uniform(VoxelSample::AIR);
    /// let source = ChunkData::uniform(VoxelSample {
    ///     block: BlockId(7),
    ///     ..VoxelSample::AIR
    /// });
    /// let patch = ChunkPatch::from_chunk(&source, [0, 1, 0]);
    /// let plan = patch.plan_apply(&base)?;
    /// let layout_bytes = plan.layout_peak_bytes();
    /// let prepared = plan.prepare(layout_bytes)?;
    /// let output_bytes = prepared.memory_usage().total_bytes();
    /// let peak_bytes = prepared.peak_bytes();
    /// let output = prepared.finish(peak_bytes)?;
    /// assert_eq!(output.memory_usage().total_bytes(), output_bytes);
    /// # Ok::<(), voxel::PatchApplyError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// 费用的受检加法或乘法溢出时返回 [`PatchApplyError::ArithmeticOverflow`]。
    pub fn plan_apply<'a>(
        &'a self,
        base: &'a ChunkData,
    ) -> Result<PatchApplyPlan<'a>, PatchApplyError> {
        let (natural, block, liquid) = match &base.payload {
            Payload::Uniform(value) => (
                ColumnSource::Uniform(value.natural),
                ColumnSource::Uniform(value.block),
                ColumnSource::Uniform(value.liquid),
            ),
            Payload::Mixed(chunk) => (
                ColumnSource::Borrowed(&chunk.natural),
                ColumnSource::Borrowed(&chunk.block),
                ColumnSource::Borrowed(&chunk.liquid),
            ),
        };
        let natural = ColumnApplyPlan::analyze(natural, &self.natural)?;
        let block = ColumnApplyPlan::analyze(block, &self.block)?;
        let liquid = ColumnApplyPlan::analyze(liquid, &self.liquid)?;
        let output = if natural.changed | block.changed | liquid.changed == 0 {
            ApplyOutput::Base
        } else if natural.present | block.present | liquid.present == 0 {
            ApplyOutput::Uniform(VoxelSample {
                natural: natural.source.default_value(),
                block: block.source.default_value(),
                liquid: liquid.source.default_value(),
            })
        } else {
            ApplyOutput::Mixed
        };
        let mut layout_peak = add(
            size_of::<PatchApplyPlan<'_>>(),
            size_of::<PreparedPatchApply<'_>>(),
        )?;
        if matches!(output, ApplyOutput::Mixed) {
            for bytes in [
                natural.layout_peak_bytes()?,
                block.layout_peak_bytes()?,
                liquid.layout_peak_bytes()?,
            ] {
                layout_peak = add(layout_peak, bytes)?;
            }
        }
        Ok(PatchApplyPlan {
            base,
            natural,
            block,
            liquid,
            output,
            layout_peak,
        })
    }

    /// 替换选中 Brick，基底和补丁均保持不变。
    ///
    /// 使用与受检应用相同的批量构造路径。此入口为已有可信调用方提供覆盖固定
    /// Chunk 布局上限的许可；需要限制重建费用的调用方使用 [`Self::plan_apply`]。
    /// 未改变的列和 Brick 继续共享，空净变化直接保留整个基底载荷。
    #[must_use]
    pub fn apply(&self, base: &ChunkData) -> ChunkData {
        let result = self
            .plan_apply(base)
            .and_then(|plan| plan.prepare(usize::MAX))
            .and_then(|prepared| prepared.finish(usize::MAX));
        match result {
            Ok(data) => data,
            // 三列各至多 64 个槽位；编码和目录均由本 crate 的固定规模构造器产生。
            Err(error) => unreachable!("固定 Chunk 布局的费用可由 usize 表示：{error}"),
        }
    }
}

impl PatchApplyPlan<'_> {
    /// prepare 的先验许可，包括轻目录过渡峰值及计划、准备对象的内联状态。
    ///
    /// 改变列最多计三份固定槽：初始化的栈数组、原 Box 和紧缩后的输出。
    /// 此时重 Brick 尚未克隆；最终输出完整留存另由准备对象报价。
    #[must_use]
    pub const fn layout_peak_bytes(&self) -> usize {
        self.layout_peak
    }
}

#[derive(Debug)]
pub(super) enum ColumnSource<'a, B: Brick> {
    Uniform(B::Value),
    Borrowed(&'a Column<B>),
}

impl<B: Brick> ColumnSource<'_, B> {
    pub(super) fn default_value(&self) -> B::Value {
        match self {
            Self::Uniform(value) => *value,
            Self::Borrowed(column) => column.default,
        }
    }

    fn present(&self) -> u64 {
        match self {
            Self::Uniform(_) => 0,
            Self::Borrowed(column) => column.present,
        }
    }

    fn view(&self, position: BrickPosition) -> BrickView<'_, B::Value, B> {
        match self {
            Self::Uniform(value) => BrickView::Uniform(*value),
            Self::Borrowed(column) => column.view(position),
        }
    }
}

#[derive(Debug)]
pub(super) struct ColumnApplyPlan<'a, B: Brick> {
    pub(super) source: ColumnSource<'a, B>,
    selected: &'a SelectedBricks<B>,
    pub(super) changed: u64,
    pub(super) present: u64,
    pub(super) brick_heap_bytes: usize,
}

impl<'a, B: Brick> ColumnApplyPlan<'a, B> {
    fn analyze(
        source: ColumnSource<'a, B>,
        selected: &'a SelectedBricks<B>,
    ) -> Result<Self, PatchApplyError> {
        let mut changed = 0;
        let mut present = source.present();
        for (position, replacement) in selected.iter() {
            if same_values(source.view(position), replacement) {
                continue;
            }
            let bit = 1 << position.linear();
            changed |= bit;
            if replacement.uniform_value() == Some(source.default_value()) {
                present &= !bit;
            } else {
                present |= bit;
            }
        }
        let mut plan = Self {
            source,
            selected,
            changed,
            present,
            brick_heap_bytes: 0,
        };
        for position in BrickPosition::all() {
            if present & (1 << position.linear()) != 0 {
                let bytes = match plan.slot_source(position) {
                    SlotSource::Retained(slot) => slot.heap_bytes(),
                    SlotSource::Replacement(brick) => {
                        if brick.uniform_value().is_some() {
                            0
                        } else {
                            add(Slot::<B>::SHARED_OWNER_BYTES, brick.clone_heap_bytes())?
                        }
                    }
                };
                plan.brick_heap_bytes = add(plan.brick_heap_bytes, bytes)?;
            }
        }
        Ok(plan)
    }

    pub(super) fn slot_source(&self, position: BrickPosition) -> SlotSource<'_, B> {
        if self.changed & (1 << position.linear()) != 0 {
            SlotSource::Replacement(self.selected.get(position))
        } else {
            let ColumnSource::Borrowed(column) = self.source else {
                unreachable!("均匀源的最终非默认槽位必定来自实际替换");
            };
            SlotSource::Retained(&column.slots[column.rank(position)])
        }
    }

    fn layout_peak_bytes(&self) -> Result<usize, PatchApplyError> {
        if self.changed == 0 && matches!(self.source, ColumnSource::Borrowed(_)) {
            return Ok(0);
        }
        let owner = Column::<B>::DIRECTORY_OWNER_BYTES;
        if self.changed == 0 {
            return Ok(owner);
        }
        let arrays = multiply(3 * BRICKS_PER_CHUNK, size_of::<Slot<B>>())?;
        // 过渡中的 Box/Vec 句柄及列局部值在最终目录堆内存之外。
        let wrappers = size_of::<Box<[Slot<B>; BRICKS_PER_CHUNK]>>()
            + 2 * size_of::<Box<[Slot<B>]>>()
            + 2 * size_of::<Vec<Slot<B>>>()
            + size_of::<Column<B>>();
        add(add(owner, arrays)?, wrappers)
    }
}

pub(super) enum SlotSource<'a, B: Brick> {
    Retained(&'a Slot<B>),
    Replacement(&'a B),
}

fn same_values<B: Brick>(view: BrickView<'_, B::Value, B>, replacement: &B) -> bool {
    match (view, replacement.uniform_value()) {
        (BrickView::Uniform(before), Some(after)) => before == after,
        (BrickView::Uniform(value), None) => {
            BrickIndex::all().all(|index| replacement.get(index) == value)
        }
        (BrickView::Mixed(before), _) => {
            BrickIndex::all().all(|index| before.get(index) == replacement.get(index))
        }
    }
}

pub(super) fn add(left: usize, right: usize) -> Result<usize, PatchApplyError> {
    left.checked_add(right)
        .ok_or(PatchApplyError::ArithmeticOverflow)
}

pub(super) fn multiply(left: usize, right: usize) -> Result<usize, PatchApplyError> {
    left.checked_mul(right)
        .ok_or(PatchApplyError::ArithmeticOverflow)
}

pub(super) fn check_budget(required_bytes: usize, max_bytes: usize) -> Result<(), PatchApplyError> {
    if required_bytes > max_bytes {
        Err(PatchApplyError::CapacityExceeded {
            required_bytes,
            max_bytes,
        })
    } else {
        Ok(())
    }
}
