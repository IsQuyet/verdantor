use std::{mem::size_of, sync::Arc};

use crate::{
    BlockId, BrickIndex, BrickPosition, BrickView, ChunkData, ChunkIndex, ChunkPatch, LiquidId,
    NaturalBrick, NaturalId, NaturalSample, PaletteBrick, PatchApplyError, VoxelSample,
    chunk::{Chunk, Payload},
    column::{Brick, Column, Slot},
    patch::{PatchApplyPlan, PreparedPatchApply, build, plan},
};

fn heavy_source() -> ChunkData {
    ChunkData::from_fn(|index| {
        let local = index.split().1.linear();
        VoxelSample {
            natural: NaturalSample::new(
                NaturalId(u16::try_from(local % 256 + 1).unwrap()),
                if local % 2 == 0 { 32 } else { 96 },
            )
            .unwrap(),
            block: BlockId(u16::try_from(local).unwrap()),
            liquid: LiquidId(u16::try_from(local + 1).unwrap()),
        }
    })
}

fn independent_column_bytes<B: Brick>(column: &Column<B>) -> usize {
    let mut bytes = 2 * size_of::<usize>()
        + size_of::<Vec<Slot<B>>>()
        + column.slots.capacity() * size_of::<Slot<B>>();
    for slot in column.slots.iter() {
        if let Slot::Shared(brick) = slot {
            bytes += 2 * size_of::<usize>() + size_of::<B>() + brick.heap_bytes();
        }
    }
    bytes
}

fn independent_output_bytes(data: &ChunkData) -> usize {
    size_of::<ChunkData>()
        + match &data.payload {
            Payload::Uniform(_) => 0,
            Payload::Mixed(chunk) => {
                2 * size_of::<usize>()
                    + size_of_val(chunk.as_ref())
                    + independent_column_bytes(&chunk.natural)
                    + independent_column_bytes(&chunk.block)
                    + independent_column_bytes(&chunk.liquid)
            }
        }
}

fn independent_column_scratch<B: Brick>() -> usize {
    size_of::<B>() + size_of::<Slot<B>>() + size_of::<Column<B>>() + size_of::<Vec<Slot<B>>>()
}

fn independent_layout_bytes<B: Brick>() -> usize {
    3 * crate::BRICKS_PER_CHUNK * size_of::<Slot<B>>()
        + 2 * size_of::<usize>()
        + size_of::<Vec<Slot<B>>>()
        + size_of::<Box<[Slot<B>; crate::BRICKS_PER_CHUNK]>>()
        + 2 * size_of::<Box<[Slot<B>]>>()
        + 2 * size_of::<Vec<Slot<B>>>()
        + size_of::<Column<B>>()
}

// 两阶段 exact 与少一字节的许可均在重 clone 前裁决，轻目录只在 prepare 核准后分配。
#[test]
fn phase_budgets_accept_exact_and_reject_one_byte_less_before_heavy_clones() {
    let source = heavy_source();
    let base = ChunkData::uniform(VoxelSample::AIR);
    let patch = ChunkPatch::from_chunk(&source, [u64::MAX; 3]);
    build::HEAVY_CLONES.set(0);
    build::DIRECTORIES_PREPARED.set(0);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = plan.layout_peak_bytes();
    assert_eq!(build::HEAVY_CLONES.get(), 0);
    assert_eq!(build::DIRECTORIES_PREPARED.get(), 0);
    assert_eq!(
        plan.prepare(layout - 1).unwrap_err(),
        PatchApplyError::CapacityExceeded {
            required_bytes: layout,
            max_bytes: layout - 1,
        }
    );
    assert_eq!(build::DIRECTORIES_PREPARED.get(), 0);
    let prepared = patch.plan_apply(&base).unwrap().prepare(layout).unwrap();
    let peak = prepared.peak_bytes();
    assert_eq!(build::DIRECTORIES_PREPARED.get(), 3);
    assert_eq!(build::HEAVY_CLONES.get(), 0);
    assert_eq!(
        prepared.finish(peak - 1).unwrap_err(),
        PatchApplyError::CapacityExceeded {
            required_bytes: peak,
            max_bytes: peak - 1,
        }
    );
    assert_eq!(build::HEAVY_CLONES.get(), 0);
    let prepared = patch.plan_apply(&base).unwrap().prepare(layout).unwrap();
    let usage = prepared.memory_usage();
    let result = prepared.finish(peak).unwrap();
    assert_eq!(build::HEAVY_CLONES.get(), 3 * crate::BRICKS_PER_CHUNK);
    assert_eq!(usage, result.memory_usage());
    assert_eq!(usage.total_bytes(), independent_output_bytes(&result));
}

// 最终目录、每个编码与 Arc owner 只进入输出一次，临时项只含额外内联值。
#[test]
fn independent_peak_recount_matches_actual_capacities_and_full_owned_output() {
    let source = heavy_source();
    let base = ChunkData::uniform(VoxelSample::AIR);
    let patch = ChunkPatch::from_chunk(&source, [u64::MAX; 3]);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = size_of::<PatchApplyPlan<'_>>()
        + size_of::<PreparedPatchApply<'_>>()
        + independent_layout_bytes::<NaturalBrick>()
        + independent_layout_bytes::<PaletteBrick<BlockId>>()
        + independent_layout_bytes::<PaletteBrick<LiquidId>>();
    assert_eq!(plan.layout_peak_bytes(), layout);
    let prepared = plan.prepare(layout).unwrap();
    let peak = prepared.peak_bytes();
    let output = prepared.memory_usage().total_bytes();
    let result = prepared.finish(peak).unwrap();
    assert_eq!(independent_output_bytes(&result), output);
    let Payload::Mixed(chunk) = &result.payload else {
        panic!("混合输出");
    };
    let build = size_of::<Chunk>()
        + independent_column_scratch::<NaturalBrick>()
            .max(independent_column_scratch::<PaletteBrick<BlockId>>())
            .max(independent_column_scratch::<PaletteBrick<LiquidId>>());
    let scratch = size_of::<PreparedPatchApply<'_>>() + build.max(size_of_val(chunk.as_ref()));
    assert_eq!(peak, layout.max(output + scratch));
    assert_eq!(chunk.natural.slots.capacity(), crate::BRICKS_PER_CHUNK);
    assert_eq!(chunk.block.slots.capacity(), crate::BRICKS_PER_CHUNK);
    assert_eq!(chunk.liquid.slots.capacity(), crate::BRICKS_PER_CHUNK);
}

// Uniform 转 Mixed 的两个空列也有独立 Arc<Vec> owner，不能按纯分配增量报价。
#[test]
fn uniform_to_mixed_quotes_empty_column_wrappers_and_exact_compacted_capacity() {
    let source = heavy_source();
    let base = ChunkData::uniform(VoxelSample::AIR);
    let patch = ChunkPatch::from_chunk(&source, [0, 1 << 63, 0]);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    assert_eq!(
        prepared.columns.natural.as_ref().unwrap().slots.capacity(),
        0
    );
    assert_eq!(prepared.columns.block.as_ref().unwrap().slots.capacity(), 1);
    assert_eq!(
        prepared.columns.liquid.as_ref().unwrap().slots.capacity(),
        0
    );
    let quoted = prepared.memory_usage();
    let peak = prepared.peak_bytes();
    let result = prepared.finish(peak).unwrap();
    let Payload::Mixed(chunk) = &result.payload else {
        panic!("混合输出");
    };
    let expected = size_of::<ChunkData>()
        + 2 * size_of::<usize>()
        + size_of_val(chunk.as_ref())
        + 3 * (2 * size_of::<usize>() + size_of::<Vec<Slot<PaletteBrick<BlockId>>>>())
        + size_of::<Slot<PaletteBrick<BlockId>>>()
        + 2 * size_of::<usize>()
        + size_of::<PaletteBrick<BlockId>>()
        + crate::BRICK_VOLUME * size_of::<BlockId>();
    assert_eq!(quoted.total_bytes(), expected);
    assert_eq!(quoted.total_bytes(), independent_output_bytes(&result));
}

// 未改列和未改 Brick 的全部可达费用仍属于输出 owner，保留源的备用 capacity。
#[test]
fn quote_counts_retained_column_and_brick_capacity_without_physical_delta_discount() {
    let source = heavy_source();
    let mut editor = source.edit();
    editor.replace_block_brick(
        BrickPosition::new(63).unwrap(),
        PaletteBrick::uniform(BlockId(7)),
    );
    let replacement = editor.finish();
    let patch = ChunkPatch::from_chunk(&replacement, [0, 1 << 63, 0]);
    let plan = patch.plan_apply(&source).unwrap();
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    assert!(prepared.columns.natural.is_none());
    assert!(prepared.columns.liquid.is_none());
    let quoted = prepared.memory_usage();
    let peak = prepared.peak_bytes();
    let output = prepared.finish(peak).unwrap();
    assert_eq!(quoted.total_bytes(), independent_output_bytes(&output));
    assert_eq!(quoted, output.memory_usage());
    assert!(quoted.heap_bytes > patch.memory_usage().heap_bytes * 10);
}

// 放弃准备对象释放所有新目录，不改变输入的共享引用计数。
#[test]
fn dropping_prepared_releases_all_new_directories_and_leaves_input_owners_untouched() {
    let source = heavy_source();
    let base = ChunkData::uniform(VoxelSample::AIR);
    let patch = ChunkPatch::from_chunk(&source, [1; 3]);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    let natural = Arc::downgrade(&prepared.columns.natural.as_ref().unwrap().slots);
    let block = Arc::downgrade(&prepared.columns.block.as_ref().unwrap().slots);
    let liquid = Arc::downgrade(&prepared.columns.liquid.as_ref().unwrap().slots);
    drop(prepared);
    assert!(natural.upgrade().is_none());
    assert!(block.upgrade().is_none());
    assert!(liquid.upgrade().is_none());
    assert_eq!(base.uniform_value(), Some(VoxelSample::AIR));
    let Payload::Mixed(chunk) = &source.payload else {
        panic!("源保持混合载荷");
    };
    assert_eq!(Arc::strong_count(chunk), 1);
    assert_eq!(Arc::strong_count(&chunk.natural.slots), 1);
    assert_eq!(Arc::strong_count(&chunk.block.slots), 1);
    assert_eq!(Arc::strong_count(&chunk.liquid.slots), 1);
}

// finish 从真实 capacity 重算费用，测试注入的更大目录也在任何重 clone 前拒绝。
#[test]
fn finish_rechecks_actual_capacity_instead_of_trusting_cached_quote() {
    let source = heavy_source();
    let base = ChunkData::uniform(VoxelSample::AIR);
    let patch = ChunkPatch::from_chunk(&source, [0, 1, 0]);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = plan.layout_peak_bytes();
    let mut prepared = plan.prepare(layout).unwrap();
    let original_peak = prepared.peak_bytes();
    let slots = &mut prepared.columns.block.as_mut().unwrap().slots;
    Arc::get_mut(slots).unwrap().reserve(4096);
    build::HEAVY_CLONES.set(0);
    let error = prepared.finish(original_peak).unwrap_err();
    assert!(matches!(
        error,
        PatchApplyError::CapacityExceeded { required_bytes, max_bytes }
            if required_bytes > original_peak && max_bytes == original_peak
    ));
    assert_eq!(build::HEAVY_CLONES.get(), 0);
}

// 所有动态费用算术明确报告溢出，错误同时满足标准错误接口。
#[test]
fn arithmetic_overflow_is_explicit_and_budget_errors_implement_standard_error() {
    fn requires_error(_: &dyn std::error::Error) {}
    assert_eq!(
        plan::add(usize::MAX, 1),
        Err(PatchApplyError::ArithmeticOverflow)
    );
    assert_eq!(
        plan::multiply(usize::MAX, 2),
        Err(PatchApplyError::ArithmeticOverflow)
    );
    let error = PatchApplyError::CapacityExceeded {
        required_bytes: 2,
        max_bytes: 1,
    };
    requires_error(&error);
    assert!(error.to_string().contains("需要 2 字节"));
}

// 空补丁、同值、整体折叠和布局峰值占优的稀疏应用同样遵守两阶段边界。
#[test]
fn exact_phase_budgets_cover_no_op_collapse_and_layout_dominated_outputs() {
    let heavy = heavy_source();
    let air = ChunkData::uniform(VoxelSample::AIR);
    let empty = ChunkPatch::from_chunk(&air, [0; 3]);
    let same = ChunkPatch::from_chunk(&heavy, [u64::MAX; 3]);
    let clear = ChunkPatch::from_chunk(&air, [u64::MAX; 3]);
    let sparse = ChunkPatch::from_chunk(&heavy, [0, 1, 0]);
    for (base, patch) in [
        (&heavy, &empty),
        (&heavy, &same),
        (&heavy, &clear),
        (&air, &sparse),
    ] {
        build::HEAVY_CLONES.set(0);
        build::DIRECTORIES_PREPARED.set(0);
        let plan = patch.plan_apply(base).unwrap();
        let layout = plan.layout_peak_bytes();
        assert!(matches!(
            plan.prepare(layout - 1),
            Err(PatchApplyError::CapacityExceeded { .. })
        ));
        assert_eq!(build::DIRECTORIES_PREPARED.get(), 0);
        let prepared = patch.plan_apply(base).unwrap().prepare(layout).unwrap();
        let usage = prepared.memory_usage();
        let peak = prepared.peak_bytes();
        assert!(matches!(
            prepared.finish(peak - 1),
            Err(PatchApplyError::CapacityExceeded { .. })
        ));
        assert_eq!(build::HEAVY_CLONES.get(), 0);
        let result = patch
            .plan_apply(base)
            .unwrap()
            .prepare(layout)
            .unwrap()
            .finish(peak)
            .unwrap();
        assert_eq!(result.memory_usage(), usage);
        assert_eq!(independent_output_bytes(&result), usage.total_bytes());
    }
}

// 混合输出中的改变列可清空到零 capacity，空目录 Arc 包装仍进入最终费用。
#[test]
fn clearing_one_column_prepares_an_exact_empty_directory_without_cloning_bricks() {
    let base = heavy_source();
    let air = ChunkData::uniform(VoxelSample::AIR);
    let patch = ChunkPatch::from_chunk(&air, [0, u64::MAX, 0]);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = plan.layout_peak_bytes();
    build::HEAVY_CLONES.set(0);
    build::DIRECTORIES_PREPARED.set(0);
    let prepared = plan.prepare(layout).unwrap();
    let column = prepared.columns.block.as_ref().unwrap();
    assert_eq!(column.present, 0);
    assert_eq!(column.slots.capacity(), 0);
    assert_eq!(build::DIRECTORIES_PREPARED.get(), 1);
    let usage = prepared.memory_usage();
    let peak = prepared.peak_bytes();
    let result = prepared.finish(peak).unwrap();
    assert_eq!(independent_output_bytes(&result), usage.total_bytes());
    assert_eq!(build::HEAVY_CLONES.get(), 0);
    assert!(result.uniform_value().is_none());
    for index in ChunkIndex::all() {
        assert_eq!(result.get(index).block, BlockId(0));
        assert_eq!(result.get(index).natural, base.get(index).natural);
        assert_eq!(result.get(index).liquid, base.get(index).liquid);
    }
}

// 共享旧编码保留源备用容量，新 clone 按长度报价，两种 owner 费用分别保持准确。
#[test]
fn retained_palette_spare_capacity_is_counted_in_full_in_changed_and_unchanged_columns() {
    let first = BrickIndex::new(0).unwrap();
    let second = BrickIndex::new(1).unwrap();
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
    for position in [
        BrickPosition::new(0).unwrap(),
        BrickPosition::new(1).unwrap(),
    ] {
        editor.replace_natural_brick(
            position,
            NaturalBrick::uniform(NaturalSample::AIR).edited(&[
                (first, NaturalSample::saturated(NaturalId(1))),
                (second, NaturalSample::saturated(NaturalId(2))),
            ]),
        );
        editor.replace_block_brick(
            position,
            PaletteBrick::uniform(BlockId(0)).edited(&[(first, BlockId(1)), (second, BlockId(2))]),
        );
        editor.replace_liquid_brick(
            position,
            PaletteBrick::uniform(LiquidId(0))
                .edited(&[(first, LiquidId(1)), (second, LiquidId(2))]),
        );
    }
    let base = editor.finish();
    let position = BrickPosition::new(0).unwrap();
    let BrickView::Mixed(retained) = base.block_brick(position) else {
        panic!("混合调色板");
    };
    assert!(retained.heap_bytes() > retained.clone_heap_bytes());
    let source = ChunkData::uniform(VoxelSample {
        block: BlockId(7),
        ..VoxelSample::AIR
    });
    let patch = ChunkPatch::from_chunk(&source, [0, 2, 0]);
    let plan = patch.plan_apply(&base).unwrap();
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    let usage = prepared.memory_usage();
    let peak = prepared.peak_bytes();
    let result = prepared.finish(peak).unwrap();
    assert_eq!(usage.total_bytes(), independent_output_bytes(&result));
    assert_eq!(usage, result.memory_usage());
    let BrickView::Mixed(after) = result.block_brick(position) else {
        panic!("原 Brick 保持共享");
    };
    assert!(std::ptr::eq(retained, after));
    assert_eq!(retained.heap_bytes(), after.heap_bytes());
}
