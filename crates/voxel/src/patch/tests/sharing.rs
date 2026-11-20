use std::sync::Arc;

use crate::{
    BlockId, BrickIndex, BrickPosition, BrickView, ChunkData, ChunkIndex, ChunkPatch, ColumnKind,
    IdEncoding, LiquidId, NaturalId, NaturalSample, VoxelSample, chunk::Payload, column::Slot,
    patch::build,
};

fn uncompact_air() -> ChunkData {
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
    let index = ChunkIndex::new(0).unwrap();
    editor.set_natural(index, NaturalSample::saturated(NaturalId(1)));
    editor.set_block(index, BlockId(1));
    editor.set_liquid(index, LiquidId(1));
    editor.set_natural(index, NaturalSample::AIR);
    editor.set_block(index, BlockId(0));
    editor.set_liquid(index, LiquidId(0));
    editor.finish()
}

// 同值比较逐实际采样识别未整理均匀 Brick，两种方向都保留原载荷和 Slot。
#[test]
fn logical_no_op_preserves_uncompacted_slots_and_entire_base_payload() {
    let base = uncompact_air();
    let air = ChunkData::uniform(VoxelSample::AIR);
    let patch = ChunkPatch::from_chunk(&air, [u64::MAX; 3]);
    build::HEAVY_CLONES.set(0);
    build::DIRECTORIES_PREPARED.set(0);
    let plan = patch.plan_apply(&base).unwrap();
    assert_eq!(
        plan.natural.changed | plan.block.changed | plan.liquid.changed,
        0
    );
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    assert_eq!(prepared.memory_usage(), base.memory_usage());
    let peak = prepared.peak_bytes();
    let result = prepared.finish(peak).unwrap();
    let (Payload::Mixed(before), Payload::Mixed(after)) = (&base.payload, &result.payload) else {
        panic!("同值应用保留未整理载荷");
    };
    assert!(Arc::ptr_eq(before, after));
    assert!(matches!(after.block.slots[0], Slot::Shared(_)));
    assert_eq!(build::HEAVY_CLONES.get(), 0);
    assert_eq!(build::DIRECTORIES_PREPARED.get(), 0);
    let reversed = ChunkPatch::from_chunk(&base, [u64::MAX; 3]).apply(&air);
    assert_eq!(reversed.uniform_value(), Some(VoxelSample::AIR));
    assert_eq!(build::HEAVY_CLONES.get(), 0);
    assert_eq!(build::DIRECTORIES_PREPARED.get(), 0);
}

// 同值选中项与未选中项都复用原 Brick，其他列保留原目录 Arc。
#[test]
fn changed_directory_shares_unchanged_and_equal_selected_bricks_and_other_columns() {
    let base = ChunkData::from_fn(|index| VoxelSample {
        block: BlockId(u16::from(index.linear() % 2 == 0)),
        liquid: LiquidId(u16::from(index.linear() % 3 == 0)),
        ..VoxelSample::AIR
    });
    let changed = BrickPosition::new(0).unwrap();
    let equal = BrickPosition::new(1).unwrap();
    let untouched = BrickPosition::new(2).unwrap();
    let index = ChunkIndex::from_brick(changed, BrickIndex::new(0).unwrap());
    let mut editor = base.edit();
    editor.set_block(index, BlockId(9));
    let source = editor.finish();
    let patch = ChunkPatch::from_chunk(&source, [0, 3, 0]);
    let result = patch.apply(&base);
    for position in [equal, untouched] {
        let (BrickView::Mixed(before), BrickView::Mixed(after)) =
            (base.block_brick(position), result.block_brick(position))
        else {
            panic!("保留混合 Brick");
        };
        assert!(std::ptr::eq(before, after));
    }
    let (Payload::Mixed(before), Payload::Mixed(after)) = (&base.payload, &result.payload) else {
        panic!("混合载荷");
    };
    assert!(Arc::ptr_eq(&before.natural.slots, &after.natural.slots));
    assert!(Arc::ptr_eq(&before.liquid.slots, &after.liquid.slots));
    assert!(!Arc::ptr_eq(&before.block.slots, &after.block.slots));
    assert!(result.shares_column(&base, ColumnKind::Natural));
    assert_eq!(base.get(index).block, BlockId(1));
    assert_eq!(source.get(index).block, BlockId(9));
    assert_eq!(result.get(index).block, BlockId(9));
}

// 替换后的逻辑均匀 Brick 缺少当前编码证明时保留死调色板和 Shared 槽位。
#[test]
fn changed_logically_uniform_replacement_keeps_its_uncompacted_encoding() {
    let value = VoxelSample {
        natural: NaturalSample::saturated(NaturalId(7)),
        block: BlockId(7),
        liquid: LiquidId(7),
    };
    let mut editor = ChunkData::uniform(value).edit();
    let index = ChunkIndex::new(0).unwrap();
    editor.set_natural(index, NaturalSample::saturated(NaturalId(9)));
    editor.set_block(index, BlockId(9));
    editor.set_liquid(index, LiquidId(9));
    editor.set_natural(index, value.natural);
    editor.set_block(index, value.block);
    editor.set_liquid(index, value.liquid);
    let source = editor.finish();
    let patch = ChunkPatch::from_chunk(&source, [1; 3]);
    let base = ChunkData::uniform(VoxelSample::AIR);
    let result = patch.apply(&base);
    let position = BrickPosition::new(0).unwrap();
    let BrickView::Mixed(brick) = result.block_brick(position) else {
        panic!("保留未整理的混合编码");
    };
    assert_eq!(brick.uniform_value(), None);
    assert_eq!(
        brick.encoding(),
        IdEncoding::Palette {
            bits: 1,
            entries: 2
        }
    );
    for local in BrickIndex::all() {
        assert_eq!(result.get(ChunkIndex::from_brick(position, local)), value);
    }
    assert_eq!(base.uniform_value(), Some(VoxelSample::AIR));
}

// 64 个同值非默认槽仍为 Mixed；回到原 default 并清空三列后才可折叠。
#[test]
fn full_uniform_replacement_preserves_original_defaults_and_existing_collapse_rule() {
    let air = ChunkData::uniform(VoxelSample::AIR);
    let value = VoxelSample {
        block: BlockId(7),
        ..VoxelSample::AIR
    };
    let source = ChunkData::uniform(value);
    let mixed = ChunkPatch::from_chunk(&source, [u64::MAX; 3]).apply(&air);
    assert!(mixed.uniform_value().is_none());
    let Payload::Mixed(chunk) = &mixed.payload else {
        panic!("默认值保持空气，64 个非默认均匀槽保留目录");
    };
    assert_eq!(chunk.block.default, BlockId(0));
    assert_eq!(chunk.block.present, u64::MAX);
    let patch = ChunkPatch::from_chunk(&air, [u64::MAX; 3]);
    let plan = patch.plan_apply(&mixed).unwrap();
    let layout = plan.layout_peak_bytes();
    build::DIRECTORIES_PREPARED.set(0);
    let prepared = plan.prepare(layout).unwrap();
    assert_eq!(prepared.memory_usage().heap_bytes, 0);
    let peak = prepared.peak_bytes();
    let restored = prepared.finish(peak).unwrap();
    assert_eq!(restored.uniform_value(), Some(VoxelSample::AIR));
    assert_eq!(build::DIRECTORIES_PREPARED.get(), 0);
}

// 逻辑回到 default 的替换缺少当前均匀证明时，三列仍保留原 default 和 Shared 槽。
#[test]
fn logically_default_replacements_without_uniform_proof_keep_present_slots() {
    let source = uncompact_air();
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
    let index = ChunkIndex::new(0).unwrap();
    editor.set_natural(index, NaturalSample::saturated(NaturalId(7)));
    editor.set_block(index, BlockId(7));
    editor.set_liquid(index, LiquidId(7));
    let base = editor.finish();
    let patch = ChunkPatch::from_chunk(&source, [1; 3]);
    let plan = patch.plan_apply(&base).unwrap();
    assert_eq!(
        [
            plan.natural.present,
            plan.block.present,
            plan.liquid.present
        ],
        [1; 3]
    );
    let layout = plan.layout_peak_bytes();
    let prepared = plan.prepare(layout).unwrap();
    let usage = prepared.memory_usage();
    let peak = prepared.peak_bytes();
    let result = prepared.finish(peak).unwrap();
    assert!(result.uniform_value().is_none());
    assert_eq!(result.memory_usage(), usage);
    let Payload::Mixed(chunk) = &result.payload else {
        panic!("保留缺少当前均匀证明的编码");
    };
    assert_eq!(chunk.natural.default, NaturalSample::AIR);
    assert_eq!(chunk.block.default, BlockId(0));
    assert_eq!(chunk.liquid.default, LiquidId(0));
    assert!(matches!(chunk.natural.slots[0], Slot::Shared(_)));
    assert!(matches!(chunk.block.slots[0], Slot::Shared(_)));
    assert!(matches!(chunk.liquid.slots[0], Slot::Shared(_)));
    for at in ChunkIndex::all() {
        assert_eq!(result.get(at), VoxelSample::AIR);
    }
    assert_eq!(base.get(index).block, BlockId(7));
}
