//! 三列编辑的写时复制与详细密度保留。

use voxel::{
    BRICK_VOLUME, BlockId, BrickIndex, BrickPosition, BrickView, ChunkData, ChunkIndex, ColumnKind,
    LiquidId, NaturalBrick, NaturalId, NaturalSample, PaletteBrick, VoxelSample,
};

// 修改一个混合 Brick 不复制同列的其余 Brick。
#[test]
fn editing_one_mixed_brick_preserves_other_bricks_in_the_column() {
    let original = ChunkData::from_fn(|index| VoxelSample {
        block: BlockId(u16::from(index.linear() % 2 == 0)),
        ..VoxelSample::AIR
    });
    let touched = BrickPosition::new(0).unwrap();
    let untouched = BrickPosition::new(63).unwrap();
    let mut edit = original.edit();
    edit.set_block(ChunkIndex::new(0).unwrap(), BlockId(7));
    let edited = edit.finish();
    let (BrickView::Mixed(before), BrickView::Mixed(after)) = (
        original.block_brick(untouched),
        edited.block_brick(untouched),
    ) else {
        panic!("未改动 Brick 保持混合编码");
    };
    assert!(std::ptr::eq(before, after));
    let (BrickView::Mixed(before), BrickView::Mixed(after)) =
        (original.block_brick(touched), edited.block_brick(touched))
    else {
        panic!("被修改 Brick 仍为混合编码");
    };
    assert!(!std::ptr::eq(before, after));
    assert!(original.shares_column(&edited, ColumnKind::Natural));
    assert!(original.shares_column(&edited, ColumnKind::Liquid));
}

// 两列批量写入按顺序生效，整 Brick 替换不影响旧快照或其他列。
#[test]
fn block_and_liquid_batch_edits_and_replacements_preserve_other_columns() {
    let original = ChunkData::uniform(VoxelSample::AIR);
    let position = BrickPosition::new(17).unwrap();
    let local = BrickIndex::new(9).unwrap();
    let index = ChunkIndex::from_brick(position, local);
    let mut editor = original.edit();
    editor.edit_block_brick(position, &[(local, BlockId(1)), (local, BlockId(2))]);
    editor.edit_liquid_brick(position, &[(local, LiquidId(3)), (local, LiquidId(4))]);
    assert_eq!(editor.get(index).block, BlockId(2));
    assert_eq!(editor.get(index).liquid, LiquidId(4));
    assert_eq!(
        editor.changed_bricks(),
        [0, 1 << position.linear(), 1 << position.linear()]
    );
    let edited = editor.finish();
    assert_eq!(original.get(index), VoxelSample::AIR);
    assert!(edited.shares_column(&original, ColumnKind::Natural));
    let mut editor = edited.edit();
    editor.replace_block_brick(position, PaletteBrick::uniform(BlockId(7)));
    editor.replace_liquid_brick(position, PaletteBrick::uniform(LiquidId(8)));
    let replaced = editor.finish();
    for at in BrickIndex::all() {
        let sample = replaced.get(ChunkIndex::from_brick(position, at));
        assert_eq!(sample.block, BlockId(7));
        assert_eq!(sample.liquid, LiquidId(8));
        assert_eq!(sample.natural, NaturalSample::AIR);
    }
    assert_eq!(edited.get(index).block, BlockId(2));
    assert_eq!(edited.get(index).liquid, LiquidId(4));
    assert_eq!(replaced.get(ChunkIndex::new(0).unwrap()), VoxelSample::AIR);
}

// 同值和空批量写入不标记触碰，改回原值仍保留触碰事实。
#[test]
fn unchanged_batches_preserve_storage_and_touch_masks_do_not_claim_net_changes() {
    let original = ChunkData::uniform(VoxelSample::AIR);
    let position = BrickPosition::new(0).unwrap();
    let local = BrickIndex::new(0).unwrap();
    let mut editor = original.edit();
    editor.edit_block_brick(position, &[]);
    editor.edit_liquid_brick(position, &[(local, LiquidId(0))]);
    editor.replace_block_brick(position, PaletteBrick::uniform(BlockId(0)));
    editor.replace_liquid_brick(position, PaletteBrick::uniform(LiquidId(0)));
    assert_eq!(editor.changed_bricks(), [0; 3]);
    let unchanged = editor.finish();
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        assert!(unchanged.shares_column(&original, column));
    }
    let mut editor = original.edit();
    editor.edit_block_brick(position, &[(local, BlockId(1)), (local, BlockId(0))]);
    editor.edit_liquid_brick(position, &[(local, LiquidId(1)), (local, LiquidId(0))]);
    assert_eq!(editor.changed_bricks(), [0, 1, 1]);
    let restored = editor.finish();
    for index in ChunkIndex::all() {
        assert_eq!(restored.get(index), original.get(index));
    }
}

// 净差异按空间槽位与逻辑采样计算，改回和整理不会制造变化。
#[test]
fn logical_brick_differences_ignore_touch_history_and_compaction() {
    let original = ChunkData::uniform(VoxelSample::AIR);
    let position = BrickPosition::new(63).unwrap();
    let index = ChunkIndex::from_brick(position, BrickIndex::new(7).unwrap());
    let mut editor = original.edit();
    editor.set_natural(index, NaturalSample::new(NaturalId(0), 144).unwrap());
    editor.set_block(index, BlockId(2));
    editor.set_liquid(index, LiquidId(3));
    let changed = editor.finish();
    let expected = [1_u64 << position.linear(); 3];
    assert_eq!(original.differing_bricks(&changed), expected);
    assert_eq!(changed.differing_bricks(&original), expected);
    assert_eq!(
        changed.differing_bricks(&changed.compacted([u64::MAX; 3])),
        [0; 3]
    );
    let mut editor = changed.edit();
    editor.set_natural(index, NaturalSample::AIR);
    editor.set_block(index, BlockId(0));
    editor.set_liquid(index, LiquidId(0));
    let restored = editor.finish();
    assert_eq!(original.differing_bricks(&restored), [0; 3]);
    assert_eq!(restored.differing_bricks(&original), [0; 3]);
    let rebuilt = ChunkData::from_fn(|at| changed.get(at));
    assert_eq!(rebuilt.differing_bricks(&changed), [0; 3]);
}

// 整列均匀与自然批量替换都保留详细密度。
#[test]
fn uniform_columns_and_natural_batch_replacement_preserve_detailed_density() {
    let outside = NaturalSample::new(NaturalId(0), 144).unwrap();
    let uniform = ChunkData::from_fn(|_| VoxelSample {
        natural: outside,
        ..VoxelSample::AIR
    });
    assert_eq!(uniform.uniform_value().unwrap().natural, outside);
    assert_eq!(uniform.memory_usage().heap_bytes, 0);
    let position = BrickPosition::new(63).unwrap();
    let mut samples = [NaturalSample::AIR; BRICK_VOLUME];
    for index in BrickIndex::all() {
        if index.linear() % 2 == 0 {
            samples[index.linear()] = outside;
        }
    }
    let mut editor = uniform.edit();
    editor.replace_natural_brick(position, NaturalBrick::from_array(&samples));
    let output = editor.finish().compacted([u64::MAX, 0, 0]);
    assert_eq!(output.summary().0[0].occupied_voxels, 0);
    for index in BrickIndex::all() {
        assert_eq!(
            output.get(ChunkIndex::from_brick(position, index)).natural,
            samples[index.linear()]
        );
    }
}
