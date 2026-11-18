//! 三列编辑的写时复制与详细密度保留。

use voxel::{
    BRICK_VOLUME, BlockId, BrickIndex, BrickPosition, BrickView, ChunkData, ChunkIndex, ColumnKind,
    NaturalBrick, NaturalId, NaturalSample, VoxelSample,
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
