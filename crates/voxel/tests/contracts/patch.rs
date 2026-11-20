//! 自有 Brick 补丁的空间选择、逻辑合成与真实内存计量。

use std::mem::size_of;

use voxel::{
    BRICK_VOLUME, BRICKS_PER_CHUNK, BlockId, BrickIndex, BrickPosition, BrickView, ChunkData,
    ChunkIndex, ChunkPatch, ColumnKind, IdEncoding, LiquidId, NaturalBrick, NaturalId,
    NaturalSample, PaletteBrick, VoxelSample,
};

// 单 Brick 选择使用实际空间位置，其他列和同列未改 Brick 继续共享。
#[test]
fn single_brick_patch_preserves_unselected_storage_and_old_snapshots() {
    let base = ChunkData::from_fn(|index| VoxelSample {
        block: BlockId(u16::from(index.linear() % 2 == 0)),
        liquid: LiquidId(u16::from(index.linear() % 3 == 0)),
        ..VoxelSample::AIR
    });
    let position = BrickPosition::new(63).unwrap();
    let index = ChunkIndex::from_brick(position, BrickIndex::new(7).unwrap());
    let before = base.get(index);
    let mut editor = base.edit();
    editor.set_block(index, BlockId(9));
    let source = editor.finish();
    let masks = [0, 1 << position.linear(), 0];
    let patch = ChunkPatch::from_chunk(&source, masks);
    let result = patch.apply(&base);
    assert_eq!(patch.masks(), masks);
    assert_eq!(result.get(index).block, BlockId(9));
    assert_eq!(base.get(index), before);
    let repeated = patch.apply(&result);
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        assert!(repeated.shares_column(&result, column));
    }
    assert!(result.shares_column(&base, ColumnKind::Natural));
    assert!(result.shares_column(&base, ColumnKind::Liquid));
    let untouched = BrickPosition::new(0).unwrap();
    let (BrickView::Mixed(before), BrickView::Mixed(after)) =
        (base.block_brick(untouched), result.block_brick(untouched))
    else {
        panic!("未选择 Brick 保持混合编码");
    };
    assert!(std::ptr::eq(before, after));
    for at in ChunkIndex::all() {
        let expected = if at == index {
            VoxelSample {
                block: BlockId(9),
                ..base.get(at)
            }
        } else {
            base.get(at)
        };
        assert_eq!(result.get(at), expected);
    }
}

// 三列按各自掩码提取非连续位置，紧凑槽位顺序不能代替空间位置。
#[test]
fn three_column_patch_uses_independent_noncontiguous_spatial_masks() {
    let base = ChunkData::uniform(VoxelSample::AIR);
    let source = ChunkData::from_fn(|index| {
        let id = u16::try_from(index.split().0.linear()).unwrap() + 1;
        VoxelSample {
            natural: NaturalSample::saturated(NaturalId(id)),
            block: BlockId(id + 100),
            liquid: LiquidId(id + 200),
        }
    });
    let masks = [1 | (1 << 63), 1 << 31, (1 << 7) | (1 << 63)];
    let patch = ChunkPatch::from_chunk(&source, masks);
    let result = patch.apply(&base);
    assert_eq!(patch.masks(), masks);
    for index in ChunkIndex::all() {
        let bit = 1_u64 << index.split().0.linear();
        let value = result.get(index);
        assert_eq!(
            value.natural,
            if masks[0] & bit != 0 {
                source.get(index).natural
            } else {
                NaturalSample::AIR
            }
        );
        assert_eq!(
            value.block,
            if masks[1] & bit != 0 {
                source.get(index).block
            } else {
                BlockId(0)
            }
        );
        assert_eq!(
            value.liquid,
            if masks[2] & bit != 0 {
                source.get(index).liquid
            } else {
                LiquidId(0)
            }
        );
    }
}

// 空补丁不保留源编码，不为合成创建 Chunk 或列分配。
#[test]
fn empty_patch_has_no_heap_and_preserves_the_entire_base() {
    let source = ChunkData::from_fn(|index| VoxelSample {
        block: BlockId(u16::from(index.linear() % 2 == 0)),
        ..VoxelSample::AIR
    });
    let patch = ChunkPatch::from_chunk(&source, [0; 3]);
    let base = ChunkData::uniform(VoxelSample::AIR);
    let result = patch.apply(&base);
    assert_eq!(patch.masks(), [0; 3]);
    assert_eq!(patch.memory_usage().inline_bytes, size_of::<ChunkPatch>());
    assert_eq!(patch.memory_usage().heap_bytes, 0);
    assert_eq!(result.memory_usage().heap_bytes, 0);
    assert_eq!(result.uniform_value(), Some(VoxelSample::AIR));
    let unchanged = patch.apply(&source);
    for column in [ColumnKind::Natural, ColumnKind::Block, ColumnKind::Liquid] {
        assert!(unchanged.shares_column(&source, column));
    }
    assert_eq!(
        patch,
        ChunkPatch::from_chunk(&ChunkData::uniform(VoxelSample::AIR), [0; 3])
    );
}

// full 包括原始默认槽位和空气，结果不依赖任意非空基底。
#[test]
fn full_patch_replaces_every_position_including_default_air_slots() {
    let source = ChunkData::from_fn(|index| {
        if index.split().0.linear() == 63 {
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), 144).unwrap(),
                block: BlockId(2),
                liquid: LiquidId(3),
            }
        } else {
            VoxelSample::AIR
        }
    });
    let base = ChunkData::uniform(VoxelSample {
        natural: NaturalSample::saturated(NaturalId(4)),
        block: BlockId(5),
        liquid: LiquidId(6),
    });
    let patch = ChunkPatch::from_chunk(&source, [u64::MAX; 3]);
    let result = patch.apply(&base);
    assert_eq!(patch.masks(), [u64::MAX; 3]);
    for index in ChunkIndex::all() {
        assert_eq!(result.get(index), source.get(index));
    }
}

// 均匀 full 不能省略非空气默认值，列表与内联字节分开精确计量。
#[test]
fn uniform_full_patch_preserves_baseline_and_reports_every_owned_brick() {
    let value = VoxelSample {
        natural: NaturalSample::new(NaturalId(0), 144).unwrap(),
        block: BlockId(7),
        liquid: LiquidId(8),
    };
    let source = ChunkData::uniform(value);
    let patch = ChunkPatch::from_chunk(&source, [u64::MAX; 3]);
    let result = patch.apply(&ChunkData::uniform(VoxelSample::AIR));
    let bytes_per_position = size_of::<NaturalBrick>()
        + size_of::<PaletteBrick<BlockId>>()
        + size_of::<PaletteBrick<LiquidId>>();
    assert_eq!(source.memory_usage().heap_bytes, 0);
    assert_eq!(patch.memory_usage().inline_bytes, size_of::<ChunkPatch>());
    assert_eq!(
        patch.memory_usage().heap_bytes,
        BRICKS_PER_CHUNK * bytes_per_position
    );
    assert_eq!(
        patch.memory_usage().total_bytes(),
        size_of::<ChunkPatch>() + BRICKS_PER_CHUNK * bytes_per_position
    );
    for index in ChunkIndex::all() {
        assert_eq!(result.get(index), value);
    }
}

// 恢复空气是显式替换，不能因源槽位为空而跳过选中范围。
#[test]
fn selected_air_bricks_clear_only_the_selected_columns_and_positions() {
    let value = VoxelSample {
        natural: NaturalSample::saturated(NaturalId(1)),
        block: BlockId(2),
        liquid: LiquidId(3),
    };
    let base = ChunkData::uniform(value);
    let source = ChunkData::uniform(VoxelSample::AIR);
    let masks = [1, 1 << 31, 1 << 63];
    let patch = ChunkPatch::from_chunk(&source, masks);
    let result = patch.apply(&base);
    for index in ChunkIndex::all() {
        let bit = 1_u64 << index.split().0.linear();
        let actual = result.get(index);
        assert_eq!(
            actual.natural,
            if masks[0] & bit != 0 {
                NaturalSample::AIR
            } else {
                value.natural
            }
        );
        assert_eq!(
            actual.block,
            BlockId(if masks[1] & bit != 0 { 0 } else { 2 })
        );
        assert_eq!(
            actual.liquid,
            LiquidId(if masks[2] & bit != 0 { 0 } else { 3 })
        );
        assert_eq!(base.get(index), value);
    }
    let full_air = ChunkPatch::from_chunk(&source, [u64::MAX; 3]).apply(&base);
    for index in ChunkIndex::all() {
        assert_eq!(full_air.get(index), VoxelSample::AIR);
    }
}

// 材料全零的混合详细密度随补丁完整保留，源随后改变也不影响补丁。
#[test]
fn owned_natural_patch_preserves_outside_density_after_source_changes_and_drops() {
    let base = ChunkData::uniform(VoxelSample::AIR);
    let position = BrickPosition::new(63).unwrap();
    let samples = std::array::from_fn(|linear| {
        NaturalSample::new(NaturalId(0), if linear % 2 == 0 { 144 } else { 255 }).unwrap()
    });
    let mut editor = base.edit();
    editor.replace_natural_brick(position, NaturalBrick::from_array(&samples));
    let source = editor.finish();
    assert_eq!(source.summary().0[0].occupied_bricks, 0);
    let patch = ChunkPatch::from_chunk(&source, [1 << 63, 0, 0]);
    let saved = patch.clone();
    let mut editor = source.edit();
    editor.replace_natural_brick(position, NaturalBrick::uniform(NaturalSample::AIR));
    let cleared = editor.finish();
    drop(source);
    let result = patch.apply(&cleared);
    assert_eq!(patch, saved);
    assert_eq!(result.summary().0[0].occupied_bricks, 0);
    for local in BrickIndex::all() {
        let index = ChunkIndex::from_brick(position, local);
        assert_eq!(result.get(index).natural, samples[local.linear()]);
        assert_eq!(cleared.get(index).natural, NaturalSample::AIR);
    }
    assert_eq!(patch.apply(&base).differing_bricks(&result), [0; 3]);
}

// 死条目和不同位宽不是不同补丁，三列均按最终解码值比较。
#[test]
fn logical_patch_equality_ignores_palette_history_and_encoding_widths() {
    let base = ChunkData::uniform(VoxelSample::AIR);
    let position = BrickPosition::new(31).unwrap();
    let index = ChunkIndex::from_brick(position, BrickIndex::new(9).unwrap());
    let mut editor = base.edit();
    for id in [1, 2] {
        editor.set_natural(index, NaturalSample::saturated(NaturalId(id)));
        editor.set_block(index, BlockId(id));
        editor.set_liquid(index, LiquidId(id));
    }
    let source = editor.finish();
    let compact = source.compacted([u64::MAX; 3]);
    let (BrickView::Mixed(before), BrickView::Mixed(after)) =
        (source.block_brick(position), compact.block_brick(position))
    else {
        panic!("整理前后均为混合 Brick");
    };
    assert_eq!(
        before.encoding(),
        IdEncoding::Palette {
            bits: 2,
            entries: 3
        }
    );
    assert_eq!(
        after.encoding(),
        IdEncoding::Palette {
            bits: 1,
            entries: 2
        }
    );
    let masks = [1 << position.linear(); 3];
    let patch = ChunkPatch::from_chunk(&source, masks);
    let compact_patch = ChunkPatch::from_chunk(&compact, masks);
    assert_eq!(patch, compact_patch);
    assert_eq!(compact_patch, patch);
    assert_eq!(patch, patch.clone());
    assert_ne!(
        patch.memory_usage().heap_bytes,
        compact_patch.memory_usage().heap_bytes
    );
}

// 未整理的逻辑均匀 Brick 与内联 Uniform 同值，选择范围仍属于补丁语义。
#[test]
fn logical_patch_equality_handles_uniform_storage_and_distinguishes_selection_and_density() {
    let air = ChunkData::uniform(VoxelSample::AIR);
    let position = BrickPosition::new(0).unwrap();
    let index = ChunkIndex::from_brick(position, BrickIndex::new(0).unwrap());
    let mut editor = air.edit();
    editor.set_natural(index, NaturalSample::saturated(NaturalId(1)));
    editor.set_block(index, BlockId(1));
    editor.set_liquid(index, LiquidId(1));
    editor.set_natural(index, NaturalSample::AIR);
    editor.set_block(index, BlockId(0));
    editor.set_liquid(index, LiquidId(0));
    let uncompact = editor.finish();
    assert!(matches!(
        uncompact.block_brick(position),
        BrickView::Mixed(_)
    ));
    let expected = ChunkPatch::from_chunk(&air, [1; 3]);
    assert_eq!(ChunkPatch::from_chunk(&uncompact, [1; 3]), expected);
    assert_ne!(ChunkPatch::from_chunk(&air, [2; 3]), expected);
    assert_ne!(ChunkPatch::from_chunk(&air, [0; 3]), expected);
    let mut editor = air.edit();
    editor.set_natural(index, NaturalSample::new(NaturalId(0), 144).unwrap());
    let detailed = editor.finish();
    assert_ne!(ChunkPatch::from_chunk(&detailed, [1; 3]), expected);
    let mut editor = air.edit();
    editor.set_block(ChunkIndex::all().next_back().unwrap(), BlockId(9));
    assert_eq!(ChunkPatch::from_chunk(&editor.finish(), [1; 3]), expected);
}

// 单个均匀 Brick 只计自身载荷列表，源的其余复杂列不进入补丁。
#[test]
fn uniform_selected_brick_memory_excludes_unselected_source_allocations() {
    let selected = BrickPosition::new(63).unwrap();
    let source = ChunkData::from_fn(|index| VoxelSample {
        block: BlockId(u16::from(index.split().0 == selected)),
        ..VoxelSample::AIR
    });
    let patch = ChunkPatch::from_chunk(&source, [0, 1 << 63, 0]);
    let heavier = ChunkData::from_fn(|index| VoxelSample {
        natural: NaturalSample::new(
            NaturalId(0),
            if index.linear() % 2 == 0 { 144 } else { 255 },
        )
        .unwrap(),
        block: if index.split().0 == selected {
            BlockId(1)
        } else {
            BlockId(u16::from(index.linear() % 2 == 0))
        },
        liquid: LiquidId(u16::from(index.linear() % 3 == 0)),
    });
    let heavy_patch = ChunkPatch::from_chunk(&heavier, [0, 1 << 63, 0]);
    assert!(heavier.memory_usage().heap_bytes > source.memory_usage().heap_bytes);
    assert_eq!(patch, heavy_patch);
    assert_eq!(patch.memory_usage(), heavy_patch.memory_usage());
    assert_eq!(patch.memory_usage().inline_bytes, size_of::<ChunkPatch>());
    assert_eq!(
        patch.memory_usage().heap_bytes,
        size_of::<PaletteBrick<BlockId>>()
    );
}

// 列表内联编码与每项编码 heap 各计一次，克隆补丁也独立承担完整计费。
#[test]
fn mixed_patch_memory_counts_lists_and_each_selected_encoding_exactly_once() {
    let natural_values = std::array::from_fn(|linear| {
        NaturalSample::new(NaturalId(0), if linear < 31 { 144 } else { 255 }).unwrap()
    });
    let block_values = std::array::from_fn(|linear| BlockId(u16::from(linear % 2 == 0)));
    let liquid_values = std::array::from_fn(|linear| LiquidId(u16::try_from(linear).unwrap()));
    let natural = NaturalBrick::from_array(&natural_values);
    let block = PaletteBrick::from_array(&block_values);
    let liquid = PaletteBrick::from_array(&liquid_values);
    assert_eq!(natural.heap_bytes(), BRICK_VOLUME / 8 + 31);
    assert_eq!(
        block.heap_bytes(),
        2 * size_of::<BlockId>() + BRICK_VOLUME / 8
    );
    assert_eq!(liquid.heap_bytes(), BRICK_VOLUME * size_of::<LiquidId>());
    let natural_position = BrickPosition::new(0).unwrap();
    let block_position = BrickPosition::new(31).unwrap();
    let liquid_position = BrickPosition::new(63).unwrap();
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
    editor.replace_natural_brick(natural_position, natural.clone());
    editor.replace_natural_brick(liquid_position, natural.clone());
    editor.replace_block_brick(block_position, block.clone());
    editor.replace_liquid_brick(liquid_position, liquid.clone());
    let source = editor.finish();
    let patch = ChunkPatch::from_chunk(&source, [1 | (1 << 63), 1 << 31, 1 << 63]);
    let expected_heap = 2 * (size_of::<NaturalBrick>() + natural.heap_bytes())
        + size_of::<PaletteBrick<BlockId>>()
        + block.heap_bytes()
        + size_of::<PaletteBrick<LiquidId>>()
        + liquid.heap_bytes();
    assert_eq!(patch.memory_usage().inline_bytes, size_of::<ChunkPatch>());
    assert_eq!(patch.memory_usage().heap_bytes, expected_heap);
    let copy = patch.clone();
    assert_eq!(copy.memory_usage(), patch.memory_usage());
    let result = patch.apply(&ChunkData::uniform(VoxelSample::AIR));
    assert_eq!(patch.memory_usage().heap_bytes, expected_heap);
    for local in BrickIndex::all() {
        assert_eq!(
            result
                .get(ChunkIndex::from_brick(natural_position, local))
                .natural,
            natural_values[local.linear()]
        );
        assert_eq!(
            result
                .get(ChunkIndex::from_brick(liquid_position, local))
                .natural,
            natural_values[local.linear()]
        );
        assert_eq!(
            result
                .get(ChunkIndex::from_brick(block_position, local))
                .block,
            block_values[local.linear()]
        );
        assert_eq!(
            result
                .get(ChunkIndex::from_brick(liquid_position, local))
                .liquid,
            liquid_values[local.linear()]
        );
    }
}

// 克隆调色板释放源编码的备用容量，预测按补丁实际保留的编码计费。
#[test]
fn patch_memory_quote_tracks_cloned_palette_capacity() {
    let first = BrickIndex::new(0).unwrap();
    let second = BrickIndex::new(1).unwrap();
    let position = BrickPosition::new(0).unwrap();
    let mut editor = ChunkData::uniform(VoxelSample::AIR).edit();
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
        PaletteBrick::uniform(LiquidId(0)).edited(&[(first, LiquidId(1)), (second, LiquidId(2))]),
    );
    let source = editor.finish();
    assert_eq!(
        ChunkPatch::from_chunk_memory_usage(&source, [1; 3]),
        ChunkPatch::from_chunk(&source, [1; 3]).memory_usage(),
    );
}

// 无分配预测与真实补丁在均匀、混合编码及各类空间掩码下逐项一致。
#[test]
fn patch_memory_quote_matches_air_uniform_and_mixed_payloads() {
    let air = ChunkData::uniform(VoxelSample::AIR);
    let uniform = ChunkData::uniform(VoxelSample {
        natural: NaturalSample::new(NaturalId(0), 144).unwrap(),
        block: BlockId(7),
        liquid: LiquidId(9),
    });
    let mixed = ChunkData::from_fn(|index| {
        let linear = index.linear();
        VoxelSample {
            natural: NaturalSample::new(NaturalId(0), if linear % 3 == 0 { 144 } else { 255 })
                .unwrap(),
            block: BlockId(u16::try_from(linear % 5).unwrap()),
            liquid: LiquidId(u16::try_from(linear % 7).unwrap()),
        }
    });
    let masks = [
        [0; 3],
        [1 | (1 << 63), 1 << 31, (1 << 7) | (1 << 63)],
        [u64::MAX; 3],
    ];

    for source in [&air, &uniform, &mixed] {
        for masks in masks {
            assert_eq!(
                ChunkPatch::from_chunk_memory_usage(source, masks),
                ChunkPatch::from_chunk(source, masks).memory_usage(),
                "masks={masks:?}",
            );
        }
    }
}
