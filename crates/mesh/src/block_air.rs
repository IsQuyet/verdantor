use voxel::{BlockId, BrickView, ColumnId, PaletteBrick};

/// 占用摘要以 NONE 为零，编辑回空气后的 Mixed 编码也能直接证明全空。
pub(crate) fn brick_is_air(brick: &BrickView<'_, BlockId, PaletteBrick<BlockId>>) -> bool {
    match brick {
        BrickView::Uniform(block) => *block == BlockId::NONE,
        BrickView::Mixed(brick) => brick.mask().count() == 0,
    }
}

#[cfg(test)]
mod tests {
    use voxel::{BRICK_VOLUME, BlockId, BrickIndex, BrickView, ColumnId, IdEncoding, PaletteBrick};

    use super::brick_is_air;

    // Uniform、Palette、Direct 共用实际占用摘要，未整理的全空气编码仍可证明。
    #[test]
    fn all_encodings_use_actual_occupancy_including_uncompacted_air() {
        assert!(brick_is_air(&BrickView::Uniform(BlockId::NONE)));
        assert!(!brick_is_air(&BrickView::Uniform(BlockId(1))));
        let edits = BrickIndex::all()
            .map(|index| (index, BlockId::NONE))
            .collect::<Vec<_>>();
        for direct in [false, true] {
            let values: [BlockId; BRICK_VOLUME] = std::array::from_fn(|index| {
                BlockId(u16::try_from(if direct { index } else { index % 2 }).unwrap())
            });
            let brick = PaletteBrick::from_array(&values);
            assert!(!brick_is_air(&BrickView::Mixed(&brick)));
            let air = brick.edited(&edits);
            assert!(matches!(
                (direct, air.encoding()),
                (true, IdEncoding::Direct) | (false, IdEncoding::Palette { .. })
            ));
            assert!(brick_is_air(&BrickView::Mixed(&air)));
            let occupied = air.edited(&[(BrickIndex::all().last().unwrap(), BlockId(1))]);
            assert!(!brick_is_air(&BrickView::Mixed(&occupied)));
        }
    }
}
