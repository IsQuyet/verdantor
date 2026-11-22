use voxel::{BlockId, BrickView, ColumnId, PaletteBrick};

/// 占用摘要以 NONE 为零，编辑回空气后的 Mixed 编码也能直接证明全空。
pub(crate) fn brick_is_air(brick: &BrickView<'_, BlockId, PaletteBrick<BlockId>>) -> bool {
    match brick {
        BrickView::Uniform(block) => *block == BlockId::NONE,
        BrickView::Mixed(brick) => brick.mask().count() == 0,
    }
}

/// 闭整数格范围按 z/y/x 首触顺序枚举各 Brick 的第一个候选格，无额外分配。
pub(crate) fn brick_cells(lower: [i32; 3], upper: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    let edge = i32::from(voxel::BRICK_EDGE);
    let first = lower.map(|value| value.div_euclid(edge));
    let last = upper.map(|value| value.div_euclid(edge));
    (first[2]..=last[2]).flat_map(move |z| {
        (first[1]..=last[1]).flat_map(move |y| {
            (first[0]..=last[0])
                .map(move |x| std::array::from_fn(|axis| ([x, y, z][axis] * edge).max(lower[axis])))
        })
    })
}

#[cfg(test)]
mod tests {
    use voxel::{BRICK_VOLUME, BlockId, BrickIndex, BrickView, ColumnId, IdEncoding, PaletteBrick};

    use super::{brick_cells, brick_is_air};

    // Brick 枚举与逐格 z/y/x 扫描的首次触及代表逐项一致，包含负坐标与跨块边界。
    #[test]
    fn brick_cells_match_first_touch_order_of_the_original_cell_scan() {
        for (lower, upper) in [
            ([-1; 3], [space::CHUNK_EDGE_I32; 3]),
            ([7, 8, 15], [8, 16, 16]),
            ([4; 3], [4; 3]),
        ] {
            let mut seen = std::collections::BTreeSet::new();
            let mut reference = Vec::new();
            for z in lower[2]..=upper[2] {
                for y in lower[1]..=upper[1] {
                    for x in lower[0]..=upper[0] {
                        let cell = [x, y, z];
                        if seen.insert(
                            cell.map(|value| value.div_euclid(i32::from(voxel::BRICK_EDGE))),
                        ) {
                            reference.push(cell);
                        }
                    }
                }
            }
            assert_eq!(brick_cells(lower, upper).collect::<Vec<_>>(), reference);
        }
    }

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
