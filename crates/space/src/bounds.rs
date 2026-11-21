use std::iter::FusedIterator;

use crate::{
    ChunkRange, Coord, MAX_REGION_LEVEL, RegionId, SpaceError, WorldPos, region::check_level,
};

/// 同一空间内的非空格子盒，最小、最大端点都包含在内。
///
/// 使用包含端点，使最后一格位于 `i64::MAX` 的查询也可直接表达。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoxelBox {
    min: WorldPos,
    max: [Coord; 3],
}

impl VoxelBox {
    /// 由最小格和最大格构造查询盒。
    ///
    /// # Errors
    ///
    /// 两端空间不同时返回 [`SpaceError::SpaceMismatch`]，
    /// 任一轴最小值大于最大值时返回 [`SpaceError::InvertedBounds`]。
    pub fn new(min: WorldPos, max_inclusive: WorldPos) -> Result<Self, SpaceError> {
        if min.space != max_inclusive.space {
            return Err(SpaceError::SpaceMismatch);
        }
        if min
            .coords
            .iter()
            .zip(max_inclusive.coords)
            .any(|(&low, high)| low > high)
        {
            return Err(SpaceError::InvertedBounds);
        }
        Ok(Self {
            min,
            max: max_inclusive.coords,
        })
    }

    /// 查询盒包含的最小格位置。
    #[must_use]
    pub const fn min(self) -> WorldPos {
        self.min
    }

    /// 查询盒包含的最大格位置。
    #[must_use]
    pub const fn max_inclusive(self) -> WorldPos {
        WorldPos::new(self.min.space, self.max)
    }

    /// 判断格子是否位于盒内，不同空间的位置不在盒内。
    #[must_use]
    pub fn contains(self, pos: WorldPos) -> bool {
        pos.space == self.min.space
            && pos
                .coords
                .into_iter()
                .zip(self.min.coords)
                .zip(self.max)
                .all(|((value, low), high)| low <= value && value <= high)
    }

    /// 按指定层级惰性枚举所有与盒相交的区域，X 方向变化最快。
    ///
    /// 不枚举格子，也不分配区域数组。区域数量可能很大，调用方按需迭代。
    ///
    /// # Errors
    ///
    /// 层级大于 L63 时返回 [`SpaceError::InvalidLevel`]。
    pub fn cover_at_level(self, level: u8) -> Result<RegionCover, SpaceError> {
        check_level(level)?;
        Ok(self.cover_at_valid_level(level))
    }

    /// 选择边长不小于盒子最长边的最小层级，得到最多八个区域。
    ///
    /// 最长边超过 L63 边长时使用 L63，世界每轴的两个半区仍能覆盖整个盒子。
    /// 跨零点的范围不要求存在一个共同父区域。
    ///
    /// ```
    /// use space::{SpaceId, VoxelBox, WorldPos};
    /// let bounds = VoxelBox::new(
    ///     WorldPos::new(SpaceId(0), [-1; 3]),
    ///     WorldPos::new(SpaceId(0), [0; 3]),
    /// )?;
    /// assert_eq!(bounds.bounded_cover().count(), 8);
    /// # Ok::<(), space::SpaceError>(())
    /// ```
    #[must_use]
    pub fn bounded_cover(self) -> RegionCover {
        let longest = self
            .min
            .coords
            .into_iter()
            .zip(self.max)
            .map(|(low, high)| (i128::from(high) - i128::from(low) + 1).unsigned_abs())
            .fold(1, u128::max);
        let mut level = 0;
        while level < MAX_REGION_LEVEL && (1_u128 << level) < longest {
            level += 1;
        }
        self.cover_at_valid_level(level)
    }

    fn cover_at_valid_level(self, level: u8) -> RegionCover {
        RegionCover {
            bounds: self,
            level,
            next: Some(self.min),
        }
    }
}

impl From<RegionId> for VoxelBox {
    fn from(region: RegionId) -> Self {
        Self {
            min: region.min(),
            max: region.max_inclusive().coords,
        }
    }
}

impl From<&ChunkRange> for VoxelBox {
    fn from(range: &ChunkRange) -> Self {
        let min = RegionId::from(range.min());
        let max = RegionId::from(range.max_inclusive());
        Self {
            min: min.min(),
            max: max.max_inclusive().coords,
        }
    }
}

/// 一个查询盒在同一层级上的区域迭代器。
///
/// 不持有世界数据，逐区域计算下一项。即使整个可寻址世界的 L0 覆盖也不预先分配。
#[derive(Debug, Clone)]
pub struct RegionCover {
    bounds: VoxelBox,
    level: u8,
    next: Option<WorldPos>,
}

impl Iterator for RegionCover {
    type Item = RegionId;

    fn next(&mut self) -> Option<Self::Item> {
        let mut next = self.next?;
        let region = RegionId::containing_at_level(next, self.level);
        for (axis, end) in region.max_inclusive().coords.into_iter().enumerate() {
            if end < self.bounds.max[axis] {
                self.next = end.checked_add(1).map(|value| {
                    next.coords[axis] = value;
                    next
                });
                return Some(region);
            }
            next.coords[axis] = self.bounds.min.coords[axis];
        }
        self.next = None;
        Some(region)
    }
}

impl FusedIterator for RegionCover {}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use proptest::prelude::*;

    use crate::SpaceId;

    use super::*;

    // 不同空间或反向端点不能构成盒子。
    #[test]
    fn bounds_reject_different_spaces_and_inverted_endpoints() {
        let zero = WorldPos::new(SpaceId(0), [0; 3]);
        assert_eq!(
            VoxelBox::new(zero, WorldPos::new(SpaceId(1), [0; 3])),
            Err(SpaceError::SpaceMismatch)
        );
        for axis in 0..3 {
            let mut max = zero;
            max.coords[axis] = -1;
            assert_eq!(VoxelBox::new(zero, max), Err(SpaceError::InvertedBounds));
        }
    }

    // 整个世界由八个最高层级区域覆盖。
    #[test]
    fn eight_top_level_regions_cover_the_entire_world() {
        let bounds = VoxelBox::new(
            WorldPos::new(SpaceId(0), [i64::MIN; 3]),
            WorldPos::new(SpaceId(0), [i64::MAX; 3]),
        )
        .unwrap();
        let regions: Vec<_> = bounds.bounded_cover().collect();
        assert_eq!(regions.len(), 8);
        assert!(
            regions
                .iter()
                .all(|region| region.level() == MAX_REGION_LEVEL)
        );
        for x in [i64::MIN, -1, 0, i64::MAX] {
            for y in [i64::MIN, -1, 0, i64::MAX] {
                for z in [i64::MIN, -1, 0, i64::MAX] {
                    let pos = WorldPos::new(SpaceId(0), [x, y, z]);
                    assert_eq!(
                        regions.iter().filter(|region| region.contains(pos)).count(),
                        1
                    );
                }
            }
        }
    }

    // 已对齐的盒子不多覆盖相邻区域。
    #[test]
    fn aligned_bounds_do_not_cover_adjacent_regions() {
        for level in 0..=MAX_REGION_LEVEL {
            for coords in [[-1; 3], [0; 3]] {
                let region = RegionId::new(SpaceId(0), level, coords).unwrap();
                let bounds = VoxelBox::from(region);
                assert_eq!(
                    bounds.cover_at_level(level).unwrap().collect::<Vec<_>>(),
                    [region]
                );
                assert_eq!(bounds.bounded_cover().collect::<Vec<_>>(), [region]);
            }
        }
    }

    // 正边界的单格迭代结束不溢出。
    #[test]
    fn single_voxel_iteration_terminates_at_the_positive_world_boundary() {
        let pos = WorldPos::new(SpaceId(0), [i64::MAX; 3]);
        let bounds = VoxelBox::new(pos, pos).unwrap();
        for level in 0..=MAX_REGION_LEVEL {
            let mut cover = bounds.cover_at_level(level).unwrap();
            assert_eq!(
                cover.next(),
                Some(RegionId::containing(pos, level).unwrap())
            );
            assert_eq!(cover.next(), None);
            assert_eq!(cover.next(), None);
        }
        assert_eq!(
            bounds.cover_at_level(64).unwrap_err(),
            SpaceError::InvalidLevel(64)
        );
    }

    // 极大覆盖可以只取前几项。
    #[test]
    fn large_region_covers_remain_lazy() {
        let min = WorldPos::new(SpaceId(0), [i64::MIN; 3]);
        let max = WorldPos::new(SpaceId(0), [i64::MAX; 3]);
        let bounds = VoxelBox::new(min, max).unwrap();
        let first: Vec<_> = bounds.cover_at_level(0).unwrap().take(3).collect();
        assert_eq!(first.len(), 3);
        for (index, region) in (0_i64..).zip(first) {
            assert_eq!(region.min(), min.checked_offset([index, 0, 0]).unwrap());
        }
    }

    // 世界两端的小盒子在每个层级都不漏格。
    #[test]
    fn small_boundary_boxes_are_fully_covered_at_every_level() {
        for low in [i64::MIN, i64::MAX - 1] {
            let min = WorldPos::new(SpaceId(0), [low; 3]);
            let max = min.checked_offset([1; 3]).unwrap();
            let bounds = VoxelBox::new(min, max).unwrap();
            for level in 0..=MAX_REGION_LEVEL {
                let regions: Vec<_> = bounds.cover_at_level(level).unwrap().collect();
                assert_eq!(regions.len(), if level == 0 { 8 } else { 1 });
                for index in 0..8 {
                    let offset = std::array::from_fn(|axis| (index >> axis) & 1);
                    let pos = min.checked_offset(offset).unwrap();
                    assert_eq!(
                        regions.iter().filter(|region| region.contains(pos)).count(),
                        1
                    );
                }
            }
        }
    }

    // 区域覆盖按先横行再切片的顺序迭代。
    #[test]
    fn region_cover_iterates_x_before_y_and_z() {
        let min = WorldPos::new(SpaceId(0), [0; 3]);
        let max = WorldPos::new(SpaceId(0), [1; 3]);
        let bounds = VoxelBox::new(min, max).unwrap();
        for (index, region) in (0_i64..).zip(bounds.cover_at_level(0).unwrap()) {
            assert_eq!(
                region.coords(),
                [index & 1, (index >> 1) & 1, (index >> 2) & 1]
            );
        }
    }

    proptest! {
        // 区域覆盖与逐格穷举一致。
        #[test]
        fn region_cover_matches_exhaustive_voxel_enumeration(
            min in prop::array::uniform3(-20_i64..20),
            size in prop::array::uniform3(1_i64..10),
            level in 0_u8..6,
            space in any::<u32>(),
        ) {
            check_region_cover_matches_exhaustive_voxel_enumeration(min, size, level, space)?;
        }

        // 任意两端点的有界覆盖都不超过八块。
        #[test]
        fn bounded_cover_never_exceeds_eight_regions(
            a in any::<[i64; 3]>(),
            b in any::<[i64; 3]>(),
        ) {
            check_bounded_cover_never_exceeds_eight_regions(a, b)?;
        }
    }

    fn check_region_cover_matches_exhaustive_voxel_enumeration(
        min: [i64; 3],
        size: [i64; 3],
        level: u8,
        space: u32,
    ) -> proptest::test_runner::TestCaseResult {
        let min = WorldPos::new(SpaceId(space), min);
        let max = min.checked_offset(size.map(|value| value - 1)).unwrap();
        let bounds = VoxelBox::new(min, max).unwrap();
        let actual: Vec<_> = bounds.cover_at_level(level).unwrap().collect();
        let bounded: Vec<_> = bounds.bounded_cover().collect();
        prop_assert!(bounded.len() <= 8);
        let mut expected = HashSet::new();
        for x in min.coords[0]..=max.coords[0] {
            for y in min.coords[1]..=max.coords[1] {
                for z in min.coords[2]..=max.coords[2] {
                    let pos = WorldPos::new(min.space, [x, y, z]);
                    expected.insert(RegionId::containing(pos, level).unwrap());
                    prop_assert_eq!(
                        bounded.iter().filter(|region| region.contains(pos)).count(),
                        1
                    );
                }
            }
        }
        let unique: HashSet<_> = actual.iter().copied().collect();
        prop_assert_eq!(actual.len(), unique.len());
        prop_assert_eq!(unique, expected);
        prop_assert!(bounds.contains(min));
        prop_assert!(bounds.contains(max));
        prop_assert!(!bounds.contains(WorldPos::new(SpaceId(space.wrapping_add(1)), min.coords)));
        Ok(())
    }

    fn check_bounded_cover_never_exceeds_eight_regions(
        a: [i64; 3],
        b: [i64; 3],
    ) -> proptest::test_runner::TestCaseResult {
        let min = std::array::from_fn(|axis| a[axis].min(b[axis]));
        let max = std::array::from_fn(|axis| a[axis].max(b[axis]));
        let bounds = VoxelBox::new(
            WorldPos::new(SpaceId(0), min),
            WorldPos::new(SpaceId(0), max),
        )
        .unwrap();
        let cover: Vec<_> = bounds.bounded_cover().collect();
        prop_assert!(cover.len() <= 8);
        for coords in [a, b, min, max] {
            let pos = WorldPos::new(SpaceId(0), coords);
            prop_assert_eq!(
                cover.iter().filter(|region| region.contains(pos)).count(),
                1
            );
        }
        Ok(())
    }
}
