use crate::{Coord, SpaceError, SpaceId, WorldPos};

/// 最小的体素格层级。
pub const VOXEL_LEVEL: u8 = 0;
/// Brick 层级，边长为 8 格。
pub const BRICK_LEVEL: u8 = 3;
/// Chunk 层级，边长为 32 格。
pub const CHUNK_LEVEL: u8 = 5;
/// Sector 层级，边长为 1024 格。
pub const SECTOR_LEVEL: u8 = 10;
/// 完整位于可寻址世界中的最高区域层级。
pub const MAX_REGION_LEVEL: u8 = 63;

/// 原点对齐的二倍层级区域。
///
/// L`n` 区域每轴覆盖 `2^n` 个格子。区域编号按向下取整划分，
/// 因此坐标 -1 在任意层级都属于编号 -1 的区域。
/// 构造时拒绝超出世界的区域，已构造区域的两个包含端点始终可表示为 `i64`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegionId {
    space: SpaceId,
    level: u8,
    min: [Coord; 3],
}

impl RegionId {
    /// 由空间、层级和该层级的区域编号构造区域。
    ///
    /// # Errors
    ///
    /// 层级大于 L63 时返回 [`SpaceError::InvalidLevel`]。
    /// 区域编号指向可寻址世界之外时返回 [`SpaceError::RegionOutsideWorld`]。
    pub fn new(space: SpaceId, level: u8, coords: [Coord; 3]) -> Result<Self, SpaceError> {
        check_level(level)?;
        let edge = 1_i128 << level;
        let mut min = [0; 3];
        for (value, coord) in min.iter_mut().zip(coords) {
            *value = i64::try_from(i128::from(coord) * edge)
                .map_err(|_| SpaceError::RegionOutsideWorld)?;
        }
        Ok(Self { space, level, min })
    }

    /// 求包含指定格子的同级区域。
    ///
    /// # Errors
    ///
    /// 层级大于 L63 时返回 [`SpaceError::InvalidLevel`]。
    ///
    /// ```
    /// use space::{RegionId, SpaceId, WorldPos};
    /// let region = RegionId::containing(WorldPos::new(SpaceId(1), [-1, -8, -9]), 3)?;
    /// assert_eq!(region.coords(), [-1, -1, -2]);
    /// assert_eq!(region.min().coords, [-8, -8, -16]);
    /// # Ok::<(), space::SpaceError>(())
    /// ```
    pub fn containing(pos: WorldPos, level: u8) -> Result<Self, SpaceError> {
        check_level(level)?;
        Ok(Self::containing_at_level(pos, level))
    }

    pub(crate) fn containing_at_level(pos: WorldPos, level: u8) -> Self {
        let suffix = i64::MAX >> (MAX_REGION_LEVEL - level);
        Self {
            space: pos.space,
            level,
            min: pos.coords.map(|coord| coord & !suffix),
        }
    }

    /// 区域所属的空间。
    #[must_use]
    pub const fn space(self) -> SpaceId {
        self.space
    }

    /// 区域层级，范围为 0 到 63。
    #[must_use]
    pub const fn level(self) -> u8 {
        self.level
    }

    /// 该层级下的 X、Y、Z 区域编号，不是 L0 格坐标。
    #[must_use]
    pub fn coords(self) -> [Coord; 3] {
        self.min.map(|coord| coord >> self.level)
    }

    /// 区域包含的最小格位置。
    #[must_use]
    pub const fn min(self) -> WorldPos {
        WorldPos::new(self.space, self.min)
    }

    /// 区域包含的最大格位置。
    ///
    /// 使用包含端点，避免最高正向区域的排他上界 `i64::MAX + 1` 无法表示。
    #[must_use]
    pub fn max_inclusive(self) -> WorldPos {
        let suffix = i64::MAX >> (MAX_REGION_LEVEL - self.level);
        WorldPos::new(self.space, self.min.map(|coord| coord | suffix))
    }

    /// 判断格子是否属于本区域，不同空间的位置不属于本区域。
    #[must_use]
    pub fn contains(self, pos: WorldPos) -> bool {
        self.space == pos.space && Self::containing_at_level(pos, self.level) == self
    }

    /// 求上一级父区域。
    ///
    /// # Errors
    ///
    /// L63 区域返回 [`SpaceError::NoParent`]，不构造世界之外的更高层级。
    pub fn parent(self) -> Result<Self, SpaceError> {
        if self.level == MAX_REGION_LEVEL {
            return Err(SpaceError::NoParent);
        }
        Ok(Self::containing_at_level(self.min(), self.level + 1))
    }

    /// 求指定子区域，索引的低三位分别选择 X、Y、Z 方向的上半区。
    ///
    /// # Errors
    ///
    /// 索引大于 7 时返回 [`SpaceError::InvalidChildIndex`]。
    /// L0 区域返回 [`SpaceError::NoChildren`]。
    pub fn child(self, index: u8) -> Result<Self, SpaceError> {
        if index >= 8 {
            return Err(SpaceError::InvalidChildIndex(index));
        }
        if self.level == VOXEL_LEVEL {
            return Err(SpaceError::NoChildren);
        }
        let level = self.level - 1;
        let edge = 1_i64 << level;
        let offset = std::array::from_fn(|axis| if index & (1 << axis) == 0 { 0 } else { edge });
        let min = self.min().checked_offset(offset)?;
        Ok(Self::containing_at_level(min, level))
    }

    /// 按子区域索引顺序取得全部八个子区域，不分配堆内存。
    ///
    /// # Errors
    ///
    /// L0 区域返回 [`SpaceError::NoChildren`]。
    pub fn children(self) -> Result<[Self; 8], SpaceError> {
        let mut children = [self; 8];
        for (index, child) in (0..8).zip(&mut children) {
            *child = self.child(index)?;
        }
        Ok(children)
    }

    /// 按区域编号偏移，保持空间与层级不变。
    ///
    /// 六个面邻居分别使用 `[±1, 0, 0]`、`[0, ±1, 0]`、`[0, 0, ±1]`，
    /// 偏移量的单位是本层级区域，不是格子。
    ///
    /// # Errors
    ///
    /// 编号加法溢出时返回 [`SpaceError::CoordinateOverflow`]，
    /// 偏移后的区域位于世界外时返回 [`SpaceError::RegionOutsideWorld`]。
    pub fn checked_offset(self, offset: [Coord; 3]) -> Result<Self, SpaceError> {
        let coords = WorldPos::new(self.space, self.coords())
            .checked_offset(offset)?
            .coords;
        Self::new(self.space, self.level, coords)
    }
}

pub(crate) fn check_level(level: u8) -> Result<(), SpaceError> {
    if level > MAX_REGION_LEVEL {
        Err(SpaceError::InvalidLevel(level))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    // 负坐标按向下取整归属区域。
    #[test]
    fn negative_coordinates_use_floor_division_for_region_membership() {
        let region =
            RegionId::containing(WorldPos::new(SpaceId(3), [-1, -8, -9]), BRICK_LEVEL).unwrap();
        assert_eq!(region.coords(), [-1, -1, -2]);
        assert_eq!(region.min().coords, [-8, -8, -16]);
        assert_eq!(region.max_inclusive().coords, [-1, -1, -9]);
    }

    // 最高层级两侧的边界都完整可表示。
    #[test]
    fn top_level_regions_preserve_both_world_boundaries() {
        let negative = RegionId::new(SpaceId(0), MAX_REGION_LEVEL, [-1; 3]).unwrap();
        let positive = RegionId::new(SpaceId(0), MAX_REGION_LEVEL, [0; 3]).unwrap();
        assert_eq!(negative.min().coords, [i64::MIN; 3]);
        assert_eq!(negative.max_inclusive().coords, [-1; 3]);
        assert_eq!(positive.min().coords, [0; 3]);
        assert_eq!(positive.max_inclusive().coords, [i64::MAX; 3]);
        assert_eq!(negative.parent(), Err(SpaceError::NoParent));
        assert_eq!(positive.parent(), Err(SpaceError::NoParent));
    }

    // 只拒绝越界的层级和区域编号。
    #[test]
    fn region_construction_rejects_invalid_levels_and_out_of_range_coordinates() {
        for level in [64, 255] {
            assert_eq!(
                RegionId::new(SpaceId(0), level, [0; 3]),
                Err(SpaceError::InvalidLevel(level))
            );
            assert_eq!(
                RegionId::containing(WorldPos::new(SpaceId(0), [0; 3]), level),
                Err(SpaceError::InvalidLevel(level))
            );
        }
        for level in 1..=MAX_REGION_LEVEL {
            for axis in 0..3 {
                for outside in [(i64::MIN >> level) - 1, (i64::MAX >> level) + 1] {
                    let mut coords = [0; 3];
                    coords[axis] = outside;
                    assert_eq!(
                        RegionId::new(SpaceId(0), level, coords),
                        Err(SpaceError::RegionOutsideWorld)
                    );
                }
            }
        }
    }

    // 边界区域没有越过世界的邻居。
    #[test]
    fn boundary_regions_reject_neighbors_outside_the_world() {
        for level in 0..=MAX_REGION_LEVEL {
            for axis in 0..3 {
                for (edge, step) in [(i64::MIN, -1), (i64::MAX, 1)] {
                    let mut pos = WorldPos::new(SpaceId(0), [0; 3]);
                    pos.coords[axis] = edge;
                    let region = RegionId::containing(pos, level).unwrap();
                    let mut offset = [0; 3];
                    offset[axis] = step;
                    assert!(region.checked_offset(offset).is_err());
                    offset[axis] = -step;
                    assert!(region.checked_offset(offset).is_ok());
                }
            }
        }
    }

    // 子区域索引和最小层级有明确错误。
    #[test]
    fn child_queries_report_invalid_indices_and_leaf_regions() {
        let voxel = RegionId::new(SpaceId(0), 0, [0; 3]).unwrap();
        assert_eq!(voxel.child(0), Err(SpaceError::NoChildren));
        assert_eq!(voxel.children(), Err(SpaceError::NoChildren));
        assert_eq!(voxel.child(8), Err(SpaceError::InvalidChildIndex(8)));
    }

    // 原点两侧始终没有共同父区域。
    #[test]
    fn regions_on_opposite_sides_of_zero_have_no_common_parent() {
        let mut negative = RegionId::new(SpaceId(0), 0, [-1; 3]).unwrap();
        let mut positive = RegionId::new(SpaceId(0), 0, [0; 3]).unwrap();
        for _ in 0..MAX_REGION_LEVEL {
            negative = negative.parent().unwrap();
            positive = positive.parent().unwrap();
            assert_ne!(negative, positive);
        }
    }

    proptest! {
        // 区域端点与宽整数的半开公式一致。
        #[test]
        fn region_endpoints_match_wide_integer_half_open_bounds(
            coords in any::<[i64; 3]>(),
            space in any::<u32>(),
            level in 0_u8..=MAX_REGION_LEVEL,
        ) {
            check_region_endpoints_match_wide_integer_half_open_bounds(coords, space, level)?;
        }

        // 八个子区域不重叠并完整划分父区域。
        #[test]
        fn eight_children_partition_the_parent_without_overlap(
            coords in any::<[i64; 3]>(),
            level in 1_u8..=MAX_REGION_LEVEL,
        ) {
            check_eight_children_partition_the_parent_without_overlap(coords, level)?;
        }

        // 邻接计算按真实世界边界拒绝越界。
        #[test]
        fn region_offsets_reject_neighbors_outside_world_bounds(
            coords in any::<[i64; 3]>(),
            offset in any::<[i64; 3]>(),
            level in 0_u8..=MAX_REGION_LEVEL,
        ) {
            check_region_offsets_reject_neighbors_outside_world_bounds(coords, offset, level)?;
        }
    }

    fn check_region_endpoints_match_wide_integer_half_open_bounds(
        coords: [i64; 3],
        space: u32,
        level: u8,
    ) -> proptest::test_runner::TestCaseResult {
        let pos = WorldPos::new(SpaceId(space), coords);
        let region = RegionId::containing(pos, level).unwrap();
        let edge = 1_i128 << level;
        for (axis, coord) in coords.into_iter().enumerate() {
            let index = i128::from(coord).div_euclid(edge);
            prop_assert_eq!(i128::from(region.coords()[axis]), index);
            prop_assert_eq!(i128::from(region.min().coords[axis]), index * edge);
            prop_assert_eq!(
                i128::from(region.max_inclusive().coords[axis]),
                (index + 1) * edge - 1
            );
        }
        prop_assert!(region.contains(pos));
        prop_assert_eq!(
            RegionId::new(SpaceId(space), level, region.coords()).unwrap(),
            region
        );
        prop_assert!(!region.contains(WorldPos::new(SpaceId(space.wrapping_add(1)), coords)));
        Ok(())
    }

    fn check_eight_children_partition_the_parent_without_overlap(
        coords: [i64; 3],
        level: u8,
    ) -> proptest::test_runner::TestCaseResult {
        let parent = RegionId::containing(WorldPos::new(SpaceId(2), coords), level).unwrap();
        let children = parent.children().unwrap();
        for (index, child) in children.iter().enumerate() {
            prop_assert_eq!(child.parent().unwrap(), parent);
            prop_assert!(parent.contains(child.min()));
            prop_assert!(parent.contains(child.max_inclusive()));
            for axis in 0..3 {
                let half = 1_i128 << (level - 1);
                let offset = if index & (1 << axis) == 0 { 0 } else { half };
                prop_assert_eq!(
                    i128::from(child.min().coords[axis]),
                    i128::from(parent.min().coords[axis]) + offset
                );
            }
            for other in &children[index + 1..] {
                prop_assert_ne!(child, other);
                prop_assert!(!child.contains(other.min()));
            }
        }
        Ok(())
    }

    fn check_region_offsets_reject_neighbors_outside_world_bounds(
        coords: [i64; 3],
        offset: [i64; 3],
        level: u8,
    ) -> proptest::test_runner::TestCaseResult {
        let region = RegionId::containing(WorldPos::new(SpaceId(0), coords), level).unwrap();
        let expected: [i128; 3] = std::array::from_fn(|axis| {
            i128::from(region.coords()[axis]) + i128::from(offset[axis])
        });
        let fits = expected.iter().all(|&coord| {
            coord >= i128::from(i64::MIN >> level) && coord <= i128::from(i64::MAX >> level)
        });
        let result = region.checked_offset(offset);
        prop_assert_eq!(result.is_ok(), fits);
        if let Ok(neighbor) = result {
            prop_assert_eq!(neighbor.coords().map(i128::from), expected);
            prop_assert_eq!(neighbor.level(), region.level());
            prop_assert_eq!(neighbor.space(), region.space());
        }
        Ok(())
    }
}
