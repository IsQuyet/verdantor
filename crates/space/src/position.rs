use crate::SpaceError;

/// 一个 L0 格的物理边长，渲染和物理适配器共用，核心空间仍以格为单位。
pub const CELL_EDGE_METERS: f64 = 0.5;

/// 全局格坐标，一格边长为 0.5 m，Y 轴向上。
pub type Coord = i64;

/// 世界内空间的持久编号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpaceId(pub u32);

/// 精确世界位置，坐标单位是 L0 格，不包含格内偏移。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WorldPos {
    /// 位置所属的空间。
    pub space: SpaceId,
    /// X、Y、Z 三轴的全局格坐标。
    pub coords: [Coord; 3],
}

impl WorldPos {
    /// 由空间编号与格坐标构造位置。
    #[must_use]
    pub const fn new(space: SpaceId, coords: [Coord; 3]) -> Self {
        Self { space, coords }
    }

    /// 按格偏移位置，不改变空间编号。
    ///
    /// # Errors
    ///
    /// 任一轴越过世界边界时返回 [`SpaceError::CoordinateOverflow`]。
    ///
    /// ```
    /// use space::{SpaceId, WorldPos};
    /// let pos = WorldPos::new(SpaceId(1), [-1, 0, 31]);
    /// assert_eq!(pos.checked_offset([1, 0, 1])?.coords, [0, 0, 32]);
    /// # Ok::<(), space::SpaceError>(())
    /// ```
    pub fn checked_offset(self, offset: [Coord; 3]) -> Result<Self, SpaceError> {
        let mut coords = self.coords;
        for (coord, delta) in coords.iter_mut().zip(offset) {
            *coord = coord
                .checked_add(delta)
                .ok_or(SpaceError::CoordinateOverflow)?;
        }
        Ok(Self::new(self.space, coords))
    }

    /// 求本位置相对 `origin` 的格偏移。
    ///
    /// # Errors
    ///
    /// 空间不同时返回 [`SpaceError::SpaceMismatch`]，差值超出 `i64` 时返回
    /// [`SpaceError::CoordinateOverflow`]。
    pub fn checked_delta_from(self, origin: Self) -> Result<[Coord; 3], SpaceError> {
        if self.space != origin.space {
            return Err(SpaceError::SpaceMismatch);
        }
        let mut delta = self.coords;
        for (value, base) in delta.iter_mut().zip(origin.coords) {
            *value = value
                .checked_sub(base)
                .ok_or(SpaceError::CoordinateOverflow)?;
        }
        Ok(delta)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    // 同坐标的不同空间不是同一位置。
    #[test]
    fn equal_coordinates_in_different_spaces_are_distinct_positions() {
        assert_ne!(
            WorldPos::new(SpaceId(0), [0; 3]),
            WorldPos::new(SpaceId(1), [0; 3])
        );
    }

    // 每一轴的正负越界都被拒绝。
    #[test]
    fn coordinate_offsets_reject_overflow_on_every_axis() {
        for axis in 0..3 {
            for (edge, step) in [(i64::MIN, -1), (i64::MAX, 1)] {
                let mut coords = [0; 3];
                let mut offset = [0; 3];
                coords[axis] = edge;
                offset[axis] = step;
                assert_eq!(
                    WorldPos::new(SpaceId(0), coords).checked_offset(offset),
                    Err(SpaceError::CoordinateOverflow)
                );
            }
        }
    }

    // 不同空间不能直接求偏移。
    #[test]
    fn coordinate_deltas_reject_different_spaces() {
        assert_eq!(
            WorldPos::new(SpaceId(0), [0; 3]).checked_delta_from(WorldPos::new(SpaceId(1), [0; 3])),
            Err(SpaceError::SpaceMismatch)
        );
    }

    // 极远两点的差值不回绕。
    #[test]
    fn world_spanning_coordinate_deltas_do_not_wrap() {
        let low = WorldPos::new(SpaceId(0), [i64::MIN; 3]);
        let high = WorldPos::new(SpaceId(0), [i64::MAX; 3]);
        assert_eq!(
            high.checked_delta_from(low),
            Err(SpaceError::CoordinateOverflow)
        );
        assert_eq!(
            low.checked_delta_from(high),
            Err(SpaceError::CoordinateOverflow)
        );
    }

    proptest! {
        // 偏移结果与宽整数计算一致。
        #[test]
        fn coordinate_offsets_match_wide_integer_arithmetic(
            coords in any::<[i64; 3]>(),
            offset in any::<[i64; 3]>(),
            space in any::<u32>(),
        ) {
            check_coordinate_offsets_match_wide_integer_arithmetic(coords, offset, space)?;
        }

        // 差值结果与宽整数计算一致。
        #[test]
        fn coordinate_deltas_match_wide_integer_arithmetic(
            coords in any::<[i64; 3]>(),
            origin in any::<[i64; 3]>(),
        ) {
            check_coordinate_deltas_match_wide_integer_arithmetic(coords, origin)?;
        }
    }

    fn check_coordinate_offsets_match_wide_integer_arithmetic(
        coords: [i64; 3],
        offset: [i64; 3],
        space: u32,
    ) -> proptest::test_runner::TestCaseResult {
        let expected: [i128; 3] =
            std::array::from_fn(|axis| i128::from(coords[axis]) + i128::from(offset[axis]));
        let fits = expected.iter().all(|&value| i64::try_from(value).is_ok());
        let result = WorldPos::new(SpaceId(space), coords).checked_offset(offset);
        prop_assert_eq!(result.is_ok(), fits);
        if let Ok(pos) = result {
            prop_assert_eq!(pos.space, SpaceId(space));
            prop_assert_eq!(pos.coords.map(i128::from), expected);
        }
        Ok(())
    }

    fn check_coordinate_deltas_match_wide_integer_arithmetic(
        coords: [i64; 3],
        origin: [i64; 3],
    ) -> proptest::test_runner::TestCaseResult {
        let expected: [i128; 3] =
            std::array::from_fn(|axis| i128::from(coords[axis]) - i128::from(origin[axis]));
        let fits = expected.iter().all(|&value| i64::try_from(value).is_ok());
        let result =
            WorldPos::new(SpaceId(0), coords).checked_delta_from(WorldPos::new(SpaceId(0), origin));
        prop_assert_eq!(result.is_ok(), fits);
        if let Ok(delta) = result {
            prop_assert_eq!(delta.map(i128::from), expected);
        }
        Ok(())
    }
}
