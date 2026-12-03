use crate::{ChunkKey, Coord, SpaceError, WorldPos};

/// 对三个坐标分别向下取整，并在结果超出 `i32` 时拒绝转换。
///
/// # Errors
///
/// 任一坐标取整后非有限或超出 `i32` 范围时返回 [`SpaceError::LocalOutOfRange`]。
pub fn floor_to_i32(coords: [f64; 3]) -> Result<[i32; 3], SpaceError> {
    let floored = coords.map(f64::floor);
    if floored.iter().any(|value| {
        !value.is_finite() || *value < f64::from(i32::MIN) || *value > f64::from(i32::MAX)
    }) {
        return Err(SpaceError::LocalOutOfRange);
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "分量已经取整并已核对 i32 范围"
    )]
    Ok(floored.map(|value| value as i32))
}

/// 某个参考系内的格坐标，单位是 L0 格。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalVoxel(pub [i32; 3]);

/// 某个参考系内的 Chunk 编号，单位是 Chunk。
///
/// 全局 Chunk 身份必须经过 [`Frame::to_local_chunk`] 转换，不能直接混用。
///
/// ```compile_fail
/// use space::{ChunkKey, LocalChunk, SpaceId, WorldPos};
/// let key = ChunkKey::containing(WorldPos::new(SpaceId(0), [0; 3]));
/// let local: LocalChunk = key.into();
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalChunk(pub [i32; 3]);

/// 以一个 Chunk 原点为锚点的局部参考系。
///
/// 只负责整数坐标换算与整 Chunk 换锚点，何时移动锚点由运行层决定。
/// 局部坐标不携带参考系身份，调用方必须通过对应的参考系解释和重定位它们。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Frame {
    anchor: ChunkKey,
}

impl Frame {
    /// 以指定的 Chunk 对齐世界位置建立参考系。
    ///
    /// # Errors
    ///
    /// 位置不是 Chunk 原点时返回 [`SpaceError::UnalignedFrame`]。
    pub fn new(anchor: WorldPos) -> Result<Self, SpaceError> {
        let key = ChunkKey::containing(anchor);
        if key.origin() != anchor {
            return Err(SpaceError::UnalignedFrame);
        }
        Ok(Self::from(key))
    }

    /// 参考系锚点的世界格位置。
    #[must_use]
    pub const fn anchor(self) -> WorldPos {
        self.anchor.origin()
    }

    /// 将同空间的世界位置换算为局部格坐标。
    ///
    /// # Errors
    ///
    /// 空间不同时返回 [`SpaceError::SpaceMismatch`]，
    /// 相对格偏移超出 `i32` 时返回 [`SpaceError::LocalOutOfRange`]。
    pub fn to_local_voxel(self, pos: WorldPos) -> Result<LocalVoxel, SpaceError> {
        if pos.space != self.anchor.space() {
            return Err(SpaceError::SpaceMismatch);
        }
        local_delta(pos.coords, self.anchor().coords).map(LocalVoxel)
    }

    /// 将局部格坐标恢复为本参考系中的世界位置。
    ///
    /// # Errors
    ///
    /// 结果越过世界边界时返回 [`SpaceError::CoordinateOverflow`]。
    pub fn to_world_voxel(self, pos: LocalVoxel) -> Result<WorldPos, SpaceError> {
        self.anchor().checked_offset(pos.0.map(Coord::from))
    }

    /// 将同空间的全局 Chunk 身份换算为局部 Chunk 编号。
    ///
    /// # Errors
    ///
    /// 空间不同时返回 [`SpaceError::SpaceMismatch`]，
    /// 相对 Chunk 偏移超出 `i32` 时返回 [`SpaceError::LocalOutOfRange`]。
    pub fn to_local_chunk(self, key: ChunkKey) -> Result<LocalChunk, SpaceError> {
        if key.space() != self.anchor.space() {
            return Err(SpaceError::SpaceMismatch);
        }
        local_delta(key.coords(), self.anchor.coords()).map(LocalChunk)
    }

    /// 将局部 Chunk 编号恢复为本参考系中的全局身份。
    ///
    /// # Errors
    ///
    /// 结果越过世界边界时返回 [`SpaceError::RegionOutsideWorld`]。
    pub fn to_world_chunk(self, key: LocalChunk) -> Result<ChunkKey, SpaceError> {
        self.anchor.checked_offset(key.0.map(Coord::from))
    }

    /// 按整 Chunk 偏移锚点，返回新参考系，不修改调用方持有的局部坐标。
    ///
    /// 已有坐标可通过 [`Self::rebase_voxel`]、[`Self::rebase_chunk`] 换入新参考系。
    ///
    /// # Errors
    ///
    /// 新锚点越过世界边界时返回 [`SpaceError::RegionOutsideWorld`]。
    ///
    /// ```
    /// use space::{Frame, LocalChunk, LocalVoxel, SpaceId, WorldPos};
    /// let before = Frame::new(WorldPos::new(SpaceId(0), [0; 3]))?;
    /// let after = before.shifted(LocalChunk([2, 0, -1]))?;
    /// let local = LocalVoxel([65, 4, 8]);
    /// let rebased = before.rebase_voxel(local, after)?;
    /// assert_eq!(rebased, LocalVoxel([1, 4, 40]));
    /// assert_eq!(before.to_world_voxel(local)?, after.to_world_voxel(rebased)?);
    /// # Ok::<(), space::SpaceError>(())
    /// ```
    pub fn shifted(self, offset: LocalChunk) -> Result<Self, SpaceError> {
        self.to_world_chunk(offset).map(Self::from)
    }

    /// 将本参考系的局部格坐标换入目标参考系，保持世界位置不变。
    ///
    /// # Errors
    ///
    /// 原坐标越过世界边界、目标空间不同或新局部坐标超出 `i32` 时返回 [`SpaceError`]。
    pub fn rebase_voxel(self, pos: LocalVoxel, target: Self) -> Result<LocalVoxel, SpaceError> {
        target.to_local_voxel(self.to_world_voxel(pos)?)
    }

    /// 将本参考系的局部 Chunk 编号换入目标参考系，保持全局身份不变。
    ///
    /// # Errors
    ///
    /// 原身份越过世界边界、目标空间不同或新局部编号超出 `i32` 时返回 [`SpaceError`]。
    pub fn rebase_chunk(self, key: LocalChunk, target: Self) -> Result<LocalChunk, SpaceError> {
        target.to_local_chunk(self.to_world_chunk(key)?)
    }
}

impl From<ChunkKey> for Frame {
    fn from(anchor: ChunkKey) -> Self {
        Self { anchor }
    }
}

fn local_delta(coords: [Coord; 3], origin: [Coord; 3]) -> Result<[i32; 3], SpaceError> {
    let mut local = [0; 3];
    for (value, (coord, base)) in local.iter_mut().zip(coords.into_iter().zip(origin)) {
        *value = i32::try_from(i128::from(coord) - i128::from(base))
            .map_err(|_| SpaceError::LocalOutOfRange)?;
    }
    Ok(local)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use crate::{CHUNK_EDGE, CHUNK_EDGE_I32, SpaceId};

    use super::*;

    // 只接受对齐的锚点。
    #[test]
    fn frame_anchors_must_be_chunk_aligned() {
        for axis in 0..3 {
            let mut coords = [0; 3];
            coords[axis] = -1;
            assert_eq!(
                Frame::new(WorldPos::new(SpaceId(0), coords)),
                Err(SpaceError::UnalignedFrame)
            );
        }
        for coords in [[0; 3], [-32; 3], [i64::MIN; 3], [i64::MAX - 31; 3]] {
            let pos = WorldPos::new(SpaceId(0), coords);
            assert_eq!(Frame::new(pos).unwrap().anchor(), pos);
        }
    }

    // 不同空间的局部换算和重定位被拒绝。
    #[test]
    fn local_conversion_and_rebasing_reject_different_spaces() {
        let a = Frame::new(WorldPos::new(SpaceId(0), [0; 3])).unwrap();
        let b = Frame::new(WorldPos::new(SpaceId(1), [0; 3])).unwrap();
        assert_eq!(a.to_local_voxel(b.anchor()), Err(SpaceError::SpaceMismatch));
        assert_eq!(
            a.to_local_chunk(ChunkKey::containing(b.anchor())),
            Err(SpaceError::SpaceMismatch)
        );
        assert_eq!(
            a.rebase_voxel(LocalVoxel([0; 3]), b),
            Err(SpaceError::SpaceMismatch)
        );
        assert_eq!(
            a.rebase_chunk(LocalChunk([0; 3]), b),
            Err(SpaceError::SpaceMismatch)
        );
    }

    // 通用坐标转换向下取整并拒绝非有限或超出 i32 范围的结果。
    #[test]
    fn floor_to_i32_checks_the_floored_coordinate_range() {
        assert_eq!(floor_to_i32([-0.25, 1.99, 0.0]), Ok([-1, 1, 0]));
        assert_eq!(
            floor_to_i32([f64::from(i32::MIN), f64::from(i32::MAX), 0.0]),
            Ok([i32::MIN, i32::MAX, 0])
        );
        assert_eq!(
            floor_to_i32([f64::from(i32::MAX) + 1.0, 0.0, 0.0]),
            Err(SpaceError::LocalOutOfRange)
        );
        assert_eq!(
            floor_to_i32([0.0, f64::INFINITY, 0.0]),
            Err(SpaceError::LocalOutOfRange)
        );
    }

    // 局部坐标恰好覆盖 i32 范围而不截断。
    #[test]
    fn local_coordinates_preserve_the_full_i32_range() {
        let frame = Frame::new(WorldPos::new(SpaceId(0), [0; 3])).unwrap();
        for value in [i32::MIN, i32::MAX] {
            let pos = WorldPos::new(SpaceId(0), [i64::from(value); 3]);
            assert_eq!(frame.to_local_voxel(pos).unwrap(), LocalVoxel([value; 3]));
            let key = ChunkKey::new(SpaceId(0), [i64::from(value); 3]).unwrap();
            assert_eq!(frame.to_local_chunk(key).unwrap(), LocalChunk([value; 3]));
        }
        for value in [i64::from(i32::MIN) - 1, i64::from(i32::MAX) + 1] {
            for axis in 0..3 {
                let mut coords = [0; 3];
                coords[axis] = value;
                assert_eq!(
                    frame.to_local_voxel(WorldPos::new(SpaceId(0), coords)),
                    Err(SpaceError::LocalOutOfRange)
                );
                assert_eq!(
                    frame.to_local_chunk(ChunkKey::new(SpaceId(0), coords).unwrap()),
                    Err(SpaceError::LocalOutOfRange)
                );
            }
        }
    }

    // 跨越整个世界的差值不在减法中溢出。
    #[test]
    fn world_spanning_deltas_do_not_overflow_during_subtraction() {
        let low = Frame::new(WorldPos::new(SpaceId(0), [i64::MIN; 3])).unwrap();
        let high = Frame::new(WorldPos::new(SpaceId(0), [i64::MAX - 31; 3])).unwrap();
        assert_eq!(
            low.to_local_voxel(high.anchor()),
            Err(SpaceError::LocalOutOfRange)
        );
        assert_eq!(
            high.to_local_voxel(low.anchor()),
            Err(SpaceError::LocalOutOfRange)
        );
    }

    // 局部坐标也不能指向世界之外。
    #[test]
    fn local_coordinates_cannot_point_outside_the_world() {
        let low = Frame::new(WorldPos::new(SpaceId(0), [i64::MIN; 3])).unwrap();
        let high = Frame::new(WorldPos::new(SpaceId(0), [i64::MAX - 31; 3])).unwrap();
        assert_eq!(
            low.to_world_voxel(LocalVoxel([-1; 3])),
            Err(SpaceError::CoordinateOverflow)
        );
        assert_eq!(
            high.to_world_voxel(LocalVoxel([32; 3])),
            Err(SpaceError::CoordinateOverflow)
        );
        assert_eq!(
            low.to_world_chunk(LocalChunk([-1; 3])),
            Err(SpaceError::RegionOutsideWorld)
        );
        assert_eq!(
            high.shifted(LocalChunk([1; 3])),
            Err(SpaceError::RegionOutsideWorld)
        );
        assert_eq!(
            high.to_world_voxel(LocalVoxel([31; 3])).unwrap().coords,
            [i64::MAX; 3]
        );
    }

    // 换锚点后局部结果溢出也明确报错。
    #[test]
    fn rebasing_rejects_out_of_range_local_results() {
        let source = Frame::new(WorldPos::new(SpaceId(0), [0; 3])).unwrap();
        let target = source.shifted(LocalChunk([-1; 3])).unwrap();
        assert_eq!(
            source.rebase_voxel(LocalVoxel([i32::MAX; 3]), target),
            Err(SpaceError::LocalOutOfRange)
        );
        assert_eq!(
            source.rebase_chunk(LocalChunk([i32::MAX; 3]), target),
            Err(SpaceError::LocalOutOfRange)
        );
    }

    proptest! {
        // 任意世界位置经所属块参考系往返不丢失。
        #[test]
        fn world_positions_round_trip_through_their_containing_chunk_frame(
            coords in any::<[i64; 3]>(),
            space in any::<u32>(),
        ) {
            check_world_positions_round_trip_through_their_containing_chunk_frame(coords, space)?;
        }

        // 局部格恢复与宽整数计算一致。
        #[test]
        fn local_voxel_recovery_matches_wide_integer_arithmetic(
            coords in any::<[i64; 3]>(),
            local in any::<[i32; 3]>(),
        ) {
            check_local_voxel_recovery_matches_wide_integer_arithmetic(coords, local)?;
        }

        // 整块换锚点保持格位置和块身份不变。
        #[test]
        fn chunk_aligned_rebasing_preserves_voxels_and_chunk_identities(
            coords in any::<[i64; 3]>(),
            shift in prop::array::uniform3(-1024_i32..1024),
            voxel in prop::array::uniform3(-100_000_i32..100_000),
            chunk in prop::array::uniform3(-1024_i32..1024),
        ) {
            check_chunk_aligned_rebasing_preserves_voxels_and_chunk_identities(
                coords, shift, voxel, chunk,
            )?;
        }
    }

    fn check_world_positions_round_trip_through_their_containing_chunk_frame(
        coords: [i64; 3],
        space: u32,
    ) -> proptest::test_runner::TestCaseResult {
        let pos = WorldPos::new(SpaceId(space), coords);
        let key = ChunkKey::containing(pos);
        let frame = Frame::from(key);
        let local = frame.to_local_voxel(pos).unwrap();
        prop_assert!(
            local
                .0
                .iter()
                .all(|value| (0..CHUNK_EDGE_I32).contains(value))
        );
        prop_assert_eq!(frame.to_world_voxel(local).unwrap(), pos);
        prop_assert_eq!(frame.to_local_chunk(key).unwrap(), LocalChunk([0; 3]));
        prop_assert_eq!(frame.to_world_chunk(LocalChunk([0; 3])).unwrap(), key);
        Ok(())
    }

    fn check_local_voxel_recovery_matches_wide_integer_arithmetic(
        coords: [i64; 3],
        local: [i32; 3],
    ) -> proptest::test_runner::TestCaseResult {
        let frame = Frame::from(ChunkKey::containing(WorldPos::new(SpaceId(0), coords)));
        let expected: [i128; 3] = std::array::from_fn(|axis| {
            i128::from(frame.anchor().coords[axis]) + i128::from(local[axis])
        });
        let fits = expected.iter().all(|&value| i64::try_from(value).is_ok());
        let result = frame.to_world_voxel(LocalVoxel(local));
        prop_assert_eq!(result.is_ok(), fits);
        if let Ok(pos) = result {
            prop_assert_eq!(pos.coords.map(i128::from), expected);
            prop_assert_eq!(frame.to_local_voxel(pos).unwrap(), LocalVoxel(local));
        }
        Ok(())
    }

    fn check_chunk_aligned_rebasing_preserves_voxels_and_chunk_identities(
        coords: [i64; 3],
        shift: [i32; 3],
        voxel: [i32; 3],
        chunk: [i32; 3],
    ) -> proptest::test_runner::TestCaseResult {
        let source = Frame::from(ChunkKey::containing(WorldPos::new(SpaceId(0), coords)));
        if let (Ok(target), Ok(world), Ok(key)) = (
            source.shifted(LocalChunk(shift)),
            source.to_world_voxel(LocalVoxel(voxel)),
            source.to_world_chunk(LocalChunk(chunk)),
        ) {
            let rebased_voxel = source.rebase_voxel(LocalVoxel(voxel), target).unwrap();
            let rebased_chunk = source.rebase_chunk(LocalChunk(chunk), target).unwrap();
            prop_assert_eq!(target.to_world_voxel(rebased_voxel).unwrap(), world);
            prop_assert_eq!(target.to_world_chunk(rebased_chunk).unwrap(), key);
            for axis in 0..3 {
                prop_assert_eq!(
                    i64::from(rebased_voxel.0[axis]),
                    i64::from(voxel[axis]) - i64::from(shift[axis]) * CHUNK_EDGE
                );
                prop_assert_eq!(rebased_chunk.0[axis], chunk[axis] - shift[axis]);
            }
        }
        Ok(())
    }
}
