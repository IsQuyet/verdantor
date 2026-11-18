use space::{BRICK_LEVEL, CHUNK_EDGE_U8, CHUNK_LEVEL, WorldPos};

use crate::VoxelError;

/// Brick 每轴的格子数，来自空间层级定义。
pub const BRICK_EDGE: u8 = 1 << BRICK_LEVEL;
/// Brick 的格子总数。
pub const BRICK_VOLUME: usize = 1 << (3 * BRICK_LEVEL);
/// Chunk 的 Brick 槽位总数。
pub const BRICKS_PER_CHUNK: usize = 1 << (3 * (CHUNK_LEVEL - BRICK_LEVEL));
const CHUNK_VOLUME: u16 = 1 << (3 * CHUNK_LEVEL);
const BRICKS_PER_AXIS: u8 = CHUNK_EDGE_U8 / BRICK_EDGE;

/// Brick 内的格索引，线性顺序为 `x + 8y + 64z`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BrickIndex(u16);

impl BrickIndex {
    pub(crate) const FIRST: Self = Self(0);

    /// 从线性索引构造。
    ///
    /// # Errors
    ///
    /// 索引不在 0..512 内时返回错误。
    pub const fn new(index: u16) -> Result<Self, VoxelError> {
        if index < 1 << (3 * BRICK_LEVEL) {
            Ok(Self(index))
        } else {
            Err(VoxelError::IndexOutOfRange)
        }
    }

    /// 从三个局部格坐标构造，不截断或回绕超范围值。
    ///
    /// # Errors
    ///
    /// 任一坐标不在 0..8 内时返回错误。
    pub fn from_coords(coords: [u8; 3]) -> Result<Self, VoxelError> {
        if coords.iter().any(|&value| value >= BRICK_EDGE) {
            return Err(VoxelError::IndexOutOfRange);
        }
        let [x, y, z] = coords.map(u16::from);
        Ok(Self(x + (y << BRICK_LEVEL) + (z << (2 * BRICK_LEVEL))))
    }

    /// 用于数组访问的线性索引。
    #[must_use]
    pub fn linear(self) -> usize {
        usize::from(self.0)
    }

    /// X、Y、Z 三轴局部格坐标。
    #[must_use]
    pub fn coords(self) -> [u8; 3] {
        [0, BRICK_LEVEL, 2 * BRICK_LEVEL].map(|shift| {
            // 三位掩码保证结果可由 u8 表示。
            (self.0 >> shift).to_le_bytes()[0] & (BRICK_EDGE - 1)
        })
    }

    /// 按线性顺序遍历 Brick 内全部合法索引。
    pub fn all() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        (0..1 << (3 * BRICK_LEVEL)).map(Self)
    }
}

/// Chunk 内的 Brick 位置，顺序为 `x + 4y + 16z`，不是 Brick 内格索引。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BrickPosition(u8);

impl BrickPosition {
    /// 从线性槽位构造。
    ///
    /// # Errors
    ///
    /// 索引不在 0..64 内时返回错误。
    pub fn new(index: u8) -> Result<Self, VoxelError> {
        if usize::from(index) < BRICKS_PER_CHUNK {
            Ok(Self(index))
        } else {
            Err(VoxelError::IndexOutOfRange)
        }
    }

    /// 从 Chunk 内的 Brick 坐标构造。
    ///
    /// # Errors
    ///
    /// 任一坐标不在 0..4 内时返回错误。
    pub fn from_coords(coords: [u8; 3]) -> Result<Self, VoxelError> {
        if coords.iter().any(|&value| value >= BRICKS_PER_AXIS) {
            return Err(VoxelError::IndexOutOfRange);
        }
        let [x, y, z] = coords;
        Ok(Self(x + BRICKS_PER_AXIS * (y + BRICKS_PER_AXIS * z)))
    }

    /// 用于槽位访问的线性索引。
    #[must_use]
    pub fn linear(self) -> usize {
        usize::from(self.0)
    }

    /// X、Y、Z 三轴局部 Brick 坐标。
    #[must_use]
    pub const fn coords(self) -> [u8; 3] {
        let side = BRICKS_PER_AXIS;
        [self.0 % side, self.0 / side % side, self.0 / (side * side)]
    }

    /// 按线性顺序遍历全部 Brick 位置。
    pub fn all() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        (0..BRICKS_PER_AXIS.pow(3)).map(Self)
    }
}

/// Chunk 内的格索引，线性顺序为 `x + 32y + 1024z`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkIndex(u16);

impl ChunkIndex {
    pub(crate) const FIRST: Self = Self(0);

    /// 从线性格索引构造。
    ///
    /// # Errors
    ///
    /// 索引不在 0..32768 内时返回错误。
    pub const fn new(index: u16) -> Result<Self, VoxelError> {
        if index < CHUNK_VOLUME {
            Ok(Self(index))
        } else {
            Err(VoxelError::IndexOutOfRange)
        }
    }

    /// 从 Chunk 局部格坐标构造。
    ///
    /// # Errors
    ///
    /// 任一坐标不在 0..32 内时返回错误。
    pub fn from_coords(coords: [u8; 3]) -> Result<Self, VoxelError> {
        if coords.iter().any(|&value| value >= CHUNK_EDGE_U8) {
            return Err(VoxelError::IndexOutOfRange);
        }
        let [x, y, z] = coords.map(u16::from);
        Ok(Self(x + (y << CHUNK_LEVEL) + (z << (2 * CHUNK_LEVEL))))
    }

    /// 用于数组访问的线性索引。
    #[must_use]
    pub fn linear(self) -> usize {
        usize::from(self.0)
    }

    /// X、Y、Z 三轴 Chunk 局部格坐标。
    #[must_use]
    pub fn coords(self) -> [u8; 3] {
        [0, CHUNK_LEVEL, 2 * CHUNK_LEVEL]
            .map(|shift| (self.0 >> shift).to_le_bytes()[0] & (CHUNK_EDGE_U8 - 1))
    }

    /// 取得世界格在其所属 Chunk 内的索引，负坐标同样向下取整归属。
    ///
    /// 返回值不携带 Chunk 身份，应与 `ChunkKey::containing(pos)` 配套使用。
    #[must_use]
    pub fn containing(pos: WorldPos) -> Self {
        let [x, y, z] = pos
            .coords
            .map(|coord| u16::from(coord.to_le_bytes()[0] & (CHUNK_EDGE_U8 - 1)));
        Self(x + (y << CHUNK_LEVEL) + (z << (2 * CHUNK_LEVEL)))
    }

    /// 分解为 Brick 位置和 Brick 内格索引。
    #[must_use]
    pub fn split(self) -> (BrickPosition, BrickIndex) {
        let [x, y, z] = self.coords();
        let local = [x, y, z].map(|value| u16::from(value % BRICK_EDGE));
        let brick = [x, y, z].map(|value| value / BRICK_EDGE);
        (
            BrickPosition(brick[0] + BRICKS_PER_AXIS * (brick[1] + BRICKS_PER_AXIS * brick[2])),
            BrickIndex(local[0] + (local[1] << BRICK_LEVEL) + (local[2] << (2 * BRICK_LEVEL))),
        )
    }

    /// 从 Brick 身份和其内部格索引恢复 Chunk 局部身份。
    #[must_use]
    pub fn from_brick(brick: BrickPosition, index: BrickIndex) -> Self {
        let base = brick.coords();
        let local = index.coords();
        let coords: [u16; 3] = std::array::from_fn(|axis| {
            u16::from(base[axis]) * u16::from(BRICK_EDGE) + u16::from(local[axis])
        });
        Self(coords[0] + (coords[1] << CHUNK_LEVEL) + (coords[2] << (2 * CHUNK_LEVEL)))
    }

    /// 按线性顺序遍历 Chunk 内全部合法索引。
    pub fn all() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        (0..CHUNK_VOLUME).map(Self)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use space::{CHUNK_EDGE, CHUNK_EDGE_USIZE};

    use super::*;

    // 所有格索引都能分解并恢复且遵循线性顺序。
    #[test]
    fn voxel_indices_split_and_round_trip_in_linear_order() {
        for index in ChunkIndex::all() {
            let [x, y, z] = index.coords().map(usize::from);
            assert_eq!(
                index.linear(),
                x + CHUNK_EDGE_USIZE * (y + CHUNK_EDGE_USIZE * z)
            );
            let (brick, local) = index.split();
            assert_eq!(ChunkIndex::from_brick(brick, local), index);
            assert_eq!(ChunkIndex::from_coords(index.coords()).unwrap(), index);
        }
        for index in BrickIndex::all() {
            let [x, y, z] = index.coords().map(usize::from);
            assert_eq!(index.linear(), x + 8 * y + 64 * z);
            assert_eq!(BrickIndex::from_coords(index.coords()).unwrap(), index);
        }
        for brick in BrickPosition::all() {
            assert_eq!(BrickPosition::from_coords(brick.coords()).unwrap(), brick);
        }
    }

    // 世界两端与跨零点的局部索引精确恢复原位置。
    #[test]
    fn local_indices_restore_positions_at_world_edges_and_across_zero() {
        for value in [
            i64::MIN,
            i64::MIN + CHUNK_EDGE - 1,
            -CHUNK_EDGE - 1,
            -CHUNK_EDGE,
            -1,
            0,
            CHUNK_EDGE - 1,
            CHUNK_EDGE,
            i64::MAX,
        ] {
            let pos = WorldPos::new(space::SpaceId(1), [value; 3]);
            let local = ChunkIndex::containing(pos).coords();
            assert_eq!(i64::from(local[0]), value.rem_euclid(space::CHUNK_EDGE));
            let origin = space::ChunkKey::containing(pos).origin();
            assert_eq!(origin.checked_offset(local.map(i64::from)).unwrap(), pos);
        }
    }

    fn check_world_voxel_origin(
        coords: [i64; 3],
        space: u32,
    ) -> proptest::test_runner::TestCaseResult {
        let pos = WorldPos::new(space::SpaceId(space), coords);
        let key = space::ChunkKey::containing(pos);
        let local = ChunkIndex::containing(pos);
        prop_assert_eq!(
            key.origin()
                .checked_offset(local.coords().map(i64::from))
                .unwrap(),
            pos
        );
        Ok(())
    }

    proptest! {
        // 任意世界格的局部索引都与所属块原点吻合。
        #[test]
        fn arbitrary_world_voxels_match_their_chunk_origins(
            coords in any::<[i64; 3]>(),
            space in any::<u32>(),
        ) {
            check_world_voxel_origin(coords, space)?;
        }
    }

    // 越界索引不被静默截断。
    #[test]
    fn out_of_range_indices_are_rejected_without_truncation() {
        assert_eq!(BrickIndex::new(512), Err(VoxelError::IndexOutOfRange));
        assert_eq!(BrickPosition::new(64), Err(VoxelError::IndexOutOfRange));
        assert_eq!(ChunkIndex::new(32768), Err(VoxelError::IndexOutOfRange));
        for axis in 0..3 {
            let mut coords = [0; 3];
            coords[axis] = 8;
            assert!(BrickIndex::from_coords(coords).is_err());
            coords[axis] = 4;
            assert!(BrickPosition::from_coords(coords).is_err());
            coords[axis] = CHUNK_EDGE_U8;
            assert!(ChunkIndex::from_coords(coords).is_err());
        }
    }
}
