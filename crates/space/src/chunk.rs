use crate::{CHUNK_LEVEL, Coord, RegionId, SpaceError, SpaceId, WorldPos};

/// Chunk 的边长，单位是 L0 格。
pub const CHUNK_EDGE: Coord = 1 << CHUNK_LEVEL;
/// 用于紧凑局部索引的 Chunk 边长，由同一层级定义派生。
pub const CHUNK_EDGE_U8: u8 = 1 << CHUNK_LEVEL;
/// 用于带边带局部坐标的 Chunk 边长，由同一层级定义派生。
pub const CHUNK_EDGE_I32: i32 = 1 << CHUNK_LEVEL;
/// 用于缓冲布局和数组长度的 Chunk 边长，由同一层级定义派生。
pub const CHUNK_EDGE_USIZE: usize = 1 << CHUNK_LEVEL;

/// 一个空间内固定为 L5 的 Chunk 身份。
///
/// 区域编号的单位是 Chunk，不是格子。构造时检查该 Chunk 是否完整位于世界内。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkKey(RegionId);

impl ChunkKey {
    /// 由空间和三轴 Chunk 编号构造身份。
    ///
    /// # Errors
    ///
    /// Chunk 位于可寻址世界外时返回 [`SpaceError::RegionOutsideWorld`]。
    pub fn new(space: SpaceId, coords: [Coord; 3]) -> Result<Self, SpaceError> {
        RegionId::new(space, CHUNK_LEVEL, coords).map(Self)
    }

    /// 求指定格子所属的 Chunk，负坐标按向下取整划分。
    #[must_use]
    pub fn containing(pos: WorldPos) -> Self {
        Self(RegionId::containing_at_level(pos, CHUNK_LEVEL))
    }

    /// Chunk 所属的空间。
    #[must_use]
    pub const fn space(self) -> SpaceId {
        self.0.space()
    }

    /// X、Y、Z 三轴的全局 Chunk 编号。
    #[must_use]
    pub fn coords(self) -> [Coord; 3] {
        self.0.coords()
    }

    /// Chunk 原点的世界格位置。
    #[must_use]
    pub const fn origin(self) -> WorldPos {
        self.0.min()
    }

    /// 判断世界格位置是否属于本 Chunk。
    #[must_use]
    pub fn contains(self, pos: WorldPos) -> bool {
        self.0.contains(pos)
    }

    /// 按 Chunk 数偏移身份，不改变空间。
    ///
    /// # Errors
    ///
    /// 编号运算溢出或结果位于世界外时返回 [`SpaceError`]。
    pub fn checked_offset(self, offset: [Coord; 3]) -> Result<Self, SpaceError> {
        self.0.checked_offset(offset).map(Self)
    }
}

impl From<ChunkKey> for RegionId {
    fn from(key: ChunkKey) -> Self {
        key.0
    }
}

impl TryFrom<RegionId> for ChunkKey {
    type Error = SpaceError;

    fn try_from(region: RegionId) -> Result<Self, Self::Error> {
        if region.level() == CHUNK_LEVEL {
            Ok(Self(region))
        } else {
            Err(SpaceError::NotChunk(region.level()))
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    // 各整数表示由同一 Chunk 层级派生，不依赖调用方重复转换或手写边长。
    #[test]
    fn chunk_edge_representations_share_the_same_level() {
        assert_eq!(CHUNK_EDGE, i64::from(CHUNK_EDGE_U8));
        assert_eq!(CHUNK_EDGE, i64::from(CHUNK_EDGE_I32));
        assert_eq!(CHUNK_EDGE_USIZE, usize::from(CHUNK_EDGE_U8));
    }

    // 负一格属于负一号块。
    #[test]
    fn negative_voxels_use_floor_division_for_chunk_coordinates() {
        let pos = WorldPos::new(SpaceId(7), [-1, -32, -33]);
        let key = ChunkKey::containing(pos);
        assert_eq!(key.coords(), [-1, -1, -2]);
        assert_eq!(key.origin().coords, [-32, -32, -64]);
        assert_eq!(pos.checked_delta_from(key.origin()).unwrap(), [31, 0, 31]);
    }

    // 世界两端的块可寻址但外侧邻居被拒绝。
    #[test]
    fn world_boundary_chunks_are_addressable_but_outward_neighbors_are_rejected() {
        for edge in [i64::MIN, i64::MAX] {
            let key = ChunkKey::containing(WorldPos::new(SpaceId(0), [edge; 3]));
            assert_eq!(ChunkKey::new(key.space(), key.coords()).unwrap(), key);
            assert!(key.contains(WorldPos::new(SpaceId(0), [edge; 3])));
            let step = if edge == i64::MIN { -1 } else { 1 };
            assert_eq!(
                key.checked_offset([step; 3]),
                Err(SpaceError::RegionOutsideWorld)
            );
        }
    }

    // 不将其他层级误当作块身份。
    #[test]
    fn chunk_identity_rejects_other_region_levels() {
        for level in [0, 3, 6, 63] {
            let region = RegionId::new(SpaceId(0), level, [0; 3]).unwrap();
            assert_eq!(ChunkKey::try_from(region), Err(SpaceError::NotChunk(level)));
        }
    }

    proptest! {
        // 格坐标和块编号的分解与重组一致。
        #[test]
        fn voxel_coordinates_decompose_and_recompose_without_loss(
            coords in any::<[i64; 3]>(),
            space in any::<u32>(),
        ) {
            check_voxel_coordinates_decompose_and_recompose_without_loss(coords, space)?;
        }
    }

    fn check_voxel_coordinates_decompose_and_recompose_without_loss(
        coords: [i64; 3],
        space: u32,
    ) -> proptest::test_runner::TestCaseResult {
        let pos = WorldPos::new(SpaceId(space), coords);
        let key = ChunkKey::containing(pos);
        let local = pos.checked_delta_from(key.origin()).unwrap();
        prop_assert!(local.iter().all(|value| (0..CHUNK_EDGE).contains(value)));
        prop_assert_eq!(
            key.coords(),
            coords.map(|value| value.div_euclid(CHUNK_EDGE))
        );
        prop_assert_eq!(local, coords.map(|value| value.rem_euclid(CHUNK_EDGE)));
        prop_assert_eq!(key.origin().checked_offset(local).unwrap(), pos);
        prop_assert_eq!(ChunkKey::try_from(RegionId::from(key)).unwrap(), key);
        Ok(())
    }
}
