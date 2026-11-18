//! 验证公开寻址接口在覆盖、持久身份和参考系转换之间保持一致。

use std::collections::HashSet;

use proptest::prelude::*;

use space::{
    CHUNK_LEVEL, ChunkKey, Frame, LocalChunk, LocalVoxel, RegionId, SpaceError, SpaceId, VoxelBox,
    WorldPos,
    key_encoding::{decode_chunk_key, encode_chunk_key},
};

// 跨零点的查询区域经过持久键往返仍是原来的覆盖。
#[test]
fn cross_zero_query_cover_survives_persistent_key_round_trips() {
    let bounds = VoxelBox::new(
        WorldPos::new(SpaceId(42), [-17, -1, -33]),
        WorldPos::new(SpaceId(42), [16, 0, 0]),
    )
    .unwrap();
    let regions: HashSet<_> = bounds.cover_at_level(CHUNK_LEVEL).unwrap().collect();
    assert_eq!(regions.len(), 12);
    assert_eq!(bounds.bounded_cover().count(), 8);
    let mut stored: Vec<_> = regions
        .iter()
        .map(|&region| encode_chunk_key(ChunkKey::try_from(region).unwrap()))
        .collect();
    stored.sort_unstable();
    stored.dedup();
    assert_eq!(stored.len(), regions.len());
    let restored: HashSet<_> = stored
        .into_iter()
        .map(|bytes| RegionId::from(decode_chunk_key(bytes).unwrap()))
        .collect();
    assert_eq!(restored, regions);
}

// 跨零点换锚点不改变格位置和它的持久块身份。
#[test]
fn cross_zero_rebasing_preserves_voxel_positions_and_persistent_chunk_identity() {
    let source = Frame::new(WorldPos::new(SpaceId(2), [-32, 0, 32])).unwrap();
    let target = source.shifted(LocalChunk([2, -1, -2])).unwrap();
    let world = WorldPos::new(SpaceId(2), [-1, 1, 33]);
    let before = source.to_local_voxel(world).unwrap();
    assert_eq!(before, LocalVoxel([31, 1, 1]));
    let after = source.rebase_voxel(before, target).unwrap();
    assert_eq!(after, LocalVoxel([-33, 33, 65]));
    let restored_world = target.to_world_voxel(after).unwrap();
    assert_eq!(restored_world, world);
    let original_key = ChunkKey::containing(world);
    let persisted_key = decode_chunk_key(encode_chunk_key(original_key)).unwrap();
    assert_eq!(persisted_key, ChunkKey::containing(restored_world));
    let local_key = source.to_local_chunk(persisted_key).unwrap();
    let rebased_key = source.rebase_chunk(local_key, target).unwrap();
    assert_eq!(target.to_world_chunk(rebased_key).unwrap(), persisted_key);
}

// 世界边界的位置和区域可持久恢复但不能越界移动。
#[test]
fn world_boundary_positions_and_regions_round_trip_but_cannot_move_outside() {
    for coords in [[i64::MIN, 0, i64::MAX], [i64::MAX, i64::MIN, -1]] {
        let pos = WorldPos::new(SpaceId(u32::MAX), coords);
        let key = decode_chunk_key(encode_chunk_key(ChunkKey::containing(pos))).unwrap();
        let region = RegionId::from(key);
        let frame = Frame::from(key);
        let local = frame.to_local_voxel(pos).unwrap();
        assert_eq!(frame.to_world_voxel(local).unwrap(), pos);
        assert!(VoxelBox::from(region).contains(pos));
        let mut cover = VoxelBox::new(pos, pos)
            .unwrap()
            .cover_at_level(CHUNK_LEVEL)
            .unwrap();
        assert_eq!(cover.next(), Some(region));
        assert_eq!(cover.next(), None);
    }
    let edge = Frame::new(WorldPos::new(SpaceId(0), [i64::MIN; 3])).unwrap();
    assert_eq!(
        edge.shifted(LocalChunk([-1; 3])),
        Err(SpaceError::RegionOutsideWorld)
    );
    assert_eq!(
        edge.to_world_voxel(LocalVoxel([-1; 3])),
        Err(SpaceError::CoordinateOverflow)
    );
}

proptest! {
    // 任意世界位置经编码后的块身份和局部坐标完整恢复。
    #[test]
    fn encoded_chunk_identity_and_local_coordinates_recover_world_positions(
        coords in any::<[i64; 3]>(),
        space in any::<u32>(),
    ) {
        check_encoded_chunk_identity_and_local_coordinates_recover_world_positions(coords, space)?;
    }
}

fn check_encoded_chunk_identity_and_local_coordinates_recover_world_positions(
    coords: [i64; 3],
    space: u32,
) -> proptest::test_runner::TestCaseResult {
    let world = WorldPos::new(SpaceId(space), coords);
    let key = ChunkKey::containing(world);
    let local = Frame::from(key).to_local_voxel(world).unwrap();
    let restored_key = decode_chunk_key(encode_chunk_key(key)).unwrap();
    let restored_frame = Frame::from(restored_key);
    prop_assert_eq!(restored_frame.to_world_voxel(local).unwrap(), world);
    prop_assert!(RegionId::from(restored_key).contains(world));
    Ok(())
}
