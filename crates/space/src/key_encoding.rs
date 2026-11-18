//! 持久键的保序定长编码。
//!
//! 坐标翻转符号位后按大端写出，使字节序等于数值序。
//! Chunk 键由空间编号、Sector 坐标和 Sector 内的 15 位 Morton 码组成，
//! 同一 Sector 的记录共享前缀，可按前缀扫描。

use crate::{CHUNK_LEVEL, ChunkKey, SECTOR_LEVEL, SpaceError, SpaceId};

/// 一个坐标编码后的字节数。
pub const ENCODED_COORD_LEN: usize = 8;

const SIGN_BIT: u64 = 1 << 63;
const SECTOR_PREFIX_LEN: usize = 4 + 3 * ENCODED_COORD_LEN;
const SECTOR_CHUNK_BITS: u8 = SECTOR_LEVEL - CHUNK_LEVEL;
const CHUNKS_PER_SECTOR: i64 = 1 << SECTOR_CHUNK_BITS;

/// Chunk 持久键的字节数，包含 4 字节空间编号、24 字节 Sector 坐标和 2 字节 Morton 码。
pub const ENCODED_CHUNK_KEY_LEN: usize = SECTOR_PREFIX_LEN + 2;

/// 将坐标编码为保序的定长字节。
///
/// 对任意 `a < b`，`encode_coord(a) < encode_coord(b)` 按字节序成立。
#[must_use]
pub const fn encode_coord(coord: i64) -> [u8; ENCODED_COORD_LEN] {
    (coord.cast_unsigned() ^ SIGN_BIT).to_be_bytes()
}

/// 从 [`encode_coord`] 的结果还原坐标。
#[must_use]
pub const fn decode_coord(bytes: [u8; ENCODED_COORD_LEN]) -> i64 {
    (u64::from_be_bytes(bytes) ^ SIGN_BIT).cast_signed()
}

/// 将 Chunk 身份编码为规范的定长存档键。
///
/// 空间编号为 `u32` 大端，三个 Sector 坐标沿用 [`encode_coord`]。
/// 最后两个字节为大端 Morton 码，X、Y、Z 依次交错，最高位固定为零。
#[must_use]
pub fn encode_chunk_key(key: ChunkKey) -> [u8; ENCODED_CHUNK_KEY_LEN] {
    let mut bytes = [0; ENCODED_CHUNK_KEY_LEN];
    bytes[..4].copy_from_slice(&key.space().0.to_be_bytes());
    let sector = key
        .coords()
        .map(|coord| coord.div_euclid(CHUNKS_PER_SECTOR));
    for (target, coord) in bytes[4..SECTOR_PREFIX_LEN]
        .chunks_exact_mut(ENCODED_COORD_LEN)
        .zip(sector)
    {
        target.copy_from_slice(&encode_coord(coord));
    }
    let mut morton = 0_u16;
    for (axis, coord) in key.coords().into_iter().enumerate() {
        let local = coord.rem_euclid(CHUNKS_PER_SECTOR);
        for bit in 0..SECTOR_CHUNK_BITS {
            if local & (1 << bit) != 0 {
                morton |= 1 << (3 * usize::from(bit) + axis);
            }
        }
    }
    bytes[SECTOR_PREFIX_LEN..].copy_from_slice(&morton.to_be_bytes());
    bytes
}

/// 解码规范的 Chunk 持久键，不接受别名或世界外的身份。
///
/// # Errors
///
/// Morton 码最高位不为零、Sector 坐标超出世界或算术越界时返回
/// [`SpaceError::InvalidChunkKey`]。
pub fn decode_chunk_key(bytes: [u8; ENCODED_CHUNK_KEY_LEN]) -> Result<ChunkKey, SpaceError> {
    let space = SpaceId(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    let morton = u16::from_be_bytes([bytes[SECTOR_PREFIX_LEN], bytes[SECTOR_PREFIX_LEN + 1]]);
    if morton & 0x8000 != 0 {
        return Err(SpaceError::InvalidChunkKey);
    }
    let sector: [i64; 3] = std::array::from_fn(|axis| {
        let start = 4 + axis * ENCODED_COORD_LEN;
        decode_coord(std::array::from_fn(|index| bytes[start + index]))
    });
    let mut local = [0_i64; 3];
    for (axis, coord) in local.iter_mut().enumerate() {
        for bit in 0..SECTOR_CHUNK_BITS {
            let value = (morton >> (3 * usize::from(bit) + axis)) & 1;
            *coord |= i64::from(value) << bit;
        }
    }
    let mut coords = [0; 3];
    for ((coord, sector), local) in coords.iter_mut().zip(sector).zip(local) {
        *coord = sector
            .checked_mul(CHUNKS_PER_SECTOR)
            .and_then(|base| base.checked_add(local))
            .ok_or(SpaceError::InvalidChunkKey)?;
    }
    ChunkKey::new(space, coords).map_err(|_| SpaceError::InvalidChunkKey)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    // 边界值按数值序排列。
    #[test]
    fn boundary_coordinate_encodings_preserve_numeric_order() {
        let ordered = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        for pair in ordered.windows(2) {
            assert!(encode_coord(pair[0]) < encode_coord(pair[1]));
        }
        assert_eq!(encode_coord(i64::MIN), [0x00; ENCODED_COORD_LEN]);
        assert_eq!(encode_coord(i64::MAX), [0xff; ENCODED_COORD_LEN]);
    }

    // 空间编号和三个零坐标的字节布局固定。
    #[test]
    fn zero_coordinate_keys_have_a_fixed_space_and_sector_layout() {
        let key = ChunkKey::new(SpaceId(0x0102_0304), [0; 3]).unwrap();
        let bytes = encode_chunk_key(key);
        assert_eq!(&bytes[..4], &[1, 2, 3, 4]);
        for axis in 0..3 {
            let start = 4 + axis * ENCODED_COORD_LEN;
            assert_eq!(
                &bytes[start..start + ENCODED_COORD_LEN],
                &[0x80, 0, 0, 0, 0, 0, 0, 0]
            );
        }
        assert_eq!(&bytes[SECTOR_PREFIX_LEN..], &[0, 0]);
    }

    // morton 码按 xyz 交错且负坐标使用正余数。
    #[test]
    fn morton_bits_interleave_xyz_and_negative_coordinates_use_positive_remainders() {
        for (axis, expected) in [1_u16, 2, 4].into_iter().enumerate() {
            let mut coords = [0; 3];
            coords[axis] = 1;
            let bytes = encode_chunk_key(ChunkKey::new(SpaceId(0), coords).unwrap());
            assert_eq!(&bytes[SECTOR_PREFIX_LEN..], &expected.to_be_bytes());
        }
        let key = ChunkKey::new(SpaceId(0), [-1, -32, -33]).unwrap();
        let bytes = encode_chunk_key(key);
        for (axis, expected) in [-1, -1, -2].into_iter().enumerate() {
            let start = 4 + axis * ENCODED_COORD_LEN;
            assert_eq!(
                &bytes[start..start + ENCODED_COORD_LEN],
                &encode_coord(expected)
            );
        }
        assert_eq!(&bytes[SECTOR_PREFIX_LEN..], &[0x5b, 0x6d]);
        assert_eq!(decode_chunk_key(bytes).unwrap(), key);
    }

    // 同一 sector 内全部块共享前缀且无编码冲突。
    #[test]
    fn chunks_in_a_sector_share_a_prefix_without_encoding_collisions() {
        let mut seen = vec![false; 1 << 15];
        let first = encode_chunk_key(ChunkKey::new(SpaceId(9), [-32, 64, -64]).unwrap());
        for x in -32..0 {
            for y in 64..96 {
                for z in -64..-32 {
                    let key = ChunkKey::new(SpaceId(9), [x, y, z]).unwrap();
                    let bytes = encode_chunk_key(key);
                    assert_eq!(&bytes[..SECTOR_PREFIX_LEN], &first[..SECTOR_PREFIX_LEN]);
                    let code = u16::from_be_bytes([
                        bytes[SECTOR_PREFIX_LEN],
                        bytes[SECTOR_PREFIX_LEN + 1],
                    ]);
                    assert!(!seen[usize::from(code)]);
                    seen[usize::from(code)] = true;
                    assert_eq!(decode_chunk_key(bytes).unwrap(), key);
                }
            }
        }
        assert!(seen.into_iter().all(|value| value));
    }

    // 解码拒绝保留位和越界 sector。
    #[test]
    fn decoding_rejects_reserved_bits_and_out_of_range_sectors() {
        let valid = encode_chunk_key(ChunkKey::new(SpaceId(0), [0; 3]).unwrap());
        let mut padded = valid;
        padded[SECTOR_PREFIX_LEN] |= 0x80;
        assert_eq!(decode_chunk_key(padded), Err(SpaceError::InvalidChunkKey));
        for axis in 0..3 {
            for outside in [
                i64::MIN,
                i64::MAX,
                (i64::MIN >> SECTOR_LEVEL) - 1,
                (i64::MAX >> SECTOR_LEVEL) + 1,
            ] {
                let mut bytes = valid;
                let start = 4 + axis * ENCODED_COORD_LEN;
                bytes[start..start + ENCODED_COORD_LEN].copy_from_slice(&encode_coord(outside));
                assert_eq!(decode_chunk_key(bytes), Err(SpaceError::InvalidChunkKey));
            }
        }
    }

    // 世界端点的持久键可以精确恢复。
    #[test]
    fn persistent_keys_round_trip_at_world_boundaries() {
        for space in [0, u32::MAX] {
            for x in [i64::MIN, -1, 0, i64::MAX] {
                for y in [i64::MIN, -1, 0, i64::MAX] {
                    for z in [i64::MIN, -1, 0, i64::MAX] {
                        let key =
                            ChunkKey::containing(crate::WorldPos::new(SpaceId(space), [x, y, z]));
                        assert_eq!(decode_chunk_key(encode_chunk_key(key)).unwrap(), key);
                    }
                }
            }
        }
    }

    proptest! {
        // 块身份编码往返不受距离和空间编号影响。
        #[test]
        fn chunk_key_round_trips_preserve_coordinates_and_space(
            coords in any::<[i64; 3]>(),
            space in any::<u32>(),
        ) {
            check_chunk_key_round_trips_preserve_coordinates_and_space(coords, space)?;
        }

        // 任意合法键设置保留位后都被拒绝。
        #[test]
        fn valid_keys_are_rejected_after_setting_reserved_bits(
            coords in any::<[i64; 3]>(),
            space in any::<u32>(),
        ) {
            check_valid_keys_are_rejected_after_setting_reserved_bits(coords, space)?;
        }

        // 任何可接受的字节都只有一个规范表示。
        #[test]
        fn accepted_key_bytes_have_a_unique_canonical_encoding(
            bytes in any::<[u8; ENCODED_CHUNK_KEY_LEN]>(),
        ) {
            check_accepted_key_bytes_have_a_unique_canonical_encoding(bytes)?;
        }

        // sector 前缀的字节序与空间和区域编号序一致。
        #[test]
        fn sector_prefix_byte_order_matches_space_and_sector_order(
            a in any::<[i64; 3]>(),
            b in any::<[i64; 3]>(),
            space_a in any::<u32>(),
            space_b in any::<u32>(),
            same_space in any::<bool>(),
        ) {
            check_sector_prefix_byte_order_matches_space_and_sector_order(
                a, b, space_a, space_b, same_space,
            )?;
        }

        // 编码往返还原坐标。
        #[test]
        fn coordinate_encoding_round_trips_without_loss(coord: i64) {
            check_coordinate_encoding_round_trips_without_loss(coord)?;
        }

        // 字节序等于数值序。
        #[test]
        fn coordinate_byte_order_matches_numeric_order(a: i64, b: i64) {
            check_coordinate_byte_order_matches_numeric_order(a, b)?;
        }
    }

    fn check_chunk_key_round_trips_preserve_coordinates_and_space(
        coords: [i64; 3],
        space: u32,
    ) -> proptest::test_runner::TestCaseResult {
        let key = ChunkKey::containing(crate::WorldPos::new(SpaceId(space), coords));
        prop_assert_eq!(decode_chunk_key(encode_chunk_key(key)).unwrap(), key);
        Ok(())
    }

    fn check_valid_keys_are_rejected_after_setting_reserved_bits(
        coords: [i64; 3],
        space: u32,
    ) -> proptest::test_runner::TestCaseResult {
        let key = ChunkKey::containing(crate::WorldPos::new(SpaceId(space), coords));
        let mut bytes = encode_chunk_key(key);
        bytes[SECTOR_PREFIX_LEN] |= 0x80;
        prop_assert_eq!(decode_chunk_key(bytes), Err(SpaceError::InvalidChunkKey));
        Ok(())
    }

    fn check_accepted_key_bytes_have_a_unique_canonical_encoding(
        bytes: [u8; ENCODED_CHUNK_KEY_LEN],
    ) -> proptest::test_runner::TestCaseResult {
        if let Ok(key) = decode_chunk_key(bytes) {
            prop_assert_eq!(encode_chunk_key(key), bytes);
        }
        Ok(())
    }

    fn check_sector_prefix_byte_order_matches_space_and_sector_order(
        a: [i64; 3],
        b: [i64; 3],
        space_a: u32,
        space_b: u32,
        same_space: bool,
    ) -> proptest::test_runner::TestCaseResult {
        let space_b = if same_space { space_a } else { space_b };
        let a = ChunkKey::containing(crate::WorldPos::new(SpaceId(space_a), a));
        let b = ChunkKey::containing(crate::WorldPos::new(SpaceId(space_b), b));
        let sector_a = a.coords().map(|coord| coord.div_euclid(CHUNKS_PER_SECTOR));
        let sector_b = b.coords().map(|coord| coord.div_euclid(CHUNKS_PER_SECTOR));
        let expected = (space_a, sector_a).cmp(&(space_b, sector_b));
        prop_assert_eq!(
            encode_chunk_key(a)[..SECTOR_PREFIX_LEN].cmp(&encode_chunk_key(b)[..SECTOR_PREFIX_LEN]),
            expected
        );
        Ok(())
    }

    fn check_coordinate_encoding_round_trips_without_loss(
        coord: i64,
    ) -> proptest::test_runner::TestCaseResult {
        prop_assert_eq!(decode_coord(encode_coord(coord)), coord);
        Ok(())
    }

    fn check_coordinate_byte_order_matches_numeric_order(
        a: i64,
        b: i64,
    ) -> proptest::test_runner::TestCaseResult {
        prop_assert_eq!(encode_coord(a).cmp(&encode_coord(b)), a.cmp(&b));
        Ok(())
    }
}
