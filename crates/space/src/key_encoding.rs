//! 持久键中坐标的保序定长编码。
//!
//! 存档键和协议按字节序比较。坐标翻转符号位后按大端写出，
//! 字节序就等于数值序，同一范围内的坐标在键空间上连续。

/// 一个坐标编码后的字节数。
pub const ENCODED_COORD_LEN: usize = 8;

const SIGN_BIT: u64 = 1 << 63;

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

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn 边界值按数值序排列() {
        let ordered = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        for pair in ordered.windows(2) {
            assert!(encode_coord(pair[0]) < encode_coord(pair[1]));
        }
        assert_eq!(encode_coord(i64::MIN), [0x00; ENCODED_COORD_LEN]);
        assert_eq!(encode_coord(i64::MAX), [0xff; ENCODED_COORD_LEN]);
    }

    proptest! {
        #[test]
        fn 编码往返还原坐标(coord: i64) {
            prop_assert_eq!(decode_coord(encode_coord(coord)), coord);
        }

        #[test]
        fn 字节序等于数值序(a: i64, b: i64) {
            prop_assert_eq!(encode_coord(a).cmp(&encode_coord(b)), a.cmp(&b));
        }
    }
}
