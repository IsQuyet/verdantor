//! 1.0m 粗粒度光照位打包常量与编解码工具（纯数据，无 Trait）。

pub const LIGHT_CELL_EDGE: usize = 16;
pub const LIGHT_CELL_EDGE2: usize = LIGHT_CELL_EDGE * LIGHT_CELL_EDGE;
pub const LIGHT_CELL_VOLUME: usize = LIGHT_CELL_EDGE * LIGHT_CELL_EDGE * LIGHT_CELL_EDGE;

pub const PACKED_FULL_SKY: u16 = pack_light_u16(0, 0, 0, 15);

/// 将 `[r, g, b, sky]`（每通道 `0..=15`）紧凑打包为 16 位 `(sky << 12) | (r << 8) | (g << 4) | b`。
#[inline]
#[must_use]
pub const fn pack_light_u16(r: u8, g: u8, b: u8, sky: u8) -> u16 {
    (((sky & 15) as u16) << 12)
        | (((r & 15) as u16) << 8)
        | (((g & 15) as u16) << 4)
        | ((b & 15) as u16)
}

/// 从 16 位紧凑光照解包为 `[r, g, b, sky]`（每通道 `0..=15`）。
#[inline]
#[must_use]
pub const fn unpack_light_u16(packed: u16) -> [u8; 4] {
    [
        ((packed >> 8) & 15) as u8,
        ((packed >> 4) & 15) as u8,
        (packed & 15) as u8,
        ((packed >> 12) & 15) as u8,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_unpack_light_u16_roundtrips_all_channels() {
        for sky in [0, 7, 15] {
            for r in [0, 5, 15] {
                for g in [0, 9, 15] {
                    for b in [0, 12, 15] {
                        let packed = pack_light_u16(r, g, b, sky);
                        assert_eq!(unpack_light_u16(packed), [r, g, b, sky]);
                    }
                }
            }
        }
    }
}
