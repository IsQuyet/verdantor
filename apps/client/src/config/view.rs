use mesh::NATURAL_HALO;
use space::{CELL_EDGE_METERS, CHUNK_EDGE, CHUNK_EDGE_U8};

/// 当前自由相机不要求保留输入范围外的额外区域。
pub(crate) const DEFAULT_RETENTION_EXTRA: u32 = 0;

#[expect(
    clippy::cast_precision_loss,
    reason = "Chunk 边长是可由 f64 精确表示的二次幂"
)]
const CHUNK_METERS: f64 = CHUNK_EDGE as f64 * CELL_EDGE_METERS;
pub(crate) const MAX_VIEW_METERS: f64 = 128.0;

/// 自然网格所需采样边带换算为完整 Chunk 数，向上覆盖跨块输入。
pub(crate) const fn required_input_halo_chunks() -> u8 {
    let whole_chunks = NATURAL_HALO / CHUNK_EDGE_U8;
    let remaining = NATURAL_HALO % CHUNK_EDGE_U8;
    whole_chunks + if remaining == 0 { 0 } else { 1 }
}

/// 请求距离与由它派生的整块半径，只能通过受检构造建立。
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ViewDistance {
    meters: f64,
    radius: usize,
}

impl Default for ViewDistance {
    fn default() -> Self {
        let radius = 8_u8;
        Self {
            meters: f64::from(radius) * CHUNK_METERS,
            radius: usize::from(radius),
        }
    }
}

impl ViewDistance {
    pub(crate) fn new(meters: f64) -> Result<Self, String> {
        if !meters.is_finite() || meters <= 0.0 || meters > MAX_VIEW_METERS {
            return Err(format!(
                "--view-distance 必须是大于 0 且不超过 {MAX_VIEW_METERS} 的有限米数"
            ));
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "已校验米数，按当前 Chunk 尺寸取整后的半径位于 1..=8"
        )]
        // 极小正有限值相除可能下溢为零，但请求仍须至少覆盖相机所在块的一层。
        let radius = (meters / CHUNK_METERS).ceil().max(1.0) as usize;
        Ok(Self { meters, radius })
    }

    pub(crate) const fn meters(self) -> f64 {
        self.meters
    }

    pub(crate) const fn radius(self) -> usize {
        self.radius
    }

    pub(crate) const fn display_chunks(self) -> usize {
        (2 * self.radius + 1).pow(3)
    }

    pub(crate) fn input_chunks(self) -> usize {
        let input_radius = self.radius + usize::from(required_input_halo_chunks());
        (2 * input_radius + 1).pow(3)
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;
    use crate::config::Options;

    // 默认128m，输入半径由网格边带和Chunk尺寸共同推导。
    #[test]
    fn default_view_requests_128_meters_and_derives_the_input_halo() {
        let distance = Options::parse([]).unwrap().unwrap().view_distance;
        assert_eq!(distance.meters().to_bits(), 128.0_f64.to_bits());
        assert_eq!(distance.radius(), 8);
        assert_eq!(required_input_halo_chunks(), 1);
        assert_eq!(
            (distance.display_chunks(), distance.input_chunks()),
            (4913, 6859)
        );
    }

    // 128m 按实际 Chunk 米数推导显示块与完整输入边带。
    #[test]
    fn view_128_meters_derives_chunk_counts_and_halo() {
        assert_eq!(CHUNK_METERS.to_bits(), 16.0_f64.to_bits());
        let options = Options::parse(["--view-distance", "128"].map(OsString::from))
            .unwrap()
            .unwrap();
        let distance = options.view_distance;
        assert_eq!(distance.radius(), 8);
        assert_eq!(
            (distance.display_chunks(), distance.input_chunks()),
            (4913, 6859)
        );
    }

    // 正小数向上覆盖整块，包含浮点除法可能下溢的极小正值。
    #[test]
    fn positive_fractional_distance_rounds_up_to_whole_chunks() {
        for (meters, radius) in [
            (f64::from_bits(1), 1),
            (0.001, 1),
            (16.0, 1),
            (16.001, 2),
            (127.5, 8),
        ] {
            let distance = ViewDistance::new(meters).unwrap();
            assert_eq!(distance.meters().to_bits(), meters.to_bits());
            assert_eq!(distance.radius(), radius);
        }
    }

    // 非法及重复视距明确拒绝，不能截断到上限或静默回退。
    #[test]
    fn invalid_or_repeated_view_distance_is_rejected() {
        for value in ["0", "-1", "128.001", "NaN", "inf", "-inf", "1e999", "abc"] {
            let error = Options::parse(["--view-distance", value].map(OsString::from)).unwrap_err();
            assert!(error.contains("--view-distance"), "{error}");
        }
        assert!(
            Options::parse(["--view-distance", "16", "--view-distance", "32"].map(OsString::from))
                .is_err()
        );
    }
}
