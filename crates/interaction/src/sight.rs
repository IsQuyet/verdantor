use space::CELL_EDGE_METERS;

const EYE_FROM_CENTER_METERS: f64 = 0.65;

/// 由当前玩家角色的胶囊中心求眼位。输入、输出共用参考系，单位为 L0 格。
#[must_use]
pub fn character_eye(mut center: [f64; 3]) -> [f64; 3] {
    center[1] += EYE_FROM_CENTER_METERS / CELL_EDGE_METERS;
    center
}

#[cfg(test)]
mod tests {
    use super::*;

    // 眼位只沿角色的竖直轴偏移，水平方向与角色中心共用参考系。
    #[test]
    fn eye_preserves_lateral_coordinates_and_offsets_upward() {
        let center = [-1.5, 0.75, 3.25];
        let eye = character_eye(center);
        assert_eq!(eye[0].to_bits(), center[0].to_bits());
        assert_eq!(eye[2].to_bits(), center[2].to_bits());
        assert!(((eye[1] - center[1]) * CELL_EDGE_METERS - EYE_FROM_CENTER_METERS).abs() < 1e-12);
    }
}
