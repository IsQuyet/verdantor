use space::CELL_EDGE_METERS;

const EYE_FROM_CENTER_CELLS: f64 = 0.65 / CELL_EDGE_METERS;

/// 由当前玩家角色的胶囊中心求眼位。输入、输出共用参考系，单位为 L0 格。
#[must_use]
pub fn character_eye(mut center: [f64; 3]) -> [f64; 3] {
    center[1] += EYE_FROM_CENTER_CELLS;
    center
}

/// 由当前眼位求对应的胶囊中心，用于把自由相机位置转换为角色的落脚搜索偏好。
#[must_use]
pub fn character_center(mut eye: [f64; 3]) -> [f64; 3] {
    eye[1] -= EYE_FROM_CENTER_CELLS;
    eye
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
        assert!(((eye[1] - center[1]) * CELL_EDGE_METERS - 0.65).abs() < 1e-12);
    }

    // 用相机眼位落脚时采用同一份偏移，横向位置及原胶囊中心保持不变。
    #[test]
    fn character_center_reverses_eye_offset() {
        let center = [-1.5, 0.75, 3.25];
        let recovered = character_center(character_eye(center));
        for (actual, expected) in recovered.into_iter().zip(center) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}
