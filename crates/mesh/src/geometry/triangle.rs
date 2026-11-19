//! 有限浮点三角形的精确非退化判定。

/// 自然提取和接触裁剪共用非退化判据，不通过面积平方把可表示的薄片下溢成零。
pub(crate) fn has_triangle_area([a, b, c]: [[f64; 3]; 3]) -> bool {
    let ab: [f64; 3] = std::array::from_fn(|axis| b[axis] - a[axis]);
    let ac: [f64; 3] = std::array::from_fn(|axis| c[axis] - a[axis]);
    let area = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    if area.into_iter().any(|value| value != 0.0) {
        return true;
    }
    // cross 为零可能是精确共线，也可能是乘积下溢或相减抵消。有限 f64 的两个
    // 53 位尾数相乘可由 i128 精确保存，指数分开后不需要 epsilon 或缩放舍入。
    (0..3).any(|axis| {
        let axis_u = (axis + 1) % 3;
        let axis_v = (axis + 2) % 3;
        exact_product(ab[axis_u], ac[axis_v]) != exact_product(ab[axis_v], ac[axis_u])
    })
}

fn exact_product(a: f64, b: f64) -> (i128, i32) {
    fn parts(value: f64) -> (i128, i32) {
        debug_assert!(value.is_finite());
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let mut mantissa = bits & ((1_u64 << 52) - 1);
        let exponent = if exponent == 0 {
            -1074
        } else {
            mantissa |= 1_u64 << 52;
            exponent - 1075
        };
        let sign = if bits >> 63 == 0 { 1 } else { -1 };
        (sign * i128::from(mantissa), exponent)
    }
    let (a, exponent_a) = parts(a);
    let (b, exponent_b) = parts(b);
    let product = a * b;
    if product == 0 {
        return (0, 0);
    }
    let shift = product.trailing_zeros().cast_signed();
    (product >> shift, exponent_a + exponent_b + shift)
}

#[cfg(test)]
mod tests {
    use super::has_triangle_area;

    // 极薄及双轴极小三角形不能因中间乘积下溢而消失。
    #[test]
    fn extremely_thin_triangles_preserve_nonzero_area_without_underflow() {
        let tiny = f64::MIN_POSITIVE;
        assert!(has_triangle_area([
            [0.0; 3],
            [tiny, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ]));
        assert!(has_triangle_area([
            [0.0; 3],
            [tiny, 0.0, 0.0],
            [0.0, tiny, 0.0]
        ]));
        assert!(!has_triangle_area([
            [0.0; 3],
            [tiny, tiny, 0.0],
            [2.0 * tiny, 2.0 * tiny, 0.0]
        ]));
    }
}
