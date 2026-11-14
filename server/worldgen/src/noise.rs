use space::WorldPos;

#[derive(Debug, Clone, Copy)]
pub(crate) struct NoiseSample {
    pub(crate) value: f64,
    pub(crate) gradient: [f64; 3],
}

const GRADIENTS: [[f64; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [0.0, -1.0, -1.0],
];

/// 整数格点加局部小数的梯度噪声，level 是格点间距的二进制指数。
pub(crate) fn sample(seed: u64, domain: u64, level: u8, pos: WorldPos) -> NoiseSample {
    let axes = pos.coords.map(|coord| split(coord, level));
    evaluate(seed ^ mix(u64::from(pos.space.0)), domain, axes, level)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "只转换格点内余数与二次幂间距，不将完整世界坐标转为浮点"
)]
fn split(coord: i64, level: u8) -> (i128, f64) {
    let doubled = i128::from(coord) * 2 + 1;
    let shift = level + 1;
    let lattice = doubled >> shift;
    let remainder = doubled - (lattice << shift);
    (lattice, remainder as f64 / (1_u128 << shift) as f64)
}

fn evaluate(seed: u64, domain: u64, axes: [(i128, f64); 3], level: u8) -> NoiseSample {
    let fraction = axes.map(|(_, fraction)| fraction);
    let fade = fraction.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let derivative = fraction.map(|t| 30.0 * t * t * (t - 1.0) * (t - 1.0));
    let spacing = f64::from_bits((1023 + u64::from(level)) << 52);
    let mut output = NoiseSample {
        value: 0.0,
        gradient: [0.0; 3],
    };
    for corner in 0..8 {
        let upper: [bool; 3] = std::array::from_fn(|axis| corner & (1 << axis) != 0);
        let lattice = std::array::from_fn(|axis| axes[axis].0 + i128::from(upper[axis]));
        let hash = lattice_hash(seed, domain, lattice);
        let gradient = GRADIENTS[usize::from(hash.to_le_bytes()[0] & 15)];
        let weight: [f64; 3] = std::array::from_fn(|axis| {
            if upper[axis] {
                fade[axis]
            } else {
                1.0 - fade[axis]
            }
        });
        let product = weight.iter().product::<f64>();
        let dot = (0..3)
            .map(|axis| gradient[axis] * (fraction[axis] - f64::from(upper[axis])))
            .sum::<f64>();
        output.value += product * dot * 0.5;
        for (axis, output) in output.gradient.iter_mut().enumerate() {
            let other = weight[(axis + 1) % 3] * weight[(axis + 2) % 3];
            let change = if upper[axis] {
                derivative[axis]
            } else {
                -derivative[axis]
            };
            *output += (change * other * dot + product * gradient[axis]) * 0.5 / spacing;
        }
    }
    output
}

fn lattice_hash(seed: u64, domain: u64, lattice: [i128; 3]) -> u64 {
    let mut hash = mix(seed ^ domain);
    for coordinate in lattice {
        // 虚拟噪声角点可越过 i64 边界，不构造世界体素身份，也不回绕世界坐标。
        let bytes = coordinate.to_le_bytes();
        let low = u64::from_le_bytes(std::array::from_fn(|index| bytes[index]));
        let high = u64::from_le_bytes(std::array::from_fn(|index| bytes[index + 8]));
        hash = mix(hash ^ low);
        hash = mix(hash ^ high);
    }
    hash
}

pub(crate) const fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;
    use space::SpaceId;

    use super::*;

    #[test]
    fn 格点分解保留远处低位与格心半格() {
        for coord in [
            i64::MIN,
            i64::MIN + 1,
            -33,
            -1,
            0,
            1,
            33,
            i64::MAX - 1,
            i64::MAX,
        ] {
            let (lattice, fraction) = split(coord, 5);
            let doubled = i128::from(coord) * 2 + 1;
            assert_eq!(lattice, doubled.div_euclid(64));
            let remainder = u8::try_from(doubled.rem_euclid(64)).unwrap();
            assert_eq!(fraction.to_bits(), (f64::from(remainder) / 64.0).to_bits());
        }
    }

    #[test]
    fn 相同格点和局部小数不依赖完整世界坐标的浮点表示() {
        let near = split(17, 5);
        let far = split(i64::MAX - 14, 5);
        assert_eq!(near.1.to_bits(), far.1.to_bits());
        assert_ne!(near.0, far.0);
        let shifted = evaluate(1, 2, [(far.0, near.1); 3], 5);
        let direct = sample(
            1 ^ mix(0),
            2,
            5,
            WorldPos::new(SpaceId(0), [i64::MAX - 14; 3]),
        );
        assert_eq!(shifted.value.to_bits(), direct.value.to_bits());
    }

    proptest! {
        #[test]
        fn 值和解析导数在理论保守界内(coords in any::<[i64; 3]>(), seed in any::<u64>(), level in 0_u8..64) {
            let value = sample(seed, 1, level, WorldPos::new(SpaceId(0), coords));
            prop_assert!(value.value.is_finite());
            prop_assert!((-1.0..=1.0).contains(&value.value));
            let spacing = f64::from_bits((1023 + u64::from(level)) << 52);
            for gradient in value.gradient {
                prop_assert!(gradient.is_finite());
                prop_assert!(gradient.abs() <= 4.25 / spacing + f64::EPSILON);
            }
        }
    }
}
