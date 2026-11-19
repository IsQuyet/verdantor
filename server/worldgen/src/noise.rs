use space::WorldPos;

#[derive(Debug, Clone, Copy)]
pub(crate) struct NoiseSample {
    pub(crate) value: f64,
    pub(crate) gradient: [f64; 3],
}

/// 单轴导数相对格点间距的保守界，使用有理数避免区间计算向内舍入。
pub(crate) const MAX_AXIS_DERIVATIVE: (u8, u8) = (17, 4);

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
    evaluate_axes(seed ^ mix(u64::from(pos.space.0)), domain, axes, level)
}

/// 一整个对齐 Chunk 都位于同一噪声单元内时，复用其角点梯度。
/// 缓存整数余数，偏移后再转成局部小数，不累积远处坐标的浮点误差。
pub(crate) struct NoiseWindow {
    gradients: [[f64; 3]; 8],
    remainders: [i128; 3],
    level: u8,
}

impl NoiseWindow {
    pub(crate) fn new(seed: u64, domain: u64, level: u8, origin: WorldPos) -> Self {
        debug_assert!((space::CHUNK_LEVEL..=63).contains(&level));
        debug_assert!(
            origin
                .coords
                .iter()
                .all(|coord| coord.rem_euclid(space::CHUNK_EDGE) == 0)
        );
        let axes = origin.coords.map(|coord| decompose(coord, level));
        Self {
            gradients: gradients(
                seed ^ mix(u64::from(origin.space.0)),
                domain,
                axes.map(|axis| axis.0),
            ),
            remainders: axes.map(|axis| axis.1),
            level,
        }
    }

    pub(crate) fn sample_offset(&self, offset: [u8; 3]) -> NoiseSample {
        debug_assert!(
            offset
                .iter()
                .all(|&value| i64::from(value) < space::CHUNK_EDGE)
        );
        let fraction = std::array::from_fn(|axis| {
            fraction(
                self.remainders[axis] + 2 * i128::from(offset[axis]),
                self.level,
            )
        });
        evaluate(&self.gradients, fraction, self.level)
    }
}

fn decompose(coord: i64, level: u8) -> (i128, i128) {
    let doubled = i128::from(coord) * 2 + 1;
    let shift = level + 1;
    let lattice = doubled >> shift;
    (lattice, doubled - (lattice << shift))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "只转换格点内的非负整数余数，不转换完整世界坐标"
)]
fn fraction(remainder: i128, level: u8) -> f64 {
    remainder as f64 * f64::from_bits((1022 - u64::from(level)) << 52)
}

fn split(coord: i64, level: u8) -> (i128, f64) {
    let (lattice, remainder) = decompose(coord, level);
    (lattice, fraction(remainder, level))
}

fn gradients(seed: u64, domain: u64, lower: [i128; 3]) -> [[f64; 3]; 8] {
    std::array::from_fn(|corner| {
        let lattice =
            std::array::from_fn(|axis| lower[axis] + i128::from(corner & (1 << axis) != 0));
        GRADIENTS[usize::from(lattice_hash(seed, domain, lattice).to_le_bytes()[0] & 15)]
    })
}

fn evaluate_axes(seed: u64, domain: u64, axes: [(i128, f64); 3], level: u8) -> NoiseSample {
    evaluate(
        &gradients(seed, domain, axes.map(|axis| axis.0)),
        axes.map(|axis| axis.1),
        level,
    )
}

fn evaluate(gradients: &[[f64; 3]; 8], fraction: [f64; 3], level: u8) -> NoiseSample {
    let fade = fraction.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let derivative = fraction.map(|t| 30.0 * t * t * (t - 1.0) * (t - 1.0));
    let inverse_spacing = f64::from_bits((1023 - u64::from(level)) << 52);
    let mut output = NoiseSample {
        value: 0.0,
        gradient: [0.0; 3],
    };
    for (corner, gradient) in gradients.iter().enumerate() {
        let upper: [bool; 3] = std::array::from_fn(|axis| corner & (1 << axis) != 0);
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
            *output += (change * other * dot + product * gradient[axis]) * 0.5 * inverse_spacing;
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

    // 格点分解保留远处坐标低位与格心的半格偏移。
    #[test]
    fn lattice_split_preserves_distant_low_bits_and_half_cell_centers() {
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

    // 相同格点和局部小数的求值不依赖完整世界坐标的浮点表示。
    #[test]
    fn local_fractions_do_not_depend_on_full_world_float_coordinates() {
        let near = split(17, 5);
        let far = split(i64::MAX - 14, 5);
        assert_eq!(near.1.to_bits(), far.1.to_bits());
        assert_ne!(near.0, far.0);
        let shifted = evaluate_axes(1, 2, [(far.0, near.1); 3], 5);
        let direct = sample(
            1 ^ mix(0),
            2,
            5,
            WorldPos::new(SpaceId(0), [i64::MAX - 14; 3]),
        );
        assert_eq!(shifted.value.to_bits(), direct.value.to_bits());
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "保留优化前的局部余数除法作为逐位参考"
    )]
    fn reference(seed: u64, domain: u64, level: u8, pos: WorldPos) -> NoiseSample {
        let axes = pos.coords.map(|coord| {
            let (lattice, remainder) = decompose(coord, level);
            (lattice, remainder as f64 / (1_u128 << (level + 1)) as f64)
        });
        let fraction = axes.map(|axis| axis.1);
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
            let hash = lattice_hash(seed ^ mix(u64::from(pos.space.0)), domain, lattice);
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

    proptest! {
        // 整块角点缓存与直接采样均和优化前逐点求值保持值及导数逐位一致。
        #[test]
        fn cached_and_direct_noise_match_reference_bitwise(
            coords in any::<[i64; 3]>(), seed in any::<u64>(), level in space::CHUNK_LEVEL..64_u8,
        ) {
            check_cached_and_direct_noise(coords, seed, level)?;
        }

        // 噪声值与解析导数有限，且位于理论保守界内。
        #[test]
        fn values_and_analytic_gradients_stay_within_conservative_bounds(
            coords in any::<[i64; 3]>(), seed in any::<u64>(), level in 0_u8..64,
        ) {
            check_noise_bounds(coords, seed, level)?;
        }
    }

    fn check_cached_and_direct_noise(
        coords: [i64; 3],
        seed: u64,
        level: u8,
    ) -> Result<(), TestCaseError> {
        let pos = WorldPos::new(SpaceId(3), coords);
        let origin = space::ChunkKey::containing(pos).origin();
        let offset = coords.map(|coord| u8::try_from(coord.rem_euclid(space::CHUNK_EDGE)).unwrap());
        let window = NoiseWindow::new(seed, 11, level, origin);
        let cached = window.sample_offset(offset);
        let expected = reference(seed, 11, level, pos);
        prop_assert_eq!(cached.value.to_bits(), expected.value.to_bits());
        prop_assert_eq!(
            cached.gradient.map(f64::to_bits),
            expected.gradient.map(f64::to_bits)
        );
        let direct = sample(seed, 11, level, pos);
        prop_assert_eq!(direct.value.to_bits(), expected.value.to_bits());
        prop_assert_eq!(
            direct.gradient.map(f64::to_bits),
            expected.gradient.map(f64::to_bits)
        );
        Ok(())
    }

    fn check_noise_bounds(coords: [i64; 3], seed: u64, level: u8) -> Result<(), TestCaseError> {
        let value = sample(seed, 1, level, WorldPos::new(SpaceId(0), coords));
        prop_assert!(value.value.is_finite());
        prop_assert!((-1.0..=1.0).contains(&value.value));
        let spacing = f64::from_bits((1023 + u64::from(level)) << 52);
        for gradient in value.gradient {
            prop_assert!(gradient.is_finite());
            prop_assert!(
                gradient.abs()
                    <= f64::from(MAX_AXIS_DERIVATIVE.0)
                        / f64::from(MAX_AXIS_DERIVATIVE.1)
                        / spacing
                        + f64::EPSILON
            );
        }
        Ok(())
    }
}
