use voxel::{MemoryUsage, NaturalSample};
use world_state::SourceManifest;

use crate::{ChunkNeighborhood, MeshError, neighborhood::NATURAL_SAMPLE_EDGE};

/// 固定邻域的稠密采样，提取器共享角序、中心差分与三线性梯度规则。
#[derive(Debug, Default)]
pub(crate) struct NaturalField {
    samples: Vec<NaturalSample>,
}

impl NaturalField {
    pub(crate) fn prepare(
        &mut self,
        neighborhood: &ChunkNeighborhood,
        sources: &mut SourceManifest,
    ) -> Result<bool, MeshError> {
        neighborhood.decode_natural(&mut self.samples, sources)
    }

    pub(crate) fn sample(&self, index: [usize; 3]) -> NaturalSample {
        self.samples[linear(index, NATURAL_SAMPLE_EDGE)]
    }

    pub(crate) fn cell(&self, base: [usize; 3]) -> [NaturalSample; 8] {
        std::array::from_fn(|corner| self.sample(corner_index(base, corner)))
    }

    /// base 使用稠密缓冲索引，调用方保证其八角及一格梯度边带均位于固定输入中。
    pub(crate) fn normal(&self, base: [usize; 3], fraction: [f64; 3]) -> Option<[f64; 3]> {
        let mut gradient = [0.0; 3];
        for corner in 0..8 {
            let center = corner_index(base, corner);
            let weight = fraction
                .iter()
                .enumerate()
                .map(|(axis, &value)| {
                    if corner & (1 << axis) == 0 {
                        1.0 - value
                    } else {
                        value
                    }
                })
                .product::<f64>();
            for axis in 0..3 {
                let mut lower = center;
                let mut upper = center;
                lower[axis] -= 1;
                upper[axis] += 1;
                gradient[axis] += weight
                    * (f64::from(self.sample(upper).density())
                        - f64::from(self.sample(lower).density()))
                    * 0.5;
            }
        }
        let length_squared: f64 = gradient.into_iter().map(|value| value * value).sum();
        (length_squared > 0.0).then(|| {
            let length = length_squared.sqrt();
            gradient.map(|value| value / length)
        })
    }

    pub(crate) fn memory_usage(&self) -> MemoryUsage {
        MemoryUsage {
            inline_bytes: size_of::<Self>(),
            heap_bytes: self.samples.capacity() * size_of::<NaturalSample>(),
        }
    }
}

pub(crate) const fn linear([x, y, z]: [usize; 3], edge: usize) -> usize {
    x + edge * (y + edge * z)
}

fn corner_index(base: [usize; 3], corner: usize) -> [usize; 3] {
    std::array::from_fn(|axis| base[axis] + usize::from(corner & (1 << axis) != 0))
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;

    use super::*;

    // 常量场没有唯一梯度方向。
    #[test]
    fn constant_field_has_no_unique_gradient_direction() {
        let field = NaturalField {
            samples: vec![
                NaturalSample::from_density(64, NonZeroU16::MIN);
                NATURAL_SAMPLE_EDGE.pow(3)
            ],
        };
        assert_eq!(field.normal([2; 3], [0.5; 3]), None);
    }

    // 解析线性场在单元各处都沿同一外部方向。
    #[test]
    fn linear_field_preserves_outward_gradient_throughout_cell() {
        let edge = NATURAL_SAMPLE_EDGE;
        let field = NaturalField {
            samples: (0..edge.pow(3))
                .map(|slot| {
                    let x = i32::try_from(slot % edge).unwrap();
                    let y = i32::try_from(slot / edge % edge).unwrap();
                    let z = i32::try_from(slot / edge.pow(2)).unwrap();
                    let density = u8::try_from(128 + x + 2 * y - 3 * z).unwrap();
                    NaturalSample::from_density(density, NonZeroU16::MIN)
                })
                .collect(),
        };
        let expected = [1.0, 2.0, -3.0].map(|value| value / 14.0_f64.sqrt());
        for fraction in [[0.0; 3], [1.0; 3], [0.2, 0.3, 0.7]] {
            let normal = field.normal([2; 3], fraction).unwrap();
            for (actual, expected) in normal.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 0.000_000_000_000_001);
            }
        }
        let samples = field.cell([2; 3]);
        for (corner, sample) in samples.into_iter().enumerate() {
            assert_eq!(sample, field.sample(corner_index([2; 3], corner)));
        }
    }
}
