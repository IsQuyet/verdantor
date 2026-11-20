use crate::{BRICK_VOLUME, BrickIndex, NaturalSample};

/// 密度的内存编码档位，不包含自然材料编码。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityEncoding {
    /// 所有位置均使用由自然材料推导的饱和值。
    Default,
    /// 全 Brick 密度相同。
    Constant,
    /// 存在位图与按索引排序的详细密度。
    Bitmap,
    /// 完整的连续密度数组。
    Dense,
}

#[derive(Debug, Clone)]
pub(crate) enum DensityPayload {
    Default,
    Constant(u8),
    Bitmap {
        present: Box<[u64; BRICK_VOLUME / 64]>,
        values: Box<[u8]>,
    },
    Dense(Box<[u8; BRICK_VOLUME]>),
}

impl DensityPayload {
    pub(crate) fn uniform(sample: NaturalSample) -> Self {
        if sample.density() == NaturalSample::saturated(sample.material()).density() {
            Self::Default
        } else {
            Self::Constant(sample.density())
        }
    }

    pub(crate) fn encode(samples: &[NaturalSample; BRICK_VOLUME]) -> Self {
        let mut present = [0_u64; BRICK_VOLUME / 64];
        let mut values = Vec::new();
        for (index, &sample) in samples.iter().enumerate() {
            let default = NaturalSample::saturated(sample.material()).density();
            if sample.density() != default {
                present[index / 64] |= 1 << (index % 64);
                values.push(sample.density());
            }
        }
        if values.is_empty() {
            return Self::Default;
        }
        let density = samples[0].density();
        if samples.iter().all(|sample| sample.density() == density) {
            return Self::Constant(density);
        }
        if size_of_val(&present) + values.len() < BRICK_VOLUME {
            Self::Bitmap {
                present: Box::new(present),
                values: values.into_boxed_slice(),
            }
        } else {
            Self::Dense(Box::new(samples.map(NaturalSample::density)))
        }
    }

    pub(crate) fn get(&self, index: BrickIndex, default: u8) -> u8 {
        match self {
            Self::Default => default,
            Self::Constant(value) => *value,
            Self::Dense(values) => values[index.linear()],
            Self::Bitmap { present, values } => {
                let linear = index.linear();
                let word_index = linear / 64;
                let lower_bits = (1_u64 << (linear % 64)) - 1;
                if present[word_index] & (1 << (linear % 64)) == 0 {
                    default
                } else {
                    let rank = present[..word_index]
                        .iter()
                        .map(|word| word.count_ones())
                        .sum::<u32>()
                        + (present[word_index] & lower_bits).count_ones();
                    values[rank as usize]
                }
            }
        }
    }

    pub(crate) const fn encoding(&self) -> DensityEncoding {
        match self {
            Self::Default => DensityEncoding::Default,
            Self::Constant(_) => DensityEncoding::Constant,
            Self::Bitmap { .. } => DensityEncoding::Bitmap,
            Self::Dense(_) => DensityEncoding::Dense,
        }
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        match self {
            Self::Default | Self::Constant(_) => 0,
            Self::Bitmap { present, values } => size_of_val(present.as_ref()) + values.len(),
            Self::Dense(_) => BRICK_VOLUME,
        }
    }

    pub(crate) fn clone_heap_bytes(&self) -> usize {
        // 所有详细密度分配均为定长 Box，Clone 保留与源相同的载荷长度。
        self.heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::NaturalId;

    // 密度档位来自实际差异字节且切换无损。
    #[test]
    fn density_encoding_tracks_actual_payload_bytes_without_loss() {
        for (count, encoding, bytes) in [
            (0, DensityEncoding::Default, 0),
            (1, DensityEncoding::Bitmap, 65),
            (31, DensityEncoding::Bitmap, 95),
            (32, DensityEncoding::Bitmap, 96),
            (256, DensityEncoding::Bitmap, 320),
            (447, DensityEncoding::Bitmap, 511),
            (448, DensityEncoding::Dense, 512),
            (512, DensityEncoding::Dense, 512),
        ] {
            let samples = std::array::from_fn(|index| {
                let density = if index < count {
                    128 + u8::from(index % 2 == 0)
                } else {
                    255
                };
                NaturalSample::new(NaturalId(0), density).unwrap()
            });
            let payload = DensityPayload::encode(&samples);
            assert_eq!(payload.encoding(), encoding);
            assert_eq!(payload.heap_bytes(), bytes);
            for index in BrickIndex::all() {
                assert_eq!(payload.get(index, 255), samples[index.linear()].density());
            }
        }
        let constant = [NaturalSample::new(NaturalId(0), 144).unwrap(); BRICK_VOLUME];
        assert_eq!(
            DensityPayload::encode(&constant).encoding(),
            DensityEncoding::Constant
        );
    }

    // 均匀快路径对每个合法密度都与数组编码具有相同表示及逐格结果。
    #[test]
    fn uniform_density_encoding_matches_array_encoding_for_all_valid_densities() {
        for density in u8::MIN..=u8::MAX {
            let material = NaturalId(u16::from(density < NaturalSample::SURFACE));
            let sample = NaturalSample::new(material, density).unwrap();
            let uniform = DensityPayload::uniform(sample);
            let encoded = DensityPayload::encode(&[sample; BRICK_VOLUME]);
            assert_eq!(uniform.encoding(), encoded.encoding(), "density={density}");
            assert_eq!(
                uniform.heap_bytes(),
                encoded.heap_bytes(),
                "density={density}"
            );
            assert_eq!(
                uniform.clone_heap_bytes(),
                uniform.heap_bytes(),
                "density={density}",
            );
            for index in BrickIndex::all() {
                assert_eq!(
                    uniform.get(index, NaturalSample::saturated(material).density()),
                    encoded.get(index, NaturalSample::saturated(material).density()),
                    "density={density}, index={index:?}",
                );
            }
        }
    }

    fn check_sample_round_trip(values: &[u8]) -> proptest::test_runner::TestCaseResult {
        let samples = std::array::from_fn(|index| {
            let density = values[index];
            NaturalSample::new(NaturalId(u16::from(density < 128)), density).unwrap()
        });
        let payload = DensityPayload::encode(&samples);
        for index in BrickIndex::all() {
            let sample = samples[index.linear()];
            let default = NaturalSample::saturated(sample.material()).density();
            prop_assert_eq!(payload.get(index, default), sample.density());
        }
        Ok(())
    }

    proptest! {
        // 任意合法采样能逐格无损读取。
        #[test]
        fn arbitrary_valid_samples_round_trip_without_loss(
            values in prop::collection::vec(any::<u8>(), BRICK_VOLUME),
        ) {
            check_sample_round_trip(&values)?;
        }
    }
}
