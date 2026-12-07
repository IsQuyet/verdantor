use std::io;

use crate::{
    BRICK_VOLUME, BrickVoxel, NaturalSample,
    codec::{ByteReader, invalid_data, write_u64},
};

/// 自然密度 4 档按需编码。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensityEncoding {
    /// 全部格心使用自然材料推导的饱和默认密度。
    Default,
    /// 全 Brick 使用同一标量密度。
    Constant,
    /// 位图 + 稀疏非默认密度数组。
    Bitmap,
    /// 完整 512 字节密度数组。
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
                present[index / 64] |= 1_u64 << (index % 64);
                values.push(sample.density());
            }
        }
        if values.is_empty() {
            return Self::Default;
        }
        let first = samples[0].density();
        if samples.iter().all(|sample| sample.density() == first) {
            return Self::Constant(first);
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

    pub(crate) fn get(&self, voxel: BrickVoxel, default: u8) -> u8 {
        match self {
            Self::Default => default,
            Self::Constant(value) => *value,
            Self::Dense(values) => values[voxel.linear()],
            Self::Bitmap { present, values } => {
                let linear = voxel.linear();
                let word_index = linear / 64;
                let bit = 1_u64 << (linear % 64);
                if present[word_index] & bit == 0 {
                    default
                } else {
                    let rank = present[..word_index]
                        .iter()
                        .map(|word| word.count_ones())
                        .sum::<u32>()
                        + (present[word_index] & (bit - 1)).count_ones();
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

    pub(crate) fn encode_bytes(&self, out: &mut Vec<u8>) {
        match self {
            Self::Default => out.push(0),
            Self::Constant(value) => {
                out.push(1);
                out.push(*value);
            }
            Self::Bitmap { present, values } => {
                out.push(2);
                for &word in present.iter() {
                    write_u64(out, word);
                }
                debug_assert_eq!(
                    values.len(),
                    present
                        .iter()
                        .map(|w| w.count_ones() as usize)
                        .sum::<usize>()
                );
                out.extend_from_slice(values);
            }
            Self::Dense(values) => {
                out.push(3);
                out.extend_from_slice(values.as_slice());
            }
        }
    }

    pub(crate) fn decode_bytes(reader: &mut ByteReader<'_>) -> io::Result<Self> {
        match reader.read_u8()? {
            0 => Ok(Self::Default),
            1 => Ok(Self::Constant(reader.read_u8()?)),
            2 => {
                let mut present = [0_u64; BRICK_VOLUME / 64];
                let mut count = 0_usize;
                for word in &mut present {
                    let w = reader.read_u64()?;
                    *word = w;
                    count += w.count_ones() as usize;
                }
                let values = reader.take(count)?.to_vec().into_boxed_slice();
                Ok(Self::Bitmap {
                    present: Box::new(present),
                    values,
                })
            }
            3 => {
                let bytes = reader.take(BRICK_VOLUME)?;
                let mut dense = Box::new([0_u8; BRICK_VOLUME]);
                dense.copy_from_slice(bytes);
                Ok(Self::Dense(dense))
            }
            _ => Err(invalid_data("invalid density payload tag")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NaturalId;

    #[test]
    fn four_density_tiers_encode_and_decode_exact_bytes() {
        for (count, encoding, bytes) in [
            (0, DensityEncoding::Default, 0),
            (1, DensityEncoding::Bitmap, 65),
            (447, DensityEncoding::Bitmap, 511),
            (448, DensityEncoding::Dense, 512),
        ] {
            let samples = std::array::from_fn(|i| {
                let density = if i < count { 128 + (i % 2) as u8 } else { 255 };
                NaturalSample::new(NaturalId(0), density).unwrap()
            });
            let payload = DensityPayload::encode(&samples);
            assert_eq!(payload.encoding(), encoding);
            assert_eq!(payload.heap_bytes(), bytes);
            for voxel in BrickVoxel::all() {
                assert_eq!(payload.get(voxel, 255), samples[voxel.linear()].density());
            }
        }
        let constant = [NaturalSample::new(NaturalId(0), 144).unwrap(); BRICK_VOLUME];
        let payload = DensityPayload::encode(&constant);
        assert_eq!(payload.encoding(), DensityEncoding::Constant);
        assert_eq!(payload.heap_bytes(), 0);
    }
}
