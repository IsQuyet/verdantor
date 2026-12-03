use voxel::{BRICK_VOLUME, NaturalId, NaturalSample};

use super::{
    CodecError, Result,
    wire::{Reader, put_varint},
};

const DEFAULT: u8 = 0;
const CONSTANT: u8 = 1;
const SPARSE: u8 = 2;
const BITMAP: u8 = 3;
const DENSE: u8 = 4;
const MASK_BYTES: usize = BRICK_VOLUME / 8;
const SPARSE_LIMIT: usize = MASK_BYTES / 2;
const DENSE_LIMIT: usize = BRICK_VOLUME - MASK_BYTES;

pub(super) fn update_schema(hash: &mut blake3::Hasher) {
    hash.update(b"density:tag,uleb32-length,u8-values;sparse:u16le-positions;bitmap:lsb\0");
    hash.update(&[
        DEFAULT,
        CONSTANT,
        SPARSE,
        BITMAP,
        DENSE,
        NaturalSample::SURFACE,
        NaturalSample::UNITS_PER_VOXEL,
    ]);
    for value in [MASK_BYTES, SPARSE_LIMIT, DENSE_LIMIT] {
        hash.update(&(value as u64).to_le_bytes());
    }
}

pub(super) fn encode(out: &mut Vec<u8>, samples: &[NaturalSample; BRICK_VOLUME]) {
    let mut mask = [0_u8; MASK_BYTES];
    let mut positions = Vec::new();
    let mut values = Vec::new();
    for (index, &sample) in (0_u16..).zip(samples) {
        if sample.density() != NaturalSample::saturated(sample.material()).density() {
            let i = usize::from(index);
            mask[i / 8] |= 1 << (i % 8);
            positions.push(index.to_le_bytes());
            values.push(sample.density());
        }
    }
    let n = values.len();
    let density = samples[0].density();
    let (tag, len) = if n == 0 {
        (DEFAULT, 0)
    } else if samples.iter().all(|sample| sample.density() == density) {
        (CONSTANT, 1)
    } else if n < SPARSE_LIMIT {
        (SPARSE, 3 * n)
    } else if n < DENSE_LIMIT {
        (BITMAP, MASK_BYTES + n)
    } else {
        (DENSE, BRICK_VOLUME)
    };
    out.push(tag);
    // 最大密度载荷等于一个 Brick 的格数。
    put_varint(out, u32::try_from(len).unwrap_or(u32::MAX));
    match tag {
        CONSTANT => out.push(density),
        SPARSE => {
            out.extend(positions.into_iter().flatten());
            out.extend(values);
        }
        BITMAP => {
            out.extend(mask);
            out.extend(values);
        }
        DENSE => out.extend(samples.iter().map(|s| s.density())),
        _ => {}
    }
}

pub(super) fn decode(
    reader: &mut Reader<'_>,
    ids: &[NaturalId; BRICK_VOLUME],
) -> Result<[NaturalSample; BRICK_VOLUME]> {
    let tag = reader.byte()?;
    let len = reader.varint()? as usize;
    let bytes = reader.bytes(len)?;
    let mut densities = ids.map(|id| NaturalSample::saturated(id).density());
    match (tag, len) {
        (DEFAULT, 0) => {}
        (CONSTANT, 1) => densities.fill(bytes[0]),
        (SPARSE, 3..) if len.is_multiple_of(3) && len / 3 < SPARSE_LIMIT => {
            let count = len / 3;
            let (indices, values) = bytes.split_at(2 * count);
            let mut reader = Reader::new(indices);
            let mut previous = None;
            for &value in values {
                let index = usize::from(u16::from_le_bytes(reader.array()?));
                if previous.is_some_and(|p| p >= index) {
                    return Err(CodecError::Density);
                }
                *densities.get_mut(index).ok_or(CodecError::Density)? = value;
                previous = Some(index);
            }
        }
        (BITMAP, MASK_BYTES..) => {
            let (mask, values) = bytes.split_at(MASK_BYTES);
            let mut values = Reader::new(values);
            for (i, density) in densities.iter_mut().enumerate() {
                if mask[i / 8] & (1 << (i % 8)) != 0 {
                    *density = values.byte()?;
                }
            }
            values.end()?;
        }
        (DENSE, BRICK_VOLUME) => densities.copy_from_slice(bytes),
        _ => return Err(CodecError::Density),
    }
    let mut samples = [NaturalSample::AIR; BRICK_VOLUME];
    for ((item, &id), density) in samples.iter_mut().zip(ids).zip(densities) {
        *item = NaturalSample::new(id, density)?;
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 固定规范中稀疏与位图、位图与完整数组交界，保留按索引读取的精确密度。
    #[test]
    fn density_modes_follow_content_at_all_thresholds() {
        let ids = [NaturalId(0); BRICK_VOLUME];
        for (count, tag, len) in [
            (0, DEFAULT, 0),
            (1, SPARSE, 3),
            (31, SPARSE, 93),
            (32, BITMAP, 96),
            (447, BITMAP, 511),
            (448, DENSE, 512),
            (512, DENSE, 512),
        ] {
            let samples = std::array::from_fn(|i| {
                let value = if i < count {
                    140 + u8::from(i % 2 == 0)
                } else {
                    255
                };
                NaturalSample::new(ids[i], value).unwrap()
            });
            let mut bytes = Vec::new();
            encode(&mut bytes, &samples);
            let mut header = Reader::new(&bytes);
            assert_eq!(
                (header.byte().unwrap(), header.varint().unwrap()),
                (tag, len)
            );
            let mut reader = Reader::new(&bytes);
            assert_eq!(decode(&mut reader, &ids).unwrap(), samples);
            reader.end().unwrap();
        }
        let constant = [NaturalSample::new(NaturalId(0), 146).unwrap(); BRICK_VOLUME];
        let mut bytes = Vec::new();
        encode(&mut bytes, &constant);
        assert_eq!(bytes, [CONSTANT, 1, 146]);
        assert_eq!(decode(&mut Reader::new(&bytes), &ids).unwrap(), constant);
    }
}
