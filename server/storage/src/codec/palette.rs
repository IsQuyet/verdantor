use std::collections::{HashMap, hash_map::Entry};

use voxel::BRICK_VOLUME;

use super::{
    CodecError, Result,
    wire::{Reader, put_varint},
};

const UNIFORM: u8 = 0;
const PALETTE: u8 = 1;
const DIRECT: u8 = 2;
const DIRECT_THRESHOLD: usize = 256;

pub(super) fn update_schema(hash: &mut blake3::Hasher) {
    hash.update(b"palette:tag,uleb32-count,uleb32-first-occurrence,lsb-packed;direct:u32le\0");
    hash.update(&[UNIFORM, PALETTE, DIRECT]);
    hash.update(&(DIRECT_THRESHOLD as u64).to_le_bytes());
}

pub(super) fn encode(out: &mut Vec<u8>, ids: &[u32; BRICK_VOLUME]) {
    if ids.iter().all(|&id| id == ids[0]) {
        out.push(UNIFORM);
        put_varint(out, 1);
        put_varint(out, ids[0]);
        return;
    }
    let mut membership = HashMap::new();
    let mut palette = Vec::new();
    let mut indices = [0_u32; BRICK_VOLUME];
    for (&id, index) in ids.iter().zip(&mut indices) {
        let next = u32::try_from(palette.len()).unwrap_or(u32::MAX);
        *index = match membership.entry(id) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                palette.push(id);
                if palette.len() == DIRECT_THRESHOLD {
                    out.extend_from_slice(&[DIRECT, 0]);
                    for id in ids {
                        out.extend_from_slice(&id.to_le_bytes());
                    }
                    return;
                }
                *entry.insert(next)
            }
        };
    }
    out.push(PALETTE);
    put_varint(out, u32::try_from(palette.len()).unwrap_or(u32::MAX));
    let width = (palette.len() - 1).ilog2() + 1;
    for id in palette {
        put_varint(out, id);
    }
    let mut accumulator = 0_u32;
    let mut used = 0;
    for index in indices {
        accumulator |= index << used;
        used += width;
        if used >= 8 {
            out.push(accumulator.to_le_bytes()[0]);
            accumulator >>= 8;
            used -= 8;
        }
    }
    debug_assert_eq!(used, 0);
}

pub(super) fn decode(reader: &mut Reader<'_>) -> Result<[u32; BRICK_VOLUME]> {
    let tag = reader.byte()?;
    let count = reader.varint()? as usize;
    let mut ids = [0; BRICK_VOLUME];
    match (tag, count) {
        (UNIFORM, 1) => ids.fill(reader.varint()?),
        (DIRECT, 0) => {
            for id in &mut ids {
                *id = u32::from_le_bytes(reader.array()?);
            }
        }
        (PALETTE, 2..DIRECT_THRESHOLD) => {
            let mut palette = [0; DIRECT_THRESHOLD];
            for id in &mut palette[..count] {
                *id = reader.varint()?;
            }
            let width = (count - 1).ilog2() + 1;
            let mask = (1 << width) - 1;
            let mut accumulator = 0_u32;
            let mut available = 0;
            for id in &mut ids {
                if available < width {
                    accumulator |= u32::from(reader.byte()?) << available;
                    available += 8;
                }
                let index = (accumulator & mask) as usize;
                *id = *palette[..count].get(index).ok_or(CodecError::Palette)?;
                accumulator >>= width;
                available -= width;
            }
        }
        _ => return Err(CodecError::Palette),
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    // 任意首次出现次序与非字节对齐索引均逐格恢复，256 个活编号起使用 Direct。
    #[test]
    fn bit_width_and_direct_threshold_preserve_u32_ids() {
        for (count, tag) in [
            (1, UNIFORM),
            (3, PALETTE),
            (7, PALETTE),
            (129, PALETTE),
            (255, PALETTE),
            (256, DIRECT),
            (512, DIRECT),
        ] {
            let ids = std::array::from_fn(|i| u32::MAX - u32::try_from(i % count).unwrap());
            let mut bytes = Vec::new();
            encode(&mut bytes, &ids);
            assert_eq!(bytes[0], tag);
            let mut reader = Reader::new(&bytes);
            assert_eq!(decode(&mut reader).unwrap(), ids);
            reader.end().unwrap();
        }
    }
}
