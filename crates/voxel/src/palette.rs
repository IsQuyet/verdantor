use std::{io, mem::size_of};

use crate::{
    BRICK_VOLUME, BrickVoxel, ColumnMask,
    codec::{ByteReader, invalid_data, write_u16, write_u64},
};

const DIRECT_THRESHOLD: usize = 256;
const PALETTE_RETURN_THRESHOLD: usize = 128;

/// 单列编号 Brick 当前使用的内存编码档位。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdEncoding {
    Uniform,
    Palette { bits: u8, entries: usize },
    Direct,
}

#[derive(Debug, Clone)]
enum Storage<Id> {
    Uniform(Id),
    Palette {
        entries: Vec<Id>,
        bits: u8,
        indices: Box<[u64]>,
        mask: ColumnMask,
    },
    Direct {
        ids: Box<[Id; BRICK_VOLUME]>,
        mask: ColumnMask,
    },
}

impl<Id> Storage<Id> {
    fn heap_bytes(&self) -> usize {
        match self {
            Self::Uniform(_) => 0,
            Self::Palette {
                entries, indices, ..
            } => entries.capacity() * size_of::<Id>() + size_of_val(indices.as_ref()),
            Self::Direct { .. } => size_of::<[Id; BRICK_VOLUME]>(),
        }
    }
}

/// 不可变单列编号 Brick（`Uniform` / 1-2-4-8 bit `Palette` / `Direct`）。
#[derive(Debug, Clone)]
pub struct PaletteBrick<Id> {
    storage: Storage<Id>,
}

impl<Id: Copy + Eq + Default> PaletteBrick<Id> {
    #[must_use]
    pub const fn uniform(value: Id) -> Self {
        Self {
            storage: Storage::Uniform(value),
        }
    }

    #[must_use]
    pub fn from_array(values: &[Id; BRICK_VOLUME]) -> Self {
        Self::encode(values, DIRECT_THRESHOLD)
    }

    fn encode(values: &[Id; BRICK_VOLUME], direct_threshold: usize) -> Self {
        let mut entries = Vec::new();
        let mut codes = [0_u8; BRICK_VOLUME];
        for (code, &value) in codes.iter_mut().zip(values) {
            let index = if let Some(pos) = entries.iter().position(|&entry| entry == value) {
                pos
            } else {
                entries.push(value);
                if entries.len() >= direct_threshold {
                    return Self {
                        storage: Storage::Direct {
                            ids: Box::new(*values),
                            mask: ColumnMask::from_ids(values),
                        },
                    };
                }
                entries.len() - 1
            };
            *code = index as u8;
        }
        if entries.len() == 1 {
            return Self::uniform(values[0]);
        }
        let bits = bits_for(entries.len());
        let mut indices = vec![0; BRICK_VOLUME * usize::from(bits) / 64].into_boxed_slice();
        for (index, code) in codes.into_iter().enumerate() {
            write_code(&mut indices, bits, index, code);
        }
        entries.shrink_to_fit();
        Self {
            storage: Storage::Palette {
                entries,
                bits,
                indices,
                mask: ColumnMask::from_ids(values),
            },
        }
    }

    #[must_use]
    pub fn get(&self, voxel: BrickVoxel) -> Id {
        self.get_linear(voxel.linear())
    }

    #[inline]
    pub(crate) fn get_linear(&self, index: usize) -> Id {
        match &self.storage {
            Storage::Uniform(value) => *value,
            Storage::Palette {
                entries,
                bits,
                indices,
                ..
            } => entries[usize::from(read_code(indices, *bits, index))],
            Storage::Direct { ids, .. } => ids[index],
        }
    }

    /// 线性高速解包到连续数组（避免逐格重复位解算）。
    pub fn decode_into(&self, output: &mut [Id; BRICK_VOLUME]) {
        match &self.storage {
            Storage::Uniform(value) => output.fill(*value),
            Storage::Direct { ids, .. } => output.copy_from_slice(ids.as_slice()),
            Storage::Palette {
                entries,
                bits,
                indices,
                ..
            } => {
                let bits = usize::from(*bits);
                let codes_per_word = 64 / bits;
                let code_mask = (1_u64 << bits) - 1;
                for (word_idx, &word) in indices.iter().enumerate() {
                    let mut w = word;
                    let base = word_idx * codes_per_word;
                    for out in &mut output[base..base + codes_per_word] {
                        *out = entries[(w & code_mask) as usize];
                        w >>= bits;
                    }
                }
            }
        }
    }

    #[must_use]
    pub fn edited(&self, edits: &[(BrickVoxel, Id)]) -> Self {
        let mut output = self.clone();
        for &(voxel, value) in edits {
            output.set(voxel, value);
        }
        output
    }

    pub(crate) fn set(&mut self, voxel: BrickVoxel, value: Id) {
        if self.get(voxel) == value {
            return;
        }
        let none = Id::default();
        match &mut self.storage {
            Storage::Uniform(previous) => {
                let previous = *previous;
                let mut indices = vec![0; BRICK_VOLUME / 64].into_boxed_slice();
                write_code(&mut indices, 1, voxel.linear(), 1);
                let mut mask = ColumnMask::uniform(previous != none);
                mask.set(voxel, value != none);
                self.storage = Storage::Palette {
                    entries: vec![previous, value],
                    bits: 1,
                    indices,
                    mask,
                };
            }
            Storage::Palette {
                entries,
                bits,
                indices,
                mask,
            } => {
                let code = if let Some(code) = entries.iter().position(|&entry| entry == value) {
                    code
                } else {
                    if entries.len() + 1 >= DIRECT_THRESHOLD {
                        let mut ids = Box::new([none; BRICK_VOLUME]);
                        for (linear, id) in ids.iter_mut().enumerate() {
                            *id = entries[usize::from(read_code(indices, *bits, linear))];
                        }
                        ids[voxel.linear()] = value;
                        mask.set(voxel, value != none);
                        self.storage = Storage::Direct { ids, mask: *mask };
                        return;
                    }
                    entries.push(value);
                    let new_bits = bits_for(entries.len());
                    if new_bits != *bits {
                        let mut expanded =
                            vec![0; BRICK_VOLUME * usize::from(new_bits) / 64].into_boxed_slice();
                        for linear in 0..BRICK_VOLUME {
                            write_code(
                                &mut expanded,
                                new_bits,
                                linear,
                                read_code(indices, *bits, linear),
                            );
                        }
                        *indices = expanded;
                        *bits = new_bits;
                    }
                    entries.len() - 1
                };
                write_code(indices, *bits, voxel.linear(), code as u8);
                mask.set(voxel, value != none);
            }
            Storage::Direct { ids, mask } => {
                ids[voxel.linear()] = value;
                mask.set(voxel, value != none);
            }
        }
    }

    /// 清理死条目并按滞回规则降档（`Direct` 仅在活条目 `<= 128` 时回退 `Palette`）。
    #[must_use]
    pub fn compacted(&self) -> Self {
        if self.uniform_value().is_some() {
            return self.clone();
        }
        let mut values = [Id::default(); BRICK_VOLUME];
        self.decode_into(&mut values);
        let threshold = if matches!(self.storage, Storage::Direct { .. }) {
            PALETTE_RETURN_THRESHOLD + 1
        } else {
            DIRECT_THRESHOLD
        };
        Self::encode(&values, threshold)
    }

    /// 检查砖内是否实际存在满足谓词的 ID：
    /// 调色板未命中时以 `O(P)` 零解包直接返回 `false`；仅当调色板命中候选条目时才扫描
    /// 压缩位码（最坏 `O(512)`）以兼容含死条目的未压缩砖，避免误报。
    #[must_use]
    pub fn any_active_entry(&self, pred: impl Fn(Id) -> bool) -> bool {
        match &self.storage {
            Storage::Uniform(value) => pred(*value),
            Storage::Palette {
                entries,
                bits,
                indices,
                ..
            } => {
                if !entries.iter().any(|&id| pred(id)) {
                    return false;
                }
                let bits = usize::from(*bits);
                let codes_per_word = 64 / bits;
                let code_mask = (1_u64 << bits) - 1;
                for &word in indices.iter() {
                    let mut w = word;
                    for _ in 0..codes_per_word {
                        if pred(entries[(w & code_mask) as usize]) {
                            return true;
                        }
                        w >>= bits;
                    }
                }
                false
            }
            Storage::Direct { ids, .. } => ids.iter().any(|&id| pred(id)),
        }
    }

    #[must_use]
    pub const fn uniform_value(&self) -> Option<Id> {
        match self.storage {
            Storage::Uniform(value) => Some(value),
            _ => None,
        }
    }

    #[must_use]
    pub fn encoding(&self) -> IdEncoding {
        match &self.storage {
            Storage::Uniform(_) => IdEncoding::Uniform,
            Storage::Palette { bits, entries, .. } => IdEncoding::Palette {
                bits: *bits,
                entries: entries.len(),
            },
            Storage::Direct { .. } => IdEncoding::Direct,
        }
    }

    #[must_use]
    pub fn mask(&self) -> ColumnMask {
        let none = Id::default();
        match &self.storage {
            Storage::Uniform(value) => ColumnMask::uniform(*value != none),
            Storage::Palette { mask, .. } | Storage::Direct { mask, .. } => *mask,
        }
    }

    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.storage.heap_bytes()
    }
}

impl<Id: Copy + Eq + Default> PaletteBrick<Id> {
    pub(crate) fn encode_tagged(&self, out: &mut Vec<u8>, to_u16: fn(Id) -> u16) {
        match &self.storage {
            Storage::Uniform(value) => {
                out.push(0);
                write_u16(out, to_u16(*value));
            }
            Storage::Palette {
                entries,
                bits,
                indices,
                ..
            } => {
                debug_assert!(!entries.is_empty() && entries.len() < DIRECT_THRESHOLD);
                out.push(1);
                out.push(*bits);
                out.push(entries.len() as u8);
                for &entry in entries {
                    write_u16(out, to_u16(entry));
                }
                for &word in indices.iter() {
                    write_u64(out, word);
                }
            }
            Storage::Direct { ids, .. } => {
                out.push(2);
                for &id in ids.iter() {
                    write_u16(out, to_u16(id));
                }
            }
        }
    }

    pub(crate) fn decode_tagged(
        reader: &mut ByteReader<'_>,
        from_u16: fn(u16) -> Id,
    ) -> io::Result<Self> {
        let tag = reader.read_u8()?;
        Self::decode_with_tag(tag, reader, from_u16)
    }

    pub(crate) fn decode_with_tag(
        tag: u8,
        reader: &mut ByteReader<'_>,
        from_u16: fn(u16) -> Id,
    ) -> io::Result<Self> {
        match tag {
            0 => Ok(Self::uniform(from_u16(reader.read_u16()?))),
            1 => {
                let bits = reader.read_u8()?;
                if !matches!(bits, 1 | 2 | 4 | 8) {
                    return Err(invalid_data("invalid palette bit width"));
                }
                let entry_count = usize::from(reader.read_u8()?);
                if entry_count == 0 || entry_count > (1_usize << bits) {
                    return Err(invalid_data("invalid palette entry count"));
                }
                let mut entries = Vec::with_capacity(entry_count);
                for _ in 0..entry_count {
                    entries.push(from_u16(reader.read_u16()?));
                }
                let word_count = BRICK_VOLUME * usize::from(bits) / 64;
                let mut indices = Vec::with_capacity(word_count);
                for _ in 0..word_count {
                    indices.push(reader.read_u64()?);
                }
                let indices = indices.into_boxed_slice();
                let bits_usize = usize::from(bits);
                let codes_per_word = 64 / bits_usize;
                let code_mask = (1_u64 << bits_usize) - 1;
                let none = Id::default();
                let mut mask = ColumnMask::uniform(false);
                for (word_idx, &word) in indices.iter().enumerate() {
                    let mut w = word;
                    let base = word_idx * codes_per_word;
                    for offset in 0..codes_per_word {
                        let code = (w & code_mask) as usize;
                        w >>= bits_usize;
                        let Some(&id) = entries.get(code) else {
                            return Err(invalid_data("palette code out of bounds"));
                        };
                        if id != none {
                            mask.set_linear(base + offset);
                        }
                    }
                }
                Ok(Self {
                    storage: Storage::Palette {
                        entries,
                        bits,
                        indices,
                        mask,
                    },
                })
            }
            2 => {
                let bytes = reader.take(BRICK_VOLUME * 2)?;
                let mut ids = Box::new([Id::default(); BRICK_VOLUME]);
                for (dst, pair) in ids.iter_mut().zip(bytes.chunks_exact(2)) {
                    *dst = from_u16(u16::from_le_bytes([pair[0], pair[1]]));
                }
                let mask = ColumnMask::from_ids(&ids);
                Ok(Self {
                    storage: Storage::Direct { ids, mask },
                })
            }
            _ => Err(invalid_data("invalid palette brick encoding tag")),
        }
    }
}

const fn bits_for(entries: usize) -> u8 {
    match entries {
        0..=2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    }
}

#[inline]
fn read_code(indices: &[u64], bits: u8, index: usize) -> u8 {
    let offset = index * usize::from(bits);
    ((indices[offset / 64] >> (offset % 64)) & ((1_u64 << bits) - 1)) as u8
}

#[inline]
fn write_code(indices: &mut [u64], bits: u8, index: usize, code: u8) {
    let offset = index * usize::from(bits);
    let shift = offset % 64;
    let mask = ((1_u64 << bits) - 1) << shift;
    let word = &mut indices[offset / 64];
    *word = (*word & !mask) | (u64::from(code) << shift);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BlockId;

    #[test]
    fn palette_widths_and_direct_round_trip() {
        for (kinds, expected) in [
            (1_u16, IdEncoding::Uniform),
            (
                2,
                IdEncoding::Palette {
                    bits: 1,
                    entries: 2,
                },
            ),
            (
                3,
                IdEncoding::Palette {
                    bits: 2,
                    entries: 3,
                },
            ),
            (
                5,
                IdEncoding::Palette {
                    bits: 4,
                    entries: 5,
                },
            ),
            (
                17,
                IdEncoding::Palette {
                    bits: 8,
                    entries: 17,
                },
            ),
            (256, IdEncoding::Direct),
        ] {
            let values = std::array::from_fn(|i| BlockId((i as u16) % kinds));
            let brick = PaletteBrick::from_array(&values);
            assert_eq!(brick.encoding(), expected);
            let mut decoded = [BlockId(0); BRICK_VOLUME];
            brick.decode_into(&mut decoded);
            assert_eq!(decoded, values);
        }
    }

    #[test]
    fn palette_upgrade_and_hysteresis_compaction() {
        let mut brick = PaletteBrick::uniform(BlockId(0));
        for i in 1..=256_u16 {
            brick.set(BrickVoxel::new(i).unwrap(), BlockId(i));
        }
        assert_eq!(brick.encoding(), IdEncoding::Direct);
        // 清回至 129 个唯一值仍保留 Direct，<= 128 个唯一值才退回 Palette。
        let edits_129: Vec<_> = (129..=256_u16)
            .map(|i| (BrickVoxel::new(i).unwrap(), BlockId(0)))
            .collect();
        let stay_direct = brick.edited(&edits_129).compacted();
        assert_eq!(stay_direct.encoding(), IdEncoding::Direct);
        let drop_one = stay_direct
            .edited(&[(BrickVoxel::new(128).unwrap(), BlockId(0))])
            .compacted();
        assert!(matches!(
            drop_one.encoding(),
            IdEncoding::Palette {
                bits: 8,
                entries: 128
            }
        ));
        let clear_all: Vec<_> = (1..128_u16)
            .map(|i| (BrickVoxel::new(i).unwrap(), BlockId(0)))
            .collect();
        let uniform = drop_one.edited(&clear_all).compacted();
        assert_eq!(uniform.uniform_value(), Some(BlockId(0)));
        assert_eq!(uniform.heap_bytes(), 0);
    }
}
