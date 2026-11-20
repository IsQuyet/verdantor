use std::mem::size_of;

use crate::{BRICK_VOLUME, BrickIndex, ColumnId, ColumnMask};

const DIRECT_THRESHOLD: usize = 256;
const PALETTE_RETURN_THRESHOLD: usize = 128;

/// 材料编号 Brick 当前采用的内存编码，不是存档格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdEncoding {
    /// 全部格子相同，不分配索引表。
    Uniform,
    /// 调色板与分离的位压缩索引表。
    Palette {
        /// 每格索引的位数，只可能为 1、2、4、8。
        bits: u8,
        /// 包括尚未整理的死条目在内的调色板长度。
        entries: usize,
    },
    /// 直接保存 512 个编号。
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
    fn heap_bytes(&self, entries_allocation_len: impl FnOnce(&Vec<Id>) -> usize) -> usize {
        match self {
            Self::Uniform(_) => 0,
            Self::Palette {
                entries, indices, ..
            } => entries_allocation_len(entries) * size_of::<Id>() + size_of_val(indices.as_ref()),
            Self::Direct { .. } => size_of::<[Id; BRICK_VOLUME]>(),
        }
    }
}

/// 不可变的单列编号 Brick，三种编号类型使用同一份编码实现。
///
/// 编辑保留调色板死条目，不维护引用计数。整理时才清理、降档。
/// 该对象不暴露编码内部的可变访问，旧快照可以安全共享。
#[derive(Debug, Clone)]
pub struct PaletteBrick<Id: ColumnId> {
    storage: Storage<Id>,
}

impl<Id: ColumnId> PaletteBrick<Id> {
    /// 构造均匀 Brick。
    #[must_use]
    pub const fn uniform(value: Id) -> Self {
        Self {
            storage: Storage::Uniform(value),
        }
    }

    /// 将完整编号数组编码为最小合法档位。
    #[must_use]
    pub fn from_array(values: &[Id; BRICK_VOLUME]) -> Self {
        Self::encode(values, DIRECT_THRESHOLD)
    }

    fn encode(values: &[Id; BRICK_VOLUME], direct_threshold: usize) -> Self {
        let mut entries = Vec::new();
        let mut codes = [0_u8; BRICK_VOLUME];
        for (code, &value) in codes.iter_mut().zip(values) {
            let index = if let Some(index) = entries.iter().position(|&entry| entry == value) {
                index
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
            *code = index.to_le_bytes()[0];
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

    /// 读取一个局部格，不解释编号的内容含义。
    #[must_use]
    pub fn get(&self, index: BrickIndex) -> Id {
        self.get_linear(index.linear())
    }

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

    /// 解码到可复用的连续工作数组。
    pub fn decode_into(&self, output: &mut [Id; BRICK_VOLUME]) {
        match &self.storage {
            Storage::Uniform(value) => output.fill(*value),
            Storage::Direct { ids, .. } => output.copy_from_slice(ids.as_slice()),
            Storage::Palette { .. } => {
                for (index, value) in output.iter_mut().enumerate() {
                    *value = self.get_linear(index);
                }
            }
        }
    }

    /// 按给定顺序批量修改，返回新 Brick，原对象不变。
    #[must_use]
    pub fn edited(&self, edits: &[(BrickIndex, Id)]) -> Self {
        let mut output = self.clone();
        for &(index, value) in edits {
            output.set(index, value);
        }
        output
    }

    pub(crate) fn set(&mut self, index: BrickIndex, value: Id) {
        if self.get(index) == value {
            return;
        }
        if let Storage::Uniform(previous) = self.storage {
            let mut indices = vec![0; BRICK_VOLUME / 64].into_boxed_slice();
            write_code(&mut indices, 1, index.linear(), 1);
            let mut mask = ColumnMask::uniform(previous != Id::NONE);
            mask.set(index, value != Id::NONE);
            self.storage = Storage::Palette {
                entries: vec![previous, value],
                bits: 1,
                indices,
                mask,
            };
            return;
        }
        if let Storage::Palette {
            entries,
            bits,
            indices,
            mask,
        } = &mut self.storage
        {
            let code = if let Some(code) = entries.iter().position(|&entry| entry == value) {
                code
            } else {
                if entries.len() + 1 >= DIRECT_THRESHOLD {
                    let mut ids = Box::new([Id::NONE; BRICK_VOLUME]);
                    for (linear, id) in ids.iter_mut().enumerate() {
                        *id = entries[usize::from(read_code(indices, *bits, linear))];
                    }
                    ids[index.linear()] = value;
                    mask.set(index, value != Id::NONE);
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
            write_code(indices, *bits, index.linear(), code.to_le_bytes()[0]);
            mask.set(index, value != Id::NONE);
        } else if let Storage::Direct { ids, mask } = &mut self.storage {
            ids[index.linear()] = value;
            mask.set(index, value != Id::NONE);
        }
    }

    /// 清理死条目并按滞回规则降档，不改变任何格的值。
    ///
    /// Direct 仅在活条目不超过 128 时降回 Palette，全部相同时降为 Uniform。
    #[must_use]
    pub fn compacted(&self) -> Self {
        if self.uniform_value().is_some() {
            return self.clone();
        }
        let mut values = [Id::NONE; BRICK_VOLUME];
        self.decode_into(&mut values);
        let threshold = if matches!(self.storage, Storage::Direct { .. }) {
            PALETTE_RETURN_THRESHOLD + 1
        } else {
            DIRECT_THRESHOLD
        };
        Self::encode(&values, threshold)
    }

    /// 仅当当前编码均匀时返回其值，不扫描找出尚未整理的均匀数据。
    #[must_use]
    pub fn uniform_value(&self) -> Option<Id> {
        match self.storage {
            Storage::Uniform(value) => Some(value),
            _ => None,
        }
    }

    /// 当前的编码档位。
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

    /// 内容占用掩码，Uniform 的结果按值生成，不分配内存。
    #[must_use]
    pub fn mask(&self) -> ColumnMask {
        match &self.storage {
            Storage::Uniform(value) => ColumnMask::uniform(*value != Id::NONE),
            Storage::Palette { mask, .. } | Storage::Direct { mask, .. } => *mask,
        }
    }

    /// 此对象拥有的堆分配字节数，不含对象本身与分配器元数据。
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.storage.heap_bytes(Vec::capacity)
    }

    /// 克隆后实际保留的堆分配字节数，不含对象本身与分配器元数据。
    pub(crate) fn clone_heap_bytes(&self) -> usize {
        self.storage.heap_bytes(Vec::len)
    }
}

fn bits_for(entries: usize) -> u8 {
    match entries {
        0..=2 => 1,
        3..=4 => 2,
        5..=16 => 4,
        _ => 8,
    }
}

fn read_code(indices: &[u64], bits: u8, index: usize) -> u8 {
    let offset = index * usize::from(bits);
    ((indices[offset / 64] >> (offset % 64)) & ((1_u64 << bits) - 1)).to_le_bytes()[0]
}

fn write_code(indices: &mut [u64], bits: u8, index: usize, code: u8) {
    let offset = index * usize::from(bits);
    let shift = offset % 64;
    let mask = ((1_u64 << bits) - 1) << shift;
    let word = &mut indices[offset / 64];
    *word = (*word & !mask) | (u64::from(code) << shift);
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::BlockId;

    // 每种位宽和直接档都能逐格恢复。
    #[test]
    fn all_palette_widths_and_direct_encoding_round_trip() {
        for (kinds, encoding) in [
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
                4,
                IdEncoding::Palette {
                    bits: 2,
                    entries: 4,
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
                16,
                IdEncoding::Palette {
                    bits: 4,
                    entries: 16,
                },
            ),
            (
                17,
                IdEncoding::Palette {
                    bits: 8,
                    entries: 17,
                },
            ),
            (
                255,
                IdEncoding::Palette {
                    bits: 8,
                    entries: 255,
                },
            ),
            (256, IdEncoding::Direct),
            (512, IdEncoding::Direct),
        ] {
            let mut values = [BlockId(0); BRICK_VOLUME];
            for (value, index) in values.iter_mut().zip(0_u16..) {
                *value = BlockId(index % kinds);
            }
            let brick = PaletteBrick::from_array(&values);
            assert_eq!(brick.encoding(), encoding);
            let mut decoded = [BlockId(0); BRICK_VOLUME];
            brick.decode_into(&mut decoded);
            assert_eq!(decoded, values);
            for index in BrickIndex::all() {
                assert_eq!(brick.get(index), values[index.linear()]);
                assert_eq!(brick.mask().contains(index), values[index.linear()].0 != 0);
            }
        }
    }

    // 死条目只在整理时清除且直接档降级有滞回。
    #[test]
    fn compaction_removes_dead_entries_and_applies_direct_encoding_hysteresis() {
        let mut brick = PaletteBrick::uniform(BlockId(0));
        let index = BrickIndex::new(0).unwrap();
        for id in 1..=255 {
            brick.set(index, BlockId(id));
        }
        assert_eq!(brick.encoding(), IdEncoding::Direct);
        let compact = brick.compacted();
        assert_eq!(
            compact.encoding(),
            IdEncoding::Palette {
                bits: 1,
                entries: 2
            }
        );
        brick.set(index, BlockId(0));
        assert_eq!(brick.compacted().uniform_value(), Some(BlockId(0)));

        let mut values = [BlockId(0); BRICK_VOLUME];
        for (value, index) in values.iter_mut().zip(0_u16..) {
            *value = BlockId(index % 256);
        }
        let mut brick = PaletteBrick::from_array(&values);
        for index in BrickIndex::all() {
            let value = BlockId(values[index.linear()].0 % 129);
            brick.set(index, value);
        }
        assert_eq!(brick.compacted().encoding(), IdEncoding::Direct);
        for index in BrickIndex::all() {
            if brick.get(index) == BlockId(128) {
                brick.set(index, BlockId(0));
            }
        }
        assert_eq!(
            brick.compacted().encoding(),
            IdEncoding::Palette {
                bits: 8,
                entries: 128
            }
        );
    }

    fn check_edits_and_compaction(edits: &[(u16, u16)]) -> proptest::test_runner::TestCaseResult {
        let mut values = [BlockId(0); BRICK_VOLUME];
        let mut brick = PaletteBrick::uniform(BlockId(0));
        for (step, &(linear, id)) in edits.iter().enumerate() {
            let index = BrickIndex::new(linear).unwrap();
            brick.set(index, BlockId(id));
            values[index.linear()] = BlockId(id);
            if step % 73 == 0 {
                brick = brick.compacted();
            }
            prop_assert_eq!(brick.get(index), values[index.linear()]);
        }
        let mut decoded = [BlockId(0); BRICK_VOLUME];
        brick.decode_into(&mut decoded);
        prop_assert_eq!(decoded, values);
        let mask = brick.mask();
        prop_assert_eq!(mask, ColumnMask::from_ids(&values));
        brick.compacted().decode_into(&mut decoded);
        prop_assert_eq!(decoded, values);
        Ok(())
    }

    proptest! {
        // 随机编辑及整理与朴素数组一致。
        #[test]
        fn random_edits_and_compaction_match_a_plain_array(
            edits in prop::collection::vec((0_u16..512, any::<u16>()), 0..1200),
        ) {
            check_edits_and_compaction(&edits)?;
        }
    }
}
