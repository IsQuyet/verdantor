use crate::{BRICK_VOLUME, BrickIndex, ColumnId};

/// 单列内容的存在位与精确计数，不代表自然几何的空间覆盖。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnMask {
    words: [u64; BRICK_VOLUME / 64],
    count: u16,
}

impl ColumnMask {
    pub(crate) const fn uniform(occupied: bool) -> Self {
        Self {
            words: [if occupied { u64::MAX } else { 0 }; BRICK_VOLUME / 64],
            count: if occupied {
                1 << (3 * space::BRICK_LEVEL)
            } else {
                0
            },
        }
    }

    pub(crate) fn from_ids<Id: ColumnId>(ids: &[Id; BRICK_VOLUME]) -> Self {
        let mut mask = Self::uniform(false);
        for index in BrickIndex::all() {
            mask.set(index, ids[index.linear()] != Id::NONE);
        }
        mask
    }

    pub(crate) fn set(&mut self, index: BrickIndex, occupied: bool) {
        let linear = index.linear();
        let word = &mut self.words[linear / 64];
        let bit = 1 << (linear % 64);
        let previous = *word & bit != 0;
        if occupied != previous {
            if occupied {
                *word |= bit;
                self.count += 1;
            } else {
                *word &= !bit;
                self.count -= 1;
            }
        }
    }

    /// 每个 z 切片对应一个字，位顺序为 `x + 8y`。
    #[must_use]
    pub const fn words(&self) -> &[u64; BRICK_VOLUME / 64] {
        &self.words
    }

    /// 该列编号非零的格子数。
    #[must_use]
    pub const fn count(&self) -> u16 {
        self.count
    }

    /// 指定格的该列内容是否存在。
    #[must_use]
    pub fn contains(&self, index: BrickIndex) -> bool {
        let linear = index.linear();
        self.words[linear / 64] & (1 << (linear % 64)) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BlockId;

    // 切片位序和计数与线性格索引一致。
    #[test]
    fn slice_bit_order_and_counts_match_linear_voxel_indices() {
        let ids = std::array::from_fn(|index| BlockId(u16::from(index % 3 == 0)));
        let mask = ColumnMask::from_ids(&ids);
        for index in BrickIndex::all() {
            let [x, y, z] = index.coords().map(usize::from);
            assert_eq!(mask.contains(index), ids[index.linear()].0 != 0);
            assert_eq!(
                mask.words()[z] & (1 << (x + 8 * y)) != 0,
                mask.contains(index)
            );
        }
        assert_eq!(
            usize::from(mask.count()),
            ids.iter().filter(|id| id.0 != 0).count()
        );
    }
}
