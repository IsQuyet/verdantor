use crate::{BRICK_VOLUME, BrickVoxel};

/// Brick 内单列非零内容的存在位图与占用计数。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnMask {
    words: [u64; BRICK_VOLUME / 64],
    count: u16,
}

impl ColumnMask {
    pub(crate) const fn uniform(occupied: bool) -> Self {
        Self {
            words: [if occupied { u64::MAX } else { 0 }; BRICK_VOLUME / 64],
            count: if occupied { BRICK_VOLUME as u16 } else { 0 },
        }
    }

    pub(crate) fn from_ids<Id: Copy + Eq + Default>(ids: &[Id; BRICK_VOLUME]) -> Self {
        let none = Id::default();
        let mut mask = Self::uniform(false);
        for (linear, &id) in ids.iter().enumerate() {
            if id != none {
                mask.words[linear / 64] |= 1_u64 << (linear % 64);
                mask.count += 1;
            }
        }
        mask
    }

    pub(crate) fn set(&mut self, voxel: BrickVoxel, occupied: bool) {
        let linear = voxel.linear();
        let word = &mut self.words[linear / 64];
        let bit = 1_u64 << (linear % 64);
        let was = (*word & bit) != 0;
        if occupied != was {
            if occupied {
                *word |= bit;
                self.count += 1;
            } else {
                *word &= !bit;
                self.count -= 1;
            }
        }
    }

    #[inline]
    pub(crate) fn set_linear(&mut self, linear: usize) {
        let word = &mut self.words[linear / 64];
        let bit = 1_u64 << (linear % 64);
        if (*word & bit) == 0 {
            *word |= bit;
            self.count += 1;
        }
    }

    /// 每个 z 切片对应一个字，位顺序为 `x + 8y`。
    #[must_use]
    pub const fn words(&self) -> &[u64; BRICK_VOLUME / 64] {
        &self.words
    }

    #[must_use]
    pub const fn count(&self) -> u16 {
        self.count
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[must_use]
    pub const fn contains(&self, voxel: BrickVoxel) -> bool {
        let linear = voxel.linear();
        (self.words[linear / 64] & (1_u64 << (linear % 64))) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BlockId;

    #[test]
    fn mask_slice_bits_and_count_match() {
        let ids = std::array::from_fn(|i| BlockId(u16::from(i % 5 == 0)));
        let mask = ColumnMask::from_ids(&ids);
        for voxel in BrickVoxel::all() {
            let [x, y, z] = voxel.coords();
            let bit = (mask.words()[z as usize] & (1_u64 << (x as u16 + 8 * y as u16))) != 0;
            assert_eq!(bit, ids[voxel.linear()].0 != 0);
            assert_eq!(bit, mask.contains(voxel));
        }
        assert_eq!(
            usize::from(mask.count()),
            ids.iter().filter(|id| id.0 != 0).count()
        );
    }
}
