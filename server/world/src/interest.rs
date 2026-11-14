use space::{CHUNK_LEVEL, ChunkKey, SpaceId, VoxelBox};

use crate::ResidencyError;

/// 本运行时中的兴趣来源身份，不是持久身份或网络订阅号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterestId(pub u64);

#[derive(Debug)]
pub(crate) struct ChunkRange {
    space: SpaceId,
    min: [i64; 3],
    max: [i64; 3],
}
impl ChunkRange {
    fn from_box(bounds: VoxelBox) -> Self {
        Self {
            space: bounds.min().space,
            min: ChunkKey::containing(bounds.min()).coords(),
            max: ChunkKey::containing(bounds.max_inclusive()).coords(),
        }
    }

    pub(crate) fn contains(&self, key: ChunkKey) -> bool {
        self.space == key.space()
            && key
                .coords()
                .into_iter()
                .enumerate()
                .all(|(axis, value)| self.min[axis] <= value && value <= self.max[axis])
    }

    fn bounded_count(&self, limit: usize) -> Result<(), ResidencyError> {
        let mut count = 1_u128;
        for axis in 0..3 {
            let span = (i128::from(self.max[axis]) - i128::from(self.min[axis]) + 1).unsigned_abs();
            if span > limit as u128 / count {
                return Err(ResidencyError::InterestBudget { limit });
            }
            count *= span;
        }
        Ok(())
    }

    fn distance(&self, key: ChunkKey) -> u128 {
        // Chunk 编号最多使用 59 个有效位，三轴双倍距离的平方和可由 u128 完整容纳。
        key.coords()
            .into_iter()
            .enumerate()
            .map(|(axis, value)| {
                let delta =
                    2 * i128::from(value) - i128::from(self.min[axis]) - i128::from(self.max[axis]);
                delta.unsigned_abs().pow(2)
            })
            .sum()
    }
}

#[derive(Debug)]
pub(crate) struct Interest {
    pub(crate) retention: ChunkRange,
    pub(crate) requested: Vec<(ChunkKey, (u8, u128))>,
}
impl Interest {
    pub(crate) fn prepare(
        load: VoxelBox,
        retention: VoxelBox,
        priority: u8,
        limit: usize,
    ) -> Result<Self, ResidencyError> {
        if !retention.contains(load.min()) || !retention.contains(load.max_inclusive()) {
            return Err(ResidencyError::InvalidRetention);
        }
        let range = ChunkRange::from_box(load);
        range.bounded_count(limit)?;
        let mut requested = Vec::new();
        for region in load.cover_at_level(CHUNK_LEVEL)? {
            let key = ChunkKey::try_from(region)?;
            requested.push((key, (priority, range.distance(key))));
        }
        Ok(Self {
            retention: ChunkRange::from_box(retention),
            requested,
        })
    }
}
