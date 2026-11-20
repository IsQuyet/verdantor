use std::collections::HashSet;

use space::{ChunkKey, ChunkRange, SpaceError, VoxelBox};

use crate::ResidencyError;

/// 本运行时中的兴趣来源身份，不是持久身份或网络订阅号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterestId(pub u64);

/// 兴趣成员的距离评分依据，与加载及滞回范围独立。
///
/// 多个兴趣共同需要同一区域时，使用最小的 `(priority, distance)`，最后按区域键确定次序。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterestOrder {
    /// 使用量化加载盒的几何中点，适用于一般范围工作。
    RangeMidpoint,
    /// 使用明确的 Chunk 中心；范围裁剪和量化均保留此中心。
    ///
    /// 中心必须与加载范围同空间，可以位于范围外。适用于已批准观察中心等定位需求。
    DistanceFrom(ChunkKey),
}

#[derive(Debug)]
pub(crate) struct Interest {
    pub(crate) load: ChunkRange,
    pub(crate) retention: ChunkRange,
    pub(crate) priority: u8,
    pub(crate) order: InterestOrder,
    pub(crate) count: usize,
    // 当前 load 内需要重读事实的键，重复变化合并，移出 load 时直接移除。
    pub(crate) pending_checks: HashSet<ChunkKey>,
}

impl Interest {
    pub(crate) fn prepare(
        load: VoxelBox,
        retention: VoxelBox,
        priority: u8,
        order: InterestOrder,
        limit: usize,
    ) -> Result<Self, ResidencyError> {
        if !retention.contains(load.min()) || !retention.contains(load.max_inclusive()) {
            return Err(ResidencyError::InvalidRetention);
        }
        if let InterestOrder::DistanceFrom(center) = order
            && center.space() != load.min().space
        {
            return Err(SpaceError::SpaceMismatch.into());
        }
        let load = ChunkRange::from_box(load);
        let count = load
            .bounded_len(limit)
            .ok_or(ResidencyError::InterestBudget { limit })?;
        Ok(Self {
            load,
            retention: ChunkRange::from_box(retention),
            priority,
            order,
            count,
            pending_checks: HashSet::new(),
        })
    }

    pub(crate) fn rank(&self, key: ChunkKey) -> Option<(u8, u128)> {
        self.load
            .contains(key)
            .then(|| (self.priority, self.distance(key)))
    }

    fn distance(&self, key: ChunkKey) -> u128 {
        let twice_center = match self.order {
            InterestOrder::RangeMidpoint => {
                let min = self.load.min().coords();
                let max = self.load.max_inclusive().coords();
                std::array::from_fn(|axis| i128::from(min[axis]) + i128::from(max[axis]))
            }
            InterestOrder::DistanceFrom(center) => {
                center.coords().map(|value| 2 * i128::from(value))
            }
        };
        // Chunk 编号最多使用 59 个有效位，三轴双倍距离的平方和可由 u128 完整容纳。
        // 两种评分统一使用双倍坐标，重叠兴趣间的距离保持同一尺度。
        key.coords()
            .into_iter()
            .zip(twice_center)
            .map(|(value, center)| (2 * i128::from(value) - center).unsigned_abs().pow(2))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use space::{SpaceId, WorldPos};

    use super::*;

    // 世界相反角之间的三轴双倍距离平方和保持精确整数，并覆盖合法坐标的最大距离。
    #[test]
    fn explicit_center_distance_covers_opposite_world_corners() {
        let low = WorldPos::new(SpaceId(1), [i64::MIN; 3]);
        let high = WorldPos::new(SpaceId(1), [i64::MAX; 3]);
        for (point, center) in [(low, high), (high, low)] {
            let bounds = VoxelBox::new(point, point).unwrap();
            let interest = Interest::prepare(
                bounds,
                bounds,
                0,
                InterestOrder::DistanceFrom(ChunkKey::containing(center)),
                1,
            )
            .unwrap();
            let span = 2_u128.pow(64 - u32::from(space::CHUNK_LEVEL)) - 1;
            assert_eq!(
                interest.rank(ChunkKey::containing(point)),
                Some((0, 3 * (2 * span).pow(2)))
            );
        }
    }

    // 两种中心用统一双倍坐标评分，重叠兴趣中距离相同的候选保持同一尺度。
    #[test]
    fn range_midpoint_and_explicit_center_use_the_same_distance_scale() {
        let bounds = VoxelBox::new(
            WorldPos::new(SpaceId(1), [0; 3]),
            WorldPos::new(SpaceId(1), [3 * space::CHUNK_EDGE - 1; 3]),
        )
        .unwrap();
        let key = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
        let midpoint =
            Interest::prepare(bounds, bounds, 0, InterestOrder::RangeMidpoint, 27).unwrap();
        let explicit = Interest::prepare(
            bounds,
            bounds,
            0,
            InterestOrder::DistanceFrom(ChunkKey::new(SpaceId(1), [1; 3]).unwrap()),
            27,
        )
        .unwrap();
        assert_eq!(midpoint.rank(key), Some((0, 12)));
        assert_eq!(explicit.rank(key), midpoint.rank(key));
    }

    // 原始格子范围必须被包含，不能用量化后的相同 Chunk 掩盖无效滞回。
    #[test]
    fn retention_validation_precedes_quantization_and_work_budget() {
        let load = VoxelBox::new(
            WorldPos::new(SpaceId(1), [0; 3]),
            WorldPos::new(SpaceId(1), [2; 3]),
        )
        .unwrap();
        let retention = VoxelBox::new(
            WorldPos::new(SpaceId(1), [1; 3]),
            WorldPos::new(SpaceId(1), [2; 3]),
        )
        .unwrap();
        assert!(matches!(
            Interest::prepare(load, retention, 0, InterestOrder::RangeMidpoint, 0),
            Err(ResidencyError::InvalidRetention)
        ));
    }

    // 滞回只保存包含关系，不受加载工作预算或世界体积影响。
    #[test]
    fn world_sized_retention_does_not_enumerate_or_charge_its_volume() {
        let load = VoxelBox::new(
            WorldPos::new(SpaceId(1), [-1; 3]),
            WorldPos::new(SpaceId(1), [-1; 3]),
        )
        .unwrap();
        let retention = VoxelBox::new(
            WorldPos::new(SpaceId(1), [i64::MIN; 3]),
            WorldPos::new(SpaceId(1), [i64::MAX; 3]),
        )
        .unwrap();
        let interest =
            Interest::prepare(load, retention, 0, InterestOrder::RangeMidpoint, 1).unwrap();
        assert_eq!(interest.count, 1);
        assert!(
            interest
                .retention
                .contains(ChunkKey::containing(retention.min()))
        );
        assert!(
            interest
                .retention
                .contains(ChunkKey::containing(retention.max_inclusive()))
        );
        assert!(matches!(
            Interest::prepare(
                retention,
                retention,
                0,
                InterestOrder::RangeMidpoint,
                usize::MAX
            ),
            Err(ResidencyError::InterestBudget { .. })
        ));
    }
}
