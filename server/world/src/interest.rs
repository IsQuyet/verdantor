use space::{CHUNK_EDGE, ChunkKey, SpaceId, VoxelBox, WorldPos};

use crate::ResidencyError;

/// 本运行时中的兴趣来源身份，不是持久身份或网络订阅号。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InterestId(pub u64);

// 端点均来自有效世界格所属的 Chunk，差集只能收窄此闭区间。
#[derive(Debug, Clone, PartialEq, Eq)]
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

    fn bounded_count(&self, limit: usize) -> Result<usize, ResidencyError> {
        let mut count = 1_usize;
        for axis in 0..3 {
            let span = (i128::from(self.max[axis]) - i128::from(self.min[axis]) + 1).unsigned_abs();
            if span > (limit / count) as u128 {
                return Err(ResidencyError::InterestBudget { limit });
            }
            // span <= limit / count，因此转换和乘法均不会溢出。
            let span =
                usize::try_from(span).map_err(|_| ResidencyError::InterestBudget { limit })?;
            count *= span;
        }
        Ok(count)
    }

    /// 从交集的六个面依次剥离，不相交或没有旧范围时保留完整盒。
    pub(crate) fn difference(&self, other: Option<&Self>) -> [Option<Self>; 6] {
        let mut pieces = [const { None }; 6];
        let Some(other) = other.filter(|other| self.space == other.space) else {
            pieces[0] = Some(self.clone());
            return pieces;
        };
        let min: [i64; 3] = std::array::from_fn(|axis| self.min[axis].max(other.min[axis]));
        let max: [i64; 3] = std::array::from_fn(|axis| self.max[axis].min(other.max[axis]));
        if (0..3).any(|axis| min[axis] > max[axis]) {
            pieces[0] = Some(self.clone());
            return pieces;
        }
        let mut middle = self.clone();
        for axis in 0..3 {
            if middle.min[axis] < min[axis] {
                let mut slab = middle.clone();
                // 严格比较保证 ±1 仍在原闭区间内，包括世界两端。
                slab.max[axis] = min[axis] - 1;
                pieces[axis * 2] = Some(slab);
                middle.min[axis] = min[axis];
            }
            if max[axis] < middle.max[axis] {
                let mut slab = middle.clone();
                slab.min[axis] = max[axis] + 1;
                pieces[axis * 2 + 1] = Some(slab);
                middle.max[axis] = max[axis];
            }
        }
        pieces
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        (self.min[2]..=self.max[2]).flat_map(move |z| {
            (self.min[1]..=self.max[1]).flat_map(move |y| {
                (self.min[0]..=self.max[0]).map(move |x| {
                    // 合法 Chunk 闭区间内的原点均可表示，不在成员修改期间引入失败。
                    let pos = WorldPos::new(self.space, [x, y, z].map(|value| value * CHUNK_EDGE));
                    ChunkKey::containing(pos)
                })
            })
        })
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
    pub(crate) load: ChunkRange,
    pub(crate) retention: ChunkRange,
    pub(crate) priority: u8,
    pub(crate) count: usize,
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
        let load = ChunkRange::from_box(load);
        let count = load.bounded_count(limit)?;
        Ok(Self {
            load,
            retention: ChunkRange::from_box(retention),
            priority,
            count,
        })
    }

    pub(crate) fn rank(&self, key: ChunkKey) -> Option<(u8, u128)> {
        self.load
            .contains(key)
            .then(|| (self.priority, self.load.distance(key)))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use proptest::prelude::*;
    use space::CHUNK_LEVEL;

    use super::*;

    fn range(space: u32, min: [i64; 3], max: [i64; 3]) -> ChunkRange {
        let bounds = VoxelBox::new(
            WorldPos::new(SpaceId(space), min),
            WorldPos::new(SpaceId(space), max),
        )
        .unwrap();
        ChunkRange::from_box(bounds)
    }

    fn difference_keys(a: &ChunkRange, b: &ChunkRange) -> Vec<ChunkKey> {
        a.difference(Some(b))
            .iter()
            .flatten()
            .flat_map(ChunkRange::keys)
            .collect()
    }

    // 先量化再求差，同一组 Chunk 内的格子移动没有成员进出。
    #[test]
    fn voxel_motion_within_quantized_bounds_has_no_membership_delta() {
        let a = range(1, [-31; 3], [-2; 3]);
        let b = range(1, [-30; 3], [-1; 3]);
        assert_eq!(a, b);
        assert!(difference_keys(&a, &b).is_empty());
        assert!(difference_keys(&b, &a).is_empty());
    }

    // 三维相邻移动只枚举离开或进入的表面，角边不会在多个盒中重复。
    #[test]
    fn adjacent_motion_visits_only_disjoint_surface_slabs() {
        let a = range(1, [-64; 3], [31; 3]);
        let b = range(1, [-32; 3], [63; 3]);
        let leaving = difference_keys(&a, &b);
        let entering = difference_keys(&b, &a);
        assert_eq!(leaving.len(), 27 - 8);
        assert_eq!(entering.len(), 27 - 8);
        assert_eq!(leaving.iter().collect::<HashSet<_>>().len(), leaving.len());
        assert_eq!(
            entering.iter().collect::<HashSet<_>>().len(),
            entering.len()
        );
        assert!(
            leaving
                .iter()
                .all(|key| a.contains(*key) && !b.contains(*key))
        );
        assert!(
            entering
                .iter()
                .all(|key| b.contains(*key) && !a.contains(*key))
        );
    }

    // 更换空间即使编号完全重合也全部退出和进入。
    #[test]
    fn changing_spaces_replaces_every_member() {
        let a = range(1, [-32; 3], [31; 3]);
        let b = range(2, [-32; 3], [31; 3]);
        assert_eq!(difference_keys(&a, &b), a.keys().collect::<Vec<_>>());
        assert_eq!(difference_keys(&b, &a), b.keys().collect::<Vec<_>>());
    }

    // 世界端点附近的闭区间差与负坐标量化都不依赖排他上界。
    #[test]
    fn difference_preserves_world_endpoints_without_overflow() {
        for low in [i64::MIN, i64::MAX - 63] {
            let a = range(1, [low; 3], [low + 63; 3]);
            for offset in [0, CHUNK_EDGE] {
                let b = range(1, [low + offset; 3], [low + offset + 31; 3]);
                let keys = difference_keys(&a, &b);
                assert_eq!(keys.len(), 7);
                assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
                assert!(keys.iter().all(|key| a.contains(*key) && !b.contains(*key)));
                assert!(difference_keys(&b, &a).is_empty());
            }
        }
        let negative = range(1, [-33; 3], [-1; 3]);
        assert_eq!(negative.min, [-2; 3]);
        assert_eq!(negative.max, [-1; 3]);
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
            Interest::prepare(load, retention, 0, 0),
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
        let interest = Interest::prepare(load, retention, 0, 1).unwrap();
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
            Interest::prepare(retention, retention, 0, usize::MAX),
            Err(ResidencyError::InterestBudget { .. })
        ));
    }

    proptest! {
        // 两方向差集始终与朴素 Chunk 集合相减一致，并且最多六个互不重叠盒。
        #[test]
        fn range_difference_matches_exhaustive_chunk_sets(
            a in prop::array::uniform3(-96_i64..=96),
            a_size in prop::array::uniform3(0_i64..=96),
            b in prop::array::uniform3(-96_i64..=96),
            b_size in prop::array::uniform3(0_i64..=96),
            spaces in (0_u32..=1, 0_u32..=1),
        ) {
            check_range_difference(a, a_size, b, b_size, spaces)?;
        }

        // 任意世界格附近的短盒包含极端坐标，枚举与平台 Chunk 覆盖一致。
        #[test]
        fn short_ranges_match_space_cover_at_arbitrary_world_coordinates(
            min in any::<[i64; 3]>(),
            size in prop::array::uniform3(0_i64..=64),
        ) {
            check_short_range_cover(min, size)?;
        }
    }

    fn check_range_difference(
        a: [i64; 3],
        a_size: [i64; 3],
        b: [i64; 3],
        b_size: [i64; 3],
        spaces: (u32, u32),
    ) -> proptest::test_runner::TestCaseResult {
        let a = range(
            spaces.0,
            a,
            std::array::from_fn(|axis| a[axis] + a_size[axis]),
        );
        let b = range(
            spaces.1,
            b,
            std::array::from_fn(|axis| b[axis] + b_size[axis]),
        );
        for (a, b) in [(&a, &b), (&b, &a)] {
            let all_a: HashSet<_> = a.keys().collect();
            let all_b: HashSet<_> = b.keys().collect();
            let expected: HashSet<_> = all_a.difference(&all_b).copied().collect();
            let actual = difference_keys(a, b);
            let unique: HashSet<_> = actual.iter().copied().collect();
            prop_assert_eq!(actual.len(), unique.len());
            prop_assert_eq!(unique, expected);
            prop_assert!(a.difference(Some(b)).iter().flatten().count() <= 6);
        }
        Ok(())
    }

    fn check_short_range_cover(
        min: [i64; 3],
        size: [i64; 3],
    ) -> proptest::test_runner::TestCaseResult {
        let max = std::array::from_fn(|axis| min[axis].saturating_add(size[axis]));
        let bounds = VoxelBox::new(
            WorldPos::new(SpaceId(1), min),
            WorldPos::new(SpaceId(1), max),
        )
        .unwrap();
        let expected: Vec<_> = bounds
            .cover_at_level(CHUNK_LEVEL)
            .unwrap()
            .map(|region| ChunkKey::try_from(region).unwrap())
            .collect();
        prop_assert_eq!(
            ChunkRange::from_box(bounds).keys().collect::<Vec<_>>(),
            expected
        );
        Ok(())
    }
}
