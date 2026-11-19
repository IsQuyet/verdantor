use crate::{CHUNK_EDGE, ChunkKey, SpaceId, VoxelBox, WorldPos};

/// 同一空间内非空的 Chunk 闭区间，两端均属于可寻址世界。
///
/// 从格子盒量化得到相交的全部 Chunk，差集保持相同的合法端点约束。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRange {
    space: SpaceId,
    min: [i64; 3],
    max: [i64; 3],
}

impl ChunkRange {
    /// 将格子闭区间量化为与它相交的 Chunk 闭区间，负坐标向下取整。
    #[must_use]
    pub fn from_box(bounds: VoxelBox) -> Self {
        Self {
            space: bounds.min().space,
            min: ChunkKey::containing(bounds.min()).coords(),
            max: ChunkKey::containing(bounds.max_inclusive()).coords(),
        }
    }

    /// 判断 Chunk 是否位于闭区间内，不同空间的身份在范围外。
    #[must_use]
    pub fn contains(&self, key: ChunkKey) -> bool {
        self.space == key.space()
            && key
                .coords()
                .into_iter()
                .enumerate()
                .all(|(axis, value)| self.min[axis] <= value && value <= self.max[axis])
    }

    /// 返回成员数量；数量大于 `limit` 或无法由 `usize` 表示时返回 `None`。
    ///
    /// 范围始终非空，因此 `limit` 为零时返回 `None`。计数只计算三轴跨度，不枚举成员。
    #[must_use]
    pub fn bounded_len(&self, limit: usize) -> Option<usize> {
        let mut count = 1_usize;
        for axis in 0..3 {
            let span = usize::try_from(i128::from(self.max[axis]) - i128::from(self.min[axis]) + 1)
                .ok()?;
            count = count.checked_mul(span).filter(|&count| count <= limit)?;
        }
        Some(count)
    }

    /// 从交集的六个面依次剥离，返回 `self` 中位于 `other` 之外的互不重叠闭区间。
    ///
    /// 没有 `other`、空间不同或互不相交时，第一项保留完整范围，其余项为空。
    /// 有交集时各项依次对应 X、Y、Z 的负面和正面，完全覆盖时全部为空。
    #[must_use]
    pub fn difference(&self, other: Option<&Self>) -> [Option<Self>; 6] {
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

    /// 惰性枚举闭区间中的身份，X 方向变化最快，不预先分配成员数组。
    pub fn keys(&self) -> impl Iterator<Item = ChunkKey> + '_ {
        (self.min[2]..=self.max[2]).flat_map(move |z| {
            (self.min[1]..=self.max[1])
                .flat_map(move |y| (self.min[0]..=self.max[0]).map(move |x| self.key([x, y, z])))
        })
    }

    /// 闭区间的最小 Chunk 身份。
    #[must_use]
    pub fn min(&self) -> ChunkKey {
        self.key(self.min)
    }

    /// 闭区间的最大 Chunk 身份，包含在范围内。
    #[must_use]
    pub fn max_inclusive(&self) -> ChunkKey {
        self.key(self.max)
    }

    fn key(&self, coords: [i64; 3]) -> ChunkKey {
        // 端点来自有效世界格，差集只收窄范围，范围内 Chunk 的原点均可表示。
        let pos = WorldPos::new(self.space, coords.map(|value| value * CHUNK_EDGE));
        ChunkKey::containing(pos)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use proptest::prelude::*;

    use crate::CHUNK_LEVEL;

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
        assert!(!a.contains(b.min()));
        assert!(!b.contains(a.max_inclusive()));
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
        assert_eq!(negative.min().coords(), [-2; 3]);
        assert_eq!(negative.max_inclusive().coords(), [-1; 3]);
    }

    // 无旧范围和不相交范围都完整保留原盒，内盒按六面固定顺序剥离。
    #[test]
    fn difference_preserves_whole_ranges_and_six_slab_order() {
        let outer = range(1, [-32; 3], [63; 3]);
        let distant = range(1, [96; 3], [127; 3]);
        assert_eq!(outer.difference(None)[0], Some(outer.clone()));
        assert_eq!(outer.difference(None).iter().flatten().count(), 1);
        assert_eq!(outer.difference(Some(&distant)), outer.difference(None));
        let inner = range(1, [0; 3], [31; 3]);
        let slabs = outer.difference(Some(&inner));
        let endpoints: Vec<_> = slabs
            .iter()
            .flatten()
            .map(|slab| (slab.min().coords(), slab.max_inclusive().coords()))
            .collect();
        assert_eq!(
            endpoints,
            [
                ([-1, -1, -1], [-1, 1, 1]),
                ([1, -1, -1], [1, 1, 1]),
                ([0, -1, -1], [0, -1, 1]),
                ([0, 1, -1], [0, 1, 1]),
                ([0, 0, -1], [0, 0, -1]),
                ([0, 0, 1], [0, 0, 1]),
            ]
        );
    }

    // 数量接受恰好上限，零上限、数量超限及整个世界的体积溢出均返回空。
    #[test]
    fn bounded_length_checks_zero_exact_limits_and_overflow_without_enumeration() {
        let single = range(1, [-1; 3], [-1; 3]);
        assert_eq!(single.bounded_len(0), None);
        assert_eq!(single.bounded_len(1), Some(1));
        let eight = range(1, [-32; 3], [31; 3]);
        assert_eq!(eight.bounded_len(7), None);
        assert_eq!(eight.bounded_len(8), Some(8));
        assert_eq!(eight.bounded_len(usize::MAX), Some(8));
        let whole = range(1, [i64::MIN; 3], [i64::MAX; 3]);
        assert_eq!(whole.bounded_len(usize::MAX), None);
        assert_eq!(
            whole.min(),
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MIN; 3]))
        );
        assert_eq!(
            whole.max_inclusive(),
            ChunkKey::containing(WorldPos::new(SpaceId(1), [i64::MAX; 3]))
        );
        assert_eq!(whole.keys().take(2).count(), 2);
        for endpoint in [i64::MIN, i64::MAX] {
            let endpoint = range(1, [endpoint; 3], [endpoint; 3]);
            assert_eq!(endpoint.keys().collect::<Vec<_>>(), [endpoint.min()]);
        }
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
            prop_assert_eq!(a.bounded_len(all_a.len()), Some(all_a.len()));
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
