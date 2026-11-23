use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
    num::NonZeroU32,
    ops::Range,
};

use voxel::NaturalId;

use super::TerrainError;

/// 一次准备内完整规范分布的身份，按首次实际访问顺序分配。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DistributionId(NonZeroU32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Coefficient {
    material: NaturalId,
    bits: u32,
}

struct DistributionEntry {
    coefficients: Range<usize>,
    next: Option<DistributionId>,
}

/// 源缓存只接纳保留三角形实际访问的源，连续系数 arena 与碰撞链随一次准备销毁。
#[derive(Default)]
pub(super) struct SourceDistributions {
    sources: HashMap<u32, DistributionId>,
    buckets: HashMap<u64, DistributionId>,
    entries: Vec<DistributionEntry>,
    coefficients: Vec<Coefficient>,
    scratch: Vec<Coefficient>,
}

impl SourceDistributions {
    pub(super) fn intern<I>(
        &mut self,
        source: u32,
        items: impl FnOnce() -> Option<I>,
    ) -> Result<DistributionId, TerrainError>
    where
        I: IntoIterator<Item = (NaturalId, f32)>,
    {
        if let Some(&identity) = self.sources.get(&source) {
            return Ok(identity);
        }
        self.normalize(
            source,
            items().ok_or(TerrainError::InvalidMixture { vertex: source })?,
        )?;
        let mut hasher = DefaultHasher::new();
        self.scratch.hash(&mut hasher);
        let hash = hasher.finish();
        let mut previous = self.buckets.get(&hash).copied();
        while let Some(identity) = previous {
            let entry = &self.entries[identity.index()?];
            if self.coefficients[entry.coefficients.clone()] == self.scratch {
                self.sources.insert(source, identity);
                return Ok(identity);
            }
            previous = entry.next;
        }
        let identity = DistributionId(
            u32::try_from(self.entries.len())
                .ok()
                .and_then(|index| index.checked_add(1))
                .and_then(NonZeroU32::new)
                .ok_or(TerrainError::SizeOverflow)?,
        );
        let start = self.coefficients.len();
        self.coefficients.extend_from_slice(&self.scratch);
        self.entries.push(DistributionEntry {
            coefficients: start..self.coefficients.len(),
            next: self.buckets.get(&hash).copied(),
        });
        self.buckets.insert(hash, identity);
        self.sources.insert(source, identity);
        Ok(identity)
    }

    fn normalize(
        &mut self,
        source: u32,
        items: impl IntoIterator<Item = (NaturalId, f32)>,
    ) -> Result<(), TerrainError> {
        self.scratch.clear();
        let mut total = 0.0_f64;
        for (material, weight) in items {
            if material.0 == 0 || !weight.is_finite() || weight < 0.0 {
                return Err(TerrainError::InvalidMixture { vertex: source });
            }
            total += f64::from(weight);
            self.scratch.push(Coefficient {
                material,
                bits: weight.to_bits(),
            });
        }
        if (total - 1.0).abs() > 0.000_01 {
            return Err(TerrainError::InvalidMixture { vertex: source });
        }
        self.scratch.retain(|item| f32::from_bits(item.bits) > 0.0);
        // 稳定排序保留每种材料的原始加法顺序，f32 累加与旧三角形并集逐位相同。
        self.scratch.sort_by_key(|item| item.material);
        let mut written = 0;
        for read in 0..self.scratch.len() {
            let item = self.scratch[read];
            if written != 0 && self.scratch[written - 1].material == item.material {
                let previous = &mut self.scratch[written - 1];
                previous.bits =
                    (f32::from_bits(previous.bits) + f32::from_bits(item.bits)).to_bits();
            } else {
                self.scratch[written] = item;
                written += 1;
            }
        }
        self.scratch.truncate(written);
        Ok(())
    }

    pub(super) fn union(
        &self,
        ids: [DistributionId; 3],
    ) -> Result<DistributionUnion<'_>, TerrainError> {
        let coefficients = |identity: DistributionId| -> Result<&[Coefficient], TerrainError> {
            Ok(&self.coefficients[self.entries[identity.index()?].coefficients.clone()])
        };
        Ok(DistributionUnion {
            corners: [
                coefficients(ids[0])?,
                coefficients(ids[1])?,
                coefficients(ids[2])?,
            ],
        })
    }

    #[cfg(any(test, feature = "profiling"))]
    pub(super) fn counts(&self) -> [usize; 3] {
        [
            self.sources.len(),
            self.entries.len(),
            self.coefficients.len(),
        ]
    }

    #[cfg(any(test, feature = "profiling"))]
    pub(super) fn capacities(&self) -> [usize; 5] {
        [
            self.sources.capacity(),
            self.buckets.capacity(),
            self.entries.capacity(),
            self.coefficients.capacity(),
            self.scratch.capacity(),
        ]
    }
}

impl DistributionId {
    fn index(self) -> Result<usize, TerrainError> {
        usize::try_from(self.0.get() - 1).map_err(|_| TerrainError::SizeOverflow)
    }
}

/// 三路归并只在新增区间时执行，未出现的角系数始终为正零。
#[derive(Clone)]
pub(super) struct DistributionUnion<'a> {
    corners: [&'a [Coefficient]; 3],
}

impl Iterator for DistributionUnion<'_> {
    type Item = (NaturalId, [f32; 3]);

    fn next(&mut self) -> Option<Self::Item> {
        let material = self
            .corners
            .iter()
            .filter_map(|corner| corner.first())
            .map(|item| item.material)
            .min()?;
        let mut weights = [0.0; 3];
        for (corner, weight) in self.corners.iter_mut().zip(&mut weights) {
            if let Some((first, rest)) = corner.split_first()
                && first.material == material
            {
                *weight = f32::from_bits(first.bits);
                *corner = rest;
            }
        }
        Some((material, weights))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // 每源只求值一次，重复材料按原顺序 f32 累加，正负零在校验后省略。
    #[test]
    fn canonicalizes_duplicates_and_zero_without_reordering_addition() {
        let items = [
            (NaturalId(2), 0.5),
            (NaturalId(1), 0.25),
            (NaturalId(2), 0.25),
            (NaturalId(3), -0.0),
            (NaturalId(4), 0.0),
        ];
        let mut pool = SourceDistributions::default();
        let first = pool.intern(0, || Some(items)).unwrap();
        let same = pool
            .intern(1, || Some([(NaturalId(1), 0.25), (NaturalId(2), 0.75)]))
            .unwrap();
        assert_eq!(first, same);
        assert_eq!(
            pool.intern::<Vec<(NaturalId, f32)>>(0, || panic!("已访问源应命中缓存"))
                .unwrap(),
            first
        );
        let actual: Vec<_> = pool
            .union([first; 3])
            .unwrap()
            .map(|(id, weights)| (id, weights.map(f32::to_bits)))
            .collect();
        assert_eq!(
            actual,
            [
                (NaturalId(1), [0.25_f32.to_bits(); 3]),
                (NaturalId(2), [0.75_f32.to_bits(); 3])
            ]
        );
        assert_eq!(pool.counts(), [2, 1, 2]);
    }

    // 分布哈希碰撞仍以完整系数精比，身份池中的碰撞链保持可达。
    #[test]
    fn collision_chain_compares_complete_ids_and_coefficient_bits() {
        let mut pool = SourceDistributions::default();
        let first = pool.intern(0, || Some([(NaturalId(1), 1.0)])).unwrap();
        pool.normalize(1, [(NaturalId(2), 1.0)]).unwrap();
        let mut hasher = DefaultHasher::new();
        pool.scratch.hash(&mut hasher);
        pool.buckets.insert(hasher.finish(), first);
        let different = pool.intern(1, || Some([(NaturalId(2), 1.0)])).unwrap();
        assert_ne!(different, first);
        assert_eq!(
            pool.intern(2, || Some([(NaturalId(2), 1.0)])).unwrap(),
            different
        );
        assert_eq!(
            pool.intern(3, || Some([(NaturalId(1), 1.0)])).unwrap(),
            first
        );
        assert_eq!(pool.counts(), [4, 2, 2]);
    }

    // 同一材料集合的权重位模式发生变化时，人工哈希碰撞仍分配不同身份。
    #[test]
    fn collision_chain_distinguishes_weights_for_identical_material_ids() {
        let mut pool = SourceDistributions::default();
        let first = pool
            .intern(0, || Some([(NaturalId(1), 0.25), (NaturalId(2), 0.75)]))
            .unwrap();
        let changed = [(NaturalId(1), 0.75), (NaturalId(2), 0.25)];
        pool.normalize(1, changed).unwrap();
        let mut hasher = DefaultHasher::new();
        pool.scratch.hash(&mut hasher);
        pool.buckets.insert(hasher.finish(), first);
        let second = pool.intern(1, || Some(changed)).unwrap();
        assert_ne!(first, second);
        assert_eq!(pool.intern(2, || Some(changed)).unwrap(), second);
        assert_eq!(pool.counts(), [3, 2, 4]);
    }

    // 仅实际请求的源进行校验，非法编号、非有限值、负值和未归一总量沿用原拒绝语义。
    #[test]
    fn validates_only_requested_sources_and_preserves_invalid_input_rejection() {
        let mut pool = SourceDistributions::default();
        let valid = pool.intern(0, || Some([(NaturalId(1), 1.0)])).unwrap();
        assert_eq!(pool.counts(), [1, 1, 1]);
        for (material, weight) in [
            (NaturalId(0), 1.0),
            (NaturalId(1), f32::NAN),
            (NaturalId(1), f32::INFINITY),
            (NaturalId(1), -0.1),
            (NaturalId(1), 0.0),
            (NaturalId(1), 0.5),
        ] {
            assert_eq!(
                pool.intern(1, || Some([(material, weight)])),
                Err(TerrainError::InvalidMixture { vertex: 1 })
            );
            assert_eq!(pool.counts(), [1, 1, 1]);
        }
        assert_eq!(
            pool.intern::<Vec<(NaturalId, f32)>>(2, || None),
            Err(TerrainError::InvalidMixture { vertex: 2 })
        );
        assert_eq!(
            pool.union([valid; 3]).unwrap().collect::<Vec<_>>(),
            [(NaturalId(1), [1.0; 3])]
        );
    }
}
