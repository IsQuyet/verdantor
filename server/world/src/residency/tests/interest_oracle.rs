use std::{
    collections::{HashMap, HashSet},
    num::NonZeroUsize,
};

use proptest::prelude::*;
use space::{ChunkKey, RegionId, SpaceId, VoxelBox};

use crate::{GenerationJob, InstallOutcome, InterestId, InterestOrder, ResidencyError};

use super::fixtures::{assert_resident_accounting, shared_directory};

proptest! {
    // 多来源移动、跨空间、优先级变更和退出与朴素全重建保持同一引用计数和派发次序。
    #[test]
    fn incremental_interests_match_full_rebuild_oracle(
        operations in prop::collection::vec(
            (0_u8..4, any::<bool>(), 0_u32..2,
             prop::array::uniform3(-2_i64..=2),
             prop::array::uniform3(0_i64..=2), 0_u8..4, 0_usize..=8),
            0..100,
        ),
    ) {
        check_interest_trajectory(operations)?;
    }
}

type InterestOperation = (u8, bool, u32, [i64; 3], [i64; 3], u8, usize);

fn check_interest_trajectory(
    operations: Vec<InterestOperation>,
) -> proptest::test_runner::TestCaseResult {
    let mut directory = shared_directory(32, 1_000_000, false);
    directory.limits.max_interest_work = NonZeroUsize::new(32).unwrap();
    let mut sources: HashMap<InterestId, (VoxelBox, u8)> = HashMap::new();
    for (source, remove, space, min, size, priority, budget) in operations {
        let id = InterestId(u64::from(source));
        if remove {
            prop_assert_eq!(directory.remove_interest(id), sources.remove(&id).is_some());
        } else {
            let lower = ChunkKey::new(SpaceId(space), min).unwrap();
            let upper = ChunkKey::new(
                SpaceId(space),
                std::array::from_fn(|axis| min[axis] + size[axis]),
            )
            .unwrap();
            let load =
                VoxelBox::new(lower.origin(), RegionId::from(upper).max_inclusive()).unwrap();
            let other_work: usize = sources
                .iter()
                .filter(|(key, _)| **key != id)
                .map(|(_, (bounds, _))| bounds.cover_at_level(space::CHUNK_LEVEL).unwrap().count())
                .sum();
            let count = load.cover_at_level(space::CHUNK_LEVEL).unwrap().count();
            let before = directory.stats();
            let result =
                directory.set_interest(id, load, load, priority, InterestOrder::RangeMidpoint);
            if other_work + count > 32 {
                prop_assert_eq!(result, Err(ResidencyError::InterestBudget { limit: 32 }));
                prop_assert_eq!(directory.stats(), before);
            } else {
                prop_assert_eq!(result, Ok(()));
                sources.insert(id, (load, priority));
            }
        }
        let InterestOracle { counts, mut ranked } = rebuild_interest_oracle(&sources);
        prop_assert_eq!(&directory.desired, &counts);
        prop_assert_eq!(directory.interest_work, counts.values().sum::<usize>());
        for (id, (bounds, _)) in &sources {
            let expected_checks: HashSet<_> = bounds
                .cover_at_level(space::CHUNK_LEVEL)
                .unwrap()
                .map(|region| ChunkKey::try_from(region).unwrap())
                .collect();
            prop_assert_eq!(&directory.interests[id].pending_checks, &expected_checks);
        }
        prop_assert_eq!(directory.slots.entries.len(), counts.len());
        prop_assert_eq!(
            &directory.slots.queued,
            &counts.keys().copied().collect::<HashSet<_>>()
        );
        ranked.sort_unstable_by_key(|(rank, key)| (*rank, key.space().0, key.coords()));
        let expected: Vec<_> = ranked
            .into_iter()
            .take(budget.min(4))
            .map(|(_, key)| key)
            .collect();
        let jobs = directory.load_requests(budget).unwrap();
        prop_assert_eq!(
            jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
            expected
        );
        for job in jobs {
            prop_assert_eq!(
                directory.complete(job.cancel()).unwrap(),
                InstallOutcome::Cancelled
            );
        }
        assert_resident_accounting(&directory);
    }
    Ok(())
}

struct InterestOracle {
    counts: HashMap<ChunkKey, usize>,
    ranked: Vec<((u8, u128), ChunkKey)>,
}

fn rebuild_interest_oracle(sources: &HashMap<InterestId, (VoxelBox, u8)>) -> InterestOracle {
    let mut counts = HashMap::new();
    let mut ranks = HashMap::new();
    for &(bounds, priority) in sources.values() {
        let min = ChunkKey::containing(bounds.min()).coords();
        let max = ChunkKey::containing(bounds.max_inclusive()).coords();
        for region in bounds.cover_at_level(space::CHUNK_LEVEL).unwrap() {
            let key = ChunkKey::try_from(region).unwrap();
            *counts.entry(key).or_default() += 1;
            let distance = key
                .coords()
                .into_iter()
                .enumerate()
                .map(|(axis, value)| {
                    let offset =
                        2 * i128::from(value) - i128::from(min[axis]) - i128::from(max[axis]);
                    offset.unsigned_abs().pow(2)
                })
                .sum::<u128>();
            let rank = (priority, distance);
            ranks
                .entry(key)
                .and_modify(|previous: &mut (u8, u128)| *previous = (*previous).min(rank))
                .or_insert(rank);
        }
    }
    InterestOracle {
        counts,
        ranked: ranks.into_iter().map(|(key, rank)| (rank, key)).collect(),
    }
}
