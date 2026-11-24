use std::sync::Arc;

use content::{CompiledContent, ContentChunk, ContentRuleError, compile};
use proptest::prelude::*;
use space::{ChunkKey, RegionId, SpaceId, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, VoxelSample};
use world::{
    GenerationCompletion, GenerationJob, InstallOutcome, InterestId, InterestOrder, Residency,
    ResidencyError,
};
use world_state::{GenerationId, SavedWatermark};
use worldgen::{DensityBounds, Generator, Scratch, TerrainGenerator};

use crate::fixtures::{accounting_bounds as bounds, accounting_key as key, generator, limits, run};

fn saved() -> SavedWatermark {
    SavedWatermark::baseline(run())
}

struct InvalidGenerator {
    base: Arc<TerrainGenerator>,
    other: Option<Arc<CompiledContent>>,
}

impl Generator for InvalidGenerator {
    type Scratch = Scratch;

    fn content(&self) -> &Arc<CompiledContent> {
        self.base.content()
    }

    fn input_id(&self, space: SpaceId) -> GenerationId {
        self.base.input_id(space)
    }

    fn point(&self, pos: WorldPos) -> VoxelSample {
        self.base.point(pos)
    }

    fn bounds(&self, region: RegionId) -> DensityBounds {
        self.base.bounds(region)
    }

    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut Scratch,
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        if let Some(other) = &self.other {
            ContentChunk::new(Arc::clone(other), ChunkData::uniform(VoxelSample::AIR))
        } else {
            Err((
                ChunkIndex::new(0).unwrap(),
                ContentRuleError::UnknownBlock(voxel::BlockId(1)),
            ))
        }
    }
}

// 生成错误与其他内容来源均明确失败且不伪装成空气。
#[test]
fn generation_and_content_failures_remain_explicit_and_retryable() {
    let other = Arc::new(compile(&[]).unwrap());
    for alternate in [None, Some(other)] {
        let source_mismatch = alternate.is_some();
        let generator = Arc::new(InvalidGenerator {
            base: generator(),
            other: alternate,
        });
        let mut residency = Residency::new(run(), generator, limits(8, 1, 4, 4096));
        residency
            .set_interest(
                InterestId(1),
                bounds(0, 0),
                bounds(0, 0),
                0,
                InterestOrder::RangeMidpoint,
            )
            .unwrap();
        let result = residency
            .load_requests(1)
            .unwrap()
            .pop()
            .unwrap()
            .run(&mut Scratch::default());
        residency.take_interest_changes(InterestId(1)).unwrap();
        let error = residency.complete(result).unwrap_err();
        assert!(
            residency
                .take_interest_changes(InterestId(1))
                .unwrap()
                .is_empty()
        );
        if source_mismatch {
            assert!(matches!(error, ResidencyError::SourceMismatch { .. }));
        } else {
            assert!(matches!(error, ResidencyError::Generation { .. }));
        }
        assert_eq!(residency.stats().failed, 1);
        assert!(residency.load_requests(1).unwrap().is_empty());
        assert!(matches!(
            residency.sample(key(0).origin()),
            Lookup::NotResident
        ));
        assert!(residency.retry(key(0)));
        assert_eq!(residency.stats().queued, 1);
    }
}

proptest! {
    // 随机兴趣切换与乱序完成始终有界，结束后释放所有快照。
    #[test]
    fn random_interest_changes_and_completions_remain_bounded_and_release_snapshots(
        operations in prop::collection::vec((0_u8..7, -8_i64..=8, any::<usize>()), 0..300),
    ) {
        check_random_trajectory(operations)?;
    }
}

fn check_random_trajectory(
    operations: Vec<(u8, i64, usize)>,
) -> proptest::test_runner::TestCaseResult {
    let generator = generator();
    let charge = ChunkData::uniform(VoxelSample::AIR)
        .memory_usage()
        .total_bytes();
    let mut residency = Residency::new(run(), Arc::clone(&generator), limits(8, 2, 4, charge * 4));
    let mut jobs: Vec<GenerationJob<TerrainGenerator>> = Vec::new();
    let mut previous: Option<GenerationCompletion> = None;
    for (operation, x, selector) in operations {
        match operation {
            0 => residency
                .set_interest(
                    InterestId(0),
                    bounds(x, x),
                    bounds(x - 1, x + 1),
                    0,
                    InterestOrder::RangeMidpoint,
                )
                .unwrap(),
            1 => jobs.extend(residency.load_requests(2).unwrap()),
            2 | 3 if !jobs.is_empty() => {
                let index = selector % jobs.len();
                let job = jobs.swap_remove(index);
                let completion = if operation == 2 {
                    job.run(&mut Scratch::default())
                } else {
                    job.cancel()
                };
                previous = Some(completion.clone());
                residency.complete(completion).unwrap();
            }
            4 => {
                residency.remove_interest(InterestId(0));
            }
            5 => {
                residency.evict_saved(1, saved()).unwrap();
            }
            6 => {
                if let Some(previous) = &previous {
                    let before = residency.stats();
                    prop_assert_eq!(
                        residency.complete(previous.clone()).unwrap(),
                        InstallOutcome::Stale
                    );
                    prop_assert_eq!(residency.stats(), before);
                }
            }
            _ => {}
        }
        let stats = residency.stats();
        prop_assert_eq!(stats.in_flight, jobs.len());
        prop_assert!(stats.in_flight <= 2 && stats.resident <= 4);
        prop_assert!(stats.resident_bytes <= charge * 4 && stats.desired <= 1);
        let mut observed = 0;
        for x in -8..=8 {
            if let Lookup::Known(snapshot) = residency.snapshot(key(x)) {
                prop_assert_eq!(
                    snapshot.data().data().uniform_value(),
                    Some(VoxelSample::AIR)
                );
                observed += 1;
            }
        }
        prop_assert_eq!(stats.resident, observed);
    }
    for job in jobs {
        residency
            .complete(job.run(&mut Scratch::default()))
            .unwrap();
    }
    residency.remove_interest(InterestId(0));
    residency.evict_saved(usize::MAX, saved()).unwrap();
    drop(previous);
    prop_assert_eq!(residency.stats().in_flight, 0);
    prop_assert_eq!(residency.stats().resident, 0);
    prop_assert_eq!(Arc::strong_count(generator.content()), 1);
    prop_assert_eq!(Arc::strong_count(&generator), 2);
    drop(residency);
    prop_assert_eq!(Arc::strong_count(&generator), 1);
    Ok(())
}
