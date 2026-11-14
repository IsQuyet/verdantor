//! 仅通过公共接口验证兴趣、物理任务容量、失效结果与驻留预算。

use std::{num::NonZeroUsize, sync::Arc};

use bevy_ecs::world::World as EcsWorld;
use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use proptest::prelude::*;
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, VoxelSample};
use world::{
    GenerationCompletion, GenerationJob, InstallOutcome, InterestId, Residency, ResidencyError,
    ResidencyLimits,
};
use world_state::{GenerationId, RunEpoch, SavedWatermark, StateError, WorldId, WorldRun};
use worldgen::{
    DensityBounds, Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters,
};

fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}
fn saved() -> SavedWatermark {
    SavedWatermark::baseline(run())
}

fn content() -> Arc<CompiledContent> {
    let source = PackSource::parse(
        include_str!("../../../content/verdantor.base/manifest.json"),
        include_str!("../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}
fn generator() -> Arc<TerrainGenerator> {
    Arc::new(
        TerrainGenerator::new(
            content(),
            TerrainParameters::default(),
            &TerrainBindings::default(),
        )
        .unwrap(),
    )
}
fn limits(work: usize, flight: usize, chunks: usize, bytes: usize) -> ResidencyLimits {
    ResidencyLimits {
        max_interest_work: NonZeroUsize::new(work).unwrap(),
        max_in_flight: NonZeroUsize::new(flight).unwrap(),
        max_resident_chunks: NonZeroUsize::new(chunks).unwrap(),
        max_resident_bytes: NonZeroUsize::new(bytes).unwrap(),
    }
}
fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}
fn bounds(min: i64, max: i64) -> VoxelBox {
    VoxelBox::new(key(min).origin(), RegionId::from(key(max)).max_inclusive()).unwrap()
}
fn drain(residency: &mut Residency<TerrainGenerator>) {
    for job in residency.load_requests(usize::MAX).unwrap() {
        assert_eq!(
            residency
                .complete(job.run(&mut Scratch::default()))
                .unwrap(),
            InstallOutcome::Installed
        );
    }
}

#[test]
fn 真实_ecs_resource_合并兴趣并按优先级距离派发() {
    let generator = generator();
    let mut ecs = EcsWorld::new();
    ecs.insert_resource(Residency::new(
        run(),
        Arc::clone(&generator),
        limits(16, 4, 8, 4096),
    ));
    let mut residency = ecs.resource_mut::<Residency<TerrainGenerator>>();
    residency
        .set_interest(InterestId(1), bounds(0, 2), bounds(-1, 3), 1)
        .unwrap();
    residency
        .set_interest(InterestId(2), bounds(1, 3), bounds(1, 3), 0)
        .unwrap();
    assert_eq!(residency.stats().desired, 4);
    let jobs = residency.load_requests(10).unwrap();
    assert_eq!(
        jobs.iter().map(GenerationJob::key).collect::<Vec<_>>(),
        [key(2), key(1), key(3), key(0)]
    );
    assert!(residency.load_requests(10).unwrap().is_empty());
    for job in jobs {
        assert_eq!(job.input_id(), generator.input_id(SpaceId(1)));
        assert_eq!(
            residency
                .complete(job.run(&mut Scratch::default()))
                .unwrap(),
            InstallOutcome::Installed
        );
    }
    assert_eq!(residency.stats().resident, 4);
    let Lookup::Known(sample) = residency.sample(key(0).origin()) else {
        panic!("已驻留采样");
    };
    assert_eq!(sample.sample(), VoxelSample::AIR);
    assert!(Arc::ptr_eq(sample.content(), generator.content()));
    assert_eq!(sample.source().changed_at().run(), run());
    assert_eq!(sample.source().generation(), generator.input_id(SpaceId(1)));
    assert!(matches!(
        residency.sample(WorldPos::new(SpaceId(9), [0; 3])),
        Lookup::NotResident
    ));
}

#[test]
fn 无效兴趣与超预算请求不改变原有需求() {
    let mut residency = Residency::new(run(), generator(), limits(4, 2, 4, 4096));
    residency
        .set_interest(InterestId(1), bounds(0, 0), bounds(0, 0), 0)
        .unwrap();
    let before = residency.stats();
    assert_eq!(
        residency.set_interest(InterestId(1), bounds(0, 2), bounds(0, 1), 0),
        Err(ResidencyError::InvalidRetention)
    );
    assert_eq!(residency.stats(), before);
    let whole = VoxelBox::new(
        WorldPos::new(SpaceId(1), [i64::MIN; 3]),
        WorldPos::new(SpaceId(1), [i64::MAX; 3]),
    )
    .unwrap();
    assert_eq!(
        residency.set_interest(InterestId(2), whole, whole, 0),
        Err(ResidencyError::InterestBudget { limit: 4 })
    );
    assert_eq!(residency.stats(), before);
    assert_eq!(
        residency.set_interest(InterestId(2), bounds(0, 3), bounds(0, 3), 0),
        Err(ResidencyError::InterestBudget { limit: 4 })
    );
    assert_eq!(residency.stats(), before);
    residency
        .set_interest(InterestId(1), bounds(0, 3), bounds(0, 3), 0)
        .unwrap();
    assert_eq!(residency.stats().desired, 4);
}

#[test]
fn 取消需求不提前释放尚未完成的物理任务容量() {
    let mut residency = Residency::new(run(), generator(), limits(8, 1, 4, 4096));
    residency
        .set_interest(InterestId(1), bounds(0, 0), bounds(0, 0), 0)
        .unwrap();
    let old = residency.load_requests(1).unwrap().pop().unwrap();
    residency
        .set_interest(InterestId(1), bounds(1, 1), bounds(1, 1), 0)
        .unwrap();
    assert_eq!(residency.stats().in_flight, 1);
    assert!(residency.load_requests(1).unwrap().is_empty());
    assert_eq!(
        residency
            .complete(old.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Stale
    );
    let new = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(new.key(), key(1));
    assert_eq!(
        residency
            .complete(new.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Installed
    );
    assert!(matches!(residency.snapshot(key(0)), Lookup::NotResident));
}

#[test]
fn 重新订阅同一区域与重复完成都不能覆盖新结果或归还其他任务容量() {
    let mut residency = Residency::new(run(), generator(), limits(8, 2, 4, 4096));
    residency
        .set_interest(InterestId(1), bounds(0, 0), bounds(0, 0), 0)
        .unwrap();
    let old = residency.load_requests(1).unwrap().pop().unwrap();
    assert!(residency.remove_interest(InterestId(1)));
    residency
        .set_interest(InterestId(2), bounds(0, 0), bounds(0, 0), 0)
        .unwrap();
    let new = residency.load_requests(1).unwrap().pop().unwrap();
    let completion = new.run(&mut Scratch::default());
    assert_eq!(
        residency.complete(completion.clone()).unwrap(),
        InstallOutcome::Installed
    );
    assert_eq!(
        residency.complete(completion).unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(residency.stats().in_flight, 1);
    assert_eq!(
        residency
            .complete(old.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(residency.stats().in_flight, 0);
    assert_eq!(residency.stats().resident, 1);
}

#[test]
fn 旧驻留实例即使编号区域与内容相同也不能安装到新实例() {
    let generator = generator();
    let completion = {
        let mut old = Residency::new(run(), Arc::clone(&generator), limits(8, 1, 4, 4096));
        old.set_interest(InterestId(1), bounds(0, 0), bounds(0, 0), 0)
            .unwrap();
        old.load_requests(1)
            .unwrap()
            .pop()
            .unwrap()
            .run(&mut Scratch::default())
    };
    let mut current = Residency::new(run(), generator, limits(8, 1, 4, 4096));
    current
        .set_interest(InterestId(1), bounds(0, 0), bounds(0, 0), 0)
        .unwrap();
    let job = current.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(current.complete(completion).unwrap(), InstallOutcome::Stale);
    assert_eq!(current.stats().in_flight, 1);
    assert_eq!(
        current.complete(job.run(&mut Scratch::default())).unwrap(),
        InstallOutcome::Installed
    );
}

#[test]
fn 卸载需要离开滞回范围及同运行耐久前缀且旧快照继续可读() {
    let mut residency = Residency::new(run(), generator(), limits(16, 4, 8, 4096));
    residency
        .set_interest(InterestId(1), bounds(0, 2), bounds(0, 3), 0)
        .unwrap();
    drain(&mut residency);
    let Lookup::Known(held) = residency.snapshot(key(0)) else {
        panic!("已驻留快照");
    };
    let retain = VoxelBox::new(
        WorldPos::new(SpaceId(1), [63, 1024, 0]),
        RegionId::from(key(2)).max_inclusive(),
    )
    .unwrap();
    residency
        .set_interest(InterestId(1), bounds(2, 2), retain, 0)
        .unwrap();
    let other_run = WorldRun {
        epoch: run().epoch.next().unwrap(),
        ..run()
    };
    assert_eq!(
        residency.evict_saved(8, SavedWatermark::baseline(other_run)),
        Err(ResidencyError::State(StateError::RunMismatch))
    );
    assert_eq!(residency.stats().resident, 3);
    assert_eq!(residency.evict_saved(1, saved()).unwrap(), [key(0)]);
    assert!(matches!(residency.snapshot(key(1)), Lookup::Known(_)));
    assert!(matches!(residency.snapshot(key(0)), Lookup::NotResident));
    assert_eq!(held.data().data().uniform_value(), Some(VoxelSample::AIR));
    residency.remove_interest(InterestId(1));
    assert_eq!(residency.evict_saved(1, saved()).unwrap(), [key(1)]);
    assert!(matches!(residency.snapshot(key(2)), Lookup::Known(_)));
    assert!(residency.evict_saved(0, saved()).unwrap().is_empty());
    assert_eq!(residency.evict_saved(8, saved()).unwrap(), [key(2)]);
    assert_eq!(residency.stats().resident, 0);
}

#[test]
fn 内存接纳失败不发布半份数据也不会无限重试() {
    let charge = ChunkData::uniform(VoxelSample::AIR)
        .memory_usage()
        .total_bytes();
    let mut residency = Residency::new(run(), generator(), limits(8, 2, 4, charge));
    residency
        .set_interest(InterestId(1), bounds(0, 1), bounds(0, 1), 0)
        .unwrap();
    let mut jobs = residency.load_requests(2).unwrap().into_iter();
    assert_eq!(
        residency
            .complete(jobs.next().unwrap().run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Installed
    );
    assert_eq!(
        residency.complete(jobs.next().unwrap().run(&mut Scratch::default())),
        Err(ResidencyError::PayloadLimit {
            key: key(1),
            required: charge,
            remaining: 0
        })
    );
    assert_eq!(residency.stats().resident, 1);
    assert_eq!(residency.stats().blocked, 1);
    assert!(residency.load_requests(2).unwrap().is_empty());
    assert!(matches!(residency.snapshot(key(1)), Lookup::NotResident));
    residency
        .set_interest(InterestId(1), bounds(1, 1), bounds(1, 1), 0)
        .unwrap();
    assert_eq!(residency.evict_saved(1, saved()).unwrap(), [key(0)]);
    drain(&mut residency);
    assert_eq!(residency.stats().resident_bytes, charge);
    assert_eq!(residency.stats().blocked, 0);
    assert!(matches!(residency.snapshot(key(1)), Lookup::Known(_)));
}

#[test]
fn 任务队列未接纳时显式取消归还容量并保留加载需求() {
    let mut residency = Residency::new(run(), generator(), limits(8, 1, 4, 4096));
    residency
        .set_interest(InterestId(1), bounds(0, 0), bounds(0, 0), 0)
        .unwrap();
    let cancellation = residency.load_requests(1).unwrap().pop().unwrap().cancel();
    assert_eq!(
        residency.complete(cancellation.clone()).unwrap(),
        InstallOutcome::Cancelled
    );
    assert_eq!(residency.stats().queued, 1);
    let next = residency.load_requests(1).unwrap().pop().unwrap();
    assert_eq!(
        residency.complete(cancellation).unwrap(),
        InstallOutcome::Stale
    );
    assert_eq!(residency.stats().in_flight, 1);
    assert_eq!(
        residency
            .complete(next.run(&mut Scratch::default()))
            .unwrap(),
        InstallOutcome::Installed
    );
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

#[test]
fn 生成错误与其他内容来源均明确失败且不伪装成空气() {
    let other = Arc::new(compile(&[]).unwrap());
    for alternate in [None, Some(other)] {
        let source_mismatch = alternate.is_some();
        let generator = Arc::new(InvalidGenerator {
            base: generator(),
            other: alternate,
        });
        let mut residency = Residency::new(run(), generator, limits(8, 1, 4, 4096));
        residency
            .set_interest(InterestId(1), bounds(0, 0), bounds(0, 0), 0)
            .unwrap();
        let result = residency
            .load_requests(1)
            .unwrap()
            .pop()
            .unwrap()
            .run(&mut Scratch::default());
        let error = residency.complete(result).unwrap_err();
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
    #[test]
    fn 随机兴趣切换与乱序完成始终有界且最终释放快照(
        operations in prop::collection::vec((0_u8..7, -8_i64..=8, any::<usize>()), 0..300),
    ) {
        let generator = generator();
        let charge = ChunkData::uniform(VoxelSample::AIR).memory_usage().total_bytes();
        let mut residency = Residency::new(run(),Arc::clone(&generator), limits(8, 2, 4, charge * 4));
        let mut jobs: Vec<GenerationJob<TerrainGenerator>> = Vec::new();
        let mut previous: Option<GenerationCompletion> = None;
        for (operation, x, selector) in operations {
            match operation {
                0 => residency.set_interest(InterestId(0), bounds(x, x), bounds(x - 1, x + 1), 0).unwrap(),
                1 => jobs.extend(residency.load_requests(2).unwrap()),
                2 | 3 if !jobs.is_empty() => {
                    let index = selector % jobs.len();
                    let job = jobs.swap_remove(index);
                    let completion = if operation == 2 { job.run(&mut Scratch::default()) } else { job.cancel() };
                    previous = Some(completion.clone());
                    residency.complete(completion).unwrap();
                }
                4 => { residency.remove_interest(InterestId(0)); }
                5 => { residency.evict_saved(1, saved()).unwrap(); }
                6 => if let Some(previous) = &previous {
                    let before = residency.stats();
                    prop_assert_eq!(residency.complete(previous.clone()).unwrap(), InstallOutcome::Stale);
                    prop_assert_eq!(residency.stats(), before);
                },
                _ => {}
            }
            let stats = residency.stats();
            prop_assert_eq!(stats.in_flight, jobs.len());
            prop_assert!(stats.in_flight <= 2 && stats.resident <= 4);
            prop_assert!(stats.resident_bytes <= charge * 4 && stats.desired <= 1);
            let mut observed = 0;
            for x in -8..=8 {
                if let Lookup::Known(snapshot) = residency.snapshot(key(x)) {
                    prop_assert_eq!(snapshot.data().data().uniform_value(), Some(VoxelSample::AIR));
                    observed += 1;
                }
            }
            prop_assert_eq!(stats.resident, observed);
        }
        for job in jobs { residency.complete(job.run(&mut Scratch::default())).unwrap(); }
        residency.remove_interest(InterestId(0));
        residency.evict_saved(usize::MAX, saved()).unwrap();
        drop(previous);
        prop_assert_eq!(residency.stats().in_flight, 0);
        prop_assert_eq!(residency.stats().resident, 0);
        prop_assert_eq!(Arc::strong_count(generator.content()), 1);
        prop_assert_eq!(Arc::strong_count(&generator), 2);
        drop(residency);
        prop_assert_eq!(Arc::strong_count(&generator), 1);
    }
}
