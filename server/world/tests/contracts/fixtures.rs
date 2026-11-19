use std::{num::NonZeroUsize, sync::Arc};

use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world::{InstallOutcome, Residency, ResidencyLimits};
use world_state::{GenerationId, RunEpoch, WorldId, WorldRun};
use worldgen::{
    DensityBounds, Generator, Scratch, TerrainBindings, TerrainGenerator, TerrainParameters,
};

pub fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub fn content() -> Arc<CompiledContent> {
    let source = PackSource::parse(
        include_str!("../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    Arc::new(compile(&[source]).unwrap())
}

pub fn generator() -> Arc<TerrainGenerator> {
    Arc::new(
        TerrainGenerator::new(
            content(),
            TerrainParameters::default(),
            &TerrainBindings::default(),
        )
        .unwrap(),
    )
}

pub fn limits(work: usize, flight: usize, chunks: usize, bytes: usize) -> ResidencyLimits {
    ResidencyLimits {
        max_interest_work: NonZeroUsize::new(work).unwrap(),
        max_in_flight: NonZeroUsize::new(flight).unwrap(),
        max_resident_chunks: NonZeroUsize::new(chunks).unwrap(),
        max_resident_bytes: NonZeroUsize::new(bytes).unwrap(),
    }
}

pub fn drain(residency: &mut Residency<TerrainGenerator>) {
    for job in residency.load_requests(usize::MAX).unwrap() {
        assert_eq!(
            residency
                .complete(job.run(&mut Scratch::default()))
                .unwrap(),
            InstallOutcome::Installed
        );
    }
}

pub struct SharedGenerator {
    data: ContentChunk,
}

impl Generator for SharedGenerator {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        self.data.content()
    }

    fn input_id(&self, _space: SpaceId) -> GenerationId {
        GenerationId::from_hash(blake3::hash(b"publication-test-generator"))
    }

    fn point(&self, pos: WorldPos) -> VoxelSample {
        self.data.data().get(ChunkIndex::containing(pos))
    }

    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 0, max: 255 }
    }

    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        Ok(self.data.clone())
    }
}

pub fn shared_directory(chunks: usize, bytes: usize, mixed: bool) -> Residency<SharedGenerator> {
    let data = data(content(), mixed);
    Residency::new(
        run(),
        Arc::new(SharedGenerator { data }),
        ResidencyLimits {
            max_interest_work: NonZeroUsize::new(16).unwrap(),
            max_in_flight: NonZeroUsize::new(4).unwrap(),
            max_resident_chunks: NonZeroUsize::new(chunks).unwrap(),
            max_resident_bytes: NonZeroUsize::new(bytes).unwrap(),
        },
    )
}

fn data(content: Arc<CompiledContent>, mixed: bool) -> ContentChunk {
    ContentChunk::new(
        content,
        ChunkData::from_fn(|index| {
            if mixed && index == ChunkIndex::new(0).unwrap() {
                VoxelSample {
                    natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                    ..VoxelSample::AIR
                }
            } else {
                VoxelSample::AIR
            }
        }),
    )
    .unwrap()
}

pub fn payload(directory: &Residency<SharedGenerator>, mixed: bool) -> ContentChunk {
    let Lookup::Known(snapshot) = directory.snapshot(accounting_key(0)) else {
        panic!("夹具已加载区域");
    };
    data(Arc::clone(snapshot.data().content()), mixed)
}

pub fn accounting_key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}

pub fn accounting_bounds(min: i64, max: i64) -> VoxelBox {
    VoxelBox::new(
        accounting_key(min).origin(),
        RegionId::from(accounting_key(max)).max_inclusive(),
    )
    .unwrap()
}

pub fn fill_residents(directory: &mut Residency<SharedGenerator>) {
    for job in directory.load_requests(usize::MAX).unwrap() {
        assert_eq!(
            directory.complete(job.run(&mut ())).unwrap(),
            InstallOutcome::Installed
        );
    }
}

pub fn assert_resident_accounting(directory: &Residency<SharedGenerator>) {
    let snapshots = (0..2)
        .filter_map(|x| match directory.snapshot(accounting_key(x)) {
            Lookup::Known(snapshot) => Some(snapshot),
            Lookup::NotResident => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(directory.stats().resident, snapshots.len());
    assert_eq!(
        directory.stats().resident_bytes,
        snapshots
            .iter()
            .map(|snapshot| snapshot.data().data().memory_usage().total_bytes())
            .sum::<usize>()
    );
}
