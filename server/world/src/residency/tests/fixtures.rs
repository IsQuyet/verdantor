use std::{collections::HashSet, num::NonZeroUsize, sync::Arc};

use content::{CompiledContent, ContentChunk, ContentRuleError, PackSource, compile};
use space::{ChunkKey, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, NaturalId, NaturalSample, VoxelSample};
use world_state::{RunEpoch, WorldId, WorldRun};
use worldgen::{DensityBounds, Generator, TerrainBindings, TerrainGenerator, TerrainParameters};

use crate::{InstallOutcome, InterestId, InterestOrder};

use super::super::{
    directory::Residency,
    slots::{ResidentUsage, Slot, WorkState},
    types::{ResidencyLimits, ResidencyStats},
};

pub(super) fn directory() -> Residency<TerrainGenerator> {
    let source = PackSource::parse(
        include_str!("../../../../../content/verdantor.base/manifest.json"),
        include_str!("../../../../../content/verdantor.base/definitions.json"),
    )
    .unwrap();
    let generator = TerrainGenerator::new(
        Arc::new(compile(&[source]).unwrap()),
        TerrainParameters::default(),
        &TerrainBindings::default(),
    )
    .unwrap();
    Residency::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(1)),
            epoch: RunEpoch::FIRST,
        },
        Arc::new(generator),
        ResidencyLimits {
            max_interest_work: NonZeroUsize::new(2).unwrap(),
            max_in_flight: NonZeroUsize::new(2).unwrap(),
            max_resident_chunks: NonZeroUsize::new(2).unwrap(),
            max_resident_bytes: NonZeroUsize::new(4096).unwrap(),
        },
    )
}

pub(super) fn request_two(directory: &mut Residency<TerrainGenerator>) {
    let bounds = VoxelBox::new(
        WorldPos::new(SpaceId(1), [0, 1024, 0]),
        WorldPos::new(SpaceId(1), [63, 1055, 31]),
    )
    .unwrap();
    directory
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            InterestOrder::RangeMidpoint,
        )
        .unwrap();
}

pub(super) struct SharedGenerator {
    pub(super) base: Arc<TerrainGenerator>,
    pub(super) data: ContentChunk,
}

impl Generator for SharedGenerator {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        self.base.content()
    }

    fn input_id(&self, space: space::SpaceId) -> world_state::GenerationId {
        self.base.input_id(space)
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

pub(super) fn shared_directory(
    chunks: usize,
    bytes: usize,
    mixed: bool,
) -> Residency<SharedGenerator> {
    let original = directory();
    let run = original.run_id();
    let base = original.generator;
    let data = ChunkData::from_fn(|index| {
        if mixed && index == ChunkIndex::new(0).unwrap() {
            VoxelSample {
                natural: NaturalSample::new(NaturalId(0), 200).unwrap(),
                ..VoxelSample::AIR
            }
        } else {
            VoxelSample::AIR
        }
    });
    let data = ContentChunk::new(Arc::clone(base.content()), data).unwrap();
    Residency::new(
        run,
        Arc::new(SharedGenerator { base, data }),
        ResidencyLimits {
            max_interest_work: NonZeroUsize::new(16).unwrap(),
            max_in_flight: NonZeroUsize::new(4).unwrap(),
            max_resident_chunks: NonZeroUsize::new(chunks).unwrap(),
            max_resident_bytes: NonZeroUsize::new(bytes).unwrap(),
        },
    )
}

pub(super) fn accounting_key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 32, 0]).unwrap()
}

pub(super) fn accounting_bounds(min: i64, max: i64) -> VoxelBox {
    VoxelBox::new(
        accounting_key(min).origin(),
        RegionId::from(accounting_key(max)).max_inclusive(),
    )
    .unwrap()
}

// 从权威目录完整重算，不把条目费用或合计缓存当作 oracle。
pub(super) fn assert_resident_accounting<G: Generator + 'static>(directory: &Residency<G>) {
    let mut expected = ResidencyStats {
        desired: directory.desired.len(),
        queued: 0,
        in_flight: directory.in_flight.len(),
        resident: 0,
        resident_bytes: 0,
        failed: 0,
        blocked: 0,
    };
    for slot in directory.slots.entries.values() {
        match slot {
            Slot::Resident(resident) => {
                let actual = resident.snapshot.data().data().memory_usage().total_bytes();
                assert_eq!(resident.payload_bytes, actual);
                expected.resident = expected.resident.checked_add(1).unwrap();
                expected.resident_bytes = expected.resident_bytes.checked_add(actual).unwrap();
            }
            Slot::Pending(WorkState::Queued) => expected.queued += 1,
            Slot::Pending(WorkState::Failed) => expected.failed += 1,
            Slot::Pending(WorkState::Blocked) => expected.blocked += 1,
            Slot::Pending(WorkState::Loading(_) | WorkState::Deferred) => {}
        }
    }
    assert_eq!(
        directory.slots.resident,
        ResidentUsage {
            chunks: expected.resident,
            bytes: expected.resident_bytes
        }
    );
    assert_eq!(directory.stats(), expected);
    let queued = directory
        .slots
        .entries
        .iter()
        .filter_map(|(&key, slot)| matches!(slot, Slot::Pending(WorkState::Queued)).then_some(key))
        .collect::<HashSet<_>>();
    assert_eq!(directory.slots.queued, queued);
}

pub(super) fn fill_residents(directory: &mut Residency<SharedGenerator>) {
    for job in directory.load_requests(usize::MAX).unwrap() {
        assert_resident_accounting(directory);
        assert_eq!(
            directory.complete(job.run(&mut ())).unwrap(),
            InstallOutcome::Installed
        );
        assert_resident_accounting(directory);
    }
}
