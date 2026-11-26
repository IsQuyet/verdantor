use std::{collections::HashSet, num::NonZeroUsize, sync::Arc, time::Instant};

use content::{CompiledContent, ContentChunk, ContentRuleError, compile};
use net::{ChunkResult, ServerControl, SessionId, SubscriptionId};
use space::{ChunkKey, ChunkRange, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalId, NaturalSample, VoxelSample};
use world::{InterestId, Residency, ResidencyLimits};
use world_state::{
    ChunkContentId, ChunkSnapshot, ChunkTarget, ChunkUpdate, GenerationId, RunEpoch,
    UpdateResolution, WorldId, WorldRun,
};
use worldgen::{DensityBounds, Generator};

use super::super::{
    pending::{FrozenRepair, FrozenTarget, InitialSource, Pending},
    prepare::{PlanEntry, Workspace},
    quote::{BatchFees, BatchReservation, BatchShape, MemberFees},
    selection::WindowSelection,
    state::Reconciliation,
};
use crate::session::{Delivery, DeliveryItem, InitialMessage};

pub(super) struct DenseGenerator {
    chunk: ContentChunk,
}

impl Generator for DenseGenerator {
    type Scratch = ();
    fn content(&self) -> &Arc<CompiledContent> {
        self.chunk.content()
    }
    fn input_id(&self, _space: SpaceId) -> GenerationId {
        GenerationId::from_hash(blake3::hash(b"host-preparation"))
    }
    fn point(&self, _position: WorldPos) -> VoxelSample {
        VoxelSample::AIR
    }
    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 0, max: 255 }
    }
    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        Ok(self.chunk.clone())
    }
}

pub(super) struct Fixture {
    pub(super) world: Residency<DenseGenerator>,
    pub(super) reconciliation: Reconciliation,
    pub(super) now: Instant,
}

#[derive(Clone, Copy)]
pub(super) enum Case {
    Full,
    Patch,
    Cache,
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn range(first: i64, last: i64) -> ChunkRange {
    ChunkRange::from_box(
        VoxelBox::new(
            key(first).origin(),
            RegionId::from(key(last)).max_inclusive(),
        )
        .unwrap(),
    )
}

pub(super) fn id() -> SubscriptionId {
    SubscriptionId::new(
        SessionId::new(uuid::Uuid::from_u128(7)),
        std::num::NonZeroU64::MIN,
    )
}

pub(super) fn fixture(resident: usize, desired: usize) -> Fixture {
    let content = Arc::new(compile(&[]).unwrap());
    let data = ChunkData::from_fn(|index| VoxelSample {
        natural: NaturalSample::new(
            NaturalId(0),
            128 + u8::try_from(index.linear() % 127).unwrap(),
        )
        .unwrap(),
        ..VoxelSample::AIR
    });
    let generator = DenseGenerator {
        chunk: ContentChunk::new(content, data).unwrap(),
    };
    let count = |n| NonZeroUsize::new(n).unwrap();
    let mut world = Residency::new(
        WorldRun {
            world: WorldId::new(uuid::Uuid::from_u128(6)),
            epoch: RunEpoch::FIRST,
        },
        Arc::new(generator),
        ResidencyLimits {
            max_interest_work: count(16),
            max_in_flight: count(16),
            max_resident_chunks: count(16),
            max_resident_bytes: count(16_000_000),
        },
    );
    let bounds = VoxelBox::new(
        key(0).origin(),
        RegionId::from(key(i64::try_from(resident - 1).unwrap())).max_inclusive(),
    )
    .unwrap();
    world
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            world::InterestOrder::RangeMidpoint,
        )
        .unwrap();
    for job in world.load_requests(resident).unwrap() {
        world.complete(job.run(&mut ())).unwrap();
    }
    let now = Instant::now();
    let mut reconciliation = Reconciliation::new();
    reconciliation.change_range(None, &range(0, i64::try_from(desired - 1).unwrap()));
    Fixture {
        world,
        reconciliation,
        now,
    }
}

pub(super) fn snapshot(world: &Residency<DenseGenerator>, key: ChunkKey) -> ChunkSnapshot {
    let Lookup::Known(snapshot) = world.snapshot(key) else {
        panic!("已驻留测试区域");
    };
    snapshot
}

pub(super) fn content_owners(world: &Residency<DenseGenerator>) -> usize {
    let Lookup::Known(snapshot) = world.snapshot_ref(key(0)) else {
        panic!("借用已驻留事实");
    };
    Arc::strong_count(snapshot.data().content())
}

pub(super) fn acknowledge_initial(fixture: &mut Fixture) {
    let delivery = fixture
        .reconciliation
        .prepare_at(
            id(),
            &fixture.world,
            fixture.now,
            usize::MAX.into(),
            |_, _| false,
        )
        .unwrap()
        .unwrap();
    let batch = fixture
        .reconciliation
        .pending
        .as_ref()
        .unwrap()
        .manifest
        .id();
    drop(delivery);
    fixture
        .reconciliation
        .acknowledge_at(batch, false, &[], 16, fixture.now)
        .unwrap();
    fixture.reconciliation.full_builds = 0;
    fixture.reconciliation.take_snapshot_checks();
}

pub(super) fn edit(world: &mut Residency<DenseGenerator>, key: ChunkKey, density: u8) {
    let snapshot = snapshot(world, key);
    let mut editor = snapshot.data().data().edit();
    editor.set_natural(
        ChunkIndex::new(0).unwrap(),
        NaturalSample::new(NaturalId(0), density).unwrap(),
    );
    world
        .publish(vec![world::ChunkReplacement {
            key,
            base: snapshot.changed_at(),
            data: ContentChunk::new(Arc::clone(snapshot.data().content()), editor.finish())
                .unwrap(),
        }])
        .unwrap();
}

pub(super) fn case_fixture(case: Case) -> Fixture {
    let mut fixture = fixture(2, 2);
    if matches!(case, Case::Patch) {
        acknowledge_initial(&mut fixture);
        for x in 0..2 {
            edit(&mut fixture.world, key(x), 200);
        }
        fixture
            .reconciliation
            .changes(HashSet::from([key(0), key(1)]));
    }
    fixture
}

pub(super) fn cached(case: Case) -> impl FnMut(ChunkKey, ChunkContentId) -> bool {
    move |_, _| matches!(case, Case::Cache)
}

pub(super) fn workspace_capacities(fixture: &mut Fixture, case: Case) -> [usize; 3] {
    let WindowSelection::Selected(selection) = fixture
        .reconciliation
        .select_window(
            crate::tests::support::approval(id()),
            &fixture.world,
            usize::MAX.into(),
        )
        .unwrap()
    else {
        panic!("无限额测试窗口");
    };
    let workspace = fixture
        .reconciliation
        .preview(&fixture.world, selection, cached(case))
        .unwrap();
    [
        workspace.plans.capacity(),
        workspace.maintained.capacity(),
        workspace.exits.capacity(),
    ]
}

fn full_snapshot(update: &ChunkUpdate) -> ChunkSnapshot {
    let UpdateResolution::Ready(snapshot) = update.resolve(None).unwrap() else {
        panic!("冻结 Full");
    };
    snapshot
}

fn frozen_snapshot(target: &FrozenTarget, delivery: &Delivery) -> ChunkSnapshot {
    match target {
        FrozenTarget::Repairable(repair) => full_snapshot(&repair.full),
        FrozenTarget::InitialFull(target) => {
            let update = delivery
                .initial_items()
                .find_map(|item| match &item.message {
                    InitialMessage::Payload(result) if result.update.key() == target.key() => {
                        Some(&result.update)
                    }
                    _ => None,
                })
                .unwrap();
            full_snapshot(update)
        }
    }
}

// 独立遍历真实 owner、实际容量及领域布局，不读取预存的费用合计作为 oracle。
pub(crate) fn owner_costs(
    pending: &Pending,
    delivery: &Delivery,
    capacities: [usize; 3],
) -> [usize; 6] {
    let frozen = pending
        .targets
        .iter()
        .map(|target| frozen_snapshot(target, delivery))
        .collect::<Vec<_>>();
    let heap = |snapshot: &ChunkSnapshot| {
        snapshot.data().data().memory_usage().heap_bytes
            + snapshot.brick_changes().memory_usage().heap_bytes
    };
    let full = pending
        .targets
        .iter()
        .zip(&frozen)
        .map(|(target, snapshot)| match target {
            FrozenTarget::InitialFull(_) => {
                size_of::<ChunkTarget>() + snapshot.brick_changes().memory_usage().heap_bytes
            }
            FrozenTarget::Repairable(_) => size_of::<ChunkUpdate>() + heap(snapshot),
        })
        .sum::<usize>();
    let initial = initial_owner_bytes(delivery, &frozen);
    let mut repair = 0;
    let mut patch_extra = 0;
    for (target, snapshot) in pending.targets.iter().zip(&frozen) {
        if target.initial() != InitialSource::Full {
            repair = repair.max(size_of::<Delivery>() + size_of::<ChunkResult>() + heap(snapshot));
        }
        if let InitialSource::Patch(base) = target.initial() {
            patch_extra = patch_extra.max(
                voxel::ChunkPatch::from_chunk_construction_extra_bytes(
                    snapshot.brick_changes().since(base.observed.seq()),
                )
                .max(ChunkUpdate::planning_extra_bytes()),
            );
        }
    }
    let metadata = size_of::<Pending>()
        + size_of_val(pending.targets.as_ref())
        + pending
            .targets
            .iter()
            .filter(|target| matches!(target, FrozenTarget::Repairable(_)))
            .count()
            * (size_of::<FrozenRepair>() - size_of::<ChunkUpdate>())
        + size_of_val(pending.maintained.as_ref())
        + pending.manifest.heap_bytes();
    let work = workspace_owner_bytes(capacities);
    let frame = size_of::<super::super::materialize::Materialization>()
        + size_of::<FrozenTarget>()
        + size_of::<FrozenRepair>()
        + size_of::<DeliveryItem>()
        + size_of::<ChunkUpdate>()
        + size_of::<ChunkTarget>()
        + size_of::<ServerControl>()
        + size_of::<net::ChunkResult>()
        + size_of::<BatchShape>()
        + patch_extra;
    let planning = if capacities[0] == 0 {
        0
    } else {
        ChunkUpdate::planning_extra_bytes()
    };
    let construction = work + planning.max(frame);
    [
        full,
        initial,
        repair,
        metadata,
        construction,
        full + initial.max(repair) + metadata + construction,
    ]
}

fn initial_owner_bytes(delivery: &Delivery, frozen: &[ChunkSnapshot]) -> usize {
    let mut bytes = size_of::<Delivery>() + delivery.initial_capacity() * size_of::<DeliveryItem>();
    for item in delivery.initial_items() {
        bytes += match &item.message {
            InitialMessage::Manifest(manifest) => manifest.heap_bytes(),
            InitialMessage::Cached(target) => {
                let snapshot = frozen
                    .iter()
                    .find(|snapshot| snapshot.key() == target.key())
                    .unwrap();
                size_of::<ChunkTarget>() + snapshot.brick_changes().memory_usage().heap_bytes
            }
            InitialMessage::Payload(result) => {
                let snapshot = frozen
                    .iter()
                    .find(|snapshot| snapshot.key() == result.update.key())
                    .unwrap();
                let data = if result.update.base().is_some() {
                    voxel::ChunkPatch::from_chunk(snapshot.data().data(), result.update.masks())
                        .memory_usage()
                        .heap_bytes
                } else {
                    snapshot.data().data().memory_usage().heap_bytes
                };
                size_of::<net::ChunkResult>()
                    + data
                    + snapshot.brick_changes().memory_usage().heap_bytes
            }
        };
    }
    bytes
}

pub(super) fn workspace_owner_bytes(capacities: [usize; 3]) -> usize {
    size_of::<Workspace<'_>>()
        + 2 * size_of::<super::super::selection::Selection>()
        + 2 * size_of::<BatchFees>()
        + 3 * size_of::<MemberFees>()
        + capacities[0] * size_of::<PlanEntry<'_>>()
        + (capacities[1] + capacities[2]) * size_of::<ChunkKey>()
}

pub(super) fn reservation_parts(reservation: BatchReservation) -> [usize; 6] {
    [
        reservation.frozen,
        reservation.initial,
        reservation.repair,
        reservation.metadata,
        reservation.construction_peak,
        reservation.total,
    ]
}

pub(super) fn fixture_costs(fixture: &mut Fixture, case: Case) -> [usize; 6] {
    let capacities = workspace_capacities(fixture, case);
    let delivery = fixture
        .reconciliation
        .prepare_at(
            id(),
            &fixture.world,
            fixture.now,
            usize::MAX.into(),
            cached(case),
        )
        .unwrap()
        .unwrap();
    let pending = fixture.reconciliation.pending.as_ref().unwrap();
    let costs = owner_costs(pending, &delivery, capacities);
    assert_eq!(reservation_parts(pending.reservation), costs);
    assert_eq!(delivery.owned_bytes(), costs[1]);
    costs
}

pub(super) fn case_costs(case: Case) -> [usize; 6] {
    fixture_costs(&mut case_fixture(case), case)
}

pub(super) fn indivisible_fixture(case: Case) -> Fixture {
    match case {
        Case::Patch => case_fixture(case),
        Case::Full | Case::Cache => fixture(1, 1),
    }
}
