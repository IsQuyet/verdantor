use std::{
    collections::HashSet,
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::Instant,
};

use content::{CompiledContent, ContentChunk, ContentRuleError, compile};
use imbl::{HashMap as PersistentMap, HashSet as PersistentSet};
use net::{
    BatchChange, BatchId, BatchManifest, HoldingBoundary, HoldingEntry, SessionId, SubscriptionId,
};
use space::{ChunkKey, ChunkRange, RegionId, SpaceId, VoxelBox, WorldPos};
use voxel::{ChunkData, ChunkIndex, VoxelSample};
use world::{InstallOutcome, InterestId, Residency, ResidencyLimits};
use world_state::{
    ChunkRevisionId, ChunkSnapshot, ChunkUpdate, CommitPoint, GenerationId, RunEpoch, WorldId,
    WorldRun,
};
use worldgen::{DensityBounds, Generator};

use super::super::{
    holdings::Held,
    pending::{FrozenTarget, InitialSource, Pending, RepairState},
    quote::BatchReservation,
    state::Reconciliation,
};
use crate::DisconnectReason;

impl Reconciliation {
    pub(super) fn prepare_parts<G: Generator + 'static>(
        &mut self,
        id: SubscriptionId,
        residency: &Residency<G>,
        now: Instant,
        cached: impl FnMut(ChunkKey, world_state::ChunkContentId) -> bool,
    ) -> Result<Option<(BatchManifest, Vec<ChunkUpdate>)>, DisconnectReason> {
        let Some(delivery) = self.prepare_at(id, residency, now, usize::MAX.into(), cached)? else {
            return Ok(None);
        };
        let manifest = self.pending.as_ref().unwrap().manifest.clone();
        let updates = delivery
            .initial_items()
            .filter_map(|item| match &item.message {
                crate::session::InitialMessage::Payload(result) => Some(result.update.clone()),
                crate::session::InitialMessage::Manifest(_) => None,
                crate::session::InitialMessage::Cached(_) => panic!("此夹具未报价缓存"),
            })
            .collect();
        Ok(Some((manifest, updates)))
    }
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn range(last: i64) -> ChunkRange {
    span(0, last)
}

pub(super) fn span(first: i64, last: i64) -> ChunkRange {
    ChunkRange::from_box(
        VoxelBox::new(
            key(first).origin(),
            RegionId::from(key(last)).max_inclusive(),
        )
        .unwrap(),
    )
}

pub(super) fn demanded(last: i64) -> Reconciliation {
    let mut reconciliation = Reconciliation::new();
    reconciliation.change_range(None, &range(last));
    reconciliation
}

pub(super) fn pending(serial: u64, keys: &[ChunkKey], started: Instant) -> Pending {
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let targets: Vec<_> = keys
        .iter()
        .map(|&key| {
            let full = ChunkUpdate::full(ChunkSnapshot::baseline(
                run,
                key,
                GenerationId::from_hash(blake3::hash(b"reconciliation-test")),
                ContentChunk::new(
                    Arc::new(compile(&[]).unwrap()),
                    ChunkData::uniform(VoxelSample::AIR),
                )
                .unwrap(),
            ));
            FrozenTarget::InitialFull(Box::new(full.target().clone()))
        })
        .collect();
    Pending {
        manifest: BatchManifest::new(
            BatchId::new(
                SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
                NonZeroU64::new(serial).unwrap(),
            ),
            BatchChange::Snapshot {
                at: CommitPoint::baseline(run),
            },
            crate::tests::support::approval(
                (BatchId::new(
                    SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN),
                    NonZeroU64::new(serial).unwrap(),
                ))
                .subscription(),
            ),
            keys.to_vec(),
        )
        .unwrap(),
        maintained: keys.iter().copied().collect(),
        reservation: BatchReservation {
            frozen: targets
                .iter()
                .map(|target| target.memory_usage().total_bytes())
                .sum(),
            total: targets
                .iter()
                .map(|target| target.memory_usage().total_bytes())
                .sum(),
            ..BatchReservation::default()
        },
        targets: targets.into_boxed_slice(),
        started,
    }
}

pub(super) fn confirmed(last: i64, now: Instant) -> Reconciliation {
    let mut reconciliation = demanded(last);
    let first = pending(1, &range(last).keys().collect::<Vec<_>>(), now);
    let batch = first.manifest.id();
    reconciliation.dirty.clear();
    reconciliation.exits.clear();
    reconciliation.pending = Some(first);
    reconciliation
        .acknowledge_at(batch, false, &[], usize::MAX, now)
        .unwrap();
    reconciliation
}

pub(super) fn entries(reconciliation: &Reconciliation) -> Vec<HoldingEntry> {
    let mut entries: Vec<_> = reconciliation.holding_entries().unwrap().collect();
    entries.sort_unstable_by_key(|entry| (entry.key.space().0, entry.key.coords()));
    entries
}

pub(super) struct UniformGenerator {
    chunk: ContentChunk,
}

impl Generator for UniformGenerator {
    type Scratch = ();

    fn content(&self) -> &Arc<CompiledContent> {
        self.chunk.content()
    }

    fn input_id(&self, _space: SpaceId) -> GenerationId {
        GenerationId::from_hash(blake3::hash(b"reconciliation-test"))
    }

    fn point(&self, _pos: WorldPos) -> VoxelSample {
        VoxelSample::AIR
    }

    fn bounds(&self, _region: RegionId) -> DensityBounds {
        DensityBounds { min: 255, max: 255 }
    }

    fn chunk(
        &self,
        _key: ChunkKey,
        _scratch: &mut (),
    ) -> Result<ContentChunk, (ChunkIndex, ContentRuleError)> {
        Ok(self.chunk.clone())
    }
}

pub(super) fn residency(last: i64) -> Residency<UniformGenerator> {
    let run = pending(1, &[], Instant::now())
        .manifest
        .change()
        .target()
        .run();
    let count = |n| NonZeroUsize::new(n).unwrap();
    let mut residency = Residency::new(
        run,
        Arc::new(UniformGenerator {
            chunk: ContentChunk::new(
                Arc::new(compile(&[]).unwrap()),
                ChunkData::uniform(VoxelSample::AIR),
            )
            .unwrap(),
        }),
        ResidencyLimits {
            max_interest_work: count(32),
            max_in_flight: count(32),
            max_resident_chunks: count(32),
            max_resident_bytes: count(1_000_000),
        },
    );
    let bounds = VoxelBox::new(key(0).origin(), RegionId::from(key(last)).max_inclusive()).unwrap();
    residency
        .set_interest(
            InterestId(1),
            bounds,
            bounds,
            0,
            world::InterestOrder::RangeMidpoint,
        )
        .unwrap();
    for job in residency.load_requests(32).unwrap() {
        assert_eq!(
            residency.complete(job.run(&mut ())).unwrap(),
            InstallOutcome::Installed
        );
    }
    residency
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PendingTargetState {
    key: ChunkKey,
    revision: ChunkRevisionId,
    initial: InitialSource,
    repair: RepairState,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ReconciliationState {
    pub(super) boundary: Option<HoldingBoundary>,
    held: PersistentMap<ChunkKey, Held>,
    pub(super) maintained: Option<PersistentSet<ChunkKey>>,
    pending: Option<(BatchManifest, Box<[ChunkKey]>, usize, Instant)>,
    targets: Vec<PendingTargetState>,
    pub(super) work: [HashSet<ChunkKey>; 5],
    capacities: [usize; 5],
    snapshot_checks: usize,
    range_changes: usize,
}

pub(super) fn state(reconciliation: &Reconciliation) -> ReconciliationState {
    let mut targets: Vec<_> = reconciliation
        .pending
        .iter()
        .flat_map(|pending| &pending.targets)
        .map(|target| PendingTargetState {
            key: target.target().key(),
            revision: target.target().revision(),
            initial: target.initial(),
            repair: target.repair_state(),
        })
        .collect();
    targets.sort_unstable_by_key(|target| (target.key.space().0, target.key.coords()));
    ReconciliationState {
        boundary: reconciliation.holding_boundary(),
        held: reconciliation.held.clone(),
        maintained: reconciliation
            .confirmed
            .as_ref()
            .map(|confirmed| confirmed.maintained.clone()),
        pending: reconciliation.pending.as_ref().map(|pending| {
            (
                pending.manifest.clone(),
                pending.maintained.clone(),
                pending.reservation.total,
                pending.started,
            )
        }),
        targets,
        work: [
            reconciliation.desired.iter().copied().collect(),
            reconciliation.dirty.clone(),
            reconciliation.missing.clone(),
            reconciliation.blocked.clone(),
            reconciliation.exits.clone(),
        ],
        capacities: reconciliation.key_capacities(),
        snapshot_checks: reconciliation.snapshot_checks,
        range_changes: reconciliation.range_changes,
    }
}
