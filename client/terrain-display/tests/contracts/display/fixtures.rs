use std::{
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
    time::{Duration, Instant},
};

use content::{CompiledContent, ContentChunk, PackSource, compile};
use mesh::NaturalMethod;
use net::{
    BatchChange, BatchId, BatchManifest, ChunkResult, ServerControl, SessionId, SubscriptionId,
};
use rayon::{ThreadPool, ThreadPoolBuilder};
use replica::{ConfirmedView, Replica, ReplicaLimits};
use space::{ChunkKey, SpaceId};
use terrain_display::{
    DisplayBudget, DisplayGroupId, DisplayIssue, DisplayLimits, DisplayRecord, NaturalDisplay,
    NaturalView,
};
use voxel::{BrickPosition, ChunkData, Lookup, NaturalSample, VoxelSample};
use world_state::{
    ChunkSnapshot, ColumnVersion, CommitPoint, CommitSeq, GenerationId, RunEpoch, WorldId, WorldRun,
};

use crate::{
    display_wait::await_display,
    support::{approval, column_changes},
};

pub(super) const MODES: [NaturalView; 3] = [
    NaturalView::Surface(NaturalMethod::SurfaceNets),
    NaturalView::Surface(NaturalMethod::MarchingCubes),
    NaturalView::RawCubes,
];

pub(super) fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

pub(super) fn run() -> WorldRun {
    WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    }
}

pub(super) fn key(x: i64) -> ChunkKey {
    ChunkKey::new(SpaceId(1), [x, 0, 0]).unwrap()
}

pub(super) fn pool() -> Arc<ThreadPool> {
    Arc::new(ThreadPoolBuilder::new().num_threads(1).build().unwrap())
}

pub(super) fn limits() -> DisplayLimits {
    DisplayLimits {
        max_targets: count(8),
        max_in_flight: count(1),
        max_input_bytes: count(1_000_000),
        max_meshes: count(8),
        max_mesh_bytes: count(2_000_000),
        max_build_bytes: count(2_000_000),
    }
}

pub(super) fn view(
    run: WorldRun,
    height: Option<u8>,
    seq: u64,
    generation: u8,
    full: bool,
    block_version: u64,
) -> Arc<ConfirmedView> {
    let mut keys = Vec::new();
    if full {
        for z in -1..=2 {
            for y in -1..=2 {
                for x in -1..=2 {
                    keys.push(ChunkKey::new(SpaceId(1), [x, y, z]).unwrap());
                }
            }
        }
    } else {
        keys.push(key(0));
    }
    view_with_keys(run, height, seq, generation, keys, block_version)
}

pub(super) fn face_keys() -> Vec<ChunkKey> {
    [
        [0, 0, 0],
        [-1, 0, 0],
        [1, 0, 0],
        [0, -1, 0],
        [0, 1, 0],
        [0, 0, -1],
        [0, 0, 1],
    ]
    .map(|offset| key(0).checked_offset(offset).unwrap())
    .to_vec()
}

pub(super) fn view_with_keys(
    run: WorldRun,
    height: Option<u8>,
    seq: u64,
    generation: u8,
    keys: Vec<ChunkKey>,
    block_version: u64,
) -> Arc<ConfirmedView> {
    let pack = PackSource::parse(
        r#"{"format_version":4,"id":"test","dependencies":[]}"#,
        r#"[{"operation":"define","id":"test:rock","definition":{"kind":"natural"}}]"#,
    )
    .unwrap();
    let content = Arc::new(compile(&[pack]).unwrap());
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(2)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let mut replica = Replica::new(
        run,
        Arc::clone(&content),
        subscription,
        ReplicaLimits {
            pending_batches: count(4),
            chunks_per_batch: count(64),
            staged_chunks: count(64),
            staged_bytes: count(2_000_000),
            rebuild_bytes: count(2_000_000),
            confirmed_chunks: count(64),
            confirmed_bytes: count(2_000_000),
            max_wait: Duration::from_secs(20),
        },
    );
    let now = Instant::now();
    let at = CommitPoint::new(run, CommitSeq::new(seq));
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at },
                    approval(subscription, key(0)),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    let root_key = key(0);
    for chunk_key in keys {
        let data = if chunk_key == root_key && height.is_some() {
            ChunkData::from_fn(|index| {
                let raw = 128
                    + 32 * (2 * i32::from(index.coords()[1]) + 1 - 2 * i32::from(height.unwrap()));
                VoxelSample {
                    natural: NaturalSample::from_density(
                        u8::try_from(raw.clamp(0, 255)).unwrap(),
                        std::num::NonZeroU16::MIN,
                    ),
                    ..VoxelSample::AIR
                }
            })
        } else {
            ChunkData::uniform(VoxelSample::AIR)
        };
        let versions = if chunk_key == root_key {
            [
                ColumnVersion::from_commit(CommitSeq::new(seq)),
                ColumnVersion::from_commit(CommitSeq::new(block_version)),
                ColumnVersion::BASELINE,
            ]
        } else {
            [ColumnVersion::BASELINE; 3]
        };
        let snapshot = ChunkSnapshot::new(
            chunk_key,
            GenerationId::from_hash(blake3::hash(&[generation])),
            ContentChunk::new(Arc::clone(&content), data).unwrap(),
            versions,
            if chunk_key == root_key {
                at
            } else {
                CommitPoint::baseline(run)
            },
            column_changes(versions),
        )
        .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    Arc::clone(replica.confirmed())
}

pub(super) fn data_view(
    root: ChunkKey,
    data: &ChunkData,
    content: &Arc<CompiledContent>,
    seq: u64,
) -> Arc<ConfirmedView> {
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(3)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let mut replica = Replica::new(
        run(),
        Arc::clone(content),
        subscription,
        ReplicaLimits {
            pending_batches: count(2),
            chunks_per_batch: count(27),
            staged_chunks: count(27),
            staged_bytes: count(2_000_000),
            rebuild_bytes: count(2_000_000),
            confirmed_chunks: count(27),
            confirmed_bytes: count(2_000_000),
            max_wait: Duration::from_secs(20),
        },
    );
    let mut keys = Vec::new();
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                keys.push(root.checked_offset([x, y, z]).unwrap());
            }
        }
    }
    let now = Instant::now();
    let point = CommitPoint::new(run(), CommitSeq::new(seq));
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at: point },
                    approval(subscription, root),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    for chunk_key in keys {
        let snapshot = ChunkSnapshot::new(
            chunk_key,
            GenerationId::from_hash(blake3::hash(b"budget-view")),
            ContentChunk::new(
                Arc::clone(content),
                if chunk_key == root {
                    data.clone()
                } else {
                    ChunkData::uniform(VoxelSample::AIR)
                },
            )
            .unwrap(),
            if chunk_key == root {
                [
                    ColumnVersion::from_commit(CommitSeq::new(seq)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ]
            } else {
                [ColumnVersion::BASELINE; 3]
            },
            if chunk_key == root {
                point
            } else {
                CommitPoint::baseline(run())
            },
            column_changes(if chunk_key == root {
                [
                    ColumnVersion::from_commit(CommitSeq::new(seq)),
                    ColumnVersion::BASELINE,
                    ColumnVersion::BASELINE,
                ]
            } else {
                [ColumnVersion::BASELINE; 3]
            }),
        )
        .unwrap();
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    Arc::clone(replica.confirmed())
}

pub(super) fn input_requirement(view: &Arc<ConfirmedView>, mode: NaturalView) -> usize {
    let mut probe = NaturalDisplay::new(
        run(),
        pool(),
        DisplayLimits {
            max_input_bytes: count(1),
            ..limits()
        },
    );
    probe.set_mode(mode).unwrap();
    probe
        .set_targets(DisplayGroupId(0), key(0), &[key(0)], Arc::clone(view))
        .unwrap();
    probe.advance(budget()).unwrap();
    let Some(DisplayIssue::InputBytes {
        required: Some(required),
        ..
    }) = probe.issue(key(0))
    else {
        panic!("输入计费诊断");
    };
    required
}

pub(super) fn mesh_requirement(
    key: ChunkKey,
    view: &Arc<ConfirmedView>,
    mode: NaturalView,
) -> usize {
    let mut probe = NaturalDisplay::new(run(), pool(), limits());
    probe.set_mode(mode).unwrap();
    probe
        .set_targets(DisplayGroupId(0), key, &[key], Arc::clone(view))
        .unwrap();
    await_mesh(&mut probe, key);
    record(&probe, key).memory_usage().total_bytes()
}

pub(super) fn budget() -> DisplayBudget {
    DisplayBudget {
        results: 8,
        requests: 8,
    }
}

#[track_caller]
pub(super) fn await_mesh(display: &mut NaturalDisplay, key: ChunkKey) {
    await_mesh_with_timeout(display, key, Duration::from_secs(10));
}

#[track_caller]
pub(super) fn await_mesh_with_timeout(
    display: &mut NaturalDisplay,
    key: ChunkKey,
    timeout: Duration,
) {
    await_display(display, &[key], timeout, budget(), |display| {
        matches!(display.displayed(key), Lookup::Known(_))
    });
}

pub(super) fn record(display: &NaturalDisplay, key: ChunkKey) -> &DisplayRecord {
    let Lookup::Known(record) = display.displayed(key) else {
        panic!("已安装显示");
    };
    record
}

pub(super) fn view_with_brick_change(
    baseline: &Arc<ConfirmedView>,
    changed_key: ChunkKey,
    column: voxel::ColumnKind,
    position: BrickPosition,
) -> Arc<ConfirmedView> {
    let keys = (-1..=1)
        .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
        .map(|offset| key(0).checked_offset(offset).unwrap())
        .collect::<Vec<_>>();
    let Lookup::Known(root) = baseline.snapshot(key(0)) else {
        panic!("根块已知")
    };
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(909)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let mut replica = Replica::new(
        run(),
        Arc::clone(root.data().content()),
        subscription,
        ReplicaLimits {
            pending_batches: count(2),
            chunks_per_batch: count(27),
            staged_chunks: count(27),
            staged_bytes: count(8_000_000),
            rebuild_bytes: count(8_000_000),
            confirmed_chunks: count(27),
            confirmed_bytes: count(8_000_000),
            max_wait: Duration::from_secs(20),
        },
    );
    let now = Instant::now();
    let sequence = CommitSeq::new(2);
    let at = CommitPoint::new(run(), sequence);
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot { at },
                    approval(subscription, key(0)),
                    keys.clone(),
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    for requested in keys {
        let Lookup::Known(original) = baseline.snapshot(requested) else {
            panic!("完整输入")
        };
        let snapshot = if requested == changed_key {
            let mut masks = [0; 3];
            masks[column.index()] = 1 << position.linear();
            let mut columns = original.column_versions();
            columns[column.index()] = ColumnVersion::from_commit(sequence);
            ChunkSnapshot::new(
                requested,
                original.generation(),
                original.data().clone(),
                columns,
                at,
                original.brick_changes().advanced(sequence, masks).unwrap(),
            )
            .unwrap()
        } else {
            original.clone()
        };
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot),
                },
                now,
            )
            .unwrap();
    }
    let ready = replica.prepare(now).unwrap().unwrap();
    replica.adopt(ready, now).unwrap();
    Arc::clone(replica.confirmed())
}
