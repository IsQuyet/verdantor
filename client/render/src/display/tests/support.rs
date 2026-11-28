use crate::display::record::DisplayTicket;
use crate::{
    DisplayRecord, NaturalView,
    task::{MeshCompletion, MeshScratch, MeshTask},
};
use compute::ComputeTask;
use content::{CompiledContent, ContentChunk, PackSource};
use space::{ChunkKey, SpaceId};
use std::{num::NonZeroU64, sync::Arc};
use voxel::{ChunkData, ChunkIndex, Lookup, NaturalSample, VoxelSample};
use world_state::{ChunkSnapshot, GenerationId, RunEpoch, WorldId, WorldRun};

pub(in crate::display) fn confirmed(
    keys: &[ChunkKey],
    generation: u8,
) -> Arc<replica::ConfirmedView> {
    let content = Arc::new(content::compile(&[]).unwrap());
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let snapshots: Vec<_> = keys
        .iter()
        .map(|&key| {
            ChunkSnapshot::baseline(
                run,
                key,
                GenerationId::from_hash(blake3::hash(&[generation])),
                ContentChunk::new(Arc::clone(&content), ChunkData::uniform(VoxelSample::AIR))
                    .unwrap(),
            )
        })
        .collect();
    confirmed_snapshots(&snapshots)
}

pub(in crate::display) fn confirmed_snapshots(
    snapshots: &[ChunkSnapshot],
) -> Arc<replica::ConfirmedView> {
    use net::{
        BatchChange, BatchId, BatchManifest, ChunkResult, InterestApproval, InterestCapacity,
        InterestRequest, InterestVersion, ServerControl, SessionId, SubscriptionId,
    };
    use std::{
        num::{NonZeroU64, NonZeroUsize},
        time::{Duration, Instant},
    };
    use world_state::CommitPoint;
    let content = Arc::clone(snapshots[0].data().content());
    let run = snapshots[0].changed_at().run();
    let keys: Vec<_> = snapshots.iter().map(ChunkSnapshot::key).collect();
    let subscription =
        SubscriptionId::new(SessionId::new(uuid::Uuid::from_u128(7)), NonZeroU64::MIN);
    let batch = BatchId::new(subscription, NonZeroU64::MIN);
    let approval = InterestApproval::from_request(
        subscription,
        InterestRequest::new(
            InterestVersion::new(NonZeroU64::MIN),
            keys[0],
            8,
            2,
            4,
            3,
            InterestCapacity::new(128, 64, 256),
        ),
        8,
        4,
    )
    .unwrap();
    let count = |value| NonZeroUsize::new(value).unwrap();
    let mut replica = replica::Replica::new(
        run,
        Arc::clone(&content),
        subscription,
        replica::ReplicaLimits {
            pending_batches: count(2),
            chunks_per_batch: count(keys.len()),
            staged_chunks: count(keys.len()),
            staged_bytes: count(8_000_000),
            rebuild_bytes: count(8_000_000),
            confirmed_chunks: count(keys.len()),
            confirmed_bytes: count(8_000_000),
            max_wait: Duration::from_secs(20),
        },
    );
    let now = Instant::now();
    replica
        .receive_control(
            ServerControl::Manifest(
                BatchManifest::new(
                    batch,
                    BatchChange::Snapshot {
                        at: CommitPoint::baseline(run),
                    },
                    approval,
                    keys,
                )
                .unwrap(),
            ),
            now,
        )
        .unwrap();
    for snapshot in snapshots {
        replica
            .receive_chunk(
                ChunkResult {
                    batch,
                    update: world_state::ChunkUpdate::full(snapshot.clone()),
                },
                now,
            )
            .unwrap();
    }
    let candidate = replica.prepare(now).unwrap().unwrap();
    replica.adopt(candidate, now).unwrap();
    Arc::clone(replica.confirmed())
}

pub(in crate::display) fn record(mode: NaturalView, occupied: bool) -> DisplayRecord {
    let pack = PackSource::parse(
        &format!(
            r#"{{"format_version":{},"id":"test","dependencies":[]}}"#,
            content::SOURCE_FORMAT_VERSION,
        ),
        r#"[
            {"operation":"define","id":"test:paint","definition":{"kind":"texture","source":{"kind":"solid","size":[1,1],"color":[128,128,128,255]}}},
            {"operation":"define","id":"test:surface","definition":{"kind":"surface","albedo":"test:paint"}},
            {"operation":"define","id":"test:rock","definition":{"kind":"natural"}},
            {"operation":"define","id":"test:cube","definition":{"kind":"cube","faces":["test:surface","test:surface","test:surface","test:surface","test:surface","test:surface"],"period":{"cells":1,"repeats":1}}}
        ]"#,
    )
    .unwrap();
    let content = Arc::new(content::compile(&[pack]).unwrap());
    let root = ChunkKey::new(SpaceId(1), [0; 3]).unwrap();
    let run = WorldRun {
        world: WorldId::new(uuid::Uuid::from_u128(1)),
        epoch: RunEpoch::FIRST,
    };
    let data = record_sample_data(&content, occupied);
    let task = MeshTask::gather(root, mode, usize::MAX, |key| {
        Lookup::Known(ChunkSnapshot::baseline(
            run,
            key,
            GenerationId::from_hash(blake3::hash(b"memory-breakdown")),
            ContentChunk::new(
                Arc::clone(&content),
                if key == root {
                    data.clone()
                } else {
                    ChunkData::uniform(VoxelSample::AIR)
                },
            )
            .unwrap(),
        ))
    })
    .unwrap();
    let MeshCompletion::Built(Ok(build)) = task.execute(&mut MeshScratch::default()) else {
        panic!("内存分项测试应构建完整显示结果");
    };
    DisplayRecord {
        ticket: DisplayTicket(NonZeroU64::MIN),
        mesh: Arc::new(build.mesh),
        materials: Arc::new(build.materials),
        blocks: Arc::new(build.blocks),
        sources: Arc::new(build.sources),
        speculative: false,
        usage: build.usage,
    }
}

pub(super) fn record_sample_data(content: &CompiledContent, occupied: bool) -> ChunkData {
    let mut data = ChunkData::uniform(VoxelSample::AIR).edit();
    if occupied {
        data.set_natural(
            ChunkIndex::from_coords([8; 3]).unwrap(),
            NaturalSample::saturated(content.natural_id("test:rock").unwrap()),
        );
        data.set_block(
            ChunkIndex::from_coords([24; 3]).unwrap(),
            content.block_id("test:cube").unwrap(),
        );
    }
    data.finish()
}
