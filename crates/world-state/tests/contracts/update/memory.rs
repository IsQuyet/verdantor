use voxel::{
    BlockId, ChunkData, ChunkIndex, ChunkPatch, LiquidId, NaturalId, NaturalSample, VoxelSample,
};
use world_state::{
    ChunkBase, ChunkTarget, ChunkUpdate, ColumnVersion, CommitPoint, CommitSeq, StateError,
    UpdateError,
};

use super::super::support::{context, run};
use super::support::{baseline, point, published, ready};

// 独立目标只保留描述符与详细历史，解析后丢弃 Full 不影响目标核对。
#[test]
fn target_descriptor_retains_identity_without_payload_and_counts_only_history() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let uniform = ChunkUpdate::full(original.clone());
    assert_eq!(
        uniform.target().memory_usage().inline_bytes,
        size_of::<ChunkTarget>()
    );
    assert_eq!(uniform.target().memory_usage().heap_bytes, 0);
    let index = ChunkIndex::new(0).unwrap();
    let mut editor = original.data().data().edit();
    editor.set_block(index, BlockId(1));
    let snapshot = published(
        &original,
        editor.finish(),
        5,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(5)),
            ColumnVersion::BASELINE,
        ],
    );
    let full = ChunkUpdate::full(snapshot.clone());
    let patch = full
        .as_patch(ChunkBase::new(&original, point(3)).unwrap())
        .unwrap();
    let target = full.target().clone();
    assert_eq!(target, *patch.target());
    assert_eq!(target.key(), snapshot.key());
    assert_eq!(target.changed_at(), snapshot.changed_at());
    assert_eq!(target.revision(), snapshot.revision_id());
    assert_eq!(target.content_id(), snapshot.content_id());
    assert_eq!(target.content().id(), snapshot.data().content().id());
    assert_eq!(target.memory_usage().inline_bytes, size_of::<ChunkTarget>());
    assert_eq!(
        target.memory_usage().heap_bytes,
        snapshot.brick_changes().memory_usage().heap_bytes
    );
    assert!(target.memory_usage().heap_bytes > 0);
    assert_eq!(target.clone().memory_usage(), target.memory_usage());
    let resolved = ready(&full, None);
    drop(full);
    drop(patch);
    drop(snapshot);
    assert_eq!(target.revision(), resolved.revision_id());
    assert_eq!(target.content_id(), resolved.content_id());
}

// 补丁只有自有选中 Brick 与目标历史，计费不含整源 Chunk 或重复内联对象。
#[test]
fn patch_memory_counts_only_owned_selected_payload_and_detailed_history() {
    let original = baseline(
        context(),
        ChunkData::from_fn(|index| {
            let [x, y, z] = index.coords().map(u16::from);
            match (x + y + z) % 3 {
                0 => VoxelSample {
                    natural: NaturalSample::new(
                        NaturalId(1),
                        u8::try_from((x + 2 * y + 3 * z) % 128).unwrap(),
                    )
                    .unwrap(),
                    ..VoxelSample::AIR
                },
                1 => VoxelSample {
                    block: BlockId(1 + (x + y) % 2),
                    ..VoxelSample::AIR
                },
                _ => VoxelSample {
                    liquid: LiquidId(1 + (x + z) % 3),
                    ..VoxelSample::AIR
                },
            }
        }),
    );
    let index = ChunkIndex::from_coords([4, 0, 0]).unwrap();
    let mut editor = original.data().data().edit();
    editor.set_block(index, BlockId(2));
    let target = published(
        &original,
        editor.finish(),
        5,
        [
            ColumnVersion::BASELINE,
            ColumnVersion::from_commit(CommitSeq::new(5)),
            ColumnVersion::BASELINE,
        ],
    );
    let full = ChunkUpdate::full(target.clone());
    let patch = full
        .as_patch(ChunkBase::new(&original, point(3)).unwrap())
        .unwrap();
    let selected = ChunkPatch::from_chunk(target.data().data(), patch.masks());
    let history_heap = target.brick_changes().memory_usage().heap_bytes;
    assert!(history_heap > 0);
    assert_eq!(patch.memory_usage().inline_bytes, size_of::<ChunkUpdate>());
    assert_eq!(
        patch.memory_usage().heap_bytes,
        selected.memory_usage().heap_bytes + history_heap
    );
    assert_eq!(full.memory_usage().inline_bytes, size_of::<ChunkUpdate>());
    assert_eq!(
        full.memory_usage().heap_bytes,
        target.data().data().memory_usage().heap_bytes + history_heap
    );
    assert!(patch.memory_usage().total_bytes() * 4 < full.memory_usage().total_bytes());
    assert_eq!(patch.clone().memory_usage(), patch.memory_usage());
    assert_eq!(full.clone().memory_usage(), full.memory_usage());
    let revision = full.revision();
    drop(full);
    drop(target);
    assert_eq!(
        ready(&patch, Some((&original, point(3)))).revision_id(),
        revision
    );
    let uniform = ChunkUpdate::full(baseline(context(), ChunkData::uniform(VoxelSample::AIR)));
    assert_eq!(uniform.memory_usage().heap_bytes, 0);
    let empty = uniform
        .as_patch(ChunkBase {
            observed: point(9),
            revision: uniform.revision(),
        })
        .unwrap();
    assert_eq!(empty.memory_usage().heap_bytes, 0);
}

// 费用预检与 Full、Patch、目标描述符的实际布局一致，且遵循快照历史观察语义。
#[test]
fn snapshot_memory_quotes_match_full_patch_and_target_descriptors() {
    let original = baseline(context(), ChunkData::uniform(VoxelSample::AIR));
    let data = ChunkData::from_fn(|index| {
        let (position, local) = index.split();
        match position.linear() {
            0 => VoxelSample {
                natural: NaturalSample::new(
                    NaturalId(0),
                    if local.linear() % 2 == 0 { 144 } else { 255 },
                )
                .unwrap(),
                ..VoxelSample::AIR
            },
            31 => VoxelSample {
                block: BlockId(1 + u16::from(local.linear() % 2 == 0)),
                ..VoxelSample::AIR
            },
            63 => VoxelSample {
                liquid: LiquidId(1 + u16::try_from(local.linear() % 3).unwrap()),
                ..VoxelSample::AIR
            },
            _ => VoxelSample::AIR,
        }
    });
    let sequence = CommitSeq::new(5);
    let target = published(
        &original,
        data,
        sequence.value(),
        [ColumnVersion::from_commit(sequence); 3],
    );
    let full = ChunkUpdate::full(target.clone());
    assert_eq!(ChunkUpdate::full_memory_usage(&target), full.memory_usage(),);
    assert_eq!(
        ChunkTarget::snapshot_memory_usage(&target),
        full.target().memory_usage(),
    );
    assert_eq!(
        ChunkUpdate::full_memory_usage(&target).inline_bytes,
        size_of::<ChunkUpdate>(),
    );

    let earlier_base = ChunkBase::new(&original, point(2)).unwrap();
    let patch = full.as_patch(earlier_base).unwrap();
    assert_eq!(patch.masks(), [1, 1 << 31, 1 << 63]);
    assert_eq!(
        ChunkUpdate::patch_memory_usage(&target, earlier_base).unwrap(),
        patch.memory_usage(),
    );

    let later_base = ChunkBase::new(&target, point(9)).unwrap();
    let empty_patch = full.as_patch(later_base).unwrap();
    assert_eq!(empty_patch.masks(), [0; 3]);
    assert_eq!(
        ChunkUpdate::patch_memory_usage(&target, later_base).unwrap(),
        empty_patch.memory_usage(),
    );

    let other_run = ChunkBase {
        observed: CommitPoint::baseline(run(2)),
        revision: earlier_base.revision,
    };
    assert_eq!(
        ChunkUpdate::patch_memory_usage(&target, other_run),
        Err(UpdateError::State(StateError::RunMismatch)),
    );
}
